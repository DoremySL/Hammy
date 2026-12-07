//! 格式修复：无扩展名视频探测/补扩展名 + 弱索引封装 remux 转封装（Python `batch_rename/format_fix.py` 对位）。

use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

use log::{info, warn};
use serde::Serialize;
use serde_json::Value;

use crate::collector::mpegts_packet_size;
use crate::dedup::DUPLICATES_DIR;
use crate::dependencies::FFmpegTools;
use crate::env::CREATE_NO_WINDOW;
use crate::failed::move_with_companion;
use crate::naming::{CollisionStatus, resolve_collision};
use crate::similarity::{AtomicCancel, CancelFlag};
use crate::utils::{
    is_junction, normcase_normpath, path_exists, path_stat, rename_file, to_long_path,
};

const _SKIP_DIRS: [&str; 2] = ["_failed", DUPLICATES_DIR];

const _PROBE_TIMEOUT_SEC: f64 = 30.0;
const _VALIDATE_TIMEOUT_SEC: f64 = 30.0;
const _REMUX_TIMEOUT_SEC: f64 = 3600.0;

const _FMT_EXT_MAP: [(&str, &str); 8] = [
    ("avi", ".avi"),
    ("asf", ".wmv"),
    ("flv", ".flv"),
    ("mpegts", ".ts"),
    ("mpeg", ".mpg"),
    ("vob", ".vob"),
    ("mpegvideo", ".mpg"),
    ("rm", ".rm"),
];
const _MOV_FAMILY: &str = "mov,mp4,m4a,3gp,3g2,mj2";
const _MATROSKA_FAMILY: &str = "matroska,webm";
const _MP4_LIKE_EXTS: [&str; 4] = [".mp4", ".mov", ".m4v", ".3gp"];

/// 弱索引封装：处理前先转封装为有索引容器
pub const CONVERT_EXTS: [&str; 7] = [".ts", ".mts", ".m2ts", ".mpg", ".mpeg", ".vob", ".flv"];
const _WEAK_FORMATS: [&str; 3] = ["mpegts", "mpeg", "flv"];

/// `_run` 的结果（Python CompletedProcess 对位；文本已按 utf-8 replace 解码）。
struct Completed {
    returncode: i32,
    stdout: String,
    stderr: String,
}

/// 格式修复器：取消标志 + 活跃子进程表（Python 模块级全局的对位）。
pub struct FormatFixer {
    cancel: AtomicCancel,
    procs: Mutex<Vec<Arc<Mutex<Child>>>>,
}

impl Default for FormatFixer {
    fn default() -> Self {
        Self::new()
    }
}

impl FormatFixer {
    pub fn new() -> Self {
        Self {
            cancel: AtomicCancel::new(),
            procs: Mutex::new(Vec::new()),
        }
    }

    /// 取消全部进行中的探测/remux（Python `request_cancel` 对位）。
    pub fn request_cancel(&self) {
        self.cancel.cancel();
        let procs: Vec<_> = {
            let mut p = self.procs.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *p)
        };
        for proc in procs {
            let mut c = proc.lock().unwrap_or_else(|e| e.into_inner());
            if c.try_wait().map(|s| s.is_none()).unwrap_or(false) {
                let _ = c.kill();
            }
        }
    }

    /// 复位取消标志（Python `reset_cancel` 对位）。
    pub fn reset_cancel(&self) {
        self.cancel.reset();
    }

    /// Python 对位 `_run`：取消/spawn 失败返回 None；超时 kill 后仍返回结果；utf-8 replace 解码。
    fn run(&self, cmd: &[String], timeout: f64) -> Option<Completed> {
        if self.cancel.is_cancelled() {
            return None;
        }
        let (prog, args) = cmd.split_first()?;
        let mut command = Command::new(prog);
        command
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = match command.spawn() {
            Ok(c) => c,
            Err(_) => return None, // Python 对位 except OSError → None
        };
        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();
        let out_handle = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut p) = stdout_pipe {
                let _ = p.read_to_end(&mut buf);
            }
            String::from_utf8_lossy(&buf).to_string()
        });
        let err_handle = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut p) = stderr_pipe {
                let _ = p.read_to_end(&mut buf);
            }
            String::from_utf8_lossy(&buf).to_string()
        });
        let child = Arc::new(Mutex::new(child));
        self.procs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(child.clone());

        // communicate(timeout) 对位：阻塞至管道 EOF 或超时
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs_f64(timeout);
        let mut returncode: Option<i32> = None;
        let mut comm_failed = false;
        let mut timed_out = false;
        loop {
            let rc = child.lock().unwrap_or_else(|e| e.into_inner()).try_wait();
            match rc {
                Ok(Some(code)) => {
                    returncode = Some(code.code().unwrap_or(1));
                    break;
                }
                Ok(None) => {
                    if self.cancel.is_cancelled() {
                        // 取消：立即终止子进程（Python run_subprocess_with_cancel 对位）
                        let _ = child.lock().unwrap_or_else(|e| e.into_inner()).kill();
                        comm_failed = true;
                        break;
                    }
                    if std::time::Instant::now() > deadline {
                        // TimeoutExpired → kill → communicate(5) → Python 侧返回 (None, None, None)
                        let _ = child.lock().unwrap_or_else(|e| e.into_inner()).kill();
                        let grace = std::time::Instant::now() + std::time::Duration::from_secs(5);
                        loop {
                            let rc = child
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .try_wait()
                                .ok()
                                .flatten();
                            if let Some(code) = rc {
                                returncode = Some(code.code().unwrap_or(1));
                                break;
                            }
                            if std::time::Instant::now() > grace {
                                break;
                            }
                            std::thread::sleep(std::time::Duration::from_millis(50));
                        }
                        timed_out = true;
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                Err(_) => {
                    // Python 对位 communicate 抛 OSError → 返回 None
                    comm_failed = true;
                    break;
                }
            }
        }
        // 从进程表摘除（按指针身份）
        {
            let key = Arc::as_ptr(&child) as usize;
            let mut p = self.procs.lock().unwrap_or_else(|e| e.into_inner());
            p.retain(|c| Arc::as_ptr(c) as usize != key);
        }
        if self.cancel.is_cancelled() {
            return None;
        }
        if comm_failed || timed_out {
            return None;
        }
        let stdout = out_handle.join().unwrap_or_default();
        let stderr = err_handle.join().unwrap_or_default();
        Some(Completed {
            returncode: returncode.unwrap_or(1),
            stdout,
            stderr,
        })
    }

    fn probe_json(&self, tools: &FFmpegTools, path: &str) -> Option<Value> {
        let r = self.run(
            &[
                tools.ffprobe.clone(),
                "-v".into(),
                "quiet".into(),
                "-print_format".into(),
                "json".into(),
                "-show_format".into(),
                "-show_streams".into(),
                to_long_path(path).to_string_lossy().to_string(),
            ],
            _PROBE_TIMEOUT_SEC,
        )?;
        if r.returncode != 0 || r.stdout.trim().is_empty() {
            return None;
        }
        serde_json::from_str(&r.stdout).ok()
    }

    fn decodable(&self, tools: &FFmpegTools, path: &str) -> bool {
        match self.run(
            &[
                tools.ffmpeg.clone(),
                "-v".into(),
                "error".into(),
                "-nostats".into(),
                "-i".into(),
                to_long_path(path).to_string_lossy().to_string(),
                "-map".into(),
                "0:v:0".into(),
                "-frames:v".into(),
                "1".into(),
                "-f".into(),
                "null".into(),
                "-".into(),
            ],
            _VALIDATE_TIMEOUT_SEC,
        ) {
            Some(r) => r.returncode == 0,
            None => false,
        }
    }
}

fn matroska_doctype(path: &str) -> &'static str {
    let Ok(mut f) = std::fs::File::open(to_long_path(path)) else {
        return "";
    };
    let mut head = [0u8; 64];
    let n = f.read(&mut head).unwrap_or(0);
    let head = &head[..n];
    if head.windows(4).any(|w| w == b"webm") {
        "webm"
    } else if head.windows(8).any(|w| w == b"matroska") {
        "matroska"
    } else {
        ""
    }
}

fn map_extension(fmt_name: &str, major_brand: &str, path: &str) -> Option<&'static str> {
    let fmt_name = fmt_name.trim();
    if fmt_name == _MOV_FAMILY {
        let brand = major_brand.trim().to_uppercase();
        if brand.starts_with("QT") {
            return Some(".mov");
        }
        if brand.starts_with("M4V") {
            return Some(".m4v");
        }
        if brand.starts_with("3GP") {
            return Some(".3gp");
        }
        return Some(".mp4");
    }
    if fmt_name == _MATROSKA_FAMILY {
        return if matroska_doctype(path) == "webm" {
            Some(".webm")
        } else {
            Some(".mkv")
        };
    }
    if fmt_name == "mpegts" {
        return Some(if mpegts_packet_size(path) == Some(192) {
            ".m2ts"
        } else {
            ".ts"
        });
    }
    _FMT_EXT_MAP
        .iter()
        .find(|(k, _)| *k == fmt_name)
        .map(|(_, v)| *v)
}

fn sniff_mp4(path: &str) -> bool {
    let Ok(mut f) = std::fs::File::open(to_long_path(path)) else {
        return false;
    };
    let mut head = [0u8; 12];
    let n = f.read(&mut head).unwrap_or(0);
    n >= 8 && &head[4..8] == b"ftyp"
}

fn mp4_complete(path: &str) -> bool {
    let long = to_long_path(path);
    let Ok(md) = std::fs::metadata(&long) else {
        return false;
    };
    let fsize = md.len() as usize;
    let Ok(mut f) = std::fs::File::open(&long) else {
        return false;
    };
    let mut pos = 0usize;
    while pos < fsize {
        if std::io::Seek::seek(&mut f, std::io::SeekFrom::Start(pos as u64)).is_err() {
            return false;
        }
        let mut head = [0u8; 8];
        if f.read(&mut head).unwrap_or(0) < 8 {
            return false;
        }
        let mut box_size = u32::from_be_bytes(head[..4].try_into().unwrap()) as u64;
        if box_size == 1 {
            let mut largesize = [0u8; 8];
            if f.read(&mut largesize).unwrap_or(0) < 8 {
                return false;
            }
            box_size = u64::from_be_bytes(largesize);
        } else if box_size == 0 {
            return true;
        }
        if box_size < 8 {
            return true;
        }
        pos = match pos.checked_add(box_size as usize) {
            Some(p) => p,
            None => return false,
        };
    }
    pos == fsize
}

/// `detect_video` 结果（B 层数据契约：字段序 = Python dict 构造序）。
#[derive(Debug, Clone, Default, Serialize)]
pub struct DetectResult {
    pub path: String,
    pub name: String,
    pub dir: String,
    pub size: u64,
    pub ok: bool,
    pub ext: Option<String>,
    pub reason: String,
    pub format_name: String,
    pub codecs: String,
}

impl FormatFixer {
    pub fn detect_video(&self, tools: &FFmpegTools, path: &str) -> DetectResult {
        let p = Path::new(path);
        let mut out = DetectResult {
            path: p.to_string_lossy().to_string(),
            name: p
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default(),
            dir: p
                .parent()
                .map(|d| d.to_string_lossy().to_string())
                // Python 对位 str(p.parent)：顶层相对路径得 "."
                .map(|d| if d.is_empty() { ".".to_string() } else { d })
                .unwrap_or_default(),
            size: 0,
            ok: false,
            ext: None,
            reason: String::new(),
            format_name: String::new(),
            codecs: String::new(),
        };
        match path_stat(path) {
            Err(_) => {
                out.reason = "文件不可读".to_string();
                return out;
            }
            Ok(md) => out.size = md.len(),
        }
        let Some(data) = self.probe_json(tools, path) else {
            if sniff_mp4(path) && !mp4_complete(path) {
                out.reason = "mp4 结构不完整（疑似未下载完）".to_string();
            } else {
                out.reason = "无法识别".to_string();
            }
            return out;
        };
        // Python 对位 `not data.get("format")`：falsy → mp4 嗅探 /「无法识别」
        let fmt = match data.get("format") {
            Some(Value::Object(m)) if !m.is_empty() => m,
            _ => {
                if sniff_mp4(path) && !mp4_complete(path) {
                    out.reason = "mp4 结构不完整（疑似未下载完）".to_string();
                } else {
                    out.reason = "无法识别".to_string();
                }
                return out;
            }
        };
        // Python 对位 `fmt.get("format_name", "")`：键缺失 → ""、null → "None"；
        // 其他标量为 Python crash 路径（.strip() 崩溃），此处尽力字符串化
        out.format_name = match fmt.get("format_name") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) => "None".to_string(),
            None => String::new(),
            Some(v) => v.to_string(),
        };
        let brand = fmt
            .get("tags")
            .and_then(|t| t.get("major_brand"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        // Python 对位 `[s.get("codec_name","") for s in streams if codec_type=="video"]`
        let codecs: Vec<String> = data
            .get("streams")
            .and_then(Value::as_array)
            .map(|streams| {
                streams
                    .iter()
                    .filter(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"))
                    .map(|s| {
                        s.get("codec_name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string()
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.codecs = codecs.join(",");
        if codecs.is_empty() {
            out.reason = "非视频（无视频流）".to_string();
            return out;
        }
        let Some(ext) = map_extension(&out.format_name, &brand, path) else {
            out.reason = format!("不支持的封装格式 {}", out.format_name);
            return out;
        };
        if _MP4_LIKE_EXTS.contains(&ext) && !mp4_complete(path) {
            out.reason = "mp4 结构不完整（疑似未下载完）".to_string();
            return out;
        }
        if !self.decodable(tools, path) {
            out.reason = "无法解码（编码不受支持或内容损坏）".to_string();
            return out;
        }
        out.ok = true;
        out.ext = Some(ext.to_string());
        out
    }
}

/// 扫描无扩展名候选文件（Python `scan_extensionless` 的遍历部分）。
fn collect_extensionless(roots: &[String]) -> Vec<String> {
    let mut candidates: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for root in roots {
        walk_for_extensionless(root, &mut candidates, &mut seen);
    }
    candidates
}

fn walk_for_extensionless(root: &str, candidates: &mut Vec<String>, seen: &mut HashSet<String>) {
    // Python 对位 os.walk：root 命中跳过目录时整个根跳过
    let root_name = Path::new(root)
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if _SKIP_DIRS.contains(&root_name.as_str()) {
        return;
    }
    let mut dirs: Vec<(String, PathBuf)> = Vec::new();
    let mut files: Vec<String> = Vec::new();
    let Ok(rd) = std::fs::read_dir(root) else {
        return;
    };
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        let name = entry.file_name().to_string_lossy().to_string();
        if ft.is_dir() {
            // Python os.walk：符号链接目录不跟随，junction 按目录递归
            if ft.is_symlink() && !is_junction(entry.path()) {
                continue;
            }
            dirs.push((name, entry.path()));
        } else {
            files.push(name);
        }
    }
    dirs.sort_by(|a, b| a.0.cmp(&b.0));
    files.sort();
    for f in &files {
        if f.starts_with('.') {
            continue;
        }
        let full = Path::new(root).join(f);
        // Python Path.suffix：尾点文件名（"a."）视为无扩展名
        if full.extension().is_some_and(|e| !e.is_empty()) {
            continue;
        }
        let full_str = full.to_string_lossy().to_string();
        if seen.insert(normcase_normpath(&full_str)) {
            candidates.push(full_str);
        }
    }
    for (_, d) in dirs {
        walk_for_extensionless(&d.to_string_lossy(), candidates, seen);
    }
}

impl FormatFixer {
    /// 扫描并探测无扩展名视频（线程池并行、结果保序，Python `ThreadPoolExecutor.map` 语义）。
    pub fn scan_extensionless(&self, tools: &FFmpegTools, roots: &[String]) -> Vec<DetectResult> {
        let candidates = collect_extensionless(roots);
        if candidates.is_empty() {
            return Vec::new();
        }
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8);
        let results: Vec<Option<DetectResult>> = (0..candidates.len()).map(|_| None).collect();
        let results = Arc::new(Mutex::new(results));
        let next = Arc::new(Mutex::new(0usize));
        let candidates = Arc::new(candidates);
        std::thread::scope(|s| {
            for _ in 0..workers {
                let results = &results;
                let next = &next;
                let candidates = &candidates;
                s.spawn(move || {
                    loop {
                        let i = {
                            let mut n = next.lock().unwrap_or_else(|e| e.into_inner());
                            if *n >= candidates.len() {
                                break;
                            }
                            let i = *n;
                            *n += 1;
                            i
                        };
                        let r = self.detect_video(tools, &candidates[i]);
                        results.lock().unwrap_or_else(|e| e.into_inner())[i] = Some(r);
                    }
                });
            }
        });
        results
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .map(|r| r.expect("all results filled"))
            .collect()
    }

    /// 给无扩展名文件补扩展名，返回 (新路径, 错误)。
    pub fn add_extension(&self, path: &str, ext: &str) -> (Option<String>, String) {
        let p = Path::new(path);
        // Python 对位 `if not p.name or not p.stem`
        if p.file_name().map(|n| n.is_empty()).unwrap_or(true)
            || p.file_stem().map(|s| s.is_empty()).unwrap_or(true)
        {
            return (None, "路径无效".to_string());
        }
        let (dest, status) = resolve_collision(
            p.parent().unwrap_or(Path::new("")),
            &crate::naming::path_stem(p),
            ext,
            &to_long_path(path),
            100,
        );
        if status != CollisionStatus::Ok {
            return (None, "目标重名无法避让".to_string());
        }
        let dest = dest.expect("status Ok implies dest");
        let (ok, _err) = rename_file(path, &dest);
        if !ok {
            return (None, "重命名失败".to_string());
        }
        (Some(dest.to_string_lossy().to_string()), String::new())
    }

    /// TS → MP4/MKV remux（Python `_remux` 对位）。
    fn remux(
        &self,
        tools: &FFmpegTools,
        src: &str,
        dest_dir: &Path,
        stem: &str,
        container: &str,
    ) -> RemuxResult {
        let ext = if container == "mp4" { ".mp4" } else { ".mkv" };
        let (target, status) = resolve_collision(dest_dir, stem, ext, &to_long_path(src), 100);
        if status != CollisionStatus::Ok {
            return RemuxResult {
                ok: false,
                reason: "目标重名无法避让".into(),
                out: String::new(),
                container: container.to_string(),
            };
        }
        let target = target.expect("status Ok implies dest");
        let tmp = target.with_file_name(format!(
            "{}.part",
            target.file_name().unwrap().to_string_lossy()
        ));
        let mut out = RemuxResult {
            ok: false,
            reason: String::new(),
            out: target.to_string_lossy().to_string(),
            container: container.to_string(),
        };
        let mut cmd = vec![
            tools.ffmpeg.clone(),
            "-y".into(),
            "-nostats".into(),
            "-fflags".into(),
            "+genpts".into(),
            "-i".into(),
            to_long_path(src).to_string_lossy().to_string(),
            "-map".into(),
            "0:v".into(),
            "-map".into(),
            "0:a?".into(),
            "-c".into(),
            "copy".into(),
        ];
        if container == "mp4" {
            cmd.push("-movflags".into());
            cmd.push("+faststart".into());
        }
        cmd.push("-f".into());
        cmd.push(if container == "mp4" {
            "mp4".into()
        } else {
            "matroska".into()
        });
        cmd.push(to_long_path(&tmp).to_string_lossy().to_string());
        // Python 对位 try/finally：tmp 残留清理
        let result = (|| -> Result<(), String> {
            let r = self.run(&cmd, _REMUX_TIMEOUT_SEC);
            if r.is_none() && self.cancel.is_cancelled() {
                out.reason = "已取消".to_string();
                return Ok(());
            }
            let ok_file = std::fs::metadata(&tmp)
                .map(|m| m.len() > 0)
                .unwrap_or(false);
            let Some(r) = r else {
                out.reason = "ffmpeg 转换失败".to_string();
                return Ok(());
            };
            if r.returncode != 0 || !ok_file {
                out.reason = ffmpeg_reason(&r.stderr);
                return Ok(());
            }
            let info = self.probe_json(tools, &tmp.to_string_lossy());
            let has_video = info
                .as_ref()
                .and_then(|i| i.get("streams"))
                .and_then(Value::as_array)
                .map(|streams| {
                    streams
                        .iter()
                        .any(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"))
                })
                .unwrap_or(false);
            if !has_video {
                out.reason = "转换产物校验失败".to_string();
                return Ok(());
            }
            if !rename_file(&tmp, &target).0 {
                out.reason = "输出文件写入失败".to_string();
                return Ok(());
            }
            out.ok = true;
            Ok(())
        })();
        if let Err(e) = result {
            out.reason = e;
        }
        let _ = std::fs::remove_file(&tmp);
        out
    }

    /// 弱索引封装转封装主流程（Python `convert_container` 对位）。
    pub fn convert_container(&self, tools: &FFmpegTools, path: &str) -> ConvertResult {
        let src = Path::new(path);
        let mut out = ConvertResult {
            path: path.to_string(),
            name: src
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default(),
            ok: false,
            reason: String::new(),
            skipped: None,
            out: None,
            container: None,
        };
        let parent_name = src
            .parent()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if _SKIP_DIRS.contains(&parent_name.as_str()) {
            out.reason = "文件位于排除目录内".to_string();
            return out;
        }
        if !path_exists(path) {
            out.skipped = Some(true);
            out.reason = "文件不存在（可能已被处理）".to_string();
            return out;
        }
        if self.cancel.is_cancelled() {
            out.skipped = Some(true);
            out.reason = "已取消".to_string();
            return out;
        }
        let Some(info) = self.probe_json(tools, path) else {
            out.skipped = Some(true);
            out.reason = "无法识别封装".to_string();
            return out;
        };
        let fmt_name = info
            .get("format")
            .and_then(|f| f.get("format_name"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if !_WEAK_FORMATS.contains(&fmt_name) {
            out.skipped = Some(true);
            out.reason = "内容不是弱索引封装".to_string();
            return out;
        }
        let has_video = info
            .get("streams")
            .and_then(Value::as_array)
            .map(|streams| {
                streams
                    .iter()
                    .any(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"))
            })
            .unwrap_or(false);
        if !has_video {
            out.skipped = Some(true);
            out.reason = "无视频流，跳过".to_string();
            return out;
        }
        let mp4 = self.remux(
            tools,
            path,
            src.parent().unwrap_or(Path::new("")),
            &crate::naming::path_stem(src),
            "mp4",
        );
        let result = if mp4.ok {
            mp4
        } else {
            if self.cancel.is_cancelled() {
                out.reason = "已取消".to_string();
                return out;
            }
            let mkv = self.remux(
                tools,
                path,
                src.parent().unwrap_or(Path::new("")),
                &crate::naming::path_stem(src),
                "mkv",
            );
            if !mkv.ok {
                out.reason = format!("{}；{}", mp4.reason, mkv.reason);
                warn!("格式修复: 弱封装转换失败 {path}: {}", out.reason);
                return out;
            }
            mkv
        };
        out.ok = true;
        out.out = Some(result.out.clone());
        out.container = Some(result.container.clone());
        let (archived, dest, err) = move_with_companion(path, DUPLICATES_DIR);
        if archived {
            if let Some(dest) = dest {
                let parent_name = dest
                    .parent()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                let file_name = dest
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                info!(
                    "格式修复: 已转换 {}，原文件已归档 {parent_name}/{file_name}",
                    out.out.as_deref().unwrap_or("")
                );
            }
        } else {
            out.reason = format!("原文件归档失败: {err}");
            warn!(
                "格式修复: 已转换 {}，但原文件归档失败: {err}",
                out.out.as_deref().unwrap_or("")
            );
        }
        out
    }
}

/// `_remux` 结果（B 层数据契约：字段序 ok→reason→out→container）。
#[derive(Debug, Clone, Default, Serialize)]
pub struct RemuxResult {
    pub ok: bool,
    pub reason: String,
    pub out: String,
    pub container: String,
}

/// `convert_container` 结果（B 层数据契约；skipped/out/container 为条件键，Option 复刻 Python dict 部分路径携带）。
#[derive(Debug, Clone, Default, Serialize)]
pub struct ConvertResult {
    pub path: String,
    pub name: String,
    pub ok: bool,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub container: Option<String>,
}

/// Python `str.splitlines()` 对位：\n、\r、\r\n、\v、\f、\x1c-\x1e、\x85、\u2028、\u2029 切分。
fn py_splitlines(s: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < s.len() {
        let c = s[i..].chars().next().unwrap();
        if matches!(
            c,
            '\n' | '\r'
                | '\u{0B}'
                | '\u{0C}'
                | '\u{1C}'
                | '\u{1D}'
                | '\u{1E}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        ) {
            out.push(&s[start..i]);
            i += if c == '\r' && s[i + 1..].starts_with('\n') {
                2
            } else {
                c.len_utf8()
            };
            start = i;
        } else {
            i += c.len_utf8();
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// Python 对位 `_ffmpeg_reason`：挑出首条含关键词的 stderr 行（取行尾 160 字符）。
fn ffmpeg_reason(stderr: &str) -> String {
    let lines: Vec<&str> = py_splitlines(stderr)
        .into_iter()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let keys = [
        "matches no streams",
        "could not find",
        "unknown encoder",
        "invalid",
        "unsupported",
        "not found",
        "error",
    ];
    let mut generic = String::new();
    for ln in &lines {
        let low = ln.to_lowercase();
        if low.contains("error opening output files") {
            if generic.is_empty() {
                generic = (*ln).to_string();
            }
            continue;
        }
        if keys.iter().any(|k| low.contains(k)) {
            return tail_160(ln);
        }
    }
    if !generic.is_empty() {
        return tail_160(&generic);
    }
    match lines.last() {
        Some(l) => tail_160(l),
        None => "ffmpeg 转换失败".to_string(),
    }
}

/// Python 对位 `ln[-160:]`（行尾 160 个字符）。
fn tail_160(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let start = chars.len().saturating_sub(160);
    chars[start..].iter().collect()
}

/// ffmpeg_reason / mp4_complete 等纯函数的单测（无 ffmpeg 依赖）。
#[cfg(test)]
mod tests {
    use super::*;

    /// Python 对位测试：_ffmpeg_reason 的关键词挑选（补充用例）。
    #[test]
    fn ffmpeg_reason_keys() {
        assert_eq!(ffmpeg_reason(""), "ffmpeg 转换失败");
        let e = ffmpeg_reason("Input #0\nUnsupported codec foo\nOutput #0");
        assert_eq!(e, "Unsupported codec foo");
        let e = ffmpeg_reason("blah\nError opening output files xyz");
        assert_eq!(e, "Error opening output files xyz");
        let e = ffmpeg_reason("line one\nline two");
        assert_eq!(e, "line two");
    }

    #[test]
    fn ffmpeg_reason_tail_160() {
        let long = format!("error {}", "x".repeat(200));
        let e = ffmpeg_reason(&long);
        assert_eq!(e.chars().count(), 160);
        assert!(e.starts_with("x"));
    }

    /// mp4_complete：截断文件的 box 遍历判定（真 ffmpeg 探测走集成测试）。
    #[test]
    fn mp4_complete_cases() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("t.mp4");
        let path = p.to_string_lossy().to_string();
        // 构造完整 box 结构：ftyp(16) + free(8)
        let mut content: Vec<u8> = Vec::new();
        content.extend(16u32.to_be_bytes());
        content.extend(b"ftyp");
        content.extend([0u8; 8]);
        content.extend(8u32.to_be_bytes());
        content.extend(b"free");
        std::fs::write(&p, &content).unwrap();
        assert!(mp4_complete(&path));

        // 截断：少 4 字节
        std::fs::write(&p, &content[..content.len() - 4]).unwrap();
        assert!(!mp4_complete(&path));

        // box_size == 0（延伸到文件尾）→ 完整
        let mut content2: Vec<u8> = Vec::new();
        content2.extend(0u32.to_be_bytes());
        content2.extend(b"mdat");
        content2.extend([0u8; 10]);
        std::fs::write(&p, &content2).unwrap();
        assert!(mp4_complete(&path));

        // 非法 box_size（<8）→ 视为完整（Python 语义）
        let mut content3: Vec<u8> = Vec::new();
        content3.extend(4u32.to_be_bytes());
        content3.extend(b"junk");
        content3.extend([0u8; 10]);
        std::fs::write(&p, &content3).unwrap();
        assert!(mp4_complete(&path));
    }

    #[test]
    fn map_extension_cases() {
        assert_eq!(map_extension(_MOV_FAMILY, "isom", "x"), Some(".mp4"));
        assert_eq!(map_extension(_MOV_FAMILY, "qt  ", "x"), Some(".mov"));
        assert_eq!(map_extension(_MOV_FAMILY, "M4V_", "x"), Some(".m4v"));
        assert_eq!(map_extension(_MOV_FAMILY, "3gp5", "x"), Some(".3gp"));
        assert_eq!(map_extension("avi", "", "x"), Some(".avi"));
        assert_eq!(map_extension("asf", "", "x"), Some(".wmv"));
        assert_eq!(map_extension("weird", "", "x"), None);
    }

    #[test]
    fn sniff_mp4_cases() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("a.bin");
        let path = p.to_string_lossy().to_string();
        let mut head: Vec<u8> = vec![0, 0, 0, 32];
        head.extend(b"ftypisom");
        head.extend([0u8; 16]);
        std::fs::write(&p, &head).unwrap();
        assert!(sniff_mp4(&path));
        std::fs::write(&p, b"not an mp4 file at all........").unwrap();
        assert!(!sniff_mp4(&path));
    }
}
