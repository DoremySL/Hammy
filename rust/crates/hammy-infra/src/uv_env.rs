//! uv 环境编排 + 安装子进程原语（Python gui_app/installer.py 的 uv 部分与子进程工具对位；
//! uv 改从 PyPI 镜像拉 wheel 解包，不走 pip）。

use std::collections::VecDeque;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use log::debug;
use serde::Serialize;

use hammy_engine::env::CREATE_NO_WINDOW;
use hammy_engine::similarity::CancelFlag;
use hammy_engine::subprocess::{register_subprocess, unregister_subprocess};
use hammy_engine::utils::force_rmtree;

/// 子进程返回码（Python `RC_TIMEOUT`/`RC_CANCEL`）。
pub const RC_TIMEOUT: i32 = -1;
pub const RC_CANCEL: i32 = -2;

/// uv 操作默认超时（Python `UV_TIMEOUT_SEC`）。
pub const UV_TIMEOUT_SEC: f64 = 120.0;

/// 下载无输出时的提示间隔（Python `IDLE_LOG_SEC`）。
pub const IDLE_LOG_SEC: f64 = 30.0;

/// uv 操作结果（B 层契约：键序 ok→message→error，error 仅失败路径存在）。
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct UvActionResult {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn action_ok(message: &str) -> UvActionResult {
    UvActionResult {
        ok: true,
        message: Some(message.to_string()),
        error: None,
    }
}

fn action_err(error: impl Into<String>) -> UvActionResult {
    UvActionResult {
        ok: false,
        message: None,
        error: Some(error.into()),
    }
}

/// uv 环境管理器（Python 模块级全局 UV_RUNTIME_DIR/UV_CACHE_DIR 的实例化对位）。
pub struct UvEnv {
    /// UV-Tool/（uv.exe + 包缓存）
    pub runtime_dir: PathBuf,
    /// UV-Tool/cache（UV_CACHE_DIR 环境注入）
    pub cache_dir: PathBuf,
    /// which("uv") 结果缓存（Python 对位 _uv_which_cached）
    which_cache: Mutex<Option<Option<PathBuf>>>,
    http_timeout: Duration,
}

impl UvEnv {
    /// Python 对位 `UV_RUNTIME_DIR = APP_ROOT / "UV-Tool"`。
    pub fn new(app_root: &Path) -> Self {
        let runtime_dir = app_root.join("UV-Tool");
        Self {
            cache_dir: runtime_dir.join("cache"),
            runtime_dir,
            which_cache: Mutex::new(None),
            http_timeout: Duration::from_secs(60),
        }
    }

    /// uv 卸载后失效 PATH 查找缓存（Python `invalidate_uv_which`）。
    pub fn invalidate_uv_which(&self) {
        *self.which_cache.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// 查找 UV 可执行文件：UV-Tool/ → 系统 PATH（带缓存）。
    pub fn find_uv(&self) -> Option<PathBuf> {
        let uv_shared = self.runtime_dir.join("uv.exe");
        if uv_shared.exists() {
            return Some(uv_shared);
        }
        let mut cache = self.which_cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache.is_none() {
            *cache = Some(which::which("uv").ok());
        }
        cache.clone().flatten()
    }

    fn uv_from_wheel_json(&self, json: &str) -> Option<String> {
        // PyPI JSON API：urls[].filename/url，取 win_amd64 wheel
        let v: serde_json::Value = serde_json::from_str(json).ok()?;
        let urls = v.get("urls")?.as_array()?;
        urls.iter()
            .filter_map(|u| {
                let name = u.get("filename")?.as_str()?;
                if name.ends_with(".whl") && name.contains("win_amd64") {
                    u.get("url")?.as_str().map(str::to_string)
                } else {
                    None
                }
            })
            .next()
    }

    /// wheel 内 uv.exe 的候选路径（官方 `uv/uv.exe`，兼容 pip 布局）。
    fn exe_candidates<'a>() -> &'a [&'a str] {
        &["uv/uv.exe", "uv.exe", "Scripts/uv.exe", "bin/uv.exe"]
    }

    /// PEP 503 simple 索引页解析：取 win_amd64 wheel 的最新版本下载 URL
    ///（镜像回退路径：国内镜像普遍不提供 PyPI JSON API，simple 索引为 pip 同款数据源）。
    fn uv_from_simple_index(&self, html: &str, page_url: &str) -> Option<String> {
        use std::sync::OnceLock;
        static RE: OnceLock<regex::Regex> = OnceLock::new();
        let re = RE.get_or_init(|| {
            regex::Regex::new(r#"<a\s[^>]*href="([^"]+)"[^>]*>([^<]+)</a>"#).unwrap()
        });
        let base = reqwest::Url::parse(page_url).ok()?;
        let mut best: Option<((u64, u64, u64), String)> = None;
        for cap in re.captures_iter(html) {
            let name = cap[2].trim().to_string();
            if !(name.ends_with(".whl") && name.contains("win_amd64")) {
                continue;
            }
            let ver = Self::wheel_version(&name);
            if best.as_ref().is_some_and(|(v, _)| ver <= *v) {
                continue;
            }
            best = Some((ver, cap[1].to_string()));
        }
        let (_, href) = best?;
        let url = base.join(href.trim()).ok()?.to_string();
        Some(url.split('#').next().unwrap_or(&url).to_string())
    }

    /// `uv-<ver>-py3-none-win_amd64.whl` → (major, minor, patch)。
    fn wheel_version(name: &str) -> (u64, u64, u64) {
        let rest = name.strip_prefix("uv-").unwrap_or(name);
        let ver = rest.split("-py3").next().unwrap_or(rest);
        let mut it = ver.split('.').map(|p| p.parse::<u64>().unwrap_or(0));
        (
            it.next().unwrap_or(0),
            it.next().unwrap_or(0),
            it.next().unwrap_or(0),
        )
    }

    /// PyPI JSON API 元数据 URL（/simple 索引 URL 剥段后拼 /pypi/uv/json）。
    fn pypi_meta_url(pypi_url: &str) -> String {
        let base = pypi_url
            .trim_end_matches('/')
            .strip_suffix("/simple")
            .unwrap_or_else(|| pypi_url.trim_end_matches('/'));
        format!("{base}/pypi/uv/json")
    }

    /// uv wheel 候选下载源（simple 索引页 URL；官方为 JSON API）：用户所选镜像
    /// 优先，失败依次回退国内镜像，官方 PyPI 最后——官方 JSON 返回的
    /// files.pythonhosted.org 直链国内直连极慢（实测 48KB/s），仅作兜底。
    fn uv_wheel_sources(pypi_url: &str) -> Vec<String> {
        let base = pypi_url
            .trim_end_matches('/')
            .strip_suffix("/simple")
            .unwrap_or_else(|| pypi_url.trim_end_matches('/'));
        let selected = format!("{base}/simple/uv/");
        let fallbacks = [
            "https://pypi.tuna.tsinghua.edu.cn/simple/uv/".to_string(),
            "https://mirrors.aliyun.com/pypi/simple/uv/".to_string(),
            "https://mirror.sjtu.edu.cn/pypi/web/simple/uv/".to_string(),
        ];
        let mut chain = Vec::with_capacity(5);
        if !fallbacks.contains(&selected) {
            chain.push(selected);
        }
        chain.extend(fallbacks);
        // 官方兜底（JSON API；files.pythonhosted.org 直链慢，仅前序全失败时使用）
        chain.push(Self::pypi_meta_url("https://pypi.org/simple"));
        chain
    }

    /// 取单个源上的最新 win_amd64 wheel 直链；源不可用（404/解析失败）返回 None。
    fn fetch_wheel_url(
        &self,
        client: &reqwest::blocking::Client,
        source: &str,
        stop: Option<&dyn CancelFlag>,
    ) -> Option<String> {
        let resp = client.get(source).send().ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let text = resp.text().ok()?;
        if let Some(s) = stop
            && s.is_cancelled()
        {
            return None;
        }
        if source.ends_with("/json") {
            self.uv_from_wheel_json(&text)
        } else {
            self.uv_from_simple_index(&text, source)
        }
    }

    /// 确保 UV 可用；不存在则从 PyPI 镜像拉 wheel 解包到 UV-Tool/（去 pip 化）。
    pub fn ensure_uv(
        &self,
        pypi_url: &str,
        log_fn: Option<&dyn Fn(&str)>,
        stop: Option<&dyn CancelFlag>,
    ) -> Option<PathBuf> {
        let log = |msg: &str| {
            if let Some(f) = log_fn {
                f(msg);
            }
        };
        if let Some(uv) = self.find_uv() {
            return Some(uv);
        }
        log("UV 未找到，正在下载…");
        let _ = std::fs::create_dir_all(to_long(&self.runtime_dir));

        // 1) 依候选链查 win_amd64 wheel（镜像不可用自动换下一个源）
        // UA 必带：无 UA 会被部分镜像 403（UV 下载失败根因）
        let client = match reqwest::blocking::Client::builder()
            .timeout(self.http_timeout)
            .user_agent(concat!("Hammy/", env!("CARGO_PKG_VERSION")))
            .build()
        {
            Ok(c) => c,
            Err(e) => {
                log(&format!("UV 下载失败: {e}"));
                return None;
            }
        };
        let mut wheel_url: Option<String> = None;
        for source in Self::uv_wheel_sources(pypi_url) {
            if let Some(s) = stop
                && s.is_cancelled()
            {
                return None;
            }
            match self.fetch_wheel_url(&client, &source, stop) {
                Some(u) => {
                    log(&format!("UV 下载源: {}", source));
                    wheel_url = Some(u);
                    break;
                }
                None => continue,
            }
        }
        let Some(wheel_url) = wheel_url else {
            log("UV 下载失败: 所有源均未提供 win_amd64 wheel");
            return None;
        };

        // 2) 下载 wheel（zip）到临时文件（完整性 + zip 魔数校验，失败整体重试）
        let tmp_zip = self.runtime_dir.join("_uv_tmp.whl");
        let mut last_err = String::new();
        let mut done = false;
        for attempt in 0..3 {
            if let Some(s) = stop
                && s.is_cancelled()
            {
                return None;
            }
            if attempt > 0 {
                log(&format!(
                    "UV 下载未完成（{last_err}），正在重试 {}/2…",
                    attempt
                ));
                std::thread::sleep(Duration::from_secs(1));
            }
            match self.download_wheel_to(&client, &wheel_url, &tmp_zip, stop) {
                Ok(()) => {
                    done = true;
                    break;
                }
                Err(e) if e == "已取消" => return None,
                Err(e) => last_err = e,
            }
        }
        if !done {
            let _ = std::fs::remove_file(to_long(&tmp_zip));
            log(&format!("UV 下载失败: {last_err}"));
            return None;
        }

        // 3) 解包 uv.exe（zip 内按候选路径匹配）
        let Ok(f) = std::fs::File::open(to_long(&tmp_zip)) else {
            let _ = std::fs::remove_file(to_long(&tmp_zip));
            log("UV 安装后未找到可执行文件");
            return None;
        };
        let mut archive = match zip::ZipArchive::new(f) {
            Ok(a) => a,
            Err(e) => {
                let _ = std::fs::remove_file(to_long(&tmp_zip));
                log(&format!("UV wheel 解包失败: {e}"));
                return None;
            }
        };
        let mut exe_bytes: Option<Vec<u8>> = None;
        let extract = |archive: &mut zip::ZipArchive<std::fs::File>,
                       name: &str,
                       exe_bytes: &mut Option<Vec<u8>>| {
            if let Ok(mut entry) = archive.by_name(name) {
                let mut buf = Vec::new();
                if entry.read_to_end(&mut buf).is_ok() && !buf.is_empty() {
                    *exe_bytes = Some(buf);
                }
            }
        };
        for cand in Self::exe_candidates() {
            extract(&mut archive, cand, &mut exe_bytes);
            if exe_bytes.is_some() {
                break;
            }
        }
        if exe_bytes.is_none() {
            // 新版 wheel exe 在 `uv-<ver>.data/scripts/`：静态候选覆盖不了，按基名兜底扫描
            let fallback = archive
                .file_names()
                .find(|n| {
                    n.rsplit('/')
                        .next()
                        .is_some_and(|b| b.eq_ignore_ascii_case("uv.exe"))
                })
                .map(str::to_string);
            if let Some(n) = fallback {
                extract(&mut archive, &n, &mut exe_bytes);
            }
        }
        let _ = std::fs::remove_file(to_long(&tmp_zip));
        let Some(exe_bytes) = exe_bytes else {
            log("UV 安装后未找到可执行文件");
            return None;
        };
        let dest = self.runtime_dir.join("uv.exe");
        if std::fs::write(to_long(&dest), exe_bytes).is_err() {
            log("UV 安装失败: 写入失败");
            return None;
        }
        self.invalidate_uv_which();
        Some(dest)
    }

    /// 下载 wheel 到临时文件：完整性（Content-Length）+ zip 魔数双重校验（独立 300s 超时）。
    fn download_wheel_to(
        &self,
        client: &reqwest::blocking::Client,
        wheel_url: &str,
        tmp_zip: &Path,
        stop: Option<&dyn CancelFlag>,
    ) -> Result<(), String> {
        debug!("UV wheel URL: {wheel_url}");
        let resp = client
            .get(wheel_url)
            .timeout(Duration::from_secs(300))
            .send()
            .map_err(|e| e.to_string())?;
        let total = resp.content_length().unwrap_or(0);
        let mut file = std::fs::File::create(to_long(tmp_zip)).map_err(|e| e.to_string())?;
        let mut reader = resp;
        let mut buf = [0u8; 64 * 1024];
        let mut downloaded: u64 = 0;
        let mut magic: Option<[u8; 4]> = None;
        loop {
            if let Some(s) = stop
                && s.is_cancelled()
            {
                let _ = std::fs::remove_file(to_long(tmp_zip));
                return Err("已取消".to_string());
            }
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    use std::io::Write;
                    if file.write_all(&buf[..n]).is_err() {
                        let _ = std::fs::remove_file(to_long(tmp_zip));
                        return Err("写入失败".to_string());
                    }
                    if magic.is_none() {
                        let mut m = [0u8; 4];
                        let take = n.min(4);
                        m[..take].copy_from_slice(&buf[..take]);
                        magic = Some(m);
                    }
                    downloaded += n as u64;
                }
                Err(e) => {
                    let _ = std::fs::remove_file(to_long(tmp_zip));
                    return Err(format!("{e}（已收 {downloaded}/{total} 字节）"));
                }
            }
        }
        drop(file);
        // 字节数不足 Content-Length → 连接中断（截断 zip 无 EOCD，解包必失败）
        if total > 0 && downloaded < total {
            let _ = std::fs::remove_file(to_long(tmp_zip));
            return Err(format!("下载不完整（{downloaded}/{total} 字节），连接中断"));
        }
        // zip 魔数：非 PK 头说明拿到的是错误页/拦截页而非 wheel
        if magic != Some([0x50, 0x4b, 0x03, 0x04]) {
            let _ = std::fs::remove_file(to_long(tmp_zip));
            return Err(format!(
                "下载内容非 zip（头 {:02x?}，{downloaded} 字节，URL: {wheel_url}）",
                magic.unwrap_or([0; 4])
            ));
        }
        Ok(())
    }

    /// 清理 UV 包缓存：`uv cache clean` 失败则直接清目录（Python 对位）。
    pub fn clean_uv_cache(&self, log_fn: Option<&dyn Fn(&str)>) -> UvActionResult {
        let log = |msg: &str| {
            if let Some(f) = log_fn {
                f(msg);
            }
        };
        if !self.cache_dir.is_dir() {
            return action_ok("缓存目录不存在，无需清理");
        }
        let mut cleaned = false;
        if let Some(uv) = self.find_uv() {
            let (rc, _, _) = run_subprocess(
                &[
                    uv.to_string_lossy().to_string(),
                    "cache".into(),
                    "clean".into(),
                ],
                UV_TIMEOUT_SEC,
                &self.cache_dir,
            );
            cleaned = rc == 0;
        }
        if !cleaned {
            let _ = force_rmtree(&self.cache_dir);
            let _ = std::fs::create_dir_all(to_long(&self.cache_dir));
        }
        log("已清理 UV 包缓存");
        action_ok("已清理 UV 包缓存")
    }

    /// 卸载 UV：删除整个 UV-Tool/（含缓存）。
    pub fn uninstall_uv(&self, log_fn: Option<&dyn Fn(&str)>) -> UvActionResult {
        let log = |msg: &str| {
            if let Some(f) = log_fn {
                f(msg);
            }
        };
        if !self.runtime_dir.exists() {
            return action_ok("UV-Tool 不存在，无需卸载");
        }
        match force_rmtree(&self.runtime_dir) {
            Ok(()) => {
                self.invalidate_uv_which();
                log("已卸载 UV（UV-Tool 已删除）");
                action_ok("已卸载 UV 并清理缓存")
            }
            Err(e) => action_err(format!("卸载失败: {e}")),
        }
    }

    /// 获取 UV 包管理工具状态（B 层契约：键序 installed→in_runtime→uv_path→runtime_dir）。
    pub fn get_uv_status(&self) -> UvStatus {
        let uv = self.find_uv();
        let in_runtime = uv
            .as_ref()
            .map(|p| {
                // Python 对位 Path(uv).resolve().is_relative_to(runtime.resolve())
                let abs = to_long(p);
                abs.starts_with(to_long(&self.runtime_dir))
            })
            .unwrap_or(false);
        UvStatus {
            installed: uv.is_some(),
            in_runtime,
            uv_path: uv
                .as_ref()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default(),
            runtime_dir: self.runtime_dir.to_string_lossy().to_string(),
        }
    }
}

/// `get_uv_status` 返回结构。
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct UvStatus {
    pub installed: bool,
    pub in_runtime: bool,
    pub uv_path: String,
    pub runtime_dir: String,
}

fn to_long(p: &Path) -> PathBuf {
    hammy_engine::utils::to_long_path(p)
}

/// Python `text=True`（universal newlines）的整段译文：`\r\n`/孤立 `\r`/`\n` 一律译为 `\n`。
fn universal_newlines(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                out.push('\n');
            }
            other => out.push(other),
        }
    }
    out
}

/// 注入 UV_CACHE_DIR 的子进程环境（Python `_subprocess_env`：继承 + 注入）。
fn subprocess_env(cmd: &mut Command, cache_dir: &Path) {
    cmd.env("UV_CACHE_DIR", cache_dir);
}

/// 终止后读取退出码（已完成取实际退出码，取不到回 -1）。
fn exit_code_after_terminate(child: &Arc<Mutex<Child>>) -> i32 {
    child
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .try_wait()
        .ok()
        .flatten()
        .and_then(|s| s.code())
        .unwrap_or(-1)
}

fn terminate_proc(child: &Arc<Mutex<Child>>, wait_sec: f64) {
    // Python `_terminate_proc` 对位：Windows 优先 taskkill /T /F 杀进程树
    //（防 uv/pip 孙进程孤儿化）；spawn 失败回退 kill 循环。
    #[cfg(windows)]
    {
        let pid = child.lock().unwrap_or_else(|e| e.into_inner()).id();
        let mut tk = Command::new("taskkill");
        tk.args(["/T", "/F", "/PID", &pid.to_string()]);
        use std::os::windows::process::CommandExt;
        tk.creation_flags(CREATE_NO_WINDOW);
        tk.stdout(Stdio::null()).stderr(Stdio::null());
        // taskkill 执行完成即返回；仅 spawn 失败才回退
        if tk.status().is_ok() {
            return;
        }
    }
    let deadline = Instant::now() + Duration::from_secs_f64(wait_sec.max(0.0));
    loop {
        let done = {
            let mut c = child.lock().unwrap_or_else(|e| e.into_inner());
            let _ = c.kill();
            matches!(c.try_wait(), Ok(Some(_)) | Err(_))
        };
        if done || Instant::now() > deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// 运行子进程并返回 (returncode, stdout, stderr)；超时/异常返回 -1，输出按 utf-8 replace 解码。
pub fn run_subprocess(cmd: &[String], timeout: f64, cache_dir: &Path) -> (i32, String, String) {
    let Some((prog, args)) = cmd.split_first() else {
        return (RC_TIMEOUT, String::new(), "empty command".into());
    };
    let mut command = Command::new(prog);
    apply_python_utf8_env(&mut command);
    command
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    subprocess_env(&mut command, cache_dir);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = match command.spawn() {
        Ok(c) => c,
        Err(e) => return (RC_TIMEOUT, String::new(), e.to_string()),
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
    let key = register_subprocess(&child);
    let deadline = Instant::now() + Duration::from_secs_f64(timeout.max(0.0));
    let mut rc: Option<i32> = None;
    let mut timed_out = false;
    loop {
        let done = child
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .try_wait()
            .ok()
            .flatten();
        match done {
            Some(code) => {
                rc = Some(code.code().unwrap_or(-1));
                break;
            }
            None => {
                if Instant::now() > deadline {
                    terminate_proc(&child, 3.0);
                    timed_out = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
    unregister_subprocess(key);
    if timed_out {
        // Python 对位 `return -1, "", "超时"`
        return (RC_TIMEOUT, String::new(), "超时".to_string());
    }
    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    // Python text=True：communicate 返回的 stdout/stderr 已做 universal newlines
    (
        rc.unwrap_or(RC_TIMEOUT),
        universal_newlines(&stdout),
        universal_newlines(&stderr),
    )
}
/// 子进程统一环境补丁：注入 PYTHONUTF8=1 + PYTHONIOENCODING=utf-8
///（中文 Windows 子进程默认按 GBK 写 stdout，Rust 读端 UTF-8 解码会乱码）。
pub fn apply_python_utf8_env(cmd: &mut Command) {
    cmd.env("PYTHONUTF8", "1");
    cmd.env("PYTHONIOENCODING", "utf-8");
}

/// 运行子进程，实时逐行推送输出（stderr 并入）到 log_fn。返回 (returncode, 全部stdout)。
/// `idle_hint`：长时间无输出时周期性提示（用于大文件下载）。
pub fn run_subprocess_streaming(
    cmd: &[String],
    timeout: f64,
    log_fn: Option<&dyn Fn(&str)>,
    stop: Option<&dyn CancelFlag>,
    cache_dir: &Path,
    idle_hint: Option<&str>,
) -> (i32, String) {
    let Some((prog, args)) = cmd.split_first() else {
        return (RC_TIMEOUT, String::new());
    };
    let mut command = Command::new(prog);
    apply_python_utf8_env(&mut command);
    command
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    subprocess_env(&mut command, cache_dir);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = match command.spawn() {
        Ok(c) => c,
        Err(e) => {
            if let Some(f) = log_fn {
                f(&format!("启动失败: {e}"));
            }
            return (RC_TIMEOUT, String::new());
        }
    };
    let stdout_pipe: Option<Box<dyn std::io::Read + Send>> =
        child.stdout.take().map(|p| Box::new(p) as _);
    let stderr_pipe: Option<Box<dyn std::io::Read + Send>> =
        child.stderr.take().map(|p| Box::new(p) as _);
    let child = Arc::new(Mutex::new(child));
    let key = register_subprocess(&child);
    let (tx, rx) = mpsc::channel::<Option<String>>();
    // Python 对位 stderr=subprocess.STDOUT：stderr 并入同一输出流（两根管道必须
    // 排空，否则子进程写满管道缓冲后永久阻塞）；EOF 哨兵由最后读完的线程发出。
    let pending = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(2));
    for pipe in [stdout_pipe, stderr_pipe] {
        let tx = tx.clone();
        let pending = std::sync::Arc::clone(&pending);
        std::thread::spawn(move || {
            if let Some(p) = pipe {
                // Python text=True 的 `for line in p.stdout` 对位
                let mut reader = LineReader::new(p);
                while let Some(line) = reader.next_line() {
                    if tx.send(Some(line)).is_err() {
                        break;
                    }
                }
            }
            if pending.fetch_sub(1, std::sync::atomic::Ordering::SeqCst) == 1 {
                let _ = tx.send(None); // 双管道 EOF 哨兵
            }
        });
    }

    let mut lines: Vec<String> = Vec::new();
    let deadline = Instant::now() + Duration::from_secs_f64(timeout.max(0.0));
    let mut last_out = Instant::now();
    let mut next_hint = last_out + Duration::from_secs_f64(IDLE_LOG_SEC);
    let mut rc: Option<i32> = None;
    loop {
        if let Some(s) = stop
            && s.is_cancelled()
        {
            terminate_proc(&child, 1.0);
            rc = Some(RC_CANCEL);
            break;
        }
        if Instant::now() > deadline {
            terminate_proc(&child, 3.0);
            if let Some(f) = log_fn {
                f("操作超时");
            }
            rc = Some(RC_TIMEOUT);
            break;
        }
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(Some(line)) => {
                last_out = Instant::now();
                next_hint = last_out + Duration::from_secs_f64(IDLE_LOG_SEC);
                if !line.trim().is_empty()
                    && let Some(f) = log_fn
                {
                    f(line.trim_end());
                }
                lines.push(line);
            }
            Ok(None) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let now = Instant::now();
                if let Some(hint) = idle_hint
                    && let Some(f) = log_fn
                    && now >= next_hint
                {
                    f(&format!(
                        "  {hint}（已等待 {} 秒）",
                        now.duration_since(last_out).as_secs()
                    ));
                    next_hint = now + Duration::from_secs_f64(IDLE_LOG_SEC);
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    if rc.is_none() {
        // 管道 EOF 后等进程收尾（Python p.wait(timeout=10) 对位）
        let grace = Instant::now() + Duration::from_secs(10);
        loop {
            let done = child
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_wait()
                .ok()
                .flatten();
            match done {
                Some(code) => {
                    rc = Some(code.code().unwrap_or(-1));
                    break;
                }
                None => {
                    if Instant::now() > grace {
                        terminate_proc(&child, 3.0);
                        rc = Some(exit_code_after_terminate(&child));
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        }
    }
    unregister_subprocess(key);
    (rc.unwrap_or(-1), lines.concat())
}

/// 测试 seam：venv 内 `python -c` 执行（params 序列化为临时 JSON 作为 argv[1]，
/// sys.argv 协议与 Python 等价；生产走 [`run_venv_script_file`]）。
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn run_venv_script(
    venv_dir: &Path,
    script: &str,
    params: &serde_json::Value,
    timeout: f64,
    stop: Option<&dyn CancelFlag>,
    on_line: Option<&dyn Fn(&str)>,
) -> (i32, String, String) {
    let py = venv_python_path(venv_dir);
    if !py.is_file() {
        return (
            RC_TIMEOUT,
            String::new(),
            format!("模块环境不存在: {}", py.display()),
        );
    }
    run_venv_core(
        &py,
        vec!["-c".to_string(), script.to_string()],
        params,
        timeout,
        stop,
        on_line,
    )
}

/// venv 内按文件路径执行脚本（Python `run_venv_script` Path 分支对位）。
#[allow(clippy::too_many_arguments)]
pub fn run_venv_script_file(
    venv_dir: &Path,
    script_path: &Path,
    params: &serde_json::Value,
    timeout: f64,
    stop: Option<&dyn CancelFlag>,
    on_line: Option<&dyn Fn(&str)>,
) -> (i32, String, String) {
    let py = venv_python_path(venv_dir);
    if !py.is_file() {
        return (
            RC_TIMEOUT,
            String::new(),
            format!("模块环境不存在: {}", py.display()),
        );
    }
    run_venv_core(
        &py,
        vec![script_path.to_string_lossy().to_string()],
        params,
        timeout,
        stop,
        on_line,
    )
}

/// venv 脚本执行公共主体（`script_args` 为 python 与 params.json 之间的参数）。
#[allow(clippy::too_many_arguments)]
fn run_venv_core(
    py: &Path,
    script_args: Vec<String>,
    params: &serde_json::Value,
    timeout: f64,
    stop: Option<&dyn CancelFlag>,
    on_line: Option<&dyn Fn(&str)>,
) -> (i32, String, String) {
    let params_path = match tempfile::Builder::new()
        .prefix("modjob_")
        .suffix(".json")
        .tempfile()
    {
        Ok(t) => t,
        Err(e) => return (RC_TIMEOUT, String::new(), format!("参数文件写入失败: {e}")),
    };
    let params_path_str = params_path.path().to_string_lossy().to_string();
    if let Err(e) = std::fs::write(
        params_path.path(),
        serde_json::to_string(params).unwrap_or_default(),
    ) {
        return (RC_TIMEOUT, String::new(), format!("参数文件写入失败: {e}"));
    }
    // NamedTempFile 守卫持有至函数返回（Python finally unlink 对位）

    let mut command = Command::new(py);
    apply_python_utf8_env(&mut command);
    command
        .args(&script_args)
        .arg(&params_path_str)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = match command.spawn() {
        Ok(c) => c,
        Err(e) => return (RC_TIMEOUT, String::new(), format!("启动失败: {e}")),
    };
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let child = Arc::new(Mutex::new(child));
    let key = register_subprocess(&child);

    let (out_tx, out_rx) = mpsc::channel::<Option<String>>();
    let err_buf: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
    std::thread::spawn(move || {
        if let Some(p) = stdout_pipe {
            let mut reader = LineReader::new(p);
            while let Some(line) = reader.next_line() {
                if out_tx.send(Some(line)).is_err() {
                    break;
                }
            }
        }
        let _ = out_tx.send(None);
    });
    {
        let err_buf = err_buf.clone();
        std::thread::spawn(move || {
            if let Some(p) = stderr_pipe {
                let mut reader = LineReader::new(p);
                while let Some(line) = reader.next_line() {
                    let mut buf = err_buf.lock().unwrap_or_else(|e| e.into_inner());
                    buf.push_back(line.trim_end().to_string());
                    if buf.len() > 200 {
                        buf.pop_front();
                    }
                }
            }
        });
    }

    let mut last_line = String::new();
    let deadline = Instant::now() + Duration::from_secs_f64(timeout.max(0.0));
    let mut rc: Option<i32> = None;
    loop {
        if let Some(s) = stop
            && s.is_cancelled()
        {
            terminate_proc(&child, 1.0);
            rc = Some(RC_CANCEL);
            break;
        }
        if Instant::now() > deadline {
            terminate_proc(&child, 3.0);
            rc = Some(RC_TIMEOUT);
            break;
        }
        match out_rx.recv_timeout(Duration::from_millis(250)) {
            Ok(Some(line)) => {
                last_line = line.trim_end_matches('\n').to_string();
                if let Some(f) = on_line {
                    f(&last_line);
                }
            }
            Ok(None) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    if rc.is_none() {
        let grace = Instant::now() + Duration::from_secs(10);
        loop {
            let done = child
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_wait()
                .ok()
                .flatten();
            match done {
                Some(code) => {
                    rc = Some(code.code().unwrap_or(-1));
                    break;
                }
                None => {
                    if Instant::now() > grace {
                        terminate_proc(&child, 3.0);
                        rc = Some(exit_code_after_terminate(&child));
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        }
    }
    unregister_subprocess(key);
    drop(params_path); // finally unlink 对位
    let err_tail: Vec<String> = {
        let buf = err_buf.lock().unwrap_or_else(|e| e.into_inner());
        buf.iter().rev().take(20).rev().cloned().collect()
    };
    (rc.unwrap_or(-1), last_line, err_tail.join("\n"))
}

/// Python 对位 `venv_python_path`。
pub fn venv_python_path(venv_dir: &Path) -> PathBuf {
    venv_dir.join("Scripts").join("python.exe")
}

/// 逐行读取器：Python `text=True`（universal newlines）管道对位；无效 UTF-8 按 replace。
struct LineReader<R: Read> {
    pipe: R,
    /// `\r` 行尾回读的下一个字节（判定 `\r\n` 与孤立 `\r`）
    pending: Option<u8>,
}

impl<R: Read> LineReader<R> {
    fn new(pipe: R) -> Self {
        Self {
            pipe,
            pending: None,
        }
    }

    fn next_byte(&mut self) -> Option<u8> {
        match self.pending.take() {
            Some(b) => Some(b),
            None => {
                let mut b = [0u8; 1];
                match self.pipe.read(&mut b) {
                    Ok(1) => Some(b[0]),
                    _ => None, // EOF / 错误均按行边界结束
                }
            }
        }
    }

    fn next_line(&mut self) -> Option<String> {
        let mut line: Vec<u8> = Vec::new();
        loop {
            match self.next_byte() {
                None => break,
                Some(b'\n') => {
                    line.push(b'\n');
                    return Some(String::from_utf8_lossy(&line).into_owned());
                }
                Some(b'\r') => {
                    // \r\n → \n；孤立 \r → \n（universal newlines）
                    match self.next_byte() {
                        Some(b'\n') => {}
                        other => self.pending = other,
                    }
                    line.push(b'\n');
                    return Some(String::from_utf8_lossy(&line).into_owned());
                }
                Some(b) => line.push(b),
            }
        }
        if line.is_empty() {
            None
        } else {
            // EOF 尾行无行尾符：Python 同样原样产出
            Some(String::from_utf8_lossy(&line).into_owned())
        }
    }
}

// ═══ 测试 ═════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    /// ensure_uv 的 JSON API URL：/simple 索引 URL 剥段后拼 /pypi/uv/json
    #[test]
    fn uv_wheel_sources_chain() {
        // 用户所选（nju）→ tuna → aliyun → sjtu → 官方 JSON 兜底
        assert_eq!(
            UvEnv::uv_wheel_sources("https://mirrors.nju.edu.cn/pypi/web/simple"),
            vec![
                "https://mirrors.nju.edu.cn/pypi/web/simple/uv/",
                "https://pypi.tuna.tsinghua.edu.cn/simple/uv/",
                "https://mirrors.aliyun.com/pypi/simple/uv/",
                "https://mirror.sjtu.edu.cn/pypi/web/simple/uv/",
                "https://pypi.org/pypi/uv/json",
            ]
        );
        // 所选即回退成员时去重，不重复出现
        let sjtu = UvEnv::uv_wheel_sources("https://mirror.sjtu.edu.cn/pypi/web/simple");
        let count = sjtu
            .iter()
            .filter(|u| u.contains("mirror.sjtu.edu.cn"))
            .count();
        assert_eq!(count, 1);
        assert_eq!(sjtu.last().unwrap(), "https://pypi.org/pypi/uv/json");
    }

    #[test]
    fn pypi_meta_url_strips_simple() {
        assert_eq!(
            UvEnv::pypi_meta_url("https://pypi.org/simple"),
            "https://pypi.org/pypi/uv/json"
        );
        assert_eq!(
            UvEnv::pypi_meta_url("https://pypi.org/simple/"),
            "https://pypi.org/pypi/uv/json"
        );
        assert_eq!(
            UvEnv::pypi_meta_url("https://mirror.sjtu.edu.cn/pypi/web/simple"),
            "https://mirror.sjtu.edu.cn/pypi/web/pypi/uv/json"
        );
    }

    /// find_uv：runtime 目录优先，随后 PATH；invalidate 后重新扫描。
    #[test]
    fn find_uv_prefers_runtime_dir() {
        let d = tempfile::tempdir().unwrap();
        let env = UvEnv::new(d.path());
        std::fs::create_dir_all(d.path().join("UV-Tool")).unwrap();
        std::fs::write(d.path().join("UV-Tool").join("uv.exe"), b"fake").unwrap();
        let found = env.find_uv().unwrap();
        assert!(found.to_string_lossy().contains("UV-Tool"));
        assert!(env.get_uv_status().in_runtime);
        assert!(env.get_uv_status().installed);
    }

    /// get_uv_status 未安装形态。
    #[test]
    fn uv_status_not_installed() {
        let d = tempfile::tempdir().unwrap();
        let env = UvEnv::new(&d.path().join("nonexistent-app"));
        let s = env.get_uv_status();
        assert_eq!(
            s.runtime_dir,
            d.path()
                .join("nonexistent-app")
                .join("UV-Tool")
                .to_string_lossy()
        );
        // installed 取决于系统是否有 uv；in_runtime 必为 false（PATH 命中的不在本 runtime）
        assert!(!s.in_runtime);
    }

    /// wheel JSON 解析：取 win_amd64 wheel 的 URL。
    #[test]
    fn wheel_json_parsing() {
        let d = tempfile::tempdir().unwrap();
        let env = UvEnv::new(d.path());
        let body = serde_json::json!({
            "urls": [
                {"filename": "uv-0.9.0-py3-none-macosx.whl", "url": "https://x/uv-macos.whl"},
                {"filename": "uv-0.9.0-py3-none-win_amd64.whl", "url": "https://x/uv-win.whl"},
                {"filename": "uv-0.9.0.tar.gz", "url": "https://x/uv.tar.gz"},
            ]
        })
        .to_string();
        assert_eq!(
            env.uv_from_wheel_json(&body).as_deref(),
            Some("https://x/uv-win.whl")
        );
        assert_eq!(env.uv_from_wheel_json("{}"), None);
    }

    /// simple 索引解析回归锁。
    #[test]
    fn uv_simple_index_parsing() {
        let d = tempfile::tempdir().unwrap();
        let env = UvEnv::new(d.path());
        let page = "https://mirror.sjtu.edu.cn/pypi/web/simple/uv/";
        let html = concat!(
            r#"<a href="../../packages/uv-0.5.9-py3-none-win_amd64.whl#sha256=abc">uv-0.5.9-py3-none-win_amd64.whl</a><br/>"#,
            r#"<a href="https://files.example.org/uv-0.5.11-py3-none-manylinux.whl">uv-0.5.11-py3-none-manylinux.whl</a><br/>"#,
            r#"<a href="../../packages/uv-0.5.11-py3-none-win_amd64.whl#sha256=def">uv-0.5.11-py3-none-win_amd64.whl</a><br/>"#,
            r#"<a href="../../packages/uv-0.5.10.tar.gz">uv-0.5.10.tar.gz</a>"#,
        );
        assert_eq!(
            env.uv_from_simple_index(html, page).as_deref(),
            Some("https://mirror.sjtu.edu.cn/pypi/web/packages/uv-0.5.11-py3-none-win_amd64.whl")
        );
        let html2 = r#"<a href="x">uv-0.5.11-py3-none-manylinux.whl</a>"#;
        assert_eq!(env.uv_from_simple_index(html2, page), None);
        // 版本比较为数值序
        assert_eq!(
            UvEnv::wheel_version("uv-0.5.9-py3-none-win_amd64.whl"),
            (0, 5, 9)
        );
        assert_eq!(
            UvEnv::wheel_version("uv-0.5.11-py3-none-win_amd64.whl"),
            (0, 5, 11)
        );
    }

    /// 【诊断·手动】真实网络链路跑 ensure_uv 全流程（`cargo test -p hammy-infra uv_ensure_real_network -- --ignored --nocapture`）。
    #[test]
    #[ignore]
    fn uv_ensure_real_network() {
        let d = tempfile::tempdir().unwrap();
        let env = UvEnv::new(d.path());
        let r = env.ensure_uv(
            "https://mirror.sjtu.edu.cn/pypi/web/simple",
            Some(&|m: &str| println!("LOG: {m}")),
            None,
        );
        println!("ensure_uv -> {:?}", r);
        assert!(r.is_some(), "真实网络下 UV 安装应成功");
    }

    /// run_subprocess：真实命令跑通（Windows cmd echo）。
    #[test]
    fn run_subprocess_echo() {
        let d = tempfile::tempdir().unwrap();
        let (rc, stdout, _stderr) = run_subprocess(
            &["cmd".into(), "/c".into(), "echo hello".into()],
            30.0,
            d.path(),
        );
        assert_eq!(rc, 0, "stderr: {_stderr}");
        assert!(stdout.trim().contains("hello"), "stdout: {stdout}");
    }

    /// run_subprocess 超时 → RC_TIMEOUT，stderr 为字面 "超时"（Python 对位）。
    #[test]
    fn run_subprocess_timeout() {
        let d = tempfile::tempdir().unwrap();
        let (rc, stdout, stderr) = run_subprocess(
            &["ping".into(), "-n".into(), "30".into(), "127.0.0.1".into()],
            1.0,
            d.path(),
        );
        assert_eq!(rc, RC_TIMEOUT);
        assert_eq!(stdout, "");
        assert_eq!(stderr, "超时");
    }

    /// run_subprocess_streaming：逐行推送 + 全量 stdout 拼接。
    #[test]
    fn streaming_collects_lines() {
        let d = tempfile::tempdir().unwrap();
        let lines: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let log_fn = |s: &str| lines.lock().unwrap().push(s.to_string());
        let (rc, all) = run_subprocess_streaming(
            &["cmd".into(), "/c".into(), "echo line1 & echo line2".into()],
            30.0,
            Some(&log_fn),
            None,
            d.path(),
            None,
        );
        assert_eq!(rc, 0);
        assert!(all.contains("line1") && all.contains("line2"), "all: {all}");
        let pushed = lines.lock().unwrap();
        assert!(pushed.iter().any(|l| l.contains("line1")));
        assert!(pushed.iter().any(|l| l.contains("line2")));
    }

    /// streaming 取消 → RC_CANCEL。
    #[test]
    fn streaming_cancel() {
        let d = tempfile::tempdir().unwrap();
        let flag = Arc::new(hammy_engine::similarity::AtomicCancel::new());
        let f2 = flag.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(500));
            f2.cancel();
        });
        let (rc, _) = run_subprocess_streaming(
            &["ping".into(), "-n".into(), "30".into(), "127.0.0.1".into()],
            60.0,
            None,
            Some(flag.as_ref()),
            d.path(),
            None,
        );
        assert_eq!(rc, RC_CANCEL);
    }

    /// run_venv_script：venv 不存在 → 错误文案对位。
    #[test]
    fn venv_script_missing_env() {
        let d = tempfile::tempdir().unwrap();
        let (rc, last, err) = run_venv_script(
            &d.path().join("nope"),
            "print('x')",
            &serde_json::json!({}),
            30.0,
            None,
            None,
        );
        assert_eq!(rc, -1);
        assert_eq!(last, "");
        assert!(err.starts_with("模块环境不存在:"), "err: {err}");
    }

    /// run_venv_script：真实 python -c（系统 Python 存在时执行内联脚本）。
    #[test]
    fn venv_script_real_python() {
        // 用系统 python 构造"伪 venv"：Scripts/python.exe 硬链接到系统 python
        let Ok(py) = which::which("python") else {
            eprintln!("系统无 python，跳过");
            return;
        };
        let d = tempfile::tempdir().unwrap();
        let scripts = d.path().join("Scripts");
        std::fs::create_dir_all(&scripts).unwrap();
        let py_copy = scripts.join("python.exe");
        // 硬链接而非复制（复制缺同目录 DLL 无法启动）；跨盘/权限不足则跳过
        if std::fs::hard_link(&py, &py_copy).is_err() {
            eprintln!("无法创建 python.exe 硬链接（跨盘/权限），跳过");
            return;
        }
        let params = serde_json::json!({"hello": "world"});
        let (rc, last, _err) = run_venv_script(
            d.path(),
            "import sys, json; print(json.dumps({'got': sys.argv[1]}))",
            &params,
            30.0,
            None,
            None,
        );
        assert_eq!(rc, 0, "err: {_err}");
        assert!(last.contains(r#""got""#), "last: {last}");
    }

    /// venv_python_path：Windows 布局。
    #[test]
    fn venv_python_path_layout() {
        assert_eq!(
            venv_python_path(Path::new("C:/venv")),
            Path::new("C:/venv").join("Scripts").join("python.exe")
        );
    }
}
