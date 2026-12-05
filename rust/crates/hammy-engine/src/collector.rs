//! 视频文件发现（Python `batch_rename/collector.py` 对位）。

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use crate::dedup::DUPLICATES_DIR;
use crate::env::{VIDEO_EXTS_AMBIGUOUS, VIDEO_EXTS_CERTAIN};
use crate::utils::{is_junction, normcase_normpath, to_long_path};

/// 扫描时跳过的特殊子目录（_failed 由失败收尾创建，_duplicates 由去重创建）
const _SKIP_DIRS: [&str; 2] = ["_failed", DUPLICATES_DIR];

// ── MPEG-TS 魔数嗅探常量 ──
const _TS_SYNC_BYTE: u8 = 0x47;
const _TS_PACKET_SIZE: usize = 188;
const _TS_M2TS_PACKET_SIZE: usize = 192; // m2ts（BDAV）：每包前 4 字节时间戳
const _TS_SYNC_CHECKS: usize = 4; // 校验前 4 个包的 sync byte

pub fn mpegts_packet_size(path: &str) -> Option<usize> {
    let f = File::open(to_long_path(path)).ok()?;
    let mut header = Vec::new();
    f.take((_TS_M2TS_PACKET_SIZE * _TS_SYNC_CHECKS) as u64)
        .read_to_end(&mut header)
        .ok()?;
    if header.len() >= _TS_PACKET_SIZE * _TS_SYNC_CHECKS
        && (0.._TS_SYNC_CHECKS).all(|i| header[i * _TS_PACKET_SIZE] == _TS_SYNC_BYTE)
    {
        return Some(_TS_PACKET_SIZE);
    }
    if header.len() >= 5 + _TS_M2TS_PACKET_SIZE * (_TS_SYNC_CHECKS - 1)
        && (0.._TS_SYNC_CHECKS).all(|i| header[4 + i * _TS_M2TS_PACKET_SIZE] == _TS_SYNC_BYTE)
    {
        return Some(_TS_M2TS_PACKET_SIZE);
    }
    None
}

/// 读文件头判断是否为 MPEG-TS 视频（含 m2ts 的 192 字节包）。
pub fn is_mpeg_ts(path: &str) -> bool {
    mpegts_packet_size(path).is_some()
}

/// 统一判定某路径是否为可收集的视频文件。
pub fn is_video_file(path: &str) -> bool {
    let ext = Path::new(path)
        .extension()
        .map(|e| e.to_string_lossy().to_string())
        .unwrap_or_default();
    if ext.is_ascii() {
        let table = |t: &[&str]| t.iter().any(|v| v[1..].eq_ignore_ascii_case(&ext));
        if table(VIDEO_EXTS_CERTAIN) {
            return true;
        }
        if table(VIDEO_EXTS_AMBIGUOUS) {
            return is_mpeg_ts(path);
        }
        return false;
    }
    let ext = format!(".{}", ext.to_lowercase());
    if VIDEO_EXTS_CERTAIN.contains(&ext.as_str()) {
        return true;
    }
    if VIDEO_EXTS_AMBIGUOUS.contains(&ext.as_str()) {
        return is_mpeg_ts(path);
    }
    false
}

/// Python `str(Path(s))` 入口归一对位：/ → \、折叠空段与 "." 段、去尾随分隔符
/// （盘符/UNC 根形态保留）、空串 → "."。
pub fn py_norm_input(s: &str) -> String {
    let t = s.replace('/', "\\");
    if t.is_empty() {
        return ".".to_string();
    }
    if t.starts_with("\\\\.\\") {
        // 设备路径：PureWindowsPath 不做任何折叠
        return t;
    }
    // 剥根前缀：UNC（\\server\share[\]）、盘符（X:[\]）、单个 \、否则无根
    let bytes = t.as_bytes();
    let root_len = if bytes.starts_with(b"\\\\") {
        match t[2..].find('\\') {
            Some(i) => match t[2 + i + 1..].find('\\') {
                Some(j) => 2 + i + 1 + j + 1,
                None => t.len(),
            },
            None => t.len(),
        }
    } else if t.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        if t.len() >= 3 && bytes[2] == b'\\' {
            3
        } else {
            2
        }
    } else if bytes[0] == b'\\' {
        1
    } else {
        0
    };
    let (root, rest) = t.split_at(root_len);
    let mut parts: Vec<&str> = Vec::new();
    for seg in rest.split('\\') {
        if !seg.is_empty() && seg != "." {
            parts.push(seg);
        }
    }
    if parts.is_empty() {
        if root.is_empty() {
            return ".".to_string();
        }
        // 裸 UNC 共享根（\\server\share）补尾分隔；其余根形态原样保留
        if root.starts_with("\\\\")
            && !root.ends_with('\\')
            && root[2..].matches('\\').count() == 1
        {
            return format!("{root}\\");
        }
        return root.to_string();
    }
    // 接段：无根直接接；根以分隔符结尾或盘符相对形态（X:）直接接；裸 UNC 共享根补分隔
    if root.is_empty()
        || root.ends_with('\\')
        || (root.len() == 2 && root.as_bytes()[1] == b':')
    {
        return format!("{root}{}", parts.join("\\"));
    }
    format!("{root}\\{}", parts.join("\\"))
}

/// 视频收集器（Python `VideoCollector` 静态方法对位）。
pub struct VideoCollector;

impl VideoCollector {
    pub fn collect(paths: &[String]) -> Vec<String> {
        let mut videos: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for path_str in paths {
            let path_str = py_norm_input(path_str);
            let p = Path::new(&path_str);
            if p.is_file() && is_video_file(&path_str) {
                if seen.insert(normcase_normpath(&path_str)) {
                    videos.push(path_str.clone());
                }
            } else if p.is_dir() {
                walk_dir(&path_str, &mut videos, &mut seen);
            }
        }
        videos
    }
}

/// ntpath.join(root, name) 窄版复刻：按 root 结尾形态决定是否补分隔符（Python 对位）。
fn py_join(root: &str, name: &str) -> String {
    if root.is_empty() {
        return name.to_string();
    }
    match root.chars().last() {
        Some('\\') | Some('/') | Some(':') => format!("{root}{name}"),
        _ => format!("{root}\\{name}"),
    }
}

/// ntpath.basename 窄版复刻：剥 UNC/盘符前缀取尾段；结尾为分隔符 → 空串（Python 对位）。
fn py_basename(path: &str) -> &str {
    // UNC：需要 server、share 两段；不足两段时整个路径都是前缀 → ''
    let p = if let Some(after) = path.strip_prefix("\\\\") {
        match after.find(['\\', '/']) {
            Some(i) => match after[i + 1..].find(['\\', '/']) {
                Some(j) => &after[i + 1 + j + 1..],
                None => "",
            },
            None => "",
        }
    } else {
        let b = path.as_bytes();
        if b.len() >= 2 && b[1] == b':' && (b[0] as char).is_ascii_alphabetic() {
            &path[2..]
        } else {
            path
        }
    };
    match p.rfind(['\\', '/']) {
        Some(i) => &p[i + 1..],
        None => p,
    }
}

/// Python os.walk 对位（topdown、文件先于子目录并各自排序；junction 递归，真符号链接不递归）。
fn walk_dir(root: &str, videos: &mut Vec<String>, seen: &mut HashSet<String>) {
    // 防御：用户直接传入 _failed/_duplicates 时整个根跳过
    let base = py_basename(root);
    if base.is_ascii() && _SKIP_DIRS.iter().any(|d| d.eq_ignore_ascii_case(base)) {
        return;
    }
    if !base.is_ascii() && _SKIP_DIRS.contains(&base.to_lowercase().as_str()) {
        return;
    }
    // (名, 拼接路径, 真符号链接目录=不递归)
    let mut dirs: Vec<(String, String, bool)> = Vec::new();
    let mut files: Vec<String> = Vec::new();
    let Ok(rd) = fs::read_dir(root) else {
        return; // os.walk 对不可读目录静默跳过
    };
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        let name = entry.file_name().to_string_lossy().to_string();
        let is_link = ft.is_symlink();
        // junction 当普通目录（islink==False）；stat 失败按非目录计（os.walk 语义）
        let junction = is_link && is_junction(entry.path());
        let is_dir = if is_link {
            junction
                || fs::metadata(entry.path())
                    .map(|m| m.is_dir())
                    .unwrap_or(false)
        } else {
            ft.is_dir()
        };
        if is_dir {
            // 真符号链接目录：在 dirs 但不递归（followlinks=False）；junction 递归
            dirs.push((name.clone(), py_join(root, &name), is_link && !junction));
        } else {
            files.push(name);
        }
    }
    dirs.sort_by(|a, b| a.0.cmp(&b.0));
    files.sort();
    for f in &files {
        let full = py_join(root, f);
        if is_video_file(&full) && seen.insert(normcase_normpath(&full)) {
            videos.push(full);
        }
    }
    for (_, d, no_recuse) in dirs {
        if no_recuse {
            continue;
        }
        walk_dir(&d, videos, seen);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Python `str(Path(s))` 归一形态锁定（跳过规则与路径形态依赖此语义）。
    #[test]
    fn py_norm_input_python_reference() {
        let cases = [
            ("D:\\media\\_failed\\", "D:\\media\\_failed"),
            ("D:/media/clip.mp4", "D:\\media\\clip.mp4"),
            ("C:\\", "C:\\"),
            ("C:", "C:"),
            ("C:\\Users\\x", "C:\\Users\\x"),
            ("C:Users", "C:Users"),
            ("\\\\srv\\share\\", "\\\\srv\\share\\"),
            ("//srv/share", "\\\\srv\\share\\"),
            ("\\\\srv\\share\\sub\\", "\\\\srv\\share\\sub"),
            ("\\", "\\"),
            ("\\foo", "\\foo"),
            ("", "."),
            (".", "."),
            ("a\\./b\\", "a\\b"),
            ("..", ".."),
        ];
        for (input, want) in cases {
            assert_eq!(py_norm_input(input), want, "input: {input}");
        }
    }

    struct TempRoot(tempfile::TempDir);

    impl TempRoot {
        fn new() -> Self {
            Self(tempfile::tempdir().unwrap())
        }
        fn path(&self) -> &std::path::Path {
            self.0.path()
        }
        fn touch(&self, names: &[&str]) {
            for n in names {
                let p = self.path().join(n);
                fs::create_dir_all(p.parent().unwrap()).unwrap();
                fs::write(&p, "x").unwrap();
            }
        }
        fn touch_binary(&self, name: &str, content: &[u8]) {
            let p = self.path().join(name);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, content).unwrap();
        }
        fn root_str(&self) -> String {
            self.path().to_string_lossy().to_string()
        }
    }

    fn make_mpeg_ts_header(num_packets: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for _ in 0..num_packets {
            let mut pkt = vec![0x47u8];
            pkt.extend(vec![0u8; 187]);
            out.extend(pkt);
        }
        out
    }

    fn make_typescript_source() -> Vec<u8> {
        b"import { Component } from \"@angular/core\";\n\n@Component({\n  selector: \"app-root\",\n  templateUrl: \"./app.component.html\"\n})\nexport class AppComponent {\n  title = \"my-app\";\n}\n".to_vec()
    }

    fn names_of(result: &[String]) -> Vec<String> {
        result
            .iter()
            .map(|p| {
                Path::new(p)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .to_string()
            })
            .collect()
    }

    fn sorted(mut v: Vec<String>) -> Vec<String> {
        v.sort();
        v
    }

    // ═══ TestCollect（Python tests/test_collector.py 直译）═══

    #[test]
    fn collects_video_files() {
        let t = TempRoot::new();
        t.touch(&["a.mp4", "b.mkv", "c.txt"]);
        let result = VideoCollector::collect(&[t.root_str()]);
        assert_eq!(sorted(names_of(&result)), vec!["a.mp4", "b.mkv"]);
    }

    #[test]
    fn skips_failed_dir() {
        let t = TempRoot::new();
        t.touch(&["ok.mp4", "_failed/bad.mp4"]);
        let result = VideoCollector::collect(&[t.root_str()]);
        assert_eq!(names_of(&result), vec!["ok.mp4"]);
    }

    /// CPython os.walk 真机实证：junction 归 dirnames 且递归；悬空 junction 归 dirnames 不误收。
    #[test]
    #[cfg(windows)]
    fn junction_dirs_recursed_like_os_walk() {
        let t = TempRoot::new();
        t.touch(&["real/inner.mp4"]);
        let link = t.path().join("jlink");
        let target = t.path().join("real");
        let r = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&link)
            .arg(&target)
            .status()
            .unwrap();
        assert!(r.success(), "mklink /J 需要可用的测试环境");
        // 悬空 junction，名字带 .mp4
        let dangling = t.path().join("jdangling.mp4");
        let r = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&dangling)
            .arg(t.path().join("gone"))
            .status()
            .unwrap();
        assert!(r.success());

        assert!(is_junction(&link), "junction 判别");
        assert!(is_junction(&dangling), "悬空 junction 同为 junction");
        assert!(!is_junction(t.path().join("real")), "普通目录不是 junction");

        let result = VideoCollector::collect(&[t.root_str()]);
        // Python os.walk 递归进 junction（dirs 排序 jlink < real）；悬空 junction 不误收
        assert_eq!(
            result,
            vec![
                t.path()
                    .join("jlink")
                    .join("inner.mp4")
                    .to_string_lossy()
                    .into_owned(),
                t.path()
                    .join("real")
                    .join("inner.mp4")
                    .to_string_lossy()
                    .into_owned(),
            ]
        );
    }

    #[test]
    fn dedup_overlapping_paths() {
        let t = TempRoot::new();
        t.touch(&["sub/v.mp4"]);
        let result = VideoCollector::collect(&[
            t.root_str(),
            t.path().join("sub").to_string_lossy().to_string(),
        ]);
        assert_eq!(result.len(), 1);
    }

    #[test]
    fn single_file_input() {
        let t = TempRoot::new();
        t.touch(&["movie.avi"]);
        let result =
            VideoCollector::collect(&[t.path().join("movie.avi").to_string_lossy().to_string()]);
        assert_eq!(result.len(), 1);
        assert_eq!(Path::new(&result[0]).file_name().unwrap(), "movie.avi");
    }

    #[test]
    fn non_video_file_ignored() {
        let t = TempRoot::new();
        t.touch(&["readme.txt", "photo.jpg"]);
        let result = VideoCollector::collect(&[
            t.path().join("readme.txt").to_string_lossy().to_string(),
            t.path().join("photo.jpg").to_string_lossy().to_string(),
        ]);
        assert_eq!(result, Vec::<String>::new());
    }

    // ── .ts 歧义扩展名过滤 ──

    #[test]
    fn is_mpeg_ts_detects_sync_byte_alignment() {
        let t = TempRoot::new();
        let p = t.path().join("real.ts");
        fs::write(&p, make_mpeg_ts_header(6)).unwrap();
        assert!(is_mpeg_ts(&p.to_string_lossy()));
    }

    #[test]
    fn is_mpeg_ts_rejects_typescript_source() {
        let t = TempRoot::new();
        let p = t.path().join("app.component.ts");
        fs::write(&p, make_typescript_source()).unwrap();
        assert!(!is_mpeg_ts(&p.to_string_lossy()));
    }

    #[test]
    fn is_mpeg_ts_rejects_too_small_file() {
        let t = TempRoot::new();
        let p = t.path().join("tiny.ts");
        let mut content = vec![0x47u8];
        content.extend(vec![0u8; 10]);
        fs::write(&p, content).unwrap();
        assert!(!is_mpeg_ts(&p.to_string_lossy()));
    }

    #[test]
    fn is_mpeg_ts_rejects_misaligned_sync() {
        let t = TempRoot::new();
        let mut bad = vec![0x47u8];
        bad.extend(vec![0u8; 187]);
        bad.push(0x00);
        bad.extend(vec![0u8; 187]);
        let mut content = bad.clone();
        content.extend(bad);
        let p = t.path().join("bad.ts");
        fs::write(&p, content).unwrap();
        assert!(!is_mpeg_ts(&p.to_string_lossy()));
    }

    #[test]
    fn is_video_file_certain_ext_no_probe() {
        let t = TempRoot::new();
        t.touch(&["empty.mp4"]);
        assert!(is_video_file(&t.path().join("empty.mp4").to_string_lossy()));
    }

    #[test]
    fn collect_includes_real_ts_video() {
        let t = TempRoot::new();
        t.touch_binary("clip.ts", &make_mpeg_ts_header(8));
        let result = VideoCollector::collect(&[t.root_str()]);
        assert_eq!(names_of(&result), vec!["clip.ts"]);
    }

    #[test]
    fn collect_excludes_typescript_source() {
        let t = TempRoot::new();
        t.touch_binary("app.component.ts", &make_typescript_source());
        t.touch_binary("service.ts", b"export const x = 1;\n");
        t.touch(&["ok.mp4"]);
        let result = VideoCollector::collect(&[t.root_str()]);
        assert_eq!(sorted(names_of(&result)), vec!["ok.mp4"]);
    }

    #[test]
    fn collect_single_ts_file_input_filtered() {
        let t = TempRoot::new();
        t.touch_binary("src/main.ts", &make_typescript_source());
        t.touch_binary("video.ts", &make_mpeg_ts_header(5));
        let result = VideoCollector::collect(&[
            t.path().join("src/main.ts").to_string_lossy().to_string(),
            t.path().join("video.ts").to_string_lossy().to_string(),
        ]);
        assert_eq!(names_of(&result), vec!["video.ts"]);
    }
}
