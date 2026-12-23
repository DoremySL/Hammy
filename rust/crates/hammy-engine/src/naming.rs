//! 文件名处理：清洗、日期提取、重命名、stem 构建（Python `batch_rename/naming.py` 对位）。

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use chrono::{DateTime, Datelike, FixedOffset, Local, NaiveDateTime, TimeZone};
use filetime::FileTime;
use log::{debug, error, info};
use serde_json::Value;

use crate::config::Config;
use crate::utils::{
    normcase, path_exists, path_stat, py_decimal, py_int_str, py_is_space, py_trim, py_trim_end,
    py_trim_start, rename_file, to_long_path,
};

const _MIN_VALID_YEAR: i32 = 2000; // 早于此的日期视为占位/无效
/// 1973-03-03，早于此视为无效
const _MIN_VALID_TIMESTAMP: f64 = 100_000_000.0;
pub const MAX_COLLISION_SUFFIX: usize = 100;
const _MAX_COLLISION_SUFFIX: usize = MAX_COLLISION_SUFFIX;
const _MAX_STEM_PART_CHARS: usize = 50;

/// 伴随文件后缀（Python `_COMPANION_SUFFIXES`）
pub const COMPANION_SUFFIXES: [&str; 4] = [".nfo", ".srt", ".zh.srt", "-poster.jpg"];

// Python `_rename_lock = threading.Lock()`
static RENAME_LOCK: Mutex<()> = Mutex::new(());

/// Windows 非法文件名字符（Python `_WIN_ILLEGAL` 字符类 `[<>:"/\\|?*\x00-\x1f\x7f]`）。
fn is_win_illegal(c: char) -> bool {
    matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')
        || (c as u32) <= 0x1f
        || (c as u32) == 0x7f
}

fn replace_win_illegal(s: &str) -> String {
    s.chars()
        .map(|c| if is_win_illegal(c) { '_' } else { c })
        .collect()
}

const _WIN_RESERVED_NAMES: [&str; 22] = [
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

// ffprobe 返回的 creation_time 格式（ISO8601 / QuickTime 等）；Python 对位 4 个 strptime 格式：
// 时区形用 %.f×%:z/%z 覆盖（已知微差：7-9 位小数 chrono 可解析而 Python 报错，实际恒 6 位）；朴素形无小数秒（带小数即整体 None）。
const _TZ_FORMATS: [&str; 2] = ["%Y-%m-%dT%H:%M:%S%.f%:z", "%Y-%m-%dT%H:%M:%S%.f%z"];
const _NAIVE_FORMATS: [&str; 2] = ["%Y-%m-%dT%H:%M:%S", "%Y:%m:%d %H:%M:%S"];

fn utc_offset() -> FixedOffset {
    FixedOffset::east_opt(0).expect("UTC offset infallible")
}

/// 解析 creation_time，无效或早于 _MIN_VALID_YEAR 返回 None；无时区按 UTC。
pub fn parse_creation_time(s: &str) -> Option<DateTime<FixedOffset>> {
    if s.is_empty() {
        return None;
    }
    // Python 对位 `s.replace("Z", "+00:00")`（仅大写 Z；小写 z 两侧都判失败）
    let ct = s.replace('Z', "+00:00");
    for fmt in _TZ_FORMATS {
        if let Ok(dt) = DateTime::parse_from_str(&ct, fmt) {
            return check_year(dt);
        }
    }
    for fmt in _NAIVE_FORMATS {
        if let Ok(nd) = NaiveDateTime::parse_from_str(&ct, fmt) {
            let dt = utc_offset().from_utc_datetime(&nd);
            return check_year(dt);
        }
    }
    None
}

fn check_year(dt: DateTime<FixedOffset>) -> Option<DateTime<FixedOffset>> {
    (dt.year() >= _MIN_VALID_YEAR).then_some(dt)
}

/// 日期来源优先级：视频元数据 creation_time → 文件时间戳 → 当前时间。
pub fn extract_date_str(video_path: &str, creation_time: &str) -> String {
    if let Some(dt) = parse_creation_time(creation_time) {
        // creation_time 为 UTC，转本地时区
        return dt.with_timezone(&Local).format("%Y%m%d-%H%M").to_string();
    }
    match path_stat(video_path) {
        Err(e) => {
            let name = Path::new(video_path)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            debug!("读取文件时间戳失败 ({name}): {e}");
        }
        Ok(st) => {
            // 创建时间优先（Python ≥3.12 st_birthtime 语义），否则取较早的 mtime/ctime
            let modified = st.modified().ok();
            let created = st.created().ok();
            let created_valid = created.is_some_and(|t| {
                t.duration_since(std::time::UNIX_EPOCH)
                    .is_ok_and(|d| d.as_secs_f64() > _MIN_VALID_TIMESTAMP)
            });
            let ts = if created_valid {
                created
            } else {
                match (modified, created) {
                    (Some(m), Some(c)) => Some(m.min(c)),
                    (m, c) => m.or(c),
                }
            };
            if let Some(ts) = ts
                // 负时间戳 → duration_since 失败 → 落到 now()（与 Python 一致）
                && let Ok(d) = ts.duration_since(std::time::UNIX_EPOCH)
                && d.as_secs_f64() > _MIN_VALID_TIMESTAMP
            {
                return DateTime::<Local>::from(ts)
                    .format("%Y%m%d-%H%M")
                    .to_string();
            }
        }
    }
    Local::now().format("%Y%m%d-%H%M").to_string()
}

/// Python 对位 `re.sub(r'\s+', '_')`：连续空白（Unicode）压成一个 '_'。
fn collapse_whitespace_to_underscore(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_ws = false;
    for c in s.chars() {
        if py_is_space(c) {
            in_ws = true;
        } else {
            if in_ws {
                out.push('_');
                in_ws = false;
            }
            out.push(c);
        }
    }
    if in_ws {
        out.push('_');
    }
    out
}

/// Python 对位 `re.sub(r'_+', '_')`：连续下划线压成一个。
fn collapse_underscores(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_us = false;
    for c in s.chars() {
        if c == '_' {
            in_us = true;
        } else {
            if in_us {
                out.push('_');
                in_us = false;
            }
            out.push(c);
        }
    }
    if in_us {
        out.push('_');
    }
    out
}

fn is_strip_char(c: char) -> bool {
    matches!(c, '.' | ' ' | '_' | '-')
}

/// 清洗文件名：非法字符替换、空白折叠、截断（None/0 不截）、保留名检查。
pub fn sanitize_filename(text: &str, max_chars: Option<usize>) -> String {
    // Python 顺序：非法字符 → strip() → \s+→_ → _+→_ → strip('. _-') → 截断 → rstrip('. _-') → 保留名检查
    let text = replace_win_illegal(text);
    let text = collapse_whitespace_to_underscore(py_trim(&text));
    let text = collapse_underscores(&text);
    let text = text.trim_matches(is_strip_char);
    let text = match max_chars {
        Some(m) if m > 0 && text.chars().count() > m => text.chars().take(m).collect::<String>(),
        _ => text.to_string(),
    };
    let mut text = text.trim_end_matches(is_strip_char).to_string();
    // platform.system() == "Windows" 恒真
    if _WIN_RESERVED_NAMES.contains(&text.to_uppercase().as_str()) {
        text.push('_');
    }
    if text.is_empty() {
        "untitled".to_string()
    } else {
        text
    }
}

/// 解析不冲突的目标路径结果状态（Python 对位字符串 "ok"/"skipped"/"error"）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollisionStatus {
    Ok,
    Skipped,
    Error,
}

/// 解析不冲突的目标路径，返回 (Path, 状态)。
pub fn resolve_collision(
    dest_dir: &Path,
    stem: &str,
    suffix: &str,
    src_long: &Path,
    max_try: usize,
) -> (Option<PathBuf>, CollisionStatus) {
    let target = dest_dir.join(format!("{stem}{suffix}"));
    if !crate::utils::path_exists(&target) {
        return (Some(target), CollisionStatus::Ok);
    }
    // normcase：Windows 大小写不敏感比较（target 过 to_long_path、src_long 不过——与 Python 一致）
    if normcase(&to_long_path(&target).to_string_lossy()) == normcase(&src_long.to_string_lossy()) {
        return (Some(target), CollisionStatus::Skipped);
    }
    // Python 对位 `range(1, max_try + 1)`：max_try=0 时不尝试任何候选 → error
    for counter in 1..=max_try {
        let candidate = dest_dir.join(format!("{stem}_{counter}{suffix}"));
        if !crate::utils::path_exists(&candidate) {
            return (Some(candidate), CollisionStatus::Ok);
        }
    }
    (None, CollisionStatus::Error)
}

/// 加锁重命名：目标已存在则加 _1/_2 后缀避让，同名跳过；返回 (目标路径或原路径, 状态字符串)。
pub fn rename_video(
    video_path: &str,
    new_stem: &str,
    err_out: Option<&mut Vec<String>>,
) -> (String, &'static str) {
    let p = Path::new(video_path);
    let _guard = RENAME_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let src_long = to_long_path(p);
    let (target, status) = resolve_collision(
        p.parent().unwrap_or(Path::new("")),
        new_stem,
        &path_suffix(p),
        &src_long,
        _MAX_COLLISION_SUFFIX,
    );
    if status == CollisionStatus::Skipped {
        debug!("[跳过] 文件名未变化: {}", py_name(p));
        return (target.unwrap().to_string_lossy().to_string(), "skipped");
    }
    if status == CollisionStatus::Error {
        error!("重命名失败: {}", py_name(p));
        return (video_path.to_string(), "error");
    }
    let target = target.expect("status Ok implies target");

    // 读取原文件 stat 失败不致命（将不保留时间戳）
    let orig_stat = match path_stat(p) {
        Ok(st) => Some(st),
        Err(e) => {
            debug!("读取原文件 stat 失败（将不保留时间戳）: {e}");
            None
        }
    };
    let (ok, err) = rename_file(p, &target);
    if !ok {
        error!("重命名失败: {}", py_name(p));
        if let Some(out) = err_out {
            out.push(err);
        }
        return (video_path.to_string(), "error");
    }
    info!("[改名] {} -> {}", py_name(p), py_name(&target));
    if let Some(st) = orig_stat {
        // os.utime(target, (st_atime, st_mtime))：保留时间戳
        let at = system_time_to_filetime(st.accessed().ok());
        let mt = system_time_to_filetime(st.modified().ok());
        if let (Some(at), Some(mt)) = (at, mt)
            && let Err(e) = filetime::set_file_times(to_long_path(&target), at, mt)
        {
            debug!("保留时间戳失败: {e}");
        }
    }

    rename_companion_files(p, &target);

    (target.to_string_lossy().to_string(), "ok")
}

fn system_time_to_filetime(t: Option<std::time::SystemTime>) -> Option<FileTime> {
    let t = t?;
    // Python `os.utime` 接受负时间戳：duration_since 失败取负；带小数负值向 -1s 进位补齐纳秒
    let d = match t.duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d,
        Err(e) => e.duration(),
    };
    let secs = d.as_secs() as i64;
    let nanos = d.subsec_nanos();
    let (ft_secs, ft_nanos) = if t >= std::time::UNIX_EPOCH {
        (secs, nanos)
    } else if nanos > 0 {
        (-secs - 1, 1_000_000_000 - nanos)
    } else {
        (-secs, 0)
    };
    Some(FileTime::from_unix_time(ft_secs, ft_nanos))
}

/// Python 对位 `Path.name`：最后一段文件名；无（根/空）返回空串。
fn py_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// Python 对位 `p.suffix`：最后一个点起的扩展名（带点），无扩展名返回空串。
pub fn path_suffix(p: &Path) -> String {
    match p.extension() {
        Some(ext) => format!(".{}", ext.to_string_lossy()),
        None => String::new(),
    }
}

/// Python 对位 `Path(p).stem`。
pub fn path_stem(p: &Path) -> String {
    p.file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// 同步重命名同目录下的伴随文件（Python `_rename_companion_files`）。
fn rename_companion_files(old_video: &Path, new_video: &Path) {
    let old_stem = path_stem(old_video);
    let new_stem = path_stem(new_video);
    let parent = new_video.parent().unwrap_or(Path::new(""));

    for suffix in COMPANION_SUFFIXES {
        let old_file = parent.join(format!("{old_stem}{suffix}"));
        if !path_exists(&old_file) {
            continue;
        }
        let new_file = parent.join(format!("{new_stem}{suffix}"));
        if path_exists(&new_file) {
            debug!("[伴随] 目标已存在，跳过: {}", py_name(&new_file));
            continue;
        }
        match fs::rename(to_long_path(&old_file), to_long_path(&new_file)) {
            Ok(()) => debug!("[伴随] {} -> {}", py_name(&old_file), py_name(&new_file)),
            Err(e) => debug!("[伴随] 重命名失败 {}: {e}", py_name(&old_file)),
        }
    }
}

/// 把替换结果中的 `${...}` 编号占位符展开为实际编号（Python 对位 `re.sub(r"\$\{([^}]*)\}", repl, s)` 手写扫描）。
fn expand_counter(s: &str, counter: i64) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find("${") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 2..];
        match after.find('}') {
            // 未闭合：'${' 保持字面，从其后继续扫（re.sub 无匹配时继续前移）
            None => {
                out.push_str("${");
                rest = after;
            }
            Some(j) => {
                out.push_str(&expand_counter_spec(py_trim(&after[..j]), counter));
                rest = &after[j + 1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Python 对位 `v.lstrip("-").isdigit()` 且 int() 可转（`--5` 按非法忽略，
/// 全宽数字不收）。
fn py_signed_int(v: &str) -> Option<i64> {
    let digits = v.strip_prefix('-').unwrap_or(v);
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    v.parse::<i64>().ok()
}

fn expand_counter_spec(spec: &str, counter: i64) -> String {
    let (mut padding, mut start, mut increment) = (2usize, 1i64, 1i64);
    if spec != "n" {
        for kv in spec.split(';') {
            let Some((k, v)) = kv.split_once('=') else {
                continue;
            };
            let (k, v) = (py_trim(k), py_trim(v));
            if k == "padding" && v.chars().all(|c| c.is_ascii_digit()) && !v.is_empty() {
                if let Ok(p) = v.parse::<usize>() {
                    padding = p;
                }
            } else if k == "start"
                && let Some(n) = py_signed_int(v)
            {
                start = n;
            } else if k == "increment"
                && let Some(n) = py_signed_int(v)
            {
                increment = n;
            }
        }
    }
    // Python 对位任意精度整数：i128 覆盖 start/increment 全部合法组合，避免 release 溢出回绕
    let value: i128 = start as i128 + (counter as i128 - 1) * increment as i128;
    // Python 对位 str.zfill(padding)：符号在首位，0 填在符号之后
    format!("{value:0padding$}")
}

/// 词形单词（Python `_WORD_RE = [A-Za-z0-9\u4e00-\u9fff]+`）。
fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || ('\u{4e00}'..='\u{9fff}').contains(&c)
}

fn _case_transform(s: &str, case_mode: &str) -> String {
    match case_mode {
        "upper" => s.to_uppercase(),
        "lower" => s.to_lowercase(),
        "title" | "capitalized" => {
            let lower_rest = case_mode == "title";
            let mut out = String::with_capacity(s.len());
            let mut word = String::new();
            let flush = |word: &mut String, out: &mut String| {
                if !word.is_empty() {
                    let mut chars = word.chars();
                    // 首字符只可能是 ASCII 字母数字或 CJK，to_uppercase 不产生多字符展开
                    if let Some(first) = chars.next() {
                        out.extend(first.to_uppercase());
                        let rest: String = chars.collect();
                        out.push_str(&if lower_rest {
                            rest.to_lowercase()
                        } else {
                            rest
                        });
                    }
                    word.clear();
                }
            };
            for c in s.chars() {
                if is_word_char(c) {
                    word.push(c);
                } else {
                    flush(&mut word, &mut out);
                    out.push(c);
                }
            }
            flush(&mut word, &mut out);
            out
        }
        _ => s.to_string(),
    }
}

/// Python 兼容的正则替换模板（CPython parse_template 复刻：支持
/// `\1`..`\99`、`\g<name>`/`\g<0>`、字符转义、八进制；模板先整体校验）。
#[derive(Debug, Clone)]
enum TplTok {
    Lit(char),
    /// 数字组引用（0 = 整体匹配）
    Group(usize),
    /// `\g<name>` 命名组引用（解析期已校验存在性）
    Named(String),
}

/// Python `str.isidentifier()` 近似（ASCII/Unicode 字母或 '_' 开头）。
fn py_is_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_alphanumeric() || c == '_')
}

fn parse_template(
    repl: &str,
    group_count: usize,
    named_groups: &std::collections::HashSet<String>,
) -> Result<Vec<TplTok>, String> {
    let mut toks = Vec::new();
    let mut rest = repl;
    while !rest.is_empty() {
        let mut chars = rest.char_indices();
        let Some((i, c)) = chars.next() else {
            break;
        };
        if c != '\\' {
            toks.push(TplTok::Lit(c));
            rest = &rest[c.len_utf8()..];
            continue;
        }
        let Some((_, nc)) = chars.next() else {
            // 尾部孤立反斜杠：Python 视为错误 "bad escape (end of pattern)"
            return Err("bad escape (end of pattern)".to_string());
        };
        if nc.is_ascii_digit() {
            if nc == '0' {
                // Python 对位：\0 → 八进制转义，后跟至多 2 位八进制数字
                let mut oct = &rest[i + 2..];
                let mut val: u32 = 0;
                let mut n = 0;
                while n < 2 {
                    let Some(d) = oct.chars().next() else { break };
                    if !('0'..='7').contains(&d) {
                        break;
                    }
                    val = val * 8 + d.to_digit(8).expect("octal digit");
                    n += 1;
                    oct = &oct[d.len_utf8()..];
                }
                toks.push(TplTok::Lit(char::from_u32(val).expect("octal <= 0o777")));
                rest = oct;
                continue;
            }
            // 组引用：两位数字贪心判定（Python 实测 `\19` 单组 → invalid group reference 19，不回退）
            let mut digits = nc.to_string();
            let mut consumed = 2;
            if let Some((_, n2)) = chars.next()
                && n2.is_ascii_digit()
            {
                digits.push(n2);
                consumed = 3;
            }
            let group: usize = digits.parse().unwrap_or(usize::MAX);
            if group >= 1 && group <= group_count {
                toks.push(TplTok::Group(group));
            } else {
                return Err(format!("invalid group reference {group}"));
            }
            rest = &rest[i + consumed..];
            continue;
        } else if nc == 'g' {
            // \g<name> / \g<number>：'<' 必须紧跟（Python "missing <"）
            let after_g = &rest[i + 2..];
            let Some(after_lt) = after_g.strip_prefix('<') else {
                return Err("missing <".to_string());
            };
            let Some(rend) = after_lt.find('>') else {
                return Err("missing >, unterminated name".to_string());
            };
            let name = &after_lt[..rend];
            if let Ok(num) = name.parse::<usize>() {
                if num <= group_count {
                    toks.push(TplTok::Group(num));
                } else {
                    return Err(format!("invalid group reference {num}"));
                }
            } else if py_is_identifier(name) {
                if named_groups.contains(name) {
                    toks.push(TplTok::Named(name.to_string()));
                } else {
                    return Err(format!("unknown group name {name:?}"));
                }
            } else {
                return Err(format!("bad character in group name {name:?}"));
            }
            rest = &after_lt[rend + 1..];
            continue;
        } else if nc == '\\' {
            toks.push(TplTok::Lit('\\'));
            rest = &rest[i + 2..];
            continue;
        } else if nc.is_ascii_alphabetic() {
            // Python 模板只认 \a\b\f\n\r\t\v 七个字符转义（\x/\u/\N 均为 bad escape）
            let c = match nc {
                'a' => '\x07',
                'b' => '\x08',
                'f' => '\x0c',
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'v' => '\x0b',
                _ => return Err(format!("bad escape \\{nc}")),
            };
            toks.push(TplTok::Lit(c));
            rest = &rest[i + 2..];
            continue;
        } else {
            // Python 对位「Unknown escapes such as \& are left alone」：反斜杠与字符都保留
            toks.push(TplTok::Lit('\\'));
            toks.push(TplTok::Lit(nc));
            rest = &rest[i + 1 + nc.len_utf8()..];
            continue;
        }
    }
    Ok(toks)
}

/// 展开：未参与匹配的组 → 空串（Python 3.5+ re.sub 语义）。
fn expand_template(toks: &[TplTok], caps: &fancy_regex::Captures) -> String {
    let mut out = String::new();
    for tok in toks {
        match tok {
            TplTok::Lit(c) => out.push(*c),
            TplTok::Group(idx) => {
                if let Some(m) = caps.get(*idx) {
                    out.push_str(m.as_str());
                }
            }
            TplTok::Named(name) => {
                if let Some(m) = caps.name(name) {
                    out.push_str(m.as_str());
                }
            }
        }
    }
    out
}

/// 检出 fancy-regex 不支持但 Python re 合法的构造（\Z、\N、三位八进制转义）。
pub fn check_python_regex(pattern: &str) -> Result<(), String> {
    let mut chars = pattern.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' {
            continue;
        }
        match chars.peek().copied() {
            Some('\\') => {
                chars.next();
            }
            Some('Z') => return Err("不支持的 Python 正则构造 \\Z".to_string()),
            // Python 只接受 \N{...}，裸 \N 本就报错；两者 fancy-regex 均不可用
            Some('N') => return Err("不支持的 Python 正则构造 \\N".to_string()),
            Some('0'..='7') => {
                let mut n = 0;
                while n < 3 && matches!(chars.peek(), Some('0'..='7')) {
                    chars.next();
                    n += 1;
                }
                if n >= 3 {
                    return Err("不支持的 Python 正则构造：三位八进制转义".to_string());
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// 自定义正则缓存上限
const _REGEX_CACHE_MAX: usize = 64;

/// 按 pattern 缓存编译结果（Python re 内部缓存对位）。
fn compiled_regex(pattern: &str) -> Result<Arc<fancy_regex::Regex>, String> {
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<fancy_regex::Regex>>>> = OnceLock::new();
    let cache = || CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(pattern)
        .cloned()
    {
        return Ok(hit);
    }
    check_python_regex(pattern)?;
    let compiled = Arc::new(fancy_regex::Regex::new(pattern).map_err(|e| e.to_string())?);
    let mut map = cache().lock().unwrap_or_else(|e| e.into_inner());
    if map.len() >= _REGEX_CACHE_MAX {
        map.clear();
    }
    map.insert(pattern.to_string(), Arc::clone(&compiled));
    Ok(compiled)
}

/// Python `re.sub(pattern, repl, text, count)` 对位：count=0 全部替换。
/// 空匹配后同位置仍允许非空匹配（Python 3.7+ must_advance 语义）；
/// fancy_regex 无该开关，用「终点钉扎探测」模拟引擎回溯（见 `find_non_empty_at`）。
fn regex_sub(pattern: &str, repl: &str, text: &str, count: usize) -> Result<String, String> {
    let re = compiled_regex(pattern)?;
    let group_count = re.captures_len().saturating_sub(1);
    let named_groups: std::collections::HashSet<String> =
        re.capture_names().flatten().map(str::to_string).collect();
    // Python 对位：模板在匹配前解析（零匹配的坏模板同样报错）
    let toks = parse_template(repl, group_count, &named_groups)?;
    let mut out = String::new();
    let mut last = 0usize;
    let mut pos = 0usize;
    let mut done = 0usize;
    let mut must_advance = false;
    while count == 0 || done < count {
        if pos > text.len() {
            break;
        }
        let caps = re.captures_from_pos(text, pos).map_err(|e| e.to_string())?;
        let Some(caps) = caps else { break };
        let m = caps.get(0).expect("group 0 always present");
        if must_advance && m.start() == pos && m.end() == m.start() {
            // 起始位置被引擎再次给出空匹配 → 回溯探测该位置的非空匹配
            match find_non_empty_at(pattern, text, pos)? {
                Some((caps2, end)) => {
                    out.push_str(&text[last..pos]);
                    out.push_str(&expand_template(&toks, &caps2));
                    last = end;
                    done += 1;
                    pos = end;
                    must_advance = false;
                    continue;
                }
                None => {
                    // 该位置无非空匹配 → 下一字符起正常扫描（空匹配重新允许）
                    pos += text[pos..].chars().next().map_or(1, char::len_utf8);
                    must_advance = false;
                    continue;
                }
            }
        }
        out.push_str(&text[last..m.start()]);
        out.push_str(&expand_template(&toks, &caps));
        last = m.end();
        done += 1;
        if m.end() == m.start() {
            must_advance = true; // 空匹配：同位置重试非空，否则前移（Python must_advance）
            pos = m.end();
        } else {
            pos = m.end();
            must_advance = false;
        }
    }
    out.push_str(&text[last..]);
    Ok(out)
}

/// must_advance 下起始位置 `at` 的非空匹配探测：逐终点钉扎
/// `(?<=\A[\s\S]{pc})(?:user)(?=[\s\S]{rc}\z)`，强制引擎回溯出该位置的非空匹配。
/// 包装不含捕获组，组号与原式一致；终点数上限 64（超长非空匹配视为不存在，退化为前移）。
const SUB_PROBE_CAP: usize = 64;

fn find_non_empty_at<'a>(
    pattern: &str,
    text: &'a str,
    at: usize,
) -> Result<Option<(fancy_regex::Captures<'a>, usize)>, String> {
    let char_pos = text[..at].chars().count();
    let total_chars = text.chars().count();
    let ends = text[at..]
        .char_indices()
        .skip(1)
        .map(|(i, _)| at + i)
        .chain(std::iter::once(text.len()))
        .take(SUB_PROBE_CAP);
    for e in ends {
        let rc = total_chars - text[..e].chars().count();
        let probe = format!("(?<=\\A[\\s\\S]{{{char_pos}}})(?:{pattern})(?=[\\s\\S]{{{rc}}}\\z)");
        let pre = fancy_regex::Regex::new(&probe).map_err(|e| e.to_string())?;
        if let Some(caps) = pre.captures_from_pos(text, at).map_err(|e| e.to_string())? {
            let m = caps.get(0).expect("group 0 always present");
            if m.start() == at && m.end() > at {
                return Ok(Some((caps, m.end())));
            }
        }
    }
    Ok(None)
}

/// Python `str.replace(old, new, count)` 对位（count=0 表示全部，内部约定）。
fn str_replace_count(s: &str, from: &str, to: &str, max: usize) -> String {
    if from.is_empty() {
        return s.to_string();
    }
    let mut out = String::new();
    let mut rest = s;
    let mut n = 0usize;
    while max == 0 || n < max {
        match rest.find(from) {
            Some(i) => {
                out.push_str(&rest[..i]);
                out.push_str(to);
                rest = &rest[i + from.len()..];
                n += 1;
            }
            None => break,
        }
    }
    out.push_str(rest);
    out
}

/// 手动变换文件名主干：prefix / suffix / remove / replace。
#[allow(clippy::too_many_arguments)]
pub fn apply_manual_transform(
    stem: &str,
    mode: &str,
    text: &str,
    text2: &str,
    use_regex: bool,
    counter: Option<i64>,
    match_all: bool,
    case_mode: &str,
) -> Result<String, String> {
    // Python 对位 count：0=全部替换 / 1=首个
    let count = if match_all { 0 } else { 1 };
    let raw: String = match mode {
        "prefix" => format!("{}{}", py_trim_start(text), stem),
        "suffix" => format!("{}{}", stem, py_trim_end(text)),
        "remove" => {
            let text = py_trim(text);
            if text.is_empty() {
                return Err("请输入要删除的文本".to_string());
            }
            if use_regex {
                regex_sub(text, "", stem, count).map_err(|e| format!("正则表达式错误: {e}"))?
            } else {
                str_replace_count(stem, text, "", count)
            }
        }
        "replace" => {
            let text = py_trim(text);
            // 空查找 = 不替换，仅整体变换（大小写等）
            let mut raw = if text.is_empty() {
                stem.to_string()
            } else if use_regex {
                regex_sub(text, text2, stem, count).map_err(|e| format!("正则表达式错误: {e}"))?
            } else {
                str_replace_count(stem, text, text2, count)
            };
            if counter.is_some() {
                raw = expand_counter(&raw, counter.unwrap_or(0));
            }
            raw
        }
        _ => return Err(format!("未知模式: {mode}")),
    };
    if py_trim(&raw).is_empty() {
        return Err("重命名结果为空".to_string());
    }
    // 清洗替换引入的非法字符与首尾空白/点（Python 对位 _WIN_ILLEGAL sub + strip() + rstrip(' .')）
    let new_stem = replace_win_illegal(&raw);
    let new_stem = py_trim(&new_stem).trim_end_matches([' ', '.']).to_string();
    if new_stem.is_empty() {
        return Err("重命名结果为空".to_string());
    }
    let new_stem = if case_mode.is_empty() {
        new_stem
    } else {
        _case_transform(&new_stem, case_mode)
    };
    if _WIN_RESERVED_NAMES.contains(&new_stem.to_uppercase().as_str()) {
        return Err("结果与系统保留名冲突".to_string());
    }
    Ok(new_stem)
}

const _SUB_LANG_TAGS: [&str; 23] = [
    "简体", "繁体", "簡體", "繁體", "简", "繁", "chs", "cht", "sc", "tc", "zh-hans", "zh-hant",
    "zh", "big5", "gb", "gbk", "gb2312", "en", "eng", "ja", "jpn", "ko", "kor",
];

fn sub_lang_re() -> &'static fancy_regex::Regex {
    static RE: OnceLock<fancy_regex::Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // Python 对位 sorted(tags, key=len, reverse=True)：长标签优先匹配（zh-hans 先于 zh）
        let mut tags: Vec<&str> = _SUB_LANG_TAGS.to_vec();
        tags.sort_by_key(|t| std::cmp::Reverse(t.chars().count()));
        let alt = tags.join("|");
        fancy_regex::Regex::new(&format!(r"(?i)\.({alt})$")).expect("static pattern infallible")
    })
}

/// 剥掉字幕名末尾的语言标记（可多层，如 a.zh.zh），返回 (剩余名, 标记串)。
pub fn strip_sub_lang(stem: &str) -> (String, String) {
    let re = sub_lang_re();
    let mut cur = stem.to_string();
    let mut langs: Vec<String> = Vec::new();
    loop {
        let hit = re.captures(&cur).ok().flatten();
        let Some(caps) = hit else { break };
        // $ 锚定 + \. 前缀：整串匹配 ".tag"，组 1 为去掉点的标记
        let Some(m) = caps.get(0) else { break };
        let lang = caps
            .get(1)
            .map(|g| g.as_str().to_string())
            .unwrap_or_default();
        langs.push(lang);
        cur.truncate(m.start());
    }
    langs.reverse();
    (cur, langs.join("."))
}

/// 自然排序键（Python `_nat_sort_key` 对位：数字段转 int、文本段 lower）。
#[derive(Debug, Clone, PartialEq, Eq)]
enum NatPart {
    Num(i64),
    Text(String),
}

impl Ord for NatPart {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        match (self, other) {
            (NatPart::Num(a), NatPart::Num(b)) => a.cmp(b),
            (NatPart::Text(a), NatPart::Text(b)) => a.cmp(b),
            // Num < Text：仅为 Rust 全序需要（同位比较类型恒一致）
            (NatPart::Num(_), NatPart::Text(_)) => Ordering::Less,
            (NatPart::Text(_), NatPart::Num(_)) => Ordering::Greater,
        }
    }
}

impl PartialOrd for NatPart {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn nat_sort_key(s: &str) -> Vec<NatPart> {
    let mut parts: Vec<NatPart> = Vec::new();
    let mut cur = String::new();
    let mut cur_is_num = false;
    let flush = |cur: &mut String, is_num: bool, parts: &mut Vec<NatPart>| {
        if !cur.is_empty() {
            if is_num {
                // Python int() 任意精度；超长数字串按 i64 溢出处理为 Text（实际文件名不会出现）
                parts.push(match py_int_str(cur) {
                    Some(n) => NatPart::Num(n),
                    None => NatPart::Text(cur.to_lowercase()),
                });
            } else {
                parts.push(NatPart::Text(cur.to_lowercase()));
            }
            cur.clear();
        }
    };
    for c in s.chars() {
        let d = py_decimal(c).is_some();
        if d != cur_is_num {
            flush(&mut cur, cur_is_num, &mut parts);
            cur_is_num = d;
        }
        cur.push(c);
    }
    flush(&mut cur, cur_is_num, &mut parts);
    parts
}

fn cmp_nat(a: &[NatPart], b: &[NatPart]) -> std::cmp::Ordering {
    a.cmp(b)
}

/// 两级匹配字幕：L1 精确同名，L2 自然排序配对；返回 [(视频下标, [(字幕路径, 语言标记)])]。
pub fn match_subtitle_files(
    video_paths: &[String],
    sub_paths: &[String],
) -> Vec<(usize, Vec<(String, String)>)> {
    let videos: Vec<String> = video_paths
        .iter()
        .map(|p| path_stem(Path::new(p)))
        .collect();
    let mut subs: Vec<(String, String, String, String)> = Vec::new(); // (stem, key, lang, path)
    for sp in sub_paths {
        let stem = path_stem(Path::new(sp));
        let (key, lang) = strip_sub_lang(&stem);
        subs.push((stem, key, lang, sp.clone()));
    }
    let mut used_v = vec![false; videos.len()];
    let mut used_s = vec![false; subs.len()];
    let mut pairs: Vec<(usize, Vec<(String, String)>)> = Vec::new();

    // L1：去语言标记后与视频名完全一致
    for (i, v) in videos.iter().enumerate() {
        let matched: Vec<usize> = subs
            .iter()
            .enumerate()
            .filter(|(j, s)| !used_s[*j] && &s.1 == v)
            .map(|(j, _)| j)
            .collect();
        if matched.is_empty() {
            continue;
        }
        // Python sort stable（decorate-sort：键预计算一次，sort_by 稳定保同键原序）
        let mut keyed: Vec<(Vec<NatPart>, usize)> = matched
            .iter()
            .map(|&j| (nat_sort_key(&subs[j].0), j))
            .collect();
        keyed.sort_by(|a, b| cmp_nat(&a.0, &b.0));
        let matched: Vec<usize> = keyed.into_iter().map(|(_, j)| j).collect();
        pairs.push((
            i,
            matched
                .iter()
                .map(|&j| (subs[j].3.clone(), subs[j].2.clone()))
                .collect(),
        ));
        used_v[i] = true;
        for &j in &matched {
            used_s[j] = true;
        }
    }

    // L2：剩余字幕按去标记键分组，与剩余视频顺序配对（键同样预计算）
    let mut rest_v: Vec<(Vec<NatPart>, usize)> = (0..videos.len())
        .filter(|&i| !used_v[i])
        .map(|i| (nat_sort_key(&videos[i]), i))
        .collect();
    rest_v.sort_by(|a, b| cmp_nat(&a.0, &b.0));
    let rest_v: Vec<usize> = rest_v.into_iter().map(|(_, i)| i).collect();
    let mut rest_s: Vec<(Vec<NatPart>, Vec<NatPart>, usize)> = subs
        .iter()
        .enumerate()
        .filter(|(j, _)| !used_s[*j])
        .map(|(j, s)| (nat_sort_key(&s.1), nat_sort_key(&s.0), j))
        .collect();
    rest_s.sort_by(|a, b| cmp_nat(&a.0, &b.0).then_with(|| cmp_nat(&a.1, &b.1)));
    let rest_s: Vec<&(String, String, String, String)> =
        rest_s.into_iter().map(|(_, _, j)| &subs[j]).collect();
    let mut groups: Vec<(String, Vec<(String, String)>)> = Vec::new();
    for s in rest_s {
        match groups.last_mut() {
            Some(g) if g.0 == s.1 => g.1.push((s.3.clone(), s.2.clone())),
            _ => groups.push((s.1.clone(), vec![(s.3.clone(), s.2.clone())])),
        }
    }
    for (i, (_, sl)) in rest_v.into_iter().zip(groups) {
        pairs.push((i, sl));
    }
    pairs
}

/// 根据配置构建新文件名 stem（不含扩展名）。
pub fn build_new_stem(vp: &str, info: &Value, title: &str, config: &Config) -> String {
    let mut parts: Vec<String> = Vec::new();
    if config.naming_uses_date() {
        // Python 对位 info.get("creation_time", "")；非字符串真值 Python 会崩，此处按缺失处理
        let ct = info
            .get("creation_time")
            .and_then(Value::as_str)
            .unwrap_or("");
        parts.push(extract_date_str(vp, ct));
    }
    parts.push(sanitize_filename(title, Some(_MAX_STEM_PART_CHARS)));
    if config.naming_uses_original() {
        parts.push(sanitize_filename(
            &path_stem(Path::new(vp)),
            Some(_MAX_STEM_PART_CHARS),
        ));
    }
    parts.join("_")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::NamingMode;
    use chrono::Timelike;

    /// Python 对位 assertRegex(r"^\d{8}-\d{4}$")
    fn assert_date_format(s: &str) {
        assert_eq!(s.len(), 13, "date str: {s}");
        let b = s.as_bytes();
        for (i, c) in b.iter().enumerate() {
            if i == 8 {
                assert_eq!(*c, b'-', "date str: {s}");
            } else {
                assert!(c.is_ascii_digit(), "date str: {s}");
            }
        }
    }

    // ═══ TestSanitizeFilename（Python tests/test_naming.py 直译）═══

    #[test]
    fn whitespace_to_underscore() {
        assert_eq!(sanitize_filename("hello world", None), "hello_world");
    }

    #[test]
    fn illegal_chars_replaced() {
        assert_eq!(sanitize_filename("a<b>c", None), "a_b_c");
        assert_eq!(sanitize_filename("a/b:c", None), "a_b_c");
    }

    #[test]
    fn consecutive_underscores_merged() {
        assert_eq!(sanitize_filename("a__b", None), "a_b");
    }

    #[test]
    fn strip_edges() {
        assert_eq!(sanitize_filename("  spaced  out  ", None), "spaced_out");
    }

    #[test]
    fn empty_fallback() {
        assert_eq!(sanitize_filename("", None), "untitled");
        assert_eq!(sanitize_filename("///", None), "untitled");
    }

    #[test]
    fn truncate() {
        assert_eq!(
            sanitize_filename(&"a".repeat(100), Some(50))
                .chars()
                .count(),
            50
        );
    }

    #[test]
    fn normal_unchanged() {
        assert_eq!(
            sanitize_filename("normal-title_123", None),
            "normal-title_123"
        );
    }

    // ═══ TestResolveCollision ═══

    #[test]
    fn ok_when_free() {
        let d = tempfile::tempdir().unwrap();
        let dest = d.path();
        let (target, status) = resolve_collision(dest, "stem", ".mp4", Path::new("src"), 100);
        assert_eq!(status, CollisionStatus::Ok);
        assert_eq!(target.unwrap(), dest.join("stem.mp4"));
    }

    #[test]
    fn collision_appends_counter() {
        let d = tempfile::tempdir().unwrap();
        let dest = d.path();
        fs::write(dest.join("stem.mp4"), "x").unwrap();
        let (target, status) = resolve_collision(dest, "stem", ".mp4", Path::new("other_src"), 100);
        assert_eq!(status, CollisionStatus::Ok);
        assert_eq!(target.unwrap(), dest.join("stem_1.mp4"));
    }

    #[test]
    fn skipped_same_path() {
        let d = tempfile::tempdir().unwrap();
        let dest = d.path();
        let existing = dest.join("stem.mp4");
        fs::write(&existing, "x").unwrap();
        let src_long = to_long_path(&existing);
        let (target, status) = resolve_collision(dest, "stem", ".mp4", &src_long, 100);
        assert_eq!(status, CollisionStatus::Skipped);
        assert_eq!(target.unwrap(), existing);
    }

    // ═══ TestExtractDateStr ═══

    #[test]
    fn format_pattern() {
        let s = extract_date_str("nonexistent_video.mp4", "");
        assert_date_format(&s);
    }

    #[test]
    fn from_creation_time() {
        let s = extract_date_str("nonexistent_video.mp4", "2023-05-10T12:30:00");
        assert_date_format(&s);
    }

    #[test]
    fn prefers_creation_time_over_modified() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("v.mp4");
        fs::write(&p, "x").unwrap();
        filetime::set_file_mtime(&p, filetime::FileTime::from_unix_time(1_200_000_000, 0)).unwrap();
        let s = extract_date_str(p.to_str().unwrap(), "");
        let created: DateTime<Local> = fs::metadata(&p).unwrap().created().unwrap().into();
        assert!(
            s.starts_with(&created.format("%Y%m%d").to_string()),
            "s={s}"
        );
    }

    // ═══ TestBuildNewStem ═══

    #[test]
    fn title_only() {
        let cfg = Config {
            naming_mode: NamingMode::None,
            ..Config::default()
        };
        assert_eq!(
            build_new_stem("x.mp4", &Value::Null, "My Title", &cfg),
            "My_Title"
        );
    }

    #[test]
    fn with_date() {
        let cfg = Config {
            naming_mode: NamingMode::Date,
            ..Config::default()
        };
        let info = serde_json::json!({"creation_time": "2023-05-10T12:30:00"});
        let stem = build_new_stem("x.mp4", &info, "My Title", &cfg);
        assert_eq!(&stem[13..], "_My_Title");
        assert_date_format(&stem[..13]);
    }

    #[test]
    fn with_original() {
        let cfg = Config {
            naming_mode: NamingMode::Original,
            ..Config::default()
        };
        assert_eq!(
            build_new_stem("original_name.mp4", &Value::Null, "My Title", &cfg),
            "My_Title_original_name"
        );
    }

    #[test]
    fn with_both() {
        let cfg = Config {
            naming_mode: NamingMode::Both,
            ..Config::default()
        };
        let info = serde_json::json!({"creation_time": "2023-05-10T12:30:00"});
        let stem = build_new_stem("original_name.mp4", &info, "My Title", &cfg);
        assert_eq!(&stem[13..], "_My_Title_original_name");
        assert_date_format(&stem[..13]);
    }

    // ═══ TestManualTransform ═══

    #[test]
    fn prefix_suffix() {
        assert_eq!(
            apply_manual_transform("abc", "prefix", "pre_", "", false, None, true, ""),
            Ok("pre_abc".into())
        );
        assert_eq!(
            apply_manual_transform("abc", "suffix", "_x", "", false, None, true, ""),
            Ok("abc_x".into())
        );
    }

    #[test]
    fn remove_replace_literal() {
        assert_eq!(
            apply_manual_transform("a_b_c", "remove", "_", "", false, None, true, ""),
            Ok("abc".into())
        );
        assert_eq!(
            apply_manual_transform("a_b", "replace", "_", "-", false, None, true, ""),
            Ok("a-b".into())
        );
    }

    #[test]
    fn remove_regex() {
        let r = apply_manual_transform("a1b22c", "remove", r"\d+", "", true, None, true, "");
        assert_eq!(r, Ok("abc".into()));
    }

    #[test]
    fn python_regex_dialect_rejected() {
        for p in [r"\Z", r"\N{BULLET}", r"\N", r"\123"] {
            let r = apply_manual_transform("abc", "remove", p, "", true, None, true, "");
            assert!(
                r.as_ref().is_err_and(|e| e.starts_with("正则表达式错误")),
                "pattern={p} r={r:?}"
            );
        }
    }

    #[test]
    fn escaped_backslash_not_misdetected() {
        let r = apply_manual_transform(r"a\Zb", "remove", r"\\Z", "", true, None, true, "");
        assert_eq!(r, Ok("ab".into()));
    }

    #[test]
    fn replace_regex_backref() {
        let r = apply_manual_transform(
            "abc_第1集",
            "replace",
            r"第(\d+)集",
            r"S\1",
            true,
            None,
            true,
            "",
        );
        assert_eq!(r, Ok("abc_S1".into()));
    }

    #[test]
    fn replacement_unknown_escape_with_multibyte_char() {
        let r = apply_manual_transform("abc", "replace", "b", r"\中", true, None, true, "");
        assert_eq!(r, Ok("a_中c".into()));
    }

    #[test]
    fn literal_dot_is_literal() {
        // 字面模式下 "." 是普通字符，正则模式下才匹配任意字符
        assert_eq!(
            apply_manual_transform("a.b", "replace", ".", "_", false, None, true, ""),
            Ok("a_b".into())
        );
        assert_eq!(
            apply_manual_transform("a.b", "replace", ".", "x", true, None, true, ""),
            Ok("xxx".into())
        );
    }

    #[test]
    fn invalid_regex() {
        let r = apply_manual_transform("abc", "remove", "([", "", true, None, true, "");
        match r {
            Ok(_) => panic!("expected error"),
            Err(err) => assert!(err.starts_with("正则表达式错误"), "err: {err}"),
        }
    }

    #[test]
    fn empty_input_rejected() {
        assert_eq!(
            apply_manual_transform("abc", "remove", " ", "", false, None, true, ""),
            Err("请输入要删除的文本".into())
        );
        // 空查找的 replace 合法（= 不替换，配合大小写变换整体处理）
        assert_eq!(
            apply_manual_transform("abc", "replace", " ", "", false, None, true, ""),
            Ok("abc".into())
        );
    }

    #[test]
    fn empty_result_rejected() {
        assert_eq!(
            apply_manual_transform("abc", "remove", "abc", "", false, None, true, ""),
            Err("重命名结果为空".into())
        );
    }

    // ═══ TestCounterTemplate ═══

    #[test]
    fn shorthand_n() {
        let r = apply_manual_transform(
            "第1集",
            "replace",
            r"第(\d+)集",
            r"S1E${n}",
            true,
            Some(1),
            true,
            "",
        );
        assert_eq!(r, Ok("S1E01".into()));
    }

    #[test]
    fn sequential_counting() {
        for (i, n) in ["S1E01", "S1E02", "S1E03"].iter().enumerate() {
            let r = apply_manual_transform(
                "第x集",
                "replace",
                r"第x集",
                r"S1E${n}",
                true,
                Some(i as i64 + 1),
                true,
                "",
            );
            assert_eq!(r, Ok(n.to_string()));
        }
    }

    #[test]
    fn padding_start_custom() {
        let r = apply_manual_transform(
            "第x集",
            "replace",
            r"第x集",
            r"${padding=3;start=0}",
            true,
            Some(10),
            true,
            "",
        );
        assert_eq!(r, Ok("009".into()));
    }

    #[test]
    fn partial_keys_default() {
        let r = apply_manual_transform(
            "第x集",
            "replace",
            r"第x集",
            r"${start=100}",
            true,
            Some(1),
            true,
            "",
        );
        assert_eq!(r, Ok("100".into()));
    }

    #[test]
    fn backref_plus_counter() {
        let r = apply_manual_transform(
            "第1集abc",
            "replace",
            r"第(\d+)集",
            r"S\1E${n} ",
            true,
            Some(7),
            true,
            "",
        );
        assert_eq!(r, Ok("S1E07 abc".into()));
    }

    #[test]
    fn counter_none_no_expand() {
        let r = apply_manual_transform(
            "第1集",
            "replace",
            r"第(\d+)集",
            r"S1E${n} ",
            true,
            None,
            true,
            "",
        );
        assert_eq!(r, Ok("S1E${n}".into()));
    }

    #[test]
    fn invalid_spec_uses_defaults() {
        let r = apply_manual_transform(
            "第x集",
            "replace",
            r"第x集",
            r"${padding=ab;start=x}",
            true,
            Some(2),
            true,
            "",
        );
        assert_eq!(r, Ok("02".into()));
    }

    // ═══ 替换模板 / regex_sub Python 语义锁定（实测 Python 3.14）═══

    #[test]
    fn empty_match_at_end_no_hang() {
        // 文末空匹配处理一次即停（含末尾替换）
        assert_eq!(regex_sub(r"\d*", "X", "a1b2c", 0).unwrap(), "XaXXbXXcX");
        assert_eq!(regex_sub("", "X", "a", 0).unwrap(), "XaX");
        assert_eq!(regex_sub("x*", "-", "abc", 0).unwrap(), "-a-b-c-");
        assert_eq!(regex_sub(r"a*", "-", "aab", 0).unwrap(), "--b-");
        // count=1 单次替换不受影响
        assert_eq!(regex_sub(r"\d*", "X", "a1b", 1).unwrap(), "Xa1b");
    }

    #[test]
    fn template_char_escapes() {
        // \a\b\f\n\r\t\v 是字符转义；\x/\u/\N 及其余字母为 bad escape；
        // 非字母未知转义保留反斜杠（"left alone"）
        assert_eq!(regex_sub("a", r"\n", "a", 0).unwrap(), "\n");
        assert_eq!(regex_sub("a", r"\t", "a", 0).unwrap(), "\t");
        assert_eq!(regex_sub("a", r"\a", "a", 0).unwrap(), "\x07");
        assert_eq!(regex_sub("a", r"\\", "a", 0).unwrap(), "\\");
        assert_eq!(regex_sub("a", r"\&", "a", 0).unwrap(), "\\&");
        assert_eq!(regex_sub("a", r"\.", "a", 0).unwrap(), "\\.");
        assert!(
            regex_sub("a", r"\x41", "a", 0)
                .unwrap_err()
                .contains("bad escape \\x")
        );
        assert!(
            regex_sub("(a)", r"\q", "a", 0)
                .unwrap_err()
                .contains("bad escape \\q")
        );
        assert!(
            regex_sub("(a)", "\\", "a", 0)
                .unwrap_err()
                .contains("bad escape (end of pattern)")
        );
    }

    #[test]
    fn template_octal_and_groups() {
        assert_eq!(regex_sub("a", r"\0", "a", 0).unwrap(), "\0");
        assert_eq!(regex_sub("a", r"\05", "a", 0).unwrap(), "\x05");
        assert_eq!(regex_sub("a", r"\077", "a", 0).unwrap(), "?");
        // 两位数字贪心判定，超出组数 → invalid group reference（不回退）
        assert!(
            regex_sub("(a)", r"\19", "a", 0)
                .unwrap_err()
                .contains("invalid group reference 19")
        );
        assert!(
            regex_sub("(a)", r"\2", "a", 0)
                .unwrap_err()
                .contains("invalid group reference 2")
        );
        assert_eq!(
            regex_sub("(a)(b)(c)(d)(e)(f)(g)(h)(i)(j)(k)", r"\11", "a", 0).unwrap(),
            "a"
        );
        // 未参与匹配的组 → 空串
        assert_eq!(regex_sub("(a)|(b)", r"[\2]", "a", 0).unwrap(), "[]");
    }

    #[test]
    fn template_named_group_errors() {
        assert!(
            regex_sub("(a)", r"\g<nope>", "a", 0)
                .unwrap_err()
                .contains("unknown group name")
        );
        assert!(
            regex_sub("(a)", r"\g<a b>", "a", 0)
                .unwrap_err()
                .contains("bad character in group name")
        );
        assert!(
            regex_sub("(a)", r"\g x<y>", "a", 0)
                .unwrap_err()
                .contains("missing <")
        );
        assert!(
            regex_sub("(a)", r"\g<1", "a", 0)
                .unwrap_err()
                .contains("missing >")
        );
        assert!(
            regex_sub("(a)", r"\g<2>", "a", 0)
                .unwrap_err()
                .contains("invalid group reference 2")
        );
        // 命名组可用；\g<0> 整体
        assert_eq!(regex_sub("(?P<x>a)", r"\g<x>!", "a", 0).unwrap(), "a!");
        assert_eq!(regex_sub("(a)", r"\g<0>", "abc", 0).unwrap(), "abc");
    }

    #[test]
    fn template_validated_before_matching() {
        // Python Pattern.subn 在扫描前解析模板 → 零匹配同样报错
        assert!(regex_sub("zzz", r"\q", "abc", 0).is_err());
    }

    #[test]
    fn py_space_includes_1c_1f() {
        // Python '\x1c'.strip() == ''（re \s 同样收录 \x1c-\x1f）
        assert_eq!(
            apply_manual_transform("abc", "remove", "\x1c", "", false, None, true, ""),
            Err("请输入要删除的文本".into())
        );
        assert_eq!(
            apply_manual_transform("abc", "prefix", " \x1c", "", false, None, true, ""),
            Ok("abc".into())
        );
    }

    // ═══ TestTransformOptions ═══

    #[test]
    fn increment_key() {
        let r = apply_manual_transform(
            "x",
            "replace",
            "x",
            "${increment=2}",
            true,
            Some(2),
            true,
            "",
        );
        assert_eq!(r, Ok("03".into()));
    }

    #[test]
    fn negative_start_increment() {
        let r = apply_manual_transform(
            "x",
            "replace",
            "x",
            "${start=10;increment=-1}",
            true,
            Some(3),
            true,
            "",
        );
        assert_eq!(r, Ok("08".into()));
    }

    #[test]
    fn match_all_false_regex() {
        let r = apply_manual_transform("a1b2c", "replace", r"\d", "X", true, None, false, "");
        assert_eq!(r, Ok("aXb2c".into()));
    }

    #[test]
    fn match_all_true_regex() {
        let r = apply_manual_transform("a1b2c", "replace", r"\d", "X", true, None, true, "");
        assert_eq!(r, Ok("aXbXc".into()));
    }

    #[test]
    fn match_all_false_literal() {
        let r = apply_manual_transform("aaa", "replace", "a", "X", false, None, false, "");
        assert_eq!(r, Ok("Xaa".into()));
    }

    #[test]
    fn case_upper() {
        let r = apply_manual_transform("abc", "replace", "abc", "def", false, None, true, "upper");
        assert_eq!(r, Ok("DEF".into()));
    }

    #[test]
    fn case_lower_empty_lookup() {
        let r = apply_manual_transform("ABC DEF", "replace", "", "", false, None, true, "lower");
        assert_eq!(r, Ok("abc def".into()));
    }

    #[test]
    fn case_capitalized() {
        let r = apply_manual_transform(
            "hello world",
            "replace",
            "",
            "",
            false,
            None,
            true,
            "capitalized",
        );
        assert_eq!(r, Ok("Hello World".into()));
    }

    #[test]
    fn case_title() {
        let r = apply_manual_transform(
            "S1E01 hello world",
            "replace",
            "",
            "",
            false,
            None,
            true,
            "title",
        );
        assert_eq!(r, Ok("S1e01 Hello World".into()));
    }

    #[test]
    fn empty_lookup_no_case_no_change() {
        let r = apply_manual_transform("abc", "replace", "", "", false, None, true, "");
        assert_eq!(r, Ok("abc".into()));
    }

    // ═══ TestStripSubLang ═══

    #[test]
    fn common_tags() {
        assert_eq!(strip_sub_lang("01.简体"), ("01".into(), "简体".into()));
        assert_eq!(strip_sub_lang("01.zh"), ("01".into(), "zh".into()));
        assert_eq!(strip_sub_lang("01.big5"), ("01".into(), "big5".into()));
        assert_eq!(
            strip_sub_lang("01.zh-hans"),
            ("01".into(), "zh-hans".into())
        );
    }

    #[test]
    fn traditional_and_gb_tags() {
        assert_eq!(strip_sub_lang("01.繁體"), ("01".into(), "繁體".into()));
        assert_eq!(strip_sub_lang("01.簡體"), ("01".into(), "簡體".into()));
        assert_eq!(strip_sub_lang("01.GB"), ("01".into(), "GB".into()));
        assert_eq!(strip_sub_lang("01.gb2312"), ("01".into(), "gb2312".into()));
        assert_eq!(strip_sub_lang("01.简"), ("01".into(), "简".into()));
    }

    #[test]
    fn no_tag() {
        assert_eq!(strip_sub_lang("01"), ("01".into(), "".into()));
    }

    #[test]
    fn tag_without_dot() {
        assert_eq!(strip_sub_lang("01简体"), ("01简体".into(), "".into()));
    }

    #[test]
    fn multiple_layers() {
        assert_eq!(strip_sub_lang("a.zh.zh"), ("a".into(), "zh.zh".into()));
    }

    #[test]
    fn long_tag_priority() {
        // zh-hans 优先于 zh 匹配
        assert_eq!(strip_sub_lang("a.zh-hans"), ("a".into(), "zh-hans".into()));
    }

    // ═══ TestMatchSubtitleFiles ═══

    fn names(pairs: &[(usize, Vec<(String, String)>)], v: usize) -> Vec<String> {
        let mut out = Vec::new();
        for (vi, sl) in pairs {
            if *vi == v {
                out.extend(sl.iter().map(|(sp, _)| {
                    Path::new(sp)
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .to_string()
                }));
            }
        }
        out
    }

    fn vs(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn l1_exact_name_any_order() {
        let videos = vs(&["dir/A.mkv", "dir/B.mkv"]);
        let subs = vs(&["dir/B.zh.ass", "dir/A.简体.ass"]);
        let pairs = match_subtitle_files(&videos, &subs);
        assert_eq!(names(&pairs, 0), ["A.简体.ass"]);
        assert_eq!(names(&pairs, 1), ["B.zh.ass"]);
    }

    #[test]
    fn l2_sequential() {
        let videos = vs(&["dir/01.mkv", "dir/02.mkv", "dir/03.mkv"]);
        let subs = vs(&["dir/01.ass", "dir/02.ass", "dir/03.zh.ass"]);
        let pairs = match_subtitle_files(&videos, &subs);
        assert_eq!(names(&pairs, 0), ["01.ass"]);
        assert_eq!(names(&pairs, 1), ["02.ass"]);
        assert_eq!(names(&pairs, 2), ["03.zh.ass"]);
    }

    #[test]
    fn natural_order() {
        // 自然排序：10 在 2 之后，否则 10 会配到 2 的字幕
        let videos = vs(&["dir/1.mkv", "dir/2.mkv", "dir/10.mkv"]);
        let subs = vs(&["dir/1.ass", "dir/10.ass", "dir/2.ass"]);
        let pairs = match_subtitle_files(&videos, &subs);
        assert_eq!(names(&pairs, 0), ["1.ass"]);
        assert_eq!(names(&pairs, 1), ["2.ass"]);
        assert_eq!(names(&pairs, 2), ["10.ass"]);
    }

    #[test]
    fn multi_sub_group() {
        let videos = vs(&["dir/01.mkv", "dir/02.mkv"]);
        let subs = vs(&["dir/01.简体.ass", "dir/01.繁体.ass", "dir/02.zh.ass"]);
        let pairs = match_subtitle_files(&videos, &subs);
        assert_eq!(names(&pairs, 0), ["01.简体.ass", "01.繁体.ass"]);
        assert_eq!(names(&pairs, 1), ["02.zh.ass"]);
    }

    #[test]
    fn ova_l1_rescue() {
        // OVA 不按数字顺序，靠 L1 同名兜底
        let videos = vs(&["dir/01.mkv", "dir/OVA.mkv"]);
        let subs = vs(&["dir/OVA.zh.ass", "dir/01.ass"]);
        let pairs = match_subtitle_files(&videos, &subs);
        assert_eq!(names(&pairs, 0), ["01.ass"]);
        assert_eq!(names(&pairs, 1), ["OVA.zh.ass"]);
    }

    #[test]
    fn unmatched_sub_untouched() {
        let videos = vs(&["dir/01.mkv"]);
        let subs = vs(&["dir/01.ass", "dir/stray.ass"]);
        let pairs = match_subtitle_files(&videos, &subs);
        assert_eq!(names(&pairs, 0), ["01.ass"]);
        assert_eq!(pairs.len(), 1);
    }

    #[test]
    fn missing_sub_shifts() {
        // 缺字幕时 L2 顺序错位（固有行为，固化文档化）；同名会被 L1 认领不漂移
        let videos = vs(&["dir/第01话.mkv", "dir/第02话.mkv", "dir/第03话.mkv"]);
        let subs = vs(&["dir/01.ass", "dir/03.ass"]);
        let pairs = match_subtitle_files(&videos, &subs);
        assert_eq!(names(&pairs, 0), ["01.ass"]);
        assert_eq!(names(&pairs, 1), ["03.ass"]);
        assert_eq!(names(&pairs, 2), Vec::<String>::new());
    }

    #[test]
    fn video_idx_preserves_input_order() {
        let videos = vs(&["dir/B.mkv", "dir/A.mkv"]);
        let subs = vs(&["dir/A.ass", "dir/B.ass"]);
        let pairs = match_subtitle_files(&videos, &subs);
        assert_eq!(names(&pairs, 0), ["B.ass"]);
        assert_eq!(names(&pairs, 1), ["A.ass"]);
    }

    // ═══ TestCompanionPosterRename ═══

    #[test]
    fn poster_suffix_registered() {
        assert!(COMPANION_SUFFIXES.contains(&"-poster.jpg"));
    }

    #[test]
    fn poster_follows_rename() {
        let d = tempfile::tempdir().unwrap();
        let poster = d.path().join("旧名-poster.jpg");
        fs::write(&poster, b"jpg").unwrap();
        rename_companion_files(&d.path().join("旧名.mp4"), &d.path().join("新名.mp4"));
        assert!(d.path().join("新名-poster.jpg").is_file());
        assert!(!poster.exists());
    }

    #[test]
    fn poster_not_overwritten() {
        let d = tempfile::tempdir().unwrap();
        fs::write(d.path().join("旧名-poster.jpg"), b"old").unwrap();
        fs::write(d.path().join("新名-poster.jpg"), b"new").unwrap();
        rename_companion_files(&d.path().join("旧名.mp4"), &d.path().join("新名.mp4"));
        assert_eq!(fs::read(d.path().join("新名-poster.jpg")).unwrap(), b"new");
        assert!(d.path().join("旧名-poster.jpg").is_file());
    }

    // ═══ TestParseCreationTime（Python tests/test_parse_creation_time.py 直译）═══

    #[test]
    fn iso8601_with_z() {
        let dt = parse_creation_time("2023-05-10T12:30:00Z").unwrap();
        assert_eq!(dt.year(), 2023);
        assert_eq!(dt.month(), 5);
        assert_eq!(dt.hour(), 12);
        assert_eq!(*dt.offset(), utc_offset());
    }

    #[test]
    fn iso8601_with_offset() {
        let dt = parse_creation_time("2024-01-15T08:00:00+08:00").unwrap();
        assert_eq!(dt.year(), 2024);
        assert_eq!(*dt.offset(), FixedOffset::east_opt(8 * 3600).unwrap());
    }

    #[test]
    fn iso8601_no_tz_treated_as_utc() {
        let dt = parse_creation_time("2023-05-10T12:30:00").unwrap();
        assert_eq!(*dt.offset(), utc_offset());
    }

    #[test]
    fn quicktime_format() {
        // QuickTime 使用 "YYYY:MM:DD HH:MM:SS" 格式
        let dt = parse_creation_time("2022:11:03 09:15:30").unwrap();
        assert_eq!(dt.year(), 2022);
        assert_eq!(dt.month(), 11);
        assert_eq!(dt.day(), 3);
        assert_eq!(*dt.offset(), utc_offset());
    }

    #[test]
    fn with_microseconds_and_tz() {
        let dt = parse_creation_time("2023-06-01T10:00:00.123456+00:00").unwrap();
        assert_eq!(dt.timestamp_subsec_micros(), 123456);
    }

    #[test]
    fn empty_string_returns_none() {
        assert!(parse_creation_time("").is_none());
    }

    #[test]
    fn garbage_returns_none() {
        assert!(parse_creation_time("not a date").is_none());
    }

    #[test]
    fn year_before_2000_returns_none() {
        // epoch 占位符（1970/1904 等）应被过滤
        assert!(parse_creation_time("1970-01-01T00:00:00Z").is_none());
        assert!(parse_creation_time("1904-01-01T00:00:00Z").is_none());
        assert!(parse_creation_time("1999-12-31T23:59:59Z").is_none());
    }

    #[test]
    fn year_2000_is_valid() {
        let dt = parse_creation_time("2000-01-01T00:00:00Z").unwrap();
        assert_eq!(dt.year(), 2000);
    }
}
