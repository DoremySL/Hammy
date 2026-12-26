//! 工具函数：文件 I/O、容错转换、终端显示（Python `batch_rename/utils.py` 对位）。

use std::fs;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use log::{error, info};
use md5::{Digest, Md5};
use serde_json::Value;
use walkdir::WalkDir;

use crate::env::LONG_PATH_PREFIX;
use crate::types::SummaryStats;

// ═══ 文件操作 ═══════════════════════════════════════════════════

/// Windows 长路径前缀；输入先转绝对、UNC 改走 `\\?\UNC\`，已带前缀原样返回（Python `to_long_path` 对位）。
pub fn to_long_path(path: impl AsRef<Path>) -> PathBuf {
    let p = path.as_ref();
    if p.to_string_lossy().strip_prefix(LONG_PATH_PREFIX).is_some() {
        return p.to_path_buf();
    }
    let abs: PathBuf = std::path::absolute(p).unwrap_or_else(|_| {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            std::env::current_dir().unwrap_or_default().join(p)
        }
    });
    let abs_str = abs.to_string_lossy();
    // UNC：去掉开头两个反斜杠，挂到 \\?\UNC\ 下
    if let Some(unc_rest) = abs_str.strip_prefix("\\\\") {
        PathBuf::from(format!("\\\\?\\UNC\\{unc_rest}"))
    } else {
        PathBuf::from(format!("{LONG_PATH_PREFIX}{abs_str}"))
    }
}

/// Python 对位 `os.path.exists(to_long_path(path))`（跟随符号链接）。
pub fn path_exists(path: impl AsRef<Path>) -> bool {
    fs::exists(to_long_path(path)).unwrap_or(false)
}

/// Python 对位 `os.stat(to_long_path(path))`（跟随符号链接）。
pub fn path_stat(path: impl AsRef<Path>) -> io::Result<fs::Metadata> {
    fs::metadata(to_long_path(path))
}

/// Python 对位 `os.replace`：失败返回 `(false, 错误描述)` 并记 error 日志，不 panic。
pub fn rename_file(src: impl AsRef<Path>, dst: impl AsRef<Path>) -> (bool, String) {
    match fs::rename(to_long_path(src), to_long_path(dst)) {
        Ok(()) => (true, String::new()),
        Err(e) => {
            error!("系统重命名失败: {e}");
            (false, e.to_string())
        }
    }
}

/// rmtree，Windows 只读项先去只读位再删（Python `shutil.rmtree(path, onexc)` 对位；符号链接/junction 根不删除）。
#[allow(clippy::permissions_set_readonly_false)]
pub fn force_rmtree(path: impl AsRef<Path>) -> io::Result<()> {
    let path = path.as_ref();
    // Python rmtree 先 os.lstat(根)；不存在 → FileNotFoundError 抛出
    let root_md = fs::symlink_metadata(path)?;
    if root_md.file_type().is_symlink() {
        return Ok(());
    }
    if !root_md.is_dir() {
        return Err(io::Error::from(io::ErrorKind::NotADirectory));
    }
    for entry in WalkDir::new(path).contents_first(true) {
        let entry = match entry {
            Ok(e) => e,
            Err(err) => {
                // 遍历中条目消失（NotFound）静默豁免；其余向上抛
                let depth = err.depth();
                let io_err = io::Error::from(err);
                if depth > 0 && io_err.kind() == io::ErrorKind::NotFound {
                    continue;
                }
                return Err(io_err);
            }
        };
        let p = entry.path();
        // walkdir 会把根目录也吐出来，删除动作对根同样适用
        let md = match entry.metadata() {
            Ok(md) => md,
            Err(e) => return Err(io::Error::other(e)),
        };
        if md.permissions().readonly() {
            let mut perms = md.permissions();
            perms.set_readonly(false);
            if let Err(e) = fs::set_permissions(p, perms) {
                if e.kind() == io::ErrorKind::NotFound {
                    // Python：删除报 FileNotFoundError → continue（不 chmod 不删）
                    continue;
                }
                return Err(e);
            }
        }
        let result = if md.is_dir() {
            fs::remove_dir(p)
        } else {
            fs::remove_file(p)
        };
        match result {
            Ok(()) => {}
            // Python：`except FileNotFoundError: continue/pass`（条目竞态消失）
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Python `shutil.rmtree(path, ignore_errors=True)` 对位：单条目失败忽略继续；根不存在/为文件静默返回（models_downloader.py:745 对位）。
#[allow(clippy::permissions_set_readonly_false)]
pub fn rmtree_ignore_errors(path: impl AsRef<Path>) {
    let path = path.as_ref();
    // 根 lstat 失败或符号链接/junction 根 → 不删除直接返回
    let Ok(root_md) = fs::symlink_metadata(path) else {
        return;
    };
    if root_md.file_type().is_symlink() {
        return;
    }
    if !root_md.is_dir() {
        return;
    }
    for entry in WalkDir::new(path).contents_first(true) {
        let Ok(entry) = entry else {
            continue; // 遍历错误（os.walk onerror）→ 跳过
        };
        let p = entry.path();
        if let Ok(md) = entry.metadata()
            && md.permissions().readonly()
        {
            let mut perms = md.permissions();
            perms.set_readonly(false);
            let _ = fs::set_permissions(p, perms);
        }
        // 逐条尽力删除：失败（占用/权限）→ onexc 忽略，继续其余条目
        if entry.file_type().is_dir() {
            let _ = fs::remove_dir(p);
        } else {
            let _ = fs::remove_file(p);
        }
    }
}

// ═══ 安全类型转换 ═══════════════════════════════════════════════
//
// Python 对位 `safe_int/safe_float`：失败返回 default；需区分「值为 0」与「字段缺失」时用 *_opt 变体。

/// 十进制数字（ASCII 与全角）→ 0..9。
#[inline]
pub fn py_decimal(c: char) -> Option<u32> {
    match c {
        '0'..='9' => Some(c as u32 - '0' as u32),
        '０'..='９' => Some(c as u32 - '０' as u32),
        _ => None,
    }
}

/// Python `int(str)` 对位：允许首尾空白、符号、数字间单个下划线、Unicode 十进制数字。
pub fn py_int_str(s: &str) -> Option<i64> {
    let s = py_trim(s);
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    if let Some(&c) = chars.peek()
        && (c == '+' || c == '-')
    {
        out.push(c);
        chars.next();
    }
    let mut prev_digit = false;
    let mut any = false;
    while let Some(c) = chars.next() {
        if let Some(d) = py_decimal(c) {
            out.push(char::from(b'0' + d as u8));
            prev_digit = true;
            any = true;
        } else if c == '_' && prev_digit && chars.peek().is_some_and(|n| py_decimal(*n).is_some()) {
            prev_digit = false;
        } else {
            return None;
        }
    }
    (any && prev_digit)
        .then(|| out.parse::<i64>().ok())
        .flatten()
}

/// Python `float(str)` 对位：在 `py_int_str` 规则上允许小数点/指数与 inf/nan。
pub fn py_float_str(s: &str) -> Option<f64> {
    let s = py_trim(s);
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    let mut prev_digit = false;
    while let Some(c) = chars.next() {
        if let Some(d) = py_decimal(c) {
            out.push(char::from(b'0' + d as u8));
            prev_digit = true;
        } else if c == '_' && prev_digit && chars.peek().is_some_and(|n| py_decimal(*n).is_some()) {
            prev_digit = false;
        } else {
            out.push(c);
            prev_digit = false;
        }
    }
    out.parse::<f64>().ok()
}

/// Python `int(v)` 容错移植：bool → 0/1；浮点向零截断；字符串 trim 解析（不做 float 回落）；其余 → default。
pub fn safe_int(v: &Value, default: i64) -> i64 {
    match v {
        Value::Bool(b) => i64::from(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i
            } else if let Some(f) = n.as_f64() {
                if f.is_finite()
                    && (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&f)
                {
                    f.trunc() as i64
                } else {
                    default
                }
            } else {
                default
            }
        }
        Value::String(s) => py_int_str(s).unwrap_or(default),
        _ => default,
    }
}

/// Python `float(v)` 容错移植：bool → 0.0/1.0；字符串 trim 后按 f64 解析；其余 → default。
pub fn safe_float(v: &Value, default: f64) -> f64 {
    match v {
        Value::Bool(b) => f64::from(i32::from(*b)),
        Value::Number(n) => n.as_f64().unwrap_or(default),
        Value::String(s) => py_float_str(s).unwrap_or(default),
        _ => default,
    }
}

/// `safe_int(v, None)` 对位：`int(v)` 会抛异常的输入一律返回 None。
pub fn safe_int_opt(v: Option<&Value>) -> Option<i64> {
    match v {
        None | Some(Value::Null) => None, // int(None) → TypeError
        Some(Value::Bool(b)) => Some(i64::from(*b)),
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                Some(i)
            } else if let Some(f) = n.as_f64() {
                // int(nan/inf/超出 i64 的极大数) 抛异常 → None（饱和近似）
                f.is_finite().then(|| f.trunc() as i64)
            } else {
                None
            }
        }
        // int("")/int("x")/int("5.0") 均抛 ValueError → None（不落 default 兜底）
        Some(Value::String(s)) => py_int_str(s),
        _ => None, // int(数组/对象) → TypeError
    }
}

/// `safe_float(v, None)` 对位：float() 抛异常的输入返回 None；"inf"/"nan"/"1e400" 文本两侧均 Some(inf/NaN)。
pub fn safe_float_opt(v: Option<&Value>) -> Option<f64> {
    match v {
        None | Some(Value::Null) => None, // float(None) → TypeError
        Some(Value::Bool(b)) => Some(f64::from(i32::from(*b))),
        Some(Value::Number(n)) => n.as_f64(), // 数值恒可转（i64/u64→f64 有损但成功）
        Some(Value::String(s)) => py_float_str(s),
        _ => None, // float(数组/对象) → TypeError
    }
}

// ═══ Python str.strip 语义 ═════════════════════════════════════

/// Python 空白判别：`str.isspace()` = Unicode 空白 + U+1C..U+1F（Rust `is_whitespace` 不含后者）。
pub fn py_is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// Python `str.strip()` 对位（全仓唯一实现）。
pub fn py_trim(s: &str) -> &str {
    s.trim_matches(py_is_space)
}

/// Python `str.lstrip()` 对位。
pub fn py_trim_start(s: &str) -> &str {
    s.trim_start_matches(py_is_space)
}

/// Python `str.rstrip()` 对位。
pub fn py_trim_end(s: &str) -> &str {
    s.trim_end_matches(py_is_space)
}

// ═══ 格式化 ════════════════════════════════════════════════════

/// 字节数人性化显示，Python 对位 `fmt_size`（GB/MB/KB/B 三段）。
pub fn fmt_size(size: f64) -> String {
    if size >= 1024.0 * 1024.0 * 1024.0 {
        return format!("{:.2} GB", size / 1024.0 / 1024.0 / 1024.0);
    }
    if size >= 1024.0 * 1024.0 {
        return format!("{:.1} MB", size / 1024.0 / 1024.0);
    }
    if size >= 1024.0 {
        return format!("{:.0} KB", size / 1024.0);
    }
    format!("{size} B")
}

/// Python 对位 round()：银行家舍入（round-half-even）。
pub fn python_round(x: f64) -> i64 {
    let f = x.floor();
    let diff = x - f;
    if diff > 0.5 {
        (f + 1.0) as i64
    } else if diff < 0.5 {
        f as i64
    } else {
        // 恰 0.5：取偶
        let fi = f as i64;
        if fi % 2 == 0 { fi } else { fi + 1 }
    }
}

/// Python `round(x, 2)` 对位。
pub fn py_round2(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.2}").parse().unwrap_or(x)
}

/// Python `round(x, 3)` 对位：按十进制正确舍入（非 scaled 乘除）。
pub fn py_round3(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.3}").parse().unwrap_or(x)
}

// ═══ 路径归一 ══════════════════════════════════════════════════

/// Windows 目录联接（junction，IO_REPARSE_TAG_MOUNT_POINT）判别：
/// std `is_symlink()` 对 junction 与真符号链接同为 true，须读 reparse tag。
pub fn is_junction(path: impl AsRef<Path>) -> bool {
    const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;
    let path = path.as_ref();
    let md = match fs::symlink_metadata(path) {
        Ok(md) => md,
        Err(_) => return false,
    };
    if !md.file_type().is_symlink() {
        return false;
    }
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_ATTRIBUTE_TAG_INFO, FILE_FLAG_BACKUP_SEMANTICS,
        FILE_FLAG_OPEN_REPARSE_POINT, FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ,
        FILE_SHARE_WRITE, FileAttributeTagInfo, GetFileInformationByHandleEx, OPEN_EXISTING,
    };
    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    unsafe {
        let handle = CreateFileW(
            wide.as_ptr(),
            FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            std::ptr::null_mut(),
        );
        if handle == INVALID_HANDLE_VALUE {
            return false;
        }
        let mut info: FILE_ATTRIBUTE_TAG_INFO = std::mem::zeroed();
        let ok = GetFileInformationByHandleEx(
            handle,
            FileAttributeTagInfo,
            &mut info as *mut FILE_ATTRIBUTE_TAG_INFO as *mut _,
            std::mem::size_of::<FILE_ATTRIBUTE_TAG_INFO>() as u32,
        );
        CloseHandle(handle);
        ok != 0 && info.ReparseTag == IO_REPARSE_TAG_MOUNT_POINT
    }
}

/// Python `os.path.normpath`（Windows）词法实现：分隔符归一为 `\`、
/// 折叠 `.`/`..`、压缩重复分隔符。覆盖本项目全部调用形态（绝对路径）；
/// 驱动器相对路径（`C:x`）等病态输入与 Python 有微差（已评估不出现）。
pub fn normpath(path: &str) -> String {
    if path.is_empty() {
        return ".".to_string();
    }
    let p = path.replace('/', "\\");
    // splitdrive：UNC（\\server\share）或盘符（X:）
    let (drive, rest) = if let Some(r) = p.strip_prefix("\\\\") {
        let mut it = r.splitn(2, '\\');
        let server = it.next().unwrap_or("");
        match it.next() {
            Some(rem) => {
                let share_end = rem.find('\\').unwrap_or(rem.len());
                let drive_len = 2 + server.len() + 1 + share_end;
                (&p[..drive_len], &p[drive_len..])
            }
            None => (p.as_str(), ""),
        }
    } else {
        let b = p.as_bytes();
        if b.len() >= 2 && b[1] == b':' && (b[0] as char).is_ascii_alphabetic() {
            (&p[..2], &p[2..])
        } else {
            ("", p.as_str())
        }
    };
    let initial_slashes = rest.starts_with('\\');
    let mut new_comps: Vec<&str> = Vec::new();
    for comp in rest.split('\\') {
        if comp.is_empty() || comp == "." {
            continue;
        }
        if comp != ".."
            || (!initial_slashes && new_comps.is_empty())
            || new_comps.last() == Some(&"..")
        {
            new_comps.push(comp);
        } else if !new_comps.is_empty() {
            new_comps.pop();
        }
        // else：绝对路径根上的 ".." 直接丢弃（normpath("\\..") == "\\"）
    }
    let joined = new_comps.join("\\");
    if joined.is_empty() {
        if initial_slashes {
            return format!("{drive}\\");
        }
        if drive.is_empty() {
            return ".".to_string();
        }
        return drive.to_string();
    }
    let slashes = if initial_slashes { "\\" } else { "" };
    format!("{drive}{slashes}{joined}")
}

/// Windows 路径小写与分隔符归一（与 Python os.path.normcase 一致，保共享缓存键一致）。
pub fn normcase(s: &str) -> String {
    use windows_sys::Win32::Globalization::{
        LCMAP_LOWERCASE, LCMapStringEx, LOCALE_NAME_INVARIANT,
    };
    let src: Vec<u16> = s.encode_utf16().collect();
    let map = |dst: *mut u16, cap: i32| unsafe {
        LCMapStringEx(
            LOCALE_NAME_INVARIANT,
            LCMAP_LOWERCASE,
            src.as_ptr(),
            src.len() as i32,
            dst,
            cap,
            std::ptr::null(),
            std::ptr::null(),
            0,
        )
    };
    let len = map(std::ptr::null_mut(), 0);
    let lower = if len > 0 {
        let mut dst = vec![0u16; len as usize];
        let n = map(dst.as_mut_ptr(), len);
        if n > 0 {
            String::from_utf16_lossy(&dst[..n as usize])
        } else {
            s.to_lowercase()
        }
    } else {
        s.to_lowercase()
    };
    lower.replace('/', "\\")
}

/// Python 对位 `os.path.normcase(os.path.normpath(p))`。
pub fn normcase_normpath(path: &str) -> String {
    normcase(&normpath(path))
}

/// Python `str(Path(...))`（Windows）对位：分隔符统一 `\`、去 `.` 组件、盘符根保留。
pub fn py_path_str(p: &Path) -> String {
    use std::path::Component;
    let comps: Vec<Component<'_>> = p.components().collect();
    if let [Component::CurDir] = comps[..] {
        return ".".to_string();
    }
    let mut out = String::new();
    let mut after_prefix = false;
    for c in comps {
        match c {
            Component::Prefix(pre) => {
                out.push_str(pre.as_os_str().to_string_lossy().as_ref());
                after_prefix = true;
            }
            Component::RootDir => {
                out.push('\\');
                after_prefix = false;
            }
            Component::CurDir => {}
            Component::ParentDir | Component::Normal(_) => {
                if !out.is_empty() && !out.ends_with('\\') && !after_prefix {
                    out.push('\\');
                }
                out.push_str(c.as_os_str().to_string_lossy().as_ref());
                after_prefix = false;
            }
        }
    }
    if out.is_empty() {
        out.push('.');
    }
    out
}

// ═══ 公共哈希 / 语言 / 时间戳工具 ═════════════════════════════

/// 抽样 MD5：<= 2*chunk 读全文件；否则 mid_tail 读中段+尾段各 chunk，否则首+尾。
pub fn partial_file_md5(
    path: impl AsRef<Path>,
    chunk_size: usize,
    size_hint: Option<u64>,
    mid_tail: bool,
) -> io::Result<String> {
    let lp = to_long_path(path);
    let size = match size_hint {
        Some(s) => s,
        None => fs::metadata(&lp)?.len(),
    };
    let mut f = fs::File::open(&lp)?;
    let mut h = Md5::new();
    let mut buf = vec![0u8; 65536];
    if size <= (chunk_size as u64) * 2 {
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
    } else {
        if mid_tail {
            f.seek(SeekFrom::Start((size - chunk_size as u64) / 2))?;
        }
        let mut rem = chunk_size;
        while rem > 0 {
            let want = rem.min(buf.len());
            let n = f.read(&mut buf[..want])?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
            rem -= n;
        }
        f.seek(SeekFrom::Start(size - chunk_size as u64))?;
        let mut rem = chunk_size;
        while rem > 0 {
            let want = rem.min(buf.len());
            let n = f.read(&mut buf[..want])?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
            rem -= n;
        }
    }
    Ok(format!("{:x}", h.finalize()))
}

/// 提示词语言归一：仅 `"en"`（忽略大小写和首尾空白）返回 `"en"`，其余 `"zh"`。
pub fn norm_language(lang: &str) -> &'static str {
    if lang.trim().eq_ignore_ascii_case("en") {
        "en"
    } else {
        "zh"
    }
}

/// 校验并解析 `H:MM:SS` / `HH:MM:SS` / `HHH:MM:SS` 时间戳为秒数。
pub fn parse_hms_seconds(s: &str) -> Option<i64> {
    let mut parts = s.split(':');
    let h_str = parts.next()?;
    let m_str = parts.next()?;
    let s_str = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if !(1..=3).contains(&h_str.len()) || m_str.len() != 2 || s_str.len() != 2 {
        return None;
    }
    if !h_str.bytes().all(|b| b.is_ascii_digit())
        || !m_str.bytes().all(|b| b.is_ascii_digit())
        || !s_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let h: i64 = h_str.parse().ok()?;
    let m: i64 = m_str.parse().ok()?;
    let sec: i64 = s_str.parse().ok()?;
    Some(h * 3600 + m * 60 + sec)
}

/// 判断字符串是否符合 `thumb_time` 格式（`^\d{1,3}:\d{2}:\d{2}$`）。
pub fn is_valid_thumb_time(s: &str) -> bool {
    parse_hms_seconds(s).is_some()
}

// ═══ 文本 / 日志汇总 ═══════════════════════════════════════════

/// 重试提示文案。
pub fn retry_hint(retries: i64, success: bool) -> String {
    if retries <= 0 {
        return String::new();
    }
    if success {
        format!(" (重试 {retries} 次后成功)")
    } else {
        format!(" (重试 {retries} 次)")
    }
}

/// 输出批处理结果汇总报告。
pub fn print_summary(summary: &SummaryStats) {
    let time_str = if summary.elapsed != 0.0 {
        format!(" (耗时 {:.0}秒)", summary.elapsed)
    } else {
        String::new()
    };
    let mut parts = vec![format!("成功 {}", summary.ok)];
    if summary.skipped > 0 {
        parts.push(format!("跳过 {}", summary.skipped));
    }
    if summary.error > 0 {
        parts.push(format!("失败 {}", summary.error));
    }
    if summary.cancelled > 0 {
        parts.push(format!("已取消 {}", summary.cancelled));
    }
    let avg = if summary.processed_count > 0 && summary.elapsed != 0.0 {
        format!(
            " | 平均 {:.1} 秒/视频",
            summary.elapsed / summary.processed_count as f64
        )
    } else {
        String::new()
    };
    info!("批量重命名完成{time_str}：{}{avg}", parts.join("，"));
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn safe_int_and_float_cases() {
        assert_eq!(safe_int(&json!("5"), 0), 5);
        assert_eq!(safe_int(&Value::Null, 0), 0);
        assert_eq!(safe_int(&json!("x"), 7), 7);
        assert_eq!(safe_int(&json!(3.9), 0), 3);
        assert_eq!(safe_int(&json!(-3.9), 0), -3);
        assert_eq!(safe_int(&json!(true), 0), 1);
        assert_eq!(safe_int(&json!("5.0"), 9), 9);

        assert_eq!(safe_float(&json!("1.5"), 0.0), 1.5);
        assert_eq!(safe_float(&Value::Null, 0.0), 0.0);
        assert_eq!(safe_float(&json!("x"), 2.5), 2.5);
        assert_eq!(safe_float(&json!("  1.5  "), 0.0), 1.5);
        assert_eq!(safe_float(&json!(true), 0.0), 1.0);
    }

    #[test]
    fn fmt_size_cases() {
        assert_eq!(fmt_size(0.0), "0 B");
        assert_eq!(fmt_size(500.0), "500 B");
        assert_eq!(fmt_size(1024.0), "1 KB");
        assert_eq!(fmt_size(1536.0), "2 KB");
        assert_eq!(fmt_size(1024.0 * 1024.0), "1.0 MB");
        assert_eq!(fmt_size(1536.0 * 1024.0 * 1024.0), "1.50 GB");
    }

    #[test]
    fn hms_and_language_helpers() {
        assert_eq!(parse_hms_seconds("0:00:05"), Some(5));
        assert_eq!(parse_hms_seconds("00:12:34"), Some(754));
        assert_eq!(parse_hms_seconds("123:45:56"), Some(123 * 3600 + 45 * 60 + 56));
        assert_eq!(parse_hms_seconds("10:00"), None);
        assert_eq!(parse_hms_seconds("1:2:3"), None);
        assert_eq!(norm_language(" EN "), "en");
        assert_eq!(norm_language("zh"), "zh");
    }

    #[cfg(windows)]
    #[test]
    fn to_long_path_cases() {
        let abs = to_long_path("definitely_not_exists_dir_xyz/foo.mp4");
        let s = abs.to_string_lossy().to_string();
        assert!(s.starts_with("\\\\?\\") && s.ends_with("definitely_not_exists_dir_xyz\\foo.mp4"));
        assert_eq!(
            to_long_path("\\\\?\\C:\\some\\path"),
            PathBuf::from("\\\\?\\C:\\some\\path")
        );
        assert_eq!(
            to_long_path("\\\\server\\share\\dir\\file.mp4").to_string_lossy(),
            "\\\\?\\UNC\\server\\share\\dir\\file.mp4"
        );
    }

    #[test]
    fn force_rmtree_removes_tree_and_readonly() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path().join("tree");
        fs::create_dir_all(root.join("sub")).unwrap();
        fs::write(root.join("a.txt"), "x").unwrap();
        let ro = root.join("sub").join("ro.txt");
        fs::write(&ro, "x").unwrap();
        let mut perms = fs::metadata(&ro).unwrap().permissions();
        perms.set_readonly(true);
        fs::set_permissions(&ro, perms).unwrap();
        force_rmtree(&root).unwrap();
        assert!(!root.exists());
    }
}
