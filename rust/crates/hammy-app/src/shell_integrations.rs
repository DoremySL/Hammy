//! 对话框类与 shell 集成命令（api_call 二级分发表，覆盖 8 个 Python API；真值源 api_mixins/）。

use serde_json::{json, Value};
use tauri::{AppHandle, Manager};
use tauri_plugin_dialog::DialogExt;

use crate::services::env;
use crate::services::prompts;

// ═══ 二级分发表（api_ext） ═══════════════════════════════════════════

/// 方法名清单（与 `dispatch_ext` 的 match 分支一一对应，两处需同步）。
pub const EXT_METHODS: &[&str] = &[
    "pick_files",
    "pick_folders",
    "import_term_library",
    "export_term_library",
    "play_video",
    "open_in_explorer",
    "open_bing_search",
    "move_to_recycle",
];

/// 二级分发表：命中 → `Some(结果)`；未命中 → `None`（调用方回落主表）。
pub fn dispatch_ext(
    app: &AppHandle,
    method: &str,
    args: &[Value],
) -> Option<Result<Value, String>> {
    match method {
        "pick_files" => Some(pick_files_cmd(app)),
        "pick_folders" => Some(pick_folders_cmd(app)),
        "import_term_library" => Some(import_term_library_cmd(app)),
        "export_term_library" => Some(export_term_library_cmd(app, args)),
        "play_video" => Some(play_video_cmd(args)),
        "open_in_explorer" => Some(open_in_explorer_cmd(args)),
        "open_bing_search" => Some(open_bing_search_cmd(args)),
        "move_to_recycle" => Some(move_to_recycle_cmd(args)),
        _ => None,
    }
}

// ═══ 对话框目录记忆（Python system.py `_initial_dir` / `_remember_dir`） ═══

/// Python `self._last_dir`（api.py:36）对位：进程级内存，不落 config.json。
static LAST_DIR: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

fn last_dir() -> String {
    LAST_DIR.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Python system.py `_initial_dir` 对位：`_last_dir` 优先，兜底 exe 所在目录。
fn initial_dir() -> std::path::PathBuf {
    let last = last_dir();
    if !last.is_empty() && std::path::Path::new(&last).is_dir() {
        return std::path::PathBuf::from(last);
    }
    env::app_root()
}

/// Python system.py `_remember_dir` 对位。
fn remember_dir(paths: &[String], is_folder: bool) {
    let Some(first) = paths.first() else {
        return; // Python: if not paths: return
    };
    if first.is_empty() {
        return;
    }
    let p = std::path::Path::new(first);
    let target = if is_folder && p.is_dir() {
        p.to_path_buf()
    } else {
        match p.parent() {
            Some(par) => par.to_path_buf(),
            None => return,
        }
    };
    if target.is_dir() {
        *LAST_DIR.lock().unwrap_or_else(|e| e.into_inner()) = target.to_string_lossy().into_owned();
    }
}

// ═══ 纯函数（URL / pFrom / explorer 参数构造；内联测试对位 Python 实测值） ═══

/// Python `urllib.parse.quote(s)`（safe='/'）逐字对位；实测参考值见 tests。
pub fn py_url_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'~' | b'/') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Python system.py `open_bing_search` 的 URL 构造对位。
pub fn bing_url(query: &str) -> String {
    format!("https://bing.com/search?q={}", py_url_quote(query))
}

/// Python `_recycle_files` pFrom 对位：`\0` 分隔 + 双 `\0` 结尾（调用方再补 UTF-16 终结 NUL）。
pub fn recycle_p_from(targets: &[String]) -> String {
    let mut s = targets.join("\0");
    s.push('\0');
    s.push('\0');
    s
}

/// Python media.py:61 对位：ALLOWUNDO|NOCONFIRMATION|SILENT|NOERRORUI（windows-sys FOF_* 为 u32，此处收窄 u16）。
pub(crate) const fn recycle_flags() -> u16 {
    (0x40 | 0x10 | 0x4 | 0x400) as u16
}

/// Python system.py `open_in_explorer` 参数构造对位（引号只包路径）。
pub fn explorer_select_args(path: &str) -> String {
    format!("/select,\"{path}\"")
}

/// 视频过滤器扩展名数组（glob 拆分，排序与 Python 一致）。
pub(crate) fn video_filter_exts() -> Vec<String> {
    env::video_filter_glob()
        .split(';')
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.trim()
                .trim_start_matches('*')
                .trim_start_matches('.')
                .to_string()
        })
        .collect()
}

/// Python `Path.write_text` 换行翻译对位（\n → os.linesep；字符串内字面 \n 不受影响）。
pub(crate) fn py_write_text_newlines(s: &str) -> String {
    if cfg!(windows) {
        s.replace('\n', "\r\n")
    } else {
        s.to_string()
    }
}

// ═══ 参数解析（纯函数；已知方法参数错 → Err，文案与主表 lib.rs 一致） ═══

/// 参数取字符串（lib.rs `arg_str` 同款，模块自治）。
fn arg_str(args: &[Value], idx: usize, name: &str) -> Result<String, String> {
    args.get(idx)
        .and_then(Value::as_str)
        .map(|s| s.to_string())
        .ok_or_else(|| format!("参数 {name} 必须是字符串"))
}

/// 参数取字符串数组（lib.rs 同款）。
fn arg_str_list(args: &[Value], idx: usize, name: &str) -> Result<Vec<String>, String> {
    args.get(idx)
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .ok_or_else(|| format!("参数 {name} 必须是列表"))
}

// ═══ 文件/文件夹选择对话框（Python system.py `pick_files` / `pick_folders`） ═══

/// 主窗存在时作为对话框 owner（模态化，Python WinForms owner 对位）。
fn file_dialog(app: &AppHandle) -> tauri_plugin_dialog::FileDialogBuilder<tauri::Wry> {
    let builder = app.dialog().file();
    match app.get_webview_window("main") {
        Some(win) => builder.set_parent(&win),
        None => builder,
    }
}

/// `pick_files` 命令体（Python system.py `pick_files` 对位）。
fn pick_files_cmd(app: &AppHandle) -> Result<Value, String> {
    let exts = video_filter_exts();
    let ext_refs: Vec<&str> = exts.iter().map(String::as_str).collect();
    let label = format!("视频文件 ({})", env::video_filter_glob());
    let picked = file_dialog(app)
        .set_directory(initial_dir())
        .add_filter(&label, &ext_refs)
        .blocking_pick_files();
    let paths = match picked {
        None => return Ok(json!([])),
        Some(list) => filepath_list_to_strings(list),
    };
    if paths.is_empty() {
        // Python: if not result: return []
        return Ok(json!([]));
    }
    remember_dir(&paths, false);
    Ok(json!(paths))
}

/// `pick_folders` 命令体（Python system.py:89-96 对位）。
fn pick_folders_cmd(app: &AppHandle) -> Result<Value, String> {
    let picked = file_dialog(app)
        .set_directory(initial_dir())
        .blocking_pick_folders();
    let paths = match picked {
        None => return Ok(json!([])),
        Some(list) => filepath_list_to_strings(list),
    };
    if paths.is_empty() {
        return Ok(json!([]));
    }
    remember_dir(&paths, true);
    Ok(json!(paths))
}

/// FilePath → 普通路径串（`simplified()` 剥 `\\?\` 前缀，对齐 Python）。
fn filepath_to_string(p: tauri_plugin_dialog::FilePath) -> String {
    p.simplified()
        .into_path()
        .map(|pb| pb.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn filepath_list_to_strings(list: Vec<tauri_plugin_dialog::FilePath>) -> Vec<String> {
    list.into_iter().map(filepath_to_string).collect()
}

// ═══ 词条检索导入/导出（Python config_presets.py:69-139 对位） ═══

/// `import_term_library` 命令体（Python config_presets.py 对位，文案逐字）。
fn import_term_library_cmd(app: &AppHandle) -> Result<Value, String> {
    let picked = file_dialog(app)
        .set_directory(initial_dir())
        .add_filter("JSON 文件 (*.json)", &["json"])
        .blocking_pick_file();
    let Some(fp) = picked else {
        return Ok(json!({"ok": false, "cancelled": true}));
    };
    let path = filepath_to_string(fp);
    // Python: json.loads(Path(path).read_text(encoding="utf-8"))（读/解析同一 try）
    let data: Value = match std::fs::read_to_string(&path)
        .map_err(|e| e.to_string())
        .and_then(|text| serde_json::from_str(&text).map_err(|e| e.to_string()))
    {
        Ok(d) => d,
        Err(e) => return Ok(json!({"ok": false, "error": format!("读取/解析失败: {e}")})),
    };
    // Python: isinstance 分支（list → items；dict → data["items"]；其他 → 结构错误）
    let items = match &data {
        Value::Array(_) => data.clone(),
        Value::Object(_) => data
            .get("items")
            .cloned()
            .unwrap_or_else(|| Value::Array(Vec::new())),
        _ => return Ok(json!({"ok": false, "error": "JSON 结构不符合预期"})),
    };
    let norm = prompts::normalize_term_library_items(&items);
    if norm.as_array().is_none_or(|a| a.is_empty()) {
        return Ok(json!({"ok": false, "error": "文件中没有有效标签"}));
    }
    // Python: self._remember_dir([path])
    remember_dir(std::slice::from_ref(&path), false);
    Ok(json!({"ok": true, "items": norm}))
}

/// `export_term_library` 命令体（Python config_presets.py 对位）。
fn export_term_library_cmd(app: &AppHandle, args: &[Value]) -> Result<Value, String> {
    let items = match args.first() {
        Some(v) if !v.is_null() => v.clone(),
        _ => prompts::load_term_library()
            .get("items")
            .cloned()
            .unwrap_or_else(|| json!([])),
    };
    let picked = file_dialog(app)
        .set_directory(initial_dir())
        .set_file_name("term_library.json")
        .add_filter("JSON 文件 (*.json)", &["json"])
        .blocking_save_file();
    let Some(fp) = picked else {
        return Ok(json!({"ok": false, "cancelled": true}));
    };
    let path = filepath_to_string(fp);
    let data = prompts::normalize_term_library_items(&items);
    // Python: dumps 与写盘同在 try 内，失败 → `写入失败: {e}`
    let text = match serde_json::to_string_pretty(&data) {
        Ok(t) => py_write_text_newlines(&t),
        Err(e) => return Ok(json!({"ok": false, "error": format!("写入失败: {e}")})),
    };
    match std::fs::write(&path, text) {
        Ok(()) => {}
        Err(e) => return Ok(json!({"ok": false, "error": format!("写入失败: {e}")})),
    }
    remember_dir(std::slice::from_ref(&path), false);
    Ok(json!({"ok": true, "path": path}))
}

// ═══ 播放 / 资源管理器 / 浏览器（Python media.py / system.py） ═══

/// `play_video` 命令体（Python media.py:172-180 对位，文案逐字）。
fn play_video_cmd(args: &[Value]) -> Result<Value, String> {
    let path = arg_str(args, 0, "path")?;
    if !std::path::Path::new(&path).is_file() {
        return Ok(json!({"ok": false, "error": "文件不存在"}));
    }
    match shell_open(&path, "") {
        Ok(()) => Ok(json!({"ok": true})),
        Err(e) => Ok(json!({"ok": false, "error": e})),
    }
}

/// `open_in_explorer` 命令体（Python system.py:110-120 对位）。
fn open_in_explorer_cmd(args: &[Value]) -> Result<Value, String> {
    let path = arg_str(args, 0, "path")?;
    match explorer_select(&path) {
        Ok(()) => Ok(json!({"ok": true})),
        Err(e) => Ok(json!({"ok": false, "error": e})),
    }
}

/// `open_bing_search` 命令体（Python system.py:122-130 对位，文案逐字）。
fn open_bing_search_cmd(args: &[Value]) -> Result<Value, String> {
    let query = arg_str(args, 0, "query")?;
    let url = bing_url(&query);
    match shell_open(&url, "") {
        Ok(()) => Ok(json!({"ok": true})),
        Err(e) => Ok(json!({"ok": false, "error": format!("打开浏览器失败: {e}")})),
    }
}

/// ShellExecuteW `os.startfile` 对位；返回值 ≤ 32 视为失败。
#[cfg(windows)]
fn shell_open(target: &str, params: &str) -> Result<(), String> {
    use windows_sys::Win32::UI::Shell::ShellExecuteW;
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

    let operation = to_wide("open");
    let file = to_wide(target);
    // 空参数传 NULL（os.startfile None 对位）；非空需绑定保活
    let param_storage = if params.is_empty() {
        None
    } else {
        Some(to_wide(params))
    };
    let param_ptr = param_storage
        .as_ref()
        .map_or(std::ptr::null(), |v| v.as_ptr());
    let hinst = unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            operation.as_ptr(),
            file.as_ptr(),
            param_ptr,
            std::ptr::null(),
            SW_SHOWNORMAL,
        )
    };
    // HINSTANCE > 32 即成功（os.startfile 同语义）
    if hinst as isize > 32 {
        Ok(())
    } else {
        Err(format!("ShellExecuteW 返回 {}", hinst as isize))
    }
}

#[cfg(not(windows))]
fn shell_open(_target: &str, _params: &str) -> Result<(), String> {
    Err("仅 Windows 支持此操作".to_string())
}

/// 系统默认浏览器打开 URL（Python `webbrowser.open` 对位；services 层禁 FFI 收口于此）。
pub fn open_url_default_browser(url: &str) -> Result<(), String> {
    shell_open(url, "")
}

/// explorer `/select`：ShellExecuteW 派生（Python subprocess CREATE_NO_WINDOW 等价）。
#[cfg(windows)]
fn explorer_select(path: &str) -> Result<(), String> {
    use windows_sys::Win32::UI::Shell::ShellExecuteW;
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

    let operation = to_wide("open");
    let file = to_wide("explorer");
    let params = to_wide(&explorer_select_args(path));
    let hinst = unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            operation.as_ptr(),
            file.as_ptr(),
            params.as_ptr(),
            std::ptr::null(),
            SW_SHOWNORMAL,
        )
    };
    if hinst as isize > 32 {
        Ok(())
    } else {
        Err(format!("ShellExecuteW 返回 {}", hinst as isize))
    }
}

#[cfg(not(windows))]
fn explorer_select(_path: &str) -> Result<(), String> {
    Err("仅 Windows 支持此操作".to_string())
}

/// UTF-16（NUL 终结）编码，Win32 宽字符入参用。
#[cfg(windows)]
fn to_wide(s: &str) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    std::ffi::OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

// ═══ 回收站（Python media.py:31-66 `_recycle_files` + :159-168 `move_to_recycle`） ═══

/// Python `_recycle_files` 逐字对位：is_file 过滤、空目标提前返回、批量 SHFileOperationW。
fn recycle_files(paths: &[String]) -> (Vec<String>, Vec<String>) {
    let mut errors: Vec<String> = Vec::new();
    let mut targets: Vec<String> = Vec::new();
    for p in paths {
        if std::path::Path::new(p).is_file() {
            targets.push(p.clone());
        } else {
            errors.push(format!("{}: 文件不存在", py_path_name(p)));
        }
    }
    if targets.is_empty() {
        return (Vec::new(), errors);
    }
    #[cfg(windows)]
    {
        let (res, aborted) = shfileop_delete(&targets);
        let mut moved = Vec::new();
        let mut still_exist = Vec::new();
        for p in &targets {
            if std::path::Path::new(p).exists() {
                still_exist.push(p.clone());
            } else {
                moved.push(p.clone());
            }
        }
        if res != 0 || aborted {
            for p in &still_exist {
                errors.push(format!("{}: 移入回收站失败", py_path_name(p)));
            }
        }
        (moved, errors)
    }
    #[cfg(not(windows))]
    {
        // Python os.name != "nt" 分支逐字
        for p in &targets {
            errors.push(format!("{}: 仅 Windows 支持回收站", py_path_name(p)));
        }
        (Vec::new(), errors)
    }
}

/// Python `Path(p).name` 对位（lib.rs 同款）；盘根/空串回退原串（与 Python 差异，实际不可达）。
fn py_path_name(p: &str) -> String {
    std::path::Path::new(p)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| p.to_string())
}

/// 批量 FO_DELETE（→ 回收站）：返回 `(SHFileOperationW 返回码, fAnyOperationsAborted)`。
#[cfg(windows)]
fn shfileop_delete(targets: &[String]) -> (i32, bool) {
    use windows_sys::Win32::UI::Shell::{SHFileOperationW, FO_DELETE, SHFILEOPSTRUCTW};

    // pFrom 双 NUL 结尾 + 终结 NUL，生命周期覆盖调用
    let mut from: Vec<u16> = recycle_p_from(targets).encode_utf16().collect();
    from.push(0);

    let mut op: SHFILEOPSTRUCTW = unsafe { std::mem::zeroed() };
    op.wFunc = FO_DELETE;
    op.pFrom = from.as_ptr();
    op.pTo = std::ptr::null();
    op.fFlags = recycle_flags();
    let res = unsafe { SHFileOperationW(&mut op) };
    (res, op.fAnyOperationsAborted != 0)
}

/// `move_to_recycle` 命令体（Python media.py:159-168 对位；ok 恒 true，失败详情在 errors）。
fn move_to_recycle_cmd(args: &[Value]) -> Result<Value, String> {
    let paths = arg_str_list(args, 0, "paths")?;
    let (moved, errors) = recycle_files(&paths);
    // Python: old_dirs = [str(Path(fp).parent) for fp in moved]
    let old_dirs: Vec<String> = moved
        .iter()
        .map(|fp| {
            std::path::Path::new(fp)
                .parent()
                .map(|d| d.to_string_lossy().to_string())
                .unwrap_or_default()
        })
        .collect();
    crate::services::discovery::prune_excluded_dirs(&old_dirs);
    // Python try/except 兜底由 scan_all 内部承担
    let scan = crate::services::discovery::scan_all();
    Ok(json!({"ok": true, "moved": moved.len(), "errors": errors, "scan": scan}))
}

// ═══ 内联测试（模块注册进 lib.rs 后随 `cargo test -p hammy-app --lib` 生效） ═══

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // ── py_url_quote / bing_url（Python 3.11 urllib.parse.quote 实测参考值） ──

    #[test]
    fn py_url_quote_matches_python() {
        assert_eq!(
            py_url_quote("你好 世界"),
            "%E4%BD%A0%E5%A5%BD%20%E4%B8%96%E7%95%8C"
        );
        assert_eq!(py_url_quote("a/b"), "a/b");
        assert_eq!(py_url_quote("a&b=c d"), "a%26b%3Dc%20d");
        assert_eq!(py_url_quote("100%"), "100%25");
        assert_eq!(py_url_quote("+~._-"), "%2B~._-");
        assert_eq!(py_url_quote("*()[]"), "%2A%28%29%5B%5D");
        assert_eq!(py_url_quote(""), "");
        assert_eq!(py_url_quote("ABCxyz019"), "ABCxyz019");
    }

    #[test]
    fn bing_url_shape() {
        assert_eq!(
            bing_url("你好 世界"),
            "https://bing.com/search?q=%E4%BD%A0%E5%A5%BD%20%E4%B8%96%E7%95%8C"
        );
        assert_eq!(bing_url(""), "https://bing.com/search?q=");
        assert_eq!(bing_url("a/b"), "https://bing.com/search?q=a/b");
    }

    // ── recycle pFrom 双 NUL 构造 ──

    #[test]
    fn recycle_p_from_double_nul() {
        assert_eq!(
            recycle_p_from(&["a.mp4".to_string(), "b.mkv".to_string()]),
            "a.mp4\0b.mkv\0\0"
        );
        assert_eq!(recycle_p_from(&["x".to_string()]), "x\0\0");
        assert_eq!(recycle_p_from(&[]), "\0\0");
    }

    #[test]
    fn recycle_flags_match_python() {
        assert_eq!(recycle_flags(), 0x454);
        #[cfg(windows)]
        {
            use windows_sys::Win32::UI::Shell::{
                FOF_ALLOWUNDO, FOF_NOCONFIRMATION, FOF_NOERRORUI, FOF_SILENT,
            };
            assert_eq!(
                recycle_flags(),
                (FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI) as u16
            );
        }
    }

    // ── explorer /select 参数形态 ──

    #[test]
    fn explorer_select_args_form() {
        assert_eq!(
            explorer_select_args("C:\\a b\\c.mp4"),
            "/select,\"C:\\a b\\c.mp4\""
        );
        assert_eq!(explorer_select_args("D:\\v.mp4"), "/select,\"D:\\v.mp4\"");
    }

    // ── 视频过滤器扩展名数组（glob 拆分序 = 排序序） ──

    #[test]
    fn video_filter_exts_matches_sorted_exts() {
        let mut expected: Vec<String> = env::video_exts()
            .iter()
            .map(|e| e.trim_start_matches('.').to_string())
            .collect();
        expected.sort();
        let exts = video_filter_exts();
        assert_eq!(exts, expected);
        // rfd 要求裸扩展名（rfd 自拼 "*.{ext}"）
        assert!(exts
            .iter()
            .all(|e| !e.is_empty() && !e.contains('*') && !e.contains('.')));
    }

    // ── 导出写盘换行翻译（Python TextIOWrapper newline=None 对位） ──

    #[test]
    fn write_text_newlines_translation() {
        let dumped = "{\n  \"a\": \"x\\ny\"\n}";
        let translated = py_write_text_newlines(dumped);
        #[cfg(windows)]
        {
            assert_eq!(translated, "{\r\n  \"a\": \"x\\ny\"\r\n}");
        }
        #[cfg(not(windows))]
        assert_eq!(translated, dumped);
    }

    // ── 参数解析：已知名参数错 → Err（文案与主表 lib.rs 一致） ──

    #[test]
    fn arg_errors_match_main_table_style() {
        assert_eq!(
            arg_str_list(&[json!("not-a-list")], 0, "paths").unwrap_err(),
            "参数 paths 必须是列表"
        );
        assert_eq!(
            arg_str(&[json!(1)], 0, "path").unwrap_err(),
            "参数 path 必须是字符串"
        );
        assert_eq!(
            arg_str(&[], 0, "path").unwrap_err(),
            "参数 path 必须是字符串"
        );
        assert_eq!(
            arg_str_list(&[json!([1, 2])], 0, "paths"),
            Ok(Vec::<String>::new())
        );
        assert_eq!(
            arg_str_list(&[json!(5)], 0, "paths").unwrap_err(),
            "参数 paths 必须是列表"
        );
    }

    // ── 分发表清单完整性（match 与 EXT_METHODS 同步的人工契约 + 测试护栏） ──

    #[test]
    fn ext_methods_table_complete() {
        assert_eq!(EXT_METHODS.len(), 8);
        let mut sorted = EXT_METHODS.to_vec();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), EXT_METHODS.len(), "方法名重复");
        for name in EXT_METHODS {
            assert!(name.chars().all(|c| c.is_ascii_lowercase() || c == '_'));
        }
    }

    // ── recycle_files 前置过滤（只读元数据，不触碰回收站/不写盘） ──

    #[test]
    fn recycle_files_reports_missing_paths_without_shell_call() {
        let paths = vec![
            "C:\\__hammy_no_such_file_9x__.mp4".to_string(),
            "C:\\__hammy_no_such_dir_9x__".to_string(),
        ];
        let (moved, errors) = recycle_files(&paths);
        assert!(moved.is_empty());
        assert_eq!(
            errors,
            vec![
                "__hammy_no_such_file_9x__.mp4: 文件不存在".to_string(),
                "__hammy_no_such_dir_9x__: 文件不存在".to_string(),
            ]
        );
    }

    #[cfg(not(windows))]
    #[test]
    fn recycle_files_non_windows_reports_unsupported() {
        let paths = vec!["/dev/null-placeholder.mp4".to_string()];
        let (moved, errors) = recycle_files(&paths);
        assert!(moved.is_empty());
        assert_eq!(
            errors,
            vec!["null-placeholder.mp4: 仅 Windows 支持回收站".to_string()]
        );
    }

    // ── 对话框目录记忆回路（内存态，不落盘） ──

    #[test]
    fn last_dir_roundtrip() {
        let base = std::env::temp_dir();
        let marker = base.join("__hammy_marker__.mp4");
        remember_dir(&[marker.to_string_lossy().into_owned()], false);
        assert_eq!(initial_dir(), base);
        remember_dir(&[base.to_string_lossy().into_owned()], true);
        assert_eq!(initial_dir(), base);
        remember_dir(&[], false);
        assert_eq!(initial_dir(), base);
    }
}
