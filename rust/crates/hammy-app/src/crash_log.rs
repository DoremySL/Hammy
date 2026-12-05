//! 全局崩溃日志（Python `gui_app/app.py` CRASH_LOG 段对位）：panic 钩子写日志并至多弹一次错误框。

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;

use crate::services::py_compat::tail_chars;

/// 测试用目录 override（None = 用系统 %TEMP%）。
static DIR_OVERRIDE: RwLock<Option<PathBuf>> = RwLock::new(None);

/// 设置崩溃日志目录（测试 seam；正常代码不应调用）。
pub fn set_dir_for_tests(dir: PathBuf) {
    *DIR_OVERRIDE.write().unwrap() = Some(dir);
}

fn crash_dir() -> PathBuf {
    DIR_OVERRIDE
        .read()
        .unwrap()
        .clone()
        .unwrap_or_else(std::env::temp_dir)
}

/// Python: `CRASH_LOG = Path(tempfile.gettempdir()) / "video_rename_gui_crash.log"`
pub fn crash_log_path() -> PathBuf {
    crash_dir().join("video_rename_gui_crash.log")
}

/// Python: `CRASH_LOG_PREV = ... / "video_rename_gui_crash.prev.log"`
pub fn crash_prev_path() -> PathBuf {
    crash_dir().join("video_rename_gui_crash.prev.log")
}

/// 写崩溃日志（UTF-8 覆盖写；I/O 失败静默）。
pub fn write(text: &str) {
    let _ = std::fs::write(crash_log_path(), text.as_bytes());
}

/// 启动期轮转：crash.log → .prev.log（覆盖写）。
pub fn rotate_previous() {
    let cur = crash_log_path();
    let prev = crash_prev_path();
    if cur.exists() {
        let _ = std::fs::remove_file(&prev);
        let _ = std::fs::rename(&cur, &prev);
    }
}

/// 安装全局 panic 钩子：写日志 + 至多弹一次错误框（sys.excepthook 对位）。
pub fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("<unnamed>");
        let payload = panic_payload(info);
        let loc = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "<unknown>".to_string());
        let backtrace = std::backtrace::Backtrace::force_capture();
        let text = format!("thread '{name}' panicked at {loc}:\n{payload}\n{backtrace}\n");
        log::error!("panic: {text}");
        write(&text);
        // Python sys.excepthook 只对主线程异常弹框；后台线程仅记录（threading.excepthook 对位）
        if name == "main" {
            show_error_msgbox_once(&format!("程序出错:\n{}", tail_chars(&text, 1200)));
        }
    }));
}

fn panic_payload(info: &std::panic::PanicHookInfo<'_>) -> String {
    let p = info.payload();
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "Box<dyn Any>".to_string()
    }
}

static MSGBOX_SHOWN: AtomicBool = AtomicBool::new(false);

#[cfg(windows)]
fn show_error_msgbox_once(msg: &str) {
    // Python `_msgbox` 对位；进程内至多弹一次
    if MSGBOX_SHOWN
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    show_msgbox(msg, "错误");
}

#[cfg(not(windows))]
fn show_error_msgbox_once(_msg: &str) {}

/// Python: `_msgbox(msg, title, flags=0x10)`（MB_ICONERROR）。
#[cfg(windows)]
pub fn show_msgbox(msg: &str, title: &str) -> i32 {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        MessageBoxW, MB_ICONERROR, MB_SETFOREGROUND,
    };
    let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
    let m = wide(msg);
    let t = wide(title);
    unsafe {
        MessageBoxW(
            std::ptr::null_mut(),
            m.as_ptr(),
            t.as_ptr(),
            MB_ICONERROR | MB_SETFOREGROUND,
        )
    }
}

#[cfg(not(windows))]
pub fn show_msgbox(_msg: &str, _title: &str) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    // 进程级全局状态：测试互斥锁串行化
    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn temp_case(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hammy_crash_test_{name}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn write_overwrites_each_crash() {
        let _guard = TEST_LOCK.lock().unwrap();
        let dir = temp_case("write");
        set_dir_for_tests(dir.clone());
        write("first crash");
        assert_eq!(
            std::fs::read_to_string(crash_log_path()).unwrap(),
            "first crash"
        );
        write("second crash");
        assert_eq!(
            std::fs::read_to_string(crash_log_path()).unwrap(),
            "second crash"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rotate_moves_current_to_prev() {
        let _guard = TEST_LOCK.lock().unwrap();
        let dir = temp_case("rotate");
        set_dir_for_tests(dir.clone());
        write("boom run 1");
        rotate_previous();
        assert!(!crash_log_path().exists());
        assert_eq!(
            std::fs::read_to_string(crash_prev_path()).unwrap(),
            "boom run 1"
        );
        rotate_previous();
        assert_eq!(
            std::fs::read_to_string(crash_prev_path()).unwrap(),
            "boom run 1"
        );
        write("boom run 2");
        rotate_previous();
        assert_eq!(
            std::fs::read_to_string(crash_prev_path()).unwrap(),
            "boom run 2"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
