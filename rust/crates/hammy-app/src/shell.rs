//! 桌面壳装配（Python `gui_app/app.py` 托盘/窗口事件/清理段对位；main.rs 只调 [`setup_shell`]）。

use std::sync::atomic::{AtomicBool, Ordering};

use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, RunEvent, WebviewWindow, WindowEvent};

use crate::log_bridge;
use crate::AppState;

/// Python: `WINDOW_TITLE = "Hammy"`
const WINDOW_TITLE: &str = "Hammy";

/// 窗口显示/前置（Python tray.py `_show_window` 对位）。
pub fn show_main_window(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.unminimize();
        let _ = win.show();
        let _ = win.set_focus();
    }
}

/// 退出前统一清理（幂等；Python `_cleanup_subprocesses` 对位）。
pub fn cleanup_once(app: &AppHandle) {
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.swap(true, Ordering::SeqCst) {
        return;
    }
    // Python: api.stop() → ProcessingMixin.stop
    let state = app.state::<AppState>();
    if state.runner.is_running() {
        state.runner.stop();
    }
    // Python: api.stop_similar_scan()
    let _ = crate::services::similar::stop_similar_scan();
    // Python 同款轮询：等 history 落盘信号，最长 30s
    if state.runner.is_running() {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while state.runner.is_running() && std::time::Instant::now() < deadline {
            if state.runner.history_flushed().load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
        // Python: 线程仍存活即告警
        if state.runner.is_running() {
            let msg = "[cleanup] runner 未在 30s 内完成 history 落盘，最后一批处理记录可能丢失\n";
            log_bridge::stderr_line(msg);
            crate::crash_log::write(msg);
        }
    }
    // Python: terminate_all_subprocesses()（默认 timeout=2.0）
    hammy_engine::subprocess::terminate_all_subprocesses(2.0);
    log::info!("cleanup 完成");
}

/// Builder.setup 阶段调用：窗口显示 + 事件绑定 + 托盘。
pub fn setup_shell(app: &tauri::App) {
    let Some(win) = app.get_webview_window("main") else {
        log::error!("主窗口不存在，跳过 shell 装配");
        return;
    };

    let _ = win.show();
    // 托盘不可用时不能绑定「最小化→隐藏」，否则窗口无法恢复
    let tray_ok = setup_tray(app);
    bind_window_events(&win, tray_ok);
}

/// 窗口事件绑定（Python `_bind_window_events` 对位）：最小化隐藏 + 关窗确认。
fn bind_window_events(win: &WebviewWindow, hide_on_minimize: bool) {
    /// 复核在途标记：Resized 连续触发时只保留一个复核线程。
    static MINIMIZE_CHECK_PENDING: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    let win_for_events = win.clone();
    win.on_window_event(move |event| match event {
        WindowEvent::Resized(_) => {
            if !hide_on_minimize {
                return;
            }
            // is_minimized 可能滞后一拍：未翻转时安排 80ms 后复核
            if win_for_events.is_minimized().unwrap_or(false) {
                let _ = win_for_events.hide();
                return;
            }
            if MINIMIZE_CHECK_PENDING
                .compare_exchange(
                    false,
                    true,
                    std::sync::atomic::Ordering::SeqCst,
                    std::sync::atomic::Ordering::SeqCst,
                )
                .is_err()
            {
                return;
            }
            let w = win_for_events.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(80));
                if w.is_minimized().unwrap_or(false) {
                    let _ = w.hide();
                }
                MINIMIZE_CHECK_PENDING.store(false, std::sync::atomic::Ordering::SeqCst);
            });
        }
        WindowEvent::CloseRequested { api, .. } => {
            // 前端 confirm 在 closing 事件不可靠：原生 MessageBox（Python `_on_closing` 对位）
            let app = win_for_events.app_handle();
            if app.state::<AppState>().runner.is_running() && !confirm_close() {
                api.prevent_close();
            }
        }
        _ => {}
    });
}

/// 处理中关窗确认框（Python `_on_closing` 对位）。
#[cfg(windows)]
fn confirm_close() -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        MessageBoxW, MB_DEFBUTTON2, MB_ICONQUESTION, MB_YESNO,
    };
    let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
    let msg = wide("处理仍在进行，关闭将中断当前任务。\n\n确定关闭吗？");
    let title = wide("确认关闭");
    // IDYES = 6, IDNO = 7
    let r = unsafe {
        MessageBoxW(
            std::ptr::null_mut(),
            msg.as_ptr(),
            title.as_ptr(),
            MB_YESNO | MB_ICONQUESTION | MB_DEFBUTTON2,
        )
    };
    r == 6
}

#[cfg(not(windows))]
fn confirm_close() -> bool {
    true
}

/// 托盘（Python tray.py 对位）：显示 / 退出两项；左键触发「显示」。返回是否创建成功。
fn setup_tray(app: &tauri::App) -> bool {
    let show_item = match MenuItem::with_id(app, "show", "显示", true, None::<&str>) {
        Ok(i) => i,
        Err(e) => {
            log::warn!("[tray] 菜单构建失败，托盘未启用: {e}");
            return false;
        }
    };
    let quit_item = match MenuItem::with_id(app, "quit", "退出", true, None::<&str>) {
        Ok(i) => i,
        Err(e) => {
            log::warn!("[tray] 菜单构建失败，托盘未启用: {e}");
            return false;
        }
    };
    let sep = match PredefinedMenuItem::separator(app) {
        Ok(s) => s,
        Err(e) => {
            log::warn!("[tray] 分隔线构建失败: {e}");
            return false;
        }
    };
    let menu = match Menu::with_items(app, &[&show_item, &sep, &quit_item]) {
        Ok(m) => m,
        Err(e) => {
            log::warn!("[tray] 菜单组装失败，托盘未启用: {e}");
            return false;
        }
    };

    let icon = app.default_window_icon().cloned();
    let builder = TrayIconBuilder::with_id("main")
        .tooltip(WINDOW_TITLE)
        .menu(&menu)
        // pystray `default=True` 对位：左键触发「显示」
        .show_menu_on_left_click(false)
        .on_menu_event(|app, event| match event.id().as_ref() {
            "show" => show_main_window(app),
            "quit" => {
                log::info!("[tray] 用户请求退出");
                match app.get_webview_window("main") {
                    // 走 CloseRequested 流程（含处理中确认）
                    Some(win) => {
                        let _ = win.close();
                    }
                    None => app.exit(0),
                }
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                show_main_window(tray.app_handle());
            }
        });
    let builder = match icon {
        Some(icon) => builder.icon(icon),
        None => builder,
    };
    if let Err(e) = builder.build(app) {
        // 托盘启动失败：普通最小化，不隐藏窗口
        log::warn!("[tray] 托盘启动失败，降级为普通最小化: {e}");
        return false;
    }
    true
}

/// 进程退出回调：Exit 时统一清理。
pub fn on_run_event(app: &AppHandle, event: RunEvent) {
    if let RunEvent::Exit = event {
        cleanup_once(app);
    }
}
