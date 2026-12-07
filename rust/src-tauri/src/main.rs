//! Hammy 桌面壳：Tauri 2 装配（conf/build.rs 在本 crate；命令与状态在 hammy-app）。

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod ui_loader;

use hammy_app::{shell, AppState};

/// services 各模块 EventPush 的同构签名。
type EventPushFn = dyn Fn(&str, &[serde_json::Value]) + Send + Sync;

/// 单实例守卫（Python `_ensure_single_instance` 逐分支对位；互斥按安装目录键控）。
fn ensure_single_instance() {
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ALREADY_EXISTS};
    use windows_sys::Win32::System::Threading::CreateMutexW;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        FindWindowW, IsIconic, IsWindowVisible, SetForegroundWindow, ShowWindow, SW_RESTORE,
    };
    let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
    // Python 对位 key = sha1(os.path.normcase(str(APP_ROOT)))[:8]
    let normcase: String = hammy_app::services::env::app_root()
        .to_string_lossy()
        .replace('/', "\\")
        .to_lowercase();
    let key = {
        let mut h = hammy_infra::gguf::sha1::Sha1::new();
        h.update(normcase.as_bytes());
        h.hexdigest()[..8].to_string()
    };
    let name = wide(&format!("Local\\Hammy_{key}"));
    let handle = unsafe { CreateMutexW(std::ptr::null(), 0, name.as_ptr()) };
    if handle.is_null() {
        return;
    }
    if unsafe { GetLastError() } != ERROR_ALREADY_EXISTS {
        // 首个实例：句柄不关闭，持有到进程退出（OS 回收）
        return;
    }
    // 已有实例：激活已有窗口后退出
    unsafe { CloseHandle(handle) };
    let title = wide("Hammy");
    let hwnd = unsafe { FindWindowW(std::ptr::null(), title.as_ptr()) };
    if !hwnd.is_null() {
        unsafe {
            if IsIconic(hwnd) != 0 || IsWindowVisible(hwnd) == 0 {
                ShowWindow(hwnd, SW_RESTORE);
            }
            SetForegroundWindow(hwnd);
        }
    }
    std::process::exit(0);
}

fn main() {
    // Python app.py `_ensure_single_instance` 对位，必须最先执行（app.py:603）
    ensure_single_instance();

    // 【Rust 侧扩展】系统盘零写入：必须先于一切落盘与子进程/WebView2 创建
    hammy_app::services::env::localize_runtime_dirs(&hammy_app::services::env::app_root());

    // 全局多路日志（Python stderr 前缀日志 + runner _UIHandler 对位）
    hammy_app::log_bridge::init();

    // Python app.py `_setup_crash_handlers()` 对位，尽早安装
    hammy_app::crash_log::install_panic_hook();

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        // UI 磁盘加载：ui:// 回源 exe 同级 ui\ 目录（改前端无需重编译）
        .register_uri_scheme_protocol("ui", |_ctx, request| {
            match ui_loader::resolve(request.uri().path()) {
                Some((body, content_type)) => tauri::http::Response::builder()
                    .header("Content-Type", content_type)
                    .header("Access-Control-Allow-Origin", "*")
                    .body(body)
                    .unwrap_or_else(|_| tauri::http::Response::new(Vec::new())),
                None => tauri::http::Response::builder()
                    .status(404)
                    .body(b"ui resource not found".to_vec())
                    .unwrap_or_else(|_| tauri::http::Response::new(Vec::new())),
            }
        })
        .manage(AppState::new())
        .invoke_handler(tauri::generate_handler![hammy_app::api_call])
        .setup(|app| {
            // Python 对位启动序（app.py：_check_startup_deps → _init_workspace → 构建 HTML）
            hammy_app::crash_log::rotate_previous();
            let deps = hammy_app::services::env::check_all_startup_deps();
            if deps.get("ok").and_then(serde_json::Value::as_bool) != Some(true) {
                let missing: Vec<String> = deps
                    .get("missing")
                    .and_then(serde_json::Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str())
                            .map(|s| format!("  • {s}\n"))
                            .collect()
                    })
                    .unwrap_or_default();
                let app_root = hammy_app::services::env::app_root();
                let mut msg = String::from("启动前缺少以下依赖：\n\n");
                for m in &missing {
                    msg.push_str(m);
                }
                msg.push_str("\n请按以下步骤处理：\n");
                // Python `_show_dep_error` 对位：missing 仅 ffmpeg/ffprobe（needs_ffmpeg 分支）
                msg.push_str(&format!(
                    "  1. 把 ffmpeg.exe / ffprobe.exe 放到 {}\\ffmpeg\\ 或加入系统 PATH\n",
                    app_root.to_string_lossy()
                ));
                hammy_app::crash_log::show_msgbox(&msg, "依赖缺失");
                std::process::exit(1);
            }
            // Python `_init_workspace` 对位：预写 + 清空来源（history/缩略图/NFO 保留）
            if let Err(e) = hammy_app::services::workspace_store::ensure_workspace() {
                hammy_app::crash_log::write(&format!("ensure_workspace 失败: {e}\n"));
                hammy_app::crash_log::show_msgbox(
                    &format!("程序出错:\nworkspace 初始化失败: {e}"),
                    "错误",
                );
                std::process::exit(1);
            }
            if let Err(e) = hammy_app::services::workspace_store::clear_sources() {
                log::warn!("[startup] 上次来源清空失败: {e}");
            }
            // Python 对位：界面文件缺失 → 弹窗退出
            let ui_index = hammy_app::services::env::app_root()
                .join("ui")
                .join("index_tauri.html");
            if !ui_index.is_file() {
                hammy_app::crash_log::show_msgbox(
                    &format!("界面文件未找到:\n{}", ui_index.display()),
                    "文件缺失",
                );
                std::process::exit(1);
            }

            // 事件推送桥：services → 前端 __ui.<method>（Python js_pusher 对位，先于后台任务安装）
            let handle = app.handle().clone();
            let push: std::sync::Arc<EventPushFn> =
                std::sync::Arc::new(move |method: &str, args: &[serde_json::Value]| {
                    hammy_app::push_ui(&handle, method, args);
                });
            hammy_app::services::llama_cpp::set_event_push(Some(push.clone()));
            hammy_app::services::transcribe::set_event_push(Some(push.clone()));
            hammy_app::services::tagger::set_event_push(Some(push.clone()));
            hammy_app::services::models_api::set_event_push(Some(push.clone()));
            hammy_app::services::ort_embedding::set_event_push(Some(push.clone()));
            // 主窗口：visible(false) 建窗，shell::setup_shell 就绪后显示
            tauri::WebviewWindowBuilder::new(
                app,
                "main",
                tauri::WebviewUrl::CustomProtocol(
                    "ui://localhost/index_tauri.html"
                        .parse()
                        .expect("无效的 ui 地址"),
                ),
            )
            .title("Hammy")
            .inner_size(1280.0, 860.0)
            .min_inner_size(900.0, 600.0)
            .resizable(true)
            .visible(false)
            // WebView2 数据目录落到工作区（与 env::localize_runtime_dirs 同源）
            .data_directory(
                hammy_app::services::env::app_root()
                    .join("_workspace")
                    .join("webview"),
            )
            .center()
            .build()
            .unwrap_or_else(|e| {
                // Python 对位 webview.start 异常路径：崩溃日志 + 弹窗 + exit(1)
                hammy_app::crash_log::write(&format!("创建主窗口失败: {e}\n"));
                hammy_app::crash_log::show_msgbox(
                    &format!(
                        "启动窗口失败:\n{e}\n\n可能原因：\n1. WebView2 Runtime 未安装或版本过旧（请从 microsoft.com 下载）\n\n请安装对应运行时后重试。"
                    ),
                    "启动错误",
                );
                std::process::exit(1);
            });
            // Python `_bind_window_events` + `start_tray` 段对位
            shell::setup_shell(app);
            // Python app.py `_auto_run` daemon 线程对位
            std::thread::Builder::new()
                .name("llama-auto-run".to_string())
                .spawn(hammy_app::services::llama_cpp::auto_run_llama)
                .ok();
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("Tauri 应用启动失败")
        .run(shell::on_run_event);
}
