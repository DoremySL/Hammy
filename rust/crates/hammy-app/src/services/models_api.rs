//! models_api — 模型搜索/下载命令胶水（Python `api_mixins/models.py` ModelDownloadMixin 对位）。

use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::{json, Value};

use hammy_infra::downloader::{
    classify_files, repo_page_url as infra_repo_page_url, safe_relpath, Downloader, LogFn,
    ProgressEvent, ProgressFn,
};

use crate::services::gates;

// ═══ JS 推送 seam（Python `js_pusher` 对位） ═════════════════════

/// JS 事件推送 seam：`(method, args)` → `window.__ui.method(...)`（Python `js_pusher.push` 对位）。
pub type EventPush = Arc<dyn Fn(&str, &[Value]) + Send + Sync>;

// ═══ 进程级状态（Python 模块级全局量对位） ═══════════════════════

struct ModelState {
    /// 下载引擎（HTTP seam 可注入；锁只保护换装，调用不持锁）
    downloader: Mutex<Arc<Downloader>>,
    event_push: Mutex<Option<EventPush>>,
}

fn state() -> &'static ModelState {
    static STATE: OnceLock<ModelState> = OnceLock::new();
    STATE.get_or_init(|| ModelState {
        downloader: Mutex::new(Arc::new(Downloader::new())),
        event_push: Mutex::new(None),
    })
}

/// 取下载引擎快照：搜索与下载互不阻塞。
fn downloader() -> Arc<Downloader> {
    state()
        .downloader
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// 注册/清除 JS 推送回调（Python `js_pusher.set_window` 的对位）。
pub fn set_event_push(push: Option<EventPush>) {
    *state().event_push.lock().unwrap_or_else(|e| e.into_inner()) = push;
}

fn push_event(method: &str, args: &[Value]) {
    let push = state()
        .event_push
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if let Some(f) = push {
        f(method, args);
    }
}

// ═══ 工具函数 ═══════════════════════════════════════════════════

/// Python 对位 `_norm_source`（strip + lower，仅认 hf/ms，其余回落 "hf"）。
fn norm_source(source: &str) -> String {
    let s = source.trim().to_ascii_lowercase();
    if s == "hf" || s == "ms" {
        s
    } else {
        "hf".to_string()
    }
}

/// 返回模型文件夹路径（与 llama 模块共用同一实现；Python 对位 `get_models_dir`）。
pub fn get_models_dir() -> PathBuf {
    crate::services::llama_cpp::get_models_dir()
}

// ═══ 命令胶水（Python ModelDownloadMixin 方法逐一对位） ═════════

/// 搜索模型仓库；Python 对位 `model_search(...)`（cursor = 上一页 next_cursor，空串为第一页）。
pub fn model_search(source: &str, keyword: &str, sort: &str, limit: i64, cursor: &str) -> Value {
    let src = norm_source(source);
    match downloader().api_search_models(&src, keyword, sort, limit, cursor) {
        Ok((results, next_cursor)) => json!({
            "ok": true,
            "source": src,
            "results": results,
            // Python 对位 `next_cursor or ""`
            "next_cursor": next_cursor.clone().unwrap_or_default(),
            // Python 对位 `bool(next_cursor) and bool(results)`：空串游标为假
            "has_more": next_cursor.as_deref().is_some_and(|s| !s.is_empty())
                && !results.is_empty(),
        }),
        Err(e) => json!({"ok": false, "error": format!("搜索失败: {e}")}),
    }
}

/// 用默认浏览器打开仓库页面（Python `model_open_repo` 对位；浏览器打开由分发器层执行）。
pub fn model_open_repo(source: &str, repo_id: &str) -> Value {
    let url = match infra_repo_page_url(&norm_source(source), repo_id) {
        Ok(u) => u,
        // Python 对位 `except Exception as e: return {"ok": False, "error": str(e)}`
        Err(e) => return json!({"ok": false, "error": e.to_string()}),
    };
    if !safe_relpath(repo_id) {
        return json!({"ok": false, "error": "仓库名不合法"});
    }
    json!({"ok": true, "url": url})
}

/// 获取仓库文件列表并按 gguf/mmproj 分类（Python `model_repo_files` 对位）。
pub fn model_repo_files(source: &str, repo_id: &str, revision: &str) -> Value {
    let src = norm_source(source);
    match downloader().api_list_files(&src, repo_id, revision, None) {
        Ok(files) => {
            let classified = classify_files(&files);
            json!({
                "ok": true,
                "source": src,
                "repo_id": repo_id,
                "gguf": classified.gguf,
                "mmproj": classified.mmproj,
                // Python 对位 `str(get_models_dir())`
                "models_dir": crate::services::llama_cpp::py_path_str(&get_models_dir()),
            })
        }
        Err(e) => json!({"ok": false, "error": format!("获取文件列表失败: {e}")}),
    }
}

/// 下载占坑失败的 busy 返回（Python 文案逐字）。
fn busy_download() -> Value {
    json!({
        "ok": false, "busy": true,
        "error": "已有下载任务进行中，请稍后再试"
    })
}

/// 安装锁被占的 busy 返回（Python 文案逐字）。
fn busy_install() -> Value {
    json!({
        "ok": false, "busy": true,
        "error": "已有模块正在安装，请等待完成后再试"
    })
}

/// 下载勾选的模型文件到模型文件夹（作者/仓库两级目录）；Python 对位 `model_download`。
/// 守卫序：仓库非空 → 文件非空 → 安装锁 → 下载占坑（安装锁 RAII 收尾释放）。
pub fn model_download(source: &str, repo_id: &str, files: &[String]) -> Value {
    // Python 对位 `files = files or []`（Rust 空切片等价）
    if repo_id.is_empty() {
        return json!({"ok": false, "error": "未指定仓库"});
    }
    if files.is_empty() {
        return json!({"ok": false, "error": "未选择任何文件"});
    }
    // Python 对位 `if not _install_lock.acquire(blocking=False)`（释放由 guard drop 承担）
    let _install_guard = match gates::try_install_lock() {
        Some(g) => g,
        None => return busy_install(),
    };
    // Python 对位 `if not models_downloader.begin_download()`
    if !gates::download_controls().begin_download() {
        return busy_download();
    }
    download_after_begin(source, repo_id, files)
}

/// 请求取消当前下载（Python 对位 `model_cancel_download`，与 experimental stop_install 取消同一事件）。
pub fn cancel_model_download() -> Value {
    gates::download_controls().set_cancel();
    json!({"ok": true})
}

/// 下载本体（前提 `begin_download()` 已成功；Python 内层 try/except/finally 对位）。
fn download_after_begin(source: &str, repo_id: &str, files: &[String]) -> Value {
    // Python 对位 _log/_progress（经 js_pusher.push 推事件）
    let log_fn: LogFn = Arc::new(|msg: &str| {
        push_event("appendLog", &[json!(msg), json!("info")]);
    });
    let progress_fn: ProgressFn = Arc::new(|ev: &ProgressEvent| {
        if let Ok(v) = serde_json::to_value(ev) {
            push_event("hfDownloadProgress", &[v]);
        }
    });
    let models_dir = get_models_dir();
    let downloader = downloader();
    // Python 对位 try/except/finally：异常转错误 dict，finally 推 hfDownloadDone + end_download
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let cancel_event = gates::download_controls().get_cancel_event();
        downloader
            .download_files(
                &norm_source(source),
                repo_id,
                files,
                &models_dir,
                Some(Arc::clone(&log_fn)),
                Some(Arc::clone(&progress_fn)),
                Some(cancel_event.as_ref()),
                "",    // revision：空 = 源默认（Python 缺省对位）
                false, // cleanup_on_cancel：Python model_download 缺省对位
            )
            .map(|r| {
                serde_json::to_value(r)
                    .unwrap_or_else(|_| json!({"ok": false, "error": "下载结果序列化失败"}))
            })
            .unwrap_or_else(|e| json!({"ok": false, "error": format!("下载过程异常: {e}")}))
    }))
    .unwrap_or_else(|_| json!({"ok": false, "error": "下载过程异常: 内部错误"}));
    // Python 对位 finally 体：先推送结果再释放坑位
    push_event("hfDownloadDone", std::slice::from_ref(&result));
    gates::download_controls().end_download();
    result
}

// ═══ 测试（mock 下载路径只测编排分支；引擎细节在 infra 自测） ═══

#[cfg(test)]
mod tests {
    use super::*;
    use hammy_engine::similarity::CancelFlag;
    use hammy_infra::downloader::{HttpRequest, HttpResponse, HttpSeamError};
    use std::path::Path;

    /// 触盘/全局根测试一律持共享锁（test_util 纪律）。
    fn disk_lock() -> std::sync::MutexGuard<'static, ()> {
        crate::services::test_util::test_lock()
    }

    fn set_roots(ws: &Path, app: &Path) {
        crate::services::workspace_paths::set_workspace_root_for_tests(ws.to_path_buf());
        crate::services::workspace_store::reset_for_tests();
        crate::services::env::set_app_root_for_tests(app.to_path_buf());
    }

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hammy_models_{name}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// 注入 mock HTTP 的下载引擎（对位 Python mock.patch urlopen）。
    fn set_mock_downloader(
        handler: impl Fn(&HttpRequest) -> Result<HttpResponse, HttpSeamError> + Send + Sync + 'static,
    ) {
        let dl = Downloader::with_http(Arc::new(MockHttp {
            handler: Box::new(handler),
        }));
        *state().downloader.lock().unwrap_or_else(|e| e.into_inner()) = Arc::new(dl);
    }

    /// 收集 (method, args) 的事件日志类型（clippy type_complexity 别名）。
    type EventLog = Arc<Mutex<Vec<(String, Vec<Value>)>>>;
    /// mock HTTP 处理器类型。
    type MockHandler =
        Box<dyn Fn(&HttpRequest) -> Result<HttpResponse, HttpSeamError> + Send + Sync>;

    struct MockHttp {
        handler: MockHandler,
    }

    impl hammy_infra::downloader::Http for MockHttp {
        fn urlopen(&self, req: &HttpRequest, _t: u64) -> Result<HttpResponse, HttpSeamError> {
            (self.handler)(req)
        }
    }

    /// 收集 (method, args) 的 EventPush mock。
    fn collector() -> (EventPush, EventLog) {
        let got: EventLog = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&got);
        (
            Arc::new(move |method: &str, args: &[Value]| {
                sink.lock()
                    .unwrap()
                    .push((method.to_string(), args.to_vec()));
            }),
            got,
        )
    }

    fn body_resp(data: Value) -> HttpResponse {
        HttpResponse {
            status: 200,
            headers: Vec::new(),
            reader: Box::new(std::io::Cursor::new(serde_json::to_vec(&data).unwrap())),
        }
    }

    fn clear_push() {
        set_event_push(None);
    }

    // ── _norm_source ──

    #[test]
    fn norm_source_variants() {
        assert_eq!(norm_source("hf"), "hf");
        assert_eq!(norm_source(" MS "), "ms");
        assert_eq!(norm_source(""), "hf");
        assert_eq!(norm_source("bogus"), "hf");
    }

    // ── model_open_repo ──

    #[test]
    fn open_repo_returns_url() {
        let r = model_open_repo("hf", "author/repo");
        assert_eq!(r["ok"], json!(true));
        assert_eq!(r["url"], json!("https://hf-mirror.com/author/repo"));

        let r = model_open_repo("ms", "org/name");
        assert_eq!(r["url"], json!("https://modelscope.cn/models/org/name"));
    }

    #[test]
    fn open_repo_rejects_unsafe_repo_id() {
        // 越目录成分（..）、反斜杠、盘符、空段 → 仓库名不合法
        for bad in ["../x", "a\\b", "C:x", "a//b"] {
            let r = model_open_repo("hf", bad);
            assert_eq!(r["ok"], json!(false), "repo_id={bad}");
            assert_eq!(r["error"], json!("仓库名不合法"), "repo_id={bad}");
        }
    }

    // ── model_repo_files 形状 ──

    #[test]
    fn repo_files_classified_shape() {
        let _g = disk_lock();
        set_mock_downloader(|req| {
            assert!(
                req.url.contains("/api/models/auth/repo/tree/main"),
                "{}",
                req.url
            );
            Ok(body_resp(json!([
                {"path": "b.gguf", "size": 3, "type": "blob"},
                {"path": "a.mmproj.gguf", "size": 2, "type": "blob"},
                {"path": "sub", "size": 0, "type": "directory"},
                {"path": "readme.txt", "size": 1, "type": "blob"},
            ])))
        });
        let (push, got) = collector();
        set_event_push(Some(push));
        let ws = temp("repo_files_ws");
        let app = temp("repo_files_app");
        set_roots(&ws, &app);

        let r = model_repo_files("hf", "auth/repo", "");
        clear_push();
        assert_eq!(r["ok"], json!(true));
        assert_eq!(r["source"], json!("hf"));
        assert_eq!(r["repo_id"], json!("auth/repo"));
        // gguf / mmproj 条目 {"name", "size"}，按 name 排序；other 不输出
        assert_eq!(r["gguf"], json!([{"name": "b.gguf", "size": 3}]));
        assert_eq!(r["mmproj"], json!([{"name": "a.mmproj.gguf", "size": 2}]));
        assert!(r.get("other").is_none());
        // models_dir = app_root/models（llama 配置缺省）
        let expect_dir = app.join("models").to_string_lossy().to_string();
        assert_eq!(r["models_dir"], json!(expect_dir));
        drop(got);
    }

    #[test]
    fn repo_files_error_shape() {
        let _g = disk_lock();
        set_mock_downloader(|_| {
            Err(HttpSeamError::Http {
                code: 404,
                message: "not found".into(),
            })
        });
        let r = model_repo_files("hf", "auth/repo", "");
        assert_eq!(r["ok"], json!(false));
        assert!(
            r["error"].as_str().unwrap().contains("获取文件列表失败"),
            "{}",
            r["error"]
        );
    }

    // ── model_search 形状 ──

    #[test]
    fn search_result_shape() {
        let _g = disk_lock();
        set_mock_downloader(|req| {
            assert!(req.url.contains("/api/models?search=q"), "{}", req.url);
            Ok(HttpResponse {
                status: 200,
                headers: vec![(
                    "Link".to_string(),
                    r#"<https://hf-mirror.com/api/models?cursor=nx>; rel="next""#.to_string(),
                )],
                reader: Box::new(std::io::Cursor::new(
                    serde_json::to_vec(&json!([{"id": "a/m"}])).unwrap(),
                )),
            })
        });
        let r = model_search("hf", "q", "trendingScore", 20, "");
        assert_eq!(r["ok"], json!(true));
        assert_eq!(r["source"], json!("hf"));
        assert_eq!(r["next_cursor"], json!("nx"));
        assert_eq!(r["has_more"], json!(true));
        assert_eq!(r["results"], json!([{"id": "a/m"}]));
    }

    #[test]
    fn search_error_shape() {
        let _g = disk_lock();
        set_mock_downloader(|_| Err(HttpSeamError::Net("down".into())));
        let r = model_search("hf", "q", "trendingScore", 20, "");
        assert_eq!(r["ok"], json!(false));
        assert!(r["error"].as_str().unwrap().contains("搜索失败"));
    }

    // ── 下载编排：busy / cancel / 事件形态 ──

    /// HF 树 + 单文件内容的最小下载 mock（dest 由 get_models_dir 决定）。
    fn mock_single_file_download(size: i64) {
        set_mock_downloader(move |req| {
            if req.url.contains("/api/models/auth/repo/tree/") {
                Ok(body_resp(json!([
                    {"path": "m.gguf", "size": size, "type": "blob"},
                ])))
            } else if req.url.contains("/auth/repo/resolve/main/m.gguf") {
                Ok(HttpResponse {
                    status: 200,
                    headers: vec![("Content-Length".to_string(), size.to_string())],
                    reader: Box::new(std::io::Cursor::new(vec![b'x'; size as usize])),
                })
            } else {
                Err(HttpSeamError::Http {
                    code: 404,
                    message: req.url.clone(),
                })
            }
        });
    }

    #[test]
    fn download_guard_sequence() {
        let _g = disk_lock();
        assert_eq!(
            model_download("hf", "", &[]),
            json!({"ok": false, "error": "未指定仓库"})
        );
        assert_eq!(
            model_download("hf", "auth/repo", &[]),
            json!({"ok": false, "error": "未选择任何文件"})
        );
        // 安装锁被占 → busy（gates 共享锁，experimental 对位）
        let guard = gates::try_install_lock().expect("测试前置：锁应空闲");
        assert_eq!(
            model_download("hf", "auth/repo", &["m.gguf".to_string()]),
            busy_install()
        );
        drop(guard);
        assert!(gates::download_controls().begin_download());
        assert_eq!(
            model_download("hf", "auth/repo", &["m.gguf".to_string()]),
            busy_download()
        );
        // begin_download 占坑会清取消标志（Python _dl_cancel.clear() 对位）
        gates::download_controls().set_cancel();
        assert!(!gates::download_controls().begin_download());
        gates::download_controls().end_download();
        assert!(
            gates::download_controls().begin_download(),
            "重占坑应清除取消标志"
        );
        gates::download_controls().end_download();
    }

    #[test]
    fn download_sync_success_and_events() {
        let _g = disk_lock();
        let ws = temp("dl_ok_ws");
        let app = temp("dl_ok_app");
        set_roots(&ws, &app);
        mock_single_file_download(8);
        let (push, got) = collector();
        set_event_push(Some(push));

        let r = model_download("hf", "auth/repo", &["m.gguf".to_string()]);
        clear_push();
        // 结果 dict = Python download_files 返回形态
        assert_eq!(r["ok"], json!(true), "{r}");
        assert_eq!(r["downloaded"], json!(1));
        assert_eq!(r["cancelled"], json!(false));
        assert_eq!(r["failed"], json!([]));
        // 保存目录 = 作者/仓库 两级目录
        let expect_dir = app
            .join("models")
            .join("auth")
            .join("repo")
            .to_string_lossy()
            .to_string();
        assert_eq!(r["dir"], json!(expect_dir));

        let events = got.lock().unwrap();
        let methods: Vec<&str> = events.iter().map(|(m, _)| m.as_str()).collect();
        assert!(methods.contains(&"appendLog"));
        assert!(methods.contains(&"hfDownloadProgress"));
        let (m, args) = events.last().unwrap();
        assert_eq!(m, "hfDownloadDone");
        assert_eq!(args.len(), 1);
        assert_eq!(args[0]["ok"], json!(true));
        assert_eq!(args[0]["downloaded"], json!(1));
        // file_start/progress/file_done 均经 hfDownloadProgress 推送（tag=type），按 type 找 progress
        let prog = events
            .iter()
            .find(|(_, a)| a.first().and_then(|v| v.get("type")) == Some(&json!("progress")))
            .unwrap();
        assert_eq!(prog.1.len(), 1);
        assert_eq!(prog.1[0]["type"], json!("progress"));
        assert_eq!(prog.1[0]["file"], json!("m.gguf"));
        assert_eq!(prog.1[0]["total"], json!(8));
        // file_start 事件形态（Python {"type","file","idx","count","batch_*"} 对位）
        let start = events
            .iter()
            .find(|(_, a)| a.first().and_then(|v| v.get("type")) == Some(&json!("file_start")))
            .unwrap();
        assert_eq!(
            start.1[0],
            json!({"type": "file_start", "file": "m.gguf", "idx": 1, "count": 1,
                   "batch_done": 0, "batch_total": 8, "batch_pct": 0.0})
        );
        // appendLog 参数 = [msg, "info"]
        let log = events.iter().find(|(m, _)| m == "appendLog").unwrap();
        assert_eq!(log.1.len(), 2);
        assert_eq!(log.1[1], json!("info"));

        assert!(app
            .join("models")
            .join("auth")
            .join("repo")
            .join("m.gguf")
            .is_file());
    }

    #[test]
    fn download_cancel_reports_cancelled() {
        let _g = disk_lock();
        let ws = temp("dl_cancel_ws");
        let app = temp("dl_cancel_app");
        set_roots(&ws, &app);
        // 确定性中途取消：请求处理时置位共享取消事件 + 网络失败（Python 同路径上抛）
        set_mock_downloader(|_req| {
            gates::download_controls().get_cancel_event().cancel();
            Err(HttpSeamError::Net("conn reset".into()))
        });
        let (push, got) = collector();
        set_event_push(Some(push));

        let r = model_download("hf", "auth/repo", &["m.gguf".to_string()]);
        clear_push();
        assert_eq!(r["ok"], json!(false), "{r}");
        // Python：下载引擎异常被 mixin 捕获 → "下载过程异常: {e}"
        assert_eq!(
            r["error"],
            json!(format!(
                "下载过程异常: {}",
                hammy_infra::downloader::DownloadError::Cancelled
            ))
        );

        // finally 语义：hfDownloadDone 仍推送 + 坑位释放（可再次占坑）
        let events = got.lock().unwrap();
        let (m, args) = events.last().unwrap();
        assert_eq!(m, "hfDownloadDone");
        assert_eq!(args[0], r);
        drop(events);
        assert!(gates::download_controls().begin_download());
        gates::download_controls().end_download();
    }

    #[test]
    fn cancel_model_download_shape() {
        let _g = disk_lock();
        assert_eq!(cancel_model_download(), json!({"ok": true}));
        assert!(gates::download_controls().get_cancel_event().is_cancelled());
        gates::download_controls().begin_download();
        assert!(!gates::download_controls().get_cancel_event().is_cancelled());
        gates::download_controls().end_download();
    }

    // ── get_models_dir ──

    #[test]
    fn models_dir_default_and_config_override() {
        let _g = disk_lock();
        let ws = temp("mdir_ws");
        let app = temp("mdir_app");
        set_roots(&ws, &app);
        // 缺省：app_root/models（Python MODELS_DIR 对位）
        assert_eq!(get_models_dir(), app.join("models"));
        // 配置相对路径 → app_root 拼接（Python _abs_dir 对位）
        std::fs::create_dir_all(ws.join("llama")).unwrap();
        std::fs::write(
            ws.join("llama").join("config.json"),
            json!({"models_dir": "custom_models"}).to_string(),
        )
        .unwrap();
        assert_eq!(get_models_dir(), app.join("custom_models"));
        std::fs::write(
            ws.join("llama").join("config.json"),
            json!({"models_dir": app.join("abs_models").to_string_lossy()}).to_string(),
        )
        .unwrap();
        assert_eq!(get_models_dir(), app.join("abs_models"));
    }
}
