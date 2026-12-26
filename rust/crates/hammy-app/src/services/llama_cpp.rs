//! llama_cpp — llama.cpp 安装/启动器（Python gui_app/llama_cpp.py 全量对位）。

use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use fancy_regex::Regex as FancyRegex;
use serde_json::{json, Map, Value};

use hammy_engine::similarity::AtomicCancel;
use hammy_engine::similarity::CancelFlag;
use hammy_engine::subprocess::{register_subprocess, unregister_subprocess, RegistryKey};
use hammy_engine::utils::{safe_int, safe_int_opt};
use hammy_infra::downloader::{
    DownloadResult, Downloader, HttpRequest, LogFn, ProgressEvent, ProgressFn,
};
use hammy_infra::gguf::{path_in_dir, same_path};

use crate::services::config_store;
use crate::services::env::app_root;
use crate::services::events::{event_push, push_event, EventPush};
use crate::services::workspace_paths::llama_scan_cache_file;

/// Python `str(Path(...))`（Windows）对位，实现见 engine utils。
pub use hammy_engine::utils::py_path_str;

// ═══ 类型别名 ════════════════════════════════════════════════════════

// ═══ 路径与默认参数 ══════════════════════════════════════════════════

/// Python: `LLAMA_DIR = APP_ROOT / "llama.cpp"`
pub fn llama_dir() -> PathBuf {
    app_root().join("llama.cpp")
}

/// Python: `MODELS_DIR = LLAMA_DIR.parent / "models"`（卸载时不删除）
pub fn default_models_dir() -> PathBuf {
    app_root().join("models")
}

/// Python: `EXE_NAME = "llama-server.exe"`
pub const EXE_NAME: &str = "llama-server.exe";

/// Python `_local_host` 对位。
pub fn local_host(host: &str) -> String {
    if host == "0.0.0.0" || host == "::" || host.is_empty() {
        "127.0.0.1".to_string()
    } else {
        host.to_string()
    }
}

/// 目录配置归一为绝对路径（Python `_abs_dir` 对位；空值 = 默认 models/）。
pub fn abs_dir(d: &str) -> String {
    let d = d.trim();
    if d.is_empty() {
        return py_path_str(&default_models_dir());
    }
    let p = Path::new(d);
    if p.is_absolute() {
        py_path_str(p)
    } else {
        py_path_str(&app_root().join(p))
    }
}

/// Python: `get_models_dir`（config 的 models_dir，异常回默认）。
pub fn get_models_dir() -> PathBuf {
    config_store::load_llama_config()
        .get("models_dir")
        .and_then(Value::as_str)
        .map(|d| PathBuf::from(abs_dir(d)))
        .unwrap_or_else(default_models_dir)
}

/// 稳定版构建信息（升级时同步更新）。
pub const STABLE_VERSION: &str = "v1.2.0";
pub const STABLE_BUILD_TAG: &str = "b13700";
/// Python: `GITHUB_TAG_API`——按 tag 取稳定构建 release。
pub const GITHUB_TAG_API: &str = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/";
/// Python: `GITHUB_API`（per_page=5：预发布版走列表取首个，通常为最新 b 号构建）
pub const GITHUB_API: &str = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5";
/// 自动模式加速站（直连失败后测速选源）。
pub const AUTO_PROXIES: [&str; 5] = [
    "https://ghproxy.felicity.land",
    "https://cfgh.ikgy.top",
    "https://ghgo.de5.net",
    "https://gh.monlor.com",
    "https://ghproxy.monkeyray.net",
];
const PROXY_PROBE_BYTES: u64 = 8 << 20;
const PROXY_PROBE_WINDOW: f64 = 3.0;
const PROXY_PROBE_GRACE: f64 = 0.5;
const PROXY_PROBE_TIMEOUT: u64 = 5;

/// 默认启动参数（Python `DEFAULTS` 字面量序 = JSON 键序契约）。
pub fn defaults() -> Value {
    json!({
        "host": "127.0.0.1",
        "port": 8080,
        "threads": -1,
        "threads_batch": -1,
        "ngl": "all",
        "ctx": 32768,
        "batch": 4096,
        "ubatch": 512,
        "npredict": -1,
        "parallel": 4,
        "timeout": 1200,
        "kv_quant": "",
        "kv_preset": "kv_unified",
        "reasoning_mode": "off",
        "load_mode": "none",
        "image_min_tokens": "",
        "image_max_tokens": "",
        "extra_args": [],
        "alias": "",
        "mmproj": "",
        "mmproj_auto": true,
        "no_mmproj_offload": false,
        "spec_draft_n": "",
        "n_cpu_moe": 0,
        // MoE 专家显存缓存 MiB（0 = 关闭）
        "moe_cache_mib": 0,
    })
}

// ═══ 事件推送 seam ═══════════════════════════════════════════════════

/// 启动/停止状态变化后通知前端刷新顶部胶囊（集成模式下显示 4 态）。
fn notify_state_change() {
    push_event("llamaStateChanged", &[]);
}

fn stderr_log(m: &str) {
    log::warn!("[llama] {m}");
}

fn default_log() -> LogFn {
    Arc::new(|m: &str| stderr_log(m))
}

// ═══ Release 抓取与解析 ══════════════════════════════════════════════

/// 抓取并解析 JSON；网络抖动时退避重试。
pub(crate) fn fetch_json(
    url: &str,
    cancel: Option<&dyn CancelFlag>,
    timeout: u64,
    retries: u32,
) -> Result<Value, String> {
    use hammy_infra::downloader::HttpSeamError;
    let retries = retries.max(1);
    let dl = Downloader::new();
    for attempt in 1..=retries {
        if cancel.map(|c| c.is_cancelled()).unwrap_or(false) {
            return Err(CANCELLED_ERR.to_string());
        }
        let req = HttpRequest {
            url: url.to_string(),
            method: "GET".to_string(),
            headers: vec![("User-Agent".to_string(), "video-rename-gui".to_string())],
            body: None,
        };
        let outcome: Result<Value, (bool, String)> = match dl.urlopen_once(&req, timeout) {
            Ok(mut resp) => {
                let body = match cancel {
                    Some(c) => resp.read_body_cancellable(c),
                    None => resp.read_body(),
                };
                body.map_err(|e| (true, e.to_string())).and_then(|body| {
                    serde_json::from_slice(&body)
                        .map_err(|e| (true, format!("响应 JSON 解析失败: {e}")))
                })
            }
            Err(e @ HttpSeamError::Http { code, .. }) => {
                // Python 对位 `if (e.code < 500 and e.code != 429) or attempt >= 3: raise`
                let retryable = !(code < 500 && code != 429);
                Err((retryable, e.to_string()))
            }
            Err(e) => Err((true, e.to_string())),
        };
        match outcome {
            Ok(v) => return Ok(v),
            Err((retryable, msg)) => {
                // Python 对位取消置位优先按取消处理
                if cancel.map(|c| c.is_cancelled()).unwrap_or(false) {
                    return Err(CANCELLED_ERR.to_string());
                }
                if !retryable || attempt >= retries {
                    return Err(msg);
                }
            }
        }
        // Python 对位 time.sleep(attempt)；睡眠期取消即中断
        let wait = 1.0 * f64::from(attempt);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs_f64(wait);
        while std::time::Instant::now() < deadline {
            if cancel.map(|c| c.is_cancelled()).unwrap_or(false) {
                return Err(CANCELLED_ERR.to_string());
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
    unreachable!("重试耗尽路径已在循环内返回")
}

/// 规范化加速代理站地址：去首尾空白/尾部斜杠；缺协议时补 https://。
pub fn norm_proxy(proxy: &str) -> String {
    let p = proxy.trim().trim_end_matches('/');
    if !p.is_empty() && !p.starts_with("http://") && !p.starts_with("https://") {
        return format!("https://{p}");
    }
    p.to_string()
}

/// GitHub 下载地址前缀加速代理站（gh-proxy 类：代理站 + 完整原地址）。
pub fn proxy_url(proxy: &str, url: &str) -> String {
    let p = norm_proxy(proxy);
    if p.is_empty() || !url.starts_with("http") {
        return url.to_string();
    }
    format!("{p}/{url}")
}

fn stable_asset(name: &str) -> String {
    format!("https://github.com/ggml-org/llama.cpp/releases/download/{STABLE_BUILD_TAG}/{name}")
}

fn stable_builds() -> Vec<Value> {
    vec![
        json!({
            "type": "cuda", "ver": "13.5",
            "precompiled_url": stable_asset(&format!("llama-{STABLE_BUILD_TAG}-bin-win-cuda-13.5-x64.zip")),
            "precompiled_size": 229815294_i64,
            "cudart_url": stable_asset("cudart-llama-bin-win-cuda-13.5-x64.zip"),
            "cudart_size": 426314199_i64,
            "key": "cuda-13.5",
        }),
        json!({
            "type": "cuda", "ver": "12.4",
            "precompiled_url": stable_asset(&format!("llama-{STABLE_BUILD_TAG}-bin-win-cuda-12.4-x64.zip")),
            "precompiled_size": 392401784_i64,
            "cudart_url": stable_asset("cudart-llama-bin-win-cuda-12.4-x64.zip"),
            "cudart_size": 391443627_i64,
            "key": "cuda-12.4",
        }),
        json!({
            "type": "vulkan", "ver": "",
            "precompiled_url": stable_asset(&format!("llama-{STABLE_BUILD_TAG}-bin-win-vulkan-x64.zip")),
            "precompiled_size": 31190404_i64,
            "cudart_url": "", "cudart_size": 0_i64,
            "key": "vulkan",
        }),
        json!({
            "type": "cpu", "ver": "",
            "precompiled_url": stable_asset(&format!("llama-{STABLE_BUILD_TAG}-bin-win-cpu-x64.zip")),
            "precompiled_size": 27790321_i64,
            "cudart_url": "", "cudart_size": 0_i64,
            "key": "cpu",
        }),
    ]
}

fn make_channel(
    cid: &str,
    name: &str,
    tag: &str,
    builds: Vec<Value>,
    gpu: &hammy_infra::gpu::GpuInfo,
) -> Value {
    let cuda_candidates: Vec<(&str, &str)> = builds
        .iter()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("cuda"))
        .map(|b| {
            (
                b.get("key").and_then(Value::as_str).unwrap_or(""),
                b.get("ver").and_then(Value::as_str).unwrap_or(""),
            )
        })
        .collect();
    let recommended_key = hammy_infra::gpu::pick_cuda_version(&gpu.cuda_max, &cuda_candidates)
        .or_else(|| {
            builds
                .iter()
                .find(|b| b.get("type").and_then(Value::as_str) == Some("cpu"))
                .and_then(|b| b.get("key"))
                .and_then(Value::as_str)
                .map(str::to_string)
        });
    json!({
        "id": cid,
        "name": name,
        "tag": tag,
        "builds": builds,
        "recommended_key": recommended_key,
    })
}

/// 稳定版静态构建渠道。
pub fn get_stable_release_assets() -> Value {
    let gpu = hammy_infra::gpu::detect_gpu_cached();
    let tag = format!("{STABLE_VERSION} · {STABLE_BUILD_TAG}");
    let channel = make_channel("stable", "稳定版", &tag, stable_builds(), &gpu);
    json!({
        "ok": true,
        "channels": [channel],
        "gpu": serde_json::to_value(&gpu).unwrap_or(Value::Null),
    })
}

#[derive(Debug, Clone)]
struct ProbeState {
    n: u64,
    done_at: Option<Instant>,
    err: String,
}

fn source_name(src: &str) -> &str {
    if src.is_empty() {
        "GitHub 直连"
    } else {
        src
    }
}

fn probe_error(e: impl std::fmt::Display) -> String {
    let s: String = e.to_string().chars().take(100).collect();
    if s.is_empty() {
        "连接失败".to_string()
    } else {
        s
    }
}

/// 并发测速直连与内置加速源，返回可用源（快→慢）。
fn rank_sources(
    target_url: &str,
    stop: Option<&dyn CancelFlag>,
    dbg: Option<&LogFn>,
) -> Result<Vec<String>, String> {
    let mut sources = Vec::with_capacity(1 + AUTO_PROXIES.len());
    sources.push(String::new());
    sources.extend(AUTO_PROXIES.iter().map(|s| s.to_string()));
    rank_sources_with(Arc::new(Downloader::new()), &sources, target_url, stop, dbg)
}

fn rank_sources_with(
    dl: Arc<Downloader>,
    sources: &[String],
    target_url: &str,
    stop: Option<&dyn CancelFlag>,
    dbg: Option<&LogFn>,
) -> Result<Vec<String>, String> {
    if stop.map(|s| s.is_cancelled()).unwrap_or(false) {
        return Err(CANCELLED_ERR.to_string());
    }
    let state: Arc<Mutex<HashMap<String, ProbeState>>> = Arc::new(Mutex::new(
        sources
            .iter()
            .map(|p| {
                (
                    p.clone(),
                    ProbeState {
                        n: 0,
                        done_at: None,
                        err: String::new(),
                    },
                )
            })
            .collect(),
    ));
    let abort = Arc::new(AtomicBool::new(false));
    let start = Instant::now();
    let handles: Vec<_> = sources
        .iter()
        .map(|proxy| {
            let proxy = proxy.clone();
            let url = proxy_url(&proxy, target_url);
            let state = Arc::clone(&state);
            let abort = Arc::clone(&abort);
            let dl = Arc::clone(&dl);
            std::thread::spawn(move || {
                let set = |state: &Arc<Mutex<HashMap<String, ProbeState>>>,
                           f: &dyn Fn(&mut ProbeState)| {
                    if let Ok(mut st) = state.lock() {
                        if let Some(s) = st.get_mut(&proxy) {
                            f(s);
                        }
                    }
                };
                let req = HttpRequest {
                    url,
                    method: "GET".to_string(),
                    headers: vec![
                        ("User-Agent".to_string(), "video-rename-gui".to_string()),
                        (
                            "Range".to_string(),
                            format!("bytes=0-{}", PROXY_PROBE_BYTES - 1),
                        ),
                    ],
                    body: None,
                };
                let mut resp = match dl.urlopen_once(&req, PROXY_PROBE_TIMEOUT) {
                    Ok(r) => r,
                    Err(e) => {
                        if !abort.load(AtomicOrdering::Acquire) {
                            let msg = probe_error(&e);
                            set(&state, &|s| s.err = msg.clone());
                        }
                        return;
                    }
                };
                let mut head = Vec::with_capacity(4);
                let mut buf = vec![0u8; 64 * 1024];
                let mut n: u64 = 0;
                loop {
                    if n >= PROXY_PROBE_BYTES || abort.load(AtomicOrdering::Acquire) {
                        break;
                    }
                    match resp.reader.read(&mut buf) {
                        Ok(0) => break,
                        Ok(k) => {
                            if head.len() < 4 {
                                let need = 4 - head.len();
                                head.extend_from_slice(&buf[..k.min(need)]);
                            }
                            n += k as u64;
                            set(&state, &|s| s.n = n);
                        }
                        Err(e) => {
                            if !abort.load(AtomicOrdering::Acquire) {
                                let msg = probe_error(&e);
                                set(&state, &|s| s.err = msg.clone());
                            }
                            return;
                        }
                    }
                }
                let invalid_head = head.as_slice() != b"PK\x03\x04";
                if n > 0 && invalid_head {
                    set(&state, &|s| s.err = "响应非 zip".to_string());
                } else if n >= PROXY_PROBE_BYTES {
                    set(&state, &|s| s.done_at = Some(Instant::now()));
                } else if abort.load(AtomicOrdering::Acquire) {
                    return;
                } else {
                    set(&state, &|s| s.err = "响应提前结束".to_string());
                }
            })
        })
        .collect();
    let mut deadline = start + Duration::from_secs_f64(PROXY_PROBE_WINDOW);
    let mut grace_applied = false;
    let mut cancelled = false;
    while Instant::now() < deadline {
        if stop.map(|s| s.is_cancelled()).unwrap_or(false) {
            cancelled = true;
            break;
        }
        let (all_done, any_done) = {
            let st = state.lock().unwrap_or_else(|e| e.into_inner());
            (
                st.values()
                    .all(|s| s.done_at.is_some() || !s.err.is_empty()),
                st.values().any(|s| s.done_at.is_some()),
            )
        };
        if all_done {
            break;
        }
        if !grace_applied && any_done {
            let grace_deadline = Instant::now() + Duration::from_secs_f64(PROXY_PROBE_GRACE);
            if grace_deadline < deadline {
                deadline = grace_deadline;
            }
            grace_applied = true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    abort.store(true, AtomicOrdering::Release);
    let end = Instant::now();
    drop(handles);
    if cancelled {
        return Err(CANCELLED_ERR.to_string());
    }
    let snap = state.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let speed = |st: &ProbeState| -> f64 {
        let elapsed = st
            .done_at
            .unwrap_or(end)
            .saturating_duration_since(start)
            .as_secs_f64()
            .max(1e-6);
        st.n as f64 / elapsed
    };
    let mut ok: Vec<(String, f64)> = sources
        .iter()
        .filter_map(|p| {
            let st = snap.get(p)?;
            if st.err.is_empty() && st.n > 0 {
                Some((p.clone(), speed(st)))
            } else {
                None
            }
        })
        .collect();
    ok.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let ranked: Vec<String> = ok.iter().map(|(p, _)| p.clone()).collect();
    if let Some(d) = dbg {
        let mut parts: Vec<String> = ok
            .iter()
            .map(|(p, s)| format!("{} {:.2}MB/s", source_name(p), s / (1 << 20) as f64))
            .collect();
        for p in sources {
            if ranked.contains(p) {
                continue;
            }
            let err = snap
                .get(p)
                .map(|s| s.err.as_str())
                .filter(|e| !e.is_empty())
                .unwrap_or("超时");
            parts.push(format!("{} 失败({err})", source_name(p)));
        }
        if !parts.is_empty() {
            d(&format!("下载源测速: {}", parts.join(", ")));
        }
    }
    Ok(ranked)
}

/// 预编译二进制资源正则（CUDA 版含独立 cudart；Vulkan/CPU 版单压缩包）。
fn pre_regexes() -> &'static [(&'static str, FancyRegex)] {
    static RES: OnceLock<Vec<(&'static str, FancyRegex)>> = OnceLock::new();
    RES.get_or_init(|| {
        vec![
            (
                "cuda",
                FancyRegex::new(r"llama-.*-bin-win-cuda-(\d+\.\d+)-x64\.zip$").unwrap(),
            ),
            (
                "vulkan",
                FancyRegex::new(r"llama-.*-bin-win-vulkan-x64\.zip$").unwrap(),
            ),
            (
                "cpu",
                FancyRegex::new(r"llama-.*-bin-win-cpu-x64\.zip$").unwrap(),
            ),
        ]
    })
}

fn cudart_regex() -> &'static FancyRegex {
    static RE: OnceLock<FancyRegex> = OnceLock::new();
    RE.get_or_init(|| FancyRegex::new(r"cudart-llama-bin-win-cuda-(\d+\.\d+)-x64\.zip$").unwrap())
}

/// release 缓存有效期（秒）：避免一直使用过期版本列表
const CACHE_TTL_SECS: u64 = 10 * 60;

/// 构建唯一标识（前端选项值）：cuda 带版本号，其余用类型名。
pub fn build_key(b: &Value) -> String {
    if b.get("type").and_then(Value::as_str) == Some("cuda") {
        return format!(
            "cuda-{}",
            b.get("ver").and_then(Value::as_str).unwrap_or("")
        );
    }
    b.get("type")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string()
}

/// 解析前端传回的 build_sel（如 "cuda-12.8"）；manual/空返回 None。
pub fn parse_build_sel<'a>(sel: &str, builds: &'a [Value]) -> Option<&'a Value> {
    if sel.is_empty() || sel == "manual" {
        return None;
    }
    builds.iter().find(|b| build_key(b) == sel)
}

/// 解析单个 release 的 win 构建资产。Python `_parse_release_assets` 对位
///（插入序 dict；类型优先 cuda 前、CUDA 版本高者前稳定排序）。
pub fn parse_release_assets(data: &Value) -> Option<(String, Vec<Value>)> {
    let assets = data.get("assets").and_then(Value::as_array)?;
    // 插入序 pair 集合（Python dict 语义）
    let mut keys: Vec<String> = Vec::new();
    let mut pairs: HashMap<String, Value> = HashMap::new();

    /// 插入序 pair 集合；键不存在则创建新 pair。
    fn get_or_create<'a>(
        keys: &'a mut Vec<String>,
        pairs: &'a mut HashMap<String, Value>,
        key: String,
        t: &str,
        ver: &str,
    ) -> &'a mut Value {
        if !pairs.contains_key(&key) {
            keys.push(key.clone());
            pairs.insert(
                key.clone(),
                json!({
                    "type": t, "ver": ver,
                    "precompiled_url": "", "cudart_url": "",
                    "precompiled_size": 0, "cudart_size": 0,
                }),
            );
        }
        pairs.get_mut(&key).unwrap()
    }

    for a in assets {
        let name = a.get("name").and_then(Value::as_str).unwrap_or("");
        let url = a
            .get("browser_download_url")
            .and_then(Value::as_str)
            .unwrap_or("");
        let size = a.get("size").and_then(Value::as_i64).unwrap_or(0);
        for (t, rgx) in pre_regexes() {
            if let Ok(Some(m)) = rgx.captures(name) {
                let ver = m.get(1).map(|g| g.as_str().to_string()).unwrap_or_default();
                let key = if ver.is_empty() {
                    t.to_string()
                } else {
                    format!("{t}-{ver}")
                };
                let e = get_or_create(&mut keys, &mut pairs, key, t, &ver);
                e["precompiled_url"] = json!(url);
                e["precompiled_size"] = json!(size);
                break;
            }
        }
        if let Ok(Some(m)) = cudart_regex().captures(name) {
            let ver = m.get(1).map(|g| g.as_str().to_string()).unwrap_or_default();
            let key = format!("cuda-{ver}");
            let e = get_or_create(&mut keys, &mut pairs, key, "cuda", &ver);
            e["cudart_url"] = json!(url);
            e["cudart_size"] = json!(size);
        }
    }

    let order = |t: &str| -> i64 {
        match t {
            "cuda" => 0,
            "vulkan" => 1,
            "cpu" => 2,
            _ => 9,
        }
    };
    let mut builds: Vec<Value> = Vec::new();
    for key in &keys {
        let info = &pairs[key];
        if info
            .get("precompiled_url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .is_empty()
        {
            continue;
        }
        let mut b = json!({
            "type": info["type"],
            "ver": info["ver"],
            "precompiled_url": info["precompiled_url"],
            "cudart_url": info.get("cudart_url").cloned().unwrap_or(json!("")),
            "precompiled_size": info.get("precompiled_size").cloned().unwrap_or(json!(0)),
            "cudart_size": info.get("cudart_size").cloned().unwrap_or(json!(0)),
        });
        b["key"] = json!(build_key(&b));
        builds.push(b);
    }
    if builds.is_empty() {
        return None;
    }

    builds.sort_by(|a, b| {
        let key = |b: &Value| -> (i64, i64, i64) {
            let ver = b.get("ver").and_then(Value::as_str).unwrap_or("");
            let vt = if ver.is_empty() {
                vec![0]
            } else {
                hammy_infra::gpu::ver_tuple(ver)
            };
            (
                order(b.get("type").and_then(Value::as_str).unwrap_or("")),
                -vt.first().copied().unwrap_or(0),
                -vt.get(1).copied().unwrap_or(0),
            )
        };
        key(a).cmp(&key(b))
    });
    Some((
        data.get("tag_name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        builds,
    ))
}

struct ReleaseCache {
    data: Option<Value>,
    at: Option<Instant>,
    fetching: bool,
    gen: u64,
}

static RELEASE: OnceLock<Mutex<ReleaseCache>> = OnceLock::new();

fn release_cache() -> &'static Mutex<ReleaseCache> {
    RELEASE.get_or_init(|| {
        Mutex::new(ReleaseCache {
            data: None,
            at: None,
            fetching: false,
            gen: 0,
        })
    })
}

/// 拉取最新预发布版构建资源。
pub fn get_latest_release_assets(
    force: bool,
    stop: Option<&dyn CancelFlag>,
) -> Result<Value, String> {
    let cancelled = || -> bool { stop.map(|s| s.is_cancelled()).unwrap_or(false) };
    let mut seen_gen: Option<u64> = None;
    loop {
        {
            let mut c = release_cache().lock().unwrap_or_else(|e| e.into_inner());
            if force {
                if let Some(g) = seen_gen {
                    if c.gen != g {
                        if let Some(d) = &c.data {
                            return Ok(d.clone());
                        }
                    }
                }
            } else if let (Some(d), Some(at)) = (&c.data, c.at) {
                if at.elapsed() < Duration::from_secs(CACHE_TTL_SECS) {
                    return Ok(d.clone());
                }
            }
            if c.fetching {
                if cancelled() {
                    return Err("InstallCancelled".to_string());
                }
                if force && seen_gen.is_none() {
                    seen_gen = Some(c.gen);
                }
                drop(c);
                std::thread::sleep(Duration::from_millis(250));
                continue;
            }
            c.fetching = true;
        }

        let result = (|| -> Result<Value, String> {
            if cancelled() {
                return Err("InstallCancelled".to_string());
            }
            let releases = fetch_json(GITHUB_API, stop, 20, 3)?;
            let list = releases
                .as_array()
                .ok_or("GitHub 返回格式异常，未获取到 release 列表")?;
            // 预发布：列表里首个能解析出 win 构建的 release
            let mut pre: Option<(String, Vec<Value>)> = None;
            for rel in list {
                if !rel.is_object() {
                    continue;
                }
                pre = parse_release_assets(rel);
                if pre.is_some() {
                    break;
                }
            }
            let Some(pre) = pre else {
                return Err("最近 release 中没有可用 win 构建资产".to_string());
            };
            let gpu = hammy_infra::gpu::detect_gpu_cached();
            let channel = make_channel("pre", "预发布版", &pre.0, pre.1, &gpu);
            Ok(json!({
                "ok": true,
                "channels": [channel],
                "gpu": serde_json::to_value(&gpu).unwrap_or(Value::Null),
            }))
        })();

        let mut c = release_cache().lock().unwrap_or_else(|e| e.into_inner());
        c.fetching = false;
        if let Ok(v) = &result {
            c.data = Some(v.clone());
            c.at = Some(Instant::now()); // 抓取完成时刻起算 TTL
            c.gen = c.gen.wrapping_add(1);
        }
        drop(c);
        return result;
    }
}

// ═══ 模型扫描（infra gguf 复用 + 包装） ══════════════════════════════

/// 扫描模型目录子树及上一级目录（限定在 models_dir 内）。
pub fn find_draft_model(model_path: &Path) -> Option<PathBuf> {
    hammy_infra::gguf::find_draft_model_in(model_path, Some(&get_models_dir()))
}

/// 扫描模型文件夹下的 .gguf（infra gguf 复用，指纹缓存与磁盘缓存同源）。
pub fn scan_models(models_dir: Option<&Path>, force: bool) -> Vec<hammy_infra::gguf::ModelEntry> {
    let base = models_dir
        .map(|p| p.to_path_buf())
        .unwrap_or_else(get_models_dir);
    if !base.is_dir() {
        return Vec::new();
    }
    hammy_infra::gguf::scan_models_opt(&base, &llama_scan_cache_file(), force)
}

// ═══ per-model 参数记忆 ══════════════════════════════════════════════

/// 全局专用键（不进 per-model 配置）。
pub const GLOBAL_ONLY_KEYS: &[&str] = &[
    "model",
    "auto_run",
    "show_logs",
    "models_dir",
    "last_model",
    "integrate",
    "enabled",
];

fn is_global_key(k: &str) -> bool {
    GLOBAL_ONLY_KEYS.contains(&k)
}

/// 从提交的完整参数中拆分 per-model 更新（剔除全局键；n_cpu_moe/moe_cache_mib >0 保留否则移除）。
pub fn model_config_updates(params: &Value) -> (String, Value) {
    let model = params
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if model.is_empty() {
        return (String::new(), json!({}));
    }
    let mut updates = Map::new();
    if let Some(obj) = params.as_object() {
        for (k, v) in obj {
            if is_global_key(k) {
                continue;
            }
            if k == "n_cpu_moe" || k == "moe_cache_mib" {
                let n = py_int(Some(v), 0);
                if n > 0 {
                    updates.insert(k.clone(), json!(n));
                } else {
                    updates.insert(k.clone(), Value::Null); // None 语义：从 per-model 移除
                }
            } else {
                updates.insert(k.clone(), v.clone());
            }
        }
    }
    (model, Value::Object(updates))
}

/// 按路径（大小写/分隔符不敏感）取 per-model 配置。
pub(crate) fn model_cfg_by_path<'a>(cfgs: &'a Value, path: &str) -> Option<&'a Value> {
    let obj = cfgs.as_object()?;
    obj.get(path)
        .or_else(|| obj.iter().find(|(k, _)| same_path(k, path)).map(|(_, v)| v))
}

/// 把提交参数合并进指定模型的 per-model 配置。
pub fn apply_model_configs(params: &Value) -> bool {
    try_apply_model_configs(params).unwrap_or(false)
}

fn try_apply_model_configs(params: &Value) -> std::io::Result<bool> {
    let (model, updates) = model_config_updates(params);
    if model.is_empty() {
        return Ok(false);
    }
    let Some(upd_obj) = updates.as_object() else {
        return Ok(false);
    };
    if upd_obj.is_empty() {
        return Ok(false);
    }
    let model_key = model;
    config_store::update_llama_model_configs(|mcfgs| {
        if !mcfgs.is_object() {
            *mcfgs = json!({});
        }
        let obj = mcfgs.as_object_mut().unwrap();
        let old_key = obj.keys().find(|k| same_path(k, &model_key)).cloned();
        if let Some(old_key) = old_key {
            if old_key != model_key {
                if let Some(entry) = obj.remove(&old_key) {
                    obj.insert(model_key.clone(), entry);
                }
            }
        }
        let entry = obj.entry(model_key.clone()).or_insert_with(|| json!({}));
        for (k, v) in upd_obj {
            if v.is_null() {
                if let Some(e) = entry.as_object_mut() {
                    e.remove(k);
                }
            } else if let Some(e) = entry.as_object_mut() {
                e.insert(k.clone(), v.clone());
            }
        }
        crate::services::workspace_store::Mutate::Modified
    })?;
    Ok(true)
}

/// 为扫描到的新模型初始化 per-model 配置（继承全局非专用键 + 默认 ctx）。
pub fn ensure_model_configs(models: &[hammy_infra::gguf::ModelEntry]) -> Value {
    // Python 对位 by_path dict：空路径剔除、同路径去重（保首现序）
    let mut seen = std::collections::HashSet::new();
    let by_path: Vec<String> = models
        .iter()
        .filter(|m| !m.path.is_empty())
        .filter(|m| seen.insert(m.path.clone()))
        .map(|m| m.path.clone())
        .collect();
    if by_path.is_empty() {
        return json!({});
    }
    let mcfgs = config_store::load_llama_model_configs();
    let missing: Vec<String> = by_path
        .iter()
        .filter(|p| model_cfg_by_path(&mcfgs, p.as_str()).is_none())
        .cloned()
        .collect();
    if !missing.is_empty() {
        let def = defaults();
        let default_ctx = py_int(def.get("ctx"), 0);
        let ctx_by_path: HashMap<&str, i64> = models
            .iter()
            .filter(|m| !m.path.is_empty())
            .map(|m| (m.path.as_str(), m.ctx))
            .collect();
        let missing = missing.clone();
        if let Err(e) = config_store::update_llama_model_configs(|inner| {
            for p in &missing {
                let mut entry = def.as_object().cloned().unwrap_or_default();
                let mctx = ctx_by_path.get(p.as_str()).copied().unwrap_or(0);
                let ctx = if mctx > 0 {
                    default_ctx.min(mctx)
                } else {
                    default_ctx
                };
                entry.insert("ctx".to_string(), json!(ctx));
                entry.remove("n_cpu_moe");
                entry.remove("moe_cache_mib");
                if let Some(obj) = inner.as_object_mut() {
                    obj.insert(p.clone(), Value::Object(entry));
                } else {
                    *inner = json!({ p.clone(): Value::Object(entry) });
                }
            }
            crate::services::workspace_store::Mutate::Modified
        }) {
            stderr_log(&format!("初始化模型配置失败: {e}"));
        }
    }
    config_store::load_llama_model_configs()
}

/// 模型目录变更后的清理：失效条目 + last_model。
pub fn purge_stale_after_dir_change(old_dir: &str, new_dir: &str) -> bool {
    try_purge_stale_after_dir_change(old_dir, new_dir).unwrap_or(false)
}

fn try_purge_stale_after_dir_change(old_dir: &str, new_dir: &str) -> std::io::Result<bool> {
    if old_dir == new_dir {
        return Ok(false);
    }
    let nd = abs_dir(new_dir);
    let mcfgs = config_store::load_llama_model_configs();
    let stale: Vec<String> = mcfgs
        .as_object()
        .map(|m| m.keys().filter(|p| !path_in_dir(p, &nd)).cloned().collect())
        .unwrap_or_default();
    let lm = config_store::load_llama_config()
        .get("last_model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let lm_stale = !lm.is_empty() && !path_in_dir(&lm, &nd);
    if stale.is_empty() && !lm_stale {
        return Ok(false);
    }
    if !stale.is_empty() {
        let stale = stale.clone();
        config_store::update_llama_model_configs(|inner| {
            if let Some(obj) = inner.as_object_mut() {
                for p in &stale {
                    obj.remove(p);
                }
            }
            crate::services::workspace_store::Mutate::Modified
        })?;
    }
    if lm_stale {
        config_store::update_llama_config(|c| {
            if let Some(obj) = c.as_object_mut() {
                obj.remove("last_model");
            }
            crate::services::workspace_store::Mutate::Modified
        })?;
    }
    Ok(true)
}

// ═══ 运行时状态 ══════════════════════════════════════════════════════

/// llama-server 子进程句柄（Python `_llama_proc` 身份语义用 Arc::ptr_eq）。
pub struct LlamaProc {
    pub child: Arc<Mutex<Child>>,
    key: Mutex<Option<RegistryKey>>,
}

impl LlamaProc {
    fn register(&self) {
        *self.key.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(register_subprocess(&self.child));
    }
    fn unregister(&self) {
        if let Some(k) = self.key.lock().unwrap_or_else(|e| e.into_inner()).take() {
            unregister_subprocess(k);
        }
    }
    fn pid(&self) -> Option<u32> {
        Some(self.child.lock().unwrap_or_else(|e| e.into_inner()).id())
    }
    fn alive(&self) -> bool {
        self.child
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .try_wait()
            .map(|s| s.is_none())
            .unwrap_or(false)
    }
    fn exited(&self) -> bool {
        !self.alive()
    }
}

#[derive(Default)]
struct LlamaRuntime {
    proc: Option<Arc<LlamaProc>>,
    running: bool,
    starting: bool,
    pid: Option<u32>,
    port: Option<i64>,
    model: Option<String>,
    launch_failed: Option<String>,
    port_conflict: Option<i64>,
}

static RUNTIME: OnceLock<Mutex<LlamaRuntime>> = OnceLock::new();
static LAUNCH_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn runtime() -> &'static Mutex<LlamaRuntime> {
    RUNTIME.get_or_init(|| Mutex::new(LlamaRuntime::default()))
}

fn launch_lock() -> &'static Mutex<()> {
    LAUNCH_LOCK.get_or_init(|| Mutex::new(()))
}

/// llama.cpp 安装/运行状态（Python `get_status`；键序 = dict 字面量序）。
pub fn get_status() -> Value {
    let dir = llama_dir();
    let dir_exists = dir.is_dir();
    let ready = dir.join(EXE_NAME).is_file();
    let vf = dir.join(".version");
    let version = if ready && vf.is_file() {
        std::fs::read_to_string(&vf)
            .map(|s| s.trim().to_string())
            .unwrap_or_default()
    } else {
        String::new()
    };
    let models_dir = get_models_dir();
    let models = scan_models(None, false);
    let (running, starting, launch_failed, port_conflict, pid, port, model) = {
        let st = runtime().lock().unwrap_or_else(|e| e.into_inner());
        let running = st.running && st.proc.as_ref().map(|p| p.alive()).unwrap_or(false);
        (
            running,
            st.starting,
            st.launch_failed.clone(),
            st.port_conflict,
            st.pid,
            st.port,
            st.model.clone(),
        )
    };
    json!({
        "dir_exists": dir_exists,
        "ready": ready,
        "version": version,
        "models_dir": py_path_str(&models_dir),
        "default_models_dir": py_path_str(&default_models_dir()),
        "models": models,
        "running": running,
        "starting": starting,
        "launch_failed": launch_failed,
        "port_conflict": port_conflict,
        "pid": pid,
        "port": port,
        "model": model,
    })
}

/// 安装被用户取消（Python `InstallCancelled`：外层据此返回「安装已取消」）。
pub const CANCELLED_ERR: &str = "InstallCancelled";

fn is_cancelled_err(e: &str) -> bool {
    e == CANCELLED_ERR
}

// ═══ 安装 / 卸载 ══════════════════════════════════════════════════════

fn log_network_fallback(log: &LogFn, build_tag: &str) {
    let dir = llama_dir();
    let hint = if build_tag.is_empty() {
        "Windows 预编译包".to_string()
    } else {
        format!("{build_tag} 预编译包")
    };
    log("网络原因导致失败时，请稍后再试；也可手动下载解压安装：");
    log(&format!(
        "打开 https://github.com/ggml-org/llama.cpp/releases 下载对应 zip（{hint}，内含 llama-server.exe）"
    ));
    log(&format!(
        "解压后放入 {} 文件夹，重新打开设置刷新状态即可。",
        py_path_str(&dir)
    ));
}

/// 删除非 zip 魔数的半成品文件。
fn clean_invalid_zip(path: &Path) {
    if !path.is_file() {
        return;
    }
    let Ok(mut fh) = std::fs::File::open(path) else {
        return;
    };
    let mut head = [0u8; 4];
    let n = std::io::Read::read(&mut fh, &mut head).unwrap_or(0);
    if n < 4 || &head != b"PK\x03\x04" {
        let _ = std::fs::remove_file(path);
    }
}

/// 确保 llama-server.exe 位于 target 根目录；若被包了一层子目录则上提。
fn normalize_layout(target: &Path) -> bool {
    if target.join(EXE_NAME).is_file() {
        return true;
    }
    // 找第一个嵌套的 exe（Python rglob(EXE_NAME) 大小写不敏感）
    let mut nested: Option<PathBuf> = None;
    for p in walkdir_all(target) {
        let is_exe = p
            .file_name()
            .map(|n| n.to_string_lossy().eq_ignore_ascii_case(EXE_NAME))
            .unwrap_or(false);
        if p.is_file() && is_exe {
            nested = p.parent().map(|d| d.to_path_buf());
            break;
        }
    }
    if let Some(nested) = nested {
        if nested != target {
            // 上提全部内容（同名目标先移除）
            if let Ok(rd) = std::fs::read_dir(&nested) {
                for item in rd.flatten() {
                    let dest = target.join(item.file_name());
                    if dest.exists() {
                        if dest.is_dir() {
                            let _ = hammy_engine::utils::force_rmtree(&dest);
                        } else {
                            let _ = std::fs::remove_file(&dest);
                        }
                    }
                    let _ = std::fs::rename(item.path(), &dest);
                }
            }
            // 删空的嵌套树（深→浅）并向上清理空包装目录
            let mut dirs: Vec<PathBuf> = walkdir_all(&nested)
                .into_iter()
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort_by_key(|p| std::cmp::Reverse(p.to_string_lossy().len()));
            for d in dirs {
                let _ = std::fs::remove_dir(&d);
            }
            let mut cur = nested;
            while cur != target {
                if std::fs::remove_dir(&cur).is_err() {
                    break;
                }
                let Some(parent) = cur.parent() else {
                    break;
                };
                cur = parent.to_path_buf();
            }
        }
    }
    target.join(EXE_NAME).is_file()
}

/// 递归枚举全部条目（目录+文件；排序保证确定性）。
fn walkdir_all(base: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![base.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        let mut entries: Vec<_> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                stack.push(p.clone());
            }
            out.push(p);
        }
    }
    out
}

/// 换源下载的提前退出原因。
#[derive(Debug)]
enum FallbackErr {
    /// 用户取消
    Cancelled,
    /// 下载调用出错
    Failed(String),
}

#[derive(Debug, Default)]
struct DlProgress {
    done_base: u64,
    total: u64,
    log_pct: i64,
}

fn fetch_stable_build_from_api(
    key: &str,
    stop: Option<&dyn CancelFlag>,
    proxy: &str,
) -> Result<Option<Value>, String> {
    let raw = format!("{GITHUB_TAG_API}{STABLE_BUILD_TAG}");
    let url = if proxy.is_empty() {
        raw
    } else {
        proxy_url(proxy, &raw)
    };
    let data = fetch_json(&url, stop, 8, 1)?;
    Ok(parse_release_assets(&data)
        .and_then(|(_, builds)| builds.into_iter().find(|b| build_key(b) == key)))
}

fn try_source<F>(
    src: &str,
    pending: &mut Vec<Value>,
    last: &mut Option<DownloadResult>,
    dl_state: &Arc<Mutex<DlProgress>>,
    pass: &mut F,
) -> Result<bool, FallbackErr>
where
    F: FnMut(&[Value]) -> Result<DownloadResult, FallbackErr>,
{
    let batch: Vec<Value> = pending
        .iter()
        .map(|e| {
            let mut e = e.clone();
            e["url"] = json!(proxy_url(src, e["url"].as_str().unwrap_or("")));
            e
        })
        .collect();
    let res = pass(&batch)?;
    if res.cancelled {
        return Err(FallbackErr::Cancelled);
    }
    if res.ok {
        *last = Some(res);
        return Ok(true);
    }
    let failed: Vec<&str> = res.failed.iter().map(|f| f.file.as_str()).collect();
    if failed.is_empty() {
        pending.clear();
        *last = Some(res);
        return Ok(false);
    }
    let done_bytes: u64 = pending
        .iter()
        .filter(|e| !failed.contains(&e["label"].as_str().unwrap_or("")))
        .map(|e| e["size"].as_u64().unwrap_or(0))
        .sum();
    pending.retain(|e| failed.contains(&e["label"].as_str().unwrap_or("")));
    if done_bytes > 0 {
        dl_state.lock().unwrap_or_else(|e| e.into_inner()).done_base += done_bytes;
    }
    *last = Some(res);
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn run_sources<F, P>(
    proxy: &str,
    pending: &mut Vec<Value>,
    ranked_sources: &mut Option<Vec<String>>,
    last: &mut Option<DownloadResult>,
    dl_state: &Arc<Mutex<DlProgress>>,
    log: &LogFn,
    dbg: Option<&LogFn>,
    pass: &mut F,
    probe: &mut P,
) -> Result<bool, FallbackErr>
where
    F: FnMut(&[Value]) -> Result<DownloadResult, FallbackErr>,
    P: FnMut(&str) -> Result<Vec<String>, FallbackErr>,
{
    if !proxy.is_empty() {
        return try_source(proxy, pending, last, dl_state, pass);
    }
    if pending.is_empty() {
        return Ok(false);
    }
    if ranked_sources.is_none() {
        log("正在测速选择下载源…");
        let target = pending[0]["url"].as_str().unwrap_or("").to_string();
        *ranked_sources = Some(probe(&target)?);
    }
    let ranked = ranked_sources.as_ref().map(Vec::as_slice).unwrap_or(&[]);
    let Some(first) = ranked.first() else {
        if let Some(d) = dbg {
            d("下载源测速均失败");
        }
        *last = Some(DownloadResult {
            ok: false,
            downloaded: 0,
            failed: Vec::new(),
            cancelled: false,
            dir: None,
            error: Some("所有下载源测速均失败".to_string()),
        });
        return Ok(false);
    };
    if let Some(d) = dbg {
        d(&format!("选用最快下载源：{}", source_name(first)));
    }
    for (i, src) in ranked.iter().enumerate() {
        if try_source(src, pending, last, dl_state, pass)? {
            return Ok(true);
        }
        if pending.is_empty() {
            return Ok(false);
        }
        if i + 1 < ranked.len() {
            if let Some(d) = dbg {
                d(&format!(
                    "{} 下载失败，改用 {}…",
                    source_name(src),
                    source_name(&ranked[i + 1])
                ));
            }
        }
    }
    Ok(last.as_ref().map(|r| r.ok).unwrap_or(false))
}

/// 安装 llama.cpp：支持 manual / cuda-<ver> / vulkan / cpu。channel ∈ stable/pre。
///
/// proxy 为空时自动选源，否则固定使用该代理。
pub fn install(
    build_sel: &str,
    log: Option<LogFn>,
    proxy: &str,
    stop: Option<Arc<AtomicCancel>>,
    push: Option<EventPush>,
    channel: &str,
) -> Value {
    let log = log.unwrap_or_else(default_log);
    let proxy = norm_proxy(proxy);
    let check_cancel = |stop: &Option<Arc<AtomicCancel>>| -> Result<(), String> {
        if stop.as_ref().map(|s| s.is_cancelled()).unwrap_or(false) {
            return Err(CANCELLED_ERR.to_string());
        }
        Ok(())
    };
    let auto_enable = || {
        config_store::update_llama_config(|c| {
            if let Some(obj) = c.as_object_mut() {
                obj.insert("enabled".to_string(), json!(true));
                obj.insert("integrate".to_string(), json!(true));
            }
            crate::services::workspace_store::Mutate::Modified
        })
    };

    if build_sel.is_empty() {
        return json!({"ok": false, "error": "未指定构建（manual / cuda-<ver>）"});
    }

    let dir = llama_dir();

    if build_sel == "manual" {
        // Python：mkdir 失败抛异常（install_llama 捕获后报「安装过程异常」）
        if let Err(e) = std::fs::create_dir_all(&dir) {
            return json!({"ok": false, "error": format!("安装过程异常: {e}")});
        }
        let _ = std::fs::remove_file(dir.join(".version"));
        let models_dir = get_models_dir();
        if let Err(e) = std::fs::create_dir_all(&models_dir) {
            return json!({"ok": false, "error": format!("安装过程异常: {e}")});
        }
        log("已创建 llama.cpp 文件夹（手动安装模式）。");
        log(&format!(
            "请将对应的编译版本解压进：{}（需包含 llama-server.exe 及其依赖文件）",
            py_path_str(&dir)
        ));
        log(&format!(
            "模型文件 (.gguf) 请放入：{}",
            py_path_str(&models_dir)
        ));
        if let Err(e) = auto_enable() {
            return json!({"ok": false, "error": format!("写入配置失败: {e}")});
        }
        return json!({
            "ok": true,
            "manual": true,
            "message": "已创建 llama.cpp 文件夹（手动安装）。请将对应的编译版本解压放入该目录、把 .gguf 模型放入模型文件夹后刷新状态即可。",
            "dir": py_path_str(&dir),
            "models_dir": py_path_str(&models_dir),
        });
    }

    // 仍在运行时拒绝覆盖（避免占用中的 exe 触发 PermissionError）
    {
        let st = runtime().lock().unwrap_or_else(|e| e.into_inner());
        if st.proc.as_ref().map(|p| p.alive()).unwrap_or(false) {
            let pid = st.proc.as_ref().and_then(|p| p.pid());
            return json!({
                "ok": false,
                "error": format!("llama-server 正在运行（PID {}），请先停止服务再安装/更新",
                                 pid.unwrap_or(0))
            });
        }
    }

    if channel != "stable" && channel != "pre" {
        return json!({"ok": false, "error": format!("未找到版本渠道: {channel}")});
    }

    let steps = crate::services::installer::InstallSteps::new(2, Some(&[90.0, 10.0]), push.clone());
    let dl_step = 1usize;
    let extract_step = 2usize;
    let ch: Value = if channel == "stable" {
        json!({
            "tag": format!("{STABLE_VERSION} · {STABLE_BUILD_TAG}"),
            "version": STABLE_BUILD_TAG,
            "builds": stable_builds(),
        })
    } else {
        if check_cancel(&stop).is_err() {
            // Python（A）分支：release 获取阶段取消不写「安装已取消。」日志
            return cancelled_value();
        }
        let release =
            match get_latest_release_assets(false, stop.as_deref().map(|s| s as &dyn CancelFlag)) {
                Ok(v) => v,
                Err(e) => {
                    if is_cancelled_err(&e) {
                        return cancelled_value();
                    }
                    log_network_fallback(&log, "");
                    return json!({"ok": false, "error": format!("获取 release 失败: {e}")});
                }
            };
        match release
            .get("channels")
            .and_then(Value::as_array)
            .and_then(|cs| cs.first())
            .cloned()
        {
            Some(v) => v,
            None => return json!({"ok": false, "error": "获取 release 失败"}),
        }
    };
    let ch_tag = ch
        .get("tag")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let build_ver = ch
        .get("version")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&ch_tag)
        .trim()
        .to_string();
    let empty_builds: Vec<Value> = Vec::new();
    let builds_list = ch["builds"].as_array().unwrap_or(&empty_builds);
    let Some(build) = parse_build_sel(build_sel, builds_list).cloned() else {
        return json!({"ok": false, "error": format!("未找到构建: {build_sel}")});
    };
    if check_cancel(&stop).is_err() {
        return cancelled_value();
    }

    let parent_dir = dir
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(app_root);
    if let Err(e) = std::fs::create_dir_all(&parent_dir) {
        return json!({"ok": false, "error": format!("安装过程异常: {e}")});
    }
    let staging_dir = parent_dir.join(".llama_staging");
    if staging_dir.exists() {
        let _ = hammy_engine::utils::force_rmtree(&staging_dir);
    }
    let dl_dir = staging_dir.join("_dl");
    let out_dir = staging_dir.join("out");
    let key = build_key(&build);
    let pre_zip = dl_dir.join(format!("_pre_{key}.zip"));
    let cu_zip = dl_dir.join(format!("_cudart_{key}.zip"));
    let result = (|| -> Value {
        if let Err(e) = std::fs::create_dir_all(&dl_dir) {
            return json!({"ok": false, "error": format!("安装失败: {e}")});
        }
        if let Err(e) = std::fs::create_dir_all(&out_dir) {
            return json!({"ok": false, "error": format!("安装失败: {e}")});
        }
        let btype = build.get("type").and_then(Value::as_str).unwrap_or("");
        let bver = build.get("ver").and_then(Value::as_str).unwrap_or("");
        let tag = if bver.is_empty() {
            btype.to_string()
        } else {
            format!("{btype} {bver}")
        };
        log(&format!("开始安装 llama.cpp（{ch_tag} · {tag}）…"));
        if let Err(e) = check_cancel(&stop) {
            return cancelled_result(&e, &log);
        }
        if !proxy.is_empty() {
            log(&format!("下载将使用加速代理：{proxy}"));
        }

        let mut items: Vec<Value> = vec![json!({
            "url": build["precompiled_url"].as_str().unwrap_or(""),
            "filename": pre_zip.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
            "size": build.get("precompiled_size").cloned().unwrap_or(json!(0)),
            "label": "预编译",
        })];
        if !build
            .get("cudart_url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .is_empty()
        {
            items.push(json!({
                "url": build["cudart_url"].as_str().unwrap_or(""),
                "filename": cu_zip.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
                "size": build.get("cudart_size").cloned().unwrap_or(json!(0)),
                "label": "cudart",
            }));
        }
        let total_bytes: u64 = items.iter().map(|e| e["size"].as_u64().unwrap_or(0)).sum();
        let dl = Downloader::new();
        if let Some(disk_err) = dl.disk_error(&staging_dir, total_bytes.saturating_mul(3)) {
            return json!({"ok": false, "error": disk_err});
        }
        let dbg: Option<LogFn> = config_store::load_config()
            .ok()
            .and_then(|c| c.get("debug_log").and_then(Value::as_bool))
            .unwrap_or(false)
            .then(|| Arc::new(|m: &str| push_log(m, "debug")) as LogFn);
        let dl_state = Arc::new(Mutex::new(DlProgress {
            done_base: 0,
            total: total_bytes,
            log_pct: -1,
        }));
        let log_dl = Arc::clone(&log);
        let progress_cb: ProgressFn = {
            let dl_state = Arc::clone(&dl_state);
            let steps = steps.clone();
            Arc::new(move |ev: &ProgressEvent| {
                if let ProgressEvent::Progress {
                    done, total, pct, ..
                } = ev
                {
                    let (Some(total), Some(pct)) = (total, pct) else {
                        return;
                    };
                    if *total == 0 {
                        return;
                    }
                    let (done, total, pct, should_log) = {
                        let mut st = dl_state.lock().unwrap_or_else(|e| e.into_inner());
                        let (d, t, p) = if st.total > 0 {
                            let d = st.done_base.saturating_add(*done).min(st.total);
                            (d, st.total, (d as f64 / st.total as f64).min(1.0))
                        } else {
                            (*done, *total, *pct)
                        };
                        let cur = (p * 100.0) as i64;
                        let should_log = cur > st.log_pct;
                        if should_log {
                            st.log_pct = cur;
                        }
                        (d, t, p, should_log)
                    };
                    if should_log {
                        let cur = (pct * 100.0) as i64;
                        log_dl(&format!(
                            "  下载中 {cur}%（{}/{} MB）",
                            done / (1024 * 1024),
                            total / (1024 * 1024)
                        ));
                    }
                    steps.push(dl_step, pct);
                }
            })
        };

        steps.push(dl_step, 0.0);
        let download_log: LogFn = {
            let base = Arc::clone(&log);
            let dbg_dl = dbg.clone();
            Arc::new(move |m: &str| {
                if m.contains("失败") || m.contains("重试") {
                    if let Some(d) = &dbg_dl {
                        d(m);
                    }
                } else {
                    base(m);
                }
            })
        };
        let cancel_ref = stop.as_deref().map(|s| s as &dyn CancelFlag);
        let mut pending = items;
        let mut ranked_sources: Option<Vec<String>> = None;
        let mut last: Option<DownloadResult> = None;
        let mut pass = |batch: &[Value]| -> Result<DownloadResult, FallbackErr> {
            for e in batch {
                if let Some(name) = e["filename"].as_str() {
                    clean_invalid_zip(&dl_dir.join(name));
                }
            }
            dl.download_urls(
                batch,
                &dl_dir,
                Some(Arc::clone(&download_log)),
                Some(Arc::clone(&progress_cb)),
                cancel_ref,
                proxy.is_empty(),
            )
            .map_err(|e| FallbackErr::Failed(e.to_string()))
        };
        let mut probe = |target: &str| -> Result<Vec<String>, FallbackErr> {
            match rank_sources(target, cancel_ref, dbg.as_ref()) {
                Ok(v) => Ok(v),
                Err(e) if is_cancelled_err(&e) => Err(FallbackErr::Cancelled),
                Err(_) => Ok(Vec::new()),
            }
        };
        let dbg_arg = dbg.as_ref();
        let ok = match run_sources(
            &proxy,
            &mut pending,
            &mut ranked_sources,
            &mut last,
            &dl_state,
            &log,
            dbg_arg,
            &mut pass,
            &mut probe,
        ) {
            Ok(v) => v,
            Err(FallbackErr::Cancelled) => return cancelled_result(CANCELLED_ERR, &log),
            Err(FallbackErr::Failed(e)) => {
                return json!({"ok": false, "error": format!("安装失败: {e}")});
            }
        };
        if !ok && channel == "stable" && !pending.is_empty() {
            log("稳定版内置地址下载失败，正在查询构建列表确认资产地址…");
            match fetch_stable_build_from_api(&key, cancel_ref, &proxy) {
                Err(e) if is_cancelled_err(&e) => {
                    return cancelled_result(CANCELLED_ERR, &log);
                }
                Err(e) => log(&format!("获取稳定版构建列表失败: {e}")),
                Ok(Some(fb)) => {
                    let fallback_for = |label: &str| -> (String, u64) {
                        if label == "预编译" {
                            (
                                fb.get("precompiled_url")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                                fb.get("precompiled_size")
                                    .and_then(Value::as_u64)
                                    .unwrap_or(0),
                            )
                        } else {
                            (
                                fb.get("cudart_url")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                                fb.get("cudart_size").and_then(Value::as_u64).unwrap_or(0),
                            )
                        }
                    };
                    let all_urls = pending
                        .iter()
                        .all(|e| !fallback_for(e["label"].as_str().unwrap_or("")).0.is_empty());
                    if all_urls {
                        let changed: Vec<usize> = pending
                            .iter()
                            .enumerate()
                            .filter_map(|(i, e)| {
                                let (url, size) = fallback_for(e["label"].as_str().unwrap_or(""));
                                if url != e["url"].as_str().unwrap_or("")
                                    || size != e["size"].as_u64().unwrap_or(0)
                                {
                                    Some(i)
                                } else {
                                    None
                                }
                            })
                            .collect();
                        if !changed.is_empty() {
                            log(&format!(
                                "稳定版内置地址失效，改用构建列表中的 {STABLE_BUILD_TAG} 资产重试…"
                            ));
                            for &i in &changed {
                                if let Some(name) = pending[i]["filename"].as_str() {
                                    let p = dl_dir.join(name);
                                    let _ = std::fs::remove_file(&p);
                                    hammy_infra::downloader::delete_chunk_temp(&p);
                                }
                            }
                            for e in pending.iter_mut() {
                                let (url, size) = fallback_for(e["label"].as_str().unwrap_or(""));
                                e["url"] = json!(url);
                                e["size"] = json!(size);
                            }
                            {
                                let mut st = dl_state.lock().unwrap_or_else(|e| e.into_inner());
                                st.total = st.done_base
                                    + pending
                                        .iter()
                                        .map(|e| e["size"].as_u64().unwrap_or(0))
                                        .sum::<u64>();
                                st.log_pct = -1;
                            }
                            ranked_sources = None;
                            if let Err(e) = run_sources(
                                &proxy,
                                &mut pending,
                                &mut ranked_sources,
                                &mut last,
                                &dl_state,
                                &log,
                                dbg_arg,
                                &mut pass,
                                &mut probe,
                            ) {
                                return match e {
                                    FallbackErr::Cancelled => cancelled_result(CANCELLED_ERR, &log),
                                    FallbackErr::Failed(e) => {
                                        json!({"ok": false, "error": format!("安装失败: {e}")})
                                    }
                                };
                            }
                        }
                    }
                }
                Ok(None) => {}
            }
        }
        let r = last.unwrap_or(DownloadResult {
            ok: false,
            downloaded: 0,
            failed: Vec::new(),
            cancelled: false,
            dir: None,
            error: Some("没有可用下载源".to_string()),
        });
        if !r.ok {
            let errs: Vec<String> = r.failed.iter().map(|f| f.error.clone()).collect::<Vec<_>>();
            // Python dict.fromkeys 去重保序
            let mut seen: Vec<String> = Vec::new();
            for e in errs {
                if !seen.contains(&e) {
                    seen.push(e);
                }
            }
            log_network_fallback(&log, &tag);
            if !proxy.is_empty() {
                log(&format!(
                    "提示：当前加速代理站 {proxy} 可能已失效或暂时不稳定。"
                ));
                log("可用浏览器/搜索引擎搜索「GitHub 加速代理」查找最新可用地址，");
                log("回到安装弹窗的「加速代理地址」中换一个再试；也可改用「自动选择下载源」或「手动安装」。");
            } else {
                log("GitHub 直连与内置加速源均下载失败：请稍后再试，或在安装弹窗手动填写加速代理地址。");
            }
            // Python 对位：errs join 后 or r.error or '未知错误'
            let errs = seen.join("；");
            let errs = if errs.is_empty() {
                r.error.clone().unwrap_or_else(|| "未知错误".to_string())
            } else {
                errs
            };
            return json!({
                "ok": false,
                "error": format!("下载失败: {errs}")
            });
        }

        if let Err(e) = check_cancel(&stop) {
            return cancelled_result(&e, &log);
        }
        steps.push(extract_step, 0.0);
        if let Err(e) = extract_zip(&pre_zip, &out_dir) {
            return json!({"ok": false, "error": format!("安装失败: {e}")});
        }
        if build
            .get("cudart_url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .is_empty()
        {
            log("该版本无独立 cudart 包，跳过");
        } else {
            if let Err(e) = check_cancel(&stop) {
                return cancelled_result(&e, &log);
            }
            if let Err(e) = extract_zip(&cu_zip, &out_dir) {
                return json!({"ok": false, "error": format!("安装失败: {e}")});
            }
        }

        if !normalize_layout(&out_dir) {
            return json!({"ok": false, "error": "解压后未找到 llama-server.exe，目录结构可能异常"});
        }
        if !build_ver.is_empty() {
            if let Err(e) = std::fs::write(out_dir.join(".version"), &build_ver) {
                return json!({"ok": false, "error": format!("安装失败: {e}")});
            }
        }
        let backup_dir = parent_dir.join(".llama_old");
        if backup_dir.exists() {
            let _ = hammy_engine::utils::force_rmtree(&backup_dir);
        }
        let had_old = dir.exists();
        if had_old {
            if let Err(e) = std::fs::rename(&dir, &backup_dir) {
                return json!({"ok": false, "error": format!("安装失败: {e}")});
            }
        }
        if let Err(e) = std::fs::rename(&out_dir, &dir) {
            if had_old && backup_dir.exists() {
                let _ = std::fs::rename(&backup_dir, &dir);
            }
            return json!({"ok": false, "error": format!("安装失败: {e}")});
        }
        if had_old && backup_dir.exists() {
            let _ = hammy_engine::utils::force_rmtree(&backup_dir);
        }
        let models_dir = get_models_dir();
        // Python：models_dir.mkdir 在 try 内，失败报「安装失败」
        if let Err(e) = std::fs::create_dir_all(&models_dir) {
            return json!({"ok": false, "error": format!("安装失败: {e}")});
        }
        log(&format!(
            "[完成] 安装完成：llama.cpp（{tag}）已就绪，请进入本地推理页面下载模型或将模型放入 {}",
            py_path_str(&models_dir)
        ));
        if let Err(e) = auto_enable() {
            return json!({"ok": false, "error": format!("写入配置失败: {e}")});
        }
        json!({
            "ok": true,
            "message": format!("llama.cpp（{tag}）安装完成"),
            "dir": py_path_str(&dir),
            "models_dir": py_path_str(&models_dir),
        })
    })();

    if staging_dir.exists() {
        let _ = hammy_engine::utils::force_rmtree(&staging_dir);
    }
    result
}

fn cancelled_result(_e: &str, log: &LogFn) -> Value {
    log("安装已取消。");
    cancelled_value()
}

/// Python（A）分支：release 获取阶段的取消不写「安装已取消。」日志。
fn cancelled_value() -> Value {
    json!({"ok": false, "cancelled": true, "error": "安装已取消"})
}

/// zip 解压（Python `zipfile.ZipFile.extractall` 对位）。
fn extract_zip(zip_path: &Path, dest: &Path) -> Result<(), String> {
    let f = std::fs::File::open(zip_path).map_err(|e| e.to_string())?;
    let mut z = zip::ZipArchive::new(f).map_err(|e| e.to_string())?;
    z.extract(dest).map_err(|e| e.to_string())
}

/// 卸载：先停止运行中的服务，再删除 llama.cpp 目录；删除失败如实返回。
pub fn remove(log: Option<LogFn>) -> Value {
    let log = log.unwrap_or_else(default_log);
    // Python：stop(log_fn=log_fn)（返回值忽略）
    let _ = stop(Some(Arc::clone(&log)), 5.0);

    let dir = llama_dir();
    if dir.is_dir() {
        let mut last_err: Option<String> = None;
        for _ in 0..3 {
            match hammy_engine::utils::force_rmtree(&dir) {
                Ok(()) => {
                    last_err = None;
                    break;
                }
                Err(e) => {
                    last_err = Some(e.to_string());
                    std::thread::sleep(Duration::from_millis(500));
                }
            }
        }
        if let Some(e) = last_err {
            let leftover: Vec<String> = walkdir_all(&dir)
                .iter()
                .filter(|p| p.is_file())
                .map(|p| p.to_string_lossy().to_string())
                .collect();
            let detail = if leftover.is_empty() {
                String::new()
            } else {
                format!(
                    "（{} 个文件可能被占用: {}{}）",
                    leftover.len(),
                    leftover[0],
                    if leftover.len() > 1 { "…" } else { "" }
                )
            };
            return json!({"ok": false, "error": format!("删除失败: {e}{detail}")});
        }
    }
    if dir.is_dir() {
        return json!({"ok": false, "error": "目录仍然存在，可能文件被占用，无法卸载"});
    }
    log("已卸载 llama.cpp。");
    if let Err(e) = config_store::update_llama_config(|c| {
        if let Some(obj) = c.as_object_mut() {
            obj.insert("enabled".to_string(), json!(false));
            obj.insert("integrate".to_string(), json!(false));
        }
        crate::services::workspace_store::Mutate::Modified
    }) {
        log(&format!("关闭 llama 开关时出错: {e}"));
    }
    json!({"ok": true, "message": "已卸载 llama.cpp"})
}

// ═══ 启动 / 停止 ═════════════════════════════════════════════════════

/// 从 GGUF 头部读模型层数；读取失败返回 0。
fn model_layers(model_path: &Path) -> i64 {
    let meta = hammy_infra::gguf::read_gguf_meta(model_path);
    hammy_infra::gguf::extract_model_info(&meta).layers
}

/// 连接 host:port：遍历全部解析地址，IPv4 优先（Python AF_INET 口径）。
fn connect_first(host: &str, port: u16, timeout: Duration) -> Option<TcpStream> {
    use std::net::ToSocketAddrs;
    let mut addrs: Vec<_> = (host, port).to_socket_addrs().ok()?.collect();
    addrs.sort_by_key(|a| !a.is_ipv4());
    addrs
        .iter()
        .find_map(|a| TcpStream::connect_timeout(a, timeout).ok())
}

/// 端口占用预检：connect 成功 = 已有监听者；异常情况视为无法判定。
pub fn port_in_use(host: &str, port: i64) -> bool {
    connect_first(host, port as u16, Duration::from_millis(500)).is_some()
}

/// 宽松转 int；失败返回 default（Python `_to_int`）。
pub fn py_int(v: Option<&Value>, default: i64) -> i64 {
    v.map_or(default, |v| safe_int(v, default))
}

/// Python `bool(v)` 真值判断对位（用于 integrate/enabled/auto_run 等开关值）。
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Null => false,
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// 构造 llama-server argv（Python `_build_args` 逐分支对位）。
pub fn build_args(model_path: &Path, p: &Value, layers: i64, nextn: i64) -> Vec<String> {
    let num = |key: &str, default: i64| py_int(p.get(key), default);
    // Python 对位 str(p.get(key, default) or "")：键缺失 → default，falsy → 空串
    let get_s = |key: &str, default: &str| -> String {
        match p.get(key) {
            None => default.to_string(),
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) => String::new(),
            Some(Value::Bool(b)) => {
                if *b {
                    "True".to_string()
                } else {
                    String::new()
                }
            }
            Some(Value::Number(n)) => {
                if n.as_f64() == Some(0.0) {
                    String::new()
                } else {
                    n.to_string()
                }
            }
            Some(Value::Array(a)) if a.is_empty() => String::new(),
            Some(Value::Object(o)) if o.is_empty() => String::new(),
            Some(other) => serde_json::to_string(other).unwrap_or_default(),
        }
    };

    // 满层传 all：llama.cpp 卸载单位含输出层，传具体层数会留下块 0
    let ngl_raw = match p.get("ngl") {
        None | Some(Value::Null) => defaults()["ngl"].clone(),
        Some(Value::String(s)) if s.is_empty() => defaults()["ngl"].clone(),
        Some(v) => v.clone(),
    };
    let ngl_raw = value_to_string(&ngl_raw).trim().to_lowercase();
    let ngl_arg = if ngl_raw == "all" {
        "all".to_string()
    } else {
        let ngl = py_int(p.get("ngl"), 0);
        if layers > 0 && ngl >= layers {
            "all".to_string()
        } else {
            ngl.to_string()
        }
    };

    let mut args: Vec<String> = vec![
        "-m".into(),
        py_path_str(model_path),
        "--host".into(),
        p.get("host")
            .and_then(Value::as_str)
            .unwrap_or("127.0.0.1")
            .to_string(),
        "--port".into(),
        num("port", 8080).to_string(),
        "-t".into(),
        num("threads", -1).to_string(),
        "-tb".into(),
        num("threads_batch", -1).to_string(),
        "-ngl".into(),
        ngl_arg,
        "-c".into(),
        num("ctx", 32768).to_string(),
        "-b".into(),
        num("batch", 4096).to_string(),
        "-ub".into(),
        num("ubatch", 512).to_string(),
        "-n".into(),
        num("npredict", -1).to_string(),
        "-np".into(),
        num("parallel", 4).to_string(),
        "--timeout".into(),
        num("timeout", 1200).to_string(),
    ];
    // 缓存预设：统一 KV / 连续批处理提速 / 关闭统一 KV
    let kv_preset = get_s("kv_preset", "kv_unified").trim().to_string();
    match kv_preset.as_str() {
        "kv_unified" => args.push("--kv-unified".into()),
        "disable_reuse" => args.extend([
            "--kv-unified".into(),
            "--cache-ram".into(),
            "0".into(),
            "--ctx-checkpoints".into(),
            "0".into(),
        ]),
        "no_kv_unified" => args.push("--no-kv-unified".into()),
        _ => {}
    }
    // MoE：前 N 个专家层权重留在 CPU（0 = 不启用）
    let n_cpu_moe = num("n_cpu_moe", 0);
    if n_cpu_moe > 0 {
        args.extend(["--n-cpu-moe".into(), n_cpu_moe.to_string()]);
    }
    // MoE 专家显存缓存（配合专家留 CPU）：0 = 不传参
    let moe_cache = num("moe_cache_mib", 0);
    if moe_cache > 0 {
        args.extend(["--moe-cache-mib".into(), moe_cache.to_string()]);
    }
    // 加载模式；空 = 自动（不传参）；非法值忽略
    let lm = get_s("load_mode", "none").trim().to_lowercase();
    if matches!(
        lm.as_str(),
        "mmap" | "mmap+mlock" | "none" | "mlock" | "dio"
    ) {
        args.extend(["--load-mode".into(), lm]);
    }
    // 视觉 token 预算：空 = 自动；仅接受纯数字
    let imin = get_s("image_min_tokens", "").trim().to_string();
    if !imin.is_empty() && imin.chars().all(|c| c.is_ascii_digit()) {
        args.extend(["--image-min-tokens".into(), imin]);
    }
    let imax = get_s("image_max_tokens", "").trim().to_string();
    if !imax.is_empty() && imax.chars().all(|c| c.is_ascii_digit()) {
        args.extend(["--image-max-tokens".into(), imax]);
    }
    // 推理控制：off 默认关闭思考；auto/on 显式开关；档位走 --reasoning-effort
    let mode = get_s("reasoning_mode", "off").trim().to_lowercase();
    match mode.as_str() {
        "auto" => args.extend(["--reasoning".into(), "auto".into()]),
        "on" => args.extend(["--reasoning".into(), "on".into()]),
        "minimal" | "low" | "medium" | "high" | "xhigh" | "max" => {
            args.extend(["--reasoning-effort".into(), mode])
        }
        _ => args.extend([
            "--reasoning".into(),
            "off".into(),
            "--reasoning-budget".into(),
            "0".into(),
        ]),
    }
    // KV 缓存量化；空 = 不传参
    let kv = get_s("kv_quant", "").trim().to_lowercase();
    if !kv.is_empty() {
        args.extend([
            "--cache-type-k".into(),
            kv.clone(),
            "--cache-type-v".into(),
            kv,
        ]);
    }
    // mmproj：显式指定时传参，auto 检测在 launch 中处理
    let mmproj = p.get("mmproj").and_then(Value::as_str).unwrap_or("");
    if !mmproj.is_empty() {
        args.extend(["--mmproj".into(), mmproj.to_string()]);
        if p.get("no_mmproj_offload").map(py_truthy).unwrap_or(false) {
            args.push("--no-mmproj-offload".into());
        }
    }
    // MTP 投机解码：模型含内嵌 NextN 层或有 mtp 草稿模型时才启用
    let spec = get_s("spec_draft_n", "").trim().to_string();
    if matches!(spec.as_str(), "1" | "2" | "3" | "4" | "5") {
        let draft = find_draft_model(model_path);
        if nextn > 0 || draft.is_some() {
            args.extend([
                "--spec-type".into(),
                "draft-mtp".into(),
                "--spec-draft-n-max".into(),
                spec,
            ]);
            if let Some(draft) = draft {
                args.extend(["--model-draft".into(), py_path_str(&draft)]);
            }
        }
    }
    if let Some(Value::Array(list)) = p.get("extra_args") {
        for e in list {
            if let Value::Array(inner) = e {
                for x in inner {
                    let s = value_to_string(x).trim().to_string();
                    if !s.is_empty() {
                        args.push(s);
                    }
                }
            }
        }
    }
    // 别名 -a：空 = 不传
    let alias = get_s("alias", "").trim().to_string();
    if !alias.is_empty() {
        args.extend(["-a".into(), alias]);
    }
    args
}

/// Python str(v) 的宽松对位（argv 元素；字符串原样、其余 JSON 序列化）。
fn value_to_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

// ═══ 输出读取线程 / 健康检查 ═════════════════════════════════════════

/// llama-server 输出尾部缓冲上限（供启动失败提示引用）
const OUT_TAIL_MAX: usize = 30;

type OutTail = Arc<Mutex<Vec<String>>>;

/// 读取子进程输出行：尾部缓冲 + 专用日志回调；最后一个管道 EOF 后统一收尾（wait + 状态清理 + 退注册）。
fn reader_thread(
    proc: Arc<LlamaProc>,
    mut pipe: impl BufRead + Send + 'static,
    log: LogFn,
    out_tail: Option<OutTail>,
    remaining_pipes: Arc<std::sync::atomic::AtomicUsize>,
) {
    loop {
        let mut buf = Vec::new();
        match pipe.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let line = String::from_utf8_lossy(&buf);
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if let Some(tail) = &out_tail {
            let mut t = tail.lock().unwrap_or_else(|e| e.into_inner());
            t.push(s.to_string());
            let excess = t.len().saturating_sub(OUT_TAIL_MAX);
            t.drain(..excess);
        }
        log(s);
    }
    if remaining_pipes.fetch_sub(1, AtomicOrdering::AcqRel) != 1 {
        return;
    }
    // 对位 proc.wait(timeout=5)：僵死进程不无限持 child 锁（stop 也要取这把锁）
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let done = proc
            .child
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .try_wait()
            .ok()
            .flatten();
        if done.is_some() || Instant::now() > deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let mut st = runtime().lock().unwrap_or_else(|e| e.into_inner());
    if st
        .proc
        .as_ref()
        .map(|p| Arc::ptr_eq(p, &proc))
        .unwrap_or(false)
    {
        st.running = false;
        st.starting = false;
        st.proc = None;
        drop(st);
        notify_state_change();
    }
    proc.unregister();
}

/// 启动失败提示引用的 llama-server 输出尾部摘要。
fn tail_snippet(out_tail: &OutTail) -> String {
    let t = out_tail.lock().unwrap_or_else(|e| e.into_inner());
    let tail: Vec<String> = t
        .iter()
        .rev()
        .take(3)
        .rev()
        .map(|ln| ln.chars().take(150).collect())
        .collect();
    tail.join("；")
}

/// 终止子进程（Python `_terminate_process` Windows 语义对位：kill→wait→再 kill→wait 两段宽限）。
fn terminate_process(proc: &LlamaProc, wait: f64) -> Result<(), String> {
    let mut child = proc.child.lock().unwrap_or_else(|e| e.into_inner());
    if child.try_wait().map(|s| s.is_some()).unwrap_or(false) {
        return Ok(());
    }
    for _ in 0..2 {
        let _ = child.kill();
        let deadline = Instant::now() + Duration::from_secs_f64(wait);
        loop {
            match child.try_wait() {
                Ok(Some(_)) => return Ok(()),
                Ok(None) => {
                    if Instant::now() >= deadline {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(e) => return Err(e.to_string()),
            }
        }
    }
    Err("进程在强制终止后仍未退出".to_string())
}

/// 轮询 /health 确认 llama-server 就绪；进程退出立即返回 false。
fn wait_for_health(
    host: &str,
    port: i64,
    timeout: f64,
    log: &LogFn,
    proc: &Arc<LlamaProc>,
) -> bool {
    let deadline = Instant::now() + Duration::from_secs_f64(timeout);
    while Instant::now() < deadline {
        if proc.exited() {
            log("进程在启动过程中异常退出。");
            return false;
        }
        if health_ok(host, port) {
            return true;
        }
        std::thread::sleep(Duration::from_secs(1));
    }
    false
}

fn health_ok(host: &str, port: i64) -> bool {
    let Some(mut s) = connect_first(host, port as u16, Duration::from_secs(2)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    let req =
        format!("GET /health HTTP/1.0\r\nHost: {host}\r\nUser-Agent: video-rename-gui\r\n\r\n");
    use std::io::Write;
    if s.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = String::new();
    use std::io::Read;
    if s.read_to_string(&mut buf).is_err() {
        return false;
    }
    // 状态行 "HTTP/1.x 200 ..."
    buf.split_whitespace().nth(1) == Some("200")
}

// ═══ launch / stop / pause ═══════════════════════════════════════════

/// 启动 llama-server。model_path 为空时自动从 models/ 选取（仅一个则用）。
pub fn launch(
    model_path: &str,
    params: &Value,
    log: Option<LogFn>,
    server_log: Option<LogFn>,
) -> Value {
    let log = log.unwrap_or_else(default_log);
    let server_log = server_log.unwrap_or_else(|| Arc::clone(&log));

    let dir = llama_dir();
    let exe = dir.join(EXE_NAME);
    if !exe.is_file() {
        return json!({"ok": false, "error": "llama-server.exe 未找到，请先安装 llama.cpp"});
    }

    let launch_guard = launch_lock().lock().unwrap_or_else(|e| e.into_inner());

    // 残留进程回收：上次启动失败卡死的句柄（terminate_process 在锁外执行，避免阻塞 get_status）
    {
        let prev_orphaned = {
            let st = runtime().lock().unwrap_or_else(|e| e.into_inner());
            match st.proc.clone() {
                Some(prev) if prev.alive() => {
                    if st.running || st.starting {
                        let pid = prev.pid();
                        drop(st);
                        return json!({
                            "ok": false,
                            "error": format!("llama-server 已在运行（PID {}），请先停止再启动", pid.unwrap_or(0))
                        });
                    }
                    Some(prev)
                }
                _ => None,
            }
        };
        if let Some(prev) = prev_orphaned {
            log("发现上次启动失败残留的进程，正在回收…");
            if terminate_process(&prev, 3.0).is_err() {
                let pid = prev.pid();
                return json!({
                    "ok": false,
                    "error": format!("残留进程（PID {}）停止失败，请重试", pid.unwrap_or(0))
                });
            }
            prev.unregister();
            let mut st = runtime().lock().unwrap_or_else(|e| e.into_inner());
            if st
                .proc
                .as_ref()
                .map(|p| Arc::ptr_eq(p, &prev))
                .unwrap_or(false)
            {
                st.proc = None;
            }
        }
    }

    // 模型选择：空 = 自动（仅一个则用，多个则报错）
    let mut chosen = model_path.to_string();
    if chosen.is_empty() {
        let models = scan_models(None, true);
        if models.is_empty() {
            return json!({"ok": false, "error": "models/ 中未找到 .gguf 模型，请先在本地推理界面下载或手动放入模型文件"});
        }
        if models.len() == 1 {
            chosen = models[0].path.clone();
        } else {
            return json!({"ok": false, "error": "检测到多个模型，请先在参数面板选择具体模型"});
        }
    }
    let mut mp = PathBuf::from(&chosen);
    if !mp.is_file() {
        return json!({"ok": false, "error": format!("模型文件不存在: {chosen}")});
    }
    // Python 侧统一用 str(mp)（分隔符归一为 `\`）做 scan 查找、argv 与状态记录
    let mut mp_str = py_path_str(&mp);
    // 统一使用扫描条目的规范路径，避免配置查找/记录因大小写或分隔符 miss
    let entry = scan_models(None, false)
        .into_iter()
        .find(|m| same_path(&m.path, &mp_str));
    if let Some(m) = &entry {
        if !m.path.is_empty() && Path::new(&m.path).is_file() {
            mp = PathBuf::from(&m.path);
            mp_str = m.path.clone();
        }
    }

    // 参数合并：DEFAULTS + 非 None 的提交值
    let mut merged = defaults();
    if let (Some(dst), Some(src)) = (merged.as_object_mut(), params.as_object()) {
        for (k, v) in src {
            if !v.is_null() {
                dst.insert(k.clone(), v.clone());
            }
        }
    }

    // mmproj：显式指定即加载；未指定时按 mmproj_auto（Python truthy 判断）自动检测
    let mmproj_empty = merged.get("mmproj").map(|v| !py_truthy(v)).unwrap_or(true);
    let mmproj_auto = merged.get("mmproj_auto").map(py_truthy).unwrap_or(true);
    if mmproj_empty && mmproj_auto {
        let root = get_models_dir();
        let auto = hammy_infra::gguf::pick_mmproj(
            &mp_str,
            &hammy_infra::gguf::scan_mmprojs_in(&mp, Some(&root)),
        );
        if !auto.is_empty() {
            merged["mmproj"] = json!(auto);
        }
    }

    // ngl 满层 / ctx 截断 / nextn 需要扫描信息：优先缓存，未命中再读 GGUF 头
    let layers = entry
        .as_ref()
        .map(|m| m.layers)
        .filter(|l| *l > 0)
        .unwrap_or_else(|| model_layers(&mp));
    let nextn = entry.as_ref().map(|m| m.nextn).unwrap_or(0);
    if let Some(m) = &entry {
        if m.ctx > 0 {
            let ctx = py_int(merged.get("ctx"), py_int(defaults().get("ctx"), 0));
            merged["ctx"] = json!(ctx.min(m.ctx));
        }
    }
    let args = build_args(&mp, &merged, layers, nextn);
    // Python: cmd = [str(exe)] + args
    let mut cmd: Vec<String> = vec![py_path_str(&exe)];
    cmd.extend(args);

    // 端口占用预检：被占立即报错
    let chk_port = py_int(merged.get("port"), 8080);
    if !(0 < chk_port && chk_port < 65536) {
        return json!({"ok": false, "error": format!("端口 {chk_port} 无效，请填写 1-65535 之间的端口")});
    }
    let host = merged
        .get("host")
        .and_then(Value::as_str)
        .unwrap_or("127.0.0.1")
        .to_string();
    if port_in_use(&local_host(&host), chk_port) {
        {
            let mut st = runtime().lock().unwrap_or_else(|e| e.into_inner());
            st.port_conflict = Some(chk_port);
        }
        notify_state_change();
        return json!({
            "ok": false,
            "error": format!("端口 {chk_port} 已被占用，请更换端口或停止占用它的进程")
        });
    }
    {
        let mut st = runtime().lock().unwrap_or_else(|e| e.into_inner());
        st.port_conflict = None;
    }

    // 拉起进程
    let mut command = Command::new(&cmd[0]);
    command
        .args(&cmd[1..])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .current_dir(&dir);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let child = match command.spawn() {
        Ok(c) => c,
        Err(e) => {
            {
                let mut st = runtime().lock().unwrap_or_else(|e| e.into_inner());
                st.starting = false;
                st.launch_failed = Some(format!("启动失败: {e}"));
            }
            notify_state_change();
            return json!({"ok": false, "error": format!("启动失败: {e}")});
        }
    };
    let proc = Arc::new(LlamaProc {
        child: Arc::new(Mutex::new(child)),
        key: Mutex::new(None),
    });
    // 管道经锁取出（Child 有 Drop，不能部分移出后再整体移动）
    let (stdout, stderr) = {
        let mut c = proc.child.lock().unwrap_or_else(|e| e.into_inner());
        (c.stdout.take(), c.stderr.take())
    };
    proc.register();
    {
        let mut st = runtime().lock().unwrap_or_else(|e| e.into_inner());
        st.running = true;
        st.starting = true; // 健康检查通过前保持「正在启动」
        st.launch_failed = None;
        st.pid = proc.pid();
        st.port = Some(chk_port);
        st.model = Some(mp_str.clone());
        st.proc = Some(Arc::clone(&proc));
    }
    notify_state_change();
    // Python 对位：launch 锁在状态落账后即释放，90s 健康检查在锁外
    drop(launch_guard);

    log(&format!("正在加载模型: {}…", file_name_of(&mp)));
    let out_tail: OutTail = Arc::new(Mutex::new(Vec::new()));
    let pipe_count = usize::from(stdout.is_some()) + usize::from(stderr.is_some());
    let remaining_pipes = Arc::new(std::sync::atomic::AtomicUsize::new(pipe_count));
    if let Some(p) = stdout {
        let r = BufReader::new(p);
        let proc2 = Arc::clone(&proc);
        let log2 = Arc::clone(&server_log);
        let tail2 = Some(Arc::clone(&out_tail));
        let rem2 = Arc::clone(&remaining_pipes);
        std::thread::spawn(move || reader_thread(proc2, r, log2, tail2, rem2));
    }
    if let Some(p) = stderr {
        let r = BufReader::new(p);
        let proc2 = Arc::clone(&proc);
        let log2 = Arc::clone(&server_log);
        let tail2 = Some(Arc::clone(&out_tail));
        let rem2 = Arc::clone(&remaining_pipes);
        std::thread::spawn(move || reader_thread(proc2, r, log2, tail2, rem2));
    }

    // 健康检查（90s，超时自动回收）
    if !wait_for_health(&local_host(&host), chk_port, 90.0, &log, &proc) {
        let alive = proc.alive();
        if alive {
            log("健康检查超时，正在停止未就绪的 llama-server…");
            let fail_head = "服务启动后未在 90 秒内就绪（模型加载可能过慢或显存不足）";
            if let Err(e) = terminate_process(&proc, 5.0) {
                if proc.alive() {
                    let fail_msg = format!(
                        "{fail_head}，自动停止失败（PID {}）：{e}",
                        proc.pid().unwrap_or(0)
                    );
                    {
                        let mut st = runtime().lock().unwrap_or_else(|e| e.into_inner());
                        if st
                            .proc
                            .as_ref()
                            .map(|p| Arc::ptr_eq(p, &proc))
                            .unwrap_or(false)
                        {
                            st.running = false;
                            st.starting = false;
                            st.launch_failed = Some(fail_msg.clone());
                        }
                    }
                    notify_state_change();
                    return json!({"ok": false, "error": fail_msg});
                }
            }
            proc.unregister();
            let mut fail_msg = format!("{fail_head}，已自动停止该进程");
            let tail = tail_snippet(&out_tail);
            if !tail.is_empty() {
                fail_msg += &format!("，最后输出：{tail}");
            }
            {
                let mut st = runtime().lock().unwrap_or_else(|e| e.into_inner());
                // 仅当自己仍是当前进程时才清状态/句柄
                if st
                    .proc
                    .as_ref()
                    .map(|p| Arc::ptr_eq(p, &proc))
                    .unwrap_or(false)
                {
                    st.running = false;
                    st.starting = false;
                    st.launch_failed = Some(fail_msg.clone());
                    st.proc = None;
                }
            }
            notify_state_change();
            return json!({"ok": false, "error": fail_msg});
        }
        // 启动窗口内退出：reader 线程可能已清理，兜底补记失败原因
        let mut manual_stop = false;
        let mut fail_msg = "llama-server 进程已退出".to_string();
        let tail = tail_snippet(&out_tail);
        if !tail.is_empty() {
            fail_msg += &format!("，最后输出：{tail}");
        } else {
            fail_msg += "，请查看日志";
        }
        {
            let mut st = runtime().lock().unwrap_or_else(|e| e.into_inner());
            if st
                .proc
                .as_ref()
                .map(|p| Arc::ptr_eq(p, &proc))
                .unwrap_or(false)
            {
                st.running = false;
                st.starting = false;
                st.launch_failed = Some(fail_msg.clone());
            } else {
                manual_stop = true; // stop() 已接管
            }
        }
        notify_state_change();
        if manual_stop {
            return json!({"ok": false, "cancelled": true, "error": "启动已手动停止"});
        }
        return json!({"ok": false, "error": fail_msg});
    }
    let still_current = {
        let mut st = runtime().lock().unwrap_or_else(|e| e.into_inner());
        if st
            .proc
            .as_ref()
            .map(|p| Arc::ptr_eq(p, &proc))
            .unwrap_or(false)
        {
            st.starting = false;
            true
        } else {
            false
        }
    };
    if !still_current {
        return json!({"ok": false, "cancelled": true, "error": "启动已手动停止"});
    }
    log("模型加载完成，服务已就绪。");
    notify_state_change();
    json!({
        "ok": true,
        "pid": proc.pid(),
        "port": chk_port,
        "model": mp_str,
    })
}

/// 清空运行状态与进程句柄（stop 收尾共用）。
fn reset_run_state() {
    let mut st = runtime().lock().unwrap_or_else(|e| e.into_inner());
    st.running = false;
    st.starting = false;
    st.launch_failed = None;
    st.port_conflict = None;
    st.proc = None;
}

/// 停止运行中的 llama-server（grace 秒内未退出则强杀）。
pub fn stop(log: Option<LogFn>, grace: f64) -> Value {
    let log = log.unwrap_or_else(default_log);
    let proc = runtime()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .proc
        .clone();
    let Some(proc) = proc else {
        reset_run_state();
        notify_state_change();
        return json!({"ok": true, "message": "没有运行中的服务"});
    };
    if proc.exited() {
        // Python：此分支不做 unregister（reader 线程收尾时清理注册）
        reset_run_state();
        notify_state_change();
        return json!({"ok": true, "message": "没有运行中的服务"});
    }
    if let Err(e) = terminate_process(&proc, grace) {
        if proc.alive() {
            return json!({"ok": false, "error": format!("停止失败: {e}")});
        }
    }
    proc.unregister();
    reset_run_state();
    notify_state_change();
    log("本地推理服务已停止。");
    json!({"ok": true, "message": "已停止本地推理服务"})
}

/// 让出显存：高显存任务（Tagger/语音转录推理）开始前停止 llama-server。
pub fn pause_for_task(log: Option<LogFn>) -> Value {
    let log = log.unwrap_or_else(default_log);
    let running = {
        let st = runtime().lock().unwrap_or_else(|e| e.into_inner());
        st.proc.as_ref().map(|p| p.alive()).unwrap_or(false)
    };
    if !running {
        return json!({"ok": true, "was_running": false});
    }
    log("检测到本地推理服务在运行，为高显存任务让出显存，正在停止…");
    let r = stop(Some(Arc::clone(&log)), 5.0);
    if r.get("ok").and_then(Value::as_bool) != Some(true) {
        return json!({
            "ok": false,
            "was_running": true,
            "error": r.get("error").cloned().unwrap_or(Value::Null)
        });
    }
    json!({"ok": true, "was_running": true})
}

fn file_name_of(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| p.to_string_lossy().to_string())
}

// ═══ 测试 ════════════════════════════════════════════════════════════

// ═══ 命令编排层（Python `api_mixins/experimental.py` llama 段对位） ════

/// Python `_push_log` 对位：GUI 日志（appendLog [msg, level]）。
pub fn push_log(msg: &str, level: &str) {
    push_event("appendLog", &[json!(msg), json!(level)]);
}

/// Python `_push_llama_log` 对位：llama 专用日志视图。
pub fn push_llama_log(msg: &str) {
    push_event("appendLlamaLog", &[json!(msg)]);
}

fn llama_log_fn() -> LogFn {
    Arc::new(|m: &str| push_log(m, "info"))
}

fn llama_server_log_fn() -> LogFn {
    Arc::new(|m: &str| push_llama_log(m))
}

/// Python `_record_last_model` 对位：记录本次成功运行的模型。
fn record_last_model(path: &str) {
    let path = path.trim();
    if path.is_empty() {
        return;
    }
    let p = path.to_string();
    if let Err(e) = config_store::update_llama_config(move |c| {
        if let Some(obj) = c.as_object_mut() {
            obj.insert("last_model".to_string(), json!(p));
        }
        crate::services::workspace_store::Mutate::Modified
    }) {
        stderr_log(&format!("记录模型路径失败: {e}"));
    }
}

/// 自动启动的模型选择：last_model → 设置页选中 model → 空。
fn autostart_target() -> String {
    let llama = config_store::load_llama_config();
    for key in ["last_model", "model"] {
        let target = llama
            .get(key)
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if !target.is_empty() && Path::new(&target).is_file() {
            return target;
        }
    }
    String::new()
}

/// 自动启动参数：目标模型 per-model 配置（剔除 null）。
fn autostart_params(target: &str) -> Value {
    let mut params = Map::new();
    let mcfgs = config_store::load_llama_model_configs();
    if let Some(obj) = model_cfg_by_path(&mcfgs, target).and_then(Value::as_object) {
        for (k, v) in obj {
            if !v.is_null() {
                params.insert(k.clone(), v.clone());
            }
        }
    }
    Value::Object(params)
}

/// 获取 llama.cpp 安装/运行状态与模型列表（含 config/model_configs/defaults）。
pub fn get_llama_status() -> Value {
    let mut st = get_status();
    let models = st.get("models").cloned().unwrap_or(json!([]));
    let entries: Vec<hammy_infra::gguf::ModelEntry> =
        serde_json::from_value(models).unwrap_or_default();
    let _ = ensure_model_configs(&entries);
    let llama_cfg = config_store::load_llama_config();
    // Python 对位 target = last_model or model；{**DEFAULTS, **llama_cfg,
    // **(当前模型 parallel 覆盖), integrate: bool(...)}
    let target = llama_cfg
        .get("last_model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| llama_cfg.get("model").and_then(Value::as_str))
        .unwrap_or("");
    let mcfgs = config_store::load_llama_model_configs();
    let model_parallel = model_cfg_by_path(&mcfgs, target)
        .and_then(|m| m.get("parallel").cloned())
        .filter(|v| !v.is_null());
    let mut config = defaults();
    if let (Some(dst), Some(src)) = (config.as_object_mut(), llama_cfg.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
        if let Some(par) = &model_parallel {
            dst.insert("parallel".to_string(), par.clone());
        }
        dst.insert(
            "integrate".to_string(),
            json!(src.get("integrate").map(py_truthy).unwrap_or(false)),
        );
    }
    st["config"] = config;
    st["model_configs"] = config_store::load_llama_model_configs();
    st["defaults"] = defaults();
    st["enabled"] = json!(llama_cfg.get("enabled").map(py_truthy).unwrap_or(false));
    st
}

/// 获取最新预发布版构建列表（force 忽略缓存）。
pub fn get_llama_releases(force: bool) -> Value {
    match get_latest_release_assets(force, None) {
        Ok(v) => v,
        Err(e) => json!({"ok": false, "error": format!("获取 llama.cpp 发布信息失败: {e}")}),
    }
}

/// 安装 llama.cpp（build_sel: manual / cuda-<ver> / vulkan / cpu；含安装互斥）。
pub fn install_llama(build_sel: &str, proxy: &str, channel: &str) -> Value {
    if build_sel.is_empty() {
        return json!({"ok": false, "error": "未指定构建"});
    }
    let Some(_guard) = crate::services::gates::acquire_install_guard() else {
        return json!({"ok": false, "error": "已有模块正在安装，请等待完成后再试"});
    };
    let stop = Arc::clone(crate::services::gates::install_stop());
    install(
        build_sel,
        Some(llama_log_fn()),
        proxy,
        Some(stop),
        event_push(),
        channel,
    )
}

/// 卸载 llama.cpp（安装互斥；成功后删除 workspace/llama 配置目录）。
pub fn remove_llama() -> Value {
    let Some(_guard) = crate::services::gates::try_install_lock() else {
        return json!({"ok": false, "error": "已有模块正在安装，请等待完成后再卸载"});
    };
    let r = remove(Some(llama_log_fn()));
    if r.get("ok").and_then(Value::as_bool) == Some(true) {
        // Python: shutil.rmtree(LLAMA_CONFIG_FILE.parent, ignore_errors=True)
        let cfg_dir = crate::services::workspace_paths::llama_config_file()
            .parent()
            .map(|p| p.to_path_buf());
        if let Some(d) = cfg_dir {
            let _ = std::fs::remove_dir_all(d);
        }
    }
    r
}

/// 扫描模型（force + 新模型初始化 per-model 配置）。
pub fn scan_llama_models() -> Value {
    let models = scan_models(None, true);
    let _ = ensure_model_configs(&models);
    json!({
        "ok": true,
        "models": models,
        "models_dir": py_path_str(&get_models_dir()),
    })
}

/// 启动 llama-server（记录 last_model）。
pub fn launch_llama(model_path: &str, params: &Value) -> Value {
    let r = launch(
        model_path,
        params,
        Some(llama_log_fn()),
        Some(llama_server_log_fn()),
    );
    if r.get("ok").and_then(Value::as_bool) == Some(true) {
        // Python：_record_last_model(r.get("model") or model_path or "")
        let model = r
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(model_path)
            .to_string();
        record_last_model(&model);
    }
    r
}

/// 启动 autostart 目标；成功记录 last_model。返回 launch 结果。
fn launch_autostart(start_msg: &str, ok_msg: Option<&str>, fail_prefix: &str) -> Value {
    let target = autostart_target();
    push_log(start_msg, "info");
    let params = autostart_params(&target);
    let r = launch(
        &target,
        &params,
        Some(llama_log_fn()),
        Some(llama_server_log_fn()),
    );
    if r.get("ok").and_then(Value::as_bool) == Some(true) {
        if let Some(msg) = ok_msg {
            push_log(msg, "info");
        }
        // Python：_record_last_model(r.get("model") or target or "")
        let model = r
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(&target)
            .to_string();
        record_last_model(&model);
    } else {
        push_log(
            &format!(
                "{fail_prefix}{}",
                r.get("error").and_then(Value::as_str).unwrap_or("未知错误")
            ),
            "info",
        );
    }
    r
}

/// 程序启动时按开关自动启动上次使用的模型（app.py 的 auto_run 段调用）。
pub fn auto_run_llama() -> Value {
    let llama_cfg = config_store::load_llama_config();
    // Python 对位：总开关直接读 llama 模块配置
    if !llama_cfg.get("enabled").map(py_truthy).unwrap_or(false) {
        return json!({"ok": false, "skipped": "module_disabled"});
    }
    if !llama_cfg.get("auto_run").map(py_truthy).unwrap_or(false) {
        return json!({"ok": false, "skipped": "auto_run_off"});
    }
    let st = get_status();
    if st.get("ready").and_then(Value::as_bool) != Some(true) {
        return json!({"ok": false, "skipped": "not_installed"});
    }
    if st.get("running").and_then(Value::as_bool) == Some(true) {
        return json!({"ok": false, "skipped": "already_running"});
    }
    launch_autostart(
        "检测到自动运行已开启，正在启动本地推理服务…",
        Some("自动运行启动成功。"),
        "自动运行启动失败：",
    )
}

/// 「开始自动重命名」前置保障（本地推理集成模式）。
pub fn ensure_llama_running() -> Value {
    if !config_store::load_llama_config()
        .get("enabled")
        .map(py_truthy)
        .unwrap_or(false)
    {
        return json!({"ok": false, "error": "llama.cpp 总开关已关闭，无法自动启动服务"});
    }
    let st = get_status();
    if st.get("starting").and_then(Value::as_bool) == Some(true) {
        return json!({"ok": true, "ready": false, "starting": true});
    }
    if st.get("running").and_then(Value::as_bool) == Some(true) {
        return json!({"ok": true, "ready": true});
    }
    if st.get("ready").and_then(Value::as_bool) != Some(true) {
        return json!({"ok": false, "error": "llama.cpp 未安装，请先在扩展功能页安装"});
    }
    launch_autostart(
        "本地推理服务未运行，「开始自动重命名」触发自动启动…",
        None,
        "本地推理服务自动启动失败：",
    )
}

/// 启动预案（Python `llama_launch_plan` 对位；llama 开启且已安装时返回编排参数）。
pub fn llama_launch_plan() -> Option<Value> {
    if !config_store::load_llama_config()
        .get("enabled")
        .map(py_truthy)
        .unwrap_or(false)
    {
        return None;
    }
    let st = get_status();
    if st.get("ready").and_then(Value::as_bool) != Some(true) {
        return None;
    }
    let target = autostart_target();
    let mut params = autostart_params(&target);
    let already_running = st.get("running").and_then(Value::as_bool) == Some(true);
    if already_running && st.get("port").is_some_and(py_truthy) {
        // 已在运行则沿用其端口（避免占位端口与实际不一致）
        if let Some(port) = st.get("port") {
            params["port"] = port.clone();
        }
    }
    let port = py_int_or(params.get("port"), 8080);
    let parallel = py_int_or(
        params.get("parallel"),
        py_int(defaults().get("parallel"), 4),
    )
    .max(1);
    let host = params
        .get("host")
        .and_then(Value::as_str)
        .unwrap_or("127.0.0.1");
    Some(json!({
        "target": target,
        "params": params,
        "already_running": already_running,
        "override": crate::services::llama_integration::build_override(host, port, parallel),
    }))
}

/// Python `int(v or default)`：假值回落 default，转换失败回落 default。
fn py_int_or(v: Option<&Value>, default: i64) -> i64 {
    match v {
        Some(v) if py_truthy(v) => safe_int_opt(Some(v)).unwrap_or(default),
        _ => default,
    }
}

/// 0.5s 轮询至 llama running 且非 starting（Python `_llama_settle` 对位）。
pub fn llama_settle(stop: &dyn CancelFlag) -> bool {
    loop {
        if stop.is_cancelled() {
            return false;
        }
        let st = get_status();
        let running = st.get("running").and_then(Value::as_bool) == Some(true);
        let starting = st.get("starting").and_then(Value::as_bool) == Some(true);
        if running && !starting {
            return true;
        }
        if st.get("launch_failed").is_some_and(py_truthy) {
            return false;
        }
        if !running && !starting {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
}

/// 启动（未运行时）并等待就绪（Python `llama_start_and_wait` 对位）。
pub fn llama_start_and_wait(plan: &Value, stop: &dyn CancelFlag) -> bool {
    if plan.get("already_running").and_then(Value::as_bool) != Some(true) {
        let target = plan.get("target").and_then(Value::as_str).unwrap_or("");
        let params = plan.get("params").cloned().unwrap_or(json!({}));
        let r = launch(
            target,
            &params,
            Some(llama_log_fn()),
            Some(llama_server_log_fn()),
        );
        if r.get("ok").and_then(Value::as_bool) == Some(true) {
            let model = r
                .get("model")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(target)
                .to_string();
            record_last_model(&model);
        } else {
            push_log(
                &format!(
                    "本地推理服务自动启动失败：{}",
                    r.get("error").and_then(Value::as_str).unwrap_or("未知错误")
                ),
                "info",
            );
        }
    }
    llama_settle(stop)
}

/// 停止运行中的 llama-server（编排层 grace=2.0）。
pub fn stop_llama() -> Value {
    stop(Some(llama_log_fn()), 2.0)
}

/// 用默认浏览器打开 llama-server 自带 webui（需服务运行中）。
pub fn open_llama_webui() -> Value {
    let st = get_status();
    if st.get("running").and_then(Value::as_bool) != Some(true) {
        return json!({"ok": false, "error": "本地推理服务未运行，请先启动服务"});
    }
    let llama_cfg = config_store::load_llama_config();
    let target = st
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| llama_cfg.get("last_model").and_then(Value::as_str))
        .unwrap_or("");
    let mcfgs = config_store::load_llama_model_configs();
    let host_raw = model_cfg_by_path(&mcfgs, target)
        .and_then(|m| m.get("host"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            llama_cfg
                .get("host")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or("127.0.0.1");
    let host = local_host(host_raw);
    let Some(port) = st.get("port").and_then(Value::as_i64) else {
        return json!({"ok": false, "error": "无法获取服务端口"});
    };
    let url = format!("http://{host}:{port}/");
    match crate::shell_integrations::open_url_default_browser(&url) {
        Ok(()) => json!({"ok": true, "url": url}),
        Err(e) => json!({"ok": false, "error": format!("打开浏览器失败: {e}")}),
    }
}

/// 保存 llama.cpp 配置（增量合并；全局专用键路由 + models_dir 变更清理）。
pub fn set_llama_config(cfg: &Value) -> Value {
    let cfg = cfg.clone();
    // Python：integrate pop 后仅全局专用键写全局配置；null = 未提交
    let integrate = cfg.get("integrate").filter(|v| !v.is_null()).cloned();
    let mut filtered = Map::new();
    if let Some(obj) = cfg.as_object() {
        for (k, v) in obj {
            if k != "integrate" && !v.is_null() && is_global_key(k) {
                filtered.insert(k.clone(), v.clone());
            }
        }
    }
    let filtered = Value::Object(filtered);

    let mut old_dir = String::new();
    let mut new_dir = String::new();
    if let Err(e) = config_store::update_llama_config(|c| {
        old_dir = c
            .get("models_dir")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if let (Some(dst), Some(src)) = (c.as_object_mut(), filtered.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }
        if let Some(ref v) = integrate {
            if let Some(obj) = c.as_object_mut() {
                obj.insert("integrate".to_string(), json!(py_truthy(v)));
            }
        }
        new_dir = c
            .get("models_dir")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        crate::services::workspace_store::Mutate::Modified
    }) {
        return json!({"ok": false, "error": format!("保存配置失败: {e}")});
    }
    // 模型目录变更：清理旧目录的 per-model 配置与 last_model
    if old_dir != new_dir {
        if let Err(e) = try_purge_stale_after_dir_change(&old_dir, &new_dir) {
            return json!({"ok": false, "error": format!("保存配置失败: {e}")});
        }
    }
    if let Err(e) = try_apply_model_configs(&cfg) {
        return json!({"ok": false, "error": format!("保存配置失败: {e}")});
    }
    let final_cfg = config_store::load_llama_config();
    let mut cfg_full = defaults();
    if let (Some(dst), Some(src)) = (cfg_full.as_object_mut(), final_cfg.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
        dst.insert(
            "integrate".to_string(),
            json!(src.get("integrate").map(py_truthy).unwrap_or(false)),
        );
    }
    json!({"ok": true, "config": cfg_full})
}

/// 启用/禁用 llama.cpp 功能（未安装时仅写开关；禁用时先停服务）。
pub fn set_llama_enabled(enabled: bool) -> Value {
    if !llama_dir().is_dir() {
        return json!({"ok": true, "enabled": enabled});
    }
    if !enabled {
        let r = stop(Some(llama_log_fn()), 2.0);
        if r.get("ok").and_then(Value::as_bool) != Some(true) {
            return json!({
                "ok": false,
                "error": format!(
                    "停止本地推理服务失败: {}",
                    r.get("error").and_then(Value::as_str).unwrap_or("未知错误")
                )
            });
        }
    }
    if let Err(e) = config_store::update_llama_config(|c| {
        if let Some(obj) = c.as_object_mut() {
            obj.insert("enabled".to_string(), json!(enabled));
        }
        crate::services::workspace_store::Mutate::Modified
    }) {
        return json!({"ok": false, "error": format!("保存配置失败: {e}")});
    }
    json!({"ok": true, "enabled": enabled})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proxy_url_helpers() {
        assert_eq!(norm_proxy(" https://a.com/ "), "https://a.com");
        assert_eq!(norm_proxy("ghproxy.net"), "https://ghproxy.net");
        assert_eq!(norm_proxy("http://x.cn/"), "http://x.cn");
        assert_eq!(norm_proxy(""), "");
        assert_eq!(
            proxy_url("https://gh.test", "https://github.com/x/y.zip"),
            "https://gh.test/https://github.com/x/y.zip"
        );
        assert_eq!(
            proxy_url("", "https://github.com/x.zip"),
            "https://github.com/x.zip"
        );
        assert_eq!(proxy_url("https://gh.test", "ftp://x"), "ftp://x");
    }

    #[test]
    fn parse_release_assets_pairs_and_sorts() {
        let data = json!({
            "tag_name": "b1234",
            "assets": [
                {"name": "cudart-llama-bin-win-cuda-12.8-x64.zip", "browser_download_url": "u-cu-128", "size": 300},
                {"name": "llama-b1234-bin-win-cuda-12.8-x64.zip", "browser_download_url": "u-cuda-128", "size": 100},
                {"name": "llama-b1234-bin-win-cuda-11.7-x64.zip", "browser_download_url": "u-cuda-117", "size": 110},
                {"name": "llama-b1234-bin-win-vulkan-x64.zip", "browser_download_url": "u-vk", "size": 90},
                {"name": "llama-b1234-bin-win-cpu-x64.zip", "browser_download_url": "u-cpu", "size": 80},
                {"name": "readme.txt", "browser_download_url": "u-x", "size": 1},
            ]
        });
        let (tag, builds) = parse_release_assets(&data).expect("有构建");
        assert_eq!(tag, "b1234");
        let keys: Vec<String> = builds.iter().map(build_key).collect();
        assert_eq!(keys, vec!["cuda-12.8", "cuda-11.7", "vulkan", "cpu"]);
        let cuda = &builds[0];
        assert_eq!(cuda["precompiled_url"], "u-cuda-128");
        assert_eq!(cuda["precompiled_size"], 100);
        assert_eq!(cuda["cudart_url"], "u-cu-128");
        assert_eq!(cuda["cudart_size"], 300);
        assert_eq!(builds[2]["cudart_url"], "");
        assert!(parse_release_assets(&json!({"assets": []})).is_none());
        assert!(parse_release_assets(&json!("x")).is_none());
    }

    #[test]
    fn parse_build_sel_cases() {
        let builds = vec![json!({"type": "cuda", "ver": "12.8", "key": "cuda-12.8"})];
        assert!(parse_build_sel("", &builds).is_none());
        assert!(parse_build_sel("manual", &builds).is_none());
        assert!(parse_build_sel("cuda-12.8", &builds).is_some());
        assert!(parse_build_sel("cuda-11.7", &builds).is_none());
    }

    #[test]
    fn build_args_core_flags() {
        let mut p = defaults();
        // 全层卸放转 all，部分层数保留数值
        p["ngl"] = json!(32);
        let args = build_args(Path::new("m.gguf"), &p, 32, 0);
        let i = args.iter().position(|a| a == "-ngl").unwrap();
        assert_eq!(args[i + 1], "all");
        p["ngl"] = json!(20);
        let args = build_args(Path::new("m.gguf"), &p, 32, 0);
        let i = args.iter().position(|a| a == "-ngl").unwrap();
        assert_eq!(args[i + 1], "20");

        // kv_preset / extra_args / moe / mmproj / mtp
        p["kv_preset"] = json!("disable_reuse");
        p["extra_args"] = json!(["--verbose", ["--device", " cuda:0 "]]);
        p["alias"] = json!("我的模型");
        p["reasoning_mode"] = json!("low");
        p["n_cpu_moe"] = json!(4);
        p["moe_cache_mib"] = json!(1024);
        p["load_mode"] = json!("mmap+mlock");
        p["image_min_tokens"] = json!("256");
        p["image_max_tokens"] = json!("");
        p["kv_quant"] = json!("");
        p["spec_draft_n"] = json!("2");
        p["mmproj"] = json!(r"D:\m\mm.gguf");
        p["no_mmproj_offload"] = json!(true);
        let args = build_args(Path::new("m.gguf"), &p, 0, 1);
        let s = args.join(" ");
        assert!(s.contains("--kv-unified --cache-ram 0 --ctx-checkpoints 0"));
        assert!(s.contains("--n-cpu-moe 4"));
        assert!(s.contains("--moe-cache-mib 1024"));
        assert!(s.contains("--load-mode mmap+mlock"));
        assert!(s.contains("--image-min-tokens 256"));
        assert!(!s.contains("--image-max-tokens"));
        assert!(s.contains("--reasoning-effort low"));
        assert!(!s.contains("--cache-type-k"));
        assert!(s.contains("--mmproj D:\\m\\mm.gguf --no-mmproj-offload"));
        assert!(s.contains("--spec-type draft-mtp --spec-draft-n-max 2"));
        assert!(s.ends_with("-a 我的模型"));
        assert!(s.contains("--device cuda:0"));

        p["kv_preset"] = json!("no_kv_unified");
        let args = build_args(Path::new("m.gguf"), &p, 0, 1);
        assert!(args.iter().any(|a| a == "--no-kv-unified"));
        assert!(!args.iter().any(|a| a == "--kv-unified"));
    }

    #[test]
    fn build_args_optional_and_reasoning_flags() {
        // moe_cache_mib=0 / 无 mmproj / 无 nextn 时不传对应参数
        let mut p = defaults();
        p["moe_cache_mib"] = json!(0);
        p["mmproj_auto"] = json!(false);
        p["spec_draft_n"] = json!("2");
        let args = build_args(Path::new("m.gguf"), &p, 0, 0);
        assert!(!args.iter().any(|a| a == "--moe-cache-mib"));
        assert!(!args.iter().any(|a| a == "--no-mmproj" || a == "--mmproj"));
        assert!(!args.iter().any(|a| a == "--spec-type"));
        let args_mtp = build_args(Path::new("m.gguf"), &p, 0, 1);
        assert!(args_mtp.iter().any(|a| a == "--spec-type"));

        // 思考强度档位走 --reasoning-effort
        for level in ["minimal", "low", "medium", "high", "xhigh", "max"] {
            let mut p = defaults();
            p["reasoning_mode"] = json!(level);
            let args = build_args(Path::new("m.gguf"), &p, 0, 0);
            let i = args.iter().position(|a| a == "--reasoning-effort").unwrap();
            assert_eq!(args[i + 1], level);
        }
    }

    #[test]
    fn model_config_updates_splits_global_keys() {
        let params = json!({
            "model": r"D:\m\a.gguf",
            "ctx": 8192,
            "models_dir": "x",
            "enabled": true,
            "n_cpu_moe": 8,
        });
        let (model, updates) = model_config_updates(&params);
        assert_eq!(model, r"D:\m\a.gguf");
        let obj = updates.as_object().unwrap();
        assert!(obj.contains_key("ctx"));
        assert_eq!(obj["n_cpu_moe"], json!(8));
        assert!(!obj.contains_key("models_dir"));
        assert!(!obj.contains_key("enabled"));
        // n_cpu_moe=0 → Null（per-model 移除语义）
        let (m2, u2) = model_config_updates(&json!({"model": "a", "n_cpu_moe": 0}));
        assert_eq!(m2, "a");
        assert!(u2.as_object().unwrap()["n_cpu_moe"].is_null());
        assert_eq!(model_config_updates(&json!({"ctx": 1})).0, "");
    }

    #[test]
    fn apply_and_ensure_model_configs_roundtrip() {
        let _g = crate::services::test_util::test_lock();
        let ws = std::env::temp_dir().join(format!(
            "llama_cfg_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&ws).unwrap();
        crate::services::workspace_paths::set_workspace_root_for_tests(ws.clone());
        crate::services::workspace_store::reset_for_tests();

        let models = vec![hammy_infra::gguf::ModelEntry {
            name: "a.gguf".into(),
            path: r"D:\m\a.gguf".into(),
            size_mb: 1.0,
            mmprojs: vec![],
            pick_mmproj: String::new(),
            mtp_draft: String::new(),
            moe: false,
            expert_count: 0,
            ctx: 0,
            layers: 32,
            nextn: 0,
        }];
        let cfgs = ensure_model_configs(&models);
        let entry = &cfgs[r"D:\m\a.gguf"];
        assert_eq!(entry["ctx"], json!(32768));
        assert!(entry.get("n_cpu_moe").is_none());

        assert!(apply_model_configs(&json!({
            "model": r"D:\m\a.gguf", "ctx": 4096, "n_cpu_moe": 0, "models_dir": "keep-out"
        })));
        let cfgs = config_store::load_llama_model_configs();
        let entry = &cfgs[r"D:\m\a.gguf"];
        assert_eq!(entry["ctx"], json!(4096));
        assert!(entry.get("n_cpu_moe").is_none());
        assert!(!entry.as_object().unwrap().contains_key("models_dir"));
        assert!(!apply_model_configs(&json!({"ctx": 1})));

        apply_model_configs(&json!({"model": r"D:\old\b.gguf", "ctx": 512}));
        config_store::update_llama_config(|c| {
            if let Some(o) = c.as_object_mut() {
                o.insert("last_model".to_string(), json!(r"D:\old\a.gguf"));
            }
            crate::services::workspace_store::Mutate::Modified
        })
        .unwrap();
        assert!(purge_stale_after_dir_change(r"D:\old", r"D:\m"));
        let cfgs = config_store::load_llama_model_configs();
        let obj = cfgs.as_object().unwrap();
        assert!(!obj.contains_key(r"D:\old\b.gguf"));
        assert!(obj.contains_key(r"D:\m\a.gguf"));
        let llama = config_store::load_llama_config();
        assert!(llama.get("last_model").is_none());
        assert!(!purge_stale_after_dir_change(r"D:\m", r"D:\m"));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn abs_dir_handles_relative_and_empty() {
        let _g = crate::services::test_util::test_lock();
        let app = std::env::temp_dir().join(format!("llama_abs_{}", std::process::id()));
        std::fs::create_dir_all(&app).unwrap();
        crate::services::env::set_app_root_for_tests(app.clone());
        assert_eq!(abs_dir(""), default_models_dir().to_string_lossy());
        assert_eq!(
            abs_dir("my-models"),
            app.join("my-models").to_string_lossy()
        );
        assert_eq!(abs_dir(r"D:\abs\m"), r"D:\abs\m");
        crate::services::env::set_app_root_for_tests(std::env::current_dir().unwrap());
        let _ = std::fs::remove_dir_all(&app);
    }

    // ═══ 换源下载 ══════════════

    use hammy_infra::downloader::FailedEntry;
    use std::sync::atomic::{AtomicUsize, Ordering};

    type Calls = std::sync::Mutex<Vec<(Vec<String>, bool)>>;

    const ACC: [&str; 5] = [
        "https://acc1",
        "https://acc2",
        "https://acc3",
        "https://acc4",
        "https://acc5",
    ];

    fn llama_items() -> Vec<Value> {
        vec![
            json!({"url": "http://x/pre.zip", "filename": "_pre.zip", "size": 1, "label": "预编译"}),
            json!({"url": "http://x/cudart.zip", "filename": "_cudart.zip", "size": 1, "label": "cudart"}),
        ]
    }

    fn fake_pass<'a>(
        failed_urls: &'a [&'a str],
        fail_fast: bool,
        calls: &'a Calls,
    ) -> impl FnMut(&[Value]) -> Result<DownloadResult, FallbackErr> + 'a {
        move |batch: &[Value]| {
            let url = |e: &Value| e["url"].as_str().unwrap_or_default().to_string();
            let failed: Vec<FailedEntry> = batch
                .iter()
                .filter(|e| failed_urls.contains(&url(e).as_str()))
                .map(|e| FailedEntry {
                    file: e["label"].as_str().unwrap_or_default().to_string(),
                    error: "reset".to_string(),
                })
                .collect();
            calls
                .lock()
                .unwrap()
                .push((batch.iter().map(url).collect(), fail_fast));
            Ok(DownloadResult {
                ok: failed.is_empty(),
                downloaded: batch.len() - failed.len(),
                failed,
                cancelled: false,
                dir: None,
                error: None,
            })
        }
    }

    fn urls(calls: &[(Vec<String>, bool)]) -> Vec<Vec<String>> {
        calls.iter().map(|(u, _)| u.clone()).collect()
    }

    fn run_case(
        proxy: &str,
        failed_urls: &[&str],
        fail_fast: bool,
        rank: &[&str],
    ) -> (DownloadResult, Vec<(Vec<String>, bool)>, usize) {
        let calls = Calls::default();
        let mut pending = llama_items();
        let mut ranked: Option<Vec<String>> = None;
        let mut last: Option<DownloadResult> = None;
        let dl_state = Arc::new(Mutex::new(DlProgress::default()));
        let probe_calls = Arc::new(AtomicUsize::new(0));
        let log: LogFn = Arc::new(|_| {});
        let mut pass = fake_pass(failed_urls, fail_fast, &calls);
        let pc = Arc::clone(&probe_calls);
        let rank_vec: Vec<String> = rank.iter().map(|s| s.to_string()).collect();
        let mut probe = move |_url: &str| -> Result<Vec<String>, FallbackErr> {
            pc.fetch_add(1, Ordering::Relaxed);
            Ok(rank_vec.clone())
        };
        let ok = run_sources(
            proxy,
            &mut pending,
            &mut ranked,
            &mut last,
            &dl_state,
            &log,
            None,
            &mut pass,
            &mut probe,
        )
        .unwrap();
        let r = last.expect("run_sources sets last");
        assert_eq!(ok, r.ok);
        drop(pass);
        let calls_vec = calls.into_inner().unwrap();
        (r, calls_vec, probe_calls.load(Ordering::Relaxed))
    }

    #[test]
    fn fallback_source_switching_and_partial_retry() {
        let mut all_rank = vec![""];
        all_rank.extend_from_slice(&ACC);

        // 自动模式先测速；直连排第一时一次成功
        let (r, calls, probes) = run_case("", &[], true, &all_rank);
        assert!(r.ok);
        assert_eq!(urls(&calls), [["http://x/pre.zip", "http://x/cudart.zip"]]);
        assert_eq!(probes, 1);

        // 代理测速快于直连时优先使用代理，失败后回退直连
        let (r, calls, probes) = run_case(
            "",
            &["https://acc3/http://x/pre.zip", "https://acc3/http://x/cudart.zip"],
            true,
            &[ACC[2], "", ACC[0]],
        );
        assert!(r.ok);
        assert_eq!(probes, 1);
        assert_eq!(
            urls(&calls),
            vec![
                vec!["https://acc3/http://x/pre.zip", "https://acc3/http://x/cudart.zip"],
                vec!["http://x/pre.zip", "http://x/cudart.zip"],
            ]
        );

        // 仅重试失败文件并按序切源
        let (r, calls, probes) = run_case(
            "",
            &["http://x/cudart.zip", "https://acc1/http://x/cudart.zip"],
            true,
            &all_rank,
        );
        assert!(r.ok);
        assert_eq!(probes, 1);
        assert_eq!(
            urls(&calls),
            vec![
                vec!["http://x/pre.zip", "http://x/cudart.zip"],
                vec!["https://acc1/http://x/cudart.zip"],
                vec!["https://acc2/http://x/cudart.zip"],
            ]
        );
    }

    #[test]
    fn fallback_manual_proxy_and_all_sources_exhausted() {
        let mut all_rank = vec![""];
        all_rank.extend_from_slice(&ACC);

        // 手动代理：单次尝试不测速不切源
        let (r, calls, probes) = run_case(
            "https://p",
            &[
                "https://p/http://x/pre.zip",
                "https://p/http://x/cudart.zip",
            ],
            false,
            &all_rank,
        );
        assert!(!r.ok);
        assert_eq!(
            urls(&calls),
            [[
                "https://p/http://x/pre.zip",
                "https://p/http://x/cudart.zip"
            ]]
        );
        assert_eq!(probes, 0);

        // 全部测速失败：不发起下载
        let (r_empty, calls_empty, probes_empty) = run_case("", &[], true, &[]);
        assert!(!r_empty.ok);
        assert_eq!(probes_empty, 1);
        assert!(calls_empty.is_empty());
        assert!(r_empty.error.as_deref().unwrap_or("").contains("测速"));

        // 全部下载源失败：按序耗尽且仅探源一次
        let direct = ["http://x/pre.zip", "http://x/cudart.zip"];
        let mut failed: Vec<String> = direct.iter().map(|u| u.to_string()).collect();
        for acc in ACC {
            failed.extend(direct.iter().map(|u| format!("{acc}/{u}")));
        }
        let failed: Vec<&str> = failed.iter().map(|s| s.as_str()).collect();
        let (r, calls, probes) = run_case("", &failed, true, &all_rank);
        assert!(!r.ok);
        assert_eq!(probes, 1);
        assert_eq!(calls.len(), 1 + ACC.len());
    }

    #[test]
    fn fallback_non_source_error_and_cancel_propagate() {
        let mut pending = llama_items();
        let mut ranked: Option<Vec<String>> = None;
        let mut last: Option<DownloadResult> = None;
        let dl_state = Arc::new(Mutex::new(DlProgress::default()));
        let log: LogFn = Arc::new(|_| {});
        let passes = AtomicUsize::new(0);
        let probe_calls = AtomicUsize::new(0);
        let mut pass = |_batch: &[Value]| -> Result<DownloadResult, FallbackErr> {
            passes.fetch_add(1, Ordering::Relaxed);
            Ok(DownloadResult {
                ok: false,
                downloaded: 0,
                failed: Vec::new(),
                cancelled: false,
                dir: None,
                error: Some("磁盘空间不足".to_string()),
            })
        };
        let mut probe = |_url: &str| -> Result<Vec<String>, FallbackErr> {
            probe_calls.fetch_add(1, Ordering::Relaxed);
            let mut v = vec![String::new()];
            v.extend(ACC.iter().map(|s| s.to_string()));
            Ok(v)
        };
        let ok = run_sources(
            "",
            &mut pending,
            &mut ranked,
            &mut last,
            &dl_state,
            &log,
            None,
            &mut pass,
            &mut probe,
        )
        .unwrap();
        assert!(!ok);
        assert_eq!(passes.load(Ordering::Relaxed), 1);
        assert_eq!(probe_calls.load(Ordering::Relaxed), 1);

        let mut pass_err = |_batch: &[Value]| -> Result<DownloadResult, FallbackErr> {
            Err(FallbackErr::Failed("boom".to_string()))
        };
        pending = llama_items();
        assert!(matches!(
            run_sources("", &mut pending, &mut ranked, &mut last, &dl_state, &log, None, &mut pass_err, &mut probe),
            Err(FallbackErr::Failed(ref e)) if e == "boom"
        ));

        let mut pass_cancel = |_batch: &[Value]| -> Result<DownloadResult, FallbackErr> {
            Ok(DownloadResult {
                ok: false,
                downloaded: 0,
                failed: Vec::new(),
                cancelled: true,
                dir: None,
                error: None,
            })
        };
        pending = llama_items();
        assert!(matches!(
            run_sources("", &mut pending, &mut ranked, &mut last, &dl_state, &log, None, &mut pass_cancel, &mut probe),
            Err(FallbackErr::Cancelled)
        ));
    }

    #[test]
    fn rank_sources_and_helpers() {
        use hammy_infra::downloader::{Http, HttpResponse, HttpSeamError};
        use std::io::Read;

        struct ProbeHttp;
        impl Http for ProbeHttp {
            fn urlopen(
                &self,
                req: &HttpRequest,
                _timeout: u64,
            ) -> Result<HttpResponse, HttpSeamError> {
                struct SlowZip {
                    data: Vec<u8>,
                    off: usize,
                    delay_ms: u64,
                }
                impl Read for SlowZip {
                    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                        if self.off >= self.data.len() {
                            return Ok(0);
                        }
                        if self.delay_ms > 0 {
                            std::thread::sleep(Duration::from_millis(self.delay_ms));
                        }
                        let n = buf.len().min(self.data.len() - self.off);
                        buf[..n].copy_from_slice(&self.data[self.off..self.off + n]);
                        self.off += n;
                        Ok(n)
                    }
                }
                let mut payload = vec![b'0'; PROXY_PROBE_BYTES as usize];
                payload[..4].copy_from_slice(b"PK\x03\x04");
                if req.url.starts_with("https://fast/") {
                    return Ok(HttpResponse {
                        status: 206,
                        headers: vec![],
                        final_url: None,
                        reader: Box::new(SlowZip { data: payload, off: 0, delay_ms: 0 }),
                    });
                }
                if req.url.starts_with("https://badzip/") {
                    payload[..4].copy_from_slice(b"HTML");
                    return Ok(HttpResponse {
                        status: 200,
                        headers: vec![],
                        final_url: None,
                        reader: Box::new(SlowZip { data: payload, off: 0, delay_ms: 0 }),
                    });
                }
                if req.url.starts_with("https://hang/") {
                    return Ok(HttpResponse {
                        status: 206,
                        headers: vec![],
                        final_url: None,
                        reader: Box::new(SlowZip { data: payload, off: 0, delay_ms: 400 }),
                    });
                }
                Ok(HttpResponse {
                    status: 206,
                    headers: vec![],
                    final_url: None,
                    reader: Box::new(SlowZip { data: payload, off: 0, delay_ms: 1 }),
                })
            }
        }

        let dl = Arc::new(Downloader::with_http(Arc::new(ProbeHttp)));
        let logs = Arc::new(Mutex::new(Vec::<String>::new()));
        let dbg: LogFn = {
            let l = Arc::clone(&logs);
            Arc::new(move |s: &str| l.lock().unwrap().push(s.to_string()))
        };
        let sources = vec![
            String::new(),
            "https://fast".to_string(),
            "https://badzip".to_string(),
            "https://hang".to_string(),
        ];
        let t0 = Instant::now();
        let ranked = rank_sources_with(
            dl,
            &sources,
            "https://github.com/org/repo/releases/download/b1/a.zip",
            None,
            Some(&dbg),
        )
        .unwrap();
        let elapsed = t0.elapsed().as_secs_f64();
        assert_eq!(ranked[0], "https://fast");
        assert!(ranked.contains(&String::new()));
        assert!(!ranked.contains(&"https://badzip".to_string()));
        assert!(elapsed < PROXY_PROBE_WINDOW - 0.5, "elapsed={elapsed}");
        let joined = logs.lock().unwrap().join("\n");
        assert!(joined.contains("GitHub 直连") && joined.contains("响应非 zip"));

        // clean_invalid_zip
        let td = tempfile::tempdir().unwrap();
        let bad = td.path().join("bad.zip");
        std::fs::write(&bad, b"<html>err</html>").unwrap();
        clean_invalid_zip(&bad);
        assert!(!bad.exists());
        let good = td.path().join("good.zip");
        std::fs::write(&good, b"PK\x03\x04rest").unwrap();
        clean_invalid_zip(&good);
        assert!(good.exists());

        // normalize_layout 清理多层空包装目录
        let root = td.path().join("out");
        let deep = root.join("a").join("b");
        std::fs::create_dir_all(&deep).unwrap();
        std::fs::write(deep.join(EXE_NAME), b"MZ").unwrap();
        assert!(normalize_layout(&root));
        assert!(root.join(EXE_NAME).is_file());
        assert!(!root.join("a").exists());

        // log_network_fallback 使用当前构建标签
        let flogs = Arc::new(Mutex::new(Vec::<String>::new()));
        let flog: LogFn = {
            let l = Arc::clone(&flogs);
            Arc::new(move |s: &str| l.lock().unwrap().push(s.to_string()))
        };
        log_network_fallback(&flog, "vulkan");
        let ftext = flogs.lock().unwrap().join("\n");
        assert!(ftext.contains("vulkan 预编译包"));
        assert!(!ftext.to_lowercase().contains("cuda"));
    }
}
