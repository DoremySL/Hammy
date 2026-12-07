//! ort_embedding — 标签向量检索（ONNX Runtime 后端；Python `gui_app/ort_embedding.py`
//! 全量对位；worker 脚本内嵌为 [`WORKER_SCRIPT_SRC`]，与 Python 文件逐字节一致）。

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use hammy_engine::similarity::{AtomicCancel, CancelFlag};
use hammy_engine::subprocess::register_subprocess;
use hammy_engine::term_recall::{DenseError, DenseMatch, DenseProvider, TagItem};
use hammy_engine::utils::{fmt_size, force_rmtree, py_trim, to_long_path};
use hammy_infra::downloader::{
    DownloadError, DownloadManager, Downloader, LogFn, ProgressEvent, ProgressFn,
};
use hammy_infra::uv_env::{run_subprocess_streaming, venv_python_path, UvEnv};
use md5::Digest;

use crate::services::config_store::update_config;
use crate::services::env::app_root;
use crate::services::installer::{
    ensure_module_venv, EventPush, InstallSteps, DEFAULT_PYPI_MIRROR, NVIDIA_PYPI_URL, PYPI_MIRRORS,
};
use crate::services::py_compat::{
    display_basename, tail_chars, trunc200, truthy, write_params_tempfile,
};
use crate::services::workspace_store::Mutate;

// ═══ 路径常量 → 函数（Python :29-33 模块常量对位） ══════════════

/// Python 对位 `ORT_DIR = APP_ROOT / "ort-embedding"`。
pub fn ort_dir() -> PathBuf {
    app_root().join("ort-embedding")
}

/// Python 对位 `VENV_DIR = ORT_DIR / "venv"`。
pub fn venv_dir() -> PathBuf {
    ort_dir().join("venv")
}

/// Python 对位 `MODEL_DIR = ORT_DIR / "models"`。
pub fn model_dir() -> PathBuf {
    ort_dir().join("models")
}

/// Python 对位 `INDEX_PATH = ORT_DIR / "index_cache.npz"`。
pub fn index_path() -> PathBuf {
    ort_dir().join("index_cache.npz")
}

/// Python 对位 `WORKER_SCRIPT`（Rust 侧为内嵌常量的落盘位置）。
pub fn worker_script_path() -> PathBuf {
    ort_dir().join("ort_embed_worker.py")
}

// ═══ 常量表（Python :35-49 逐值对位） ═══════════════════════════

/// Python 对位 `EMBED_REPO`。
pub const EMBED_REPO: &str = "DoremySL/embeddinggemma-300m-ort";

/// Python 对位 `EMBED_TITLE`。
pub const EMBED_TITLE: &str = "EmbeddingGemma-300m";

/// Python 对位 `_VARIANT_FILES["gpu"]`。
pub const VARIANT_FILES_GPU: &[&str] = &["model.onnx", "model.onnx_data", "tokenizer.json"];

/// Python 对位 `_VARIANT_FILES["cpu"]`。
pub const VARIANT_FILES_CPU: &[&str] = &["model_int8_qat.onnx", "tokenizer.json"];

/// Python 对位 `_VARIANT_MODEL`。
pub const VARIANT_MODEL_GPU: &str = "model.onnx";
pub const VARIANT_MODEL_CPU: &str = "model_int8_qat.onnx";

/// Python 对位 `_VARIANT_LABEL`。
pub const VARIANT_LABEL_GPU: &str = "GPU · fp32";
pub const VARIANT_LABEL_CPU: &str = "CPU · int8";

/// Python 对位 `_INSTALL_TIMEOUT_SEC`（依赖安装超时）。
pub const INSTALL_TIMEOUT_SEC: f64 = 1800.0;

/// Python 对位 `_WORKER_READY_TIMEOUT_SEC`（worker 冷启动超时）。
pub const WORKER_READY_TIMEOUT_SEC: f64 = 300.0;

/// Python 对位 `_BUILD_TIMEOUT_SEC`（索引构建超时）。
pub const BUILD_TIMEOUT_SEC: f64 = 14400.0;

/// Python 对位 `_QUERY_TIMEOUT_SEC`。
pub const QUERY_TIMEOUT_SEC: f64 = 180.0;

fn variant_files(device: &str) -> &'static [&'static str] {
    if device == "cpu" {
        VARIANT_FILES_CPU
    } else {
        VARIANT_FILES_GPU
    }
}

fn variant_model(device: &str) -> &'static str {
    if device == "cpu" {
        VARIANT_MODEL_CPU
    } else {
        VARIANT_MODEL_GPU
    }
}

fn variant_label(device: &str) -> &'static str {
    if device == "cpu" {
        VARIANT_LABEL_CPU
    } else {
        VARIANT_LABEL_GPU
    }
}

// ═══ 设备 / 路径派生（Python :54-76） ═══════════════════════════

/// Python 对位 `_norm_device`：仅 "cpu"（大小写/空白不敏感）归 cpu，其余归 gpu。
pub fn norm_device(value: &str) -> &'static str {
    if value.trim().to_lowercase() == "cpu" {
        "cpu"
    } else {
        "gpu"
    }
}

/// Python 对位 `_repo_dir`：模型目录（作者/仓库 布局）。
pub fn repo_dir() -> PathBuf {
    // Python: MODEL_DIR / "DoremySL" / EMBED_REPO.split("/", 1)[1]
    let name = EMBED_REPO
        .split_once('/')
        .map(|(_, n)| n)
        .unwrap_or(EMBED_REPO);
    model_dir().join("DoremySL").join(name)
}

/// Python 对位 `variant_complete`：所选设备的全部文件齐备。
pub fn variant_complete(device: &str) -> bool {
    let d = repo_dir();
    variant_files(device).iter().all(|f| d.join(f).is_file())
}

/// Python 对位 `installed_variant`：先查 gpu 再查 cpu，全缺返回 None。
pub fn installed_variant() -> Option<&'static str> {
    ["gpu", "cpu"].into_iter().find(|&v| variant_complete(v))
}

/// dist-info 探测（Python `sp.glob(f"{prefix}*.dist-info")` 的 any 语义）。
fn has_dist_info(sp: &Path, prefix: &str) -> bool {
    std::fs::read_dir(sp)
        .map(|rd| {
            rd.flatten().any(|e| {
                let n = e.file_name();
                let n = n.to_string_lossy();
                n.starts_with(prefix) && n.ends_with(".dist-info")
            })
        })
        .unwrap_or(false)
}

/// Python 对位 `_ort_flavor`：venv 内实际安装的 onnxruntime 包
///（gpu = onnxruntime-gpu / cpu = onnxruntime；`Lib/site-packages`（Windows）
/// 优先，随后 `lib/python*/site-packages` 按名排序）。
pub fn ort_flavor() -> String {
    let vd = venv_dir();
    let mut sites = vec![vd.join("Lib").join("site-packages")];
    // Python: sorted(VENV_DIR.glob("lib/python*/site-packages"))
    let mut extra: Vec<PathBuf> = std::fs::read_dir(vd.join("lib"))
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("python"))
                .map(|e| e.path().join("site-packages"))
                .collect()
        })
        .unwrap_or_default();
    extra.sort();
    sites.extend(extra);
    for sp in sites {
        if !sp.is_dir() {
            continue;
        }
        if has_dist_info(&sp, "onnxruntime_gpu-") {
            return "gpu".to_string();
        }
        if has_dist_info(&sp, "onnxruntime-") {
            return "cpu".to_string();
        }
    }
    String::new()
}

// ═══ 状态查询（Python get_status :93-112） ══════════════════════

/// Python 对位 `get_status`：向量检索模块安装状态（键序 dir_exists → … → repo）。
pub fn get_status() -> Value {
    let vd = venv_dir();
    let venv_ok = vd.is_dir() && venv_python_path(&vd).exists();
    let variant = installed_variant();
    let flavor = ort_flavor();
    json!({
        "dir_exists": ort_dir().is_dir(),
        "venv_exists": venv_ok,
        "model_exists": variant.is_some(),
        "ready": venv_ok && variant.is_some(),
        "dir_path": ort_dir().to_string_lossy(),
        "model_dir_path": model_dir().to_string_lossy(),
        "worker_running": is_worker_alive(),
        "variant": variant.unwrap_or(""),
        "ort_flavor": flavor,
        "device_match": variant.is_some() && !flavor.is_empty() && variant == Some(flavor.as_str()),
        "model_title": EMBED_TITLE,
        "repo": EMBED_REPO,
    })
}

// ═══ 工具函数 ═══════════════════════════════════════════════════

/// Python f-string 的 None 兜底（缺键与 JSON null 均渲染为 "None"）。
fn jstr(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => "None".to_string(),
        Some(other) => other.to_string(),
    }
}

/// Python `str(float)` 形态（整数浮点保留 .0，如 12.0 → "12.0"）。
fn py_float_str(v: &Value) -> String {
    match v {
        Value::Number(n) => {
            let f = n.as_f64().unwrap_or(0.0);
            if f.fract() == 0.0 && f.abs() < 1e16 {
                format!("{f:.1}")
            } else {
                format!("{f}")
            }
        }
        other => jstr(Some(other)),
    }
}

/// 子进程终止收尾（Python `_terminate_proc` 对位）。
fn terminate_child(child: &Arc<Mutex<Child>>, wait_sec: f64) {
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

/// 进程是否仍在运行（Python `p.poll() is None`）。
fn child_alive(child: &Arc<Mutex<Child>>) -> bool {
    child
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .try_wait()
        .map(|s| s.is_none())
        .unwrap_or(false)
}

fn unlink_quiet(path: &Path) {
    let _ = std::fs::remove_file(path);
}

/// stdout/stderr 行泵（与 tagger 同构；None 管道 = 直接 EOF）。
fn pump_lines<R: std::io::Read>(r: Option<R>, mut on_line: impl FnMut(String)) {
    let Some(r) = r else { return };
    let mut r = r;
    let mut buf = [0u8; 4096];
    let mut carry: Vec<u8> = Vec::new();
    loop {
        match std::io::Read::read(&mut r, &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                carry.extend_from_slice(&buf[..n]);
                while let Some(pos) = carry.iter().position(|&b| b == b'\n') {
                    let line: Vec<u8> = carry.drain(..=pos).collect();
                    on_line(String::from_utf8_lossy(&line[..line.len() - 1]).into_owned());
                }
            }
        }
    }
    if !carry.is_empty() {
        on_line(String::from_utf8_lossy(&carry).into_owned());
    }
}

// ═══ 指纹与编码文本（Python :317-326） ═══════════════════════════

/// Python 对位 `_items_hash`：`json.dumps(items, ensure_ascii=False)` 的 md5（Python 默认分隔符手写拼接）。
pub fn items_hash(items: &[TagItem]) -> String {
    let payload = py_json_dumps(items);
    let mut h = md5::Md5::new();
    h.update(payload.as_bytes());
    format!("{:x}", h.finalize())
}

/// [`items_hash`] 的 payload 构造（独立出来供黄金串测试）。
fn py_json_dumps(items: &[TagItem]) -> String {
    let mut out = String::from("[");
    for (i, it) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&format!(
            "{{\"keyword\": {}, \"description\": {}, \"related\": {}, \"group\": {}}}",
            serde_json::to_string(&it.keyword).unwrap_or_default(),
            serde_json::to_string(&it.description).unwrap_or_default(),
            serde_json::to_string(&it.related).unwrap_or_default(),
            serde_json::to_string(&it.group).unwrap_or_default(),
        ));
    }
    out.push(']');
    out
}

/// Python 对位 `_embed_text`：`base = f"{keyword}：{description}".strip("：")`；related 非空 → `{base}。关联词：{related}`。
pub fn embed_text(it: &TagItem) -> String {
    let base = format!("{}：{}", it.keyword, it.description);
    let base = base.trim_matches('：');
    let related = py_trim(&it.related);
    if !base.is_empty() && !related.is_empty() {
        format!("{base}。关联词：{related}")
    } else if !base.is_empty() {
        base.to_string()
    } else {
        related.to_string()
    }
}

// ═══ 模型下载（Python _download_model :115-144） ═════════════════

/// Python 对位 `_download_model`：按设备下载模型变体文件（取消时清理未完成文件；busy 返回 busy dict）。
#[allow(clippy::too_many_arguments)]
pub fn download_model(
    downloader: &Downloader,
    dl_mgr: &DownloadManager,
    device: &str,
    log_fn: Option<LogFn>,
    progress_cb: Option<ProgressFn>,
    stop: Option<&dyn CancelFlag>,
) -> Value {
    let device = norm_device(device);
    let owned: Arc<AtomicCancel>;
    let stop_flag: &dyn CancelFlag = match stop {
        Some(s) => s,
        None => {
            owned = dl_mgr.get_cancel_event();
            owned.as_ref()
        }
    };
    if variant_complete(device) {
        return json!({"ok": true, "downloaded": 0, "message": "模型已安装"});
    }
    if !dl_mgr.begin_download() {
        return json!({
            "ok": false,
            "busy": true,
            "error": "已有下载任务进行中，请稍后再试",
        });
    }
    // Python try/finally：end_download 在任何返回路径上都执行
    let result = (|| -> Value {
        let files: Vec<String> = variant_files(device)
            .iter()
            .map(|s| s.to_string())
            .collect();
        let r = match downloader.download_files(
            "ms",
            EMBED_REPO,
            &files,
            &model_dir(),
            log_fn.clone(),
            progress_cb.clone(),
            Some(stop_flag),
            "",
            true, // cleanup_on_cancel
        ) {
            Err(DownloadError::Cancelled) => {
                return json!({"ok": false, "cancelled": true, "error": "模型下载已取消"});
            }
            Err(e) => return json!({"ok": false, "error": format!("模型下载失败: {e}")}),
            Ok(r) => r,
        };
        if r.cancelled {
            return json!({"ok": false, "cancelled": true, "error": "模型下载已取消"});
        }
        if !r.ok {
            // Python: err = dl.get("error") or str(failed[0].get("error"))[:200] or "未知错误"
            let err = r
                .error
                .clone()
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    r.failed
                        .first()
                        .map(|f| trunc200(&f.error))
                        .filter(|s| !s.is_empty())
                })
                .unwrap_or_else(|| "未知错误".to_string());
            return json!({"ok": false, "error": format!("模型下载失败: {err}")});
        }
        Value::Null // ok：走 finally 之后的完整性检查
    })();
    dl_mgr.end_download();
    if !result.is_null() {
        return result;
    }
    if !variant_complete(device) {
        return json!({"ok": false, "error": "下载完成但模型文件不完整"});
    }
    json!({"ok": true, "downloaded": variant_files(device).len(), "device": device})
}

// ═══ 依赖安装（Python install_dependencies :147-268） ════════════

/// Python 对位 `install_dependencies` 四步：UV → venv → 卸旧装 onnxruntime(-gpu)+numpy+tokenizers（gpu 补 CUDA 运行库）→ 下载模型并写回 rag_vec_device。
#[allow(clippy::too_many_arguments)]
pub fn install_dependencies(
    uv: &UvEnv,
    downloader: &Downloader,
    dl_mgr: &DownloadManager,
    device: &str,
    site: &str,
    log_fn: Option<LogFn>,
    stop: Option<Arc<AtomicCancel>>,
    events: Option<EventPush>,
) -> Value {
    let log = |msg: &str| {
        if let Some(f) = &log_fn {
            f(msg);
        }
    };
    let device = norm_device(device);
    // Python: mir = PYPI_MIRRORS.get(site) or PYPI_MIRRORS[DEFAULT_PYPI_MIRROR]
    let mir = PYPI_MIRRORS
        .iter()
        .find(|m| m.id == site)
        .or_else(|| PYPI_MIRRORS.iter().find(|m| m.id == DEFAULT_PYPI_MIRROR))
        .expect("DEFAULT_PYPI_MIRROR 必须在 PYPI_MIRRORS 内");
    let pypi_url = mir.url;
    let ort_pkg = if device == "gpu" {
        "onnxruntime-gpu"
    } else {
        "onnxruntime"
    };
    let steps = InstallSteps::new(4, events);
    let dyn_log: Option<&dyn Fn(&str)> = log_fn.as_ref().map(|a| a.as_ref() as &dyn Fn(&str));
    let stop_flag: Option<&dyn CancelFlag> = stop.as_ref().map(|a| a.as_ref() as &dyn CancelFlag);

    let _ = std::fs::create_dir_all(to_long_path(ort_dir()));

    let cancelled = |log: &dyn Fn(&str)| -> Value {
        log("安装已取消");
        json!({"ok": false, "cancelled": true, "error": "安装已取消"})
    };

    // ── 步骤 1：检测 UV ──
    steps.push(1, 0.0);
    log("━━ 步骤 1/4：检测 UV ━━");
    let uv_path = match uv.ensure_uv(pypi_url, dyn_log, stop_flag) {
        Some(p) => p,
        None => {
            if stop_flag.is_some_and(|s| s.is_cancelled()) {
                return cancelled(&log);
            }
            return json!({"ok": false, "error": "UV 安装失败"});
        }
    };
    if stop_flag.is_some_and(|s| s.is_cancelled()) {
        return cancelled(&log);
    }

    // ── 步骤 2：创建虚拟环境 ──
    steps.push(2, 0.0);
    log("━━ 步骤 2/4：创建虚拟环境 ━━");
    let vd = venv_dir();
    if let Err(e) = ensure_module_venv(
        &uv_path.to_string_lossy(),
        &uv.cache_dir,
        &vd,
        vd.is_dir(),
        dyn_log,
        stop_flag,
        &log,
    ) {
        return e;
    }
    let venv_py = venv_python_path(&vd).to_string_lossy().to_string();
    log("虚拟环境就绪");

    // ── 步骤 3：安装依赖 ──
    steps.push(3, 0.0);
    log(&format!(
        "━━ 步骤 3/4：安装 {ort_pkg} + numpy/tokenizers（{}）━━",
        mir.name
    ));
    // 换设备重装前先卸旧包（含 nvidia CUDA 库，未装时 uv 跳过并告警）
    let uninstall_cmd = vec![
        uv_path.to_string_lossy().to_string(),
        "pip".to_string(),
        "uninstall".to_string(),
        "--python".to_string(),
        venv_py.clone(),
        "onnxruntime".to_string(),
        "onnxruntime-gpu".to_string(),
        "nvidia-cuda-runtime".to_string(),
        "nvidia-cuda-nvrtc".to_string(),
        "nvidia-cufft".to_string(),
        "nvidia-curand".to_string(),
        "nvidia-cudnn-cu13".to_string(),
    ];
    let _ = run_subprocess_streaming(
        &uninstall_cmd,
        INSTALL_TIMEOUT_SEC,
        dyn_log,
        stop_flag,
        &uv.cache_dir,
        None,
    );
    if stop_flag.is_some_and(|s| s.is_cancelled()) {
        return cancelled(&log);
    }
    let install_cmd = vec![
        uv_path.to_string_lossy().to_string(),
        "pip".to_string(),
        "install".to_string(),
        "--python".to_string(),
        venv_py.clone(),
        ort_pkg.to_string(),
        "numpy".to_string(),
        "tokenizers".to_string(),
        "--index-url".to_string(),
        pypi_url.to_string(),
    ];
    let (rc, out) = run_subprocess_streaming(
        &install_cmd,
        INSTALL_TIMEOUT_SEC,
        dyn_log,
        stop_flag,
        &uv.cache_dir,
        None,
    );
    if stop_flag.is_some_and(|s| s.is_cancelled()) {
        return cancelled(&log);
    }
    if rc != 0 {
        return json!({
            "ok": false,
            "error": format!("安装依赖失败: {}", tail_chars(&out, 500)),
        });
    }
    steps.push(3, 0.5);

    if device == "gpu" {
        // CUDA 运行库固定走 NVIDIA 源（通用镜像不装这些）
        log("→ 安装 CUDA 运行库（NVIDIA 中国源）…");
        let cuda_cmd = vec![
            uv_path.to_string_lossy().to_string(),
            "pip".to_string(),
            "install".to_string(),
            "--python".to_string(),
            venv_py.clone(),
            "nvidia-cuda-runtime".to_string(),
            "nvidia-cuda-nvrtc".to_string(),
            "nvidia-cufft".to_string(),
            "nvidia-curand".to_string(),
            "nvidia-cudnn-cu13".to_string(),
            "--index-url".to_string(),
            NVIDIA_PYPI_URL.to_string(),
        ];
        let (rc, out) = run_subprocess_streaming(
            &cuda_cmd,
            INSTALL_TIMEOUT_SEC,
            dyn_log,
            stop_flag,
            &uv.cache_dir,
            None,
        );
        if stop_flag.is_some_and(|s| s.is_cancelled()) {
            return cancelled(&log);
        }
        if rc != 0 {
            return json!({
                "ok": false,
                "error": format!("安装 CUDA 运行库失败: {}", tail_chars(&out, 500)),
            });
        }
    }

    stop_worker(); // 依赖变更后丢弃旧 worker

    // ── 步骤 4：下载模型 ──
    let label = if device == "gpu" {
        "fp32（GPU 用）"
    } else {
        "int8（CPU 用）"
    };
    log(&format!(
        "━━ 步骤 4/4：下载模型（{EMBED_TITLE} · {label}，魔搭）━━"
    ));
    let progress_cb = make_install_progress(steps.clone(), log_fn.clone());
    steps.push(4, 0.0);
    let dl = download_model(
        downloader,
        dl_mgr,
        device,
        log_fn.clone(),
        Some(progress_cb),
        stop_flag,
    );
    if stop_flag.is_some_and(|s| s.is_cancelled()) {
        return cancelled(&log);
    }
    if dl
        .get("cancelled")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return json!({"ok": false, "cancelled": true, "error": "模型下载已取消"});
    }
    if !dl.get("ok").and_then(Value::as_bool).unwrap_or(false) {
        // Python: dl.get('error') or '未知错误'
        let err = dl
            .get("error")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("未知错误");
        return json!({"ok": false, "error": format!("模型下载失败: {err}")});
    }
    // Python: dl.get("downloaded") == 0 → 模型已安装（早退形态）
    if dl.get("downloaded").and_then(Value::as_i64) == Some(0) {
        log("模型已安装，跳过下载");
    }
    // Python try/except：写设备配置失败仅记日志
    match update_config(|c| {
        let exp = c
            .entry("experimental".to_string())
            .or_insert_with(|| json!({}));
        if let Some(m) = exp.as_object_mut() {
            m.insert("rag_vec_device".to_string(), json!(device));
        }
        Mutate::Modified
    }) {
        Ok(_) => {}
        Err(e) => log(&format!("设置运行设备失败，继续安装: {e}")),
    }
    log("━━ 全部完成 ━━");
    json!({"ok": true, "error": null})
}

/// Python `_install_progress` 对位（5% 去抖日志 + idx/count 步内分数，与 tagger 同构）。
fn make_install_progress(steps: InstallSteps, log_fn: Option<LogFn>) -> ProgressFn {
    let last_mark = Arc::new(Mutex::new(-1_i64));
    Arc::new(move |ev: &ProgressEvent| match ev {
        ProgressEvent::Progress {
            file,
            done,
            total: Some(total),
            pct: Some(pct),
            idx,
            count,
            ..
        } if *total > 0 => {
            // Python: mark = int(ev["pct"] * 100 // 5)
            let mark = ((*pct * 100.0) / 5.0).floor() as i64;
            {
                let mut last = last_mark.lock().unwrap_or_else(|e| e.into_inner());
                if mark > *last {
                    *last = mark;
                    if let Some(f) = &log_fn {
                        // Python: f"  {Path(ev['file']).name} {int(ev['pct'] * 100)}%"
                        //         f"（{fmt_size(ev['done'])}/{fmt_size(ev['total'])}）"
                        f(&format!(
                            "  {} {}%（{}/{}）",
                            display_basename(file),
                            (*pct * 100.0) as i64,
                            fmt_size(*done as f64),
                            fmt_size(*total as f64),
                        ));
                    }
                }
            }
            let idx = idx.unwrap_or(1) as f64;
            let count = count.unwrap_or(1).max(1) as f64;
            steps.push(4, (idx - 1.0 + pct) / count);
        }
        ProgressEvent::FileDone { idx, count, .. } | ProgressEvent::FileSkip { idx, count, .. } => {
            let idx = idx.unwrap_or(0) as f64;
            let count = count.unwrap_or(1).max(1) as f64;
            steps.push(4, idx / count);
        }
        _ => {}
    })
}

// ═══ 删除（Python remove_ort_embedding :271-294） ════════════════

/// Python 对位 `remove_ort_embedding`：删除 ort-embedding 文件夹并复位模块配置。
pub fn remove_ort_embedding() -> Value {
    stop_worker();
    let existed = ort_dir().exists();
    if existed {
        if let Err(e) = force_rmtree(ort_dir()) {
            return json!({"ok": false, "error": format!("删除失败: {e}")});
        }
    }
    // Python try/except：复位配置失败静默
    let _ = update_config(|c| {
        let exp = c
            .entry("experimental".to_string())
            .or_insert_with(|| json!({}));
        if let Some(m) = exp.as_object_mut() {
            m.insert("rag_vec_enabled".to_string(), json!(false));
            m.insert("rag_vec_device".to_string(), json!(""));
        }
        Mutate::Modified
    });
    json!({
        "ok": true,
        "message": if existed {
            "已删除 ort-embedding 文件夹"
        } else {
            "目录不存在，无需删除"
        },
    })
}

// ═══ worker 进程管理（Python :297-315） ══════════════════════════

/// worker 子进程句柄（Python 挂在 Popen 对象上的属性对位）。
struct WorkerProc {
    child: Arc<Mutex<Child>>,
    stdin: Mutex<Option<ChildStdin>>,
    /// stdout 事件流（None = EOF 哨兵）。
    ev_rx: mpsc::Receiver<Option<Value>>,
    /// stderr 尾部（Python `err_tail`，保留最后 50 行）。
    err_tail: Arc<Mutex<Vec<String>>>,
    /// 启动参数临时文件（进程退出后统一清理）。
    params_path: PathBuf,
    /// Python 对位 `_proc_key = (device,)`。
    key: String,
}

/// Python `_proc_lock`/`_proc`/`_proc_key` 模块级全局对位（`_request` 全程持锁，跨线程串行化 build/query）。
static WORKER: Mutex<Option<WorkerProc>> = Mutex::new(None);

/// Python 对位 `_is_worker_alive`。
pub fn is_worker_alive() -> bool {
    let guard = WORKER.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().is_some_and(|p| child_alive(&p.child))
}

/// 持锁停止变体（Python RLock 可重入语义对位：`_request` 失败路径在已持锁状态下清理）。
fn stop_locked(guard: &mut Option<WorkerProc>) {
    if let Some(p) = guard.take() {
        unlink_quiet(&p.params_path);
        if child_alive(&p.child) {
            terminate_child(&p.child, 2.0);
        }
    }
}

/// Python 对位 `stop_worker`：停止 worker 子进程（清理 params 临时文件）。
pub fn stop_worker() {
    let mut guard = WORKER.lock().unwrap_or_else(|e| e.into_inner());
    stop_locked(&mut guard);
}

// ═══ OrtEmbedBackend（Python :328-506） ══════════════════════════

/// TermRecall.dense 协议实现；Python `OrtEmbedBackend` 对位（worker 进程为模块级单例）。
pub struct OrtEmbedBackend {
    /// Python 对位 `self.device`（"gpu" / "cpu"）。
    pub device: &'static str,
    /// Python 对位 `self.model_title`（`{EMBED_TITLE}（{_VARIANT_LABEL[device]}）`）。
    pub model_title: String,
    model_path: PathBuf,
    log_fn: Option<LogFn>,
}

impl OrtEmbedBackend {
    /// Python 对位 `__init__`：device 非空按 [`norm_device`] 归一，否则取
    /// [`installed_variant`]（全缺回退 "cpu"）。
    pub fn new(device: &str, log_fn: Option<LogFn>) -> Self {
        let device = if !device.trim().is_empty() {
            norm_device(device)
        } else {
            installed_variant().unwrap_or("cpu")
        };
        Self {
            device,
            model_title: format!("{EMBED_TITLE}（{}）", variant_label(device)),
            model_path: repo_dir(),
            log_fn,
        }
    }

    /// Python 对位 `name` property：`ort:{model_title}:{device}`。
    pub fn name(&self) -> String {
        format!("ort:{}:{}", self.model_title, self.device)
    }

    /// Python 对位 `_log`（回调异常在 GUI 层吞掉；Rust 回调约定不 panic）。
    fn log(&self, msg: &str) {
        if let Some(f) = &self.log_fn {
            f(msg);
        }
    }

    /// 启动 worker 并等待 ready 事件；Python `_spawn` 对位（调用方已持 [`WORKER`] 锁，错误文案逐字一致）。
    fn spawn_locked(&self, guard: &mut Option<WorkerProc>) -> Result<(), String> {
        let model_path = &self.model_path;
        // Python: (model_path / _VARIANT_MODEL[...]).is_file()（gpu 或 cpu）
        if !(model_path.join(variant_model("gpu")).is_file()
            || model_path.join(variant_model("cpu")).is_file())
        {
            return Err("嵌入模型未下载，请重装依赖（安装时同时下载模型）".to_string());
        }
        let py = venv_python_path(&venv_dir());
        if !py.is_file() {
            return Err("ort-embedding venv 不存在，请先安装".to_string());
        }
        // worker 脚本落盘（Python 为模块旁文件；Rust 内嵌常量 spawn 前写出）
        let script = worker_script_path();
        std::fs::create_dir_all(to_long_path(ort_dir()))
            .map_err(|e| format!("worker 启动失败: {e}"))?;
        std::fs::write(to_long_path(&script), WORKER_SCRIPT_SRC.as_bytes())
            .map_err(|e| format!("worker 启动失败: {e}"))?;

        let params = json!({
            "model_path": model_path.to_string_lossy(),
            "device": self.device,
            "index_path": index_path().to_string_lossy(),
        });
        let params_path = write_params_tempfile("ortembed", &params)?;

        let mut command = Command::new(&py);
        hammy_infra::uv_env::apply_python_utf8_env(&mut command);
        command
            .arg(&script)
            .arg(&params_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // Python 对位 SUBPROCESS_KWARGS["creationflags"] = CREATE_NO_WINDOW
            command.creation_flags(hammy_engine::env::CREATE_NO_WINDOW);
        }
        let mut child = match command.spawn() {
            Ok(c) => c,
            Err(e) => {
                unlink_quiet(&params_path);
                return Err(format!("worker 启动失败: {e}"));
            }
        };
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let child = Arc::new(Mutex::new(child));
        let _registry_key = register_subprocess(&child); // 退出兜底（Python 不注销，同形）
        let err_tail: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let (tx, rx) = mpsc::channel::<Option<Value>>();
        start_reader_threads(stdout, stderr, tx, Arc::clone(&err_tail));
        *guard = Some(WorkerProc {
            child,
            stdin: Mutex::new(stdin),
            ev_rx: rx,
            err_tail,
            params_path,
            key: self.device.to_string(),
        });

        // ready 等待（Python deadline 循环对位）
        let deadline = Instant::now() + Duration::from_secs_f64(WORKER_READY_TIMEOUT_SEC);
        while Instant::now() < deadline {
            let Some(p) = guard.as_ref() else {
                return Err("worker 输出流中断".to_string());
            };
            if !child_alive(&p.child) {
                let tail = err_tail_last(&p.err_tail, 3).join("；");
                return Err(format!(
                    "worker 启动即退出: {}",
                    if tail.is_empty() { "无输出" } else { &tail }
                ));
            }
            match p.ev_rx.recv_timeout(Duration::from_millis(500)) {
                Ok(Some(ev)) => {
                    let event = ev.get("event").and_then(Value::as_str).unwrap_or("");
                    if event == "ready" {
                        // Python: actual = str(ev.get("device", ""))（显式 null → "None"）
                        let actual = match ev.get("device") {
                            None => String::new(),
                            Some(v) => jstr(Some(v)),
                        };
                        // Python: device=gpu 但实际回退 cpu 的提示
                        let note = if self.device == "gpu" && actual.to_lowercase().contains("cpu")
                        {
                            "；CUDA 不可用，已回退 CPU（fp32 模型仍可运行，速度较慢）"
                        } else {
                            ""
                        };
                        self.log(&format!(
                            "嵌入 worker 就绪（device={}，模型 {}，dim={}，加载 {}s{}）",
                            actual,
                            jstr(ev.get("file")),
                            jstr(ev.get("dim")),
                            jstr(ev.get("load_s")),
                            note,
                        ));
                        return Ok(());
                    }
                    if event == "error" {
                        return Err(ev
                            .get("message")
                            .and_then(Value::as_str)
                            .unwrap_or("worker 初始化失败")
                            .to_string());
                    }
                }
                Ok(None) => return Err("worker 输出流中断".to_string()),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("worker 输出流中断".to_string());
                }
            }
        }
        Err("worker 在 300 秒内未就绪".to_string())
    }

    /// 确保指定设备的 worker 存活并执行 `f`（Python `_ensure` + `_request` 持锁主体）。
    fn with_worker<T>(
        &self,
        f: impl FnOnce(&mut Option<WorkerProc>) -> Result<T, String>,
    ) -> Result<T, String> {
        let mut guard = WORKER.lock().unwrap_or_else(|e| e.into_inner());
        let need_spawn = match guard.as_ref() {
            None => true,
            Some(p) => p.key != self.device || !child_alive(&p.child),
        };
        if need_spawn {
            stop_locked(&mut guard);
            self.spawn_locked(&mut guard)?;
        }
        f(&mut guard)
    }

    /// 请求-应答（Python `_request` 对位；全程持 [`WORKER`] 锁）。
    fn request(
        &self,
        req: &Value,
        want_event: &str,
        timeout: f64,
        on_event: Option<&dyn Fn(&Value)>,
    ) -> Result<Value, String> {
        self.with_worker(|guard| {
            // 写请求（Python stdin.write + flush；失败 stop_worker + raise）
            let write_err: Option<String> = {
                let Some(p) = guard.as_mut() else {
                    return Err("worker 输出流中断".to_string());
                };
                let mut g = p.stdin.lock().unwrap_or_else(|e| e.into_inner());
                match g.as_mut() {
                    Some(w) => {
                        let line = serde_json::to_string(req)
                            .map_err(|e| e.to_string())
                            .unwrap_or_default();
                        w.write_all(line.as_bytes())
                            .and_then(|_| w.write_all(b"\n"))
                            .and_then(|_| w.flush())
                            .err()
                            .map(|e| e.to_string())
                    }
                    None => Some("stdin 已关闭".to_string()),
                }
            };
            if let Some(e) = write_err {
                stop_locked(guard);
                return Err(format!("worker 请求写入失败: {e}"));
            }

            let deadline = Instant::now() + Duration::from_secs_f64(timeout);
            while Instant::now() < deadline {
                // 进程退出检查
                let exited = guard
                    .as_ref()
                    .map(|p| !child_alive(&p.child))
                    .unwrap_or(true);
                if exited {
                    let tail = guard
                        .as_ref()
                        .map(|p| err_tail_last(&p.err_tail, 3).join("；"))
                        .unwrap_or_default();
                    stop_locked(guard);
                    return Err(format!(
                        "worker 已退出: {}",
                        if tail.is_empty() { "无输出" } else { &tail }
                    ));
                }
                let recv = match guard.as_ref() {
                    Some(p) => p.ev_rx.recv_timeout(Duration::from_millis(500)),
                    None => return Err("worker 输出流中断".to_string()),
                };
                match recv {
                    Ok(Some(ev)) => {
                        let event = ev.get("event").and_then(Value::as_str).unwrap_or("");
                        if event == "error" {
                            return Err(ev
                                .get("message")
                                .and_then(Value::as_str)
                                .unwrap_or("worker 错误")
                                .to_string());
                        }
                        if event == want_event {
                            return Ok(ev);
                        }
                        if let Some(cb) = on_event {
                            // Python try/except 包裹回调
                            let _ =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(&ev)));
                        }
                    }
                    Ok(None) => {
                        stop_locked(guard);
                        return Err("worker 输出流中断".to_string());
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        stop_locked(guard);
                        return Err("worker 输出流中断".to_string());
                    }
                }
            }
            stop_locked(guard);
            Err(format!(
                "worker 响应超时（{}s，等待 {}）",
                timeout as i64, want_event
            ))
        })
    }

    /// Python 对位 `build_index`（hash 一致时 worker 直接载入 npz；进度经 on_event 每 5 秒记日志）。
    pub fn build_index(&self, items: &[TagItem]) -> Result<(), String> {
        let last_t = Mutex::new(0.0f64); // Python last = {"t": 0.0}
        let on_event = |ev: &Value| {
            if ev.get("event").and_then(Value::as_str) == Some("progress") {
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(0.0);
                let done = ev.get("done").cloned().unwrap_or(Value::Null);
                let total = ev.get("total").cloned().unwrap_or(Value::Null);
                let mut last = last_t.lock().unwrap_or_else(|e| e.into_inner());
                // Python: now - last["t"] >= 5.0 or ev.get("done") == ev.get("total")
                if now - *last >= 5.0 || done == total {
                    *last = now;
                    self.log(&format!(
                        "向量索引编码中… {}/{}",
                        jstr(Some(&done)),
                        jstr(Some(&total))
                    ));
                }
            }
        };
        let texts: Vec<String> = items.iter().map(embed_text).collect();
        let req = json!({
            "op": "build",
            "hash": items_hash(items),
            "texts": texts,
        });
        let ev = self.request(&req, "built", BUILD_TIMEOUT_SEC, Some(&on_event))?;
        let cached = ev.get("cached").and_then(Value::as_bool).unwrap_or(false);
        // Python: if not ev.get("cached") and ev.get("encode_s") is not None
        let extra = if !cached && ev.get("encode_s").is_some_and(|v| !v.is_null()) {
            format!(
                "，编码 {}s",
                ev.get("encode_s").map(py_float_str).unwrap_or_default()
            )
        } else {
            String::new()
        };
        self.log(&format!(
            "向量索引就绪：{} 条（dim={}，{}{}）",
            jstr(ev.get("count")),
            jstr(ev.get("dim")),
            if cached {
                "缓存命中"
            } else {
                "全新编码"
            },
            extra,
        ));
        Ok(())
    }

    /// Python 对位 `search`：分段编码查询，返回 top-K 命中原始形态。
    pub fn search(
        &self,
        parts: &BTreeMap<String, String>,
        top_k: usize,
    ) -> Result<Vec<Value>, String> {
        // 按 ai.py 构造序（plot→tags→filename→aux）重建 JSON 对象，规范序之外的键按字典序垫底
        let mut parts_obj = serde_json::Map::new();
        for k in ["plot", "tags", "filename", "aux"] {
            if let Some(v) = parts.get(k) {
                parts_obj.insert((*k).to_string(), Value::String(v.clone()));
            }
        }
        for (k, v) in parts {
            parts_obj
                .entry(k.clone())
                .or_insert_with(|| Value::String(v.clone()));
        }
        let req = json!({
            "op": "query",
            "parts": Value::Object(parts_obj),
            "top_k": top_k as i64,
        });
        let ev = self.request(&req, "matches", QUERY_TIMEOUT_SEC, None)?;
        // Python: list(ev.get("matches", []) or [])
        Ok(ev
            .get("matches")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default())
    }
}

/// worker 事件/错误读线程；Python `_reader`/`_err_reader` 对位（stderr 保留最后 50 行）。
fn start_reader_threads(
    stdout: Option<ChildStdout>,
    stderr: Option<std::process::ChildStderr>,
    tx: mpsc::Sender<Option<Value>>,
    err_tail: Arc<Mutex<Vec<String>>>,
) {
    // Python Thread.start 失败向上抛；Rust 读线程缺位收敛为「worker 输出流中断」（不 panic）
    let _ = std::thread::Builder::new()
        .name("ort-embed-reader".to_string())
        .spawn(move || {
            pump_lines(stdout, |line| {
                let line = line.trim();
                if line.is_empty() {
                    return;
                }
                let ev = serde_json::from_str::<Value>(line)
                    .unwrap_or_else(|_| json!({"event": "log", "message": line}));
                let _ = tx.send(Some(ev));
            });
            let _ = tx.send(None);
        });
    let _ = std::thread::Builder::new()
        .name("ort-embed-err".to_string())
        .spawn(move || {
            pump_lines(stderr, |line| {
                let mut q = err_tail.lock().unwrap_or_else(|e| e.into_inner());
                let line = line.trim_end().to_string();
                q.push(line);
                if q.len() > 50 {
                    // Python: del err_tail[:-50] → 保留最后 50 行
                    let drop_n = q.len() - 50;
                    q.drain(..drop_n);
                }
            });
        });
}

/// stderr 尾部取后 n 行（保序）。
fn err_tail_last(err_tail: &Mutex<Vec<String>>, n: usize) -> Vec<String> {
    let q = err_tail.lock().unwrap_or_else(|e| e.into_inner());
    let start = q.len().saturating_sub(n);
    q[start..].to_vec()
}

// ═══ DenseProvider 实现（TermRecall 二轮召回接入） ════════════════

impl DenseProvider for OrtEmbedBackend {
    /// 构建向量索引（items 顺序即 idx）。失败以 Err 上抛，TermRecall 统一降级。
    fn build_index(&mut self, items: &[TagItem]) -> Result<(), DenseError> {
        OrtEmbedBackend::build_index(self, items).map_err(DenseError)
    }

    /// 按召回段落检索；worker 命中项 → typed [`DenseMatch`]（idx 缺失丢弃，score 缺失按 0.0）。
    fn search(
        &mut self,
        parts: &BTreeMap<String, String>,
        top_k: usize,
    ) -> Result<Vec<DenseMatch>, DenseError> {
        let matches = OrtEmbedBackend::search(self, parts, top_k).map_err(DenseError)?;
        Ok(matches
            .into_iter()
            .filter_map(|m| {
                let idx = m.get("idx").and_then(Value::as_i64)?;
                let score = m.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                Some(DenseMatch { idx, score })
            })
            .collect())
    }
}

// ═══ worker 脚本（Python `gui_app/ort_embed_worker.py` 逐字节内嵌） ═══
// 协议（stdin/stdout JSON 行）：ready → build/query → progress/built/matches；npz 索引缓存在 worker 内读写。

pub const WORKER_SCRIPT_SRC: &str = r#""""ONNX Runtime 嵌入 worker（venv 内运行）。

fp32 图输入 int64；int8_qat 图输入 int32+position_ids，按 sess.get_inputs() 签名组装。
协议（JSON 行）：← ready；→ build → progress* → built；→ query → matches
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

MODEL_FILES = {"gpu": "model.onnx", "cpu": "model_int8_qat.onnx"}
MAX_SEQ_LEN = 2048


def _emit(obj) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _pick_model_file(model_dir: Path, device: str) -> Path:
    """按设备优先选模型文件；缺文件时用另一变体兜底（fp32/int8 均可跑任意 EP）。"""
    order = [MODEL_FILES.get(device, "model.onnx"), "model.onnx", "model_int8_qat.onnx"]
    for name in order:
        p = model_dir / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"{model_dir} 下没有模型文件")


def _load(model_path: Path, device: str):
    import contextlib
    import onnxruntime as ort
    if device == "gpu":
        # 暴露 CUDA DLL 目录；ORT 的 print 警告重定向到 stderr，防污染 stdout 协议流
        with contextlib.redirect_stdout(sys.stderr):
            try:
                ort.preload_dlls()
            except Exception:
                pass
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                 if device == "gpu" else ["CPUExecutionProvider"])
    path = _pick_model_file(model_path, device)
    sess = ort.InferenceSession(str(path), so, providers=providers)
    return sess, path


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as f:
        params = json.load(f)
    model_path = Path(str(params["model_path"]))
    device = "gpu" if str(params.get("device", "")).lower() == "gpu" else "cpu"
    index_path = str(params.get("index_path", "") or "")
    batch = 32

    t0 = time.time()
    try:
        sess, model_file = _load(model_path, device)
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(model_path / "tokenizer.json"))
        tok.enable_truncation(max_length=MAX_SEQ_LEN)
    except Exception as e:
        _emit({"event": "error", "message": f"模型加载失败: {e}"})
        return

    # 图签名 → 输入组装（fp32: int64；int8_qat: int32 + position_ids）
    dtypes = {i.name: (np.int32 if "int32" in i.type else np.int64)
              for i in sess.get_inputs()}
    # 句向量输出按名取；无名时取末位（ST 导出最终输出在末位）
    out_names = [o.name for o in sess.get_outputs()]
    out_idx = (out_names.index("sentence_embedding")
               if "sentence_embedding" in out_names else len(out_names) - 1)
    out_name = out_names[out_idx]

    def _encode(texts):
        """文本列表 → [B, dim] 归一化嵌入矩阵（Gemma 编码自带 BOS，pad id = 0）。"""
        texts = list(texts)
        encs = tok.encode_batch(texts)
        B = len(encs)
        S = max((len(e.ids) for e in encs), default=1)
        ids = np.zeros((B, S), dtype=np.int64)
        mask = np.zeros((B, S), dtype=np.int64)
        for i, e in enumerate(encs):
            L = len(e.ids)
            ids[i, :L] = e.ids
            mask[i, :L] = 1
        feeds = {}
        for name, dt in dtypes.items():
            if name == "position_ids":
                feeds[name] = np.tile(np.arange(S, dtype=dt), (B, 1))
            elif name == "attention_mask":
                feeds[name] = mask.astype(dt)
            elif name == "input_ids":
                feeds[name] = ids.astype(dt)
            else:  # 未知输入（如 token_type_ids）：全零占位
                feeds[name] = np.zeros((B, S), dtype=dt)
        out = sess.run([out_name], feeds)[0].astype(np.float32)
        n = np.linalg.norm(out, axis=1, keepdims=True)
        np.maximum(n, 1e-12, out=n)
        return out / n

    try:
        dim = int(_encode(["预热"]).shape[1])  # 预热编码：验证管线 + 取输出维度
    except Exception as e:
        _emit({"event": "error", "message": f"预热编码失败: {e}"})
        return
    actual = "cuda" if "CUDAExecutionProvider" in sess.get_providers() else "cpu"
    _emit({"event": "ready", "dim": dim, "device": actual, "file": model_file.name,
           "load_s": round(time.time() - t0, 1)})

    # 缓存键带模型文件名，换变体后旧索引不误命中
    model_key = f"{model_path.as_posix()}|{model_file.name}"

    state = {"hash": None, "mat": None, "count": 0}

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            _emit({"event": "error", "message": "无法解析的请求行"})
            continue
        op = req.get("op")

        if op == "build":
            h = str(req.get("hash", "") or "")
            texts = list(req.get("texts", []) or [])
            mat, cached, encode_s = None, False, None
            if index_path and h and Path(index_path).is_file():
                try:
                    z = np.load(index_path, allow_pickle=False)
                    if str(z["hash"]) == h and str(z["model"]) == model_key:
                        v = z["vectors"]
                        if v.shape[0] == len(texts):
                            mat = v.astype("float32")
                            cached = True
                except Exception:
                    mat = None
            if mat is None:
                try:
                    chunks = []
                    total = len(texts)
                    t_enc = time.perf_counter()
                    for i in range(0, total, batch):
                        chunks.append(_encode(texts[i:i + batch]))
                        _emit({"event": "progress", "done": min(i + batch, total),
                               "total": total})
                    encode_s = round(time.perf_counter() - t_enc, 2)
                    if chunks:
                        mat = np.vstack(chunks).astype("float32")
                    else:
                        mat = np.zeros((0, max(dim, 1)), dtype="float32")
                    if index_path and h:
                        try:
                            Path(index_path).parent.mkdir(parents=True, exist_ok=True)
                            np.savez_compressed(index_path,
                                                vectors=mat.astype("float16"),
                                                hash=np.str_(h), model=np.str_(model_key))
                        except Exception as e:
                            _emit({"event": "warn",
                                   "message": f"索引缓存写入失败: {e}"})
                except Exception as e:
                    _emit({"event": "error", "message": f"索引编码失败: {e}"})
                    continue
            state["hash"], state["mat"] = h, mat
            state["count"] = int(mat.shape[0]) if mat is not None else 0
            _emit({"event": "built", "count": state["count"],
                   "dim": int(mat.shape[1]) if mat is not None and mat.size else dim,
                   "cached": cached, "encode_s": encode_s})
            continue

        if op == "query":
            parts = dict(req.get("parts", {}) or {})
            k = max(1, int(req.get("top_k") or 64))
            if state["mat"] is None or not state["mat"].size:
                _emit({"event": "matches", "matches": []})
                continue
            segs = [(n, t) for n, t in parts.items() if t]
            if not segs:
                _emit({"event": "matches", "matches": []})
                continue
            try:
                q = _encode([t for _, t in segs])
                sims = q @ state["mat"].T                      # (S, N)
                best_seg = np.argmax(sims, axis=0)
                best = sims[best_seg, np.arange(sims.shape[1])]
                order = np.argsort(-best)[:k]
                matches = [{"idx": int(i), "score": round(float(best[i]), 4),
                            "seg": segs[int(best_seg[i])][0]} for i in order]
                _emit({"event": "matches", "matches": matches})
            except Exception as e:
                _emit({"event": "error", "message": f"查询失败: {e}"})
            continue

        _emit({"event": "error", "message": f"未知操作: {op}"})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        try:
            _emit({"event": "error", "message": f"worker 异常退出: {e}"})
        except Exception:
            pass
        sys.exit(1)
"#;

// ═══ 命令编排层（Python `api_mixins/experimental.py` rag_vec 段对位） ════

fn push_log(msg: &str, level: &str) {
    crate::services::llama_cpp::push_log(msg, level);
}

fn rag_log() -> impl Fn(&str) + Send + Sync + use<> {
    |m: &str| push_log(m, "info")
}

/// 获取向量检索模块状态与启用状态（Python `get_rag_vec_status`）。
pub fn get_rag_vec_status(exp: Option<&Value>) -> Value {
    let exp = match exp {
        Some(e) => e.clone(),
        None => crate::services::config_store::load_config()
            .unwrap_or(json!({}))
            .get("experimental")
            .cloned()
            .unwrap_or(json!({})),
    };
    let mut status = get_status();
    // Python: bool(exp.get("rag_vec_enabled", False))——真值链（非 0/非空均为真）
    status["enabled"] = json!(exp
        .get("rag_vec_enabled")
        .map(|v| truthy(Some(v)))
        .unwrap_or(false));
    // Python 对位：缺省键各自取默认值参与转换；任一转换失败双双回落 (0.45, 20)
    let th_raw = exp
        .get("rag_vec_threshold")
        .cloned()
        .unwrap_or_else(|| json!(0.45));
    let tn_raw = exp
        .get("rag_vec_top_n")
        .cloned()
        .unwrap_or_else(|| json!(20));
    let (threshold, top_n) = (|| -> Option<(f64, i64)> {
        Some((
            match &th_raw {
                Value::Number(n) => n.as_f64()?,
                Value::Bool(b) => f64::from(*b),
                Value::String(s) => s.trim().parse::<f64>().ok()?,
                _ => return None,
            },
            match &tn_raw {
                Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64))?,
                Value::Bool(b) => i64::from(*b),
                Value::String(s) => s.trim().parse::<i64>().ok()?,
                _ => return None,
            },
        ))
    })()
    .unwrap_or((0.45, 20));
    status["cfg"] = json!({
        "device": exp.get("rag_vec_device").and_then(Value::as_str).unwrap_or(""),
        "threshold": threshold,
        "top_n": top_n,
    });
    status
}

/// 向量检索安装选项：运行设备（按 GPU 检测推荐）+ PyPI 镜像。
pub fn get_rag_vec_mirrors() -> Value {
    let mut info = crate::services::installer::get_mirror_groups(&["pypi"]);
    let gpu = hammy_infra::gpu::detect_gpu();
    info["gpu"] = serde_json::to_value(&gpu).unwrap_or(Value::Null);
    let has_gpu = gpu.has_nvidia;
    // onnxruntime-gpu 需 CUDA 13 驱动（≥580）
    let rec = if has_gpu && gpu.recommended == "cu132" {
        "gpu"
    } else {
        "cpu"
    };
    let gpu_desc = if has_gpu && rec == "cpu" {
        format!(
            "检测到驱动支持 CUDA {}，GPU 版需 ≥580：请升级驱动，或选择 CPU 版",
            if gpu.cuda_max.is_empty() {
                "?"
            } else {
                &gpu.cuda_max
            }
        )
    } else if has_gpu {
        "N 卡加速，约 1.27GB".to_string()
    } else {
        "未检测到 NVIDIA 显卡".to_string()
    };
    info["devices"] = json!([
        {"id": "gpu", "name": "GPU（fp32 模型）", "desc": gpu_desc,
         "recommended": rec == "gpu"},
        {"id": "cpu", "name": "CPU（int8 模型）", "desc": "约 345MB",
         "recommended": rec == "cpu"},
    ]);
    info
}

/// 安装向量检索依赖（uv + venv + onnxruntime + 所选设备的模型文件）。
pub fn install_rag_vec(device: &str, site: &str) -> Value {
    let Some(_g) = crate::services::gates::try_install_lock() else {
        return json!({"ok": false, "error": "已有模块正在安装，请等待完成后再试"});
    };
    crate::services::gates::install_stop().reset();
    let stop_ref: Arc<AtomicCancel> = Arc::clone(crate::services::gates::install_stop());
    let uv = UvEnv::new(&app_root());
    let r = install_dependencies(
        &uv,
        &Downloader::new(),
        crate::services::gates::download_controls(),
        device,
        site,
        Some(Arc::new(rag_log())),
        Some(stop_ref),
        EVENT_PUSH.read().unwrap().clone(),
    );
    if r.get("ok").and_then(Value::as_bool) == Some(true) {
        // Python `_auto_clean_uv_cache`
        let _ = uv.clean_uv_cache(Some(&rag_log()));
    }
    crate::services::gates::install_stop().reset();
    r
}

/// 删除 ort-embedding 模块（venv + 模型 + 索引缓存）。
pub fn remove_rag_vec() -> Value {
    let Some(_g) = crate::services::gates::try_install_lock() else {
        return json!({"ok": false, "error": "已有模块正在安装，请等待完成后再卸载"});
    };
    remove_ort_embedding()
}

/// 停止嵌入后台进程，释放显存/内存；下次向量检索自动重启。
pub fn stop_rag_vec() -> Value {
    stop_worker();
    json!({
        "ok": true,
        "message": "已停止嵌入后台进程",
        "worker_running": get_status().get("worker_running").cloned().unwrap_or(Value::Null),
    })
}

static EVENT_PUSH: std::sync::RwLock<Option<EventPush>> = std::sync::RwLock::new(None);

/// rag_vec 编排层事件推送（安装进度经 installDependencies 内部 steps）。
pub fn set_event_push(push: Option<EventPush>) {
    *EVENT_PUSH.write().unwrap() = push;
}

// ═══ 测试 ═══════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::test_util::test_lock;
    use crate::services::workspace_paths::set_workspace_root_for_tests;
    use crate::services::workspace_store::reset_for_tests;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hammy_ort_{name}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn set_roots(ws: PathBuf, app: PathBuf) {
        set_workspace_root_for_tests(ws);
        reset_for_tests();
        crate::services::env::set_app_root_for_tests(app);
    }

    struct WorkerGuard;
    impl WorkerGuard {
        fn new() -> Self {
            stop_worker();
            Self
        }
    }
    impl Drop for WorkerGuard {
        fn drop(&mut self) {
            stop_worker();
        }
    }

    fn find_python() -> Option<String> {
        let path_var = std::env::var("PATH").unwrap_or_default();
        crate::services::env::find_in_path("python", &path_var)
    }

    // ── 常量表 ──

    /// 常量表逐值锁定（与 Python :29-49 对照）。
    #[test]
    fn constants_table_locked() {
        assert_eq!(EMBED_REPO, "DoremySL/embeddinggemma-300m-ort");
        assert_eq!(EMBED_TITLE, "EmbeddingGemma-300m");
        assert_eq!(
            VARIANT_FILES_GPU,
            &["model.onnx", "model.onnx_data", "tokenizer.json"]
        );
        assert_eq!(
            VARIANT_FILES_CPU,
            &["model_int8_qat.onnx", "tokenizer.json"]
        );
        assert_eq!(variant_files("gpu"), VARIANT_FILES_GPU);
        assert_eq!(variant_files("cpu"), VARIANT_FILES_CPU);
        assert_eq!(variant_model("gpu"), "model.onnx");
        assert_eq!(variant_model("cpu"), "model_int8_qat.onnx");
        assert_eq!(variant_label("gpu"), "GPU · fp32");
        assert_eq!(variant_label("cpu"), "CPU · int8");
        assert_eq!(INSTALL_TIMEOUT_SEC, 1800.0);
        assert_eq!(WORKER_READY_TIMEOUT_SEC, 300.0);
        assert_eq!(BUILD_TIMEOUT_SEC, 14400.0);
        assert_eq!(QUERY_TIMEOUT_SEC, 180.0);
    }

    /// WORKER_SCRIPT_SRC 与 Python 仓库文件逐字节一致（MD5 锁定，防止手抄漂移）。
    #[test]
    fn worker_script_matches_python_source() {
        const GOLDEN_MD5: &str = "04e264de10d2047a33c1a7b01c807df3";
        let mut h = md5::Md5::new();
        h.update(WORKER_SCRIPT_SRC.as_bytes());
        assert_eq!(format!("{:x}", h.finalize()), GOLDEN_MD5);
        // 关键行抽查（黄金 MD5 漂移时的可读失败信息）
        assert!(WORKER_SCRIPT_SRC.starts_with("\"\"\"ONNX Runtime 嵌入 worker（venv 内运行）。"));
        assert!(WORKER_SCRIPT_SRC
            .contains("MODEL_FILES = {\"gpu\": \"model.onnx\", \"cpu\": \"model_int8_qat.onnx\"}"));
        assert!(WORKER_SCRIPT_SRC.contains("np.savez_compressed(index_path,"));
        assert!(WORKER_SCRIPT_SRC.contains("vectors=mat.astype(\"float16\"),"));
        assert!(WORKER_SCRIPT_SRC.contains("hash=np.str_(h), model=np.str_(model_key))"));
        assert!(WORKER_SCRIPT_SRC.contains("MODEL_FILES.get(device, \"model.onnx\")"));
        assert!(WORKER_SCRIPT_SRC.ends_with("sys.exit(1)\n"));
    }

    // ── 路径派生 ──

    #[test]
    fn path_layout() {
        let _g = test_lock();
        let app = temp("layout_app");
        set_roots(temp("layout_ws"), app.clone());
        assert_eq!(ort_dir(), app.join("ort-embedding"));
        assert_eq!(venv_dir(), app.join("ort-embedding").join("venv"));
        assert_eq!(model_dir(), app.join("ort-embedding").join("models"));
        assert_eq!(
            index_path(),
            app.join("ort-embedding").join("index_cache.npz")
        );
        assert_eq!(
            worker_script_path(),
            app.join("ort-embedding").join("ort_embed_worker.py")
        );
        // 作者/仓库 布局（EMBED_REPO.split("/", 1)[1]）
        assert_eq!(
            repo_dir(),
            app.join("ort-embedding")
                .join("models")
                .join("DoremySL")
                .join("embeddinggemma-300m-ort")
        );
    }

    // ── _norm_device ──

    #[test]
    fn norm_device_cases() {
        // Python: "cpu" if str(value or "").strip().lower() == "cpu" else "gpu"
        assert_eq!(norm_device("cpu"), "cpu");
        assert_eq!(norm_device("CPU"), "cpu");
        assert_eq!(norm_device(" Cpu "), "cpu");
        assert_eq!(norm_device(""), "gpu");
        assert_eq!(norm_device("gpu"), "gpu");
        assert_eq!(norm_device("cuda"), "gpu");
        assert_eq!(norm_device("nvidia"), "gpu");
    }

    // ── variant_complete / installed_variant（伪造布局） ──

    #[test]
    fn variant_complete_and_installed_variant() {
        let _g = test_lock();
        let app = temp("variant_app");
        set_roots(temp("variant_ws"), app.clone());
        let repo = repo_dir();
        std::fs::create_dir_all(&repo).unwrap();

        // 全缺
        assert!(!variant_complete("gpu"));
        assert!(!variant_complete("cpu"));
        assert!(installed_variant().is_none());

        // cpu 变体齐 → installed cpu
        for f in VARIANT_FILES_CPU {
            std::fs::write(repo.join(f), b"x").unwrap();
        }
        assert!(variant_complete("cpu"));
        assert!(!variant_complete("gpu"));
        assert_eq!(installed_variant(), Some("cpu"));

        // gpu 变体也齐 → gpu 优先（Python for v in ("gpu", "cpu")）
        for f in VARIANT_FILES_GPU {
            std::fs::write(repo.join(f), b"x").unwrap();
        }
        assert_eq!(installed_variant(), Some("gpu"));
    }

    // ── _ort_flavor 分支 ──

    #[test]
    fn ort_flavor_branches() {
        let _g = test_lock();
        let app = temp("flavor_app");
        set_roots(temp("flavor_ws"), app.clone());
        let vd = venv_dir();

        // 无 venv → ""
        assert_eq!(ort_flavor(), "");

        // Windows 布局 Lib/site-packages：onnxruntime_gpu → "gpu"
        let sp = vd.join("Lib").join("site-packages");
        std::fs::create_dir_all(sp.join("onnxruntime_gpu-1.20.0.dist-info")).unwrap();
        assert_eq!(ort_flavor(), "gpu");
        std::fs::remove_dir_all(vd.join("Lib")).unwrap();

        // Lib/site-packages：onnxruntime → "cpu"
        let sp = vd.join("Lib").join("site-packages");
        std::fs::create_dir_all(sp.join("onnxruntime-1.20.0.dist-info")).unwrap();
        assert_eq!(ort_flavor(), "cpu");
        std::fs::remove_dir_all(vd.join("Lib")).unwrap();

        // POSIX 布局 lib/python3.11/site-packages（glob 排序后探测）
        let sp = vd.join("lib").join("python3.11").join("site-packages");
        std::fs::create_dir_all(sp.join("onnxruntime_gpu-1.20.0.dist-info")).unwrap();
        assert_eq!(ort_flavor(), "gpu");

        // 同 venv 两个 python 目录：序不影响（先查 gpu 再查 cpu）
        std::fs::remove_dir_all(sp.join("onnxruntime_gpu-1.20.0.dist-info")).unwrap();
        std::fs::create_dir_all(sp.join("onnxruntime-1.21.0.dist-info")).unwrap();
        assert_eq!(ort_flavor(), "cpu");

        // 空目录 → ""
        std::fs::remove_dir_all(sp.join("onnxruntime-1.21.0.dist-info")).unwrap();
        assert_eq!(ort_flavor(), "");
    }

    // ── get_status 键序 ──

    #[test]
    fn get_status_key_order_and_layout() {
        let _wg = WorkerGuard::new();
        let _g = test_lock();
        let app = temp("status_app");
        set_roots(temp("status_ws"), app.clone());

        // 全空：未安装形态（键序锁定）
        let st = get_status();
        let keys: Vec<&str> = st.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            [
                "dir_exists",
                "venv_exists",
                "model_exists",
                "ready",
                "dir_path",
                "model_dir_path",
                "worker_running",
                "variant",
                "ort_flavor",
                "device_match",
                "model_title",
                "repo",
            ]
        );
        assert_eq!(st["dir_exists"], false);
        assert_eq!(st["venv_exists"], false);
        assert_eq!(st["model_exists"], false);
        assert_eq!(st["ready"], false);
        assert_eq!(st["dir_path"], ort_dir().to_string_lossy().to_string());
        assert_eq!(
            st["model_dir_path"],
            model_dir().to_string_lossy().to_string()
        );
        assert_eq!(st["worker_running"], false);
        assert_eq!(st["variant"], "");
        assert_eq!(st["ort_flavor"], "");
        assert_eq!(st["device_match"], false);
        assert_eq!(st["model_title"], "EmbeddingGemma-300m");
        assert_eq!(st["repo"], "DoremySL/embeddinggemma-300m-ort");

        // 伪造布局：venv + cpu 变体 + onnxruntime（flavor=cpu，device_match=true）
        std::fs::create_dir_all(venv_dir().join("Scripts")).unwrap();
        std::fs::write(venv_python_path(&venv_dir()), b"py").unwrap();
        let repo = repo_dir();
        std::fs::create_dir_all(&repo).unwrap();
        for f in VARIANT_FILES_CPU {
            std::fs::write(repo.join(f), b"x").unwrap();
        }
        let sp = venv_dir().join("Lib").join("site-packages");
        std::fs::create_dir_all(sp.join("onnxruntime-1.20.0.dist-info")).unwrap();
        let st = get_status();
        assert_eq!(st["dir_exists"], true);
        assert_eq!(st["venv_exists"], true);
        assert_eq!(st["model_exists"], true);
        assert_eq!(st["ready"], true);
        assert_eq!(st["variant"], "cpu");
        assert_eq!(st["ort_flavor"], "cpu");
        assert_eq!(st["device_match"], true);
    }

    // ── _items_hash / _embed_text 黄金串 ──

    #[test]
    fn items_hash_golden() {
        // Python 参考值：hashlib.md5(json.dumps(items, ensure_ascii=False).encode()).hexdigest()
        // [] → "[]"
        assert_eq!(py_json_dumps(&[]), "[]");
        assert_eq!(items_hash(&[]), "d751713988987e9331980363e24189ce");
        // 转义：json.dumps 对 " \ n 的转义 + 默认分隔符 ", " / ": "
        let esc = vec![TagItem {
            keyword: "a\"b\\c\nd".to_string(),
            description: "x  y".to_string(),
            related: String::new(),
            group: String::new(),
        }];
        assert_eq!(
            py_json_dumps(&esc),
            "[{\"keyword\": \"a\\\"b\\\\c\\nd\", \"description\": \"x  y\", \"related\": \"\", \"group\": \"\"}]"
        );
        assert_eq!(items_hash(&esc), "004b5aa67a8841343599208ca0c3eebd");
        // 双条目（中文原样、非 ASCII 不转义）
        let two = vec![
            TagItem {
                keyword: "少女".to_string(),
                description: "清纯".to_string(),
                related: "JK、学生".to_string(),
                group: String::new(),
            },
            TagItem {
                keyword: String::new(),
                description: "d".to_string(),
                related: "r".to_string(),
                group: String::new(),
            },
        ];
        assert_eq!(
            py_json_dumps(&two),
            "[{\"keyword\": \"少女\", \"description\": \"清纯\", \"related\": \"JK、学生\", \"group\": \"\"}, {\"keyword\": \"\", \"description\": \"d\", \"related\": \"r\", \"group\": \"\"}]"
        );
        assert_eq!(items_hash(&two), "037a152da652af371f4016c9b0048329");
    }

    #[test]
    fn embed_text_golden() {
        // Python 参考值（f-string + strip("：")/strip() 语义）
        let it = |k: &str, d: &str, r: &str| TagItem {
            keyword: k.to_string(),
            description: d.to_string(),
            related: r.to_string(),
            group: String::new(),
        };
        assert_eq!(
            embed_text(&it("少女", "清纯", "JK、学生")),
            "少女：清纯。关联词：JK、学生"
        );
        // keyword 空 → base = "：d".strip("：") = "d"
        assert_eq!(embed_text(&it("", "d", "r")), "d。关联词：r");
        // related 空 → 仅 base
        assert_eq!(embed_text(&it("a", "", "")), "a");
        // base 空 → 仅 related
        assert_eq!(embed_text(&it("", "", "r")), "r");
        // keyword 尾冒号被剥（strip 两端全部 "："）
        assert_eq!(embed_text(&it("a：", "", "")), "a");
        // related 纯空白 → 视为空（Python str.strip() 真值）
        assert_eq!(embed_text(&it("a", "b", "   ")), "a：b");
        // 全空 → ""
        assert_eq!(embed_text(&it("", "", "")), "");
    }

    // ── 下载 / 安装 / 删除 ──

    type HttpHandler = Box<
        dyn Fn(
                &hammy_infra::downloader::HttpRequest,
            ) -> Result<
                hammy_infra::downloader::HttpResponse,
                hammy_infra::downloader::HttpSeamError,
            > + Send
            + Sync,
    >;

    struct MockHttp {
        handler: HttpHandler,
    }

    impl hammy_infra::downloader::Http for MockHttp {
        fn urlopen(
            &self,
            req: &hammy_infra::downloader::HttpRequest,
            _timeout: u64,
        ) -> Result<hammy_infra::downloader::HttpResponse, hammy_infra::downloader::HttpSeamError>
        {
            (self.handler)(req)
        }
    }

    fn body_resp(body: &[u8]) -> hammy_infra::downloader::HttpResponse {
        hammy_infra::downloader::HttpResponse {
            status: 200,
            headers: vec![("Content-Length".to_string(), body.len().to_string())],
            reader: Box::new(std::io::Cursor::new(body.to_vec())),
        }
    }

    fn mock_downloader(handler: HttpHandler) -> Downloader {
        let http: Arc<dyn hammy_infra::downloader::Http> = Arc::new(MockHttp { handler });
        Downloader::with_http(http)
            .with_sleep(
                Arc::new(|_cancel: Option<&dyn CancelFlag>, _secs: f64| Ok(()))
                    as hammy_infra::downloader::SleepFn,
            )
            .with_disk_free(Arc::new(|_| Some(u64::MAX / 2)))
    }

    #[test]
    fn download_model_busy_and_complete() {
        let _g = test_lock();
        let app = temp("dm_app");
        set_roots(temp("dm_ws"), app.clone());
        let dl = Downloader::default();
        let mgr = DownloadManager::new();

        // busy：占坑后返回 busy dict
        assert!(mgr.begin_download());
        let r = download_model(&dl, &mgr, "gpu", None, None, None);
        assert_eq!(
            r.to_string(),
            r#"{"ok":false,"busy":true,"error":"已有下载任务进行中，请稍后再试"}"#
        );
        mgr.end_download();

        // variant_complete 早退 → {"ok": true, "downloaded": 0, "message": "模型已安装"}
        let repo = repo_dir();
        std::fs::create_dir_all(&repo).unwrap();
        for f in VARIANT_FILES_GPU {
            std::fs::write(repo.join(f), b"x").unwrap();
        }
        let r = download_model(&dl, &mgr, "gpu", None, None, None);
        assert_eq!(
            r.to_string(),
            r#"{"ok":true,"downloaded":0,"message":"模型已安装"}"#
        );
    }

    #[test]
    fn download_model_tiny_end_to_end() {
        let _g = test_lock();
        let app = temp("dt_app");
        set_roots(temp("dt_ws"), app.clone());
        let tree = json!(VARIANT_FILES_GPU
            .iter()
            .map(|f| json!({"path": f, "size": 3, "type": "blob"}))
            .collect::<Vec<_>>());
        let dl = mock_downloader(Box::new(move |req| {
            if req.url.contains("repo/files") {
                return Ok(body_resp(serde_json::to_vec(&tree).unwrap().as_slice()));
            }
            if let Some(name) = req.url.rsplit('/').next() {
                if VARIANT_FILES_GPU.contains(&name) {
                    return Ok(body_resp(b"abc"));
                }
            }
            Err(hammy_infra::downloader::HttpSeamError::Net(format!(
                "mock 未处理: {}",
                req.url
            )))
        }));
        let mgr = DownloadManager::new();
        let r = download_model(&dl, &mgr, "gpu", None, None, None);
        assert_eq!(r["ok"], true, "result: {r}");
        assert_eq!(r["downloaded"], 3);
        assert_eq!(r["device"], "gpu");
        // 落盘布局：models/DoremySL/embeddinggemma-300m-ort/
        assert!(repo_dir().join("model.onnx").is_file());
        assert!(repo_dir().join("tokenizer.json").is_file());
    }

    /// 安装取消路径：假 uv.exe（不触网）+ 预置取消 → 步骤 1 后取消返回。
    #[test]
    fn install_cancelled_early() {
        let _wg = WorkerGuard::new();
        let _g = test_lock();
        let app = temp("ic_app");
        set_roots(temp("ic_ws"), app.clone());
        std::fs::create_dir_all(app.join("UV-Tool")).unwrap();
        std::fs::write(app.join("UV-Tool").join("uv.exe"), b"fake uv").unwrap();
        let uv = UvEnv::new(&app);
        let dl = Downloader::default();
        let mgr = DownloadManager::new();
        let stop = Arc::new(AtomicCancel::new());
        stop.cancel();
        let r = install_dependencies(&uv, &dl, &mgr, "gpu", "sjtu", None, Some(stop), None);
        assert_eq!(r["ok"], false);
        assert_eq!(r["cancelled"], true);
        assert_eq!(r["error"], "安装已取消");
    }

    /// 设备名归一 + 镜像回退 + 假 uv 报「创建虚拟环境失败」（不触网）。
    #[test]
    fn install_unknown_site_falls_back_and_venv_fails_with_fake_uv() {
        let _wg = WorkerGuard::new();
        let _g = test_lock();
        let app = temp("iu_app");
        set_roots(temp("iu_ws"), app.clone());
        std::fs::create_dir_all(app.join("UV-Tool")).unwrap();
        std::fs::write(app.join("UV-Tool").join("uv.exe"), b"fake uv").unwrap();
        let uv = UvEnv::new(&app);
        let dl = Downloader::default();
        let mgr = DownloadManager::new();
        let r = install_dependencies(&uv, &dl, &mgr, "weird", "unknown-site", None, None, None);
        // 假 uv 无法创建 venv → 报「创建虚拟环境失败」（证明步骤 1 走默认镜像回退成功）
        assert!(
            r["error"]
                .as_str()
                .map(|s| s.starts_with("创建虚拟环境失败"))
                .unwrap_or(false),
            "r: {r}"
        );
    }

    #[test]
    fn remove_ort_embedding_paths_and_config_reset() {
        let _wg = WorkerGuard::new();
        let _g = test_lock();
        let app = temp("rm_app");
        set_roots(temp("rm_ws"), app.clone());
        std::fs::create_dir_all(venv_dir()).unwrap();
        std::fs::write(ort_dir().join("keep.txt"), b"x").unwrap();
        // 预置设备配置
        update_config(|c| {
            let exp = c
                .entry("experimental".to_string())
                .or_insert_with(|| json!({}));
            if let Some(m) = exp.as_object_mut() {
                m.insert("rag_vec_enabled".to_string(), json!(true));
                m.insert("rag_vec_device".to_string(), json!("gpu"));
            }
            Mutate::Modified
        })
        .unwrap();
        reset_for_tests();

        let r = remove_ort_embedding();
        assert_eq!(r["ok"], true);
        assert_eq!(r["message"], "已删除 ort-embedding 文件夹");
        assert!(!ort_dir().exists());
        // experimental 段复位
        let cfg = crate::services::config_store::load_config().unwrap();
        assert_eq!(cfg["experimental"]["rag_vec_enabled"], false);
        assert_eq!(cfg["experimental"]["rag_vec_device"], "");

        let r = remove_ort_embedding();
        assert_eq!(r["ok"], true);
        assert_eq!(r["message"], "目录不存在，无需删除");
    }

    // ── worker 存活判定 / 停止（mock 子进程注入） ──

    /// 用 mock 子进程构造 WorkerProc（对位测试 _is_worker_alive/stop_worker）。
    fn spawn_mock_worker(py: &str, script: &str, key: &str) -> WorkerProc {
        let mut cmd = Command::new(py);
        cmd.args(["-c", script])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(hammy_engine::env::CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn().expect("mock worker spawn");
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let child = Arc::new(Mutex::new(child));
        let registry_key = register_subprocess(&child);
        let _ = registry_key; // 挂入注册表（退出兜底），测试结束随 stop_worker 回收
        let params_path = std::env::temp_dir().join(format!(
            "ortembed_test_{}_{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&params_path, b"{}").unwrap();
        let (tx, rx) = mpsc::channel::<Option<Value>>();
        let err_tail: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        start_reader_threads(stdout, stderr, tx, Arc::clone(&err_tail));
        WorkerProc {
            child,
            stdin: Mutex::new(stdin),
            ev_rx: rx,
            err_tail,
            params_path,
            key: key.to_string(),
        }
    }

    const MOCK_ECHO_WORKER: &str = concat!(
        "import sys, json\n",
        "print(json.dumps({'event': 'ready', 'dim': 3, 'device': 'cpu', 'file': 'mock.onnx', 'load_s': 0.1}), flush=True)\n",
        "for line in sys.stdin:\n",
        "    line = line.strip()\n",
        "    if not line:\n",
        "        continue\n",
        "    req = json.loads(line)\n",
        "    if req.get('op') == 'query':\n",
        "        print(json.dumps({'event': 'matches', 'matches': [{'idx': 1, 'score': 0.9, 'seg': 'kw'}]}), flush=True)\n",
        "    elif req.get('op') == 'build':\n",
        "        print(json.dumps({'event': 'progress', 'done': 1, 'total': 1}), flush=True)\n",
        "        print(json.dumps({'event': 'built', 'count': 1, 'dim': 3, 'cached': False, 'encode_s': 0.5}), flush=True)\n",
    );

    /// is_worker_alive / stop_worker / get_status.worker_running（mock 进程）。
    #[test]
    fn worker_alive_and_stop() {
        let _wg = WorkerGuard::new();
        let _g = test_lock();
        let Some(py) = find_python() else {
            eprintln!("系统无 python，跳过");
            return;
        };
        assert!(!is_worker_alive());
        let proc = spawn_mock_worker(&py, MOCK_ECHO_WORKER, "cpu");
        let params_path = proc.params_path.clone();
        *WORKER.lock().unwrap_or_else(|e| e.into_inner()) = Some(proc);
        assert!(is_worker_alive());
        let st = get_status();
        assert_eq!(st["worker_running"], true);
        stop_worker();
        assert!(!is_worker_alive());
        // stop_worker 清理 params 临时文件
        assert!(!params_path.exists());
    }

    /// request 协议：query → matches；错误事件 → Err(message)。
    #[test]
    fn backend_query_and_error_via_mock_worker() {
        let _wg = WorkerGuard::new();
        let _g = test_lock();
        let Some(py) = find_python() else {
            eprintln!("系统无 python，跳过");
            return;
        };
        set_roots(temp("bq_ws"), temp("bq_app"));

        let backend = OrtEmbedBackend::new("cpu", None);
        let proc = spawn_mock_worker(&py, MOCK_ECHO_WORKER, "cpu");
        *WORKER.lock().unwrap_or_else(|e| e.into_inner()) = Some(proc);

        let mut parts = BTreeMap::new();
        parts.insert("kw".to_string(), "少女".to_string());
        parts.insert("desc".to_string(), String::new()); // 空段被 worker 剔除
        let matches = backend.search(&parts, 5).expect("query 应成功");
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0]["idx"], 1);
        assert_eq!(matches[0]["score"], 0.9);
        assert_eq!(matches[0]["seg"], "kw");

        // build 协议：progress 事件经 on_event（日志节流）→ built
        let items = vec![TagItem {
            keyword: "少女".to_string(),
            description: "清纯".to_string(),
            related: "JK、学生".to_string(),
            group: String::new(),
        }];
        backend.build_index(&items).expect("build 应成功");

        // 错误事件 → Err(message)
        let err_worker = concat!(
            "import sys, json\n",
            "print(json.dumps({'event': 'ready', 'dim': 3}), flush=True)\n",
            "for line in sys.stdin:\n",
            "    line = line.strip()\n",
            "    if not line:\n",
            "        continue\n",
            "    print(json.dumps({'event': 'error', 'message': '查询失败: mock'}), flush=True)\n",
        );
        stop_worker();
        let proc = spawn_mock_worker(&py, err_worker, "cpu");
        *WORKER.lock().unwrap_or_else(|e| e.into_inner()) = Some(proc);
        let err = backend.search(&parts, 5).unwrap_err();
        assert_eq!(err, "查询失败: mock");
    }

    /// DenseProvider 实现（mock worker 端到端小样本）。
    #[test]
    fn dense_provider_impl_end_to_end() {
        let _wg = WorkerGuard::new();
        let _g = test_lock();
        let Some(py) = find_python() else {
            eprintln!("系统无 python，跳过");
            return;
        };
        set_roots(temp("dp_ws"), temp("dp_app"));

        let mut backend = OrtEmbedBackend::new("cpu", None);
        let proc = spawn_mock_worker(&py, MOCK_ECHO_WORKER, "cpu");
        *WORKER.lock().unwrap_or_else(|e| e.into_inner()) = Some(proc);

        let items = vec![
            TagItem {
                keyword: "少女".to_string(),
                description: "清纯".to_string(),
                related: "JK、学生".to_string(),
                group: String::new(),
            },
            TagItem {
                keyword: "猫".to_string(),
                description: "cat".to_string(),
                related: String::new(),
                group: String::new(),
            },
        ];
        DenseProvider::build_index(&mut backend, &items).expect("dense build");
        let mut parts = BTreeMap::new();
        parts.insert("kw".to_string(), "少女".to_string());
        let ms = DenseProvider::search(&mut backend, &parts, 5).expect("dense search");
        assert_eq!(ms.len(), 1);
        assert_eq!(ms[0].idx, 1);
        assert!((ms[0].score - 0.9).abs() < 1e-9);
        assert_eq!(backend.name(), "ort:EmbeddingGemma-300m（CPU · int8）:cpu");
    }

    /// 请求期间进程死亡 → "worker 已退出: {stderr 尾部}"（mock 收到请求行才退出，避免竞态）。
    #[test]
    fn backend_worker_exit_detected() {
        let _wg = WorkerGuard::new();
        let _g = test_lock();
        let Some(py) = find_python() else {
            eprintln!("系统无 python，跳过");
            return;
        };
        set_roots(temp("bx_ws"), temp("bx_app"));
        let backend = OrtEmbedBackend::new("cpu", None);
        // 收到一行请求后写 stderr 并退出（死亡在 ensure 活性检查之后）
        let die_worker = concat!(
            "import sys, json\n",
            "print(json.dumps({'event': 'ready', 'dim': 3}), flush=True)\n",
            "sys.stdin.readline()\n",
            "sys.stderr.write('CUDA dll missing\\n')\n",
            "sys.stderr.flush()\n",
            "sys.exit(9)\n",
        );
        let proc = spawn_mock_worker(&py, die_worker, "cpu");
        *WORKER.lock().unwrap_or_else(|e| e.into_inner()) = Some(proc);
        let mut parts = BTreeMap::new();
        parts.insert("kw".to_string(), "x".to_string());
        let err = backend.search(&parts, 5).unwrap_err();
        // Python 同样存在两种终态的竞态：poll 先观察到退出 → "worker 已退出: …"；
        // EOF 哨兵先入队 → "worker 输出流中断"。两条路径都会 stop_worker + Err。
        assert!(
            err.starts_with("worker 已退出") || err == "worker 输出流中断",
            "err: {err}"
        );
        // 失败后句柄已清理 → 重新注入新 mock 可继续（_ensure 重生成语义）
        let proc = spawn_mock_worker(&py, MOCK_ECHO_WORKER, "cpu");
        *WORKER.lock().unwrap_or_else(|e| e.into_inner()) = Some(proc);
        let ms = backend.search(&parts, 5).expect("re-spawn 后应成功");
        assert_eq!(ms[0]["idx"], 1);
    }

    /// key 不匹配（device 变化）→ 停旧 worker 换新（Python `_proc_key != key` 分支）。
    #[test]
    fn backend_device_key_mismatch_respawns() {
        let _wg = WorkerGuard::new();
        let _g = test_lock();
        let Some(py) = find_python() else {
            eprintln!("系统无 python，跳过");
            return;
        };
        set_roots(temp("bk_ws"), temp("bk_app"));
        let gpu_backend = OrtEmbedBackend::new("gpu", None);
        let proc = spawn_mock_worker(&py, MOCK_ECHO_WORKER, "cpu"); // key=cpu
        *WORKER.lock().unwrap_or_else(|e| e.into_inner()) = Some(proc);
        let mut parts = BTreeMap::new();
        parts.insert("kw".to_string(), "x".to_string());
        // gpu 后端遇到 cpu worker → key 不匹配 → stop + respawn（respawn 会因
        // 模型未下载而失败 → Err「嵌入模型未下载…」）
        let err = gpu_backend.search(&parts, 5).unwrap_err();
        assert_eq!(err, "嵌入模型未下载，请重装依赖（安装时同时下载模型）");
        // 失败后 worker 已被 stop（respawn 前置 stop_locked）
        assert!(!is_worker_alive());
    }

    /// spawn 前置检查（Python _spawn 开头两个 RuntimeError）。
    #[test]
    fn spawn_precheck_errors() {
        let _wg = WorkerGuard::new();
        let _g = test_lock();
        let app = temp("sp_app");
        set_roots(temp("sp_ws"), app.clone());
        let backend = OrtEmbedBackend::new("cpu", None);
        // 模型未下载
        let err = backend.with_worker(|_g| Ok(())).unwrap_err();
        assert_eq!(err, "嵌入模型未下载，请重装依赖（安装时同时下载模型）");
        // 模型在但 venv 缺失
        let repo = repo_dir();
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::write(repo.join(VARIANT_MODEL_CPU), b"x").unwrap();
        let err = backend.with_worker(|_g| Ok(())).unwrap_err();
        assert_eq!(err, "ort-embedding venv 不存在，请先安装");
    }

    /// OrtEmbedBackend::new 的 device 解析与 model_title 拼装。
    #[test]
    fn backend_new_device_resolution() {
        let _g = test_lock();
        let app = temp("bn_app");
        set_roots(temp("bn_ws"), app.clone());
        // 全缺 → cpu 回退
        let b = OrtEmbedBackend::new("", None);
        assert_eq!(b.device, "cpu");
        assert_eq!(b.model_title, "EmbeddingGemma-300m（CPU · int8）");
        assert_eq!(b.name(), "ort:EmbeddingGemma-300m（CPU · int8）:cpu");
        // 显式 gpu（大小写/空白归一）
        let b = OrtEmbedBackend::new(" GPU ", None);
        assert_eq!(b.device, "gpu");
        assert_eq!(b.name(), "ort:EmbeddingGemma-300m（GPU · fp32）:gpu");
        // installed_variant 命中
        let repo = repo_dir();
        std::fs::create_dir_all(&repo).unwrap();
        for f in VARIANT_FILES_CPU {
            std::fs::write(repo.join(f), b"x").unwrap();
        }
        let b = OrtEmbedBackend::new("", None);
        assert_eq!(b.device, "cpu");
    }
}
