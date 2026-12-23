//! transcribe — transcribe.cpp 语音转录（Python `gui_app/transcribe_cpp.py` 全量对位；
//! 内嵌 Python worker 经 venv 执行；安装/GPU 锁与取消走 services::gates）。

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::{json, Map, Value};

use hammy_engine::similarity::{AtomicCancel, CancelFlag};
use hammy_engine::utils::{fmt_size, force_rmtree, safe_int_opt, to_long_path};
use hammy_infra::downloader::{
    DownloadError, DownloadManager, Downloader, LogFn, ProgressEvent, ProgressFn,
};
use hammy_infra::uv_env::{
    run_subprocess_streaming, run_venv_script_file, venv_python_path, UvEnv, RC_CANCEL, RC_TIMEOUT,
};

use crate::services::config_store::{load_transcribe_config, update_transcribe_config};
use crate::services::env::{app_root, ffmpeg_exe};
use crate::services::events::{event_push, push_event, EventPush};
use crate::services::installer::{ensure_module_venv, InstallSteps};
use crate::services::py_compat::{
    as_dyn_log, display_basename, install_cancelled, tail_chars, truthy, value_to_str,
};
use crate::services::sqlite_util::{with_db, with_db_tx, TRANSCRIBE_SCHEMA};
use crate::services::workspace_paths::transcribe_db_file;
use crate::services::workspace_store::Mutate;

// ═══ 路径常量 → 函数（Python :24-28 模块常量对位） ══════════════

/// Python 对位 `TRANSCRIBE_DIR = APP_ROOT / "transcribe"`。
pub fn transcribe_dir() -> PathBuf {
    app_root().join("transcribe")
}

/// Python 对位 `VENV_DIR = TRANSCRIBE_DIR / "venv"`。
pub fn venv_dir() -> PathBuf {
    transcribe_dir().join("venv")
}

/// Python 对位 `MODEL_DIR = TRANSCRIBE_DIR / "models"`（GGUF 模型根目录）。
pub fn model_dir() -> PathBuf {
    transcribe_dir().join("models")
}

// ═══ 内置模型元数据（Python :30-62 逐键逐值对位） ═══════════════

/// 单个内置模型条目（Python `TRANSCRIBE_MODELS[key]` 的 value dict）。
pub struct TranscribeModelMeta {
    pub key: &'static str,
    pub title: &'static str,
    pub family: &'static str,
    pub gguf: &'static str,
    pub hf_repo: &'static str,
    pub desc: &'static str,
    pub size_label: &'static str,
    pub recommended: bool,
    /// 是否有逐句时间戳（SRT 导出/脚本分支的唯一真源）
    pub timestamps: bool,
}

/// Python 对位 `TRANSCRIBE_MODELS`（数组序 = Python dict 插入序）。
pub const TRANSCRIBE_MODELS: &[TranscribeModelMeta] = &[
    TranscribeModelMeta {
        key: "whisper-turbo",
        title: "whisper-turbo",
        family: "whisper",
        gguf: "whisper-large-v3-turbo-Q8_0.gguf",
        hf_repo: "handy-computer/whisper-large-v3-turbo-gguf",
        desc: "多语言快速转写",
        size_label: "~850MB",
        recommended: true,
        timestamps: true,
    },
    TranscribeModelMeta {
        key: "moss",
        title: "MOSS-Diarize",
        family: "moss",
        gguf: "MOSS-Transcribe-Diarize-Q8_0.gguf",
        hf_repo: "handy-computer/moss-transcribe-diarize-gguf",
        desc: "多语言，配置要求略高，适合生成字幕",
        size_label: "~1GB",
        recommended: false,
        timestamps: true,
    },
    TranscribeModelMeta {
        key: "sensevoice",
        title: "SenseVoice-Small",
        family: "sensevoice",
        gguf: "SenseVoiceSmall-Q8_0.gguf",
        hf_repo: "handy-computer/SenseVoiceSmall-gguf",
        desc: "中英日韩粤，无逐句时间戳，导出字幕不可用",
        size_label: "~240MB",
        recommended: false,
        timestamps: false,
    },
];

/// Python 对位 `DEFAULT_MODEL`。
pub const DEFAULT_MODEL: &str = "whisper-turbo";

/// Python 对位 `DEFAULT_INJECT_MODEL`。
pub const DEFAULT_INJECT_MODEL: &str = "sensevoice";

/// Python 对位 `_INSTALL_TIMEOUT_SEC`（依赖安装超时）。
pub const INSTALL_TIMEOUT_SEC: f64 = 600.0;

/// Python 对位 `_TIMEOUT_PER_VIDEO_SEC`（按 ffprobe 时长累加的比例系数）。
pub const TIMEOUT_PER_VIDEO_SEC: f64 = 0.25;

/// Python 对位 `_TIMEOUT_FLAT_SEC`（整批固定底座预算）。
pub const TIMEOUT_FLAT_SEC: f64 = 120.0;

/// Python 对位 `_TIMEOUT_NO_DURATION_SEC`（时长未知视频的单个预算）。
pub const TIMEOUT_NO_DURATION_SEC: f64 = 600.0;

/// Python 对位 `VAD_MODEL_META`（官方 Silero VAD；注入模式区段跳过静音/底噪防幻觉）。
pub const VAD_MODEL_META: (&str, &str, &str) = (
    "silero-vad-v6.2-F32.gguf",
    "handy-computer/silero-vad-v6.2-gguf",
    "~1.2MB",
);

/// Python 对位 `vad_model_path`：官方 VAD 模型 GGUF 路径；未下载返回 None。
pub fn vad_model_path() -> Option<PathBuf> {
    let (gguf, hf_repo, _) = VAD_MODEL_META;
    let (author, name) = match hf_repo.split_once('/') {
        Some((a, n)) => (a, n),
        None => ("", hf_repo),
    };
    let p = model_dir().join(author).join(name).join(gguf);
    p.is_file().then_some(p)
}

/// Python 对位 `vad_ready`。
pub fn vad_ready() -> bool {
    vad_model_path().is_some()
}

/// Python 对位 `_download_vad`：下载官方 Silero VAD 模型；成功返回 true。
fn download_vad(
    downloader: &Downloader,
    stop: Option<&dyn CancelFlag>,
    log_fn: Option<LogFn>,
) -> bool {
    let (gguf, hf_repo, _) = VAD_MODEL_META;
    // Python: log_fn=lambda m: _log(m, log_fn)（缺省写 stderr）
    let log_fn =
        Some(log_fn.unwrap_or_else(|| Arc::new(|m: &str| eprintln!("[transcribe_cpp] {m}"))));
    match downloader.download_files(
        "hf",
        hf_repo,
        &[gguf.to_string()],
        &model_dir(),
        log_fn,
        None,
        stop,
        "",
        true, // cleanup_on_cancel
    ) {
        Ok(r) => r.ok,
        Err(_) => false,
    }
}

/// 模型元数据查找（Python `TRANSCRIBE_MODELS.get(key)`）。
pub fn model_meta(model_key: &str) -> Option<&'static TranscribeModelMeta> {
    TRANSCRIBE_MODELS.iter().find(|m| m.key == model_key)
}

// ═══ 模型路径 / 完整性（Python :87-110 对位） ═══════════════════

/// Python 对位 `_model_path`（hf 布局 models/<author>/<repo>/<gguf>）。
fn model_path(model_key: &str) -> Option<PathBuf> {
    let meta = model_meta(model_key)?;
    // Python: author, _, name = meta["hf_repo"].partition("/")
    let (author, name) = match meta.hf_repo.split_once('/') {
        Some((a, n)) => (a, n),
        None => ("", meta.hf_repo),
    };
    let p = if author.is_empty() {
        model_dir().join(name).join(meta.gguf)
    } else {
        model_dir().join(author).join(name).join(meta.gguf)
    };
    if p.is_file() {
        Some(p)
    } else {
        None
    }
}

/// Python 对位 `is_model_installed`：模型完整性检测（GGUF 文件存在即完整）。
pub fn is_model_installed(model_key: &str) -> bool {
    model_path(model_key).is_some()
}

// ═══ 状态查询（Python :113-164 对位） ═══════════════════════════

/// Python 对位 `get_current_model`：右键转录模型 key（未知 key 回退默认）。
pub fn get_current_model() -> String {
    // Python 对位: key = load_transcribe_config()["model"]（defaults 合并后键恒在）
    let cfg = load_transcribe_config();
    let key = cfg.get("model").and_then(Value::as_str).unwrap_or("");
    if model_meta(key).is_some() {
        key.to_string()
    } else {
        DEFAULT_MODEL.to_string()
    }
}

/// Python 对位 `get_inject_model`：辅助重命名模型 key（未知 key 回退默认）。
pub fn get_inject_model() -> String {
    // Python 对位: key = load_transcribe_config()["inject_model"]
    let cfg = load_transcribe_config();
    let key = cfg
        .get("inject_model")
        .and_then(Value::as_str)
        .unwrap_or("");
    if model_meta(key).is_some() {
        key.to_string()
    } else {
        DEFAULT_INJECT_MODEL.to_string()
    }
}

/// Python 对位 `get_installed_models`：扫描全部内置模型的安装状态
/// {key: bool}（插入序 = 表序）。
pub fn get_installed_models() -> Value {
    let mut m = Map::new();
    for meta in TRANSCRIBE_MODELS {
        m.insert(
            meta.key.to_string(),
            Value::Bool(is_model_installed(meta.key)),
        );
    }
    Value::Object(m)
}

/// venv 就绪判定（Python `get_status`/`inject_ready` 的共用小段：
/// `VENV_DIR.is_dir() and venv_python.exists()`）。
fn venv_ok() -> bool {
    let vd = venv_dir();
    vd.is_dir() && venv_python_path(&vd).exists()
}

/// Python 对位 `inject_ready`：辅助重命名注入是否就绪（venv + 注入模型 GGUF）。
pub fn inject_ready() -> bool {
    venv_ok() && is_model_installed(&get_inject_model())
}

/// Python `{**meta, "key": key}` 条目（键序 = meta dict 字面量序 + key 垫底）。
fn model_entry(m: &TranscribeModelMeta) -> Value {
    json!({
        "title": m.title,
        "family": m.family,
        "gguf": m.gguf,
        "hf_repo": m.hf_repo,
        "desc": m.desc,
        "size_label": m.size_label,
        "recommended": m.recommended,
        "timestamps": m.timestamps,
        "key": m.key,
    })
}

/// Python 对位 `get_status`：models 为全部候选模型（JSON 键序 = Python dict 字面量序）。
pub fn get_status() -> Value {
    let venv_ok = venv_ok();
    let current = get_current_model();
    let all_models: Vec<&TranscribeModelMeta> = TRANSCRIBE_MODELS.iter().collect();
    let installed = get_installed_models();
    let model_exists = installed
        .get(&current)
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let models: Vec<Value> = all_models.iter().map(|m| model_entry(m)).collect();
    json!({
        "dir_exists": transcribe_dir().is_dir(),
        "venv_exists": venv_ok,
        "model_exists": model_exists,
        "ready": venv_ok && model_exists,
        "dir_path": transcribe_dir().to_string_lossy(),
        "models": models,
        "installed": installed,
        "current_model": current,
        "inject_model": get_inject_model(),
    })
}

// ═══ 模型下载（Python _download_model :167 对位） ═══════════════

/// Python 对位 `_download_model`：下载指定模型 GGUF（busy 返回 busy dict；进度经 transcribeModelProgress 推送）。
#[allow(clippy::too_many_arguments)]
pub fn download_model(
    downloader: &Downloader,
    dl_mgr: &DownloadManager,
    model_key: &str,
    log_fn: Option<LogFn>,
    progress_cb: Option<ProgressFn>,
    cancel: Option<&dyn CancelFlag>,
    cleanup_on_cancel: bool,
    events: Option<EventPush>,
) -> Value {
    let Some(meta) = model_meta(model_key) else {
        return json!({"ok": false, "error": format!("未知模型: {model_key}")});
    };
    if !dl_mgr.begin_download() {
        return json!({
            "ok": false,
            "busy": true,
            "error": "已有下载任务进行中，请稍后再试",
        });
    }
    let log = |msg: &str| {
        if let Some(f) = &log_fn {
            f(msg);
        }
    };
    let result = download_model_inner(
        downloader,
        dl_mgr,
        meta,
        &log_fn,
        progress_cb,
        cancel,
        cleanup_on_cancel,
        events,
        &log,
    );
    // Python finally: models_downloader.end_download()
    dl_mgr.end_download();
    result
}

/// [`download_model`] 主体（begin/end_download 之间的部分；Python 对位 try 块）。
#[allow(clippy::too_many_arguments)]
fn download_model_inner(
    downloader: &Downloader,
    dl_mgr: &DownloadManager,
    meta: &'static TranscribeModelMeta,
    log_fn: &Option<LogFn>,
    progress_cb: Option<ProgressFn>,
    cancel: Option<&dyn CancelFlag>,
    cleanup_on_cancel: bool,
    events: Option<EventPush>,
    log: &dyn Fn(&str),
) -> Value {
    // Python: cancel = cancel_event or models_downloader.get_cancel_event()
    let owned: Arc<AtomicCancel>;
    let cancel_flag: &dyn CancelFlag = match cancel {
        Some(c) => c,
        None => {
            owned = dl_mgr.get_cancel_event();
            owned.as_ref()
        }
    };
    // Python 对位：repo = meta["hf_repo"]
    let repo = meta.hf_repo;
    log(&format!(
        "模型 {}：{}（{}）",
        meta.title, meta.gguf, meta.size_label,
    ));
    // 进度回调 + transcribeModelProgress seam（见 download_model 文档）
    let progress_cb: Option<ProgressFn> = match (progress_cb, events) {
        (None, None) => None,
        (pc, ev) => Some(Arc::new(move |e: &ProgressEvent| {
            if let Some(cb) = &pc {
                cb(e);
            }
            if let Some(push) = &ev {
                let payload = serde_json::to_value(e).unwrap_or(Value::Null);
                push("transcribeModelProgress", &[payload]);
            }
        })),
    };
    let names = vec![meta.gguf.to_string()];
    match downloader.download_files(
        "hf",
        repo,
        &names,
        &model_dir(),
        log_fn.clone(),
        progress_cb,
        Some(cancel_flag),
        "",
        cleanup_on_cancel,
    ) {
        Ok(r) => serde_json::to_value(&r)
            .unwrap_or_else(|_| json!({"ok": false, "error": "结果序列化失败"})),
        Err(DownloadError::Cancelled) => json!({"ok": false, "cancelled": true, "error": "已取消"}),
        Err(e) => json!({"ok": false, "error": format!("下载模型失败: {e}")}),
    }
}

// ═══ 依赖安装（Python install_dependencies :264 对位） ══════════

/// Python 对位 `install_dependencies` 四步：UV → venv → 引擎安装 → 下载 Silero VAD + 所选模型并写回当前/注入模型（取消附 cancelled）。
#[allow(clippy::too_many_arguments)]
pub fn install_dependencies(
    uv: &UvEnv,
    downloader: &Downloader,
    dl_mgr: &DownloadManager,
    model: &str,
    inject_model: Option<&str>,
    log_fn: Option<LogFn>,
    stop: Option<&dyn CancelFlag>,
    events: Option<EventPush>,
) -> Value {
    let log = |msg: &str| {
        if let Some(f) = &log_fn {
            f(msg);
        }
    };
    let inject = inject_model.unwrap_or(model);
    let mut selected: Vec<&str> = Vec::new();
    for key in [model, inject] {
        if !selected.contains(&key) {
            selected.push(key);
        }
    }
    if let Some(bad) = selected.iter().copied().find(|k| model_meta(k).is_none()) {
        return json!({"ok": false, "error": format!("未知模型: {bad}")});
    }
    if let Err(e) = std::fs::create_dir_all(to_long_path(transcribe_dir())) {
        return json!({"ok": false, "error": format!("创建目录失败: {e}")});
    }
    let steps = InstallSteps::new(4, None, events);
    let dyn_log = as_dyn_log(&log_fn);
    let dbg = crate::services::installer::dbg_logger();

    // ── 步骤 1 ──
    steps.push(1, 0.0);
    log("━━ 步骤 1/4：检测 UV 并测速选源 ━━");
    let (uv_path, pypi_url) = uv.ensure_uv_and_mirror(dyn_log, dbg.as_deref(), stop);
    if install_cancelled(stop) {
        log("安装已取消");
        return json!({"ok": false, "cancelled": true, "error": "安装已取消"});
    }
    let Some(uv_path) = uv_path else {
        return json!({"ok": false, "error": "UV 安装失败"});
    };
    if pypi_url.is_none() {
        return json!({"ok": false, "error": "所有下载源均不可用，请检查网络"});
    }
    let pypi_url = pypi_url.unwrap_or_default();
    let uv_str = uv_path.to_string_lossy().to_string();

    // ── 步骤 2 ──
    steps.push(2, 0.0);
    log("━━ 步骤 2/4：创建虚拟环境 ━━");
    let vd = venv_dir();
    if let Err(e) = ensure_module_venv(
        &uv_str,
        &uv.cache_dir,
        &vd,
        vd.is_dir(),
        dyn_log,
        stop,
        &log,
    ) {
        return e;
    }
    log("虚拟环境就绪");
    let venv_py = venv_python_path(&vd).to_string_lossy().to_string();

    // ── 步骤 3：安装引擎（CPU/Vulkan，PyPI） ──
    steps.push(3, 0.0);
    log("━━ 步骤 3/4：安装引擎 ━━");
    let install_rc: (i32, String) = {
        let cmd = vec![
            uv_str,
            "pip".to_string(),
            "install".to_string(),
            "--python".to_string(),
            venv_py.clone(),
            "transcribe_cpp".to_string(),
            "numpy".to_string(),
            "soundfile".to_string(),
            "--index-url".to_string(),
            pypi_url.to_string(),
        ];
        run_subprocess_streaming(
            &cmd,
            INSTALL_TIMEOUT_SEC,
            dyn_log,
            stop,
            &uv.cache_dir,
            None,
        )
    };
    if install_cancelled(stop) {
        log("安装已取消");
        return json!({"ok": false, "cancelled": true, "error": "安装已取消"});
    }
    let (rc, out) = install_rc;
    if rc != 0 {
        return json!({
            "ok": false,
            "error": format!("安装引擎失败: {}", tail_chars(&out, 500)),
        });
    }
    // ── 步骤 4：下载模型 ──
    steps.push(4, 0.0);
    // 官方 Silero VAD：区段级推理跳过静音/音乐；下载失败视为安装失败
    if !vad_ready() {
        log("  ── Silero VAD ──");
        if !download_vad(downloader, stop, log_fn.clone()) {
            if install_cancelled(stop) {
                log("安装已取消");
                return json!({"ok": false, "cancelled": true, "error": "安装已取消"});
            }
            return json!({"ok": false, "error": "Silero VAD 模型下载失败"});
        }
    }
    let mut todo: Vec<&str> = Vec::new();
    for &key in &selected {
        let meta = model_meta(key).expect("上方已校验");
        if is_model_installed(key) {
            log(&format!("  {} 已存在，跳过下载", meta.title));
        } else {
            todo.push(key);
        }
    }
    let todo_len = todo.len();
    for (slot, key) in todo.iter().enumerate() {
        let meta = model_meta(key).expect("上方已校验");
        log(&format!("━━ 步骤 4/4：下载模型（{}）━━", meta.title));
        log(&format!("  ── {}（{}）──", meta.title, meta.size_label));
        let last_pct = Arc::new(Mutex::new(-1_i64));
        let progress_cb: ProgressFn = {
            let steps = steps.clone();
            let log_p = log_fn.clone();
            let last_pct = Arc::clone(&last_pct);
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
                    let mark = ((*pct * 100.0) / 5.0).floor() as i64;
                    let should_log = {
                        let mut last = last_pct.lock().unwrap_or_else(|e| e.into_inner());
                        if mark > *last {
                            *last = mark;
                            true
                        } else {
                            false
                        }
                    };
                    if should_log {
                        if let Some(f) = &log_p {
                            f(&format!(
                                "  {} {}%（{}/{}）",
                                display_basename(file),
                                (*pct * 100.0) as i64,
                                fmt_size(*done as f64),
                                fmt_size(*total as f64),
                            ));
                        }
                    }
                    let idx = idx.unwrap_or(1).max(1) as f64;
                    let count = count.unwrap_or(1).max(1) as f64;
                    let frac = (idx - 1.0 + *pct) / count;
                    steps.push(4, (slot as f64 + frac) / todo_len as f64);
                }
                ProgressEvent::FileDone { idx, count, .. }
                | ProgressEvent::FileSkip { idx, count, .. } => {
                    let idx = idx.unwrap_or(0) as f64;
                    let count = count.unwrap_or(1).max(1) as f64;
                    steps.push(4, (slot as f64 + idx / count) / todo_len as f64);
                }
                _ => {}
            })
        };
        // Python: cleanup_on_cancel 固定 True
        let dl = download_model(
            downloader,
            dl_mgr,
            key,
            log_fn.clone(),
            Some(progress_cb),
            stop,
            true,
            None,
        );
        if install_cancelled(stop) {
            log("安装已取消");
            return json!({"ok": false, "cancelled": true, "error": "安装已取消"});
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
    }
    // Python: update_transcribe_config(lambda c: c.update(model=model, inject_model=inject_model))
    match update_transcribe_config(|c| {
        c.insert("model".to_string(), json!(model));
        c.insert("inject_model".to_string(), json!(inject));
        Mutate::Modified
    }) {
        Ok(_) => {
            log(&format!(
                "当前模型已设为: {}",
                model_meta(model).map(|m| m.title).unwrap_or(""),
            ));
            if inject != model {
                log(&format!(
                    "辅助重命名模型已设为: {}",
                    model_meta(inject).map(|m| m.title).unwrap_or(""),
                ));
            }
        }
        Err(e) => log(&format!("设置当前模型失败，继续安装: {e}")),
    }
    log("━━ 全部完成 ━━");
    json!({"ok": true, "error": null})
}

// ═══ 删除（Python remove_transcribe :396 对位） ═════════════════

/// Python 对位 `remove_transcribe`：删除 transcribe 文件夹与模块数据文件夹。
pub fn remove_transcribe() -> Value {
    let dir = transcribe_dir();
    let existed = dir.exists();
    if existed {
        if let Err(e) = force_rmtree(&dir) {
            return json!({"ok": false, "error": format!("删除失败: {e}")});
        }
    }
    // Python: shutil.rmtree(TRANSCRIBE_CONFIG_FILE.parent, ignore_errors=True)
    if let Some(parent) = crate::services::workspace_paths::transcribe_config_file().parent() {
        let _ = force_rmtree(parent);
    }
    json!({
        "ok": true,
        "message": if existed {
            "已删除 transcribe 文件夹"
        } else {
            "目录不存在，无需删除"
        },
    })
}

// ═══ 批量转录（Python run_transcription_batch :414 对位） ═══════

/// 单视频完成回调（Python `on_video_done: Callable[[int, dict], None]` 对位）。
pub type VideoDoneFn<'a> = &'a dyn Fn(i64, &Value);

/// Python 对位 `run_transcription_batch`：批量转录出 SRT（前置校验序 ready → 模型 → ffmpeg）。
pub fn run_transcription_batch(
    video_paths: &[String],
    on_video_done: Option<VideoDoneFn<'_>>,
    on_log: Option<&dyn Fn(&str)>,
    stop: Option<&dyn CancelFlag>,
) -> Value {
    let current = get_current_model();
    // Python 对位：不查 ready，venv + python 在盘即可（模型在盘由 model_path 校验兜底）
    let vd = venv_dir();
    let venv_ok = vd.is_dir() && venv_python_path(&vd).exists();
    if !venv_ok {
        return json!({"ok": false, "per_video": [], "error": "语音转写未安装或未就绪"});
    }
    let Some(meta) = model_meta(&current) else {
        return json!({"ok": false, "per_video": [], "error": "语音转写未安装或未就绪"});
    };
    let Some(model_path) = model_path(&current) else {
        return json!({
            "ok": false,
            "per_video": [],
            "error": format!("当前模型（{}）未下载，请先在扩展功能页下载", meta.title),
        });
    };
    let ffmpeg = ffmpeg_exe();
    if ffmpeg.is_empty() {
        return json!({"ok": false, "per_video": [], "error": "未找到 ffmpeg，无法提取音频"});
    }
    // Python 对位：vad = vad_model_path()（srt 模式同样传导，缺失 → ""）
    let vad = vad_model_path();
    let params = build_transcribe_params(
        video_paths,
        &model_path,
        meta.family,
        &ffmpeg,
        &venv_dir(),
        "srt",
        None,
        Some(inject_win_sec_by_family(meta.family)),
        Some(meta.timestamps),
        vad.as_deref(),
    );

    let mut per_video: Vec<Value> = Vec::new();
    let error = run_batch_script(&params, &mut per_video, on_video_done, on_log, stop, "转写");
    match error {
        Some(e) => json!({"ok": false, "per_video": per_video, "error": e}),
        None => json!({"ok": true, "per_video": per_video, "error": null}),
    }
}

/// Python 对位 `run_inject_batch`：注入文本批量推理（on_video_done 单视频完成即回调）；返回 `{"ok", "texts", "error"}`。
#[allow(clippy::too_many_arguments)]
pub fn run_inject_batch(
    video_paths: &[String],
    max_chars: i64,
    on_log: Option<&dyn Fn(&str)>,
    stop: Option<&dyn CancelFlag>,
    on_video_done: Option<VideoDoneFn<'_>>,
) -> Value {
    if !inject_ready() {
        return json!({"ok": false, "texts": {}, "error": "注入模型未安装或未就绪"});
    }
    let ffmpeg = ffmpeg_exe();
    if ffmpeg.is_empty() {
        return json!({"ok": false, "texts": {}, "error": "未找到 ffmpeg，无法提取音频"});
    }
    let inject_key = get_inject_model();
    // inject_ready 已保证模型在盘；meta 来自内置表必然存在
    let meta = model_meta(&inject_key).expect("inject_ready 保证合法 key");
    // inject_ready 刚校验过（None 仅剩 TOCTOU 窗口）；显式报错而非空路径兜底
    let Some(model_file) = model_path(&inject_key) else {
        return json!({"ok": false, "texts": {}, "error": "注入模型文件已丢失，请重新安装"});
    };
    // 官方 Silero VAD（缺失则脚本内整段推理，静音不跳过）
    let vad = vad_model_path();
    let params = build_transcribe_params(
        video_paths,
        &model_file,
        meta.family,
        &ffmpeg,
        &venv_dir(),
        "text",
        // Python: max_chars: int(max_chars)
        Some(max_chars),
        // Python: INJECT_WIN_SEC[TRANSCRIBE_MODELS[inject_key]["family"]]
        Some(inject_win_sec_by_family(meta.family)),
        None,
        vad.as_deref(),
    );

    let mut per_video: Vec<Value> = Vec::new();
    let error = run_batch_script(&params, &mut per_video, on_video_done, on_log, stop, "推理");
    if let Some(e) = error {
        return json!({"ok": false, "texts": {}, "error": e});
    }
    let mut texts = Map::new();
    for (idx, vp) in video_paths.iter().enumerate() {
        let empty = json!({"ok": false});
        let tr = per_video.get(idx).unwrap_or(&empty);
        let ok = tr.get("ok").and_then(Value::as_bool) == Some(true);
        // Python: if tr.get("ok") and tr.get("text") —— 真值语义（非空串）
        let text = tr.get("text").and_then(Value::as_str).unwrap_or("");
        if ok && !text.is_empty() {
            texts.insert(vp.clone(), json!(text));
        }
    }
    json!({"ok": true, "texts": Value::Object(texts), "error": null})
}

/// Python 对位 `_run_batch_script`：运行转录子进程并解析逐行 JSON 输出（失败/无输出返回错误消息）。
#[allow(clippy::too_many_arguments)]
fn run_batch_script(
    params: &Value,
    per_video: &mut Vec<Value>,
    on_video_done: Option<VideoDoneFn<'_>>,
    on_log: Option<&dyn Fn(&str)>,
    stop: Option<&dyn CancelFlag>,
    err_label: &str,
) -> Option<String> {
    // 真实 spawn：worker 落盘至转录模块目录后按路径执行（Python _WORKER_SCRIPT 文件语义）
    run_batch_script_impl(
        params,
        per_video,
        on_video_done,
        on_log,
        stop,
        err_label,
        &|p, timeout, stop_flag, on_line| {
            let worker = ensure_worker_file();
            run_venv_script_file(&venv_dir(), &worker, p, timeout, stop_flag, on_line)
        },
    )
}

/// spawn seam（测试注入桩）：参数 (params, timeout, stop, on_line) → (rc, last, err_tail)。
type BatchSpawn<'a> = dyn Fn(&Value, f64, Option<&dyn CancelFlag>, Option<&dyn Fn(&str)>) -> (i32, String, String)
    + 'a;

/// 转录 worker 落盘：缺失或内容漂移时重写；Python 对位 `_WORKER_SCRIPT`。
fn ensure_worker_file() -> PathBuf {
    let p = transcribe_dir().join("transcribe_worker.py");
    let stale = std::fs::read(to_long_path(&p))
        .map(|b| b.as_slice() != TRANSCRIBE_WORKER.as_bytes())
        .unwrap_or(true);
    if stale {
        let _ = std::fs::create_dir_all(to_long_path(transcribe_dir()));
        let _ = std::fs::write(to_long_path(&p), TRANSCRIBE_WORKER.as_bytes());
    }
    p
}

#[allow(clippy::too_many_arguments)]
/// Python `_run_batch_script` rc 分支 → 错误消息（None = 成功；生产与测试锁共用避免漂移）。
fn map_batch_rc(rc: i32, err_tail: &str, err_label: &str, has_output: bool) -> Option<String> {
    if rc == RC_CANCEL {
        Some("已取消".to_string())
    } else if rc == RC_TIMEOUT {
        Some(format!("{err_label}超时"))
    } else if rc != 0 {
        // Python: err_tail[-500:] if err_tail else "子进程异常退出"
        let tail = if err_tail.is_empty() {
            "子进程异常退出".to_string()
        } else {
            tail_chars(err_tail, 500)
        };
        Some(format!("{err_label}失败: {tail}"))
    } else if has_output {
        None
    } else {
        Some(format!("{err_label}无输出"))
    }
}

fn run_batch_script_impl(
    params: &Value,
    per_video: &mut Vec<Value>,
    on_video_done: Option<VideoDoneFn<'_>>,
    on_log: Option<&dyn Fn(&str)>,
    stop: Option<&dyn CancelFlag>,
    err_label: &str,
    spawn: &BatchSpawn<'_>,
) -> Option<String> {
    let state = RefCell::new(BatchState::default());
    let missing_entry = json!({"ok": false, "error": "缺失"});
    let on_line = |line: &str| {
        handle_transcribe_line(
            &mut state.borrow_mut(),
            line,
            on_video_done,
            on_log,
            &missing_entry,
        )
    };
    // Python 对位：timeout = _batch_timeout(params["video_paths"])
    let video_paths: Vec<String> = params
        .get("video_paths")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let timeout = batch_timeout(&video_paths);
    // Python 对位：临时目录由父进程持有，残留由 finally 统一清理（TempDir drop 即删除）
    let work_dir = match tempfile::Builder::new().prefix("transcribe_job_").tempdir() {
        Ok(t) => t,
        // Python: mkdtemp 异常上抛至调用层捕获；此处归一为失败返回
        Err(e) => return Some(format!("{err_label}失败: {e}")),
    };
    let mut params_with_wd = params.clone();
    if let Some(obj) = params_with_wd.as_object_mut() {
        obj.insert(
            "work_dir".to_string(),
            json!(work_dir.path().to_string_lossy().to_string()),
        );
    }
    let (rc, _last, err_tail) = spawn(&params_with_wd, timeout, stop, Some(&on_line));
    let state = state.into_inner();
    let out = map_batch_rc(rc, &err_tail, err_label, !state.per_video.is_empty());
    *per_video = state.per_video;
    out
}

/// 按 ffprobe 时长累加的整批超时预算；Python 对位 `_batch_timeout`（时长未知按 TIMEOUT_NO_DURATION_SEC 计）。
fn batch_timeout(video_paths: &[String]) -> f64 {
    let mut total = TIMEOUT_FLAT_SEC;
    for vp in video_paths {
        // Python: dur = probe_video(vp).get("duration") or 0
        let dur = crate::services::discovery::probe_video(vp)
            .get("duration")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if dur != 0.0 {
            total += dur * TIMEOUT_PER_VIDEO_SEC;
        } else {
            total += TIMEOUT_NO_DURATION_SEC;
        }
    }
    total
}

/// 注入模式分窗时长（秒）；Python 对位 `INJECT_WIN_SEC`（经 params 传给脚本）。
const INJECT_WIN_SEC: &[(&str, f64)] = &[("sensevoice", 30.0), ("whisper", 60.0), ("moss", 300.0)];

/// Python 对位 `INJECT_WIN_SEC[family]`（缺项 Python 为 KeyError，此处防御回退 30.0）。
fn inject_win_sec_by_family(family: &str) -> f64 {
    INJECT_WIN_SEC
        .iter()
        .find(|(f, _)| *f == family)
        .map(|(_, w)| *w)
        .unwrap_or(30.0)
}

/// 测试 seam：srt 参数形态（中文路径场景断言用）。
#[doc(hidden)]
pub fn build_transcribe_params_for_test() -> serde_json::Value {
    build_transcribe_params(
        &["视频库/视频 甲.mp4".to_string()],
        std::path::Path::new(r"C:\模型\whisper-turbo.gguf"),
        "whisper",
        "ffmpeg.exe",
        std::path::Path::new("venv"),
        "srt",
        None,
        Some(inject_win_sec_by_family("whisper")),
        Some(true),
        None,
    )
}

/// 测试 seam：导出拦截原因（当前模型配置无关，未安装 → None）。
#[doc(hidden)]
pub fn srt_export_block_reason_for_test() -> Option<String> {
    srt_export_block_reason()
}

/// 推理并发路数（配置 workers，1-4）。Python 对位 `_config_workers`。
fn config_workers() -> i64 {
    let w = crate::services::config_store::load_transcribe_config()
        .get("workers")
        .cloned()
        .unwrap_or(json!(2));
    safe_int_opt(Some(&w)).map_or(2, |n| n.clamp(1, 4))
}

/// Python 对位 params dict（键序 = dict 字面量序，srt/text 两模式见测试；恒含 language/workers/vad_model）。
#[allow(clippy::too_many_arguments)]
fn build_transcribe_params(
    video_paths: &[String],
    model_path: &Path,
    family: &str,
    ffmpeg: &str,
    venv_dir: &Path,
    mode: &str,
    max_chars: Option<i64>,
    inject_win_sec: Option<f64>,
    timestamps: Option<bool>,
    vad_model: Option<&std::path::Path>,
) -> Value {
    let mut m = Map::new();
    m.insert(
        "video_paths".to_string(),
        Value::Array(video_paths.iter().map(|v| json!(v)).collect()),
    );
    m.insert(
        "model_path".to_string(),
        json!(model_path.to_string_lossy()),
    );
    m.insert("family".to_string(), json!(family));
    let is_srt = mode == "srt";
    if is_srt {
        // Python: timestamps: bool(TRANSCRIBE_MODELS[current].get("timestamps", True))
        if let Some(ts) = timestamps {
            m.insert("timestamps".to_string(), json!(ts));
        }
        if let Some(w) = inject_win_sec {
            m.insert("inject_win_sec".to_string(), json!(w));
        }
    }
    // Python: "workers": _config_workers()——并发路数 1-4
    m.insert("workers".to_string(), json!(config_workers()));
    m.insert("ffmpeg".to_string(), json!(ffmpeg));
    m.insert(
        "venv_site_packages".to_string(),
        json!(venv_dir.join("Lib").join("site-packages").to_string_lossy()),
    );
    if !is_srt {
        // Python: max_chars: int(max_chars)
        if let Some(mc) = max_chars {
            m.insert("max_chars".to_string(), json!(mc));
        }
        if let Some(w) = inject_win_sec {
            m.insert("inject_win_sec".to_string(), json!(w));
        }
    }
    // Python 对位: "vad_model": str(vad) if vad else ""（缺失 → 整段推理）
    m.insert(
        "vad_model".to_string(),
        json!(vad_model
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default()),
    );
    m.insert("mode".to_string(), json!(mode));
    Value::Object(m)
}

/// 逐行解析累积状态；Python `_on_line` 闭包的 nonlocal 对位（不处理 done 汇总行）。
#[derive(Default)]
struct BatchState {
    per_video: Vec<Value>,
}

/// Python 对位 `_on_line`：idx 单视频行按序存入（乱序 missing_entry 填坑）并回调；log 行回调；其余忽略。
fn handle_transcribe_line(
    state: &mut BatchState,
    line: &str,
    on_video_done: Option<VideoDoneFn<'_>>,
    on_log: Option<&dyn Fn(&str)>,
    missing_entry: &Value,
) {
    let line = line.trim();
    if line.is_empty() {
        return;
    }
    let parsed: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(_) => return, // Python json.JSONDecodeError → return
    };
    let Value::Object(mut m) = parsed else {
        return; // Python 非 dict 无 .get → AttributeError 被吞
    };
    if m.contains_key("idx") {
        let Some(idx) = m.get("idx").and_then(Value::as_i64) else {
            return; // Python list["abc"]/list[1.0] TypeError 被吞
        };
        if idx < 0 {
            return; // Python list[-1] 语义不同且脚本不会产生——防御性忽略
        }
        let idx_us = idx as usize;
        // Python: entry = {k: v for k, v in obj.items() if k != "idx"}（须 shift_remove 保序）
        m.shift_remove("idx");
        let entry = Value::Object(m);
        while state.per_video.len() <= idx_us {
            state.per_video.push(missing_entry.clone());
        }
        state.per_video[idx_us] = entry.clone();
        if let Some(cb) = on_video_done {
            cb(idx, &entry);
        }
        return;
    }
    if truthy(m.get("log")) {
        // Python: on_log(obj["log"])——脚本只产字符串；非字符串收窄为忽略
        if let (Some(f), Some(msg)) = (on_log, m.get("log").and_then(Value::as_str)) {
            f(msg);
        }
    }
}

/// Python 对位 rc 分支收尾（键序 ok → per_video → error；保留供分支语义测试锁定）。
#[cfg(test)]
fn finish_transcription(rc: i32, err_tail: &str, state: BatchState) -> Value {
    match map_batch_rc(rc, err_tail, "转写", !state.per_video.is_empty()) {
        Some(e) => json!({"ok": false, "per_video": state.per_video, "error": e}),
        None => json!({"ok": true, "per_video": state.per_video, "error": null}),
    }
}

// ═══ 转录 worker（真实文件语义：Python `gui_app/transcribe_worker.py` 逐字节保留；运行时落盘至转录模块目录按路径执行） ═══

pub const TRANSCRIBE_WORKER: &str = r#""""转写 worker：在转写 venv 内按 `python transcribe_worker.py params.json` 执行。

参数经 JSON 文件传入，stdout 逐行回传 JSON（log/idx/done，解析方见
transcribe_cpp._run_batch_script）。业务全局量由 main() 赋值，import 无副作用。"""
import json
import os
import queue
import shutil
import subprocess
import sys
import threading

# 超长区段分块上限（VAD 缺失回退成整段区段时生效）
FAMILY_CHUNK_SEC = {'moss': 1800}
VAD_MIN_SPEECH_SEC = 0.3  # 总语音时长低于此值视为无语音


def plog(msg):
    print(json.dumps({'log': msg}, ensure_ascii=False), flush=True)


def _make_vad():
    # Silero VAD 会话；未配置/失败返回 None（整段推理）
    if not vad_model_path:
        return None
    try:
        return tc.VadSession(tc.Model(vad_model_path, backend='cpu'))
    except Exception as e:
        plog(f'Silero VAD 不可用（{str(e)[:80]}），整段推理')
        return None


def _vad_regions(vad, audio, sr):
    # 返回 [(start_sec, end_sec)]；无语音返回 []；VAD 不可用返回整段单一区段
    whole = [(0.0, len(audio) / sr)] if len(audio) else []
    if vad is None:
        return whole
    try:
        # 单段 ≤30s 送模型，长段在停顿处预切
        res = vad.run(audio, min_silence_ms=2000, speech_pad_ms=300,
                      max_speech_ms=29000)
        segs = [(s.start_sample / sr, s.end_sample / sr) for s in res.segments]
        if segs and sum(b - a for a, b in segs) >= VAD_MIN_SPEECH_SEC:
            return segs
        return []
    except Exception as e:
        plog(f'Silero VAD 推理失败（{str(e)[:80]}），本次整段推理')
        return whole


def _join_cjk(parts):
    # 边界任一侧为 CJK/全角则直接拼接，否则补空格
    out = ''
    for t in parts:
        if t and out and out[-1].isascii() and t[0].isascii():
            out += ' '
        out += t
    return out


def _run_region(sess, seg_audio):
    # 单次区段推理；OutputTruncated（短区段解码超限）对半切分重试
    try:
        return [(sess.run(seg_audio, **run_kw), 0)]
    except tc.OutputTruncated:
        if len(seg_audio) < 8000:
            return []
        mid = len(seg_audio) // 2
        return (_run_region(sess, seg_audio[:mid])
                + [(r, o + mid) for r, o in _run_region(sess, seg_audio[mid:])])


def _windowed_text(sess, audio, sr, regions, win, stop_at=0):
    # 区段内分窗推理拼接文本；stop_at>0 时累计达标提前结束
    texts, acc = [], 0
    for a, b in regions:
        pos = a
        while pos < b - 0.1:
            end = min(pos + win, b)
            for r, _off in _run_region(sess, audio[int(pos * sr): int(end * sr)]):
                t = _join_cjk(s.text.strip() for s in (r.segments or [])
                              if s.text.strip()) or (r.text or '').strip()
                if t:
                    texts.append(t)
                    acc += len(t) + 1
                if stop_at and acc >= stop_at:
                    return _join_cjk(texts)
            pos = end
    return _join_cjk(texts)


def _srt_ts(ms):
    h, rem = divmod(int(ms) // 1000, 3600)
    m, s = divmod(rem, 60)
    return f'{h:02d}:{m:02d}:{s:02d},{int(ms) % 1000:03d}'


def _to_srt(segments, offset_ms=0, idx=1, max_ms=0):
    lines = []
    for seg in segments:
        t = seg.text.strip()
        if not t:
            continue
        t0 = seg.t0_ms + offset_ms
        t1 = seg.t1_ms + offset_ms
        if max_ms:
            if t0 >= max_ms:
                continue
            t1 = min(t1, max_ms)
        lines.append(str(idx))
        lines.append(f'{_srt_ts(t0)} --> {_srt_ts(t1)}')
        lines.append(t)
        lines.append('')
        idx += 1
    return '\n'.join(lines), idx


def _extract_wav(vp, out_wav):
    cmd = [ffmpeg, '-y', '-v', 'error', '-i', vp,
           '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', out_wav]
    # 不闪控制台窗
    r = subprocess.run(cmd, capture_output=True, text=True,
                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    if r.returncode != 0:
        raise RuntimeError(f'ffmpeg 提取音频失败: {(r.stderr or "")[-300:]}')


def transcribe_one(sess, vad, i, vp):
    # 临时目录由父进程持有，残留由父进程清理
    td = os.path.join(params['work_dir'], 'v%d' % i)
    os.makedirs(td, exist_ok=True)
    try:
        full = os.path.join(td, 'a.wav')
        _extract_wav(vp, full)
        audio, sr = sf.read(full, dtype='float32', always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        dur = len(audio) / sr
        if mode == 'text':
            regions = _vad_regions(vad, audio, sr)
            if not regions:
                # 静音/底噪：不送推理防幻觉
                entry = {'ok': True, 'text': '', 'srt': '', 'language': '',
                         'duration': round(dur, 1), 'error': None, 'silent': True}
            else:
                entry = {'ok': True,
                         'text': _windowed_text(sess, audio, sr, regions,
                                                float(params['inject_win_sec']),
                                                max_chars),
                         'srt': '', 'language': '',
                         'duration': round(dur, 1), 'error': None}
        else:
            regions = _vad_regions(vad, audio, sr)
            if not regions:
                # 静音/底噪：跳过推理防幻觉
                entry = {'ok': True, 'srt': '', 'text': '', 'language': '',
                         'duration': round(dur, 1), 'error': None, 'silent': True}
            elif not has_ts:
                # 无逐句时间戳：分窗转写文本合成单条字幕
                body = _windowed_text(sess, audio, sr, regions,
                                      float(params['inject_win_sec']))
                srt = (f'1\n{_srt_ts(0)} --> {_srt_ts(int(dur * 1000))}\n{body}\n'
                       if body else '')
                entry = {'ok': True, 'srt': srt, 'language': '', 'text': '',
                         'duration': round(dur, 1), 'error': None}
            else:
                # 逐 VAD 区段出 SRT，超长区段按家族上限分块
                chunk = FAMILY_CHUNK_SEC.get(family) or dur
                max_ms = int(dur * 1000)
                parts, lang, idx = [], '', 1
                for a, b in regions:
                    pos = a
                    while pos < b - 0.1:
                        end = min(pos + chunk, b)
                        p0 = int(pos * sr)
                        for r, off in _run_region(sess, audio[p0: int(end * sr)]):
                            part, idx = _to_srt(r.segments,
                                                offset_ms=int((p0 + off) * 1000 / sr),
                                                idx=idx, max_ms=max_ms)
                            parts.append(part)
                            lang = lang or (getattr(r, 'language', '') or '')
                        pos = end
                srt = '\n'.join(p for p in parts if p)
                entry = {'ok': True, 'srt': srt, 'language': lang, 'text': '',
                         'duration': round(dur, 1), 'error': None}
    except Exception as e:
        entry = {'ok': False, 'srt': '', 'text': '', 'language': '', 'duration': 0, 'error': str(e)}
    finally:
        shutil.rmtree(td, ignore_errors=True)
    print(json.dumps({'idx': i, **entry}, ensure_ascii=False), flush=True)
    return entry


def main():
    global params, family, has_ts
    global ffmpeg, max_chars, vad_model_path, mode
    global run_kw, tc, sf

    params_file = sys.argv[1]
    with open(params_file, 'r', encoding='utf-8') as f:
        params = json.load(f)

    video_paths = params['video_paths']
    model_path = params['model_path']
    family = params.get('family', 'whisper')
    has_ts = bool(params.get('timestamps', True))  # 无逐句时间戳 → SRT 合成整段单条字幕
    language = params.get('language', '') or None
    ffmpeg = params.get('ffmpeg', '')
    site_packages = params.get('venv_site_packages', '')
    max_chars = int(params.get('max_chars', 0) or 0)  # 注入模式的提前停止阈值
    vad_model_path = params.get('vad_model', '')  # 官方 Silero VAD GGUF（空=整段推理）
    mode = params.get('mode', 'srt')  # srt=字幕转写 / text=注入文本
    if not vad_model_path:
        plog('VAD 模型未配置，本次跳过静音判断')

    # venv 库优先于脚本目录，防同名模块遮蔽
    if site_packages:
        sys.path.insert(0, site_packages)
    import transcribe_cpp as tc
    import soundfile as sf

    # 按后端优先级初始化，失败逐级回退；并发各路独立 Model
    n_workers = max(1, int(params.get('workers', 2) or 2))
    backends = ['vulkan', 'cpu']
    models = []
    for _ in range(n_workers):
        model = None
        for be in backends:
            try:
                model = tc.Model(model_path, backend=be)
                break
            except Exception as e:
                plog(f'{be} 初始化失败: {str(e).splitlines()[0]}')
        if model is None:
            sys.exit(1)
        models.append(model)

    # whisper/moss 出 SRT；sensevoice 出纯文本
    run_kw = {}
    if family in ('whisper', 'moss'):
        run_kw['timestamps'] = 'segment'
    if family == 'moss':
        run_kw['diarize'] = 'on'
    if language:
        run_kw['language'] = language

    # K 路并发领任务，结果按 idx 归位
    jobs = queue.Queue()
    for i, vp in enumerate(video_paths):
        jobs.put((i, vp))
    per_video = [None] * len(video_paths)

    def _worker(sess, vad):
        while True:
            try:
                i, vp = jobs.get_nowait()
            except queue.Empty:
                return
            per_video[i] = transcribe_one(sess, vad, i, vp)

    threads = [threading.Thread(target=_worker,
                                args=(m.session(), _make_vad()))
               for m in models]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 最终汇总行
    print(json.dumps({'done': True, 'per_video': per_video}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
"#;

// ═══ 命令编排层（Python `api_mixins/experimental.py` transcribe 段对位） ════

/// Python `_push_log`/`_push_llama_log` 共用 appendLog 通道（llama_cpp::push_log）。
fn push_log(msg: &str, level: &str) {
    crate::services::llama_cpp::push_log(msg, level);
}

fn transcribe_log() -> impl Fn(&str) + Send + Sync + use<> {
    |m: &str| push_log(m, "info")
}

/// 获取语音转录安装状态与启用状态（Python `get_transcribe_status`）。
pub fn get_transcribe_status() -> Value {
    let cfg = load_transcribe_config();
    let mut status = get_status();
    // Python: status["enabled"] = cfg.get("enabled", False)
    status["enabled"] = cfg.get("enabled").cloned().unwrap_or_else(|| json!(false));
    status["config"] = cfg;
    status
}

/// 提交语音转录模块配置（Python `set_transcribe_config`：values 原地并入模块文件）。
pub fn set_transcribe_config(values: &Value) -> Value {
    let patch = values.as_object().cloned().unwrap_or_default();
    let _ = update_transcribe_config(|c| {
        for (k, v) in &patch {
            c.insert(k.clone(), v.clone());
        }
        Mutate::Modified
    });
    json!({"ok": true})
}

/// 启用/禁用语音转录功能（未安装时仅回显；Python `set_transcribe_enabled`）。
pub fn set_transcribe_enabled(enabled: bool) -> Value {
    if !transcribe_dir().is_dir() {
        return json!({"ok": true, "enabled": enabled});
    }
    let _ = update_transcribe_config(|c| {
        c.insert("enabled".to_string(), json!(enabled));
        Mutate::Modified
    });
    json!({"ok": true, "enabled": enabled})
}

/// 安装语音转录依赖（成功后自动清 UV 缓存）；Python `install_transcribe` 对位。
pub fn install_transcribe(model: &str, inject_model: &str) -> Value {
    let Some(_g) = crate::services::gates::try_install_lock() else {
        return json!({"ok": false, "error": "已有模块正在安装，请等待完成后再试"});
    };
    crate::services::gates::install_stop().reset();
    let stop_ref: &dyn CancelFlag = crate::services::gates::install_stop();
    let uv = hammy_infra::uv_env::UvEnv::new(&app_root());
    let r = install_dependencies(
        &uv,
        &Downloader::new(),
        crate::services::gates::download_controls(),
        model,
        Some(inject_model),
        Some(Arc::new(transcribe_log())),
        Some(stop_ref),
        event_push(),
    );
    if r.get("ok").and_then(Value::as_bool) == Some(true) {
        // Python `_auto_clean_uv_cache`：安装成功后自动清空 UV 包缓存
        let _ = uv.clean_uv_cache(Some(&transcribe_log()));
    }
    crate::services::gates::install_stop().reset();
    r
}

/// 下载未安装的转录模型（取消时保留半成品）；Python `download_transcribe_model` 对位。
pub fn download_transcribe_model(model_key: &str) -> Value {
    if model_key.is_empty() {
        return json!({"ok": false, "error": "未指定模型"});
    }
    let Some(_g) = crate::services::gates::try_install_lock() else {
        return json!({"ok": false, "busy": true, "error": "已有模块正在安装，请等待完成后再试"});
    };
    let downloader = Downloader::new();
    let dl_mgr = crate::services::gates::download_controls();
    let result = download_model(
        &downloader,
        dl_mgr,
        model_key,
        Some(Arc::new(|m: &str| push_log(m, "info"))),
        None,
        // Python 对位：不传 stop_event → 取下载控制器取消事件；cleanup_on_cancel 默认 False（保留半成品）
        None,
        false,
        event_push(),
    );
    // Python finally: js_pusher.push("transcribeModelDone", result)
    push_event("transcribeModelDone", std::slice::from_ref(&result));
    result
}

/// 删除语音转录文件夹与模块数据（Python `remove_transcribe` 编排层）。
pub fn remove_transcribe_with_lock() -> Value {
    let Some(_g) = crate::services::gates::try_install_lock() else {
        return json!({"ok": false, "error": "已有模块正在安装，请等待完成后再卸载"});
    };
    remove_transcribe()
}

/// 对选中视频执行语音转录；Python `detect_speech` 全编排（GPU 任务锁 + 显存让出 + SRT 落盘 + 索引更新）。
pub fn detect_speech(items: &[(String, String)]) -> Value {
    let status = get_status();
    if status.get("ready").and_then(Value::as_bool) != Some(true) {
        return json!({
            "ok": false, "results": {},
            "error": "语音转写未安装或未就绪，请先在扩展功能页安装依赖"
        });
    }

    let Some(_gpu_lock) = crate::services::gates::try_gpu_task_lock() else {
        return json!({"ok": false, "results": {}, "error": "已有 GPU 任务在运行，请等待完成后再试"});
    };
    crate::services::gates::gpu_stop().reset();
    // Python 对位: try/finally 释放（guard 存活至函数结束，unwind 同样释放）
    transcribe_videos(items)
}

/// 并行视频探针池（Python `ThreadPoolExecutor(PROBE_POOL_WORKERS)` + `as_completed` 对位）；stop 置位跳过未开始任务。
pub(crate) fn parallel_probe(
    paths: &[String],
    stop: &dyn CancelFlag,
) -> std::collections::HashMap<String, Value> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: std::sync::Mutex<std::collections::HashMap<String, Value>> =
        std::sync::Mutex::new(std::collections::HashMap::new());
    let workers = crate::services::constants::PROBE_POOL_WORKERS.min(paths.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                if stop.is_cancelled() {
                    return;
                }
                let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if i >= paths.len() {
                    return;
                }
                let p = &paths[i];
                let info = crate::services::discovery::probe_video(p);
                results
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(p.clone(), info);
            });
        }
    });
    results.into_inner().unwrap_or_else(|e| e.into_inner())
}

/// 批量转录并保存 SRT（需持有 _gpu_task_lock）；Python `_transcribe_videos` 对位。
pub fn transcribe_videos(items: &[(String, String)]) -> Value {
    // Python 对位：语言不可配（脚本恒空串），运行参数由引擎自决
    let model = get_current_model();

    // Python 对位：无音频视频预过滤并行化（被滤除 id 经 skipped_ids 回传前端，不重试）
    let probe_stop = crate::services::gates::gpu_stop();
    let probes = parallel_probe(
        &items.iter().map(|(_, p)| p.clone()).collect::<Vec<_>>(),
        probe_stop,
    );
    if probe_stop.is_cancelled() {
        return json!({
            "ok": false, "results": {}, "ok_count": 0,
            "total": items.len(), "skipped": 0, "skipped_ids": [],
            "error": "已停止",
        });
    }
    let mut skipped_ids: Vec<String> = Vec::new();
    let mut kept: Vec<(String, String)> = Vec::with_capacity(items.len());
    for (vid, path) in items {
        if probes
            .get(path)
            .and_then(|v| v.get("has_audio"))
            .and_then(Value::as_bool)
            == Some(false)
        {
            skipped_ids.push(vid.clone());
        } else {
            kept.push((vid.clone(), path.clone()));
        }
    }
    let items = kept;
    let skipped = skipped_ids.len();
    if skipped > 0 {
        push_log(&format!("跳过 {skipped} 个无音频视频"), "info");
    }
    if items.is_empty() {
        return json!({
            "ok": true, "results": {}, "ok_count": 0,
            "total": 0, "skipped": skipped, "skipped_ids": skipped_ids,
            "error": Value::Null,
        });
    }

    let video_paths: Vec<String> = items.iter().map(|(_, p)| p.clone()).collect();
    let total = video_paths.len();

    push_log(&format!("正在转写 {total} 个视频的语音…"), "info");
    push_event("setProgress", &[json!(0), json!(total)]);

    // 让出显存
    crate::services::llama_cpp::pause_for_task(Some(Arc::new(|m: &str| push_log(m, "info"))));

    let t0 = std::time::Instant::now();
    let done = std::cell::Cell::new(0i64);

    let on_done = |idx: i64, entry: &Value| {
        let d = done.get() + 1;
        done.set(d);
        let name = video_paths
            .get(idx as usize)
            .map(|p| {
                std::path::Path::new(p)
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| p.clone())
            })
            .unwrap_or_else(|| format!("视频{}", idx + 1));
        if entry.get("ok").and_then(Value::as_bool) == Some(true) {
            // Python 对位: if entry.get("silent")——无语音，不生成字幕
            if truthy(entry.get("silent")) {
                push_log(
                    &format!("  [{d}/{total}] {name} — 无语音，不生成字幕"),
                    "info",
                );
                push_event("setProgress", &[json!(d), json!(total)]);
                return;
            }
            let seg_count = entry
                .get("srt")
                .and_then(Value::as_str)
                .map(|s| s.matches("-->").count())
                .unwrap_or(0);
            push_log(
                &format!("  [{d}/{total}] {name} — 完成 {seg_count} 段"),
                "info",
            );
        } else {
            let err_txt = entry.get("error").map(value_to_str).unwrap_or_default();
            let short: String = err_txt.chars().take(200).collect();
            push_log(
                &format!("  [{d}/{total}] {name} — 转写失败{}", {
                    if short.is_empty() {
                        String::new()
                    } else {
                        format!(": {short}")
                    }
                }),
                "err",
            );
            let lower = err_txt.to_lowercase();
            if ["out of memory", "oom", "alloc"]
                .iter()
                .any(|k| lower.contains(k))
            {
                push_log("    （显存不足，可关闭其他占显存的功能后重试）", "warn");
            }
        }
        push_event("setProgress", &[json!(d), json!(total)]);
    };

    let batch_result = run_transcription_batch(
        &video_paths,
        Some(&on_done),
        Some(&|m: &str| push_log(m, "info")),
        Some(crate::services::gates::gpu_stop() as &dyn CancelFlag),
    );
    let elapsed = t0.elapsed().as_secs_f64();

    let per_video = batch_result
        .get("per_video")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let ok_in_batch = per_video
        .iter()
        .filter(|tr| tr.get("ok").and_then(Value::as_bool) == Some(true))
        .count();
    let batch_ok = batch_result.get("ok").and_then(Value::as_bool) == Some(true);
    if !batch_ok {
        let err_txt = batch_result
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if ok_in_batch == 0 {
            push_log(
                &format!(
                    "  转写失败: {}",
                    err_txt.chars().take(200).collect::<String>()
                ),
                "err",
            );
            return json!({
                "ok": false, "results": {}, "ok_count": 0,
                "total": total, "skipped": skipped, "skipped_ids": skipped_ids,
                "error": batch_result.get("error").cloned().unwrap_or(Value::Null)
            });
        }
        push_log(
            &format!("  转写中止（{err_txt}），保留已完成的 {ok_in_batch} 个结果"),
            "warn",
        );
    }

    // Python 对位 for idx, vid in enumerate(vid_list)：vid = item[0]（回归锁见 assemble_transcribe_results）
    let mut results = assemble_transcribe_results(&items, &per_video, &model);

    if batch_ok {
        push_log(
            &format!("  转写完成（{total} 个视频，总耗时 {elapsed:.1}s）"),
            "info",
        );
    }

    // 保存 SRT 文件 + 索引
    if let Err(e) = save_transcribe_srt(&mut results) {
        push_log(&format!("  转写结果落盘失败: {e}"), "err");
    }
    // Python 对位 `not r.get("error")`：error 为 null/缺失/空串/False 均算成功
    let ok_count = results
        .values()
        .filter(|r| match r.get("error") {
            None | Some(Value::Null) => true,
            Some(Value::String(s)) => s.is_empty(),
            Some(Value::Bool(b)) => !*b,
            _ => false,
        })
        .count();
    if !batch_ok {
        // 「已取消」归一为「已停止」
        let raw_err = batch_result.get("error").cloned().unwrap_or(Value::Null);
        let err_txt = if raw_err.as_str() == Some("已取消") {
            json!("已停止")
        } else {
            raw_err
        };
        return json!({
            "ok": false, "results": results, "ok_count": ok_count,
            "total": total, "skipped": skipped, "skipped_ids": skipped_ids,
            "error": err_txt
        });
    }
    json!({
        "ok": true, "results": results, "ok_count": ok_count,
        "total": total, "skipped": skipped, "skipped_ids": skipped_ids,
        "error": Value::Null,
    })
}

/// items + 逐视频结果 → 结果表（键 = video_id = item[0]）；Python 对位 `results[vid] = ...`。
/// 回归锁：结果键用 video_id，SRT 不得落到视频旁。
fn assemble_transcribe_results(
    items: &[(String, String)],
    per_video: &[Value],
    model: &str,
) -> Map<String, Value> {
    let mut results = Map::new();
    for (idx, (vid, _)) in items.iter().enumerate() {
        let empty = json!({"ok": false, "error": "无结果"});
        let tr = per_video.get(idx).unwrap_or(&empty);
        if tr.get("ok").and_then(Value::as_bool) != Some(true) {
            // Python 对位：错误条目不带空 srt 键
            results.insert(
                vid.clone(),
                json!({
                    "error": tr.get("error").cloned().unwrap_or(json!("转写失败")),
                }),
            );
        } else {
            results.insert(
                vid.clone(),
                json!({
                    "srt": tr.get("srt").cloned().unwrap_or(json!("")),
                    "language": tr.get("language").cloned().unwrap_or(json!("")),
                    "model": model,
                    "error": Value::Null,
                    // Python 对位: bool(tr.get("silent"))——无语音标记回传前端
                    "silent": truthy(tr.get("silent")),
                }),
            );
        }
    }
    results
}

/// 保存 SRT 文件 + 转录索引（transcribe.db）。
fn save_transcribe_srt(results: &mut Map<String, Value>) -> std::io::Result<()> {
    let srt_dir = crate::services::workspace_paths::transcribe_srt_dir();
    std::fs::create_dir_all(&srt_dir)?;
    let mut records: Vec<(String, String, String)> = Vec::new();
    for (vid, data) in results.iter_mut() {
        let has_err = match data.get("error") {
            None | Some(Value::Null) => false,
            Some(Value::String(s)) => !s.is_empty(),
            Some(Value::Bool(b)) => *b,
            Some(_) => true,
        };
        if has_err {
            continue;
        }
        let srt = data.get("srt").and_then(Value::as_str).unwrap_or("");
        if srt.trim().is_empty() {
            continue;
        }
        let srt = srt.replace('\n', "\r\n");
        if let Err(e) = std::fs::write(srt_dir.join(format!("{vid}.srt")), srt) {
            if let Some(m) = data.as_object_mut() {
                m.insert("error".to_string(), json!(format!("SRT 写入失败: {e}")));
            }
            push_log(&format!("SRT 写入失败 ({vid}): {e}"), "err");
            continue;
        }
        let lang = data
            .get("language")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let model = data
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        records.push((vid.clone(), lang, model));
    }
    if records.is_empty() {
        return Ok(());
    }
    save_transcript_records(&records)
}

/// 写入或更新转录索引（transcribe.db）。
pub fn save_transcript_records(records: &[(String, String, String)]) -> std::io::Result<()> {
    if records.is_empty() {
        return Ok(());
    }
    with_db_tx(&transcribe_db_file(), TRANSCRIBE_SCHEMA, false, |tx| {
        let mut stmt = tx.prepare(
            "INSERT OR REPLACE INTO transcripts (vid, language, model) VALUES (?1, ?2, ?3)",
        )?;
        for (vid, lang, model) in records {
            stmt.execute(rusqlite::params![vid, lang, model])?;
        }
        Ok(())
    })
}

/// 批量读取转录索引（vids=None 时全量）。
pub fn load_transcript_map(vids: Option<&[String]>) -> std::collections::HashMap<String, (String, String)> {
    let db = transcribe_db_file();
    if !db.exists() {
        return std::collections::HashMap::new();
    }
    if let Some(keys) = vids {
        if keys.is_empty() {
            return std::collections::HashMap::new();
        }
    }
    with_db(&db, TRANSCRIBE_SCHEMA, false, |conn| {
        let mut out = std::collections::HashMap::new();
        match vids {
            Some(keys) => {
                let mut stmt =
                    conn.prepare("SELECT language, model FROM transcripts WHERE vid = ?1")?;
                for vid in keys {
                    let mut rows = stmt.query([vid])?;
                    if let Some(r) = rows.next()? {
                        out.insert(vid.clone(), (r.get(0)?, r.get(1)?));
                    }
                }
            }
            None => {
                let mut stmt = conn.prepare("SELECT vid, language, model FROM transcripts")?;
                let mut rows = stmt.query([])?;
                while let Some(r) = rows.next()? {
                    out.insert(r.get(0)?, (r.get(1)?, r.get(2)?));
                }
            }
        }
        Ok(out)
    })
    .unwrap_or_default()
}

/// 重命名转录数据库中的视频 ID。
pub fn rename_transcript_vid(old_vid: &str, new_vid: &str) {
    let db = transcribe_db_file();
    if !db.exists() {
        return;
    }
    let _ = with_db_tx(&db, TRANSCRIBE_SCHEMA, false, |tx| {
        let exists = tx
            .query_row(
                "SELECT 1 FROM transcripts WHERE vid = ?1",
                [old_vid],
                |r| r.get::<_, i64>(0),
            )
            .is_ok();
        if !exists {
            return Ok(());
        }
        tx.execute("DELETE FROM transcripts WHERE vid = ?1", [new_vid])?;
        tx.execute(
            "UPDATE transcripts SET vid = ?1 WHERE vid = ?2",
            rusqlite::params![new_vid, old_vid],
        )?;
        Ok(())
    });
}

/// 获取指定视频的转录内容（读 SRT 文件）。
pub fn get_transcribe_transcript(video_id: &str) -> Value {
    let srt_file =
        crate::services::workspace_paths::transcribe_srt_dir().join(format!("{video_id}.srt"));
    if srt_file.exists() {
        let srt_text = match std::fs::read_to_string(&srt_file) {
            Ok(s) => s,
            Err(e) => return json!({"ok": false, "text": "", "error": e.to_string()}),
        };
        let srt_text = srt_text.replace("\r\n", "\n").replace('\r', "\n");
        let db = transcribe_db_file();
        let lang = if db.exists() {
            with_db(&db, TRANSCRIBE_SCHEMA, false, |conn| {
                conn.query_row(
                    "SELECT language FROM transcripts WHERE vid = ?1",
                    [video_id],
                    |r| r.get::<_, String>(0),
                )
                .or(Ok(String::new()))
            })
            .unwrap_or_default()
        } else {
            String::new()
        };
        return json!({"ok": true, "text": srt_text, "language": lang});
    }
    json!({"ok": false, "text": ""})
}

/// 清除所有转录数据（SRT 文件 + 索引）。
pub fn clear_transcribe_transcripts() -> Value {
    let db = transcribe_db_file();
    if db.exists() {
        if let Err(e) = with_db_tx(&db, TRANSCRIBE_SCHEMA, false, |tx| {
            tx.execute("DELETE FROM transcripts", [])?;
            Ok(())
        }) {
            return json!({"ok": false, "error": format!("清除转写数据失败: {e}")});
        }
    }
    let srt_dir = crate::services::workspace_paths::transcribe_srt_dir();
    if srt_dir.exists() {
        let _ = std::fs::remove_dir_all(srt_dir);
    }
    json!({"ok": true, "message": "已清除所有语音转写数据"})
}

/// 已有转录的视频 ID 列表。
pub fn get_transcribe_transcribed_ids() -> Value {
    let db = transcribe_db_file();
    if !db.exists() {
        return json!([]);
    }
    let vids = with_db(&db, TRANSCRIBE_SCHEMA, false, |conn| {
        let mut stmt = conn.prepare("SELECT vid FROM transcripts")?;
        let res = stmt
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(res)
    })
    .unwrap_or_default();
    json!(vids)
}

/// 导出 SRT 拦截原因（当前模型无逐句时间戳时给出）；Python `_srt_export_block_reason` 对位。
fn srt_export_block_reason() -> Option<String> {
    let current = get_current_model();
    let meta = model_meta(&current);
    let no_ts = meta.is_some_and(|m| !m.timestamps);
    if no_ts {
        let title = meta.map(|m| m.title).unwrap_or("当前模型");
        return Some(format!(
            "{title} 无逐句时间戳，无法导出字幕；请更换右键转写模型后重试（更换后导出会自动重新转写）"
        ));
    }
    None
}

/// 原转录由无时间戳模型生成的视频 key 集合。
fn stale_srt_keys(items: &[(String, String)]) -> std::collections::HashSet<String> {
    let no_ts: Vec<&str> = TRANSCRIBE_MODELS
        .iter()
        .filter(|m| !m.timestamps)
        .map(|m| m.key)
        .collect();
    let vids: Vec<String> = items.iter().map(|(v, _)| v.clone()).collect();
    let store = load_transcript_map(Some(&vids));
    items
        .iter()
        .filter(|(vid, _)| {
            store
                .get(vid)
                .is_some_and(|(_, m)| no_ts.contains(&m.as_str()))
        })
        .map(|(vid, _)| vid.clone())
        .collect()
}

/// 重新转写无时间戳模型生成的旧转录（需持有 _gpu_task_lock）。
fn retranscribe_stale(stale: &[(String, String)]) {
    push_log(
        &format!(
            "检测到 {} 个视频的原转写模型无时间戳，自动重新转写…",
            stale.len()
        ),
        "info",
    );
    let _ = transcribe_videos(stale);
}

pub fn export_srt(items: &[(String, String)]) -> Value {
    if let Some(block) = srt_export_block_reason() {
        return json!({"ok": false, "exported": 0, "errors": [block], "need_model_change": true});
    }

    let mut stale_keys = stale_srt_keys(items);
    if !stale_keys.is_empty() {
        let Some(_gpu_lock) = crate::services::gates::try_gpu_task_lock() else {
            return json!({"ok": false, "exported": 0,
                          "errors": ["已有 GPU 任务在运行，请等待完成后再试"]});
        };
        crate::services::gates::gpu_stop().reset();
        let stale: Vec<(String, String)> = items
            .iter()
            .filter(|(vid, _)| stale_keys.contains(vid))
            .cloned()
            .collect();
        retranscribe_stale(&stale);
        drop(_gpu_lock);
        stale_keys = stale_srt_keys(items);
    }

    if crate::services::gates::gpu_stop().is_cancelled() {
        return json!({"ok": false, "exported": 0, "errors": ["已停止"], "cancelled": true});
    }

    let mut exported = 0usize;
    let mut errors: Vec<String> = Vec::new();
    let srt_dir = crate::services::workspace_paths::transcribe_srt_dir();
    for (vid, vpath) in items {
        let name = file_name(vpath);
        if stale_keys.contains(vid) {
            errors.push(format!("{name}: 重新转写失败，已跳过"));
            continue;
        }
        let src = srt_dir.join(format!("{vid}.srt"));
        if !src.exists() {
            errors.push(format!("{name}: 无转写数据"));
            continue;
        }
        let dest = std::path::Path::new(vpath).with_extension("srt");
        // Python shutil.copy2
        match std::fs::copy(
            hammy_engine::utils::to_long_path(&src),
            hammy_engine::utils::to_long_path(&dest),
        ) {
            Ok(_) => exported += 1,
            Err(e) => errors.push(format!("{name}: {e}")),
        }
    }
    json!({"ok": exported > 0, "exported": exported, "errors": errors})
}

/// 导出 SRT 并翻译为中文（.zh.srt；本地推理集成时翻译走本地 llama-server）。
pub fn export_srt_translated(items: &[(String, String)]) -> Value {
    // 当前模型无逐句时间戳：导出拦截（锁前判定，Python 同序）
    if let Some(block) = srt_export_block_reason() {
        return json!({"ok": false, "exported": 0, "errors": [block], "need_model_change": true});
    }
    let Some(_gpu_lock) = crate::services::gates::try_gpu_task_lock() else {
        return json!({"ok": false, "exported": 0, "errors": ["已有 GPU 任务在运行，请等待完成后再试"]});
    };
    crate::services::gates::gpu_stop().reset();

    let outcome = (|| -> Value {
        let cfg = crate::services::config_store::load_config().unwrap_or(json!({}));
        let mut ai_cfg = cfg.get("ai").cloned().unwrap_or(json!({}));

        // 本地推理集成：翻译改走本地 llama-server
        let ov = crate::services::llama_integration::ai_override();
        if let (Some(dst), Some(src)) = (
            ai_cfg.as_object_mut(),
            ov.as_ref().and_then(Value::as_object),
        ) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }
        let api_key = ai_cfg.get("api_key").and_then(Value::as_str).unwrap_or("");
        let base_url = ai_cfg.get("base_url").and_then(Value::as_str).unwrap_or("");
        let model = ai_cfg.get("model").and_then(Value::as_str).unwrap_or("");
        let workers =
            crate::services::llama_cpp::py_int(ai_cfg.get("ai_workers"), 4).max(1) as usize;
        if base_url.is_empty() {
            return json!({"ok": false, "exported": 0, "errors": ["未配置 AI 服务地址（请先在 AI 配置页填写）"]});
        }

        // SenseVoice 生成的旧转录先自动重转录（已持锁）
        let mut stale_keys = stale_srt_keys(items);
        if !stale_keys.is_empty() {
            let stale: Vec<(String, String)> = items
                .iter()
                .filter(|(vid, _)| stale_keys.contains(vid))
                .cloned()
                .collect();
            retranscribe_stale(&stale);
            stale_keys = stale_srt_keys(items);
            // Python 对位：重转写停 llama（让出显存），翻译前恢复
            if ov.is_some() {
                crate::services::llama_cpp::ensure_llama_running();
            }
        }

        let srt_dir = crate::services::workspace_paths::transcribe_srt_dir();
        struct Task {
            // 原始 items 下标（Python tasks 元组首位；进度序号按它，跳过项不漂移）
            idx: usize,
            vpath: String,
            src: PathBuf,
            dest: PathBuf,
        }
        let mut tasks: Vec<Task> = Vec::new();
        let mut errors: Vec<String> = Vec::new();
        let total = items.len();
        for (idx, (vid, vpath)) in items.iter().enumerate() {
            let src = srt_dir.join(format!("{vid}.srt"));
            let name = file_name(vpath);
            if stale_keys.contains(vid) {
                errors.push(format!("{name}: 重新转写失败，已跳过"));
                push_log(
                    &format!("  [{}/{}] {name} — 重新转写失败，已跳过", idx + 1, total),
                    "err",
                );
                continue;
            }
            if !src.exists() {
                errors.push(format!("{name}: 无转写数据"));
                push_log(
                    &format!("  [{}/{}] {name} — 无转写数据", idx + 1, total),
                    "err",
                );
                continue;
            }
            let dest = std::path::Path::new(vpath).with_extension("zh.srt");
            tasks.push(Task {
                idx,
                vpath: vpath.clone(),
                src,
                dest,
            });
        }

        if tasks.is_empty() {
            return json!({"ok": false, "exported": 0, "errors": errors});
        }

        push_log(
            &format!(
                "正在翻译 {} 个字幕文件（单文件 {workers} 并发）…",
                tasks.len()
            ),
            "info",
        );

        let mut exported = 0usize;
        let mut cancelled = false;
        for (task_pos, task) in tasks.iter().enumerate() {
            let idx = task.idx;
            if crate::services::gates::gpu_stop().is_cancelled() {
                push_log(
                    &format!("  翻译已停止，剩余 {} 个文件未处理", tasks.len() - task_pos),
                    "warn",
                );
                cancelled = true;
                break;
            }
            let name = file_name(&task.vpath);
            match crate::services::srt_translate::translate_srt_file(
                &task.src,
                &task.dest,
                api_key,
                base_url,
                model,
                workers,
                Some(&|m: &str| push_log(m, "info")),
                Some(crate::services::gates::gpu_stop() as &dyn CancelFlag),
                cfg.get("prompt_language")
                    .and_then(Value::as_str)
                    .unwrap_or("zh"),
            ) {
                Ok(()) => {
                    exported += 1;
                    push_log(
                        &format!(
                            "  [{}/{}] {name} — 已导出 {}",
                            idx + 1,
                            total,
                            file_name(&task.dest.to_string_lossy())
                        ),
                        "info",
                    );
                }
                Err(crate::services::srt_translate::SrtTranslateError::Cancelled) => {
                    push_log(&format!("  翻译已停止，已完成 {exported}/{total}"), "warn");
                    cancelled = true;
                    break;
                }
                Err(e) => {
                    let msg = e.to_string();
                    errors.push(format!("{name}: {msg}"));
                    push_log(
                        &format!(
                            "  [{}/{}] {name} — 翻译失败: {}",
                            task.idx + 1,
                            total,
                            msg.chars().take(100).collect::<String>()
                        ),
                        "err",
                    );
                }
            }
        }

        push_log(
            &format!(
                "  翻译{}：成功 {exported}/{total}",
                if cancelled { "中止" } else { "完成" }
            ),
            "info",
        );
        let mut out = json!({"ok": exported > 0, "exported": exported, "errors": errors});
        if cancelled {
            out["cancelled"] = json!(true);
        }
        out
    })();

    outcome
}

fn file_name(p: &str) -> String {
    std::path::Path::new(p)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| p.to_string())
}

// ═══ 测试 ═══════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::test_util::test_lock;
    use crate::services::workspace_paths::set_workspace_root_for_tests;
    use crate::services::workspace_store::reset_for_tests;
    use hammy_infra::downloader::{Http, HttpRequest, HttpResponse, HttpSeamError, SleepFn};

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hammy_transcribe_{name}_{}_{}",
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
        reset_for_tests();
    }

    // ── 模型表与路径 ──

    /// TRANSCRIBE_MODELS 表锁定（与 Python 逐键逐值对照，数组序 = dict 插入序）。
    #[test]
    fn transcribe_models_table_locked() {
        /// 模型表行形态（6 个 &'static str 字段 + 2 个 bool）。
        type ModelRow = (
            &'static str,
            &'static str,
            &'static str,
            &'static str,
            &'static str,
            &'static str,
            bool,
            bool,
        );
        let got: Vec<ModelRow> = TRANSCRIBE_MODELS
            .iter()
            .map(|m| {
                (
                    m.key,
                    m.title,
                    m.family,
                    m.gguf,
                    m.hf_repo,
                    m.desc,
                    m.recommended,
                    m.timestamps,
                )
            })
            .collect();
        assert_eq!(
            got,
            [
                (
                    "whisper-turbo",
                    "whisper-turbo",
                    "whisper",
                    "whisper-large-v3-turbo-Q8_0.gguf",
                    "handy-computer/whisper-large-v3-turbo-gguf",
                    "多语言快速转写",
                    true,
                    true
                ),
                (
                    "moss",
                    "MOSS-Diarize",
                    "moss",
                    "MOSS-Transcribe-Diarize-Q8_0.gguf",
                    "handy-computer/moss-transcribe-diarize-gguf",
                    "多语言，配置要求略高，适合生成字幕",
                    false,
                    true
                ),
                (
                    "sensevoice",
                    "SenseVoice-Small",
                    "sensevoice",
                    "SenseVoiceSmall-Q8_0.gguf",
                    "handy-computer/SenseVoiceSmall-gguf",
                    "中英日韩粤，无逐句时间戳，导出字幕不可用",
                    false,
                    false
                ),
            ]
        );
        // size_label 单列（元组放不下）
        let sizes: Vec<&str> = TRANSCRIBE_MODELS.iter().map(|m| m.size_label).collect();
        assert_eq!(sizes, ["~850MB", "~1GB", "~240MB"]);
        assert_eq!(DEFAULT_MODEL, "whisper-turbo");
        assert_eq!(DEFAULT_INJECT_MODEL, "sensevoice");
        assert_eq!(INSTALL_TIMEOUT_SEC, 600.0);
        assert_eq!(TIMEOUT_PER_VIDEO_SEC, 0.25);
        assert_eq!(TIMEOUT_FLAT_SEC, 120.0);
        assert_eq!(TIMEOUT_NO_DURATION_SEC, 600.0);
    }

    /// `_batch_timeout` 口径：未知时长/探针失败 → 600/个 + 平底 120。
    #[test]
    fn batch_timeout_unknown_duration_flat_budget() {
        let _g = test_lock();
        set_roots(temp("bt_ws"), temp("bt_app"));
        let got = batch_timeout(&["缺失甲.mp4".to_string(), "缺失乙.mp4".to_string()]);
        assert!((got - (TIMEOUT_FLAT_SEC + 2.0 * TIMEOUT_NO_DURATION_SEC)).abs() < 1e-9);
    }

    /// VAD 元数据与就绪/路径（未安装 → None）。
    #[test]
    fn vad_meta_and_path() {
        let (gguf, hf_repo, size_label) = VAD_MODEL_META;
        assert_eq!(gguf, "silero-vad-v6.2-F32.gguf");
        assert_eq!(hf_repo, "handy-computer/silero-vad-v6.2-gguf");
        assert_eq!(size_label, "~1.2MB");
        // 工作区未放模型 → 未就绪
        let _g = crate::services::test_util::test_lock();
        crate::services::workspace_paths::set_workspace_root_for_tests(temp("vad_ws"));
        crate::services::workspace_store::reset_for_tests();
        assert!(vad_model_path().is_none());
        assert!(!vad_ready());
    }

    /// Python 直译：未知模型 → None（在盘命中由 is_model_installed_layout 覆盖）。
    #[test]
    fn model_path_unknown_model() {
        assert!(model_path("nope").is_none());
        assert!(model_path("").is_none());
    }

    /// is_model_installed：伪造 model_dir 布局（缺 gguf / 完整 / 未知键）。
    #[test]
    fn is_model_installed_layout() {
        let _g = test_lock();
        let app = temp("installed_app");
        set_roots(temp("installed_ws"), app.clone());
        // 未下载
        assert!(!is_model_installed("whisper-turbo"));
        // 目录存在但缺 gguf
        let dir = model_dir()
            .join("handy-computer")
            .join("whisper-large-v3-turbo-gguf");
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!is_model_installed("whisper-turbo"));
        // 补 gguf → 完整
        let gguf = dir.join("whisper-large-v3-turbo-Q8_0.gguf");
        std::fs::write(&gguf, b"x").unwrap();
        assert!(is_model_installed("whisper-turbo"));
        assert_eq!(model_path("whisper-turbo").unwrap(), gguf);
        // 未知模型
        assert!(!is_model_installed("nope"));
    }

    /// get_current_model / get_inject_model：默认/配置命中/非法值回退默认。
    #[test]
    fn get_current_and_inject_model_fallback() {
        let _g = test_lock();
        set_roots(temp("cur_ws"), temp("cur_app"));
        // 无配置文件 → 默认（Python load_transcribe_config 兜底默认集）
        assert_eq!(get_current_model(), "whisper-turbo");
        assert_eq!(get_inject_model(), "sensevoice");
        // 配置命中
        update_transcribe_config(|c| {
            c.insert("model".to_string(), json!("moss"));
            c.insert("inject_model".to_string(), json!("whisper-turbo"));
            Mutate::Modified
        })
        .unwrap();
        reset_for_tests();
        assert_eq!(get_current_model(), "moss");
        assert_eq!(get_inject_model(), "whisper-turbo");
        // 配置非法值 → 默认
        update_transcribe_config(|c| {
            c.insert("model".to_string(), json!("not-a-model"));
            c.insert("inject_model".to_string(), json!("nope"));
            Mutate::Modified
        })
        .unwrap();
        reset_for_tests();
        assert_eq!(get_current_model(), "whisper-turbo");
        assert_eq!(get_inject_model(), "sensevoice");
        // 配置空串 → 默认（Python `or DEFAULT` 真值链）
        update_transcribe_config(|c| {
            c.insert("model".to_string(), json!(""));
            c.insert("inject_model".to_string(), json!(""));
            Mutate::Modified
        })
        .unwrap();
        reset_for_tests();
        assert_eq!(get_current_model(), "whisper-turbo");
        assert_eq!(get_inject_model(), "sensevoice");
    }

    /// get_status 键序与 models/installed 条目键序锁定。
    #[test]
    fn get_status_shape_and_key_order() {
        let _g = test_lock();
        let app = temp("status_app");
        set_roots(temp("status_ws"), app.clone());
        // 全空：未安装形态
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
                "models",
                "installed",
                "current_model",
                "inject_model",
            ]
        );
        assert_eq!(st["dir_exists"], false);
        assert_eq!(st["venv_exists"], false);
        assert_eq!(st["model_exists"], false);
        assert_eq!(st["ready"], false);
        assert_eq!(
            st["dir_path"],
            transcribe_dir().to_string_lossy().to_string()
        );
        assert_eq!(st["current_model"], "whisper-turbo");
        assert_eq!(st["inject_model"], "sensevoice");
        // models 为全部候选（3 个；无 inject_models 重复键）
        let models = st["models"].as_array().unwrap();
        assert_eq!(models.len(), 3);
        let mkeys: Vec<&str> = models[0]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            mkeys,
            [
                "title",
                "family",
                "gguf",
                "hf_repo",
                "desc",
                "size_label",
                "recommended",
                "timestamps",
                "key",
            ]
        );
        assert_eq!(models[0]["key"], "whisper-turbo");
        assert_eq!(models[1]["key"], "moss");
        let ikeys: Vec<&str> = st["installed"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(ikeys, ["whisper-turbo", "moss", "sensevoice"]);
        assert_eq!(st["installed"]["whisper-turbo"], false);

        // 伪造布局：venv + 字幕模型 + 配置 current=moss
        std::fs::create_dir_all(venv_dir().join("Scripts")).unwrap();
        std::fs::write(venv_python_path(&venv_dir()), b"py").unwrap();
        let gguf = model_dir()
            .join("handy-computer")
            .join("moss-transcribe-diarize-gguf")
            .join("MOSS-Transcribe-Diarize-Q8_0.gguf");
        std::fs::create_dir_all(gguf.parent().unwrap()).unwrap();
        std::fs::write(&gguf, b"x").unwrap();
        update_transcribe_config(|c| {
            c.insert("model".to_string(), json!("moss"));
            Mutate::Modified
        })
        .unwrap();
        reset_for_tests();
        let st = get_status();
        assert_eq!(st["dir_exists"], true);
        assert_eq!(st["venv_exists"], true);
        assert_eq!(st["model_exists"], true);
        assert_eq!(st["ready"], true);
        assert_eq!(st["current_model"], "moss");
        assert_eq!(st["installed"]["moss"], true);
        assert_eq!(st["installed"]["whisper-turbo"], false);
    }

    /// inject_ready：venv 缺失 / venv 就绪但注入模型缺失 / 全就绪。
    #[test]
    fn inject_ready_states() {
        let _g = test_lock();
        let app = temp("ir_app");
        set_roots(temp("ir_ws"), app.clone());
        // 无 venv
        assert!(!inject_ready());
        // venv 就绪但 sensevoice 未下载
        std::fs::create_dir_all(venv_dir().join("Scripts")).unwrap();
        std::fs::write(venv_python_path(&venv_dir()), b"py").unwrap();
        assert!(!inject_ready());
        // 注入模型在盘 → 就绪
        let gguf = model_dir()
            .join("handy-computer")
            .join("SenseVoiceSmall-gguf")
            .join("SenseVoiceSmall-Q8_0.gguf");
        std::fs::create_dir_all(gguf.parent().unwrap()).unwrap();
        std::fs::write(&gguf, b"x").unwrap();
        assert!(inject_ready());
    }

    // ── 脚本黄金串 ──

    /// TRANSCRIBE_WORKER 与 Python 原文（黄金串 fixture）diff 为零。
    #[test]
    fn transcribe_script_matches_python_golden() {
        const GOLDEN: &str = include_str!("../../tests/fixtures/transcribe_worker.py");
        assert_eq!(TRANSCRIBE_WORKER, GOLDEN);
        // 关键行抽查（黄金串损坏时的可读失败信息）
        assert!(TRANSCRIBE_WORKER.starts_with("\"\"\"转写 worker"));
        assert!(TRANSCRIBE_WORKER.contains("import transcribe_cpp as tc"));
        assert!(TRANSCRIBE_WORKER.contains("'silent': True"));
        assert!(TRANSCRIBE_WORKER.contains("{'done': True, 'per_video': per_video}"));
    }

    // ── params 构造 ──

    /// build_transcribe_params：JSON 键序与 Python dict 字面量序一致（负值 max_chars 原样透传）。
    #[test]
    fn transcribe_params_shape() {
        let _g = test_lock();
        set_roots(temp("params_ws"), temp("params_app"));
        let params = build_transcribe_params(
            &["a.mp4".to_string(), "b.mp4".to_string()],
            Path::new(r"C:\m"),
            "whisper",
            r"C:\ff\ffmpeg.exe",
            Path::new(r"C:\v"),
            "srt",
            None,
            Some(60.0),
            Some(true),
            None,
        );
        assert_eq!(
            params.to_string(),
            concat!(
                r#"{"video_paths":["a.mp4","b.mp4"],"model_path":"C:\\m","family":"whisper","timestamps":true,"inject_win_sec":60.0,"workers":2,"ffmpeg":"C:\\ff\\ffmpeg.exe","#,
                r#""venv_site_packages":"C:\\v\\Lib\\site-packages","vad_model":"","mode":"srt"}"#
            )
        );
        // text 模式：max_chars → inject_win_sec → vad_model 位于 mode 之前
        let p2 = build_transcribe_params(
            &["a.mp4".to_string()],
            Path::new("m"),
            "sensevoice",
            "ff",
            Path::new("v"),
            "text",
            Some(-5),
            Some(30.0),
            None,
            Some(Path::new("vad.gguf")),
        );
        let keys: Vec<&str> = p2.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            [
                "video_paths",
                "model_path",
                "family",
                "workers",
                "ffmpeg",
                "venv_site_packages",
                "max_chars",
                "inject_win_sec",
                "vad_model",
                "mode",
            ]
        );
        assert_eq!(p2["max_chars"], -5);
        assert_eq!(p2["inject_win_sec"], 30.0);
        assert_eq!(p2["vad_model"], "vad.gguf");
        assert_eq!(p2["mode"], "text");
        // workers 取模块配置（缺省 2）；恒无 timestamps
        assert!(p2.get("language").is_none());
        assert_eq!(p2["workers"], 2);
        assert!(p2.get("timestamps").is_none());
        // vad_model 空串 = 未下载（脚本内整段推理）
        let p3 = build_transcribe_params(
            &["a.mp4".to_string()],
            Path::new("m"),
            "sensevoice",
            "ff",
            Path::new("v"),
            "text",
            Some(0),
            Some(30.0),
            None,
            Some(Path::new("")),
        );
        assert_eq!(p3["vad_model"], "");
    }

    // ── stdout 行协议解析 ──

    /// _on_line 分支：log 行 / idx 行（乱序填坑）/ done 汇总行忽略 / 非 JSON 忽略 / idx 优先。
    #[test]
    fn transcribe_line_parsing() {
        let mut st = BatchState::default();
        let logs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let dones: Arc<Mutex<Vec<(i64, Value)>>> = Arc::new(Mutex::new(Vec::new()));

        let log_cb = {
            let logs = Arc::clone(&logs);
            move |m: &str| logs.lock().unwrap().push(m.to_string())
        };
        let done_cb = {
            let dones = Arc::clone(&dones);
            move |i: i64, e: &Value| dones.lock().unwrap().push((i, e.clone()))
        };
        let missing = json!({"ok": false, "srt": "", "error": "缺失"});

        // 空行 / 非 JSON / 非 dict → 忽略
        handle_transcribe_line(&mut st, "   ", None, None, &missing);
        handle_transcribe_line(&mut st, "not json", None, None, &missing);
        handle_transcribe_line(&mut st, "[1, 2]", None, None, &missing);
        assert!(st.per_video.is_empty());

        // log 行
        handle_transcribe_line(
            &mut st,
            r#"{"log": "加载模型"}"#,
            None,
            Some(&log_cb),
            &missing,
        );
        assert_eq!(logs.lock().unwrap().as_slice(), ["加载模型".to_string()]);

        // idx=2 先到：0/1 填坑 {"ok":false,"srt":"","error":"缺失"}，键序保留去 idx
        handle_transcribe_line(
            &mut st,
            r#"{"idx": 2, "ok": true, "srt": "B", "language": "ja"}"#,
            Some(&done_cb),
            None,
            &missing,
        );
        assert_eq!(st.per_video.len(), 3);
        assert_eq!(
            st.per_video[0],
            json!({"ok": false, "srt": "", "error": "缺失"})
        );
        assert_eq!(
            st.per_video[2].to_string(),
            r#"{"ok":true,"srt":"B","language":"ja"}"#
        );
        assert_eq!(dones.lock().unwrap()[0].0, 2);

        // idx=0 补位
        handle_transcribe_line(
            &mut st,
            r#"{"idx": 0, "ok": false, "srt": "", "error": "炸了"}"#,
            Some(&done_cb),
            None,
            &missing,
        );
        assert_eq!(
            st.per_video[0],
            json!({"ok": false, "srt": "", "error": "炸了"})
        );

        // idx 行同时带 log：idx 分支优先（Python elif 序），不触发 on_log
        handle_transcribe_line(
            &mut st,
            r#"{"idx": 1, "ok": true, "log": "x"}"#,
            Some(&done_cb),
            Some(&log_cb),
            &missing,
        );
        assert_eq!(logs.lock().unwrap().len(), 1);
        assert_eq!(st.per_video[1]["ok"], true);

        // done 汇总行：不取最终结果（无 idx 无 log → 忽略）
        handle_transcribe_line(
            &mut st,
            r#"{"done": true, "per_video": [{"ok": true}]}"#,
            None,
            None,
            &missing,
        );
        assert_eq!(st.per_video.len(), 3);
        // done=false 同为无 idx 无 log → 忽略
        handle_transcribe_line(&mut st, r#"{"done": false}"#, None, Some(&log_cb), &missing);
        assert_eq!(logs.lock().unwrap().len(), 1);
    }

    /// 回归锁：结果键必须是 video_id（item[0]）而非路径（item[1]）。
    #[test]
    fn transcribe_results_keyed_by_video_id() {
        let items = vec![(
            "abc123def4567890".to_string(),
            r"D:\vids\中文 a.mp4".to_string(),
        )];
        let per_ok = vec![json!({
            "ok": true,
            "srt": "1\n00:00:00,000 --> 00:00:01,000\n你好",
            "language": "zh",
        })];
        let r = assemble_transcribe_results(&items, &per_ok, "whisper-turbo");
        assert_eq!(r.len(), 1);
        assert!(r.contains_key("abc123def4567890"), "键必须是 video_id");
        assert!(!r.contains_key(r"D:\vids\中文 a.mp4"), "路径不得成为键");
        assert_eq!(r["abc123def4567890"]["model"], "whisper-turbo");
        assert_eq!(r["abc123def4567890"]["language"], "zh");
        assert!(r["abc123def4567890"]["srt"]
            .as_str()
            .unwrap()
            .contains("你好"));

        let per_err = vec![json!({"ok": false, "error": "boom"})];
        let r2 = assemble_transcribe_results(&items, &per_err, "whisper-turbo");
        assert_eq!(r2["abc123def4567890"]["error"], "boom");
        // 逐视频越前跳号：缺项按"无结果"错误条目补位
        let r3 = assemble_transcribe_results(&items, &[], "whisper-turbo");
        assert_eq!(r3["abc123def4567890"]["error"], "无结果");
    }

    /// text 模式填坑键：`{"ok":false,"text":"","error":"缺失"}`。
    #[test]
    fn transcribe_line_missing_entry_text_mode() {
        let mut st = BatchState::default();
        let missing = json!({"ok": false, "text": "", "error": "缺失"});
        handle_transcribe_line(
            &mut st,
            r#"{"idx": 1, "ok": true, "text": "T"}"#,
            None,
            None,
            &missing,
        );
        assert_eq!(st.per_video.len(), 2);
        assert_eq!(
            st.per_video[0],
            json!({"ok": false, "text": "", "error": "缺失"})
        );
        assert_eq!(st.per_video[1].to_string(), r#"{"ok":true,"text":"T"}"#);
    }

    /// finish_transcription 各分支：取消/超时/失败尾部截断/无输出。
    #[test]
    fn finish_transcription_branches() {
        let st = BatchState {
            per_video: vec![json!({"ok": true, "srt": "A"})],
        };
        // 取消：保留已收到的 per_video
        let r = finish_transcription(RC_CANCEL, "", st.clone_state());
        assert_eq!(
            r.to_string(),
            r#"{"ok":false,"per_video":[{"ok":true,"srt":"A"}],"error":"已取消"}"#
        );
        // 超时
        let r = finish_transcription(RC_TIMEOUT, "", st.clone_state());
        assert_eq!(r["error"], "转写超时");
        // 失败：err_tail 非空取尾部，空则"子进程异常退出"
        let r = finish_transcription(1, "boom", st.clone_state());
        assert_eq!(r["error"], "转写失败: boom");
        let r = finish_transcription(-9, "", st.clone_state());
        assert_eq!(r["error"], "转写失败: 子进程异常退出");
        // err_tail[-500:] 截尾
        let long = "x".repeat(600);
        let r = finish_transcription(1, &long, st.clone_state());
        let err = r["error"].as_str().unwrap();
        assert_eq!(err.chars().count(), "转写失败: ".chars().count() + 500);
        assert!(err.ends_with(&long[100..]));

        // 成功：逐条累积结果即最终结果（无 done 汇总行）
        let r = finish_transcription(0, "", st.clone_state());
        assert_eq!(r["ok"], true);
        assert_eq!(r["per_video"], Value::Array(st.per_video.clone()));
        // 成功：什么都没有 → 转写无输出
        let r = finish_transcription(0, "", BatchState::default());
        assert_eq!(
            r.to_string(),
            r#"{"ok":false,"per_video":[],"error":"转写无输出"}"#
        );
    }

    /// Python 直译 TestWorkDirCleanup：工作目录运行中存在、结束后清理（含残留）。
    mod work_dir_lifecycle {
        use super::*;

        fn run_with(spawn: &BatchSpawn<'_>) -> Option<String> {
            let mut per_video: Vec<Value> = Vec::new();
            run_batch_script_impl(
                &json!({"video_paths": ["a.mp4"]}),
                &mut per_video,
                None,
                None,
                None,
                "转写",
                &spawn,
            )
        }

        #[test]
        fn workdir_exists_during_and_removed_after() {
            let box1: Arc<Mutex<(String, bool)>> = Arc::new(Mutex::new((String::new(), false)));
            let b2 = Arc::clone(&box1);
            let spawn = move |params: &Value,
                              _t: f64,
                              _s: Option<&dyn CancelFlag>,
                              _ol: Option<&dyn Fn(&str)>|
                  -> (i32, String, String) {
                let wd = params["work_dir"].as_str().unwrap().to_string();
                let v1 = std::path::Path::new(&wd).join("v1");
                std::fs::create_dir_all(&v1).unwrap();
                std::fs::write(v1.join("a.wav"), b"x").unwrap();
                let exists = std::path::Path::new(&wd).is_dir();
                *b2.lock().unwrap() = (wd, exists);
                (0, String::new(), String::new())
            };
            let err = run_with(&spawn);
            let (wd, exists_during) = box1.lock().unwrap().clone();
            assert!(exists_during, "运行中存在");
            assert_eq!(err.as_deref(), Some("转写无输出"));
            assert!(
                !std::path::Path::new(&wd).is_dir(),
                "结束后清理（含残留 wav）"
            );
        }

        #[test]
        fn workdir_removed_on_script_error() {
            let box1: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
            let b2 = Arc::clone(&box1);
            let spawn = move |params: &Value,
                              _t: f64,
                              _s: Option<&dyn CancelFlag>,
                              _ol: Option<&dyn Fn(&str)>|
                  -> (i32, String, String) {
                *b2.lock().unwrap() = params["work_dir"].as_str().unwrap().to_string();
                (1, String::new(), "boom".to_string())
            };
            let err = run_with(&spawn);
            let wd = box1.lock().unwrap().clone();
            assert!(err.as_deref().is_some_and(|e| e.contains("失败")));
            assert!(!std::path::Path::new(&wd).is_dir());
        }
    }

    impl BatchState {
        fn clone_state(&self) -> BatchState {
            BatchState {
                per_video: self.per_video.clone(),
            }
        }
    }

    // ── 转录入口（不依赖真实 venv 的分支） ──

    /// SenseVoice 可作右键转录模型（venv 缺失时命中前置就绪校验）。
    #[test]
    fn run_batch_allows_sensevoice() {
        let _g = test_lock();
        set_roots(temp("sv_ws"), temp("sv_app"));
        update_transcribe_config(|c| {
            c.insert("model".to_string(), json!("sensevoice"));
            Mutate::Modified
        })
        .unwrap();
        reset_for_tests();
        let r = run_transcription_batch(&["a.mp4".to_string()], None, None, None);
        assert_eq!(
            r.to_string(),
            r#"{"ok":false,"per_video":[],"error":"语音转写未安装或未就绪"}"#
        );
    }

    /// 未就绪早退（Python status["ready"] 检查）。
    #[test]
    fn run_batch_not_ready() {
        let _g = test_lock();
        set_roots(temp("nb_ws"), temp("nb_app"));
        let r = run_transcription_batch(&["a.mp4".to_string()], None, None, None);
        assert_eq!(
            r.to_string(),
            r#"{"ok":false,"per_video":[],"error":"语音转写未安装或未就绪"}"#
        );
    }

    /// venv 就绪但当前模型未下载 →「当前模型未下载」（就绪检查口径）。
    #[test]
    fn run_batch_model_missing() {
        let _g = test_lock();
        let app = temp("mm_app");
        set_roots(temp("mm_ws"), app.clone());
        std::fs::create_dir_all(venv_dir().join("Scripts")).unwrap();
        std::fs::write(venv_python_path(&venv_dir()), b"py").unwrap();
        let r = run_transcription_batch(&["a.mp4".to_string()], None, None, None);
        assert_eq!(r["ok"], false);
        assert_eq!(
            r["error"],
            "当前模型（whisper-turbo）未下载，请先在扩展功能页下载"
        );
    }

    /// python.exe 为无效占位 → 子进程启动失败 → RC_TIMEOUT →「转写超时」（Python Popen 失败返回 -1 同构）。
    #[test]
    fn run_batch_dead_python_times_out() {
        let _g = test_lock();
        let app = temp("dp_app");
        set_roots(temp("dp_ws"), app.clone());
        std::fs::create_dir_all(venv_dir().join("Scripts")).unwrap();
        std::fs::write(venv_python_path(&venv_dir()), b"not a real exe").unwrap();
        let gguf = model_dir()
            .join("handy-computer")
            .join("whisper-large-v3-turbo-gguf")
            .join("whisper-large-v3-turbo-Q8_0.gguf");
        std::fs::create_dir_all(gguf.parent().unwrap()).unwrap();
        std::fs::write(&gguf, b"x").unwrap();
        let r = run_transcription_batch(&["a.mp4".to_string()], None, None, None);
        assert_eq!(r["ok"], false);
        assert_eq!(r["error"], "转写超时");
    }

    /// run_inject_batch 未就绪早退（空列表不短路）。
    #[test]
    fn inject_batch_guards() {
        let _g = test_lock();
        set_roots(temp("ib_ws"), temp("ib_app"));
        // 未就绪
        let r = run_inject_batch(&["a.mp4".to_string()], 800, None, None, None);
        assert_eq!(
            r.to_string(),
            r#"{"ok":false,"texts":{},"error":"注入模型未安装或未就绪"}"#
        );
    }

    // ── 删除 ──

    /// remove_transcribe：删目录 + 模块数据；二次调用报目录不存在。
    #[test]
    fn remove_transcribe_paths() {
        let _g = test_lock();
        let app = temp("rm_app");
        let ws = temp("rm_ws");
        set_roots(ws.clone(), app.clone());
        std::fs::create_dir_all(venv_dir()).unwrap();
        std::fs::write(transcribe_dir().join("keep.txt"), b"x").unwrap();
        let cfg = crate::services::workspace_paths::transcribe_config_file();
        std::fs::create_dir_all(cfg.parent().unwrap()).unwrap();
        std::fs::write(&cfg, b"{}").unwrap();

        let r = remove_transcribe();
        assert_eq!(r["ok"], true);
        assert_eq!(r["message"], "已删除 transcribe 文件夹");
        assert!(!transcribe_dir().exists());
        assert!(!cfg.parent().unwrap().exists());

        let r = remove_transcribe();
        assert_eq!(r["ok"], true);
        assert_eq!(r["message"], "目录不存在，无需删除");
    }

    // ── 模型下载（infra downloader 注入 mock HTTP） ──

    type HttpHandler =
        Box<dyn Fn(&HttpRequest) -> Result<HttpResponse, HttpSeamError> + Send + Sync>;

    struct MockHttp {
        handler: HttpHandler,
    }

    impl Http for MockHttp {
        fn urlopen(&self, req: &HttpRequest, _timeout: u64) -> Result<HttpResponse, HttpSeamError> {
            (self.handler)(req)
        }
    }

    fn body_resp(body: &[u8]) -> HttpResponse {
        HttpResponse {
            status: 200,
            headers: vec![("Content-Length".to_string(), body.len().to_string())],
            reader: Box::new(std::io::Cursor::new(body.to_vec())),
        }
    }

    /// tiny 仓库：单 GGUF 文件（integrity 校验尺寸匹配）。
    fn tiny_repo_dl() -> Downloader {
        let tree = json!([
            {"path": "whisper-large-v3-turbo-Q8_0.gguf", "size": 11, "type": "blob"},
        ]);
        MockHttp {
            handler: Box::new(move |req: &HttpRequest| {
                if req.url.contains("/api/models/") {
                    return Ok(body_resp(serde_json::to_vec(&tree).unwrap().as_slice()));
                }
                if req.url.ends_with("/whisper-large-v3-turbo-Q8_0.gguf") {
                    return Ok(body_resp(b"0123456789A"));
                }
                Err(HttpSeamError::Net(format!("mock 未处理: {}", req.url)))
            }),
        }
        .into_downloader()
    }

    impl MockHttp {
        fn into_downloader(self) -> Downloader {
            let http: Arc<dyn Http> = Arc::new(self);
            Downloader::with_http(http)
                .with_sleep(
                    Arc::new(|_cancel: Option<&dyn CancelFlag>, _secs: f64| Ok(())) as SleepFn,
                )
                .with_disk_free(Arc::new(|_| Some(u64::MAX / 2)))
        }
    }

    /// 未知模型 key 早退（Python `TRANSCRIBE_MODELS.get` 分支）。
    #[test]
    fn download_model_unknown_key() {
        let _g = test_lock();
        set_roots(temp("du_ws"), temp("du_app"));
        let dl = Downloader::default();
        let mgr = DownloadManager::new();
        let r = download_model(&dl, &mgr, "xyz", None, None, None, false, None);
        assert_eq!(r.to_string(), r#"{"ok":false,"error":"未知模型: xyz"}"#);
    }

    /// 下载互斥：已有任务占坑时返回 busy dict。
    #[test]
    fn download_model_busy() {
        let _g = test_lock();
        set_roots(temp("db_ws"), temp("db_app"));
        let dl = tiny_repo_dl();
        let mgr = DownloadManager::new();
        assert!(mgr.begin_download());
        let r = download_model(&dl, &mgr, "whisper-turbo", None, None, None, false, None);
        assert_eq!(
            r.to_string(),
            r#"{"ok":false,"busy":true,"error":"已有下载任务进行中，请稍后再试"}"#
        );
        mgr.end_download();
    }

    /// transcribeModelProgress 事件收集器（installer tests 同形）。
    type EventSink = Arc<Mutex<Vec<(String, Vec<Value>)>>>;

    /// tiny 仓库单文件下载端到端：落盘布局/结果字段/进度事件/二次下载 file_skip。
    #[test]
    fn download_model_tiny_end_to_end() {
        let _g = test_lock();
        let app = temp("dt_app");
        set_roots(temp("dt_ws"), app.clone());
        let dl = tiny_repo_dl();
        let mgr = DownloadManager::new();

        let events: EventSink = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&events);
        let ev: EventPush = Arc::new(move |name: &str, args: &[Value]| {
            sink.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((name.to_string(), args.to_vec()));
        });

        let r = download_model(
            &dl,
            &mgr,
            "whisper-turbo",
            None,
            None,
            None,
            false,
            Some(ev),
        );
        assert_eq!(r["ok"], true, "result: {r}");
        assert_eq!(r["downloaded"], 1);
        assert_eq!(r["cancelled"], false);
        assert!(r["failed"].as_array().unwrap().is_empty());
        let dir = r["dir"].as_str().unwrap();
        assert!(dir.ends_with(&format!(
            "models{}handy-computer{}whisper-large-v3-turbo-gguf",
            std::path::MAIN_SEPARATOR,
            std::path::MAIN_SEPARATOR
        )));
        assert!(model_path("whisper-turbo").is_some());
        assert!(is_model_installed("whisper-turbo"));
        // transcribeModelProgress 事件：至少一次 file_done，载荷含 type/file 字段
        let pushed = events.lock().unwrap();
        assert!(pushed.iter().any(|(n, a)| n == "transcribeModelProgress"
            && a[0]["type"] == "file_done"
            && a[0]["file"] == "whisper-large-v3-turbo-Q8_0.gguf"));

        // 完整性：二次下载跳过已完整文件（file_skip）
        let r2 = download_model(&dl, &mgr, "whisper-turbo", None, None, None, false, None);
        assert_eq!(r2["ok"], true, "result: {r2}");
        assert_eq!(r2["downloaded"], 1);
    }
}
