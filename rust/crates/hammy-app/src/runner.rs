//! runner — 后台线程运行 BatchPipeline（Python `gui_app/runner.py` 对位）：日志转发、history 批量落盘。

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use hammy_engine::ai::{AiClient, AiError, ChatTransport};
use hammy_engine::config::{Config, NamingMode};
use hammy_engine::dependencies::{ensure_ffmpeg, FFmpegTools};
use hammy_engine::pipeline::BatchPipeline;
use hammy_engine::similarity::{AtomicCancel, CancelFlag};
use hammy_engine::subprocess::RealSubprocessRunner;
use hammy_engine::term_recall::TermRecall;
use hammy_engine::utils::py_decimal;
use hammy_engine::video::VideoMeta;

use crate::log_bridge;
use crate::services::config_store;
use crate::services::discovery;
use crate::services::env::app_root;
use crate::services::llama_integration;
use crate::services::prompts;
use crate::services::py_compat::{truthy, value_to_str};
use crate::services::rename_aux::{AsrInjectWorker, TaggerInjectWorker};
use crate::services::workspace_paths::{nfo_dir, stable_id, tagger_tags_file, transcribe_srt_dir};
use crate::services::workspace_service;
use crate::services::workspace_store::{
    append_history_entry, begin_batch, flush_batch, get_history_by_id, read_json, update_adhoc_path,
};

// ═══ 安全转换（Python `_safe_int`/`_safe_float` 对位） ═════════════════

/// Python `int(d.get(key, default))` 容错。
fn safe_int(d: &Value, key: &str, default: i64) -> i64 {
    match d.get(key) {
        None | Some(Value::Null) => default,
        Some(Value::Number(n)) => n
            .as_i64()
            .or_else(|| n.as_f64().map(|f| f as i64))
            .unwrap_or(default),
        Some(Value::String(s)) => s.trim().parse::<i64>().unwrap_or(default),
        Some(Value::Bool(b)) => {
            if *b {
                1
            } else {
                0
            }
        }
        Some(_) => default,
    }
}

/// Python `float(d.get(key, default))` 容错。
fn safe_float(d: &Value, key: &str, default: f64) -> f64 {
    match d.get(key) {
        None | Some(Value::Null) => default,
        Some(Value::Number(n)) => n.as_f64().unwrap_or(default),
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(default),
        Some(Value::Bool(b)) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
        Some(_) => default,
    }
}

// ═══ 引擎配置装配（Python `build_engine_config` 对位） ════════════════

/// 从 GUI config.json 构建 Config；`llama_override` 为启动预案 override。
pub fn build_engine_config(
    cfg_dict: &Value,
    llama_override: Option<&Value>,
) -> Result<Config, String> {
    let mut cfg = Config::default();

    let section = |name: &str| -> Value { cfg_dict.get(name).cloned().unwrap_or(Value::Null) };
    let ai = section("ai");
    let get_s = |v: &Value, k: &str, d: &str| -> String {
        v.get(k).and_then(Value::as_str).unwrap_or(d).to_string()
    };

    cfg.model = get_s(&ai, "model", &cfg.model);
    cfg.base_url = get_s(&ai, "base_url", &cfg.base_url);
    cfg.api_key = get_s(&ai, "api_key", &cfg.api_key);

    // 本地推理集成开启时覆盖 AI 地址/模型/密钥
    let ov = match llama_override {
        Some(v) => Some(v.clone()),
        None => llama_integration::ai_override(),
    };
    if let Some(ov) = &ov {
        cfg.model = get_s(ov, "model", &cfg.model);
        cfg.base_url = get_s(ov, "base_url", &cfg.base_url);
        cfg.api_key = get_s(ov, "api_key", &cfg.api_key);
        cfg.llama_slots = safe_int(ov, "ai_workers", 1).max(1);
    }

    cfg.max_tokens = safe_int(&ai, "max_tokens", cfg.max_tokens);
    cfg.temperature = safe_float(&ai, "temperature", cfg.temperature);
    cfg.top_p = safe_float(&ai, "top_p", cfg.top_p);
    cfg.retry_times = safe_int(&ai, "retry_times", cfg.retry_times);
    cfg.ai_timeout = safe_int(&ai, "ai_timeout", cfg.ai_timeout);
    cfg.ai_workers = safe_int(&ai, "ai_workers", cfg.ai_workers);
    if let Some(ov) = &ov {
        cfg.ai_workers = safe_int(ov, "ai_workers", cfg.ai_workers).max(1);
    }
    cfg.enforce_json_mode = ai
        .get("enforce_json_mode")
        .map(|v| truthy(Some(v)))
        .unwrap_or(cfg.enforce_json_mode);
    cfg.rag_top_k = safe_int(&ai, "rag_top_k", cfg.rag_top_k);

    let exp = cfg_dict
        .get("experimental")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}));
    cfg.rag_vec_enabled = exp
        .get("rag_vec_enabled")
        .map(|v| truthy(Some(v)))
        .unwrap_or(false);
    cfg.rag_vec_device = exp
        .get("rag_vec_device")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    cfg.rag_vec_threshold = safe_float(&exp, "rag_vec_threshold", cfg.rag_vec_threshold);
    cfg.rag_vec_top_n = safe_int(&exp, "rag_vec_top_n", cfg.rag_vec_top_n);

    let video = section("video");
    cfg.sampling_points = safe_int(&video, "sampling_points", cfg.sampling_points);
    cfg.frames_per_point = safe_int(&video, "frames_per_point", cfg.frames_per_point);
    cfg.frame_max_side = safe_int(&video, "frame_max_side", cfg.frame_max_side);
    cfg.frame_time_tags = safe_int(&video, "frame_time_tags", cfg.frame_time_tags);

    let naming = section("naming");
    // Python: str(naming.get("naming_mode", cfg.naming_mode) or "date")
    let mode_val = naming.get("naming_mode");
    let mode_str = if truthy(mode_val) {
        value_to_str(mode_val.unwrap())
    } else {
        "date".to_string()
    };
    cfg.naming_mode = match mode_str.as_str() {
        "date" => NamingMode::Date,
        "original" => NamingMode::Original,
        "both" => NamingMode::Both,
        "none" => NamingMode::None,
        // 未知值两段都不加（Python `in (...)` 落空语义）
        _ => NamingMode::None,
    };

    let active = prompts::get_active(cfg.frame_time_tags == 2);
    cfg.prompt = get_s(&active, "prompt", "");
    cfg.system_prompt = get_s(&active, "system_prompt", "");

    cfg.debug_log = truthy(cfg_dict.get("debug_log"));

    // NFO 模式：默认缓存 _workspace/nfo/，自动导出开启则直写视频目录
    cfg.nfo_target_dir = if !truthy(cfg_dict.get("nfo_auto_export")) {
        Some(nfo_dir().to_string_lossy().to_string())
    } else {
        None
    };

    cfg.validate();
    Ok(cfg)
}

/// Python `base64.b64decode` 对位。
fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD
        .decode(s)
        .map_err(|e| e.to_string())
}

/// thumb_time（HH:MM:SS）→ 秒（Python `_thumb_time_seconds` 对位）。
fn thumb_time_seconds(thumb_time: &str) -> Option<i64> {
    // Python 对位 _THUMB_TIME_RE = r"\d{1,3}:\d{2}:\d{2}" fullmatch
    let raw = thumb_time.trim();
    if !is_thumb_time_shape(raw) {
        return None;
    }
    let mut it = raw.split(':');
    let h: i64 = it.next()?.parse().ok()?;
    let m: i64 = it.next()?.parse().ok()?;
    let sec: i64 = it.next()?.parse().ok()?;
    Some(h * 3600 + m * 60 + sec)
}

/// `\d{1,3}:\d{2}:\d{2}` 全匹配形状校验（Python 正则对位）。
fn is_thumb_time_shape(raw: &str) -> bool {
    let segs: Vec<&str> = raw.split(':').collect();
    if segs.len() != 3 {
        return false;
    }
    let shape = |s: &str, min: usize, max: usize| -> bool {
        s.len() >= min && s.len() <= max && s.chars().all(|c| c.is_ascii_digit())
    };
    // Python 正则：小时 1-3 位，分钟/秒恒 2 位
    shape(segs[0], 1, 3) && shape(segs[1], 2, 2) && shape(segs[2], 2, 2)
}

/// 显存提示（Python `_llama_vram_warning` 对位）。
fn llama_vram_warning(on_log: &LogCb) {
    let _warn = || -> Option<()> {
        let active = llama_integration::is_active();
        let running = crate::services::llama_cpp::get_status()
            .get("running")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if !(active && running) {
            return None;
        }
        // Python: subprocess.run(["nvidia-smi", …], timeout=5)
        use hammy_infra::gpu::{NvidiaSmiRunner, RealNvidiaSmiRunner};
        let r = RealNvidiaSmiRunner
            .run(
                &["--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                5.0,
            )
            .ok()?;
        // Python: frees = [int(x) for x in (r.stdout or "").split() if x.strip().isdigit()]
        let frees: Vec<i64> = r
            .stdout
            .split_whitespace()
            .filter_map(|x| x.parse::<i64>().ok())
            .collect();
        if let Some(max_free) = frees.iter().max() {
            if *max_free < 2048 {
                on_log(
                    "warn",
                    "[显存提示] 空闲显存不足 2GB，集成辅助与本地推理共存可能显存不足；如遇失败建议关闭集成，改用右键手动分析/转写。",
                );
            }
        }
        Some(())
    };
    // Python try/except 对位：检测失败不阻断
    let _ = _warn();
}

// ═══ SRT 清洗（Python `srt_to_text` 对位） ════════════════════════════

/// SRT 清洗为纯文本注入提示词（时间轴/序号行跳过，可选 [MM:SS]）。
pub fn srt_to_text(srt_content: &str, inject_timestamps: bool) -> String {
    // Python splitlines 等价
    let raw: Vec<&str> = srt_content.lines().collect();
    let mut lines: Vec<String> = Vec::new();
    for (i, line) in raw.iter().enumerate() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if s.contains("-->") {
            if inject_timestamps {
                if let Some(total_sec) = parse_srt_ts(s) {
                    lines.push(format!("[{:02}:{:02}]", total_sec / 60, total_sec % 60));
                }
            }
            continue;
        }
        if s.chars().all(|c| py_decimal(c).is_some())
            && !s.is_empty()
            && i + 1 < raw.len()
            && raw[i + 1].trim().contains("-->")
        {
            continue;
        }
        lines.push(s.to_string());
    }
    lines.join(" ")
}

/// 时间轴头解析（Python `_SRT_TS_RE.match` 对位，`\d` 含 Unicode 十进制数字）。
fn parse_srt_ts(s: &str) -> Option<i64> {
    fn two(it: &mut std::str::Chars) -> Option<i64> {
        let a = py_decimal(it.next()?)?;
        let b = py_decimal(it.next()?)?;
        Some((a * 10 + b) as i64)
    }
    let mut it = s.chars();
    let h = two(&mut it)?;
    if it.next()? != ':' {
        return None;
    }
    let mn = two(&mut it)?;
    if it.next()? != ':' {
        return None;
    }
    let sec = two(&mut it)?;
    if it.next()? != ',' {
        return None;
    }
    for _ in 0..3 {
        py_decimal(it.next()?)?;
    }
    if !it.as_str().starts_with(" --> ") {
        return None;
    }
    Some(h * 3600 + mn * 60 + sec)
}

// ═══ 扩展上下文注入（Python `_build_*_meta_map` 对位） ════════════════

/// tagger 注入上下文（Python `_build_tagger_meta_map` 对位）。
fn build_tagger_meta_map(
    paths: &[String],
    tcfg: &Value,
) -> HashMap<String, (Vec<hammy_engine::term_recall::TagItem>, String)> {
    let mut result = HashMap::new();
    // Python: if not tcfg.get("enabled", False): return {}
    if !truthy(tcfg.get("enabled")) {
        return result;
    }
    let tags_store = read_json(&tagger_tags_file(), json!({}));
    if !tags_store.is_object() || tags_store.as_object().unwrap().is_empty() {
        return result;
    }
    let lib = crate::services::tagger::load_term_library_map();
    let gen_n = safe_int(tcfg, "general_count", 15).max(0) as usize;

    for vp in paths {
        let vid = stable_id(vp);
        // Python: entry = tags_store.get(stable_id(vp))；falsy（缺失/空对象）跳过
        let entry = match tags_store.get(&vid) {
            Some(e) if truthy(Some(e)) => e,
            _ => continue,
        };
        let (hits, q) = crate::services::tagger::tagger_injection(entry, lib.as_ref(), gen_n);
        // Python: if hits or q
        if !hits.is_empty() || !q.is_empty() {
            result.insert(vp.clone(), (hits, q));
        }
    }
    result
}

/// 转录上下文映射（Python `_build_transcribe_meta_map` 对位）。
fn build_transcribe_meta_map(paths: &[String], wcfg: &Value) -> HashMap<String, String> {
    let mut result = HashMap::new();
    // Python: if not wcfg.get("enabled", False): return {}
    if !truthy(wcfg.get("enabled")) {
        return result;
    }
    let srt_dir = transcribe_srt_dir();
    if !srt_dir.exists() {
        return result;
    }
    let max_chars = safe_int(wcfg, "max_chars", 2000).max(100) as usize;
    let inject_ts = truthy(wcfg.get("inject_timestamps"));
    let store = crate::services::workspace_store::read_json(
        &crate::services::workspace_paths::transcribe_transcripts_file(),
        json!({}),
    );
    for vp in paths {
        let vid = stable_id(vp);
        let srt_file = srt_dir.join(format!("{vid}.srt"));
        if !srt_file.exists() {
            continue;
        }
        let Ok(content) = std::fs::read_to_string(&srt_file) else {
            continue;
        };
        let srt_content = content.trim().to_string();
        if srt_content.is_empty() {
            continue;
        }
        let text = srt_to_text(&srt_content, inject_ts);
        let lang = store
            .get(&vid)
            .and_then(|e| e.get("language"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let block = crate::services::rename_aux::format_transcribe_block(&text, &lang, max_chars);
        if !block.is_empty() {
            result.insert(vp.clone(), block);
        }
    }
    result
}

// ═══ PipelineRunner ══════════════════════════════════════════════════

pub type LogCb = Arc<dyn Fn(&str, &str) + Send + Sync>;
pub type ProgressCb = Arc<dyn Fn(i64, i64) + Send + Sync>;
pub type FileDoneCb = Arc<dyn Fn(&Value) + Send + Sync>;
pub type DoneCb = Arc<dyn Fn(Value) + Send + Sync>;

/// llama 启动回调（Python `llama_ensure: Callable[[stop_event], bool]` 对位）。
pub type LlamaEnsure = Arc<dyn Fn(&dyn CancelFlag) -> bool + Send + Sync>;

/// 本地推理启动预案（Python processing.start 的 plan 对位）。
pub struct LlamaIntegration {
    pub ensure: LlamaEnsure,
    pub override_json: Option<Value>,
}

/// run() 回调集合（Python on_log/on_progress/on_file_done/on_done 对位）。
#[derive(Default, Clone)]
pub struct RunCallbacks {
    pub on_log: Option<LogCb>,
    pub on_progress: Option<ProgressCb>,
    pub on_file_done: Option<FileDoneCb>,
    pub on_done: Option<DoneCb>,
}

struct RunnerState {
    thread: Option<std::thread::JoinHandle<()>>,
}

/// 后台线程运行 BatchPipeline（Python runner.py 对位）。
pub struct PipelineRunner {
    state: Mutex<RunnerState>,
    stop: Mutex<Arc<AtomicCancel>>,
    start_lock: Mutex<()>,
    /// 退出清理轮询用：finally 的 flush_batch 成功后置位。
    history_flushed: Arc<AtomicBool>,
}

impl Default for PipelineRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl PipelineRunner {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(RunnerState { thread: None }),
            stop: Mutex::new(Arc::new(AtomicCancel::new())),
            start_lock: Mutex::new(()),
            history_flushed: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn is_running(&self) -> bool {
        let st = self.state.lock().unwrap();
        st.thread
            .as_ref()
            .map(|t| !t.is_finished())
            .unwrap_or(false)
    }

    /// 请求中止进行中的任务（Python `stop()`）。
    pub fn stop(&self) {
        self.stop.lock().unwrap().cancel();
    }

    /// 退出清理轮询用：history 已落盘信号。
    pub fn history_flushed(&self) -> &Arc<AtomicBool> {
        &self.history_flushed
    }

    /// 启动处理；已在运行时返回错误。
    pub fn run(
        &self,
        paths: Vec<String>,
        callbacks: RunCallbacks,
        llama: Option<LlamaIntegration>,
    ) -> Value {
        let _start = self.start_lock.lock().unwrap();
        if self.is_running() {
            return json!({"ok": false, "error": "已有自动重命名任务在运行"});
        }

        // Python 对位：启动前失败直接返回，不推 onProcessDone
        let Ok(cfg_dict) = config_store::load_config() else {
            return json!({"ok": false, "error": "读取配置失败",
                          "ok_count": 0, "error_count": 0, "skipped_count": 0});
        };
        let engine_cfg = match build_engine_config(
            &cfg_dict,
            llama.as_ref().and_then(|l| l.override_json.as_ref()),
        ) {
            Ok(c) => c,
            Err(e) => {
                return json!({"ok": false, "error": e,
                              "ok_count": 0, "error_count": 0, "skipped_count": 0});
            }
        };

        let progress = Arc::new(Mutex::new((0i64, paths.len() as i64)));
        // 每批新建停止标志：旧批次线程持旧 Arc，不受 reset 影响
        let stop = {
            let mut guard = self.stop.lock().unwrap();
            *guard = Arc::new(AtomicCancel::new());
            Arc::clone(&guard)
        };
        self.history_flushed
            .store(false, std::sync::atomic::Ordering::SeqCst);

        // _emit_file_done 所需上下文
        let frame_time_tags = engine_cfg.frame_time_tags;
        let thread_stop = Arc::clone(&stop);
        let cbs = callbacks.clone();
        let progress_emit = Arc::clone(&progress);

        let on_file_done: hammy_engine::pipeline::OnFileDone = Arc::new(
            move |orig: &str,
                  new_path: &str,
                  status: &str,
                  info: &VideoMeta,
                  title: &str,
                  plot: &str,
                  tags: &[String],
                  thumb_lookup: Option<&HashMap<i64, hammy_engine::types::Frame>>| {
                emit_file_done(
                    orig,
                    new_path,
                    status,
                    info,
                    title,
                    plot,
                    tags,
                    thumb_lookup,
                    frame_time_tags,
                    &stop,
                    &progress_emit,
                    &cbs,
                );
            },
        );

        let thread_cbs = callbacks.clone();
        let thread_history_flushed = Arc::clone(&self.history_flushed);

        let handle = std::thread::Builder::new()
            .name("pipeline-runner".to_string())
            .spawn(move || {
                runner_body(
                    paths,
                    engine_cfg,
                    thread_stop,
                    on_file_done,
                    thread_cbs,
                    thread_history_flushed,
                    progress,
                    llama,
                );
            });
        match handle {
            Ok(h) => {
                self.state.lock().unwrap().thread = Some(h);
                json!({"ok": true})
            }
            Err(e) => json!({"ok": false, "error": format!("启动处理线程失败: {e}")}),
        }
    }
}

/// 每文件完成回调 → 写 history + 推送前端（Python `_emit_file_done` 对位）。
#[allow(clippy::too_many_arguments)]
fn emit_file_done(
    orig: &str,
    new_path: &str,
    status: &str,
    info: &VideoMeta,
    title: &str,
    plot: &str,
    tags: &[String],
    thumb_lookup: Option<&HashMap<i64, hammy_engine::types::Frame>>,
    frame_time_tags: i64,
    stop: &Arc<AtomicCancel>,
    progress: &Arc<Mutex<(i64, i64)>>,
    cbs: &RunCallbacks,
) {
    let vid = stable_id(orig);
    let effective_new = if new_path.is_empty() { orig } else { new_path };
    let mut entry = json!({
        "id": vid,
        "original_path": orig,
        "new_path": effective_new,
        "original_name": file_name(orig),
        "new_name": file_name(effective_new),
        "status": status,
        "title": title,
        "plot": plot,
        "tags": tags,
        "info": {
            // Python 对位原样透传 float（前端 fmtDur 再取整）
            "duration": info.duration,
            "size": info.size,
            "resolution": format_resolution(info),
            "codec": info.video.as_ref().and_then(|v| v.codec.clone()).unwrap_or_default(),
        },
        "processed_at": unix_now(),
    });
    let thumb_time = &info.thumb_time;
    if !thumb_time.is_empty() {
        entry["thumb_time"] = json!(thumb_time);
    }
    // status=ok/skipped 才写 history
    if status == "ok" || status == "skipped" {
        if frame_time_tags == 2 {
            // 先标记再写 history：缩略图回退路径需从 history 读取 thumb_time
            entry["thumb_refresh"] = json!(true);
        }
        // history 写入失败仅告警，不阻断进度与推送
        if let Err(e) = append_history_entry(&entry) {
            log_bridge::stderr_line(&format!("[runner] history 写入失败: {e}"));
        }
        if frame_time_tags == 2 {
            // 先于前端推送重生成缩略图：优先 thumb_time 匹配的缓存帧
            discovery::invalidate_thumbnail(&vid);
            let mut refreshed = false;
            if let Some(lookup) = thumb_lookup {
                if let Some(sec) = thumb_time_seconds(thumb_time) {
                    if let Some(f) = lookup.get(&sec) {
                        if let Ok(jpeg) = base64_decode(&f.b64) {
                            refreshed =
                                discovery::generate_thumbnail_from_jpeg(&vid, &jpeg).is_some();
                        }
                    }
                }
            }
            if !refreshed {
                let _ = discovery::generate_thumbnail(effective_new, &vid);
            }
        }
    }
    // 停止检查点：stop 后每完成一个文件即落盘一次（keep_mode）
    if stop.is_cancelled() {
        if let Err(e) = flush_batch(true) {
            log_bridge::stderr_line(&format!("[runner] stop 检查点 history 落盘失败: {e}"));
        }
    }
    if status == "ok" && new_path != orig && !new_path.is_empty() {
        if let Err(e) = update_adhoc_path(orig, new_path) {
            log_bridge::stderr_line(&format!("[runner] 更新 adhoc 路径失败: {e}"));
        }
    }

    let (cur, tot) = {
        let mut p = progress.lock().unwrap();
        p.0 += 1;
        (p.0, p.1)
    };
    if let Some(cb) = &cbs.on_progress {
        cb(cur, tot);
    }
    if let Some(cb) = &cbs.on_file_done {
        cb(&entry);
    }
}

/// GUI 日志转发范围（Python 只把 `BatchRename` logger 接到 `_UIHandler`）。
fn ui_log_target(target: &str) -> bool {
    target.starts_with("hammy_engine")
        || target.starts_with("hammy_app::runner")
        || target.starts_with("hammy_app::services::rename_aux")
}

/// ASR 缺失 SRT 列表（Python `_asr_missing_list` 对位）。
fn asr_missing_list(
    paths: &[String],
    srt_dir: &std::path::Path,
    stop: &AtomicCancel,
) -> Vec<String> {
    let no_srt: Vec<&String> = paths
        .iter()
        .filter(|vp| !srt_dir.join(format!("{}.srt", stable_id(vp))).exists())
        .collect();
    let probes = crate::services::transcribe::parallel_probe(
        &no_srt.iter().map(|s| (*s).clone()).collect::<Vec<_>>(),
        stop,
    );
    if stop.is_cancelled() {
        return Vec::new();
    }
    // Python 对位：probe has_audio is not False（探针失败按有音频处理）
    no_srt
        .iter()
        .filter(|vp| {
            probes
                .get(&vp.to_string())
                .and_then(|v| v.get("has_audio"))
                .and_then(Value::as_bool)
                != Some(false)
        })
        .map(|s| (*s).clone())
        .collect()
}

/// runner 线程主体（Python `_runner` 闭包对位；异常经 catch_unwind 转错误回调）。
#[allow(clippy::too_many_arguments)]
fn runner_body(
    paths: Vec<String>,
    engine_cfg: Config,
    stop: Arc<AtomicCancel>,
    on_file_done: hammy_engine::pipeline::OnFileDone,
    cbs: RunCallbacks,
    history_flushed: Arc<AtomicBool>,
    progress: Arc<Mutex<(i64, i64)>>,
    llama: Option<LlamaIntegration>,
) {
    // Python 对位：debug 全量，否则 INFO + 精简视图
    let verbose = engine_cfg.debug_log;
    // Python 对位：恢复进入批次前的级别（old_level）
    let old_level = log::max_level();
    log::set_max_level(if verbose {
        log::LevelFilter::Debug
    } else {
        log::LevelFilter::Info
    });
    // 订阅闭包与 panic 兜底共用 on_log
    let cbs_for_log = cbs.clone();
    let log_id = log_bridge::subscribe(Arc::new(move |level, target, msg| {
        // Python `_UIHandler` 只挂 `BatchRename`：等价只转发引擎/runner/rename_aux
        if !ui_log_target(target) {
            return;
        }
        if let Some((lv, text)) = log_bridge::ui_forward_filter(level, msg, verbose) {
            if let Some(cb) = &cbs_for_log.on_log {
                cb(lv, &text);
            }
        }
    }));

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_pipeline(
            &paths,
            &engine_cfg,
            &stop,
            &on_file_done,
            &cbs,
            &progress,
            llama.as_ref(),
        );
    }));

    // finally 对位：仅落盘成功才置信号
    let flushed = flush_batch(false).is_ok();
    history_flushed.store(flushed, std::sync::atomic::Ordering::SeqCst);
    log_bridge::unsubscribe(log_id);
    log::set_max_level(old_level);

    match result {
        Ok(()) => {}
        Err(_) => {
            if let Some(cb) = &cbs.on_log {
                cb("err", "自动重命名异常: 内部错误（panic）");
            }
            if let Some(cb) = &cbs.on_done {
                cb(json!({"ok": false, "error": "内部错误（panic）",
                          "ok_count": 0, "error_count": 0, "skipped_count": 0}));
            }
        }
    }
}

/// 管线装配与执行（Python `_runner` 的 try 块主体对位）。
#[allow(clippy::too_many_arguments)]
fn run_pipeline(
    paths: &[String],
    engine_cfg: &Config,
    stop: &Arc<AtomicCancel>,
    on_file_done: &hammy_engine::pipeline::OnFileDone,
    cbs: &RunCallbacks,
    progress: &Arc<Mutex<(i64, i64)>>,
    llama: Option<&LlamaIntegration>,
) {
    // 1. 依赖检查（ffmpeg 定位）
    let tools: FFmpegTools = match ensure_ffmpeg(&app_root()) {
        Ok(t) => t,
        Err(e) => {
            if let Some(cb) = &cbs.on_log {
                cb("err", &format!("依赖检查失败: {e}"));
            }
            if let Some(cb) = &cbs.on_done {
                cb(json!({"ok": false, "error": "依赖缺失",
                          "ok_count": 0, "error_count": 0, "skipped_count": 0}));
            }
            return;
        }
    };

    // 2. AI 客户端（Python bindings.OpenAI(...) 对位）
    let client = match AiClient::new(&engine_cfg.base_url, &engine_cfg.api_key) {
        Ok(c) => Arc::new(c) as Arc<dyn hammy_engine::ai::ChatTransport>,
        Err(e) => {
            if let Some(cb) = &cbs.on_log {
                cb("err", &format!("创建 AI 客户端失败: {e}"));
            }
            if let Some(cb) = &cbs.on_done {
                cb(json!({"ok": false, "error": e.to_string(),
                          "ok_count": 0, "error_count": 0, "skipped_count": 0}));
            }
            return;
        }
    };

    begin_batch();
    // tagger/transcribe 配置直接读模块文件
    let tcfg = config_store::load_tagger_config();
    let wcfg = config_store::load_transcribe_config();
    let _log_cb = cbs.on_log.clone();

    let asr_active = truthy(wcfg.get("enabled"))
        && truthy(wcfg.get("integration"))
        && crate::services::transcribe::inject_ready();
    let mut asr_missing: Vec<String> = Vec::new();
    if asr_active {
        asr_missing = asr_missing_list(paths, &transcribe_srt_dir(), stop);
    }
    let asr_active = !asr_missing.is_empty();

    // Tagger 集成：未就绪降级跳过，不阻断
    let mut tagger_active = truthy(tcfg.get("enabled")) && truthy(tcfg.get("integration"));
    if tagger_active {
        let st = crate::services::tagger::get_status();
        let files_err = crate::services::tagger::ensure_model_files();
        let ready = st.get("ready").and_then(Value::as_bool) == Some(true);
        if !ready || files_err.is_some() {
            if let Some(lb) = &_log_cb {
                lb(
                    "warn",
                    &format!(
                        "[标签辅助] 集成不可用（{}），本次跳过标签推理，重命名不受影响",
                        files_err.unwrap_or_else(|| "引擎未就绪".to_string())
                    ),
                );
            }
            tagger_active = false;
        }
    }

    let mut aux_workers: Vec<Arc<dyn hammy_engine::pipeline::AuxWorker>> = Vec::new();
    let mut aux_stages: std::collections::HashSet<String> = std::collections::HashSet::new();
    if asr_active {
        let max_chars = safe_int(&wcfg, "max_chars", 2000).max(100);
        aux_workers.push(Arc::new(AsrInjectWorker {
            missing: asr_missing.clone(),
            max_chars,
            on_log: _log_cb.clone().unwrap_or_else(|| Arc::new(|_, _| {})),
            stop: stop.clone(),
        }));
        aux_stages.insert("asr".to_string());
    }
    if tagger_active {
        // Python: threshold = min(1, max(0.1, float(threshold)))，异常回退 0.75
        let threshold = tcfg
            .get("threshold")
            .and_then(Value::as_f64)
            .map(|t| t.clamp(0.1, 1.0))
            .unwrap_or(0.75);
        aux_workers.push(Arc::new(TaggerInjectWorker {
            stop: stop.clone(),
            on_log: _log_cb.clone().unwrap_or_else(|| Arc::new(|_, _| {})),
            threshold,
            general_count: safe_int(&tcfg, "general_count", 15).max(0) as usize,
            save_fn: Arc::new(crate::services::tagger::save_tag_results),
        }));
        aux_stages.insert("tagger".to_string());
    }

    // prefill：已有结果复用，其余视频由 aux worker 交付
    let mut prefill: HashMap<String, hammy_engine::pipeline::Prefill> = HashMap::new();
    for (vp, (hits, q)) in build_tagger_meta_map(paths, &tcfg) {
        let pf = prefill.entry(vp).or_default();
        pf.tagger_hits = hits;
        pf.literal_meta = Some(q);
    }
    for (vp, block) in build_transcribe_meta_map(paths, &wcfg) {
        prefill.entry(vp).or_default().extra_meta = block;
    }
    let tagged_skip: std::collections::HashSet<String> = if tagger_active {
        let tags_store = read_json(&tagger_tags_file(), json!({}));
        paths
            .iter()
            .filter(|vp| truthy(tags_store.get(stable_id(vp))))
            .cloned()
            .collect()
    } else {
        std::collections::HashSet::new()
    };

    // 持 GPU 锁整个批次隔离右键手动入口；guard 存活至函数结束（Python try/finally 对位）
    let hold_gpu_lock =
        !asr_missing.is_empty() || (tagger_active && tagged_skip.len() < paths.len());
    let gpu_lock_guard = if hold_gpu_lock {
        let mut guard = None;
        loop {
            if stop.is_cancelled() {
                break;
            }
            if let Some(g) = crate::services::gates::try_gpu_task_lock() {
                guard = Some(g);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        let Some(g) = guard else {
            if let Some(cb) = &cbs.on_done {
                cb(json!({"ok": false, "error": "已停止", "ok_count": 0,
                          "error_count": 0, "skipped_count": 0}));
            }
            return;
        };
        if let Some(lb) = &_log_cb {
            llama_vram_warning(lb);
        }
        Some(g)
    } else {
        None
    };

    // ── 词条检索装配（gpu 锁内执行，与 Python try 块对位）──
    let pt = prompts::load_term_library();
    let disabled: Vec<String> = pt
        .get("disabled_groups")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect()
        })
        .unwrap_or_default();
    let pt_items = pt
        .get("items")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter(|it| {
                    let g = it.get("group").and_then(Value::as_str).unwrap_or("");
                    !disabled.contains(&g.to_string())
                })
                .cloned()
                .collect::<Vec<Value>>()
        })
        .unwrap_or_default();
    let pt_skipped = pt
        .get("items")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0)
        - pt_items.len();
    let pt_mode = pt.get("mode").and_then(Value::as_str).unwrap_or("off");
    // dense 后端：ort-embedding 就绪时接入（Python runner.py:426-434 对位）
    let mut dense: Option<Box<dyn hammy_engine::term_recall::DenseProvider + Send>> = None;
    let mut dense_info: Option<(String, String)> = None;
    if engine_cfg.rag_vec_enabled && pt_mode == "enhanced" {
        if crate::services::ort_embedding::get_status()
            .get("ready")
            .and_then(Value::as_bool)
            == Some(true)
        {
            let rag_log: hammy_infra::downloader::LogFn =
                Arc::new(|m: &str| log::debug!("[RAG] {m}"));
            let backend = crate::services::ort_embedding::OrtEmbedBackend::new(
                &engine_cfg.rag_vec_device,
                Some(rag_log),
            );
            dense_info = Some((backend.model_title.clone(), backend.device.to_string()));
            dense = Some(Box::new(backend));
        } else {
            log::info!("[RAG] 向量检索已启用但 ort-embedding 未就绪，增强档本次降级为开启（仅首轮字面召回）");
        }
    }
    let term_recall = TermRecall::from_json(
        &Value::Array(pt_items),
        engine_cfg.rag_top_k.max(0) as usize,
        dense,
        Some(engine_cfg.rag_vec_threshold),
        engine_cfg.rag_vec_top_n.max(0) as usize,
        pt_mode,
    );
    // 预热在后台线程，管线结束后 join（至多 2s）
    let term_recall = Arc::new(term_recall);
    let (warm_tx, warm_rx) = std::sync::mpsc::channel::<()>();
    if let Some((title, device)) = dense_info {
        log::debug!("[RAG] 正在后台加载嵌入模型: {title}（device={device}）…");
        let warm_tr = Arc::clone(&term_recall);
        let warm_stop = stop.clone();
        std::thread::Builder::new()
            .name("rag-warmup".to_string())
            .spawn(move || {
                if warm_stop.is_cancelled() {
                    let _ = warm_tx.send(());
                    return;
                }
                if let Err(e) = warm_tr.warmup_dense(Some(warm_stop.as_ref())) {
                    log::info!("[RAG] 向量索引预热失败，增强档降级为单轮: {}", e.0);
                } else if !warm_tr.has_dense() {
                    log::info!("[RAG] 向量索引构建失败，增强档降级为单轮");
                }
                let _ = warm_tx.send(());
            })
            .ok();
    }
    if term_recall.mode != hammy_engine::term_recall::Mode::Off {
        let mode_label = if term_recall.mode == hammy_engine::term_recall::Mode::Enhanced
            && !term_recall.has_dense()
        {
            "增强（向量不可用，本次降级为开启）"
        } else {
            match term_recall.mode {
                hammy_engine::term_recall::Mode::On => "开启（单轮·字面召回注入）",
                _ => "增强（首轮字面注入+第二轮向量召回）",
            }
        };
        let skip_note = if pt_skipped > 0 {
            format!("（停用组跳过 {pt_skipped} 条）")
        } else {
            String::new()
        };
        log::info!(
            "[RAG] 词条检索模式: {mode_label} | 词条库 {} 条{skip_note}",
            term_recall.total_items
        );
    } else if pt_mode != "off" {
        log::debug!("[RAG] 词条检索已开启但启用组内无标签，本次不注入");
    }

    // 3. 管线（NFO 以 stable_id 命名，防同 stem 互覆盖）
    let nfo_namer: hammy_engine::pipeline::NfoNamer =
        { Arc::new(|vp: &str| format!("{}.nfo", stable_id(vp))) };
    let llama_gate = llama.as_ref().map(|l| {
        hammy_engine::pipeline::ReadyGate::new(
            l.ensure.clone(),
            stop.clone() as Arc<dyn CancelFlag>,
        )
    });
    let mut pipeline = BatchPipeline::new(
        paths.to_vec(),
        engine_cfg.clone(),
        client,
        stop.clone() as Arc<dyn CancelFlag>,
        Some(on_file_done.clone()),
        Some(nfo_namer),
        Some(Arc::clone(&term_recall)),
        aux_stages.clone(),
        aux_workers,
        prefill,
        Arc::new(tools),
        Arc::new(RealSubprocessRunner),
        llama_gate,
    );
    // 已有结果的辅助阶段预完成（与 prefill 同口径）
    let missing_set: std::collections::HashSet<&String> = asr_missing.iter().collect();
    for ctx in &pipeline.contexts {
        if aux_stages.contains("asr") && !missing_set.contains(&ctx.vp) {
            ctx.complete_stage("asr");
        }
        if aux_stages.contains("tagger") && tagged_skip.contains(&ctx.vp) {
            ctx.complete_stage("tagger");
        }
    }
    pipeline.run();
    // Python join(timeout=2.0) 对位：至多等 2s，未完成则线程继续后台运行
    let _ = warm_rx.recv_timeout(std::time::Duration::from_secs(2));

    // Python finally 对位：GPU 锁先于 flush/on_done 释放
    drop(gpu_lock_guard);

    // 4. 先落盘再通知前端（on_done 会 scan_all 重读 history）
    if let Err(e) = flush_batch(false) {
        if let Some(lb) = &cbs.on_log {
            lb("err", &format!("自动重命名异常: {e}"));
        }
        if let Some(cb) = &cbs.on_done {
            cb(json!({"ok": false, "error": e.to_string(),
                      "ok_count": 0, "error_count": 0, "skipped_count": 0}));
        }
        return;
    }

    if let Some(cb) = &cbs.on_done {
        match &pipeline.stats {
            Some(stats) => {
                let fatal = stats.fatal_error();
                cb(json!({
                    "ok": fatal.is_none(),
                    "error": fatal.unwrap_or_default(),
                    "ok_count": stats.ok(),
                    "error_count": stats.error(),
                    "skipped_count": stats.skipped(),
                    "cancelled_count": stats.to_summary(0.0).cancelled,
                    "total": stats.total(),
                    "processed": progress.lock().unwrap().0,
                }));
            }
            None => {
                cb(json!({
                    "ok": true,
                    "ok_count": 0,
                    "error_count": 0,
                    "skipped_count": 0,
                    "total": 0,
                    "processed": 0,
                }));
            }
        }
    }
}

// ═══ AI 连接检测（Python processing.py `_check_ai_connection_impl` 对位） ═══

/// 连接检测串行化（Python `ProcessingMixin._check_conn_lock` 对位）。
static CHECK_CONN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// AI 连接检测：list models + 轻量推理；返回路径都带 base_url。
pub fn check_ai_connection() -> Value {
    let _serial = CHECK_CONN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = check_ai_connection_impl();
    // Python: r["base_url"] = (ov or ai).get("base_url", "")
    let base_url_val = match config_store::load_config() {
        Ok(cfg) => {
            let ai = cfg.get("ai").cloned().unwrap_or_else(|| json!({}));
            match llama_integration::ai_override() {
                Some(ov) => ov.get("base_url").cloned().unwrap_or_else(|| json!("")),
                None => ai.get("base_url").cloned().unwrap_or_else(|| json!("")),
            }
        }
        Err(_) => json!(""),
    };
    if let Some(obj) = r.as_object_mut() {
        obj.insert("base_url".to_string(), base_url_val);
    }
    r
}

/// 检测主体（Python `_check_ai_connection_impl` try 块对位）。
fn check_ai_connection_impl() -> Value {
    let cfg = match config_store::load_config() {
        Ok(c) => c,
        Err(e) => return json!({"ok": false, "message": format!("检测异常: {e}"), "kind": "other"}),
    };
    let mut ai = cfg.get("ai").cloned().unwrap_or_else(|| json!({}));
    // Python `{**ai, **ov}` 对位（集成开启时指向本地 llama-server）
    if let Some(ov) = llama_integration::ai_override() {
        if let (Some(dst), Some(src)) = (ai.as_object_mut(), ov.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }
    }
    // 报错文案用地址（Python `_classify_conn_err(e2, ai.get("base_url", ""))`）
    let base_url = ai
        .get("base_url")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    // 建客户端用地址（Python `ai.get("base_url", "http://localhost:8080/v1")`）
    let client_base_url = ai
        .get("base_url")
        .and_then(Value::as_str)
        .unwrap_or("http://localhost:8080/v1")
        .to_string();
    let api_key = ai
        .get("api_key")
        .and_then(Value::as_str)
        .unwrap_or("not-needed")
        .to_string();
    let model = ai
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("model")
        .to_string();

    let client = match AiClient::new(&client_base_url, &api_key) {
        Ok(c) => c,
        Err(e) => return json!({"ok": false, "message": format!("检测异常: {e}"), "kind": "other"}),
    };
    match client.list_models(8) {
        Ok(_) => json!({"ok": true, "message": "AI 服务已连接", "kind": "ok"}),
        Err(_) => {
            match client.chat_completions(
                json!({
                    "model": model,
                    "messages": [{"role": "user", "content": "1"}],
                    "max_tokens": 1,
                }),
                15,
            ) {
                Ok(_) => {
                    json!({"ok": true, "message": "AI 服务已连接（轻量推理通过）", "kind": "ok"})
                }
                Err(e) => classify_conn_err(&e, &base_url),
            }
        }
    }
}

/// 连接错误分类（Python `_classify_conn_err` 对位）。
fn classify_conn_err(e: &AiError, base_url: &str) -> Value {
    match e {
        AiError::Connection(_) => {
            json!({"ok": false, "message": format!("无法连接服务器: {base_url}"), "kind": "conn"})
        }
        AiError::Timeout(_) => json!({"ok": false, "message": "连接超时", "kind": "timeout"}),
        AiError::ApiStatus { status, .. } | AiError::Server { status, .. } => match status {
            401 | 403 => json!({
                "ok": false,
                "message": format!("认证失败 ({status})，请检查 api_key"),
                "kind": "auth"
            }),
            404 => json!({
                "ok": false,
                "message": format!("端点不存在 ({status})，请检查 base_url"),
                "kind": "url"
            }),
            s if (500..600).contains(s) => {
                json!({"ok": false, "message": format!("服务器错误 ({s})"), "kind": "server"})
            }
            s => json!({"ok": false, "message": format!("API 错误 ({s})"), "kind": "api"}),
        },
        AiError::RateLimit { .. } => {
            json!({"ok": false, "message": "API 错误 (429)", "kind": "api"})
        }
        other => {
            let msg = other.to_string();
            json!({
                "ok": false,
                "message": msg.chars().take(120).collect::<String>(),
                "kind": "other"
            })
        }
    }
}

// ═══ 小工具 ══════════════════════════════════════════════════════════

fn file_name(p: &str) -> String {
    Path::new(p)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| p.to_string())
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Python `_format_resolution` 对位。
fn format_resolution(info: &VideoMeta) -> String {
    if let Some(v) = &info.video {
        if let (Some(w), Some(h)) = (v.width, v.height) {
            // Python 对位 `if v.get("width") and v.get("height")`：0 为 falsy 跳过
            if w > 0 && h > 0 {
                return format!("{w}x{h}");
            }
        }
    }
    String::new()
}

// ═══ NFO 导出（Python `export_nfo`/`export_nfo_batch` 对位） ══════════

/// 导出缓存 NFO 到视频同目录（Python `export_nfo` 对位）。
pub fn export_nfo(vid: &str) -> Value {
    let Some(entry) = get_history_by_id(vid) else {
        return json!({"ok": false, "message": "未找到已处理记录"});
    };
    let new_path = entry
        .get("new_path")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| entry.get("original_path").and_then(Value::as_str))
        .unwrap_or("");
    if new_path.is_empty() || !hammy_engine::utils::path_exists(new_path) {
        return json!({"ok": false, "message": format!("视频文件不存在: {new_path}")});
    }

    let Some(cache) = workspace_service::find_cached_nfo(vid) else {
        return json!({"ok": false,
                      "message": "缓存中无 NFO（可能未开启 NFO 模式或处理时未生成）"});
    };

    let target = with_suffix(new_path, ".nfo");
    match std::fs::copy(
        hammy_engine::utils::to_long_path(&cache),
        hammy_engine::utils::to_long_path(&target),
    ) {
        Ok(_) => {
            // Python shutil.copy2 保留 mtime（std::fs::copy 不复制）
            if let Ok(mtime) = std::fs::metadata(&cache).and_then(|m| m.modified()) {
                let _ =
                    filetime::set_file_mtime(&target, filetime::FileTime::from_system_time(mtime));
            }
            json!({
                "ok": true,
                "message": format!("已导出到: {}", file_name(&target.to_string_lossy())),
                "target_path": target.to_string_lossy(),
            })
        }
        Err(e) => json!({"ok": false, "message": format!("复制失败: {e}")}),
    }
}

/// Python `Path(p).with_suffix(".nfo")` 对位（扩展名替换，无扩展名则追加）。
fn with_suffix(p: &str, suffix: &str) -> PathBuf {
    let path = Path::new(p);
    match path.extension() {
        Some(_) => {
            let stem = path.with_extension("").to_string_lossy().to_string();
            PathBuf::from(format!("{stem}{suffix}"))
        }
        None => PathBuf::from(format!("{}{suffix}", path.to_string_lossy())),
    }
}

/// 批量导出 NFO（Python `export_nfo_batch` 对位）。
pub fn export_nfo_batch(vids: &[String]) -> Value {
    let mut ok = 0;
    let mut failed = 0;
    let mut errors: Vec<String> = Vec::new();
    for vid in vids {
        let r = export_nfo(vid);
        if truthy(r.get("ok")) {
            ok += 1;
        } else {
            failed += 1;
            errors.push(
                r.get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("未知错误")
                    .to_string(),
            );
        }
    }
    json!({
        "ok": failed == 0,
        "ok_count": ok,
        "failed_count": failed,
        "errors": errors.into_iter().take(10).collect::<Vec<_>>(),
    })
}

// ═══ 测试 ════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // ── srt_to_text ──

    const SAMPLE_SRT: &str = "1\n00:00:01,000 --> 00:00:03,500\nHello world\n\n2\n00:00:04,000 --> 00:00:06,000\nSecond line\n3\n字幕文本\n";

    #[test]
    fn srt_to_text_plain() {
        assert_eq!(
            srt_to_text(SAMPLE_SRT, false),
            "Hello world Second line 3 字幕文本"
        );
    }

    #[test]
    fn srt_to_text_with_timestamps() {
        assert_eq!(
            srt_to_text(SAMPLE_SRT, true),
            "[00:01] Hello world [00:04] Second line 3 字幕文本"
        );
    }

    #[test]
    fn srt_to_text_empty_and_blank() {
        assert_eq!(srt_to_text("", false), "");
        assert_eq!(srt_to_text("\n\n  \n", false), "");
    }

    #[test]
    fn parse_srt_ts_cases() {
        assert_eq!(parse_srt_ts("00:00:59,500 --> 00:01:00,000"), Some(59));
        assert_eq!(parse_srt_ts("01:02:03,000 --> x"), Some(3723));
        assert_eq!(parse_srt_ts("0:00:59,500 --> x"), None);
        assert_eq!(parse_srt_ts("00:00:59.500 --> x"), None);
        assert_eq!(parse_srt_ts("hello"), None);
    }

    // ── safe conv ──

    #[test]
    fn safe_int_cases() {
        let d = json!({"a": 5, "b": "12", "c": 3.9, "d": null, "e": "x", "f": true});
        assert_eq!(safe_int(&d, "a", 0), 5);
        assert_eq!(safe_int(&d, "b", 0), 12);
        assert_eq!(safe_int(&d, "c", 0), 3);
        assert_eq!(safe_int(&d, "d", 7), 7);
        assert_eq!(safe_int(&d, "e", 7), 7);
        assert_eq!(safe_int(&d, "f", 0), 1);
        assert_eq!(safe_int(&d, "missing", 9), 9);
    }

    #[test]
    fn safe_float_cases() {
        let d = json!({"a": 1.5, "b": "2.5", "c": null, "d": "x"});
        assert_eq!(safe_float(&d, "a", 0.0), 1.5);
        assert_eq!(safe_float(&d, "b", 0.0), 2.5);
        assert_eq!(safe_float(&d, "c", 2.5), 2.5);
        assert_eq!(safe_float(&d, "d", 2.5), 2.5);
    }

    // ── format_resolution / with_suffix ──

    #[test]
    fn format_resolution_cases() {
        let mut meta = VideoMeta::default();
        assert_eq!(format_resolution(&meta), "");
        meta.video = Some(hammy_engine::video::VideoStream {
            width: Some(1920),
            height: Some(1080),
            ..Default::default()
        });
        assert_eq!(format_resolution(&meta), "1920x1080");
    }

    #[test]
    fn with_suffix_cases() {
        assert_eq!(
            with_suffix(r"C:\v\movie.mp4", ".nfo"),
            PathBuf::from(r"C:\v\movie.nfo")
        );
        assert_eq!(
            with_suffix(r"C:\v\movie", ".nfo"),
            PathBuf::from(r"C:\v\movie.nfo")
        );
        assert_eq!(
            with_suffix(r"C:\v\movie.final.mkv", ".nfo"),
            PathBuf::from(r"C:\v\movie.final.nfo")
        );
    }

    // ── build_engine_config ──

    #[test]
    fn build_engine_config_defaults_and_nfo_mode() {
        let _g = crate::services::test_util::test_lock();
        crate::services::workspace_paths::set_workspace_root_for_tests(temp_ws("bec_ws"));
        crate::services::workspace_store::reset_for_tests();
        let cfg = build_engine_config(&json!({}), None).unwrap();
        assert_eq!(cfg.model, "gpt-4o");
        assert_eq!(cfg.naming_mode, NamingMode::Date);
        assert_eq!(
            cfg.nfo_target_dir.as_deref(),
            Some(
                crate::services::workspace_paths::nfo_dir()
                    .to_string_lossy()
                    .as_ref()
            )
        );
        let cfg2 = build_engine_config(&json!({"nfo_auto_export": true}), None).unwrap();
        assert_eq!(cfg2.nfo_target_dir, None);
        let cfg3 = build_engine_config(&json!({"naming": {"naming_mode": "DATE"}}), None).unwrap();
        assert_eq!(cfg3.naming_mode, NamingMode::None);
    }

    #[test]
    fn build_engine_config_reads_sections() {
        let _g = crate::services::test_util::test_lock();
        crate::services::workspace_paths::set_workspace_root_for_tests(temp_ws("bec_ws2"));
        crate::services::workspace_store::reset_for_tests();
        let cfg = build_engine_config(
            &json!({
                "ai": {"model": "m", "base_url": "http://x/v1", "api_key": "k",
                       "max_tokens": 100, "temperature": 0.5, "top_p": 0.9,
                       "retry_times": 1, "ai_timeout": 60, "ai_workers": 2,
                       "enforce_json_mode": false, "rag_top_k": 10},
                "video": {"sampling_points": 3, "frames_per_point": 2,
                          "frame_max_side": 320, "frame_time_tags": 0},
                "naming": {"naming_mode": "both"},
                "experimental": {"rag_vec_enabled": true, "rag_vec_device": "cuda",
                                 "rag_vec_threshold": 0.3, "rag_vec_top_n": 5}
            }),
            None,
        )
        .unwrap();
        assert_eq!(cfg.model, "m");
        assert_eq!(cfg.max_tokens, 100);
        assert_eq!(cfg.temperature, 0.5);
        assert_eq!(cfg.ai_workers, 2);
        assert!(!cfg.enforce_json_mode);
        assert_eq!(cfg.rag_top_k, 10);
        assert_eq!(cfg.sampling_points, 3);
        assert_eq!(cfg.naming_mode, NamingMode::Both);
        assert!(cfg.rag_vec_enabled);
        assert_eq!(cfg.rag_vec_device, "cuda");
        assert_eq!(cfg.rag_vec_threshold, 0.3);
        assert_eq!(cfg.rag_vec_top_n, 5);
    }

    #[test]
    fn build_engine_config_llama_override() {
        let _g = crate::services::test_util::test_lock();
        let ws = temp_ws("bec_llama_ws");
        let app = temp_ws("bec_llama_app");
        crate::services::workspace_paths::set_workspace_root_for_tests(ws.clone());
        crate::services::workspace_store::reset_for_tests();
        crate::services::env::set_app_root_for_tests(app.clone());
        std::fs::create_dir_all(app.join("llama.cpp")).unwrap();
        std::fs::write(app.join("llama.cpp").join("llama-server.exe"), b"x").unwrap();
        std::fs::create_dir_all(ws.join("llama")).unwrap();
        std::fs::write(
            ws.join("llama").join("config.json"),
            json!({"enabled": true, "integrate": true, "port": 8080, "parallel": 2}).to_string(),
        )
        .unwrap();
        let cfg = build_engine_config(
            &json!({
                "ai": {"model": "remote", "base_url": "http://remote/v1", "api_key": "rk"}
            }),
            None,
        )
        .unwrap();
        assert_eq!(cfg.model, "model");
        assert_eq!(cfg.api_key, "not-needed");
        assert_eq!(cfg.base_url, "http://127.0.0.1:8080/v1");
        assert_eq!(cfg.ai_workers, 2);
        assert_eq!(cfg.llama_slots, 2);
    }

    // ── build_tagger/transcribe meta maps ──

    #[test]
    fn tagger_meta_map_requires_enabled_and_data() {
        let exp = json!({"enabled": false});
        assert!(build_tagger_meta_map(&["x.mp4".to_string()], &exp).is_empty());
        let _g = crate::services::test_util::test_lock();
        crate::services::workspace_paths::set_workspace_root_for_tests(temp_ws("tagger_ws"));
        crate::services::workspace_store::reset_for_tests();
        let exp = json!({"enabled": true});
        assert!(build_tagger_meta_map(&["x.mp4".to_string()], &exp).is_empty());
        let tags_file = crate::services::workspace_paths::tagger_tags_file();
        std::fs::create_dir_all(tags_file.parent().unwrap()).unwrap();
        let vid = crate::services::workspace_paths::stable_id("x.mp4");
        std::fs::write(
            &tags_file,
            json!({vid.clone(): {
                "character_tags": [{"name": "hatsune miku"}],
                "ip_tags": [{"name": "vocaloid"}, {"name": ""}],
            }})
            .to_string(),
        )
        .unwrap();
        let got = build_tagger_meta_map(&["x.mp4".to_string()], &exp);
        assert_eq!(got.len(), 1);
        let (hits, q) = got.get("x.mp4").unwrap();
        assert!(hits.is_empty());
        assert_eq!(q, "hatsune miku vocaloid");
        std::fs::create_dir_all(crate::services::workspace_paths::workspace_root()).unwrap();
        std::fs::write(
            crate::services::workspace_paths::term_library_file(),
            r#"{"mode":"on","disabled_groups":[],"items":[
                {"keyword":"初音未来","description":"","related":"hatsune miku","group":"Hammy-tagger-G"}]}"#,
        )
        .unwrap();
        let got = build_tagger_meta_map(&["x.mp4".to_string()], &exp);
        let (hits, q) = got.get("x.mp4").unwrap();
        assert!(hits.is_empty());
        assert_eq!(
            q, "hatsune miku 初音未来",
            "vocaloid 未映射被丢弃: {:?}",
            got
        );
    }

    #[test]
    fn transcribe_meta_map_requires_enabled_and_data() {
        // Python tests/test_runner_meta_map.py 直译
        let exp = json!({"enabled": false});
        assert!(build_transcribe_meta_map(&["x.mp4".to_string()], &exp).is_empty());
        let _g = crate::services::test_util::test_lock();
        crate::services::workspace_paths::set_workspace_root_for_tests(temp_ws("transcribe_ws"));
        crate::services::workspace_store::reset_for_tests();
        let exp = json!({"enabled": true});
        assert!(build_transcribe_meta_map(&["x.mp4".to_string()], &exp).is_empty());
        let srt_dir = crate::services::workspace_paths::transcribe_srt_dir();
        std::fs::create_dir_all(&srt_dir).unwrap();
        assert!(build_transcribe_meta_map(&["x.mp4".to_string()], &exp).is_empty());
        let vid = crate::services::workspace_paths::stable_id("x.mp4");
        std::fs::write(srt_dir.join(format!("{vid}.srt")), "").unwrap();
        assert!(build_transcribe_meta_map(&["x.mp4".to_string()], &exp).is_empty());
        std::fs::write(
            srt_dir.join(format!("{vid}.srt")),
            "1\r\n00:00:00,000 --> 00:00:02,000\r\nこんにちは、世界。\r\n",
        )
        .unwrap();
        let ts_file = crate::services::workspace_paths::transcribe_transcripts_file();
        std::fs::create_dir_all(ts_file.parent().unwrap()).unwrap();
        std::fs::write(
            &ts_file,
            json!({vid.clone(): {"language": "ja"}}).to_string(),
        )
        .unwrap();
        let got = build_transcribe_meta_map(&["x.mp4".to_string()], &exp);
        assert_eq!(got.len(), 1);
        let txt = got.get("x.mp4").unwrap();
        assert!(txt.contains("こんにちは、世界。"));
        assert!(txt.contains("【语音辅助参考】"));
        assert!(txt.contains("- 语言: ja"));
        let exp200 = json!({"enabled": true, "max_chars": 200});
        std::fs::write(
            srt_dir.join(format!("{vid}.srt")),
            format!(
                "1\r\n00:00:00,000 --> 00:00:02,000\r\n{}\r\n",
                "字".repeat(1200)
            ),
        )
        .unwrap();
        let got = build_transcribe_meta_map(&["x.mp4".to_string()], &exp200);
        let txt = got.get("x.mp4").unwrap();
        assert!(txt.contains("…（已截断）"));
        assert!(!txt.contains(&"字".repeat(801)));
    }

    /// ASR 注入语义锁定在 rename_aux 测试；此处占位。
    #[test]
    fn rename_injection_gates() {
        let _g = crate::services::test_util::test_lock();
        crate::services::workspace_paths::set_workspace_root_for_tests(temp_ws("inject_ws"));
        crate::services::workspace_store::reset_for_tests();
        let cfg = crate::services::config_store::load_transcribe_config();
        assert_eq!(
            cfg.get("integration").and_then(Value::as_bool),
            Some(true),
            "transcribe 默认 integration=true"
        );
        assert_eq!(
            cfg.get("max_chars").and_then(Value::as_i64),
            Some(2000),
            "transcribe 默认 max_chars=2000"
        );
        assert_eq!(
            cfg.get("workers").and_then(Value::as_i64),
            Some(2),
            "transcribe 默认 workers=2"
        );
    }

    // ── check_connection 分类 ──

    #[test]
    fn classify_conn_err_cases() {
        let base = "http://x:8080/v1";
        let conn = classify_conn_err(&AiError::Connection("refused".into()), base);
        assert_eq!(conn["kind"], "conn");
        assert_eq!(conn["message"], format!("无法连接服务器: {base}"));
        assert_eq!(
            classify_conn_err(&AiError::Timeout("t".into()), base)["kind"],
            "timeout"
        );
        let auth = classify_conn_err(
            &AiError::ApiStatus {
                status: 401,
                message: "x".into(),
                retry_after: None,
            },
            base,
        );
        assert_eq!(auth["kind"], "auth");
        let url = classify_conn_err(
            &AiError::ApiStatus {
                status: 404,
                message: "x".into(),
                retry_after: None,
            },
            base,
        );
        assert_eq!(url["kind"], "url");
        let server = classify_conn_err(
            &AiError::Server {
                status: 502,
                message: "x".into(),
                retry_after: None,
            },
            base,
        );
        assert_eq!(server["kind"], "server");
        let api = classify_conn_err(
            &AiError::ApiStatus {
                status: 409,
                message: "x".into(),
                retry_after: None,
            },
            base,
        );
        assert_eq!(api["kind"], "api");
        let long = "x".repeat(300);
        let other = classify_conn_err(&AiError::Other(long), base);
        assert_eq!(other["kind"], "other");
        assert_eq!(other["message"].as_str().unwrap().len(), 120);
    }

    fn temp_ws(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hammy_{name}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }
}
