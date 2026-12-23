//! 重命名流水线辅助阶段 worker：ASR 注入与 Tagger 集成（Python `gui_app/rename_aux.py` 对位）。

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{json, Map, Value};

use hammy_engine::pipeline::{AuxPipelineView, TaskContext};
use hammy_engine::similarity::CancelFlag;

use crate::services::py_compat::{truthy, value_to_str};
use crate::services::workspace_paths::stable_id;

// ═══ 共用工具（Python `format_transcribe_block`） ═══════════════════

/// 转录文本 → 提示词辅助上下文块（截断 + 固定声明头，手动/集成共用）。
pub fn format_transcribe_block(
    text: &str,
    lang: &str,
    max_chars: usize,
    prompt_language: &str,
) -> String {
    // Python: text = (text or "").strip()
    let text = text.trim();
    if text.is_empty() {
        return String::new();
    }
    let en = prompt_language.trim().to_lowercase() == "en";
    let max_chars = max_chars.max(100);
    let mut text = text.to_string();
    if text.chars().count() > max_chars {
        let head: String = text.chars().take(max_chars).collect();
        text = format!(
            "{head}{}",
            if en {
                "… (truncated)"
            } else {
                "…（已截断）"
            }
        );
    }
    let mut parts = if en {
        vec![
            "[Speech Auxiliary Reference]".to_string(),
            "The ASR transcript below may contain errors or hallucinations; treat as weak context and verify against visuals/metadata. Never output uncorroborated person names, proper nouns, or plot claims:".to_string(),
        ]
    } else {
        vec![
            "【语音辅助参考】".to_string(),
            "以下 ASR 转写可能含错词或幻觉，仅作弱参考，须结合画面与元数据判断；未获佐证的人名、专名及剧情一律不得输出：".to_string(),
        ]
    };
    if !lang.is_empty() {
        parts.push(if en {
            format!("- Language: {lang}")
        } else {
            format!("- 语言: {lang}")
        });
    }
    parts.push(if en {
        format!("- Transcript: {text}")
    } else {
        format!("- 转写文本: {text}")
    });
    parts.push(if en {
        "Note: Long transcripts may be truncated; do not extrapolate from fragments.".to_string()
    } else {
        "注意：过长文本可能已截断，勿凭残缺片段推断。".to_string()
    });
    parts.join("\n")
}

// ═══ ASR 注入辅助阶段（Python `AsrInjectWorker`） ═══════════════════

/// ASR 注入辅助阶段：单子进程批内逐视频转录，完成即回填上下文（仅处理缺失 SRT 的视频）。
pub struct AsrInjectWorker {
    /// 缺失 SRT 的视频路径（missing 列表，顺序 = 批内 idx）
    pub missing: Vec<String>,
    pub max_chars: i64,
    pub on_log: crate::runner::LogCb,
    pub stop: Arc<hammy_engine::similarity::AtomicCancel>,
    pub prompt_language: String,
}

impl AsrInjectWorker {
    fn run_inner(&self, pipe: &AuxPipelineView) {
        // ctx_of：vp → 上下文（Python `ctx_of = {ctx.vp: ctx for ctx in pipeline.contexts}`）
        let ctx_of: HashMap<&str, Arc<TaskContext>> = pipe
            .contexts
            .iter()
            .map(|c| (c.vp.as_str(), c.clone()))
            .collect();

        let on_video_done = |idx: i64, entry: &Value| {
            let vp = self.missing.get(idx.max(0) as usize);
            let Some(ctx) = vp.and_then(|vp| ctx_of.get(vp.as_str())) else {
                return;
            };
            // Python: text = (entry.get("text") or "").strip() if entry.get("ok") else ""
            let ok = entry.get("ok").and_then(Value::as_bool) == Some(true);
            let text = if ok {
                entry
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_string()
            } else {
                String::new()
            };
            *ctx.extra_meta.lock().unwrap_or_else(|e| e.into_inner()) =
                format_transcribe_block(&text, "", self.max_chars as usize, &self.prompt_language);
            ctx.complete_stage("asr");
        };

        let log = self.on_log.clone();
        let r = crate::services::transcribe::run_inject_batch(
            &self.missing,
            self.max_chars,
            Some(&|m: &str| log("info", m)),
            Some(self.stop.as_ref() as &dyn CancelFlag),
            Some(&on_video_done),
        );
        if self.stop.is_cancelled() {
            (self.on_log)("warn", "[语音辅助] 已停止（已完成视频保留转写文本）");
        } else if r.get("ok").and_then(Value::as_bool) != Some(true) {
            // Python: f"[语音辅助] 注入失败（不影响重命名）: {r.get('error')}"
            let err = match r.get("error") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Null) | None => "None".to_string(),
                Some(other) => other.to_string(),
            };
            (self.on_log)(
                "warn",
                &format!("[语音辅助] 注入失败（不影响重命名）: {err}"),
            );
        } else {
            // Python: logger.debug(f"[语音辅助] 已生成 {len(r.get('texts') or {})} 个视频的参考文本")
            let n = r
                .get("texts")
                .and_then(Value::as_object)
                .map(|m| m.len())
                .unwrap_or(0);
            log::debug!("[语音辅助] 已生成 {n} 个视频的参考文本");
        }
    }
}

impl hammy_engine::pipeline::AuxWorker for AsrInjectWorker {
    fn stage_key(&self) -> &'static str {
        "asr"
    }

    fn run(&self, pipe: &AuxPipelineView) {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run_inner(pipe)));
        if let Err(e) = r {
            log::error!(
                "ASR 注入线程异常: {}",
                e.downcast_ref::<String>()
                    .cloned()
                    .unwrap_or_else(|| "panic".into())
            );
        }
        // Python finally: for ctx in pipeline.contexts: ctx.fail_remaining(self.stage_key)
        for ctx in &*pipe.contexts {
            ctx.fail_remaining(Some("asr"));
        }
    }
}

// ═══ Tagger 集成辅助阶段（Python `TaggerInjectWorker`） ═════════════

/// 结果落盘回调（Python `save_fn=tagger_mod.save_tag_results` 对位）。
type SaveFn = Arc<dyn Fn(&Map<String, Value>) -> std::io::Result<()> + Send + Sync>;

/// Tagger 集成辅助阶段：消费 tagger_queue，常驻引擎流式推理。
pub struct TaggerInjectWorker {
    pub stop: Arc<hammy_engine::similarity::AtomicCancel>,
    pub on_log: crate::runner::LogCb,
    pub threshold: f64,
    pub general_count: usize,
    pub save_fn: SaveFn,
}

/// 已 send 未收结果上限（与手动分析一致）。Python 对位 `_PIPE_DEPTH`。
const PIPE_DEPTH: usize = 2;

/// sent 条目：ctx + vid + 显示名（Python `sent[ctx.index] = (ctx, vid, name)`）。
type SentEntry = (Arc<TaskContext>, String, String);

impl TaggerInjectWorker {
    fn _start_engine(&self, total: usize) -> Option<crate::services::tagger::AnalyzeStream<'_>> {
        log::debug!("[标签辅助] 集成开启，正在启动分析引擎（与抽帧并行）…");
        let log: crate::services::tagger::AnalyzeLogFn = {
            let log_cb = self.on_log.clone();
            Arc::new(move |m: &str| log_cb("info", m))
        };
        crate::services::tagger::start_analyze_stream(
            total as i64,
            self.threshold,
            self.threshold,
            Some(self.stop.as_ref() as &dyn CancelFlag),
            Some(log),
        )
    }

    /// 收一条推理结果：存 entry + 以内存结果构建召回查询词；Python 对位 `_record`。
    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        vr: &Value,
        sent: &mut HashMap<usize, SentEntry>,
        results: &mut Map<String, Value>,
        lib: Option<&std::collections::HashMap<String, crate::services::tagger::TermLibEntry>>,
    ) {
        // Python: vi = int(vr.get("index", -1))
        let vi = vr.get("index").and_then(Value::as_i64).unwrap_or(-1);
        if vi < 0 {
            return;
        }
        let Some((ctx, vid, name)) = sent.remove(&(vi as usize)) else {
            return;
        };
        if truthy(vr.get("error")) {
            let err = vr.get("error").map(value_to_str).unwrap_or_default();
            self.mark(&ctx, results, Some(&vid), &err);
            (self.on_log)(
                "warn",
                &format!(
                    "[标签辅助] {name} — 识别失败: {}",
                    err.chars().take(120).collect::<String>()
                ),
            );
            return;
        }
        let mut entry = json!({
            "character_tags": vr.get("character_tags").cloned().unwrap_or(json!([])),
            "ip_tags": vr.get("ip_tags").cloned().unwrap_or(json!([])),
            "general_tags": vr.get("general_tags").cloned().unwrap_or(json!([])),
            "error": null,
        });
        if truthy(vr.get("category")) {
            entry["category"] =
                Value::String(vr.get("category").map(value_to_str).unwrap_or_default());
        }
        results.insert(vid, entry.clone());
        // Python: ctx.tagger_hits, ctx.literal_meta = tagger_mod.tagger_injection(entry, lib, self.general_count)
        {
            let (hits, q) =
                crate::services::tagger::tagger_injection(&entry, lib, self.general_count);
            *ctx.tagger_hits.lock().unwrap_or_else(|e| e.into_inner()) = hits;
            *ctx.literal_meta.lock().unwrap_or_else(|e| e.into_inner()) =
                if q.is_empty() { None } else { Some(q) };
        }
        ctx.complete_stage("tagger");
    }

    /// 单任务失败：仅计数（error 条目不落盘），上下文照常交付；Python 对位 `_mark`。
    fn mark(
        &self,
        ctx: &Arc<TaskContext>,
        results: &mut Map<String, Value>,
        vid: Option<&str>,
        error: &str,
    ) {
        let vid = vid
            .map(str::to_string)
            .unwrap_or_else(|| stable_id(&ctx.vp));
        results.insert(
            vid,
            json!({
                "character_tags": [],
                "ip_tags": [],
                "general_tags": [],
                "error": error,
            }),
        );
        ctx.complete_stage("tagger");
    }

    /// 机会性收取已就绪结果（非阻塞）。Python 对位 `_drain`。
    fn drain(
        &self,
        stream: &mut crate::services::tagger::AnalyzeStream<'_>,
        sent: &mut HashMap<usize, SentEntry>,
        results: &mut Map<String, Value>,
        lib: Option<&std::collections::HashMap<String, crate::services::tagger::TermLibEntry>>,
    ) {
        loop {
            let Some(vr) = stream.try_next_result() else {
                return;
            };
            self.record(&vr, sent, results, lib);
        }
    }

    /// 单任务：机会性收结果 → 管道背压 → send；Python 对位 `_handle_ctx`（返回 false = 引擎中断/停止）。
    #[allow(clippy::too_many_arguments)]
    fn handle_ctx(
        &self,
        ctx: &Arc<TaskContext>,
        stream: &mut crate::services::tagger::AnalyzeStream<'_>,
        sent: &mut HashMap<usize, SentEntry>,
        results: &mut Map<String, Value>,
        lib: Option<&std::collections::HashMap<String, crate::services::tagger::TermLibEntry>>,
    ) -> bool {
        // Python: vid = stable_id(ctx.vp); name = Path(ctx.vp).name
        let vid = stable_id(&ctx.vp);
        let name = std::path::Path::new(&ctx.vp)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| ctx.vp.clone());
        self.drain(stream, sent, results, lib);
        if stream.broken || self.stop.is_cancelled() {
            return false;
        }
        // Python: if not ctx.frames: ctx.complete_stage("tagger")——抽帧失败：无辅助标签
        let b64s: Option<Vec<String>> = {
            let guard = ctx.frames.lock().unwrap_or_else(|e| e.into_inner());
            let frames = guard.as_deref().unwrap_or(&[]);
            if frames.is_empty() {
                None
            } else {
                Some(
                    crate::services::tagger::per_point_frames(frames)
                        .into_iter()
                        .map(|f| f.b64.clone())
                        .collect(),
                )
            }
        };
        let Some(b64s) = b64s else {
            ctx.complete_stage("tagger");
            return true;
        };
        // Python: while len(sent) >= self._PIPE_DEPTH: vr = stream.next_result(); …
        while sent.len() >= PIPE_DEPTH {
            let Some(vr) = stream.next_result() else {
                return true; // Python return（交回主循环判 broken）
            };
            self.record(&vr, sent, results, lib);
        }
        // Python: if not stream.send({"index": ctx.index, "name": name, "frames": [...]}): return
        if !stream.send(&json!({"index": ctx.index as i64, "name": name, "frames": b64s})) {
            return true;
        }
        sent.insert(ctx.index, (ctx.clone(), vid, name));
        true
    }

    fn run_inner<'s>(
        &'s self,
        q: &crossbeam_channel::Receiver<Arc<TaskContext>>,
        pipe: &AuxPipelineView,
        stream: &mut Option<crate::services::tagger::AnalyzeStream<'s>>,
        sent: &mut HashMap<usize, SentEntry>,
        results: &mut Map<String, Value>,
        lib: &Option<std::collections::HashMap<String, crate::services::tagger::TermLibEntry>>,
    ) {
        let mut start_failed = stream.is_none();
        loop {
            if self.stop.is_cancelled() {
                break;
            }
            match q.recv_timeout(std::time::Duration::from_millis(500)) {
                Ok(ctx) => {
                    if stream.is_none() && !start_failed && !self.stop.is_cancelled() {
                        *stream = self._start_engine(pipe.contexts.len());
                        start_failed = stream.is_none();
                    }
                    let Some(st) = stream.as_mut() else {
                        self.mark(&ctx, results, None, "分析引擎启动失败");
                        continue;
                    };
                    if !self.handle_ctx(&ctx, st, sent, results, lib.as_ref()) {
                        if st.broken {
                            self.drain(st, sent, results, lib.as_ref());
                            (self.on_log)("warn", "[标签辅助] 分析引擎中断，剩余视频降级为无标签");
                            break;
                        }
                        if self.stop.is_cancelled() {
                            break;
                        }
                    }
                }
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    // Python 对位：等待间隙机会性收取已就绪结果
                    if let Some(st) = stream.as_mut() {
                        self.drain(st, sent, results, lib.as_ref());
                    }
                    // producer_done 且队列空 → 退出
                    if pipe.producer_done.load(std::sync::atomic::Ordering::SeqCst) && q.is_empty()
                    {
                        break;
                    }
                    continue;
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
            }
        }
        // 收尾只收已 send 的结果（引擎常驻不关 stdin，等 EOF 会挂起；停止路径用 try_next_result）
        if let Some(st) = stream.as_mut() {
            if self.stop.is_cancelled() {
                while !sent.is_empty() {
                    let Some(vr) = st.try_next_result() else {
                        break;
                    };
                    self.record(&vr, sent, results, lib.as_ref());
                }
            } else {
                while !sent.is_empty() && !self.stop.is_cancelled() {
                    let Some(vr) = st.next_result() else {
                        break;
                    };
                    self.record(&vr, sent, results, lib.as_ref());
                }
            }
        }
    }
}

impl hammy_engine::pipeline::AuxWorker for TaggerInjectWorker {
    fn stage_key(&self) -> &'static str {
        "tagger"
    }

    fn run(&self, pipe: &AuxPipelineView) {
        let Some(q) = &pipe.tagger_queue else {
            return;
        };
        // Python 对位：所有上下文的 tagger 阶段均已终态时直接返回
        if !pipe.contexts.iter().any(|ctx| ctx.stage_pending("tagger")) {
            return;
        }
        let lib = crate::services::tagger::load_term_library_map();
        // 引擎前置启动（未停止时）：与抽帧并行加载
        let mut stream: Option<crate::services::tagger::AnalyzeStream<'_>> =
            if self.stop.is_cancelled() {
                None
            } else {
                self._start_engine(pipe.contexts.len())
            };
        let mut sent: HashMap<usize, SentEntry> = HashMap::new();
        let mut results: Map<String, Value> = Map::new();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.run_inner(q, pipe, &mut stream, &mut sent, &mut results, &lib);
        }));
        if let Err(e) = r {
            log::error!(
                "Tagger 集成线程异常: {}",
                e.downcast_ref::<String>()
                    .cloned()
                    .unwrap_or_else(|| "panic".into())
            );
        }
        // Python finally：
        if let Some(st) = stream.take() {
            st.close();
        }
        for ctx in &*pipe.contexts {
            ctx.fail_remaining(Some("tagger"));
        }
        if !results.is_empty() {
            if let Err(e) = (self.save_fn)(&results) {
                (self.on_log)("err", &format!("[标签辅助] 标签结果落盘失败: {e}"));
            }
        }
        let ok_n = results.values().filter(|r| !truthy(r.get("error"))).count();
        if !results.is_empty() && !self.stop.is_cancelled() {
            log::debug!("[标签辅助] 集成完成：成功 {ok_n}/{}", results.len());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_transcribe_block_cases() {
        assert_eq!(format_transcribe_block("  ", "", 2000, "zh"), "");
        let b = format_transcribe_block("你好", "ja", 2000, "zh");
        assert!(b.starts_with("【语音辅助参考】"));
        assert!(b.contains("- 语言: ja"));
        assert!(b.contains("- 转写文本: 你好"));
        assert!(b.contains("注意：过长文本可能已截断，勿凭残缺片段推断。"));
        let long = format_transcribe_block(&"字".repeat(2100), "", 2000, "zh");
        assert!(long.contains("…（已截断）"));
        assert!(!long.contains(&"字".repeat(2001)));
        let b2 = format_transcribe_block(&"a".repeat(150), "", 50, "zh");
        assert!(b2.contains("…（已截断）"));
        let b3 = format_transcribe_block("x", "", 2000, "zh");
        assert!(!b3.contains("- 语言:"));
    }
}
