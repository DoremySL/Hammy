"""重命名流水线辅助 worker：ASR 注入与 Tagger 集成，由 BatchPipeline 调度。"""
import queue
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from batch_rename.env import logger
from .workspace_paths import stable_id


def format_transcribe_block(text: str, lang: str = "", max_chars: int = 2000,
                            prompt_language: str = "zh") -> str:
    """转写文本 → 提示词辅助上下文块（截断 + 固定声明头，手动/集成共用）。"""
    text = (text or "").strip()
    if not text:
        return ""
    en = str(prompt_language or "").strip().lower() == "en"
    max_chars = max(100, max_chars)
    if len(text) > max_chars:
        text = text[:max_chars] + ("… (truncated)" if en else "…（已截断）")
    if en:
        parts = ["[Speech Auxiliary Reference]",
                 "The ASR transcript below may contain errors or hallucinations; treat as weak context "
                 "and verify against visuals/metadata. Never output uncorroborated person names, "
                 "proper nouns, or plot claims:"]
        if lang:
            parts.append(f"- Language: {lang}")
        parts.append(f"- Transcript: {text}")
        parts.append("Note: Long transcripts may be truncated; do not extrapolate from fragments.")
    else:
        parts = ["【语音辅助参考】",
                 "以下 ASR 转写可能含错词或幻觉，仅作弱参考，须结合画面与元数据判断；"
                 "未获佐证的人名、专名及剧情一律不得输出："]
        if lang:
            parts.append(f"- 语言: {lang}")
        parts.append(f"- 转写文本: {text}")
        parts.append("注意：过长文本可能已截断，勿凭残缺片段推断。")
    return "\n".join(parts)


class AsrInjectWorker:
    """ASR 注入辅助阶段：仅处理缺失 SRT 的视频，停止/失败时空文本降级。"""

    stage_key = "asr"

    def __init__(self, missing: List[str], max_chars: int,
                 on_log: Callable[[str, str], None], stop_event: threading.Event,
                 prompt_language: str = "zh"):
        self.missing = missing
        self.max_chars = max(100, int(max_chars))
        self.on_log = on_log
        self.stop_event = stop_event
        self.prompt_language = prompt_language

    def run(self, pipeline) -> None:
        try:
            self._run(pipeline)
        finally:
            for ctx in pipeline.contexts:
                ctx.fail_remaining(self.stage_key)

    def _run(self, pipeline) -> None:
        from . import transcribe_cpp
        ctx_of = {ctx.vp: ctx for ctx in pipeline.contexts}

        def _on_video_done(idx: int, entry: Dict[str, Any]) -> None:
            vp = self.missing[idx] if idx < len(self.missing) else None
            ctx = ctx_of.get(vp)
            if ctx is None:
                return
            text = (entry.get("text") or "").strip() if entry.get("ok") else ""
            ctx.extra_meta = format_transcribe_block(
                text, "", self.max_chars, self.prompt_language)
            ctx.complete_stage(self.stage_key)

        r = transcribe_cpp.run_inject_batch(
            self.missing, max_chars=self.max_chars,
            on_log=lambda m: self.on_log("info", str(m)),
            stop_event=self.stop_event,
            on_video_done=_on_video_done)
        if self.stop_event.is_set():
            self.on_log("warn", "[语音辅助] 已停止（已完成视频保留转写文本）")
        elif not r.get("ok"):
            self.on_log("warn", f"[语音辅助] 注入失败（不影响重命名）: {r.get('error')}")
        else:
            logger.debug(f"[语音辅助] 已生成 {len(r.get('texts') or {})} 个视频的参考文本")


class TaggerInjectWorker:
    """Tagger 集成辅助阶段：消费 tagger_queue，常驻引擎流式推理。"""

    stage_key = "tagger"
    _PIPE_DEPTH = 4  # 已 send 未收结果上限

    def __init__(self, stop_event: threading.Event,
                 on_log: Callable[[str, str], None],
                 threshold: float, general_count: int,
                 save_fn: Callable[[Dict[str, Any]], None],
                 disabled_groups: Iterable[str] = ()):
        self.stop_event = stop_event
        self.on_log = on_log
        self.threshold = threshold
        self.general_count = max(0, int(general_count))
        self.save_fn = save_fn
        self.disabled_groups = frozenset(disabled_groups)

    def run(self, pipeline) -> None:
        q = pipeline.tagger_queue
        if q is None:
            return
        if not any(ctx.stage_pending("tagger") for ctx in pipeline.contexts):
            return
        from . import tagger as tagger_mod
        results: Dict[str, Any] = {}   # vid → tags entry（含 error，仅用于统计）
        stream = None
        sent: Dict[int, Any] = {}
        lib = tagger_mod.load_term_library_map()
        start_failed = False
        try:
            # 引擎提前启动：模型加载与首视频抽帧重叠
            if not self.stop_event.is_set():
                stream = self._start_engine(len(pipeline.contexts), tagger_mod)
                start_failed = stream is None
            while not self.stop_event.is_set():
                try:
                    ctx = q.get(timeout=0.03 if sent else 0.5)
                except queue.Empty:
                    # 队列空等时照常收已就绪结果，防与 aux 额度互等成环
                    if stream is not None:
                        self._drain(stream, sent, results, lib, tagger_mod)
                    if pipeline.producer_done.is_set() and q.empty():
                        break
                    continue
                if ctx is None:
                    break
                if stream is None:
                    if not start_failed:
                        stream = self._start_engine(len(pipeline.contexts), tagger_mod)
                        start_failed = stream is None
                    if stream is None:
                        self._mark(ctx, results, None, "分析引擎启动失败")
                        continue
                self._handle_ctx(ctx, stream, sent, results, lib, tagger_mod)
                if stream.broken:
                    self._drain(stream, sent, results, lib, tagger_mod)
                    self.on_log("warn", "[标签辅助] 分析引擎中断，剩余视频降级为无标签")
                    break
            # 收尾只收已 send 的结果：引擎常驻不关 stdin，等 EOF 会挂起
            if stream is not None:
                if self.stop_event.is_set():
                    # 停止路径：引擎已算完的结果照常落盘
                    while sent:
                        vr = stream.try_next_result()
                        if vr is None:
                            break
                        self._record(vr, sent, results, lib, tagger_mod)
                else:
                    while sent and not self.stop_event.is_set():
                        vr = stream.next_result()
                        if vr is None:
                            break
                        self._record(vr, sent, results, lib, tagger_mod)
        except Exception as e:
            logger.error(f"Tagger 集成线程异常: {e}", exc_info=True)
        finally:
            if stream is not None:
                stream.close()
            for ctx in pipeline.contexts:
                ctx.fail_remaining(self.stage_key)
            if results:
                self.save_fn(results)
            ok_n = sum(1 for r in results.values() if not r.get("error"))
            if results and not self.stop_event.is_set():
                logger.debug(f"[标签辅助] 集成完成：成功 {ok_n}/{len(results)}")

    def _start_engine(self, total: int, tagger_mod):
        """启动引擎：模型加载与首视频抽帧重叠（全部命中缓存时不启动）。"""
        logger.debug("[标签辅助] 集成开启，正在启动分析引擎（与抽帧并行）…")
        return tagger_mod.start_analyze_stream(
            total, tag_threshold=self.threshold, ip_threshold=self.threshold,
            stop_event=self.stop_event,
            on_log=lambda m: self.on_log("info", str(m)))

    def _handle_ctx(self, ctx, stream, sent, results, lib, tagger_mod) -> None:
        """单任务：机会性收结果 → 管道背压 → send。"""
        vid = stable_id(ctx.vp)
        name = Path(ctx.vp).name
        self._drain(stream, sent, results, lib, tagger_mod)
        if stream.broken or self.stop_event.is_set():
            return
        if not ctx.frames:
            ctx.complete_stage(self.stage_key)  # 抽帧失败：无辅助标签
            return
        try:
            while len(sent) >= self._PIPE_DEPTH:
                vr = stream.next_result()
                if vr is None:
                    return
                self._record(vr, sent, results, lib, tagger_mod)
            if not stream.send({"index": ctx.index, "name": name,
                                "frames": [f.b64 for f in tagger_mod.per_point_frames(ctx.frames)],
                                "pretrimmed": True}):
                return
            sent[ctx.index] = (ctx, vid, name)
        except Exception as e:
            logger.debug(f"Tagger send 失败 ({name}): {e}")

    def _drain(self, stream, sent, results, lib, tagger_mod) -> None:
        """机会性收取已就绪结果（非阻塞；停止后引擎已算完的也照常收）。"""
        while True:
            vr = stream.try_next_result()
            if vr is None:
                return
            self._record(vr, sent, results, lib, tagger_mod)

    def _record(self, vr: Dict[str, Any], sent, results, lib, tagger_mod) -> None:
        """收一条推理结果：存 entry + 以内存结果构建召回查询词。"""
        vi = int(vr.get("index", -1))
        item = sent.pop(vi, None)
        if item is None:
            return
        ctx, vid, name = item
        if vr.get("error"):
            self._mark(ctx, results, vid, str(vr["error"]))
            self.on_log("warn", f"[标签辅助] {name} — 识别失败: {str(vr['error'])[:120]}")
            return
        entry = {"character_tags": vr.get("character_tags", []),
                 "ip_tags": vr.get("ip_tags", []),
                 "general_tags": vr.get("general_tags", []),
                 "error": None}
        if vr.get("category"):
            entry["category"] = str(vr["category"])
        results[vid] = entry
        ctx.tagger_hits, ctx.tagger_general_hits = tagger_mod.tagger_injection(
            entry, lib, self.general_count, self.disabled_groups)
        ctx.complete_stage(self.stage_key)

    def _mark(self, ctx, results, vid: Optional[str], error: str) -> None:
        """单任务失败：仅计数（error 条目不落盘），上下文照常交付。"""
        if vid is None:
            vid = stable_id(ctx.vp)
        results[vid] = {"character_tags": [], "ip_tags": [], "general_tags": [],
                        "error": error}
        ctx.complete_stage(self.stage_key)
