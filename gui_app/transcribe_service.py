"""语音转写与字幕导出/翻译服务。"""
from __future__ import annotations

import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import discovery
from .config_store import load_config
from .constants import PROBE_POOL_WORKERS
from .js_push import js_pusher
from .task_locks import gpu_stop_event, gpu_task_lock
from .workspace_paths import TRANSCRIBE_SRT_DIR
from batch_rename.utils import safe_int


def _push_log(msg: str, level: str = "info") -> None:
    js_pusher.push("appendLog", msg, level)


def _save_transcribe_srt(results: Dict[str, Any]) -> None:
    """保存 SRT 文件与索引；静音/空字幕不落盘不索引。"""
    from .transcribe_cpp import save_transcript_records
    TRANSCRIBE_SRT_DIR.mkdir(parents=True, exist_ok=True)
    langs = {}
    for vid, data in results.items():
        if data.get("error") or not (data.get("srt") or "").strip():
            continue
        try:
            (TRANSCRIBE_SRT_DIR / f"{vid}.srt").write_text(data.get("srt", ""), encoding="utf-8")
        except OSError as e:
            data["error"] = f"SRT 写入失败: {e}"
            _push_log(f"SRT 写入失败 ({vid}): {e}", "err")
            continue
        langs[vid] = {"language": data.get("language", ""),
                      "model": data.get("model", "")}
    save_transcript_records(langs)


def transcribe_videos(vid_list: List, video_paths: List) -> Dict[str, Any]:
    """批量转写并保存 SRT。需持有 gpu_task_lock。"""
    from .transcribe_cpp import get_current_model, run_transcription_batch

    probes: Dict[Any, Dict[str, Any]] = {}
    with ThreadPoolExecutor(PROBE_POOL_WORKERS) as ex:
        futures = {ex.submit(discovery.probe_video, p): v
                   for v, p in zip(vid_list, video_paths)}
        for fut in as_completed(futures):
            if gpu_stop_event.is_set():
                for f in futures:
                    f.cancel()
                return {"ok": False, "results": {}, "ok_count": 0,
                        "total": len(video_paths), "skipped": 0,
                        "skipped_ids": [], "error": "已停止"}
            probes[futures[fut]] = fut.result()
    pairs = [(v, p) for v, p in zip(vid_list, video_paths)
             if probes.get(v, {}).get("has_audio") is not False]
    skipped_ids = [v for v, p in zip(vid_list, video_paths)
                   if probes.get(v, {}).get("has_audio") is False]
    skipped = len(skipped_ids)
    vid_list = [p[0] for p in pairs]
    video_paths = [p[1] for p in pairs]
    total = len(video_paths)
    if skipped:
        _push_log(f"跳过 {skipped} 个无音频视频")
    if not video_paths:
        return {"ok": True, "results": {}, "ok_count": 0,
                "total": 0, "skipped": skipped, "skipped_ids": skipped_ids,
                "error": None}

    model = get_current_model()
    results: Dict[str, Any] = {}

    try:
        _push_log(f"正在转写 {total} 个视频的语音…")
        js_pusher.push("setProgress", 0, total)

        from .llama_cpp import pause_for_task
        pause_for_task(log_fn=_push_log)

        t0 = time.time()
        done = 0

        def _on_done(idx: int, entry: Dict[str, Any]):
            nonlocal done
            done += 1
            name = Path(video_paths[idx]).name if idx < len(video_paths) else f"视频{idx+1}"
            if entry.get("ok"):
                if entry.get("silent"):
                    _push_log(f"  [{done}/{total}] {name} — 无语音，不生成字幕")
                    js_pusher.push("setProgress", done, total)
                    return
                seg_count = entry.get("srt", "").count("-->")
                _push_log(f"  [{done}/{total}] {name} — 完成 {seg_count} 段")
            else:
                err_txt = str(entry.get("error", ""))
                _push_log(f"  [{done}/{total}] {name} — 转写失败"
                          + (f": {err_txt[:200]}" if err_txt else ""), "err")
                if err_txt and any(k in err_txt.lower()
                                   for k in ("out of memory", "oom", "alloc")):
                    _push_log("    （显存不足，可关闭其他占显存的功能后重试）", "warn")
            js_pusher.push("setProgress", done, total)

        batch_result = run_transcription_batch(
            video_paths,
            on_video_done=_on_done, on_log=_push_log,
            stop_event=gpu_stop_event,
        )
        elapsed = time.time() - t0

        per_video = batch_result.get("per_video") or []
        has_done = any((tr or {}).get("ok") for tr in per_video)
        if not batch_result["ok"]:
            err_txt = str(batch_result.get("error") or "")
            if not has_done:
                _push_log(f"  转写失败: {err_txt[:200]}", "err")
                return {"ok": False, "results": {}, "ok_count": 0,
                        "total": total, "skipped": skipped, "skipped_ids": skipped_ids,
                        "error": batch_result.get("error")}
            _push_log(f"  转写中止（{err_txt}），保留已完成的 "
                      f"{sum(1 for tr in per_video if (tr or {}).get('ok'))} 个结果", "warn")

        for idx, vid in enumerate(vid_list):
            tr = per_video[idx] if idx < len(per_video) else {"ok": False, "error": "无结果"}
            if not tr.get("ok"):
                results[vid] = {"error": tr.get("error", "转写失败")}
            else:
                results[vid] = {"srt": tr["srt"], "language": tr.get("language", ""),
                                "model": model, "error": None,
                                "silent": bool(tr.get("silent"))}

        if batch_result["ok"]:
            _push_log(f"  转写完成（{total} 个视频，总耗时 {elapsed:.1f}s）")

        _save_transcribe_srt(results)
        ok_count = sum(1 for r in results.values() if not r.get("error"))
        if not batch_result["ok"]:
            err_txt = "已停止" if str(batch_result.get("error") or "") == "已取消" \
                else batch_result.get("error")
            return {"ok": False, "results": results, "ok_count": ok_count,
                    "total": total, "skipped": skipped, "skipped_ids": skipped_ids,
                    "error": err_txt}
        return {"ok": True, "results": results, "ok_count": ok_count,
                "total": total, "skipped": skipped, "skipped_ids": skipped_ids,
                "error": None}
    except Exception as e:
        ok_count = sum(1 for r in results.values() if not r.get("error"))
        _push_log(f"转写失败：{str(e)[:200]}", "err")
        return {"ok": False, "results": results, "ok_count": ok_count,
                "total": total, "skipped": skipped, "skipped_ids": skipped_ids,
                "error": str(e)}


def detect_speech(items: List) -> Dict[str, Any]:
    """对选中视频执行语音转写（items: [[video_id, video_path], ...]）。"""
    from .transcribe_cpp import get_status
    status = get_status()
    if not status["ready"]:
        return {"ok": False, "results": {}, "error": "语音转写未安装或未就绪，请先在扩展功能页安装依赖"}
    if not gpu_task_lock.acquire(blocking=False):
        return {"ok": False, "results": {}, "error": "已有 GPU 任务在运行，请等待完成后再试"}
    gpu_stop_event.clear()
    try:
        return transcribe_videos([it[0] for it in items], [it[1] for it in items])
    finally:
        gpu_stop_event.clear()
        gpu_task_lock.release()


def get_transcript(video_id: str) -> Dict[str, Any]:
    srt_file = TRANSCRIBE_SRT_DIR / f"{video_id}.srt"
    if srt_file.exists():
        try:
            srt_text = srt_file.read_text(encoding="utf-8")
        except OSError as e:
            return {"ok": False, "text": "", "error": str(e)}
        from .transcribe_cpp import get_transcript_language
        return {"ok": True, "text": srt_text, "language": get_transcript_language(video_id)}
    return {"ok": False, "text": ""}


def clear_transcripts() -> Dict[str, Any]:
    from .transcribe_cpp import clear_transcript_records
    clear_transcript_records()
    if TRANSCRIBE_SRT_DIR.exists():
        shutil.rmtree(TRANSCRIBE_SRT_DIR, ignore_errors=True)
    return {"ok": True, "message": "已清除所有语音转写数据"}


def _srt_export_block_reason() -> Optional[str]:
    from .transcribe_cpp import TRANSCRIBE_MODELS, get_current_model
    meta = TRANSCRIBE_MODELS.get(get_current_model()) or {}
    if not meta.get("timestamps", True):
        return (f"{meta.get('title', '当前模型')} 无逐句时间戳，无法导出字幕；"
                "请更换右键转写模型后重试（更换后导出会自动重新转写）")
    return None


def _stale_srt_keys(items: List) -> set:
    from .transcribe_cpp import TRANSCRIBE_MODELS, load_transcript_map
    no_ts = {k for k, m in TRANSCRIBE_MODELS.items() if not m.get("timestamps", True)}
    vids = [str(vid) for vid, _ in items]
    store = load_transcript_map(vids)
    return {vid for vid in vids if store.get(vid, {}).get("model") in no_ts}


def _prepare_stale_srt(items: List, hold_lock: bool = False):
    block = _srt_export_block_reason()
    if block:
        return {"ok": False, "exported": 0, "errors": [block], "need_model_change": True}, set(), False, False
    stale_keys = _stale_srt_keys(items)
    if not stale_keys:
        return None, set(), False, False
    if hold_lock:
        if not gpu_task_lock.acquire(blocking=False):
            return {"ok": False, "exported": 0,
                    "errors": ["已有 GPU 任务在运行，请等待完成后再试"]}, set(), False, False
        gpu_stop_event.clear()
    cancelled = False
    try:
        stale = [[vid, vpath] for vid, vpath in items if str(vid) in stale_keys]
        _push_log(f"检测到 {len(stale)} 个视频的原转写模型无时间戳，自动重新转写…")
        transcribe_videos([s[0] for s in stale], [s[1] for s in stale])
        cancelled = gpu_stop_event.is_set()
    finally:
        if hold_lock:
            gpu_stop_event.clear()
            gpu_task_lock.release()
    return None, _stale_srt_keys(items), True, cancelled


def export_srt(items: List) -> Dict[str, Any]:
    """导出 SRT 字幕到视频同目录。"""
    err, stale_keys, _, cancelled = _prepare_stale_srt(items, hold_lock=True)
    if err:
        return err
    if cancelled:
        return {"ok": False, "exported": 0, "errors": ["已停止"], "cancelled": True}

    exported = 0
    errors = []
    for vid, vpath in items:
        name = Path(vpath).name
        if str(vid) in stale_keys:
            errors.append(f"{name}: 重新转写失败，已跳过")
            continue
        src = TRANSCRIBE_SRT_DIR / f"{vid}.srt"
        if not src.exists():
            errors.append(f"{name}: 无转写数据")
            continue
        dest = Path(vpath).with_suffix(".srt")
        try:
            shutil.copy2(src, dest)
            exported += 1
        except Exception as e:
            errors.append(f"{name}: {e}")
    return {"ok": exported > 0, "exported": exported, "errors": errors}


def export_srt_translated(items: List) -> Dict[str, Any]:
    """导出 SRT 字幕并翻译为中文（.zh.srt）。"""
    from .llama_integration import ai_override, ensure_llama_running, llama_settle
    from .srt_translate import TranslationCancelled, translate_srt_file

    block = _srt_export_block_reason()
    if block:
        return {"ok": False, "exported": 0, "errors": [block], "need_model_change": True}

    if not gpu_task_lock.acquire(blocking=False):
        return {"ok": False, "exported": 0, "errors": ["已有 GPU 任务在运行，请等待完成后再试"]}
    gpu_stop_event.clear()

    try:
        cfg = load_config()
        ai_cfg = cfg.get("ai", {})

        ov = ai_override()
        if ov:
            ai_cfg = {**ai_cfg, **ov}

        api_key = ai_cfg.get("api_key", "")
        base_url = ai_cfg.get("base_url", "")
        model = ai_cfg.get("model", "")
        workers = max(1, safe_int(ai_cfg.get("ai_workers"), 4))
        if not base_url:
            return {"ok": False, "exported": 0, "errors": ["未配置 AI 服务地址（请先在 AI 配置页填写）"]}

        err, stale_keys, had_stale, cancelled = _prepare_stale_srt(items, hold_lock=False)
        if err:
            return err
        if cancelled:
            return {"ok": False, "exported": 0, "errors": ["已停止"], "cancelled": True}
        if had_stale and ov:
            lr = ensure_llama_running()
            if not lr.get("ok"):
                return {"ok": False, "exported": 0,
                        "errors": [lr.get("error") or "本地推理服务启动失败"]}
            if not lr.get("ready") and not llama_settle(gpu_stop_event):
                if gpu_stop_event.is_set():
                    return {"ok": False, "exported": 0, "errors": ["已停止"], "cancelled": True}
                return {"ok": False, "exported": 0, "errors": ["本地推理服务未就绪"]}

        tasks = []
        errors = []
        for idx, item in enumerate(items):
            vid, vpath = item[0], item[1]
            src = TRANSCRIBE_SRT_DIR / f"{vid}.srt"
            name = Path(vpath).name
            if str(vid) in stale_keys:
                errors.append(f"{name}: 重新转写失败，已跳过")
                _push_log(f"  [{idx+1}/{len(items)}] {name} — 重新转写失败，已跳过", "err")
                continue
            if not src.exists():
                errors.append(f"{name}: 无转写数据")
                _push_log(f"  [{idx+1}/{len(items)}] {name} — 无转写数据", "err")
                continue
            dest = Path(vpath).with_suffix(".zh.srt")
            tasks.append((idx, vid, vpath, str(src), str(dest)))

        if not tasks:
            return {"ok": False, "exported": 0, "errors": errors}

        total = len(items)
        _push_log(f"正在翻译 {len(tasks)} 个字幕文件（单文件 {workers} 并发）…")

        exported = 0
        cancelled = False
        for task_pos, (idx, vid, vpath, src, dest) in enumerate(tasks):
            if gpu_stop_event.is_set():
                _push_log(f"  翻译已停止，剩余 {len(tasks) - task_pos} 个文件未处理", "warn")
                cancelled = True
                break
            name = Path(vpath).name
            try:
                translate_srt_file(src, dest, api_key, base_url, model,
                                   workers=workers, log_fn=_push_log,
                                   stop_event=gpu_stop_event,
                                   prompt_language=cfg.get("prompt_language", "zh"))
                exported += 1
                _push_log(f"  [{idx+1}/{total}] {name} — 已导出 {Path(dest).name}")
            except TranslationCancelled:
                _push_log(f"  翻译已停止，已完成 {exported}/{total}", "warn")
                cancelled = True
                break
            except Exception as e:
                errors.append(f"{name}: {e}")
                _push_log(f"  [{idx+1}/{total}] {name} — 翻译失败: {str(e)[:100]}", "err")

        _push_log(f"  翻译{'中止' if cancelled else '完成'}：成功 {exported}/{total}")
        return {"ok": exported > 0, "exported": exported, "errors": errors,
                **({"cancelled": True} if cancelled else {})}
    finally:
        gpu_stop_event.clear()
        gpu_task_lock.release()
