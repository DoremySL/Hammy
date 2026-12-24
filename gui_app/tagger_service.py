"""Hammy-tagger 批量识别与标签查询服务。"""
from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .config_store import load_tagger_config
from .js_push import js_pusher
from .task_locks import gpu_stop_event, gpu_task_lock
from batch_rename.utils import safe_float, safe_int


def _push_log(msg: str, level: str = "info") -> None:
    js_pusher.push("appendLog", msg, level)


def _general_count() -> int:
    return max(0, safe_int(load_tagger_config().get("general_count"), 15))


def _engine_unavailable(vid_list: List, results: Dict[str, Any],
                        total: int,
                        error: str = "分析引擎启动失败") -> Dict[str, Any]:
    _push_log(f"IP分析失败：{str(error)[:200]}", "err")
    for vid in vid_list:
        results[vid] = {"character_tags": [], "ip_tags": [], "error": error}
    return {"ok": False, "results": results, "ok_count": 0, "total": total, "error": error}


def detect_ip_tags(items: List) -> Dict[str, Any]:
    """对选中视频执行辅助分类标签识别（items: [[video_id, video_path], ...]）。"""
    from .tagger import (
        TAG_THRESHOLD, ensure_model_files, extract_frames_for_tagger,
        get_status, save_tag_results, start_analyze_stream, video_sampling_config,
    )
    from batch_rename.dependencies import ffmpeg_tools

    status = get_status()
    if not status["ready"]:
        return {"ok": False, "results": {}, "error": "Hammy-tagger 未安装或未就绪，请先在扩展功能页安装依赖"}

    pcfg = load_tagger_config()
    frame_cfg = video_sampling_config()
    threshold = min(1, max(0.1, safe_float(pcfg.get("threshold"), TAG_THRESHOLD)))

    if not ffmpeg_tools.ffmpeg:
        try:
            ffmpeg_tools.locate()
        except Exception as e:
            return {"ok": False, "results": {}, "error": f"ffmpeg 不可用: {e}"}

    if not gpu_task_lock.acquire(blocking=False):
        return {"ok": False, "results": {}, "error": "已有 GPU 任务在运行，请等待完成后再试"}
    gpu_stop_event.clear()

    vid_list = [item[0] for item in items]
    video_paths = [item[1] for item in items]
    total = len(video_paths)
    results: Dict[str, Any] = {}
    stream = None

    try:
        _push_log(f"正在分析 {total} 个视频的IP信息…")
        t0 = time.time()

        files_err = ensure_model_files()
        if files_err:
            _push_log(f"IP分析失败：{files_err}", "err")
            return {"ok": False, "results": {}, "ok_count": 0, "total": total, "error": files_err}

        from .llama_cpp import pause_for_task
        pause_for_task(log_fn=_push_log)

        stream = start_analyze_stream(
            total,
            tag_threshold=threshold,
            ip_threshold=threshold,
            stop_event=gpu_stop_event,
            on_log=_push_log,
        )
        if stream is None:
            return _engine_unavailable(vid_list, results, total)
        if not stream.wait_ready():
            close_res = stream.close()
            stream = None
            if gpu_stop_event.is_set():
                _push_log("  分析已停止", "warn")
                return {"ok": False, "results": results, "ok_count": 0,
                        "total": total, "error": "已停止"}
            err_txt = close_res.get("error") or "分析引擎启动失败"
            return _engine_unavailable(vid_list, results, total, err_txt)

        frame_workers = min(6, max(1, total))
        max_pending = frame_workers * 4
        pipe_depth = 4
        done = 0
        sent: Dict[int, Tuple[str, str]] = {}

        def _record_result(vr: Dict[str, Any]) -> None:
            nonlocal done
            done += 1
            vi = int(vr.get("index", -1))
            vid, name = sent.pop(vi, (None, f"视频{vi + 1}"))
            if vid is None:
                return
            if vr.get("error"):
                results[vid] = {"character_tags": [], "ip_tags": [], "error": str(vr["error"])}
                _push_log(f"  [{done}/{total}] {name} — 分析失败: {vr['error']}", "err")
            else:
                entry = {
                    "character_tags": vr.get("character_tags", []),
                    "ip_tags": vr.get("ip_tags", []),
                    "general_tags": vr.get("general_tags", []),
                    "error": None,
                }
                if vr.get("category"):
                    entry["category"] = str(vr["category"])
                results[vid] = entry
                cat = entry.get("category") or "?"
                chars = ", ".join(t["name"] for t in entry["character_tags"]) or "无"
                ips = ", ".join(t["name"] for t in entry["ip_tags"]) or "无"
                _push_log(f"  [{done}/{total}] {name} — {cat.upper()} | 角色: {chars} | IP: {ips}")
            js_pusher.push("setProgress", done, total)

        def _drain_ready() -> None:
            while True:
                vr = stream.try_next_result()
                if vr is None:
                    return
                _record_result(vr)

        def _deliver_frame(f, i) -> bool:
            nonlocal done
            if gpu_stop_event.is_set():
                return False
            vid, vpath = vid_list[i], video_paths[i]
            name = Path(vpath).name
            _drain_ready()
            if stream.broken:
                return False
            try:
                frames = f.result()
            except Exception as e:
                done += 1
                msg = f"抽帧异常: {str(e)[:100]}"
                results[vid] = {"character_tags": [], "ip_tags": [], "error": msg}
                _push_log(f"  [{done}/{total}] {name} — {msg}", "err")
                js_pusher.push("setProgress", done, total)
                return True
            if not frames:
                done += 1
                results[vid] = {"character_tags": [], "ip_tags": [], "error": "抽帧失败"}
                _push_log(f"  [{done}/{total}] {name} — 抽帧失败", "err")
                js_pusher.push("setProgress", done, total)
                return True
            while len(sent) >= pipe_depth:
                vr = stream.next_result()
                if vr is None:
                    return False
                _record_result(vr)
            if not stream.send({"index": i, "name": name, "frames": frames, "pretrimmed": True}):
                done += 1
                results[vid] = {"character_tags": [], "ip_tags": [], "error": "推理中断"}
                _push_log(f"  [{done}/{total}] {name} — 推理中断（引擎已退出）", "err")
                js_pusher.push("setProgress", done, total)
                return False
            sent[i] = (vid, name)
            del frames
            return True

        ex = ThreadPoolExecutor(max_workers=frame_workers, thread_name_prefix="tagger-frame")
        try:
            futures: Dict[Any, int] = {}
            pipeline_ok = True
            for i, vpath in enumerate(video_paths):
                if gpu_stop_event.is_set():
                    break
                while len(futures) >= max_pending:
                    for f in wait(futures, return_when=FIRST_COMPLETED)[0]:
                        if not _deliver_frame(f, futures.pop(f)):
                            pipeline_ok = False
                    if not pipeline_ok:
                        break
                if not pipeline_ok:
                    break
                futures[ex.submit(extract_frames_for_tagger, vpath, gpu_stop_event, frame_cfg)] = i
            while futures and pipeline_ok:
                for f in wait(futures, return_when=FIRST_COMPLETED)[0]:
                    if not _deliver_frame(f, futures.pop(f)):
                        pipeline_ok = False
            while sent and pipeline_ok:
                vr = stream.next_result()
                if vr is None:
                    pipeline_ok = False
                    break
                _record_result(vr)
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

        close_result = stream.close()
        stopped = gpu_stop_event.is_set()
        if stopped:
            _push_log("  分析已停止", "warn")
        elif not close_result["ok"]:
            err_txt = close_result.get("error") or "推理中断"
            for vid in vid_list:
                if vid not in results:
                    results[vid] = {"character_tags": [], "ip_tags": [], "error": err_txt}
            _push_log(f"  推理中断: {str(err_txt)[:200]}", "err")

        save_tag_results(results)

        ok_count = sum(1 for r in results.values() if not r.get("error"))
        if stopped:
            _push_log(f"IP分析已停止（完成 {ok_count}/{total}，结果已保存）", "warn")
            return {"ok": False, "results": results, "ok_count": ok_count,
                    "total": total, "error": "已停止"}
        if not close_result["ok"]:
            err_txt = close_result.get("error") or "推理失败"
            _push_log(f"IP分析中止：{str(err_txt)[:200]}", "err")
            return {"ok": False, "results": results, "ok_count": ok_count,
                    "total": total, "error": err_txt}
        _push_log(f"IP分析完成：成功 {ok_count}/{total}（耗时 {time.time() - t0:.1f}s）")
        return {"ok": True, "results": results, "ok_count": ok_count,
                "total": total, "error": None}
    except Exception as e:
        if stream is not None:
            try:
                stream.close()
            except Exception as ce:
                _push_log(f"关闭分析引擎失败: {ce}", "warn")
        ok_count = sum(1 for r in results.values() if not r.get("error"))
        _push_log(f"IP分析失败：{str(e)[:200]}", "err")
        return {"ok": False, "results": results, "ok_count": ok_count,
                "total": total, "error": str(e)}
    finally:
        gpu_stop_event.clear()
        gpu_task_lock.release()


def get_tagger_tags(video_id: str) -> Dict[str, Any]:
    """获取指定视频的可展示 tagger 标签。"""
    from .tagger import filter_display_tags, load_tagger_entry, load_term_library_map
    entry = load_tagger_entry(video_id)
    if not entry:
        return {"ok": False, "character_tags": [], "ip_tags": [], "general_tags": []}
    filtered = filter_display_tags(entry, load_term_library_map(), _general_count())
    return {"ok": True, **entry, **filtered}


def get_tagger_all_tags() -> Dict[str, List[str]]:
    """视频 ID → 可展示标签名列表（英文名+中文名，供待处理搜索）。"""
    from .tagger import filter_display_tags, load_tagger_map, load_term_library_map
    lib = load_term_library_map()
    gen_n = _general_count()
    out: Dict[str, List[str]] = {}
    for vid, data in load_tagger_map().items():
        names: List[str] = []
        for tags in filter_display_tags(data, lib, gen_n).values():
            for t in tags:
                for val in (str(t.get("name") or ""), str(t.get("zh") or "")):
                    if val and val not in names:
                        names.append(val)
        if names:
            out[str(vid)] = names
    return out
