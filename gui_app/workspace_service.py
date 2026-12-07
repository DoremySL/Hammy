"""业务逻辑：缓存路径解析、还原、对账、清理与统计。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import discovery
from .workspace_paths import (NFO_DIR, PROBE_CACHE_FILE, PROBE_KF_CACHE_FILE,
                              SIMILAR_CACHE_FILE, THUMB_DIR)
from .workspace_store import (
    _lock,
    load_history,
    remove_history_by_id,
    save_history,
    save_manifest,
    get_history_by_id,
    update_adhoc_path,
)
from batch_rename.utils import norm_path, os_error_text, path_exists, to_long_path
from batch_rename.video import clear_probe_cache as clear_kf_probe_cache


# ── 缓存路径解析 ──


def find_cached_nfo(vid: str) -> Optional[Path]:
    """查找缓存的 NFO 文件（<stable_id>.nfo，处理时由管线直接以此名写入）。"""
    p = NFO_DIR / f"{vid}.nfo"
    return p if p.exists() else None


# ── 还原功能 ──


def restore_video(vid: str) -> Dict[str, Any]:
    """还原一个视频：把现名 rename 回原名 + 删除视频目录里已导出的 NFO。"""
    with _lock:
        entry = get_history_by_id(vid)
        if not entry:
            return {"ok": False, "message": "未找到还原记录"}

        original_path = entry.get("original_path", "")
        new_path = entry.get("new_path", "")
        status = entry.get("status", "")

        if status not in ("ok", "skipped"):
            return {"ok": False, "message": f"该视频状态为 {status}，无法还原"}

        if not original_path or not new_path or original_path == new_path:
            # 文件名未变只删 history，使其回到待处理
            remove_history_by_id(vid)
            return {"ok": True, "message": "文件名未变化，已从已处理中移除"}

        if not path_exists(new_path):
            return {"ok": False, "message": f"新文件已不存在: {new_path}"}

        if path_exists(original_path):
            return {"ok": False, "message": f"原文件名已存在，跳过避免覆盖: {original_path}"}

        try:
            os.replace(to_long_path(new_path), to_long_path(original_path))
        except OSError as e:
            new_drive = os.path.splitdrive(new_path)[0]
            orig_drive = os.path.splitdrive(original_path)[0]
            if new_drive != orig_drive:
                return {
                    "ok": False,
                    "message": (
                        f"跨磁盘卷无法原子重命名（{new_drive} → {orig_drive}）。"
                        f"请手动移动文件：\n  {new_path}\n  → {original_path}"
                    ),
                }
            return {"ok": False, "message": f"重命名失败: {os_error_text(e)}"}

        # 字幕等附件跟随还原（.srt/.zh.srt 改回原名；NFO 由下方删除逻辑处理）
        try:
            from batch_rename.naming import _rename_companion_files
            _rename_companion_files(
                Path(new_path), Path(original_path),
                suffixes=(".srt", ".zh.srt"),
            )
        except Exception:
            pass

        # 删除视频目录里已导出的 NFO（若有）
        exported_nfo = Path(new_path).with_suffix(".nfo")
        if path_exists(exported_nfo):
            try:
                os.remove(to_long_path(str(exported_nfo)))
            except OSError:
                pass

        # 删除已生成的媒体海报（若有）
        exported_poster = Path(new_path).with_name(f"{Path(new_path).stem}-poster.jpg")
        if path_exists(exported_poster):
            try:
                os.remove(to_long_path(str(exported_poster)))
            except OSError:
                pass

        update_adhoc_path(new_path, original_path)

        remove_history_by_id(vid)

        return {
            "ok": True,
            "message": f"已还原: {Path(new_path).name} → {Path(original_path).name}",
            "original_path": original_path,
            "new_path": new_path,
        }


def restore_videos(vids: List[str]) -> Dict[str, Any]:
    """批量还原多个视频的原文件名。"""
    ok = 0
    failed = 0
    msgs: List[str] = []
    for vid in vids:
        r = restore_video(vid)
        if r.get("ok"):
            ok += 1
        else:
            failed += 1
            if r.get("message"):
                msgs.append(r["message"])
    return {"ok": failed == 0, "ok_count": ok, "failed_count": failed, "messages": msgs[:10]}


def remove_history_for_path(path: str) -> bool:
    """按现路径（new_path）删 history 条目并清理缩略图与缓存 NFO；未匹配返回 False。"""
    target = norm_path(path)
    vid = ""
    with _lock:
        for e in load_history().get("entries", []):
            p = e.get("new_path")
            if p and norm_path(p) == target:
                vid = e.get("id") or ""
                break
        if vid:
            remove_history_by_id(vid)
    if not vid:
        return False
    discovery.invalidate_thumbnail(vid)
    try:
        (NFO_DIR / f"{vid}.nfo").unlink(missing_ok=True)
    except OSError:
        pass
    return True


# ── Reconcile：history 与磁盘对账 ──


def reconcile_history() -> Dict[str, int]:
    """统计 history 中文件在磁盘上的实际状态。返回 {total, alive, missing}。"""
    h = load_history()
    entries = h.get("entries", [])
    total = len(entries)
    alive = 0
    for e in entries:
        np = e.get("new_path") or e.get("original_path") or ""
        if np and os.path.exists(np):
            alive += 1
    return {"total": total, "alive": alive, "missing": total - alive}


def prune_missing_history() -> Dict[str, int]:
    """清理 history 中磁盘上已不存在的记录 + 孤立缓存。返回 {removed, thumbs, nfos}。"""
    with _lock:
        h = load_history()
        entries = h.get("entries", [])
        keep: List[Dict[str, Any]] = []
        removed_entries: List[Dict[str, Any]] = []
        for e in entries:
            np = e.get("new_path") or e.get("original_path") or ""
            if np and os.path.exists(np):
                keep.append(e)
            else:
                removed_entries.append(e)
        h["entries"] = keep
        save_history(h)

        removed_thumbs = 0
        removed_nfos = 0
        for e in removed_entries:
            vid = e.get("id") or ""
            if vid:
                tp = THUMB_DIR / f"{vid}.jpg"
                if tp.exists():
                    try:
                        tp.unlink()
                        removed_thumbs += 1
                    except OSError:
                        pass
            if vid:
                nf = NFO_DIR / f"{vid}.nfo"
                if nf.exists():
                    try:
                        nf.unlink()
                        removed_nfos += 1
                    except OSError:
                        pass
        return {"removed": len(removed_entries), "thumbs": removed_thumbs, "nfos": removed_nfos}


# ── 清除全部缓存 ──


def _clear_dir(d: Path) -> int:
    """删除目录下所有文件，返回成功删除的数量。"""
    if not d.exists():
        return 0
    count = 0
    for f in d.iterdir():
        if f.is_file():
            try:
                f.unlink()
                count += 1
            except OSError:
                pass
    return count


def clear_workspace_cache(clear_history: bool = True,
                           clear_thumbs: bool = True,
                           clear_nfo: bool = True,
                           clear_manifest: bool = False,
                           clear_probe: bool = False,
                           clear_similar: bool = False) -> Dict[str, Any]:
    """清除工作区缓存。视频本体不受影响。"""
    cleared = {"history": 0, "thumbs": 0, "nfo": 0, "manifest": False,
               "probe": False, "similar": False}
    with _lock:
        if clear_history:
            save_history({"entries": []})
            cleared["history"] = 1
        if clear_thumbs:
            cleared["thumbs"] = _clear_dir(THUMB_DIR)
        if clear_nfo:
            cleared["nfo"] = _clear_dir(NFO_DIR)
        if clear_manifest:
            save_manifest({"roots": [], "adhoc_files": []})
            cleared["manifest"] = True
        if clear_probe:
            discovery.clear_probe_cache()
            clear_kf_probe_cache()
            cleared["probe"] = True
        if clear_similar:
            try:
                SIMILAR_CACHE_FILE.unlink(missing_ok=True)
            except OSError:
                pass
            cleared["similar"] = True
    return {"ok": True, "cleared": cleared}


# ── 缓存统计（仅在打开缓存清理页时调用）──


def _dir_stats(d: Path) -> Dict[str, int]:
    """单次遍历目录，返回 {count, size}。"""
    count = 0
    size = 0
    try:
        for f in d.iterdir():
            try:
                if f.is_file():
                    count += 1
                    size += f.stat().st_size
            except OSError:
                pass
    except OSError:
        pass
    return {"count": count, "size": size}


_json_count_memo: Dict[Tuple[str, float, int], int] = {}
_JSON_COUNT_LIMIT = 64 * 1024 * 1024


def _count_top_level_keys(text: str) -> int:
    """增量统计 JSON 顶层对象的键数，值解析后即丢弃。"""
    dec = json.JSONDecoder()
    n = len(text)

    def skip_ws(i: int) -> int:
        while i < n and text[i] in " \t\r\n":
            i += 1
        return i

    i = skip_ws(0)
    if i >= n or text[i] != "{":
        return 0
    i = skip_ws(i + 1)
    count = 0
    while i < n:
        c = text[i]
        if c == "}":
            return count
        if c == ",":
            i = skip_ws(i + 1)
            continue
        if c != '"':
            return 0
        try:
            _, i = dec.raw_decode(text, i)
            i = skip_ws(i)
            if i >= n or text[i] != ":":
                return 0
            _, i = dec.raw_decode(text, skip_ws(i + 1))
        except ValueError:
            return 0
        count += 1
        i = skip_ws(i)
    return 0


def _json_stats(p: Path) -> Dict[str, int]:
    """单 JSON 缓存统计；count 为 -1 表示文件过大未解析条数。"""
    try:
        st = p.stat()
    except OSError:
        return {"count": 0, "size": 0}
    size = st.st_size
    if size == 0:
        return {"count": 0, "size": 0}
    if size > _JSON_COUNT_LIMIT:
        return {"count": -1, "size": size}
    key = (str(p), st.st_mtime, size)
    cached = _json_count_memo.get(key)
    if cached is None:
        try:
            cached = _count_top_level_keys(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = 0
        if len(_json_count_memo) > 32:
            _json_count_memo.clear()
        _json_count_memo[key] = cached
    return {"count": cached, "size": size}


def _sum_stats(a: Dict[str, int], b: Dict[str, int]) -> Dict[str, int]:
    """合并两个缓存统计；count=-1（过大未解析）保持 -1。"""
    count = -1 if a["count"] < 0 or b["count"] < 0 else a["count"] + b["count"]
    return {"count": count, "size": a["size"] + b["size"]}


def workspace_stats() -> Dict[str, Any]:
    """缓存清理页统计：已处理/失效记录 + 四类缓存的条数与体积。"""
    rec = reconcile_history()
    return {
        "ok": True,
        "history_count": rec["total"],
        "missing_count": rec["missing"],
        "thumb": _dir_stats(THUMB_DIR),
        "nfo": _dir_stats(NFO_DIR),
        "probe": _sum_stats(_json_stats(PROBE_CACHE_FILE),
                            _json_stats(PROBE_KF_CACHE_FILE)),
        "similar": _json_stats(SIMILAR_CACHE_FILE),
    }
