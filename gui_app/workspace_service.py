"""业务逻辑：还原、对账、清理与统计。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import discovery
from .sqlite_util import CACHE_SCHEMA, WORKSPACE_SCHEMA, connect_db, remove_db_files
from .workspace_paths import CACHE_DB_FILE, THUMB_DIR, WORKSPACE_DB_FILE, thumb_path
from .workspace_store import (
    store_lock,
    get_history_by_id,
    load_history_paths,
    remove_history_by_id,
    remove_history_by_keys,
    clear_history as _clear_history,
    save_manifest,
    update_adhoc_path,
)
from batch_rename.utils import norm_path, os_error_text, path_exists, to_long_path
from batch_rename.video import clear_probe_cache as clear_kf_probe_cache


# ── 还原功能 ──


def restore_video(vid: str) -> Dict[str, Any]:
    """还原一个视频：把现名 rename 回原名 + 删除视频目录里已导出的 NFO。"""
    with store_lock:
        entry = get_history_by_id(vid)
        if not entry:
            return {"ok": False, "message": "未找到还原记录"}

        original_path = entry.get("original_path", "")
        new_path = entry.get("new_path", "")
        status = entry.get("status", "")

        if status not in ("ok", "skipped"):
            return {"ok": False, "message": f"该视频状态为 {status}，无法还原"}

        if not original_path or not new_path or original_path == new_path:
            remove_history_by_id(vid)
            return {"ok": True, "message": "文件名未变化，已从已处理中移除"}

        if not path_exists(new_path):
            return {"ok": False, "message": f"新文件已不存在: {new_path}"}

        if path_exists(original_path):
            return {"ok": False, "message": f"原文件名已存在，跳过避免覆盖: {original_path}"}

        try:
            os.replace(to_long_path(new_path), to_long_path(original_path))
        except OSError as e:
            return {"ok": False, "message": f"重命名失败: {os_error_text(e)}"}

        try:
            from batch_rename.naming import rename_companion_files
            rename_companion_files(
                Path(new_path), Path(original_path),
                suffixes=(".srt", ".zh.srt"),
            )
        except Exception:
            pass

        exported_nfo = Path(new_path).with_suffix(".nfo")
        if path_exists(exported_nfo):
            try:
                os.remove(to_long_path(str(exported_nfo)))
            except OSError:
                pass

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


def remove_history_for_paths(paths: Iterable[str]) -> int:
    """按现路径（含 skipped 的原路径）批量删 history 条目并清理缩略图。"""
    targets = {norm_path(p) for p in paths if p}
    if not targets:
        return 0
    keys: List[Tuple[str, str]] = []
    vids: List[str] = []
    with store_lock:
        for row_vid, status, orig_p, new_p in load_history_paths():
            matched = (bool(new_p) and norm_path(new_p) in targets) or (
                status == "skipped" and bool(orig_p) and norm_path(orig_p) in targets
            )
            if matched:
                keys.append((row_vid or "", orig_p or ""))
                if row_vid:
                    vids.append(row_vid)
        if keys:
            remove_history_by_keys(keys)
    for vid in vids:
        discovery.invalidate_thumbnail(vid)
    return len(keys)


def remove_history_for_path(path: str) -> bool:
    """按现路径（含 skipped 的原路径）删 history 条目并清理缩略图。"""
    return remove_history_for_paths([path]) > 0


# ── Reconcile：history 与磁盘对账 ──


def reconcile_history() -> Dict[str, int]:
    """统计 history 中文件在磁盘上的实际状态。"""
    if not WORKSPACE_DB_FILE.exists():
        return {"total": 0, "alive": 0, "missing": 0}
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        rows = conn.execute("SELECT new_path, original_path FROM history").fetchall()
    total = len(rows)
    alive = 0
    for r in rows:
        np = r["new_path"] or r["original_path"] or ""
        if np and path_exists(np):
            alive += 1
    return {"total": total, "alive": alive, "missing": total - alive}


def prune_missing_history() -> Dict[str, int]:
    """清理 history 中磁盘上已不存在的记录 + 孤立缩略图。"""
    with store_lock:
        if not WORKSPACE_DB_FILE.exists():
            return {"removed": 0, "thumbs": 0}
        with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
            rows = conn.execute("SELECT id, original_path, new_path FROM history").fetchall()
        missing: List[Tuple[str, str]] = []
        removed_vids: List[str] = []
        for r in rows:
            np = r["new_path"] or r["original_path"] or ""
            if not (np and path_exists(np)):
                missing.append((r["id"], r["original_path"]))
                if r["id"]:
                    removed_vids.append(r["id"])
        if missing:
            remove_history_by_keys(missing)

        removed_thumbs = 0
        for vid in removed_vids:
            if thumb_path(vid).exists():
                removed_thumbs += 1
            discovery.invalidate_thumbnail(vid)
        return {"removed": len(missing), "thumbs": removed_thumbs}


# ── 清除全部缓存 ──


def _clear_dir(d: Path) -> int:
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


def _compact_cache_db() -> None:
    if not CACHE_DB_FILE.exists():
        return
    empty = False
    with connect_db(CACHE_DB_FILE, CACHE_SCHEMA, cache=True) as conn:
        total = (
            conn.execute("SELECT COUNT(*) FROM probe_cache").fetchone()[0]
            + conn.execute("SELECT COUNT(*) FROM probe_kf_cache").fetchone()[0]
            + conn.execute("SELECT COUNT(*) FROM similar_cache").fetchone()[0]
        )
        empty = total == 0
        if not empty:
            conn.execute("VACUUM")
    if empty:
        remove_db_files(CACHE_DB_FILE)


def clear_workspace_cache(clear_history: bool = True,
                          clear_thumbs: bool = True,
                          clear_manifest: bool = False,
                          clear_probe: bool = False,
                          clear_similar: bool = False) -> Dict[str, Any]:
    """清除工作区缓存。视频本体不受影响。"""
    cleared = {"history": 0, "thumbs": 0, "manifest": False,
               "probe": False, "similar": False}
    with store_lock:
        if clear_history:
            _clear_history()
            cleared["history"] = 1
        if clear_thumbs:
            cleared["thumbs"] = _clear_dir(THUMB_DIR)
            discovery.clear_thumbnail_cache()
        if clear_manifest:
            save_manifest({"roots": [], "adhoc_files": []})
            cleared["manifest"] = True
        if clear_probe:
            discovery.clear_probe_cache()
            clear_kf_probe_cache()
            cleared["probe"] = True
        if clear_similar:
            if CACHE_DB_FILE.exists():
                with connect_db(CACHE_DB_FILE, CACHE_SCHEMA, cache=True) as conn:
                    conn.execute("DELETE FROM similar_cache")
            cleared["similar"] = True
        if clear_probe or clear_similar:
            _compact_cache_db()
    return {"ok": True, "cleared": cleared}


# ── 缓存统计 ──


def _dir_stats(d: Path) -> Dict[str, int]:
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


def _cache_stats() -> Tuple[Dict[str, int], Dict[str, int]]:
    zero = {"count": 0, "size": 0}
    if not CACHE_DB_FILE.exists():
        return dict(zero), dict(zero)
    with connect_db(CACHE_DB_FILE, CACHE_SCHEMA, cache=True) as conn:
        p1 = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(length(CAST(path_key AS BLOB)) + length(CAST(resolution AS BLOB)) "
            "+ length(CAST(codec AS BLOB)) + length(CAST(audio_codec AS BLOB)) + 24), 0) FROM probe_cache"
        ).fetchone()
        p2 = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(length(CAST(cache_key AS BLOB)) + length(CAST(fp AS BLOB)) "
            "+ length(CAST(meta_json AS BLOB)) + length(CAST(key_ts_json AS BLOB))), 0) FROM probe_kf_cache"
        ).fetchone()
        sim = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(length(CAST(path_key AS BLOB)) + length(CAST(mode AS BLOB)) "
            "+ length(CAST(windows_json AS BLOB)) + 16), 0) FROM similar_cache"
        ).fetchone()
    probe = {"count": p1[0] + p2[0], "size": p1[1] + p2[1]}
    similar = {"count": sim[0], "size": sim[1]}
    return probe, similar


def workspace_stats() -> Dict[str, Any]:
    """缓存清理页统计：已处理/失效记录 + 缓存条数与体积。"""
    rec = reconcile_history()
    probe, similar = _cache_stats()
    return {
        "ok": True,
        "history_count": rec["total"],
        "missing_count": rec["missing"],
        "thumb": _dir_stats(THUMB_DIR),
        "probe": probe,
        "similar": similar,
    }
