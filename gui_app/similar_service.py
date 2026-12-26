"""相似版本检测服务：时长预筛 → 分段指纹缓存 → 两阶段对齐聚组与终验。"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import discovery
from .constants import PROBE_POOL_WORKERS
from .js_push import js_pusher
from .sqlite_util import CACHE_SCHEMA, connect_db
from .workspace_paths import CACHE_DB_FILE, stable_id
from batch_rename import similarity as sim
from batch_rename.utils import fmt_size, norm_path, path_stat

_similar_state_lock = threading.Lock()
_similar_lock = threading.Lock()
_similar_stop: Optional[threading.Event] = None
_LOCK_WAIT_TIMEOUT = 10.0


def stop_similar_scan() -> Dict[str, Any]:
    """请求中止进行中的相似扫描。"""
    with _similar_state_lock:
        ev = _similar_stop
    if ev is not None:
        ev.set()
        return {"ok": True, "stopped": True}
    return {"ok": True, "stopped": False}


def _similar_pairs(order: List[str], metas: Dict[str, Dict],
                   aspect: Dict[str, float], mode_cfg) -> List[Tuple[str, str]]:
    """预筛出待比对对：时长差在容差内，按模式决定是否校验宽高比。"""
    pairs = []
    for i in range(len(order)):
        tol = mode_cfg.dur_tol_for(metas[order[i]]["duration"])
        for j in range(i + 1, len(order)):
            if metas[order[j]]["duration"] - metas[order[i]]["duration"] > tol:
                break
            if mode_cfg.check_aspect and abs(aspect[order[i]] - aspect[order[j]]) > sim.ASPECT_TOL:
                continue
            pairs.append((order[i], order[j]))
    return pairs


def _similar_phase1(cand: List[str], pairs, get_fp, metas, mode_cfg,
                    stop_event: Optional[threading.Event] = None,
                    on_progress=None):
    """阶段 1：并行抽粗筛窗/点，返回 (fps1, surv)。"""
    fps1: Dict[str, Dict[int, List]] = {}
    total = len(cand)
    if on_progress is not None:
        on_progress("phase1", 0, total, force=True)
    with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as ex:
        futs = {ex.submit(get_fp, p, mode_cfg.phase1_windows): p for p in cand}
        for done_cnt, fut in enumerate(as_completed(futs), 1):
            if stop_event is not None and stop_event.is_set():
                for f in futs:
                    f.cancel()
                return fps1, set()
            fps1[futs[fut]] = fut.result()
            if on_progress is not None:
                on_progress("phase1", done_cnt, total)
    surv = set()
    for a, b in pairs:
        da, db = metas[a]["duration"], metas[b]["duration"]
        if sim.match_pair(fps1[a], fps1[b], da, db, mode=mode_cfg, quick=True):
            surv.add(a)
            surv.add(b)
    return fps1, surv


def _similar_phase2(surv, pairs, get_fp, metas, mode_cfg,
                    stop_event: Optional[threading.Event] = None,
                    on_progress=None):
    """阶段 2：存活者并行补全窗/点细比对。"""
    fpsf: Dict[str, Dict[int, List]] = {}
    accepted: List[Tuple[str, str, Any]] = []
    full_edges: Dict[frozenset, Any] = {}
    if surv:
        targets = sorted(surv)
        total = len(targets)
        if on_progress is not None:
            on_progress("phase2", 0, total, force=True)
        with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as ex:
            futs = {ex.submit(get_fp, p, mode_cfg.windows): p for p in targets}
            for done_cnt, fut in enumerate(as_completed(futs), 1):
                if stop_event is not None and stop_event.is_set():
                    for f in futs:
                        f.cancel()
                    return fpsf, accepted, full_edges
                fpsf[futs[fut]] = fut.result()
                if on_progress is not None:
                    on_progress("phase2", done_cnt, total)
        for a, b in pairs:
            if a not in surv or b not in surv:
                continue
            da, db = metas[a]["duration"], metas[b]["duration"]
            r2 = sim.match_pair(fpsf[a], fpsf[b], da, db, mode=mode_cfg, quick=False)
            if r2:
                accepted.append((a, b, r2))
                full_edges[frozenset((a, b))] = r2
    return fpsf, accepted, full_edges


def _member_aligns(m: str, keeps: List[str], all_fp: Dict[str, Optional[Dict]],
                   full_edges: Dict[frozenset, Any], metas: Dict[str, Dict],
                   mode_cfg) -> bool:
    """成员 m 与任一保留项实际对齐即视为组内有效。"""
    fm = all_fp.get(m) or {}
    if not any(fm.values()):
        return False
    for k in keeps:
        if k == m:
            continue
        r = full_edges.get(frozenset((m, k)))
        if r is None:
            fk = all_fp.get(k) or {}
            if not any(fk.values()):
                continue
            r = sim.match_pair(fm, fk, metas[m]["duration"], metas[k]["duration"],
                               mode=mode_cfg, quick=False)
        if r:
            return True
    return False


def _similar_finalize(metas, cand, accepted, fps1, fpsf, mode_cfg,
                      full_edges, preferred=None) -> List[Dict[str, Any]]:
    """聚组后逐成员终验；被剔除成员用保留边重聚，仅输出 ≥2 个成员的组。"""
    pref = preferred or set()
    all_fp = {p: fpsf.get(p) or fps1.get(p) for p in cand
              if fpsf.get(p) or fps1.get(p)}

    def emit(paths: List[str], keeps: List[str]) -> None:
        if len(paths) < 2:
            return
        items = []
        for p in paths:
            m = metas[p]
            pp = Path(p)
            items.append({
                "id": stable_id(p), "path": p, "name": pp.name, "dir": str(pp.parent),
                "size": m.get("size", 0), "size_str": fmt_size(m.get("size", 0)),
                "resolution": m.get("resolution", ""), "codec": m.get("codec", ""),
                "duration": m.get("duration", 0),
                "audio_codec": m.get("audio_codec", ""), "has_audio": m.get("has_audio", False),
            })
        groups.append({"items": items, "keeps": keeps})

    groups = []
    for g in sim.cluster_groups(metas, accepted, pref):
        members = g["paths"]
        keeps = g["keeps"]
        ok_set = set(keeps)
        for m in members:
            if m in ok_set:
                continue
            if _member_aligns(m, keeps, all_fp, full_edges, metas, mode_cfg):
                ok_set.add(m)
        if len(ok_set) < len(members):
            sub_edges = [(a, b, r2) for a, b, r2 in accepted
                         if a in ok_set and b in ok_set]
            for g2 in sim.cluster_groups(metas, sub_edges, pref):
                emit(g2["paths"], g2["keeps"])
            continue
        emit(g["paths"], keeps)
    return groups


def find_similar_versions(mode: str = "fast") -> Dict[str, Any]:
    """二阶段去重：同内容不同版本检测。"""
    global _similar_stop
    mode_cfg = sim.SCAN_MODES.get(mode) or sim.FAST
    stop = threading.Event()
    deadline = time.monotonic() + _LOCK_WAIT_TIMEOUT
    while True:
        with _similar_state_lock:
            if _similar_lock.acquire(blocking=False):
                _similar_stop = stop
                break
            cur_stop = _similar_stop
        if cur_stop is None or not cur_stop.is_set():
            return {"busy": True, "error": "已有相似扫描正在进行"}
        if time.monotonic() >= deadline:
            return {"busy": True, "error": "上一次扫描仍在收尾中，请稍候"}
        time.sleep(0.05)

    last_push = 0.0
    push_lock = threading.Lock()

    def emit_progress(stage: str, cur: int = 0, total: int = 0, force: bool = False) -> None:
        nonlocal last_push
        if stop.is_set():
            return
        now = time.monotonic()
        with push_lock:
            if not force and cur < total and now - last_push < 0.08:
                return
            last_push = now
        js_pusher.push("similarScanProgress", {"stage": stage, "cur": cur, "total": total})

    cache_keys = set()
    new_fps: Dict[str, Dict] = {}
    try:
        paths = discovery.collect_all()
        cache_keys = {norm_path(p) for p in paths}
        done = discovery.processed_paths()
        probe_map: Dict[str, Any] = {}
        total_paths = len(paths)
        if total_paths:
            emit_progress("probe", 0, total_paths, force=True)
        with ThreadPoolExecutor(PROBE_POOL_WORKERS) as ex:
            futs = {ex.submit(discovery.probe_video, p, stop): p for p in paths}
            for done_cnt, fut in enumerate(as_completed(futs), 1):
                if stop.is_set():
                    for f in futs:
                        f.cancel()
                    return {"groups": []}
                probe_map[futs[fut]] = fut.result()
                emit_progress("probe", done_cnt, total_paths)
        if stop.is_set():
            return {"groups": []}
        discovery.prune_probe_cache(paths)
        metas = {p: probe_map[p] for p in paths if probe_map.get(p) and probe_map[p].get("duration")}
        order = sorted(metas, key=lambda p: metas[p]["duration"])
        aspect = {p: sim.aspect_ratio(metas[p].get("resolution", "")) for p in order}
        pairs = _similar_pairs(order, metas, aspect, mode_cfg)
        if not pairs:
            return {"groups": []}

        cand = sorted({p for pr in pairs for p in pr})
        cand_keys = [norm_path(p) for p in cand]
        fp_cache: Dict[str, Dict] = {}
        if CACHE_DB_FILE.exists() and cand_keys:
            with connect_db(CACHE_DB_FILE, CACHE_SCHEMA, cache=True) as conn:
                ph = ",".join("?" for _ in cand_keys)
                for row in conn.execute(
                    f"SELECT path_key, mtime, size, windows_json "
                    f"FROM similar_cache WHERE mode = ? AND path_key IN ({ph})",
                    [mode, *cand_keys],
                ):
                    try:
                        windows = json.loads(row["windows_json"])
                    except ValueError:
                        continue
                    fp_cache[row["path_key"]] = {
                        "mtime": row["mtime"], "size": row["size"], "windows": windows,
                    }
        fp_lock = threading.Lock()
        session: Dict[str, Dict[int, List]] = {}

        def get_fp(p: str, idxs) -> Dict[int, List]:
            key = norm_path(p)
            try:
                st = path_stat(p)
                mtime, size = int(st.st_mtime), st.st_size
                stat_ok = True
            except OSError:
                mtime, size = 0, 0
                stat_ok = False
            ent = fp_cache.get(key) if stat_ok else None
            ent_ok = (bool(ent) and ent.get("mtime") == mtime and ent.get("size") == size)
            with fp_lock:
                have = dict(session.get(key, {}))
            if ent_ok:
                for k, v in ent.get("windows", {}).items():
                    have.setdefault(int(k), [tuple(f) for f in v])
            need = list(idxs)
            miss = [i for i in need if i not in have]
            if miss and not stop.is_set():
                frames = sim.fingerprint_windows(
                    p, metas[p]["duration"], miss, stop, mode=mode_cfg)
                with fp_lock:
                    session.setdefault(key, {}).update(frames)
                    have.update(frames)
                    if stat_ok and not stop.is_set():
                        new_fps[key] = {
                            "mode": mode, "mtime": mtime, "size": size,
                            "windows": {str(i): [list(f) for f in fl]
                                        for i, fl in have.items()},
                        }
            return {i: have.get(i, []) for i in need}

        fps1, surv = _similar_phase1(
            cand, pairs, get_fp, metas, mode_cfg,
            stop_event=stop, on_progress=emit_progress)
        if stop.is_set():
            return {"groups": []}
        fpsf, accepted, full_edges = _similar_phase2(
            surv, pairs, get_fp, metas, mode_cfg,
            stop_event=stop, on_progress=emit_progress)
        if stop.is_set():
            return {"groups": []}
        if not accepted:
            return {"groups": []}
        emit_progress("finalize", force=True)
        return {"groups": _similar_finalize(
            metas, cand, accepted, fps1, fpsf, mode_cfg, full_edges, done)}
    finally:
        if new_fps or (not stop.is_set() and CACHE_DB_FILE.exists() and cache_keys):
            with connect_db(CACHE_DB_FILE, CACHE_SCHEMA, cache=True) as conn:
                if not stop.is_set() and cache_keys:
                    stale = [(r[0],) for r in conn.execute("SELECT path_key FROM similar_cache")
                             if r[0] not in cache_keys]
                    if stale:
                        conn.executemany("DELETE FROM similar_cache WHERE path_key = ?", stale)
                if new_fps:
                    conn.executemany(
                        "INSERT OR REPLACE INTO similar_cache "
                        "(path_key, mode, mtime, size, windows_json) VALUES (?, ?, ?, ?, ?)",
                        [(k, v["mode"], v["mtime"], v["size"],
                          json.dumps(v["windows"], ensure_ascii=False))
                         for k, v in new_fps.items()],
                    )
        with _similar_state_lock:
            _similar_stop = None
            _similar_lock.release()
