"""多源管理、去重/相似版本检测、格式修复与扫描。"""
from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .. import discovery
from .. import nfo_import
from .. import workspace_service
from ..constants import PROBE_POOL_WORKERS
from ..sqlite_util import CACHE_SCHEMA, connect_db
from ..workspace_paths import CACHE_DB_FILE, stable_id
from ..workspace_store import (
    add_adhoc_files,
    add_root,
    clear_sources,
    load_manifest,
    remove_adhoc,
    remove_root,
)
from batch_rename import dedup, format_fix
from batch_rename.utils import fmt_size, norm_path

_similar_lock = threading.Lock()
_similar_stop: Optional[threading.Event] = None   # 当前相似扫描的取消事件；None = 无扫描


class SourcesMixin:
    """多源管理相关 API。"""

    # ── 多源管理 ──

    def add_sources(self, paths: List[str]) -> Dict[str, Any]:
        """追加源（文件夹/文件），返回 manifest + 扫描结果。"""
        # 前端入参不做类型保证
        if not isinstance(paths, (list, tuple)):
            return {"error": "paths 必须是列表"}
        try:
            valid = []
            for p in paths:
                if not isinstance(p, str) or not p:
                    continue
                if Path(p).is_dir():
                    add_root(p)
                    valid.append(p)
                elif Path(p).is_file():
                    add_adhoc_files([p])
                    valid.append(p)
        except Exception as e:
            return {"error": f"添加源失败: {e}"}
        try:
            import_counts = nfo_import.import_from_sources(valid)
        except Exception as e:
            import sys
            sys.stderr.write(f"[sources] NFO 导入失败: {e}\n")
            import_counts = None
        result = self.scan()
        if import_counts is not None:
            result["nfo_import"] = import_counts
        return result

    def remove_source(self, path: str, is_adhoc: bool) -> Dict[str, Any]:
        """从 manifest 移除一个源。"""
        if is_adhoc:
            remove_adhoc(path)
        else:
            remove_root(path)
        return self.scan()

    def clear_sources(self) -> Dict[str, Any]:
        """清空全部源（manifest 的 roots + adhoc_files）并重新扫描。"""
        clear_sources()
        return self.scan()

    # ── 去重 ──

    def find_duplicates(self) -> Dict[str, Any]:
        """检测同内容重复分组（不移动）；已处理视频优先保留。"""
        done = discovery.processed_paths()
        groups = dedup.find_duplicates(discovery.processable_videos(), done)
        out: List[Dict[str, Any]] = []
        total_remove = 0
        for g in groups:
            keep_items = [{
                "path": k,
                "name": Path(k).name,
                "dir": str(Path(k).parent),
            } for k in g["keeps"]]
            remove_items = []
            for rp in g["remove"]:
                rp_path = Path(rp)
                remove_items.append({
                    "path": rp,
                    "name": rp_path.name,
                    "dir": str(rp_path.parent),
                })
            out.append({
                "keeps": keep_items,
                "remove": remove_items,
                "size": g["size"],
                "size_str": fmt_size(g["size"]),
            })
            total_remove += len(remove_items)
        return {"groups": out, "total_remove": total_remove}

    def find_similar_versions(self, mode: str = "fast") -> Dict[str, Any]:
        """二阶段去重：同内容不同版本检测（时长预筛 → 分段指纹 → 对齐聚组）。"""
        global _similar_stop
        from batch_rename import similarity as sim
        from batch_rename.utils import path_stat
        mode_cfg = sim.SCAN_MODES.get(mode) or sim.FAST
        if not _similar_lock.acquire(blocking=False):
            return {"busy": True, "error": "已有相似扫描正在进行"}
        stop = threading.Event()
        _similar_stop = stop
        try:
            paths = discovery.processable_videos()
            done = discovery.processed_paths()
            with ThreadPoolExecutor(PROBE_POOL_WORKERS) as ex:
                infos = list(ex.map(discovery.probe_video, paths))
            discovery.prune_probe_cache(paths)
            metas = {p: i for p, i in zip(paths, infos) if i and i.get("duration")}
            order = sorted(metas, key=lambda p: metas[p]["duration"])
            aspect = {p: sim.aspect_ratio(metas[p].get("resolution", "")) for p in order}
            pairs = self._similar_pairs(order, metas, aspect, mode_cfg)
            if not pairs:
                return {"groups": []}

            cand = sorted({p for pr in pairs for p in pr})
            cand_keys = [norm_path(p) for p in cand]
            fp_cache: Dict[str, Dict] = {}
            if CACHE_DB_FILE.exists() and cand_keys:
                with connect_db(CACHE_DB_FILE, CACHE_SCHEMA, cache=True) as conn:
                    ph = ",".join("?" for _ in cand_keys)
                    for row in conn.execute(
                        f"SELECT path_key, mode, mtime, size, windows_json "
                        f"FROM similar_cache WHERE path_key IN ({ph})",
                        cand_keys,
                    ):
                        try:
                            windows = json.loads(row["windows_json"])
                        except ValueError:
                            continue
                        fp_cache[row["path_key"]] = {
                            "mode": row["mode"],
                            "mtime": row["mtime"],
                            "size": row["size"],
                            "windows": windows,
                        }
            new_fps: Dict[str, Dict] = {}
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
                ent_ok = bool(ent) and ent.get("mode") == mode \
                    and ent.get("mtime") == mtime and ent.get("size") == size
                have = dict(session.get(key, {}))
                if ent_ok:
                    for k, v in ent.get("windows", {}).items():
                        have.setdefault(int(k), [tuple(f) for f in v])
                need = [0] if metas[p]["duration"] <= mode_cfg.short_sec else list(idxs)
                miss = [i for i in need if not have.get(i)]
                if miss:
                    frames = sim.fingerprint_windows(
                        p, metas[p]["duration"], miss, stop, mode=mode_cfg)
                    session.setdefault(key, {}).update(frames)
                    have.update(frames)
                    if stat_ok:
                        new_fps[key] = {
                            "mode": mode, "mtime": mtime, "size": size,
                            "windows": {str(i): [list(f) for f in fl]
                                        for i, fl in have.items()},
                        }
                return {i: have.get(i, []) for i in need}

            single = {p for p in cand
                      if metas[p]["duration"] <= mode_cfg.short_sec}
            fps1, accepted, surv = self._similar_phase1(
                cand, pairs, single, get_fp, metas, mode_cfg)
            fpsf, accepted2, full_edges = self._similar_phase2(
                surv, pairs, get_fp, metas, mode_cfg)
            accepted += accepted2
            cache_keys = {norm_path(p) for p in paths}
            if CACHE_DB_FILE.exists() or new_fps:
                with connect_db(CACHE_DB_FILE, CACHE_SCHEMA, cache=True) as conn:
                    if cache_keys:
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
            if not accepted:
                return {"groups": []}
            return {"groups": self._similar_finalize(
                metas, cand, accepted, fps1, fpsf, mode_cfg, full_edges, done)}
        finally:
            _similar_stop = None
            _similar_lock.release()

    def stop_similar_scan(self) -> Dict[str, Any]:
        """请求中止进行中的相似扫描（不取锁，扫描中被调用才能生效）。"""
        ev = _similar_stop
        if ev is not None:
            ev.set()
            return {"ok": True, "stopped": True}
        return {"ok": True, "stopped": False}

    @staticmethod
    def _similar_pairs(order: List[str], metas: Dict[str, Dict],
                       aspect: Dict[str, float], mode_cfg) -> List[Tuple[str, str]]:
        """预筛出待比对对：时长差在容差内且宽高比接近。"""
        from batch_rename import similarity as sim
        pairs = []
        for i in range(len(order)):
            # 容差按对内较短时长取，break 剪枝成立
            tol = mode_cfg.dur_tol_for(metas[order[i]]["duration"])
            for j in range(i + 1, len(order)):
                if metas[order[j]]["duration"] - metas[order[i]]["duration"] > tol:
                    break
                if abs(aspect[order[i]] - aspect[order[j]]) > sim.ASPECT_TOL:
                    continue
                pairs.append((order[i], order[j]))
        return pairs

    @staticmethod
    def _similar_phase1(cand: List[str], pairs, single, get_fp, metas, mode_cfg):
        """阶段 1：并行抽中间窗粗判，返回 (fps1, accepted, surv)。"""
        from batch_rename import similarity as sim

        def seg1(fd):
            return fd.get(sim.PHASE1_WINDOW) or fd.get(0) or []

        with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as ex:
            fps1 = dict(zip(cand, ex.map(
                lambda p: get_fp(p, [sim.PHASE1_WINDOW]), cand)))
        accepted: List[Tuple[str, str, Any]] = []
        surv = set()
        for a, b in pairs:
            da, db = metas[a]["duration"], metas[b]["duration"]
            fa, fb = seg1(fps1[a]), seg1(fps1[b])
            if not fa or not fb:
                continue
            # 帧级预筛：最小汉明距离超阈值直接剔除
            if sim.pre_dist(fa, fb) > sim.PRE_FILTER_DIST:
                continue
            r = sim.align([fa], [fb], db - da, da, db, quick=True, mode=mode_cfg)
            if not r:
                continue
            if a in single or b in single:
                accepted.append((a, b, r))
                continue
            surv.add(a)
            surv.add(b)
        return fps1, accepted, surv

    @staticmethod
    def _similar_phase2(surv, pairs, get_fp, metas, mode_cfg):
        """阶段 2：存活者并行补全窗细对齐；full_edges 供终验复用对齐结果。"""
        from batch_rename import similarity as sim
        fpsf: Dict[str, Dict[int, List]] = {}
        accepted: List[Tuple[str, str, Any]] = []
        full_edges: Dict[frozenset, Any] = {}
        if surv:
            with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as ex:
                fpsf = dict(zip(sorted(surv), ex.map(
                    lambda p: get_fp(p, mode_cfg.windows), sorted(surv))))
            for a, b in pairs:
                if a not in surv or b not in surv:
                    continue
                da, db = metas[a]["duration"], metas[b]["duration"]
                fa, fb = fpsf[a], fpsf[b]
                r2 = sim.align([fa[i] for i in sorted(fa) if fa[i]],
                               [fb[i] for i in sorted(fb) if fb[i]], db - da, da, db,
                               mode=mode_cfg)
                if r2:
                    accepted.append((a, b, r2))
                    full_edges[frozenset((a, b))] = r2
        return fpsf, accepted, full_edges

    @staticmethod
    def _member_aligns(m: str, keeps: List[str], all_fp: Dict[str, Optional[Dict]],
                       full_edges: Dict[frozenset, Any], metas: Dict[str, Dict],
                       mode_cfg) -> bool:
        """成员 m 与任一保留项实际对齐即视为组内有效（accepted 边直接复用结果）。"""
        from batch_rename import similarity as sim
        fm = {i: v for i, v in (all_fp.get(m) or {}).items() if v}
        if not fm:
            return False
        for k in keeps:
            if k == m:
                continue
            r = full_edges.get(frozenset((m, k)))
            if r is None:
                fk = {i: v for i, v in (all_fp.get(k) or {}).items() if v}
                if not fk:
                    continue
                r = sim.align([fm[i] for i in sorted(fm)],
                              [fk[i] for i in sorted(fk)],
                              metas[k]["duration"] - metas[m]["duration"],
                              metas[m]["duration"], metas[k]["duration"],
                              mode=mode_cfg)
            if r:
                return True
        return False

    @staticmethod
    def _similar_finalize(metas, cand, accepted, fps1, fpsf, mode_cfg,
                          full_edges, preferred=None) -> List[Dict[str, Any]]:
        """聚组后逐成员终验（防桥接链误并）；被剔除成员用保留边重聚后输出子组。"""
        from batch_rename import similarity as sim
        pref = preferred or set()
        all_fp = {p: fpsf.get(p) or fps1.get(p) for p in cand
                  if fpsf.get(p) or fps1.get(p)}

        def emit(paths: List[str], keeps: List[str], extras: Dict[str, float]) -> None:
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
            groups.append({"items": items, "keeps": keeps, "extras": extras})

        groups = []
        for g in sim.cluster_groups(metas, accepted, pref):
            members = g["paths"]
            keeps = g["keeps"]
            ok_set = set(keeps)
            for m in members:
                if m in ok_set:
                    continue
                if SourcesMixin._member_aligns(m, keeps, all_fp, full_edges,
                                               metas, mode_cfg):
                    ok_set.add(m)
            if len(ok_set) < len(members):
                sub_edges = [(a, b, r2) for a, b, r2 in accepted
                             if a in ok_set and b in ok_set]
                sub_groups = sim.cluster_groups(metas, sub_edges, pref)
                if sub_groups:
                    covered = set()
                    for g2 in sub_groups:
                        covered.update(g2["paths"])
                        emit(g2["paths"], g2["keeps"], g2["extras"])
                    for k in keeps:
                        if k not in covered:
                            emit([k], [k], {k: 0.0})
                    continue
            emit(g["paths"], keeps, g["extras"])
        return groups

    def confirm_dedup(self, remove_paths: List[str]) -> Dict[str, Any]:
        """移入 _duplicates/ 并同步清理已处理视频的 history 与缩略图。"""
        if not isinstance(remove_paths, (list, tuple)) or not remove_paths:
            return {"error": "没有需要移除的文件"}
        moved, errors = dedup.move_to_duplicates(list(remove_paths))
        hist_removed = 0
        for p in moved:
            try:
                if workspace_service.remove_history_for_path(p):
                    hist_removed += 1
            except Exception as e:
                import sys
                sys.stderr.write(f"[sources] 清理 history 失败 ({p}): {e}\n")
        result = self.scan()
        result["dedup_moved"] = len(moved)
        result["dedup_failed"] = len(errors)
        result["dedup_history_removed"] = hist_removed
        return result

    # ── 格式修复 ──

    def scan_fixable(self) -> Dict[str, Any]:
        m = load_manifest()
        roots = [r for r in m.get("roots", []) if os.path.isdir(r)]
        format_fix.reset_cancel()
        try:
            extensionless = format_fix.scan_extensionless(roots)
        except Exception as e:
            return {"error": f"扫描失败: {e}"}
        items: List[Dict[str, Any]] = []
        for e in extensionless:
            # 检出弱索引封装 → 直接转换
            items.append({**e, "size_str": fmt_size(e.get("size", 0)),
                          "convert": bool(e.get("ok")) and e.get("ext") in format_fix.CONVERT_EXTS})
        for e in discovery.scan_all().get("stream", []):
            items.append({"path": e["path"], "name": e["name"], "dir": e["dir"],
                          "size": e.get("size", 0),
                          "size_str": fmt_size(e.get("size", 0)),
                          "ok": True, "convert": True})
        return {"roots": len(roots), "items": items}

    def apply_renames(self, paths: List[str]) -> Dict[str, Any]:
        if not isinstance(paths, (list, tuple)) or not paths:
            return {"error": "没有需要补全后缀的文件"}
        renamed: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []
        for p in paths:
            if not isinstance(p, str) or not p:
                continue
            name = Path(p).name
            r = format_fix.detect_video(p)
            if not r.get("ok"):
                skipped.append({"path": p, "name": name,
                                "reason": r.get("reason", "无法识别")})
                continue
            dest, err = format_fix.add_extension(p, r["ext"])
            if dest is None:
                skipped.append({"path": p, "name": name, "reason": err})
                continue
            renamed.append({"from": p, "to": dest, "ext": r["ext"],
                            "size_str": fmt_size(r.get("size", 0))})
        result = self.scan()
        result["fix_renamed"] = renamed
        result["fix_skipped"] = skipped
        return result

    def convert_ts(self, path: str) -> Dict[str, Any]:
        if not isinstance(path, str) or not path:
            return {"ok": False, "reason": "参数错误"}
        done = discovery.processed_paths()
        if os.path.normcase(os.path.normpath(path)) in done:
            return {"ok": False, "skipped": True, "reason": "已处理，跳过"}
        return format_fix.convert_container(path)

    def cancel_format_fix(self) -> Dict[str, Any]:
        format_fix.request_cancel()
        return {"ok": True}

    # ── 扫描 ──

    def scan(self) -> Dict[str, Any]:
        """全量扫描。"""
        return discovery.scan_all()
