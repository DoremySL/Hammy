"""多源管理、去重/相似版本检测、格式修复与扫描（薄适配层）。"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List

from .. import discovery, nfo_import, similar_service, workspace_service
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

_fix_stop = threading.Event()


class SourcesMixin:
    """多源管理相关 API。"""

    def add_sources(self, paths: List[str]) -> Dict[str, Any]:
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
            sys.stderr.write(f"[sources] NFO 导入失败: {e}\n")
            import_counts = None
        result = self.scan()
        if import_counts is not None:
            result["nfo_import"] = import_counts
        return result

    def remove_source(self, path: str, is_adhoc: bool) -> Dict[str, Any]:
        if is_adhoc:
            remove_adhoc(path)
        else:
            remove_root(path)
        return self.scan()

    def clear_sources(self) -> Dict[str, Any]:
        clear_sources()
        return self.scan()

    def find_duplicates(self) -> Dict[str, Any]:
        done = discovery.processed_paths()
        groups = dedup.find_duplicates(discovery.collect_all(), done)
        out: List[Dict[str, Any]] = []
        total_remove = 0
        for g in groups:
            keep_items = [{"path": k, "name": Path(k).name, "dir": str(Path(k).parent)}
                          for k in g["keeps"]]
            remove_items = [{"path": rp, "name": Path(rp).name, "dir": str(Path(rp).parent)}
                            for rp in g["remove"]]
            out.append({
                "keeps": keep_items,
                "remove": remove_items,
                "size": g["size"],
                "size_str": fmt_size(g["size"]),
            })
            total_remove += len(remove_items)
        return {"groups": out, "total_remove": total_remove}

    def find_similar_versions(self, mode: str = "fast") -> Dict[str, Any]:
        return similar_service.find_similar_versions(mode)

    def stop_similar_scan(self) -> Dict[str, Any]:
        return similar_service.stop_similar_scan()

    def confirm_dedup(self, remove_paths: List[str]) -> Dict[str, Any]:
        if not isinstance(remove_paths, (list, tuple)) or not remove_paths:
            return {"error": "没有需要移除的文件"}
        moved, errors = dedup.move_to_duplicates(list(remove_paths))
        hist_removed = 0
        for p in moved:
            try:
                if workspace_service.remove_history_for_path(p):
                    hist_removed += 1
            except Exception as e:
                sys.stderr.write(f"[sources] 清理 history 失败 ({p}): {e}\n")
        result = self.scan()
        result["dedup_moved"] = len(moved)
        result["dedup_failed"] = len(errors)
        result["dedup_history_removed"] = hist_removed
        return result

    def scan_fixable(self) -> Dict[str, Any]:
        m = load_manifest()
        roots = [r for r in m.get("roots", []) if os.path.isdir(r)]
        _fix_stop.clear()
        try:
            extensionless = format_fix.scan_extensionless(roots, stop_event=_fix_stop)
        except Exception as e:
            return {"error": f"扫描失败: {e}"}
        items: List[Dict[str, Any]] = []
        for e in extensionless:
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
            r = format_fix.detect_video(p, stop_event=_fix_stop)
            if not r.get("ok"):
                skipped.append({"path": p, "name": name, "reason": r.get("reason", "无法识别")})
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
        if norm_path(path) in done:
            return {"ok": False, "skipped": True, "reason": "已处理，跳过"}
        return format_fix.convert_container(path, stop_event=_fix_stop)

    def cancel_format_fix(self) -> Dict[str, Any]:
        _fix_stop.set()
        return {"ok": True}

    def scan(self) -> Dict[str, Any]:
        return discovery.scan_all()
