"""JSON 原子读写、Manifest CRUD 与 History SQLite 存储。"""
from __future__ import annotations

import json
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from batch_rename.nfo import remove_nfo_tag
from batch_rename.utils import norm_path
from .sqlite_util import WORKSPACE_SCHEMA, connect_db
from .workspace_paths import (
    MANIFEST_FILE,
    THUMB_DIR,
    WORKSPACE_DB_FILE,
    WORKSPACE_DIR,
)

_lock = threading.RLock()

# mutator 返回此哨兵 → 跳过写入
NO_WRITE = object()


def _backup_corrupt_json(path: Path) -> None:
    """JSON 解析失败时把原文件备份为 <name>.json.bak 再回退默认。"""
    try:
        if path.exists() and path.stat().st_size > 0:
            shutil.copy2(str(path), str(path) + ".bak")
            sys.stderr.write(
                f"[workspace_store] {path.name} 内容损坏，已备份为 {path.name}.bak 并回退默认值\n")
    except OSError:
        pass


# ── 初始化 ──


def ensure_workspace() -> None:
    """首次运行时创建 _workspace 目录结构与数据库表。"""
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    if not MANIFEST_FILE.exists():
        write_json(MANIFEST_FILE, {"roots": [], "adhoc_files": []})
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA):
        pass


# ── JSON 读写（配置/清单使用） ──


def read_json(path: Path, default: Any) -> Any:
    """读 JSON；缺失/损坏/不可读返回 default。"""
    try:
        if not path.exists():
            return default
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        _backup_corrupt_json(path)
        return default
    except OSError:
        return default


_json_read_cache: Dict[str, Tuple[Any, Any]] = {}


def read_json_cached(path: Path) -> Dict[str, Any]:
    """mtime 缓存版读 JSON（dict 专用）；update_json 写后主动失效。"""
    key = str(path)
    try:
        st = path.stat()
        sig = (st.st_mtime_ns, st.st_size)
    except OSError:
        sig = None
    hit = _json_read_cache.get(key)
    if hit is not None and hit[0] == sig:
        return dict(hit[1])
    data = read_json(path, {})
    data = data if isinstance(data, dict) else {}
    _json_read_cache[key] = (sig, data)
    return dict(data)


def write_json(path: Path, data: Any) -> None:
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        _json_read_cache.pop(str(path), None)


def update_json(path: Path, mutator: Callable[[Any], Any],
                default_factory: Optional[Callable[[], Any]] = None) -> Any:
    """原子读-改-写（进程内由 RLock 串行化）。"""
    with _lock:
        try:
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    current = json.load(f)
                if not isinstance(current, dict):
                    _backup_corrupt_json(path)
                    current = default_factory() if default_factory else None
            else:
                current = default_factory() if default_factory else None
        except json.JSONDecodeError:
            _backup_corrupt_json(path)
            current = default_factory() if default_factory else None
        except OSError:
            current = default_factory() if default_factory else None
        result = mutator(current)
        if result is NO_WRITE:
            return current
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        _json_read_cache.pop(str(path), None)
        return result


# ── Manifest：用户添加的源 ──


def _default_manifest() -> Dict[str, Any]:
    return {"roots": [], "adhoc_files": []}


def load_manifest() -> Dict[str, Any]:
    return read_json(MANIFEST_FILE, _default_manifest())


def save_manifest(data: Dict[str, Any]) -> None:
    write_json(MANIFEST_FILE, data)


def _update_manifest(mutator: Callable[[Dict[str, Any]], Any]) -> Any:
    def _wrapped(current):
        if not isinstance(current, dict):
            current = _default_manifest()
        return mutator(current)
    return update_json(MANIFEST_FILE, _wrapped, default_factory=_default_manifest)


def add_root(path: str) -> Dict[str, Any]:
    """追加一个根（文件夹或文件）。"""
    norm = norm_path(path)

    def _mutate(m):
        if norm not in {norm_path(r) for r in m["roots"]}:
            m["roots"].append(path)
        return m

    return _update_manifest(_mutate)


def add_adhoc_files(paths: List[str]) -> Dict[str, Any]:
    """追加零散文件。"""
    def _mutate(m):
        existing = {norm_path(p) for p in m["adhoc_files"]}
        for p in paths:
            n = norm_path(p)
            if n not in existing:
                m["adhoc_files"].append(p)
                existing.add(n)
        return m

    return _update_manifest(_mutate)


def _remove_from_list(lst: list, path: str) -> list:
    target = norm_path(path)
    return [r for r in lst if norm_path(r) != target]


def remove_root(path: str) -> Dict[str, Any]:
    def _mutate(m):
        m["roots"] = _remove_from_list(m["roots"], path)
        return m

    return _update_manifest(_mutate)


def remove_adhoc(path: str) -> Dict[str, Any]:
    def _mutate(m):
        m["adhoc_files"] = _remove_from_list(m["adhoc_files"], path)
        return m

    return _update_manifest(_mutate)


def update_adhoc_path(old_path: str, new_path: str) -> bool:
    """把 manifest 中 adhoc_files 的 old_path 替换为 new_path。"""
    target = norm_path(old_path)
    changed = {"v": False}

    def _mutate(m):
        new_list = []
        for p in m["adhoc_files"]:
            if norm_path(p) == target:
                new_list.append(new_path)
                changed["v"] = True
            else:
                new_list.append(p)
        if not changed["v"]:
            return NO_WRITE
        seen = set()
        deduped = []
        for p in new_list:
            n = norm_path(p)
            if n not in seen:
                seen.add(n)
                deduped.append(p)
        m["adhoc_files"] = deduped
        return m

    _update_manifest(_mutate)
    return changed["v"]


def clear_sources() -> Dict[str, Any]:
    save_manifest({"roots": [], "adhoc_files": []})
    return load_manifest()


# ── History：每个视频的改名记录 + 标签（SQLite） ──


def _row_to_entry(row: Any, tags: List[str]) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "id": row["id"],
        "original_path": row["original_path"],
        "new_path": row["new_path"],
        "original_name": row["original_name"],
        "new_name": row["new_name"],
        "status": row["status"],
        "title": row["title"],
        "plot": row["plot"],
        "tags": tags,
        "info": {
            "duration": row["duration"],
            "size": row["size"],
            "resolution": row["resolution"],
            "codec": row["codec"],
        },
        "processed_at": row["processed_at"],
    }
    if row["thumb_time"]:
        entry["thumb_time"] = row["thumb_time"]
    return entry


def _upsert_entry_conn(conn, entry: Dict[str, Any]) -> None:
    vid = str(entry.get("id") or "")
    orig = str(entry.get("original_path") or "")
    info = entry.get("info") or {}
    if "nfo_xml" in entry:
        nfo_xml = str(entry.get("nfo_xml") or "")
    else:
        row = conn.execute(
            "SELECT nfo_xml FROM history WHERE id = ? AND original_path = ?",
            (vid, orig),
        ).fetchone()
        nfo_xml = row["nfo_xml"] if row else ""
    conn.execute(
        """INSERT OR REPLACE INTO history (
               id, original_path, new_path, original_name, new_name,
               status, title, plot, thumb_time, duration, size,
               resolution, codec, processed_at, nfo_xml
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            vid,
            orig,
            str(entry.get("new_path") or ""),
            str(entry.get("original_name") or ""),
            str(entry.get("new_name") or ""),
            str(entry.get("status") or ""),
            str(entry.get("title") or ""),
            str(entry.get("plot") or ""),
            str(entry.get("thumb_time") or ""),
            float(info.get("duration") or 0),
            int(info.get("size") or 0),
            str(info.get("resolution") or ""),
            str(info.get("codec") or ""),
            float(entry.get("processed_at") or 0),
            nfo_xml,
        ),
    )
    tags = entry.get("tags") or []
    if tags:
        conn.executemany(
            "INSERT INTO history_tags (id, original_path, pos, tag) VALUES (?, ?, ?, ?)",
            [(vid, orig, i, str(t)) for i, t in enumerate(tags)],
        )


def load_history() -> Dict[str, Any]:
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        rows = conn.execute("SELECT * FROM history ORDER BY rowid ASC").fetchall()
        tag_map: Dict[Tuple[str, str], List[str]] = {}
        for tr in conn.execute(
            "SELECT id, original_path, tag FROM history_tags ORDER BY pos ASC"
        ):
            tag_map.setdefault((tr["id"], tr["original_path"]), []).append(tr["tag"])
        entries = [
            _row_to_entry(r, tag_map.get((r["id"], r["original_path"]), []))
            for r in rows
        ]
    return {"entries": entries}


def load_history_paths() -> List[Tuple[str, str, str, str]]:
    """仅读取 (id, status, original_path, new_path)，供路径索引/去重判重。"""
    if not WORKSPACE_DB_FILE.exists():
        return []
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        return [
            (r["id"], r["status"], r["original_path"], r["new_path"])
            for r in conn.execute("SELECT id, status, original_path, new_path FROM history")
        ]


def clear_history() -> None:
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        conn.execute("DELETE FROM history")


def append_history_entry(entry: Dict[str, Any]) -> None:
    """写入或覆盖一条处理记录（主键 id + original_path）。"""
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        _upsert_entry_conn(conn, entry)


def get_history_by_id(vid: str) -> Optional[Dict[str, Any]]:
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        row = conn.execute(
            "SELECT * FROM history WHERE id = ? LIMIT 1", (vid,)
        ).fetchone()
        if row is None:
            return None
        tags = [
            r["tag"]
            for r in conn.execute(
                "SELECT tag FROM history_tags WHERE id = ? AND original_path = ? ORDER BY pos ASC",
                (row["id"], row["original_path"]),
            )
        ]
        return _row_to_entry(row, tags)


def get_history_export_info(vid: str) -> Optional[Tuple[str, str, str]]:
    """读取导出 NFO 所需字段 (original_path, new_path, nfo_xml)。"""
    if not WORKSPACE_DB_FILE.exists():
        return None
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        row = conn.execute(
            "SELECT original_path, new_path, nfo_xml FROM history WHERE id = ? LIMIT 1",
            (vid,),
        ).fetchone()
        return (row["original_path"], row["new_path"], row["nfo_xml"]) if row else None


def get_history_nfo(vid: str) -> str:
    """读取指定视频的 NFO XML；不存在返回空串。"""
    if not WORKSPACE_DB_FILE.exists():
        return ""
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        row = conn.execute(
            "SELECT nfo_xml FROM history WHERE id = ? LIMIT 1", (vid,)
        ).fetchone()
        return row["nfo_xml"] if row else ""


def remove_history_by_id(vid: str) -> None:
    """删除指定 id 的 history 记录。"""
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        conn.execute("DELETE FROM history WHERE id = ?", (vid,))


def remove_history_by_keys(keys: Iterable[Tuple[str, str]]) -> None:
    """按 (id, original_path) 批量删除 history 记录。"""
    items = list(keys)
    if not items:
        return
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        conn.executemany(
            "DELETE FROM history WHERE id = ? AND original_path = ?", items
        )


def delete_history_tag(vid: str, tag: str) -> bool:
    """从 history_tags 及缓存 nfo_xml 中删除指定视频的一条标签。"""
    if not WORKSPACE_DB_FILE.exists():
        return False
    target = tag.strip()
    if not target:
        return False
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        row = conn.execute(
            "SELECT original_path, nfo_xml FROM history WHERE id = ? LIMIT 1",
            (vid,),
        ).fetchone()
        if row is None:
            return False
        cur = conn.execute(
            "DELETE FROM history_tags WHERE id = ? AND original_path = ? AND TRIM(tag) = ?",
            (vid, row["original_path"], target),
        )
        if cur.rowcount == 0:
            return False
        new_xml = remove_nfo_tag(row["nfo_xml"], target)
        if new_xml != row["nfo_xml"]:
            conn.execute(
                "UPDATE history SET nfo_xml = ? WHERE id = ? AND original_path = ?",
                (new_xml, vid, row["original_path"]),
            )
        return True
