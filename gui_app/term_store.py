"""词条检索库存储（SQLite）：词条 CRUD、批量导入与分组停用管理。"""
from __future__ import annotations

import json
import threading
from typing import Any, Dict, List, Optional, Tuple

from .sqlite_util import WORKSPACE_SCHEMA, connect_db
from .workspace_paths import WORKSPACE_DB_FILE

_TAGGER_GROUPS = ("Hammy-tagger", "Hammy-tagger-G")
_term_lock = threading.Lock()
_term_version = 0


def term_library_version() -> int:
    return _term_version


def _norm_mode(value: Any) -> str:
    m = str(value or "").strip().lower()
    return m if m in ("off", "on", "enhanced") else "off"


def _norm_single_item(it: Any) -> Optional[Dict[str, str]]:
    if not isinstance(it, dict):
        return None
    kw = str(it.get("keyword", "") or "").strip()
    if not kw:
        return None
    return {
        "keyword": kw,
        "description": str(it.get("description", "") or "").strip(),
        "related": str(it.get("related", "") or "").strip(),
        "group": str(it.get("group", "") or "").strip(),
    }


def normalize_term_library_items(items: Any) -> List[Dict[str, str]]:
    """规范化词条检索列表：剔除空关键词，字段去首尾空格；related 为单值关联词。"""
    out: List[Dict[str, str]] = []
    if not isinstance(items, list):
        return out
    for it in items:
        norm = _norm_single_item(it)
        if norm is not None:
            out.append(norm)
    return out


def normalize_disabled_groups(value: Any) -> List[str]:
    """分组停用黑名单：去重去空格；空串条目代表默认分组。"""
    if not isinstance(value, list):
        return []
    out: List[str] = []
    for g in value:
        g = str(g if g is not None else "").strip()
        if g not in out:
            out.append(g)
    return out


def _read_meta(conn) -> Tuple[str, List[str]]:
    rows = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM term_meta")}
    mode = _norm_mode(rows.get("mode"))
    dg_raw = json.loads(rows.get("disabled_groups", "[]"))
    return mode, normalize_disabled_groups(dg_raw)


def _prune_disabled_groups(conn) -> List[str]:
    _, dg = _read_meta(conn)
    if not dg:
        return []
    live = {r[0] for r in conn.execute("SELECT DISTINCT group_name FROM term_items")}
    pruned = [g for g in dg if g in live]
    if pruned != dg:
        conn.execute(
            "INSERT OR REPLACE INTO term_meta (key, value) VALUES ('disabled_groups', ?)",
            (json.dumps(pruned, ensure_ascii=False),),
        )
    return pruned


def _row_to_term(row: Any) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "keyword": row["keyword"],
        "description": row["description"],
        "related": row["related"],
        "group": row["group_name"],
    }


def load_term_library() -> Dict[str, Any]:
    """读取词条库（mode、disabled_groups、items）。"""
    if not WORKSPACE_DB_FILE.exists():
        return {"mode": "off", "disabled_groups": [], "items": []}
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        mode, disabled_groups = _read_meta(conn)
        rows = conn.execute(
            "SELECT id, keyword, description, related, group_name "
            "FROM term_items ORDER BY sort_order ASC, id ASC"
        ).fetchall()
        items = [_row_to_term(r) for r in rows]
    return {"mode": mode, "disabled_groups": disabled_groups, "items": items}


def set_term_library_mode(mode: Any) -> Dict[str, Any]:
    """设置词条检索模式。"""
    global _term_version
    m = _norm_mode(mode)
    with _term_lock:
        with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
            conn.execute("INSERT OR REPLACE INTO term_meta (key, value) VALUES ('mode', ?)", (m,))
        _term_version += 1
    return {"ok": True, "mode": m}


def set_term_library_disabled_groups(disabled_groups: Any) -> Dict[str, Any]:
    """设置停用分组黑名单（自动剔除无词条的分组）。"""
    global _term_version
    with _term_lock:
        with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
            live = {r[0] for r in conn.execute("SELECT DISTINCT group_name FROM term_items")}
            dg = [g for g in normalize_disabled_groups(disabled_groups) if g in live]
            conn.execute(
                "INSERT OR REPLACE INTO term_meta (key, value) VALUES ('disabled_groups', ?)",
                (json.dumps(dg, ensure_ascii=False),),
            )
        _term_version += 1
    return {"ok": True, "disabled_groups": dg}


def _check_term_conflict(conn, norm: Dict[str, str], exclude_id: Optional[int] = None) -> Optional[str]:
    kw_low = norm["keyword"].lower()
    row = conn.execute(
        "SELECT id FROM term_items WHERE lower(keyword) = ? AND (? IS NULL OR id != ?) LIMIT 1",
        (kw_low, exclude_id, exclude_id),
    ).fetchone()
    if row is not None:
        return f"词条已存在: {norm['keyword']}"
    if norm["group"] in _TAGGER_GROUPS and norm["related"]:
        rel_low = norm["related"].lower()
        row = conn.execute(
            "SELECT id FROM term_items "
            "WHERE group_name IN ('Hammy-tagger', 'Hammy-tagger-G') "
            "AND lower(related) = ? AND (? IS NULL OR id != ?) LIMIT 1",
            (rel_low, exclude_id, exclude_id),
        ).fetchone()
        if row is not None:
            return f"该英文名在 tagger 分组已存在: {norm['related']}"
    return None


def add_term(item: Any) -> Dict[str, Any]:
    """新增单条词条（插到列表顶部）。"""
    global _term_version
    norm = _norm_single_item(item)
    if norm is None:
        return {"ok": False, "error": "关键词不能为空"}
    with _term_lock:
        with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
            err = _check_term_conflict(conn, norm)
            if err:
                return {"ok": False, "error": err}
            min_order = conn.execute("SELECT COALESCE(MIN(sort_order), 0) - 1 FROM term_items").fetchone()[0]
            cur = conn.execute(
                "INSERT INTO term_items (keyword, description, related, group_name, sort_order) "
                "VALUES (?, ?, ?, ?, ?)",
                (norm["keyword"], norm["description"], norm["related"], norm["group"], min_order),
            )
            new_id = cur.lastrowid
        _term_version += 1
    return {"ok": True, "item": {"id": new_id, **norm}}


def update_term(term_id: Any, item: Any) -> Dict[str, Any]:
    """按 id 更新单条词条。"""
    global _term_version
    try:
        tid = int(term_id)
    except (TypeError, ValueError):
        return {"ok": False, "error": "无效的词条 ID"}
    norm = _norm_single_item(item)
    if norm is None:
        return {"ok": False, "error": "关键词不能为空"}
    with _term_lock:
        with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
            if conn.execute("SELECT 1 FROM term_items WHERE id = ?", (tid,)).fetchone() is None:
                return {"ok": False, "error": "词条不存在"}
            err = _check_term_conflict(conn, norm, exclude_id=tid)
            if err:
                return {"ok": False, "error": err}
            conn.execute(
                "UPDATE term_items SET keyword = ?, description = ?, related = ?, group_name = ? "
                "WHERE id = ?",
                (norm["keyword"], norm["description"], norm["related"], norm["group"], tid),
            )
            dg = _prune_disabled_groups(conn)
        _term_version += 1
    return {"ok": True, "item": {"id": tid, **norm}, "disabled_groups": dg}


def delete_terms(term_ids: Any) -> Dict[str, Any]:
    """按 id 列表批量删除词条。"""
    global _term_version
    ids: List[int] = []
    if isinstance(term_ids, (list, tuple)):
        for x in term_ids:
            try:
                ids.append(int(x))
            except (TypeError, ValueError):
                pass
    with _term_lock:
        if not ids:
            with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
                _, dg = _read_meta(conn)
            return {"ok": True, "deleted": 0, "disabled_groups": dg}
        with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
            placeholders = ",".join("?" for _ in ids)
            cur = conn.execute(f"DELETE FROM term_items WHERE id IN ({placeholders})", ids)
            dg = _prune_disabled_groups(conn)
        _term_version += 1
    return {"ok": True, "deleted": cur.rowcount, "disabled_groups": dg}


def import_terms(items: Any) -> Dict[str, Any]:
    """批量去重导入词条（已存在关键词或 tagger 英文名跳过），新增条目插到顶部。"""
    global _term_version
    norm_items = normalize_term_library_items(items)
    with _term_lock:
        with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
            mode, _ = _read_meta(conn)
            existing_kw = set()
            existing_rel = set()
            for r in conn.execute("SELECT keyword, related, group_name FROM term_items"):
                existing_kw.add(r["keyword"].lower())
                if r["group_name"] in _TAGGER_GROUPS and r["related"]:
                    existing_rel.add(r["related"].lower())

            fresh: List[Dict[str, str]] = []
            rel_skipped = 0
            for it in norm_items:
                kw_low = it["keyword"].lower()
                if kw_low in existing_kw:
                    continue
                existing_kw.add(kw_low)
                if it["group"] in _TAGGER_GROUPS:
                    rel_low = it["related"].lower()
                    if rel_low and rel_low in existing_rel:
                        rel_skipped += 1
                        continue
                    if rel_low:
                        existing_rel.add(rel_low)
                fresh.append(it)

            inserted: List[Dict[str, Any]] = []
            if fresh:
                min_order = conn.execute("SELECT COALESCE(MIN(sort_order), 0) FROM term_items").fetchone()[0]
                start = min_order - len(fresh)
                for idx, it in enumerate(fresh):
                    cur = conn.execute(
                        "INSERT INTO term_items (keyword, description, related, group_name, sort_order) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (it["keyword"], it["description"], it["related"], it["group"], start + idx),
                    )
                    inserted.append({"id": cur.lastrowid, **it})
                _term_version += 1
    return {
        "ok": True,
        "imported": len(inserted),
        "skipped": len(norm_items) - len(inserted),
        "rel_skipped": rel_skipped,
        "mode": mode,
        "items": inserted,
    }


def get_tagger_term(en_name: str) -> Optional[Dict[str, Any]]:
    """按 tagger 英文名查单条词条。"""
    if not en_name or not WORKSPACE_DB_FILE.exists():
        return None
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        row = conn.execute(
            "SELECT id, keyword, description, related, group_name FROM term_items "
            "WHERE group_name IN ('Hammy-tagger', 'Hammy-tagger-G') AND lower(related) = lower(?) "
            "ORDER BY sort_order ASC, id ASC LIMIT 1",
            (en_name,),
        ).fetchone()
        return _row_to_term(row) if row is not None else None


def load_tagger_term_rows() -> Optional[List[Tuple[str, str, str, str]]]:
    """仅读取 tagger 相关分组词条（供 tagger 映射缓存使用）；库未初始化返回 None。"""
    if not WORKSPACE_DB_FILE.exists():
        return None
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        rows = conn.execute(
            "SELECT keyword, description, related, group_name FROM term_items "
            "WHERE group_name IN ('Hammy-tagger', 'Hammy-tagger-G') "
            "ORDER BY sort_order ASC, id ASC"
        ).fetchall()
        return [(r["keyword"], r["description"], r["related"], r["group_name"]) for r in rows]
