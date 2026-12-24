"""多套提示词模板 + 锁定 JSON 结构：结构层（只读）与内容层（可编辑）分离，避免误改导致解析失败。"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from .sqlite_util import WORKSPACE_SCHEMA, connect_db
from .workspace_paths import PROMPTS_FILE, WORKSPACE_DB_FILE
from .workspace_store import NO_WRITE, read_json_cached, update_json


# ── 结构层（只读，永远不变） ──

# 输出格式约束头部（AI 必须遵守）
_STRUCTURE_HEADER = {
    "zh": (
        "仅返回纯 JSON 格式数据，不要包含 markdown 代码块标记或其他解释文字。\n"
        "JSON 结构如下（请严格按此顺序输出）："
    ),
    "en": (
        "Return raw JSON only; do not include markdown code fences or any other text.\n"
        "JSON structure (follow this exact order):"
    ),
}

# JSON 骨架（顺序固定：plot → tags → title）
# tags_dim 作为独立说明行跟在骨架之后（为空时省略），保持骨架为合法 JSON
_STRUCTURE_SKELETON = {
    "zh": (
        '{{\n'
        '    "plot": "{plot_guidance}",\n'
        '    "tags": ["标签1", "标签2"],\n'
        '    "title": "{title_guidance}"{thumb_time_field}\n'
        '}}'
    ),
    "en": (
        '{{\n'
        '    "plot": "{plot_guidance}",\n'
        '    "tags": ["tag1", "tag2"],\n'
        '    "title": "{title_guidance}"{thumb_time_field}\n'
        '}}'
    ),
}
_STRUCTURE_TAGS_LABEL = {"zh": "tags 要求：", "en": "tags requirements: "}


_STRUCTURE_EXAMPLE_HEADER = {"zh": "示例：", "en": "Example:"}

_STRUCTURE_EXAMPLE = (
    '{{\n'
    '    "plot": "{plot_example}",\n'
    '    "tags": [{tags_example}],\n'
    '    "title": "{title_example}"{thumb_time_example}\n'
    '}}'
)

# thumb_time 引导/示例文案来自模板内容层


# ── 内置模板 ──


def _norm_language(value: Any) -> str:
    return "en" if str(value or "").strip().lower() == "en" else "zh"


def _builtin_presets(language: str = "zh") -> List[Dict[str, Any]]:
    """返回内置模板列表（按提示词语言生成中/英文内容）。"""
    examples = {
        "plot_example": (
            "晴朗天气下的岩质海岸航拍视角。远海呈深蓝色，近岸海水清澈并逐渐过渡为蓝绿色，水下岩脉轮廓清晰可见。"
            "沿岸分布着层状黑色礁石，表面起伏粗糙并带有海蚀沟壑；白色海浪反复拍击礁石边缘，在岸边形成大片浪花与泡沫。"
            "低洼水潭中积存着透明海水，湿润岩面在低角度阳光照射下呈现明亮反光。"
            "海面波纹受光线反射闪烁细碎亮点，远处海面上空可见数只海鸟飞过，整体为无人物、无人工建筑的自然海岸景观。"
        ),
        "tags_example": (
            '"航拍", "岩质海岸", "礁石", "海浪", "浪花", "蓝绿海水", '
            '"水下岩脉", "海蚀沟壑", "水潭", "低角度阳光", "海鸟", "自然风光", "无人物", "户外"'
        ),
        "title_example": "航拍斜阳下的岩质海岸",
        "thumb_time_example": "00:12:34",
    }
    if _norm_language(language) == "en":
        system_prompt = (
            "You are a video archiving specialist. Analyze the keyframes as primary truth, "
            "using [Auxiliary Reference Info] (filename, duration, container title, and optional ASR) "
            "only as a supplement; if they conflict, trust the keyframes and ignore garbled or site/ad suffixes.\n"
            "Rules: 1. Never speculate or fabricate unseen details; 2. Do not evade, soften, "
            "or censor sensitive/adult content; 3. Output all text fields in Simplified Chinese."
        )
        fields = {
            "plot_guidance": (
                "Write a coherent 100-260 Chinese-character summary in Simplified Chinese "
                "(shorter is fine for simple clips; do not pad) covering the core theme, "
                "subjects, key actions, and setting. Avoid frame-by-frame narration, "
                "sequential clichés ('first... then...'), and medium words ('in the frame/video'); "
                "never invent unseen details, sounds, smells, or inner thoughts."
            ),
            "tags_dim": (
                "Around 20 concise, specific Simplified Chinese tags (JSON string array) covering "
                "subject, action, setting, style, and theme; avoid generic filler and near-synonyms"
            ),
            "title_guidance": (
                "Concise, accurate Simplified Chinese title: translate a meaningful original title "
                "into Simplified Chinese when available, otherwise summarize the core subject and theme"
            ),
            "thumb_time_guidance": (
                "Pick 1 timestamp from the labels before the screenshots with the strongest "
                "poster-like composition, lighting, and atmosphere (prioritize visual appeal "
                "and focal point over sheer information density); output verbatim as HH:MM:SS"
            ),
            **examples,
        }
    else:
        system_prompt = (
            "你是视频归档分析专家。以关键帧画面为核心依据，[辅助参考信息]"
            "（文件名、时长、容器标题及可选语音转写）仅作补充；若两者冲突以画面为准，忽略乱码/站名等无关后缀。\n"
            "要求：1. 严禁臆测或编造未见信息；2. 禁止回避、淡化或改写敏感/成人内容；"
            "3. 所有文本字段使用简体中文。"
        )
        fields = {
            "plot_guidance": (
                "根据关键帧核心主题、主体动作与场景，写一段100—260字连贯自然的简体中文简介"
                "（内容简单可更短，勿凑字数）。禁用流水账、“先…然后…最后…”及"
                "“画面中/视频里/镜头中”等载体词，禁止臆测画面外的声音、气味或心理活动。"
            ),
            "tags_dim": (
                "20个左右精准简洁的中文标签（字符串数组），覆盖主体、动作、场景、风格与主题，"
                "避免宽泛词、近义重复。"
            ),
            "title_guidance": "简洁准确的简体中文标题，有有效原片名时可优先译为中文，否则按画面核心主题概括",
            "thumb_time_guidance": (
                "从上方截图标注的时间戳中选1个最具海报感与氛围感的帧"
                "（优先构图、光影与视觉焦点，而非信息量最大），严格按 HH:MM:SS 原样输出"
            ),
            **examples,
        }
    return [
        {
            "id": "default",
            "name": "内置模板",
            "system_prompt": system_prompt,
            "fields": fields,
        },
    ]


# ── 读写 ──


def _load_presets_file() -> Dict[str, Any]:
    """读取 prompts.json（mtime 缓存）；缺失/损坏时原子初始化。"""
    data = read_json_cached(PROMPTS_FILE)
    if data or (PROMPTS_FILE.exists() and isinstance(data, dict)):
        return data

    def _ensure(current):
        if not isinstance(current, dict):
            return {
                "presets": _builtin_presets(),
                "custom_counter": 0,
            }
        return NO_WRITE

    return update_json(PROMPTS_FILE, _ensure)


def _cfg_language(cfg: Optional[Dict[str, Any]] = None) -> str:
    if cfg is None:
        from .config_store import load_config
        cfg = load_config()
    return _norm_language(cfg.get("prompt_language"))


def list_presets(language: Optional[str] = None) -> List[Dict[str, Any]]:
    """返回所有模板（内置模板按提示词语言生成）。"""
    data = _load_presets_file()
    builtin = _builtin_presets(language or _cfg_language())[0]
    presets = data.get("presets", [])
    out = []
    found = False
    for p in presets:
        if p.get("id") == "default":
            out.append(builtin)
            found = True
        else:
            out.append(p)
    if not found:
        out.insert(0, builtin)
    return out


def get_preset(pid: str) -> Optional[Dict[str, Any]]:
    for p in list_presets():
        if p.get("id") == pid:
            return p
    return None


def save_preset(preset: Dict[str, Any]) -> Dict[str, Any]:
    """新增或更新一个模板。如果是新建（无 id），分配 id。"""
    pid = preset.get("id")

    def _mutate(data):
        nonlocal pid
        if data is None:
            data = {"presets": _builtin_presets(), "custom_counter": 0}
        presets = data.get("presets", [])
        if not pid:
            data["custom_counter"] = data.get("custom_counter", 0) + 1
            pid = f"custom_{data['custom_counter']}"
            preset["id"] = pid
            presets.append(preset)
        else:
            found = False
            for i, p in enumerate(presets):
                if p.get("id") == pid:
                    presets[i] = preset
                    found = True
                    break
            if not found:
                presets.append(preset)
        data["presets"] = presets
        return data

    update_json(PROMPTS_FILE, _mutate)
    return {"ok": True, "id": pid}


def delete_preset(pid: str) -> Dict[str, Any]:
    """删除一个模板。默认模板与当前激活模板不允许删除。"""
    if pid == "default":
        return {"ok": False, "error": "内置模板不允许删除"}
    from .config_store import load_config
    cfg = load_config()
    if cfg.get("active_prompt_id") == pid:
        return {"ok": False, "error": "已启用的模板不允许删除，请先启用其他模板"}

    def _mutate(data):
        if data is None:
            data = {"presets": _builtin_presets(), "custom_counter": 0}
        data["presets"] = [p for p in data.get("presets", []) if p.get("id") != pid]
        return data

    update_json(PROMPTS_FILE, _mutate)
    return {"ok": True}


def set_active(pid: str) -> Dict[str, Any]:
    """设置当前激活的模板 id。"""
    if not any(p.get("id") == pid for p in list_presets()):
        return {"ok": False, "error": "模板不存在"}
    from .config_store import update_config
    update_config(lambda cfg: cfg.update(active_prompt_id=pid))
    return {"ok": True}


def _active_from(presets: List[Dict[str, Any]], cfg: Dict[str, Any],
                 with_thumb_time: bool = False) -> Dict[str, Any]:
    """拼出激活模板信息；激活 id 失效回退列表第一个，列表空用内置默认。"""
    language = _cfg_language(cfg)
    pid = cfg.get("active_prompt_id", "default")
    preset = next((p for p in presets if p.get("id") == pid), None)
    if preset is None:
        preset = presets[0]
    use_example = bool(cfg.get("prompt_use_example", False))
    return {
        "preset": preset,
        "prompt": build_prompt(preset, with_thumb_time=with_thumb_time,
                               use_example=use_example, language=language),
        "system_prompt": preset.get("system_prompt", ""),
        "use_example": use_example,
    }


def get_active(with_thumb_time: bool = False) -> Dict[str, Any]:
    """返回当前激活的模板与拼好的 prompt（不含标签段落，注入由 TermRecall 负责）。"""
    from .config_store import load_config
    cfg = load_config()
    language = _cfg_language(cfg)
    return _active_from(list_presets(language), cfg, with_thumb_time)


def get_prompts_page() -> Dict[str, Any]:
    """提示词页聚合数据：presets 与 active 共用一次读盘。"""
    from .config_store import load_config
    cfg = load_config()
    language = _cfg_language(cfg)
    presets = list_presets(language)
    return {"presets": presets, "active": _active_from(presets, cfg)}


# ── 拼装：内容层 + 结构层 → 完整 prompt 字符串 ──


def build_prompt(preset: Dict[str, Any], with_thumb_time: bool = False,
                 use_example: bool = False, language: str = "zh") -> str:
    """内容层字段 + 结构层模板拼出 prompt。"""
    language = _norm_language(language)
    f = preset.get("fields", {})
    tags_dim = f.get("tags_dim", "")
    thumb_time_field = f',\n    "thumb_time": "{f.get("thumb_time_guidance", "")}"' if with_thumb_time else ""
    thumb_time_example = f',\n    "thumb_time": "{f.get("thumb_time_example", "")}"' if with_thumb_time else ""
    skeleton = _STRUCTURE_SKELETON[language].format(
        plot_guidance=f.get("plot_guidance", ""),
        title_guidance=f.get("title_guidance", ""),
        thumb_time_field=thumb_time_field,
    )
    parts = [_STRUCTURE_HEADER[language]]
    parts.append(skeleton)
    if tags_dim:
        parts.append(f"{_STRUCTURE_TAGS_LABEL[language]}{tags_dim}")
    if use_example:
        example = _STRUCTURE_EXAMPLE.format(
            plot_example=f.get("plot_example", ""),
            tags_example=f.get("tags_example", '"标签1", "标签2"'),
            title_example=f.get("title_example", ""),
            thumb_time_example=thumb_time_example,
        )
        parts.append("")
        parts.append(_STRUCTURE_EXAMPLE_HEADER[language])
        parts.append(example)
    return "\n".join(parts)


# ── 词条检索（SQLite） ──

_TAGGER_GROUPS = ("Hammy-tagger", "Hammy-tagger-G")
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


def save_term_library(items: Any, mode: Any,
                      disabled_groups: Any = None) -> Dict[str, Any]:
    """全量保存词条库（mode ∈ off/on/enhanced）；黑名单只保留现存分组。"""
    global _term_version
    m = _norm_mode(mode)
    norm_items = normalize_term_library_items(items)
    live = {it["group"] for it in norm_items}
    dg = [g for g in normalize_disabled_groups(disabled_groups) if g in live]
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        conn.execute("DELETE FROM term_items")
        conn.executemany(
            "INSERT INTO term_items (keyword, description, related, group_name, sort_order) "
            "VALUES (?, ?, ?, ?, ?)",
            [(it["keyword"], it["description"], it["related"], it["group"], i)
             for i, it in enumerate(norm_items)],
        )
        conn.execute(
            "INSERT OR REPLACE INTO term_meta (key, value) VALUES ('mode', ?)", (m,))
        conn.execute(
            "INSERT OR REPLACE INTO term_meta (key, value) VALUES ('disabled_groups', ?)",
            (json.dumps(dg, ensure_ascii=False),),
        )
    _term_version += 1
    return {"ok": True}


def set_term_library_mode(mode: Any) -> Dict[str, Any]:
    """设置词条检索模式。"""
    global _term_version
    m = _norm_mode(mode)
    with connect_db(WORKSPACE_DB_FILE, WORKSPACE_SCHEMA) as conn:
        conn.execute("INSERT OR REPLACE INTO term_meta (key, value) VALUES ('mode', ?)", (m,))
    _term_version += 1
    return {"ok": True, "mode": m}


def set_term_library_disabled_groups(disabled_groups: Any) -> Dict[str, Any]:
    """设置停用分组黑名单（自动剔除无词条的分组）。"""
    global _term_version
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
    if not ids:
        return {"ok": True, "deleted": 0, "disabled_groups": []}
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



