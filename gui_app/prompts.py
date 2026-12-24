"""多套提示词模板 + 锁定 JSON 结构：结构层（只读）与内容层（可编辑）分离，避免误改导致解析失败。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .workspace_paths import PROMPTS_FILE
from .workspace_store import NO_WRITE, read_json_cached, update_json
from batch_rename.utils import norm_language as _norm_language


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

# ── 内置模板 ──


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
    if data:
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

