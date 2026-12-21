//! prompts — 多套提示词模板 + 词条检索（Python `gui_app/prompts.py` 对位）。
use std::cell::RefCell;
use std::io;

use serde_json::{json, Value};

use crate::services::config_store::{load_config, update_config};
use crate::services::workspace_paths::{prompts_file, term_library_file};
use crate::services::workspace_store::{
    read_json, read_json_cached, update_json, write_json, Mutate,
};

// ═══ 结构层（只读，永远不变） ══════════════════════════════════

/// 输出格式约束头部（中/英）。
const _STRUCTURE_HEADER_ZH: &str = "仅返回纯 JSON 格式数据，不要包含 markdown 代码块标记或其他解释文字。\nJSON 结构如下（请严格按此顺序输出）：";
const _STRUCTURE_HEADER_EN: &str = "Return raw JSON only; do not include markdown code fences or any other text.\nJSON structure (follow this exact order):";

/// JSON 骨架示例段头部（中/英）。
const _STRUCTURE_EXAMPLE_HEADER_ZH: &str = "示例：";
const _STRUCTURE_EXAMPLE_HEADER_EN: &str = "Example:";

// 示例段模板（`use_example=true` 时拼接，Python `_STRUCTURE_EXAMPLE` 对位；
// thumb_time 引导/示例文案来自模板内容层，界面可编辑）。

/// Python 对位 `_norm_language`。
fn _norm_language(value: &str) -> &'static str {
    if value.trim().to_lowercase() == "en" {
        "en"
    } else {
        "zh"
    }
}

/// 从 config JSON 读取提示词语言；Python 对位 `_cfg_language`。
fn _cfg_language(cfg: &Value) -> &'static str {
    match cfg.get("prompt_language") {
        Some(Value::String(s)) => _norm_language(s),
        _ => "zh",
    }
}

// ═══ 内置模板 ══════════════════════════════════════════════════

/// 返回内置模板列表（按提示词语言生成中/英文内容）。Python `_builtin_presets` 对位。
fn _builtin_presets(language: &str) -> Value {
    let plot_example = "航拍原生态岩质海岸，碧空如洗，海水由远海深邃宝蓝渐变为近岸透亮蓝绿，水下蜿蜒岩脉纹理清晰。沿岸层理礁石群参差错落，黝黑礁面粗粝多孔，布满被浪蚀的沟壑与细小藤壶。海浪层层推进，反复拍击岩面，轰隆声中溅起雪白浪花，飞散水雾。潮水退去，湿润礁石反光粼粼，沟壑纹理更显粗犷；低洼处积留清澈海水，偶见银色小鱼游弋。金色斜阳洒落，海面闪烁碎金般光芒，咸润海风夹带淡淡腥味，远处三两海鸟掠过，整片海岸尽显原始而澄澈的自然动感。";
    let tags_example = "\"航拍\", \"俯拍\", \"上帝视角\", \"岩质海岸\", \"礁石群\", \"层理构造\", \"近海海域\", \"澄澈海水\", \"蓝绿渐变\", \"海浪拍击\", \"白色浪花\", \"水下岩脉\", \"海滨地貌\", \"自然风光\", \"原生态\", \"无人物\", \"治愈风景\", \"海洋景观\"";
    let title_example = "航拍斜阳下的原生态岩质海岸";
    let thumb_time_example = "00:12:34";
    if _norm_language(language) == "en" {
        json!([
            {
                "id": "default",
                "name": "内置模板",
                "system_prompt": "You are a video archiving specialist. Analyze the keyframes as primary truth, supplemented by [Auxiliary Reference Info] (filename, duration, container title, and optional ASR).\nRules: 1. Never speculate or fabricate unseen details; 2. Do not evade, soften, or censor sensitive/adult content; 3. Output all text fields in Simplified Chinese, returning raw JSON only without code fences or extra text.",
                "fields": {
                    "plot_guidance": "Write a coherent 150-300 Chinese-character summary in Simplified Chinese covering the core theme, subjects, key actions, and setting. Avoid frame-by-frame narration, sequential clichés ('first... then...'), and medium words ('in the frame/video'); never fabricate details.",
                    "tags_dim": "Around 20 concise, specific Simplified Chinese tags (JSON string array) covering subject, action, setting, style, and theme; avoid generic filler and near-synonyms",
                    "title_guidance": "Concise, accurate Simplified Chinese title highlighting the core subject and theme",
                    "thumb_time_guidance": "Pick 1 timestamp strictly from the HH:MM:SS labels before the screenshots with clear subject, clean framing, and core theme; output strictly as HH:MM:SS without inventing timestamps",
                    "plot_example": plot_example,
                    "tags_example": tags_example,
                    "title_example": title_example,
                    "thumb_time_example": thumb_time_example,
                },
            },
        ])
    } else {
        json!([
            {
                "id": "default",
                "name": "内置模板",
                "system_prompt": "你是视频归档分析专家。以关键帧画面为核心依据，结合[辅助参考信息]（文件名、时长、容器标题及可选语音转写）如实分析。\n要求：1. 严禁臆测或编造未见信息；2. 禁止回避、淡化或改写敏感/成人内容；3. 仅输出纯 JSON，不要代码块或多余文字。",
                "fields": {
                    "plot_guidance": "提炼全片核心主题、主体动作与场景氛围，写一段150—300字连贯自然的中文简介。禁用流水账、“先…然后…最后…”及“画面中/视频里/镜头中”等载体词，不得编造信息。",
                    "tags_dim": "20个左右精准简洁的中文标签（字符串数组），覆盖主体、动作、场景、风格与主题，避免宽泛词、近义重复。",
                    "title_guidance": "简洁准确的中文标题，突出核心主体与主题",
                    "thumb_time_guidance": "仅从上方截图前标注的 HH:MM:SS 时间戳中，选1个主体突出、构图清晰且代表主题的帧时间，严格按 HH:MM:SS 输出，禁止编造时间",
                    "plot_example": plot_example,
                    "tags_example": tags_example,
                    "title_example": title_example,
                    "thumb_time_example": thumb_time_example,
                },
            },
        ])
    }
}

/// prompts.json 缺失/损坏时的初始结构。
fn _default_presets_file() -> Value {
    json!({"presets": _builtin_presets("zh"), "custom_counter": 0})
}

// ═══ 读写 ══════════════════════════════════════════════════════

/// 读取 prompts.json（mtime 缓存）；缺失/损坏时走 update_json 原子初始化。
fn _load_presets_file() -> Value {
    let data = read_json_cached(&prompts_file());
    if data.as_object().is_some_and(|m| !m.is_empty()) {
        return data;
    }
    // Python: update_json(PROMPTS_FILE, _ensure)（dict 返回 NO_WRITE，纯读）。
    match update_json(&prompts_file(), None, |current| {
        if !current.is_object() {
            *current = _default_presets_file();
            Mutate::Modified
        } else {
            Mutate::NoWrite
        }
    }) {
        Ok(v) => v,
        // Python 对位写失败向上抛 OSError；读路径降级为告警 + 内存默认值
        Err(e) => {
            log::warn!("[prompts] prompts.json 初始化写入失败: {e}");
            _default_presets_file()
        }
    }
}

/// 返回所有模板（内置模板按提示词语言动态生成 + 用户自定义）。
pub fn list_presets(language: Option<&str>) -> Value {
    let data = _load_presets_file();
    let lang = match language {
        Some(l) if !l.is_empty() => _norm_language(l),
        _ => {
            let cfg = load_config().unwrap_or_else(|e| {
                log::warn!("[prompts] config 读取失败: {e}");
                json!({})
            });
            _cfg_language(&cfg)
        }
    };
    let builtin = _builtin_presets(lang)
        .as_array()
        .and_then(|a| a.first())
        .cloned()
        .unwrap_or(Value::Null);
    let presets = data
        .get("presets")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut out = Vec::new();
    let mut found = false;
    for p in presets {
        if matches!(p.get("id"), Some(Value::String(s)) if s == "default") {
            out.push(builtin.clone());
            found = true;
        } else {
            out.push(p);
        }
    }
    if !found {
        out.insert(0, builtin);
    }
    Value::Array(out)
}

/// 按 id 查找模板；不存在返回 None。
pub fn get_preset(pid: &str) -> Option<Value> {
    list_presets(None)
        .as_array()?
        .iter()
        .find(|p| matches!(p.get("id"), Some(Value::String(s)) if s == pid))
        .cloned()
}

/// 新增或更新一个模板；新建（无 id）时分配 `custom_N`（落盘内容与 Python 一致）。
pub fn save_preset(preset: &Value) -> io::Result<Value> {
    // Python: pid = preset.get("id")（falsy 按新建处理，truthy 原值作更新键）
    let initial_pid: Option<Value> = preset.get("id").cloned().filter(|v| py_truthy(Some(v)));
    let pid = RefCell::new(initial_pid);
    let preset = preset.clone();
    update_json(&prompts_file(), None, |data| {
        if !data.is_object() {
            // Python 对位 data = {"presets": 内置, "custom_counter": 0}（非 dict 此处降级为整体初始化）
            *data = _default_presets_file();
        }
        let obj = data.as_object_mut().expect("已确保 object");
        let mut presets = obj
            .get("presets")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        // 先取出克隆：Ref 临时值若内联在 match 里会活到分支结束，致 None 分支 borrow_mut 死锁
        let current_pid = pid.borrow().clone();
        match current_pid {
            None => {
                // 新建：custom_counter +1，分配 custom_N（键写入序与 Python 一致）
                let counter = obj
                    .get("custom_counter")
                    .and_then(Value::as_i64)
                    .unwrap_or(0)
                    + 1;
                let new_pid = format!("custom_{counter}");
                obj.insert("custom_counter".to_string(), json!(counter));
                let mut p = preset.clone();
                if let Some(pm) = p.as_object_mut() {
                    // Python: preset["id"] = pid —— 新键追加到 dict 末尾
                    pm.insert("id".to_string(), Value::String(new_pid.clone()));
                }
                presets.push(p);
                *pid.borrow_mut() = Some(Value::String(new_pid));
            }
            Some(pid_val) => {
                // 更新：找到同 id（原值相等）的第一个模板整体替换；未找到则追加
                let mut found = false;
                for p in presets.iter_mut() {
                    if p.get("id") == Some(&pid_val) {
                        *p = preset.clone();
                        found = true;
                        break;
                    }
                }
                if !found {
                    presets.push(preset.clone());
                }
            }
        }
        obj.insert("presets".to_string(), Value::Array(presets));
        Mutate::Modified
    })?;
    Ok(json!({"ok": true, "id": pid.into_inner().unwrap_or(Value::Null)}))
}

/// 删除一个模板。默认模板与当前激活模板不允许删除（文案逐字保留）。
pub fn delete_preset(pid: &str) -> io::Result<Value> {
    if pid == "default" {
        return Ok(json!({"ok": false, "error": "内置模板不允许删除"}));
    }
    let cfg = load_config()?;
    if matches!(cfg.get("active_prompt_id"), Some(Value::String(s)) if s == pid) {
        return Ok(json!({"ok": false, "error": "已启用的模板不允许删除，请先启用其他模板"}));
    }
    update_json(&prompts_file(), None, |data| {
        if !data.is_object() {
            *data = _default_presets_file();
        }
        let obj = data.as_object_mut().expect("已确保 object");
        let presets = obj
            .get("presets")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let kept: Vec<Value> = presets
            .into_iter()
            .filter(|p| !matches!(p.get("id"), Some(Value::String(s)) if s == pid))
            .collect();
        obj.insert("presets".to_string(), Value::Array(kept));
        Mutate::Modified
    })?;
    Ok(json!({"ok": true}))
}

/// 设置当前激活的模板 id（经 config_store::update_config 写 config.json）。
pub fn set_active(pid: &str) -> io::Result<Value> {
    // Python: if not any(p.get("id") == pid for p in list_presets())
    let exists = list_presets(None).as_array().is_some_and(|arr| {
        arr.iter()
            .any(|p| matches!(p.get("id"), Some(Value::String(s)) if s == pid))
    });
    if !exists {
        return Ok(json!({"ok": false, "error": "模板不存在"}));
    }
    // Python: update_config(lambda cfg: cfg.update(active_prompt_id=pid))
    update_config(|cfg| {
        cfg.insert(
            "active_prompt_id".to_string(),
            Value::String(pid.to_string()),
        );
        Mutate::Modified
    })?;
    Ok(json!({"ok": true}))
}

/// 从模板列表 + 配置拼出激活模板信息（回退：激活 id 不存在取列表第一个，列表空用内置默认）。
fn _active_from(presets: &Value, cfg: &Value, with_thumb_time: bool) -> Value {
    let language = _cfg_language(cfg);
    let arr = presets.as_array();
    // Python: pid = cfg.get("active_prompt_id", "default")（仅键缺失时生效；null/非串走取首个回退）
    let pid = match cfg.get("active_prompt_id") {
        Some(Value::String(s)) => Some(s.as_str()),
        None => Some("default"),
        _ => None,
    };
    let preset = arr
        .and_then(|a| {
            pid.and_then(|pid| {
                a.iter()
                    .find(|p| matches!(p.get("id"), Some(Value::String(s)) if s == pid))
            })
        })
        .or_else(|| arr.and_then(|a| a.first()))
        .cloned()
        .or_else(|| {
            _builtin_presets(language)
                .as_array()
                .and_then(|a| a.first())
                .cloned()
        })
        .unwrap_or(Value::Null);
    // Python: use_example = bool(cfg.get("prompt_use_example", False))
    let use_example = py_truthy(cfg.get("prompt_use_example"));
    // Python: preset.get("system_prompt", "") —— 键存在时原值透传（含 null）
    let system_prompt = preset
        .get("system_prompt")
        .cloned()
        .unwrap_or_else(|| json!(""));
    json!({
        "preset": preset,
        "prompt": build_prompt(&preset, true, with_thumb_time, use_example, language),
        "system_prompt": system_prompt,
        "use_example": use_example,
    })
}

/// Python 对位 `bool(x)` 真值语义：null/false/0/空串/空容器为假，其余为真。
fn py_truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// 返回当前激活的模板与拼好的 prompt（不含标签段落，注入由 TermRecall 负责）。
pub fn get_active(with_thumb_time: bool) -> Value {
    let cfg = load_config().unwrap_or_else(|e| {
        // Python 对位 load_config() 失败向上抛；读路径降级为告警 + 空配置
        log::warn!("[prompts] config 读取失败: {e}");
        json!({})
    });
    let language = _cfg_language(&cfg);
    let presets = list_presets(Some(language));
    _active_from(&presets, &cfg, with_thumb_time)
}

/// 提示词页聚合数据：presets 与 active 共用一次读盘。
pub fn get_prompts_page() -> Value {
    let cfg = load_config().unwrap_or_else(|e| {
        log::warn!("[prompts] config 读取失败: {e}");
        json!({})
    });
    let language = _cfg_language(&cfg);
    let presets = list_presets(Some(language));
    json!({
        "presets": presets,
        "active": _active_from(&presets, &cfg, false),
    })
}

// ═══ 拼装：内容层 + 结构层 → 完整 prompt 字符串 ═════════════════

/// Python 对位 `str(x)`（str.format 渲染语义：None → "None"、bool → "True"/"False"）。
fn py_format_value(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".to_string(),
        Value::Bool(b) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Value::Number(n) => n.to_string(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// Python 对位 `f.get(key, default)` 后经 str.format 渲染（键存在含 null → str(值)）。
fn py_format_field(fields: Option<&Value>, key: &str, default: &str) -> String {
    match fields.and_then(|f| f.get(key)) {
        None => default.to_string(),
        Some(v) => py_format_value(v),
    }
}

/// 拼出最终 prompt 字符串；include_header=false 仅前端预览、use_example=false 不拼示例段。
pub fn build_prompt(
    preset: &Value,
    include_header: bool,
    with_thumb_time: bool,
    use_example: bool,
    language: &str,
) -> String {
    let language = _norm_language(language);
    let fields = preset.get("fields");
    let field = |key: &str, default: &str| py_format_field(fields, key, default);

    // Python: tags_dim_inline = f" ({tags_dim})" if tags_dim else ""（真值判断作用于原值）。
    let tags_dim_inline = match fields.and_then(|f| f.get("tags_dim")) {
        Some(v) if py_truthy(Some(v)) => format!(" ({})", py_format_value(v)),
        _ => String::new(),
    };
    let thumb_time_field = if with_thumb_time {
        format!(
            ",\n    \"thumb_time\": \"{}\"",
            field("thumb_time_guidance", "")
        )
    } else {
        String::new()
    };
    let thumb_time_example = if with_thumb_time {
        format!(
            ",\n    \"thumb_time\": \"{}\"",
            field("thumb_time_example", "")
        )
    } else {
        String::new()
    };

    let tags_skeleton = if language == "en" {
        "\"tags\": [\"tag1\", \"tag2\", ...]"
    } else {
        "\"tags\": [\"标签1\", \"标签2\", ...]"
    };
    // Python 对位 _STRUCTURE_SKELETON.format(...)
    let skeleton = format!(
        "{{\n    \"plot\": \"{plot}\",\n    {tags_skeleton}\
{tags_dim},\n    \"title\": \"{title}\"{thumb_time_field}\n}}",
        plot = field("plot_guidance", ""),
        tags_skeleton = tags_skeleton,
        tags_dim = tags_dim_inline,
        title = field("title_guidance", ""),
        thumb_time_field = thumb_time_field,
    );

    let mut parts: Vec<String> = Vec::new();
    if include_header {
        parts.push(
            if language == "en" {
                _STRUCTURE_HEADER_EN
            } else {
                _STRUCTURE_HEADER_ZH
            }
            .to_string(),
        );
    }
    parts.push(skeleton);
    if use_example {
        // Python 对位 _STRUCTURE_EXAMPLE.format(...)（tags_example 默认 '"标签1", "标签2"'）
        let example = format!(
            "{{\n    \"plot\": \"{plot}\",\n    \"tags\": [{tags}],\n    \"title\": \"{title}\"\
{thumb_time}\n}}",
            plot = field("plot_example", ""),
            tags = field("tags_example", "\"标签1\", \"标签2\""),
            title = field("title_example", ""),
            thumb_time = thumb_time_example,
        );
        parts.push(String::new());
        parts.push(
            if language == "en" {
                _STRUCTURE_EXAMPLE_HEADER_EN
            } else {
                _STRUCTURE_EXAMPLE_HEADER_ZH
            }
            .to_string(),
        );
        parts.push(example);
    }
    parts.join("\n")
}

// ═══ 词条检索（全局，独立存储于 _workspace/term_library.json） ══

/// Python 对位 `str(x or "").strip()`（falsy → ""，truthy 非字符串 → str(x)）。
fn py_or_str_strip(v: Option<&Value>) -> String {
    let raw = match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => {
            if *b {
                "True".to_string()
            } else {
                String::new()
            }
        }
        Some(Value::Number(n)) => {
            if n.as_f64().is_some_and(|f| f == 0.0) {
                String::new()
            } else {
                n.to_string()
            }
        }
        Some(Value::Array(a)) if a.is_empty() => String::new(),
        Some(Value::Object(o)) if o.is_empty() => String::new(),
        Some(other) => serde_json::to_string(other).unwrap_or_default(),
    };
    raw.trim().to_string()
}

/// Python 对位 `str(x)`（非 null 标量；容器为防御分支）。
fn py_str_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Value::Number(n) => n.to_string(),
        Value::Null => String::new(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// 规范化词条检索列表；Python 对位 `normalize_term_library_items`。
pub fn normalize_term_library_items(items: &Value) -> Value {
    let arr = match items.as_array() {
        Some(a) => a,
        None => return json!([]),
    };
    let mut out: Vec<Value> = Vec::new();
    for it in arr {
        let Some(obj) = it.as_object() else {
            continue; // 剔除非 dict
        };
        let kw = py_or_str_strip(obj.get("keyword"));
        if kw.is_empty() {
            continue;
        }
        // 键序契约：keyword → description → related → group
        out.push(json!({
            "keyword": kw,
            "description": py_or_str_strip(obj.get("description")),
            "related": py_or_str_strip(obj.get("related")),
            "group": py_or_str_strip(obj.get("group")),
        }));
    }
    Value::Array(out)
}

/// 分组停用黑名单：去重去空格；空串条目代表默认分组。
pub fn normalize_disabled_groups(value: &Value) -> Value {
    let arr = match value.as_array() {
        Some(a) => a,
        None => return json!([]),
    };
    let mut out: Vec<String> = Vec::new();
    for g in arr {
        // Python: g = str(g if g is not None else "").strip()
        let s = match g {
            Value::Null => String::new(),
            other => py_str_of(other),
        };
        let s = s.trim().to_string();
        if !out.contains(&s) {
            out.push(s);
        }
    }
    json!(out)
}

/// 读取 _workspace/term_library.json；mode ∈ off/on/enhanced（增强=字面注入+第二轮向量召回）。
pub fn load_term_library() -> Value {
    let data = read_json(&term_library_file(), Value::Null);
    let mut mode = String::new();
    let mut items = json!([]);
    let mut disabled_groups = json!([]);
    if let Some(m) = data.as_object() {
        // Python: str(data.get("mode") or "").strip().lower()
        mode = py_or_str_strip(m.get("mode")).to_lowercase();
        let empty = Value::Array(Vec::new());
        items = normalize_term_library_items(m.get("items").unwrap_or(&empty));
        disabled_groups = normalize_disabled_groups(m.get("disabled_groups").unwrap_or(&empty));
    }
    if !matches!(mode.as_str(), "off" | "on" | "enhanced") {
        mode = "off".to_string();
    }
    // 键序契约：mode → disabled_groups → items
    json!({"mode": mode, "disabled_groups": disabled_groups, "items": items})
}

/// 保存词条检索（黑名单只保留现存分组，残留条目顺手清理）。
pub fn save_term_library(
    items: &Value,
    mode: &Value,
    disabled_groups: Option<&Value>,
) -> io::Result<Value> {
    // Python: m = str(mode or "").strip().lower()
    let m = py_or_str_strip(Some(mode)).to_lowercase();
    let norm_items = normalize_term_library_items(items);
    // Python: live = {it["group"] for it in norm_items}
    let live: Vec<String> = norm_items
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|it| it.get("group").and_then(Value::as_str).map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    // Python: normalize_disabled_groups(disabled_groups)（None → []）
    let empty = Value::Array(Vec::new());
    let dg_input = disabled_groups.unwrap_or(&empty);
    let dg: Vec<Value> = normalize_disabled_groups(dg_input)
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter(|g| g.as_str().is_some_and(|s| live.iter().any(|l| l == s)))
        .collect();
    let data = json!({
        "mode": if matches!(m.as_str(), "off" | "on" | "enhanced") { m } else { "off".to_string() },
        "disabled_groups": dg,
        "items": norm_items,
    });
    write_json(&term_library_file(), &data)?;
    Ok(json!({"ok": true}))
}
