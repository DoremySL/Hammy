//! config_store — GUI 托管的结构化配置（Python gui_app/config_store.py 对位）。

use std::io;

use serde_json::{json, Map, Value};

use crate::services::workspace_paths::{
    config_file, llama_config_file, llama_model_configs_file, tagger_config_file,
    transcribe_config_file,
};
use crate::services::workspace_store::{coerce_object_mut, read_json_cached, update_json, Mutate};

// ═══ 默认配置 ══════════════════════════════════════════════════

fn _default_config() -> Value {
    json!({
        "ai": {
            "model": "model",
            "base_url": "http://localhost:8080/v1",
            "api_key": "not-needed",
            "retry_times": 2,
            "ai_timeout": 300,
            "ai_workers": 4,
            "enforce_json_mode": true,
        },
        "video": {
            "sampling_points": 11,
            "frames_per_point": 2,
            "frame_max_side": 672,
            "frame_time_tags": 0,
        },
        "naming": {
            "naming_mode": "date",
        },

        "active_prompt_id": "default",
        "prompt_language": "zh",
        "theme": "",
        "animation_enabled": true,
        "experimental": {},
        "debug_log": false,
        // 【Rust 侧扩展】仅使用 uv 托管 Python（默认关闭）
        "force_managed_python": false,
    })
}

fn _empty_object() -> Value {
    json!({})
}

// ═══ 读写 ══════════════════════════════════════════════════════

/// 补缺失段/键（保留已有值）；新键按默认值序追加 = Python dict 插入序契约。
fn _fill_defaults(cfg: &mut Map<String, Value>) -> bool {
    let mut changed = false;
    let defaults = _default_config();
    let Some(def_map) = defaults.as_object() else {
        return false;
    };
    for (sec, fields) in def_map {
        let Some(fields_map) = fields.as_object() else {
            if !cfg.contains_key(sec) {
                cfg.insert(sec.clone(), fields.clone());
                changed = true;
            }
            continue;
        };
        if !cfg.get(sec).is_some_and(Value::is_object) {
            cfg.insert(sec.clone(), json!({}));
            changed = true;
        }
        let Some(sec_obj) = cfg.get_mut(sec).and_then(Value::as_object_mut) else {
            continue;
        };
        for (k, v) in fields_map {
            if !sec_obj.contains_key(k) {
                sec_obj.insert(k.clone(), v.clone());
                changed = true;
            }
        }
    }
    changed
}

/// 读取 config.json；不存在/损坏时原子写入内置默认配置（损坏先备份 .bak）。
pub fn load_config() -> io::Result<Value> {
    let data = read_json_cached(&config_file());
    if data.as_object().is_some_and(|m| !m.is_empty()) {
        let mut merged = _default_config();
        if let (Some(dst), Some(src)) = (merged.as_object_mut(), data.as_object()) {
            for (sec, fields) in src {
                if let (Some(dm), Some(sm)) = (
                    dst.get_mut(sec).and_then(Value::as_object_mut),
                    fields.as_object(),
                ) {
                    for (k, v) in sm {
                        dm.insert(k.clone(), v.clone());
                    }
                } else {
                    dst.insert(sec.clone(), fields.clone());
                }
            }
        }
        return Ok(merged);
    }
    update_json(&config_file(), None, |current| {
        if !current.is_object() {
            *current = _default_config();
            return Mutate::Modified;
        }
        match current.as_object_mut() {
            Some(m) => {
                if _fill_defaults(m) {
                    return Mutate::Modified;
                }
                Mutate::NoWrite
            }
            None => Mutate::NoWrite,
        }
    })
}

/// 保存 config.json（深度合并）；模块配置不经此通道（前端走 set_*_config）。
pub fn save_config(data: &Value) -> io::Result<Value> {
    let mut data = data.clone();
    if !data.is_object() {
        // 非 dict 入参：Python 直接抛错，此处降级空合并（仅病态输入）
        data = json!({});
    }

    update_config(move |current| {
        let data_map = data.as_object().expect("已检查 object");
        for (sec, fields) in data_map {
            if fields.is_object() {
                if !current.get(sec).is_some_and(Value::is_object) {
                    current.insert(sec.clone(), json!({}));
                }
                if let (Some(dst), Some(src)) = (
                    current.get_mut(sec).and_then(Value::as_object_mut),
                    fields.as_object(),
                ) {
                    for (k, v) in src {
                        dst.insert(k.clone(), v.clone());
                    }
                }
            } else {
                current.insert(sec.clone(), fields.clone());
            }
        }
        Mutate::Modified
    })?;
    Ok(json!({"ok": true}))
}

/// 原子读-改-写 config.json（对位 Python mutator 原地修改语义）。
pub fn update_config<F>(mutator: F) -> io::Result<Value>
where
    F: FnOnce(&mut Map<String, Value>) -> Mutate,
{
    update_json(&config_file(), None, |current| {
        let m = coerce_object_mut(current, _default_config());
        _fill_defaults(m);
        mutator(m)
    })
}

// ═══ 试验模块配置（独立文件 _workspace/<模块>/config.json） ════

/// tagger 模块配置默认值（文件缺失/损坏时的兜底；backend/precision 为内部状态键）。
fn _tagger_defaults() -> Value {
    json!({
        "enabled": false,
        "integration": false,
        "threshold": 0.75,
        "general_count": 15,
        "backend": "trt",
        "precision": "",
    })
}

/// transcribe 模块配置默认值（文件缺失/损坏时的兜底）。
fn _transcribe_defaults() -> Value {
    json!({
        "enabled": false,
        "model": "whisper-turbo",
        "inject_model": "sensevoice",
        "workers": 2,
        "max_chars": 2000,
        "inject_timestamps": false,
        "integration": true,
    })
}

/// 读取 tagger 模块配置（缺失/损坏返回默认值；schema 外遗留键丢弃）。
pub fn load_tagger_config() -> Value {
    let data = read_json_cached(&tagger_config_file());
    let mut merged = _tagger_defaults();
    if let (Some(m), Some(d)) = (merged.as_object_mut(), data.as_object()) {
        for (k, v) in d {
            if m.contains_key(k) {
                m.insert(k.clone(), v.clone());
            }
        }
    }
    merged
}

/// 原子读-改-写 tagger 模块配置（与 config.json 同一全局锁互斥）。
pub fn update_tagger_config<F>(mutator: F) -> io::Result<Value>
where
    F: FnOnce(&mut Map<String, Value>) -> Mutate,
{
    update_json(&tagger_config_file(), Some(_empty_object), |current| {
        if !current.is_object() {
            *current = json!({});
        }
        let mut merged = _tagger_defaults();
        if let (Some(m), Some(c)) = (merged.as_object_mut(), current.as_object()) {
            for (k, v) in c {
                if m.contains_key(k) {
                    m.insert(k.clone(), v.clone());
                }
            }
        }
        let r = {
            let m = merged.as_object_mut().expect("defaults 为 object");
            mutator(m)
        };
        if r == Mutate::Modified {
            // Modified 才写回；NoWrite 对位 Python NO_WRITE 哨兵
            *current = merged;
        }
        r
    })
}

/// 读取语音转录模块配置（缺失/损坏返回默认值；schema 过滤只留默认集内键）。
pub fn load_transcribe_config() -> Value {
    let data = read_json_cached(&transcribe_config_file());
    let mut merged = _transcribe_defaults();
    if let (Some(m), Some(d)) = (merged.as_object_mut(), data.as_object()) {
        for (k, v) in d {
            if m.contains_key(k) {
                m.insert(k.clone(), v.clone());
            }
        }
    }
    merged
}

/// 原子读-改-写 transcribe 模块配置（mutator 可原地修改后返回 `Mutate::Modified`）。
pub fn update_transcribe_config<F>(mutator: F) -> io::Result<Value>
where
    F: FnOnce(&mut Map<String, Value>) -> Mutate,
{
    update_json(&transcribe_config_file(), Some(_empty_object), |current| {
        if !current.is_object() {
            *current = json!({});
        }
        let mut merged = _transcribe_defaults();
        if let (Some(m), Some(c)) = (merged.as_object_mut(), current.as_object()) {
            for (k, v) in c {
                if m.contains_key(k) {
                    m.insert(k.clone(), v.clone());
                }
            }
        }
        let r = {
            let m = merged.as_object_mut().expect("defaults 为 object");
            mutator(m)
        };
        if r == Mutate::Modified {
            *current = merged;
        }
        r
    })
}

/// 读取 llama 全局运行参数与偏好（mtime 缓存，只读快照，写走 update_*）。
pub fn load_llama_config() -> Value {
    read_json_cached(&llama_config_file())
}

/// 原子读-改-写 llama 全局配置（不做 dict 兜底，current 原样透传）。
pub fn update_llama_config<F>(mutator: F) -> io::Result<Value>
where
    F: FnOnce(&mut Value) -> Mutate,
{
    update_json(&llama_config_file(), Some(_empty_object), |current| {
        mutator(current)
    })
}

/// 读取每个模型一套运行参数：{模型路径: {ctx, ngl, ...}}（mtime 缓存，只读快照）。
pub fn load_llama_model_configs() -> Value {
    read_json_cached(&llama_model_configs_file())
}

/// 原子读-改-写 per-model 配置（与 config.json 同一全局锁互斥）。
pub fn update_llama_model_configs<F>(mutator: F) -> io::Result<Value>
where
    F: FnOnce(&mut Value) -> Mutate,
{
    update_json(
        &llama_model_configs_file(),
        Some(_empty_object),
        |current| mutator(current),
    )
}
