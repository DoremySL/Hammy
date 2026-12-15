//! llama_integration — 本地推理集成（Python gui_app/llama_integration.py 对位）。

use serde_json::Value;

use crate::services::config_store;

/// Python: `DEFAULT_MODEL = "model"`（llama-server 接受任意 model 名）
pub const DEFAULT_MODEL: &str = "model";
/// Python: `DEFAULT_API_KEY = "not-needed"`（本地服务不校验密钥）
pub const DEFAULT_API_KEY: &str = "not-needed";

pub use super::llama_cpp::{llama_dir, local_host, EXE_NAME};

fn py_flag(v: Option<&Value>) -> bool {
    // Python 对位 truthy：1/1.0/非空串为真，0/""/null/缺失为假
    match v {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Some(Value::String(s)) => !s.is_empty(),
        None | Some(Value::Null) => false,
        Some(_) => true,
    }
}

/// 集成是否生效：llama 启用 + 集成开关 + 已安装（Python `is_active()` 对位）。
pub fn is_active() -> bool {
    let llama = config_store::load_llama_config();
    if !py_flag(llama.get("enabled")) {
        return false;
    }
    if !py_flag(llama.get("integrate")) {
        return false;
    }
    // 未安装 → 未激活（可插拔）
    llama_dir().join(EXE_NAME).is_file()
}

/// 集成激活时返回 {model, base_url, api_key, ai_workers} 覆盖值；未激活 None。
pub fn ai_override() -> Option<Value> {
    if !is_active() {
        return None;
    }
    let llama = config_store::load_llama_config();
    let llama = if llama.is_object() {
        llama
    } else {
        Value::Null
    };
    // Python 对位 last_model or model
    let last_model = llama
        .get("last_model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| llama.get("model").and_then(Value::as_str))
        .unwrap_or("")
        .to_string();
    let model_cfg = crate::services::llama_cpp::model_cfg_by_path(
        &config_store::load_llama_model_configs(),
        &last_model,
    )
    .cloned()
    .unwrap_or(Value::Null);
    let host = {
        // Python 对位 model_cfg.get("host") or llama.get("host") or "127.0.0.1"
        let pick = |src: &Value| -> String {
            src.get("host")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("")
                .to_string()
        };
        let raw = pick(&model_cfg);
        let raw = if raw.is_empty() { pick(&llama) } else { raw };
        local_host(if raw.is_empty() { "127.0.0.1" } else { &raw })
    };
    // Python 对位 model_cfg.get("port") or llama.get("port") or 8080
    let pick_port = |src: &Value| -> Option<i64> {
        let n = py_int(src.get("port")?, 0);
        (n != 0).then_some(n)
    };
    let port: i64 = pick_port(&model_cfg)
        .or_else(|| pick_port(&llama))
        .unwrap_or(8080);
    // Python 对位 max(1, int(model_cfg.get("parallel") or llama.get("parallel") or DEFAULTS["parallel"]))
    let model_par = model_cfg.get("parallel");
    let chosen = if py_flag(model_par) {
        model_par
    } else if py_flag(llama.get("parallel")) {
        llama.get("parallel")
    } else {
        None
    };
    // int() 失败回落默认 parallel（Python except (TypeError, ValueError)）
    let default_workers = crate::services::llama_cpp::defaults()
        .get("parallel")
        .map(|v| py_int(v, 4))
        .unwrap_or(4)
        .max(1);
    let workers = chosen
        .map(|v| py_int(v, default_workers))
        .unwrap_or(default_workers)
        .max(1);
    Some(serde_json::json!({
        "model": DEFAULT_MODEL,
        "api_key": DEFAULT_API_KEY,
        "base_url": format!("http://{host}:{port}/v1"),
        "ai_workers": workers,
    }))
}

/// Python `int(v)` 容错（TypeError/ValueError → default）。
fn py_int(v: &Value, default: i64) -> i64 {
    match v {
        Value::Number(n) => n
            .as_i64()
            .or_else(|| n.as_f64().map(|f| f as i64))
            .unwrap_or(default),
        Value::String(s) => s.trim().parse::<i64>().unwrap_or(default),
        _ => default,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn set_roots(ws: std::path::PathBuf, app: std::path::PathBuf) {
        crate::services::workspace_paths::set_workspace_root_for_tests(ws);
        crate::services::workspace_store::reset_for_tests();
        crate::services::env::set_app_root_for_tests(app);
    }

    #[test]
    fn local_host_normalizes_listeners() {
        assert_eq!(local_host("0.0.0.0"), "127.0.0.1");
        assert_eq!(local_host("::"), "127.0.0.1");
        assert_eq!(local_host(""), "127.0.0.1");
        assert_eq!(local_host("192.168.1.5"), "192.168.1.5");
    }

    fn temp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hammy_{name}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// 写 llama 模块配置文件并失效读缓存（load_llama_config 走 mtime 缓存）。
    fn write_llama(ws: &std::path::Path, cfg: serde_json::Value) {
        std::fs::create_dir_all(ws.join("llama")).unwrap();
        std::fs::write(ws.join("llama").join("config.json"), cfg.to_string()).unwrap();
        crate::services::workspace_store::reset_for_tests();
    }

    #[test]
    fn inactive_without_flags() {
        let _g = crate::services::test_util::test_lock();
        let ws = temp("llama_int_inactive_ws");
        set_roots(ws.clone(), temp("llama_int_inactive_app"));
        write_llama(&ws, json!({"integrate": true}));
        assert!(!is_active());
        assert!(ai_override().is_none());
        write_llama(&ws, json!({"enabled": false, "integrate": true}));
        assert!(!is_active());
        write_llama(&ws, json!({"enabled": true, "integrate": false}));
        assert!(!is_active());
    }

    #[test]
    fn inactive_without_exe() {
        let _g = crate::services::test_util::test_lock();
        let ws = temp("llama_int_noexe_ws");
        set_roots(ws.clone(), temp("llama_int_noexe_app"));
        write_llama(&ws, json!({"enabled": true, "integrate": true}));
        assert!(!is_active());
        assert!(ai_override().is_none());
    }

    #[test]
    fn active_returns_override_from_llama_config() {
        let _g = crate::services::test_util::test_lock();
        let ws = temp("llama_int_active_ws");
        let app = temp("llama_int_active_app");
        set_roots(ws.clone(), app.clone());
        std::fs::create_dir_all(app.join("llama.cpp")).unwrap();
        std::fs::write(app.join("llama.cpp").join(EXE_NAME), b"exe").unwrap();
        write_llama(
            &ws,
            json!({"enabled": true, "integrate": true, "host": "0.0.0.0", "port": 9090,
                   "parallel": 3, "last_model": "m1"}),
        );
        std::fs::write(
            ws.join("llama").join("model_configs.json"),
            json!({"m1": {"host": "0.0.0.0", "port": 9091}}).to_string(),
        )
        .unwrap();

        let ov = ai_override().expect("激活时应返回覆盖值");
        assert_eq!(ov["model"], "model");
        assert_eq!(ov["api_key"], "not-needed");
        assert_eq!(ov["base_url"], "http://127.0.0.1:9091/v1");
        assert_eq!(ov["ai_workers"], 3);
    }
}
