//! llama_integration — 本地推理集成（Python gui_app/llama_integration.py 对位）。

use serde_json::Value;

use hammy_engine::utils::safe_int;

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

/// 构建本地 llama-server 的 OpenAI 兼容覆盖参数。
pub fn build_override(host: &str, port: i64, parallel: i64) -> Value {
    let host = local_host(host);
    serde_json::json!({
        "model": DEFAULT_MODEL,
        "api_key": DEFAULT_API_KEY,
        "base_url": format!("http://{host}:{port}/v1"),
        "ai_workers": parallel.max(1),
    })
}

/// 集成激活时返回 {model, base_url, api_key, ai_workers} 覆盖值；未激活 None。
pub fn ai_override() -> Option<Value> {
    if !is_active() {
        return None;
    }
    let llama = config_store::load_llama_config();
    let defaults = crate::services::llama_cpp::defaults();
    let last_model = llama
        .get("last_model")
        .and_then(Value::as_str)
        .unwrap_or("");
    let model_cfg = crate::services::llama_cpp::model_cfg_by_path(
        &config_store::load_llama_model_configs(),
        last_model,
    )
    .cloned()
    .unwrap_or(Value::Null);
    let default_host = defaults
        .get("host")
        .and_then(Value::as_str)
        .unwrap_or("127.0.0.1");
    let default_port = defaults.get("port").map(|v| safe_int(v, 8080)).unwrap_or(8080);
    let default_workers = defaults
        .get("parallel")
        .map(|v| safe_int(v, 4))
        .unwrap_or(4)
        .max(1);
    let host = model_cfg
        .get("host")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_host);
    let port = model_cfg
        .get("port")
        .map(|v| safe_int(v, 0))
        .filter(|&n| n != 0)
        .unwrap_or(default_port);
    let workers = model_cfg
        .get("parallel")
        .filter(|v| py_flag(Some(v)))
        .map(|v| safe_int(v, default_workers))
        .unwrap_or(default_workers)
        .max(1);
    Some(build_override(host, port, workers))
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
                   "last_model": "m1"}),
        );
        std::fs::write(
            ws.join("llama").join("model_configs.json"),
            json!({"m1": {"host": "0.0.0.0", "port": 9091, "parallel": 3}}).to_string(),
        )
        .unwrap();

        let ov = ai_override().expect("激活时应返回覆盖值");
        assert_eq!(ov["model"], "model");
        assert_eq!(ov["api_key"], "not-needed");
        assert_eq!(ov["base_url"], "http://127.0.0.1:9091/v1");
        assert_eq!(ov["ai_workers"], 3);
    }
}
