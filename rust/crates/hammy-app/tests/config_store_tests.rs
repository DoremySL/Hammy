//! config_store 集成测试（Python 侧无对应测试文件，按移植语义自写；
//! 键序/真值参考值取自 Python 真值源 config_store.py）。
//!
//! 覆盖：默认值填充（缺失段补全、键序契约）、损坏文件备份 .bak 回退默认、
//! save_config 深合并不丢未提及键、experimental 段原样落盘（0.3.1 起模块
//! 配置经 set_tagger_config / set_transcribe_config 直接写模块文件）。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use serde_json::{json, Value};

use hammy_app::services::config_store;
use hammy_app::services::workspace_paths;

// ═══ 测试环境（与 workspace_store_tests.rs 同款，测试二进制相互独立） ════

static SEQ: AtomicUsize = AtomicUsize::new(0);
static TEST_LOCK: Mutex<()> = Mutex::new(());

struct TempWs(PathBuf);

impl TempWs {
    fn root(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempWs {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn setup(tag: &str) -> (MutexGuard<'static, ()>, TempWs) {
    let guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let uniq = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let root = std::env::temp_dir().join(format!(
        "hammy_app_cfg_test_{tag}_{}_{}_{}",
        std::process::id(),
        uniq,
        SEQ.fetch_add(1, Ordering::SeqCst),
    ));
    fs::create_dir_all(&root).unwrap();
    workspace_paths::set_workspace_root_for_tests(root.clone());
    hammy_app::services::workspace_store::reset_for_tests();
    (guard, TempWs(root))
}

fn read_file(path: &Path) -> String {
    fs::read_to_string(path).unwrap()
}

fn parse_file(path: &Path) -> Value {
    serde_json::from_str(&read_file(path)).unwrap()
}

fn top_keys(v: &Value) -> Vec<&str> {
    v.as_object().unwrap().keys().map(|s| s.as_str()).collect()
}

// ═══ 默认值填充与键序 ══════════════════════════════════════════

#[test]
fn test_load_config_missing_file_writes_defaults_in_order() {
    let (_g, ws) = setup("cfg_missing_defaults");
    let cfg = config_store::load_config().unwrap();

    // 路径 seam：config.json 落在重定向后的 workspace 根内
    assert!(workspace_paths::config_file().starts_with(ws.root()));

    // 键序 = Python _default_config 字面量序（preserve_order 契约）；
    // Rust 侧扩展开关追加在末尾
    assert_eq!(
        top_keys(&cfg),
        vec![
            "ai",
            "video",
            "naming",
            "active_prompt_id",
            "theme",
            "nfo_auto_export",
            "animation_enabled",
            "experimental",
            "debug_log",
            "force_managed_python",
        ]
    );
    // Rust 侧扩展开关默认关闭
    assert_eq!(cfg["force_managed_python"], json!(false));
    assert_eq!(
        top_keys(&cfg["ai"]),
        vec![
            "model",
            "base_url",
            "api_key",
            "max_tokens",
            "temperature",
            "top_p",
            "retry_times",
            "ai_timeout",
            "ai_workers",
            "enforce_json_mode",
        ]
    );
    assert_eq!(cfg["ai"]["model"], json!("model"));
    assert_eq!(cfg["ai"]["base_url"], json!("http://localhost:8080/v1"));
    assert_eq!(cfg["naming"]["naming_mode"], json!("date"));

    // 缺失文件 → 默认配置已原子落盘
    let on_disk = parse_file(&workspace_paths::config_file());
    assert_eq!(on_disk["ai"]["model"], json!("model"));

    // 第二次 load 走 NO_WRITE：文件字节不变
    let before = read_file(&workspace_paths::config_file());
    config_store::load_config().unwrap();
    assert_eq!(before, read_file(&workspace_paths::config_file()));
}

#[test]
fn test_load_config_fills_missing_and_keeps_user_values() {
    let (_g, _ws) = setup("cfg_fill_partial");
    fs::write(
        workspace_paths::config_file(),
        r#"{"ai": {"model": "my-model", "temperature": 0.9}, "theme": "dark"}"#,
    )
    .unwrap();

    let cfg = config_store::load_config().unwrap();
    // 已有值保留
    assert_eq!(cfg["ai"]["model"], json!("my-model"));
    assert_eq!(cfg["ai"]["temperature"], json!(0.9));
    assert_eq!(cfg["theme"], json!("dark"));
    // 缺失段/键补全
    assert_eq!(cfg["ai"]["base_url"], json!("http://localhost:8080/v1"));
    assert_eq!(cfg["ai"]["max_tokens"], json!(3000));
    assert_eq!(cfg["video"]["sampling_points"], json!(11));
    assert_eq!(cfg["active_prompt_id"], json!("default"));
    assert_eq!(cfg["nfo_auto_export"], json!(false));
    // experimental 段保持空对象（0.3.1 起模块配置不再合成进此段）
    assert_eq!(cfg["experimental"], json!({}));
    assert_eq!(cfg["debug_log"], json!(false));

    // 键序：用户已有键保持在前，缺失键按默认值序追加（Python dict 插入序）
    assert_eq!(
        top_keys(&cfg),
        vec![
            "ai",
            "theme",
            "video",
            "naming",
            "active_prompt_id",
            "nfo_auto_export",
            "animation_enabled",
            "experimental",
            "debug_log",
            "force_managed_python",
        ]
    );
    assert_eq!(
        top_keys(&cfg["ai"]),
        vec![
            "model",
            "temperature",
            "base_url",
            "api_key",
            "max_tokens",
            "top_p",
            "retry_times",
            "ai_timeout",
            "ai_workers",
            "enforce_json_mode",
        ]
    );
}

// ═══ 损坏备份 ══════════════════════════════════════════════════

#[test]
fn test_corrupt_config_backed_up_and_defaults_written() {
    let (_g, _ws) = setup("cfg_corrupt");
    let cfg_path = workspace_paths::config_file();
    let bak = PathBuf::from(format!("{}.bak", cfg_path.to_string_lossy()));

    // JSON 解析失败 → 备份 .bak + 回退默认
    fs::write(&cfg_path, "{not json").unwrap();
    let cfg = config_store::load_config().unwrap();
    assert_eq!(cfg["ai"]["model"], json!("model"));
    assert!(bak.exists(), "损坏文件应备份为 .bak");
    assert_eq!(read_file(&bak), "{not json");
    let on_disk = parse_file(&cfg_path);
    assert_eq!(on_disk["ai"]["model"], json!("model"));

    // 非 dict JSON（数组）同样先备份再整体写默认（保留最新一份）
    fs::write(&cfg_path, "[1, 2, 3]").unwrap();
    let cfg = config_store::load_config().unwrap();
    assert_eq!(cfg["ai"]["model"], json!("model"));
    assert_eq!(read_file(&bak), "[1, 2, 3]");
}

// ═══ save_config 深合并 ════════════════════════════════════════

#[test]
fn test_save_config_deep_merge_keeps_other_keys() {
    let (_g, _ws) = setup("cfg_deep_merge");
    config_store::load_config().unwrap();

    config_store::save_config(&json!({"ai": {"temperature": 0.9}})).unwrap();
    let cfg = config_store::load_config().unwrap();
    assert_eq!(cfg["ai"]["temperature"], json!(0.9));
    // 未提及的键不丢
    assert_eq!(cfg["ai"]["model"], json!("model"));
    assert_eq!(cfg["ai"]["base_url"], json!("http://localhost:8080/v1"));
    assert_eq!(cfg["video"]["sampling_points"], json!(11));

    // 顶层标量键
    config_store::save_config(&json!({"theme": "dark"})).unwrap();
    let cfg = config_store::load_config().unwrap();
    assert_eq!(cfg["theme"], json!("dark"));
    assert_eq!(cfg["ai"]["temperature"], json!(0.9));

    // save_config 返回 {"ok": true}（前端契约）
    let r = config_store::save_config(&json!({"theme": "light"})).unwrap();
    assert_eq!(r, json!({"ok": true}));
}

// ═══ 模块配置提交端点（Python set_tagger_config / set_transcribe_config） ═══

#[test]
fn test_set_tagger_config_merges_into_module_file() {
    let (_g, _ws) = setup("cfg_set_tagger");
    let r = hammy_app::services::tagger::set_tagger_config(
        &json!({"enabled": true, "threshold": 0.8}),
    );
    assert_eq!(r, json!({"ok": true}));
    let cfg = config_store::load_tagger_config();
    assert_eq!(cfg["enabled"], json!(true));
    assert_eq!(cfg["threshold"], json!(0.8));
    // 未提交键保留默认
    assert_eq!(cfg["integration"], json!(false));
    assert_eq!(cfg["general_count"], json!(15));
}

#[test]
fn test_set_transcribe_config_merges_into_module_file() {
    let (_g, _ws) = setup("cfg_set_transcribe");
    let r = hammy_app::services::transcribe::set_transcribe_config(
        &json!({"enabled": true, "workers": 3}),
    );
    assert_eq!(r, json!({"ok": true}));
    let cfg = config_store::load_transcribe_config();
    assert_eq!(cfg["enabled"], json!(true));
    assert_eq!(cfg["workers"], json!(3));
    assert_eq!(cfg["model"], json!("whisper-turbo"));
    // 0.3.1 默认：集成开启、无 language 键
    assert_eq!(cfg["integration"], json!(true));
    assert_eq!(cfg.get("language"), None);
}

#[test]
fn test_set_module_config_empty_values_noop() {
    let (_g, _ws) = setup("cfg_set_mod_empty");
    let r = hammy_app::services::tagger::set_tagger_config(&Value::Null);
    assert_eq!(r, json!({"ok": true}));
    assert_eq!(config_store::load_tagger_config()["enabled"], json!(false));
}

// ═══ save_config 纯落盘（不再拆键路由模块文件） ══════════════

#[test]
fn test_save_config_experimental_rag_stays_in_config() {
    let (_g, _ws) = setup("cfg_exp_plain");
    config_store::load_config().unwrap();
    config_store::save_config(&json!({"experimental": {"rag_vec_enabled": true}})).unwrap();
    let raw = parse_file(&workspace_paths::config_file());
    assert_eq!(raw["experimental"], json!({"rag_vec_enabled": true}));
    // 模块文件不受影响
    assert!(!workspace_paths::tagger_config_file().exists());
    assert!(!workspace_paths::transcribe_config_file().exists());
}

#[test]
fn test_save_config_theme_only() {
    let (_g, _ws) = setup("cfg_theme_only");
    config_store::load_config().unwrap();
    config_store::save_config(&json!({"theme": "dark"})).unwrap();
    assert_eq!(
        parse_file(&workspace_paths::config_file())["theme"],
        json!("dark")
    );
}
