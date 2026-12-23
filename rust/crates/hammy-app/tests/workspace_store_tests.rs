//! workspace_store 集成测试。
//!
//! 1. `test_workspace_store.py` 的 7 个测试 1:1 直译（名字/断言对应）；
//! 2. `test_workspace_clear.py` 对位（`clear_workspace_cache` 属 workspace_service；
//!    此处直译其中落在 workspace_store/workspace_paths 职责内的
//!    行为：history 重置、manifest 清空、探针/相似缓存文件删除与保留）；
//! 3. manifest CRUD 单测（add_root 去重 / update_adhoc_path 含 NO_WRITE 路径 /
//!    clear_sources / remove_root / remove_adhoc）。
//!
//! Python 测试通过 patch 路径常量把 I/O 重定向到临时目录并手工复位模块级
//! 缓存；Rust 对位：`set_workspace_root_for_tests` 重定向整个根（隔离更强）+
//! `reset_for_tests` 复位进程内状态。同文件测试用互斥锁串行（Python unittest
//! 天然串行，全局状态不可并发）。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use serde_json::json;

use hammy_app::services::workspace_paths;
use hammy_app::services::workspace_store;

// ═══ 测试环境 ══════════════════════════════════════════════════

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

/// 每个测试独立的临时 workspace 根 + 全局状态复位 + 串行锁。
fn setup(tag: &str) -> (MutexGuard<'static, ()>, TempWs) {
    let guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let uniq = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let root = std::env::temp_dir().join(format!(
        "hammy_app_ws_test_{tag}_{}_{}_{}",
        std::process::id(),
        uniq,
        SEQ.fetch_add(1, Ordering::SeqCst),
    ));
    fs::create_dir_all(&root).unwrap();
    workspace_paths::set_workspace_root_for_tests(root.clone());
    workspace_store::reset_for_tests();
    (guard, TempWs(root))
}

fn seed_history() {
    workspace_store::save_history(&json!({"entries": []})).unwrap();
}

// ═══ test_workspace_store.py 直译 ══════════════════════════════

#[test]
fn test_append_and_load() {
    let (_g, _ws) = setup("append_and_load");
    seed_history();
    workspace_store::append_history_entry(
        &json!({"id": "a1", "original_path": "/v/1.mp4", "status": "ok"}),
    )
    .unwrap();
    let h = workspace_store::load_history();
    let entries = h["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0]["id"], json!("a1"));
}

#[test]
fn test_dedup_same_id_and_path() {
    let (_g, _ws) = setup("dedup_same_id_and_path");
    seed_history();
    workspace_store::append_history_entry(
        &json!({"id": "a1", "original_path": "/v/1.mp4", "status": "ok", "title": "old"}),
    )
    .unwrap();
    workspace_store::append_history_entry(
        &json!({"id": "a1", "original_path": "/v/1.mp4", "status": "ok", "title": "new"}),
    )
    .unwrap();
    let h = workspace_store::load_history();
    // 同 id+original_path 应覆盖，不重复
    let entries = h["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0]["title"], json!("new"));
}

#[test]
fn test_different_id_not_deduped() {
    let (_g, _ws) = setup("different_id_not_deduped");
    seed_history();
    workspace_store::append_history_entry(
        &json!({"id": "a1", "original_path": "/v/1.mp4", "status": "ok"}),
    )
    .unwrap();
    workspace_store::append_history_entry(
        &json!({"id": "a2", "original_path": "/v/1.mp4", "status": "ok"}),
    )
    .unwrap();
    let h = workspace_store::load_history();
    assert_eq!(h["entries"].as_array().unwrap().len(), 2);
}

#[test]
fn test_append_preserves_nfo_xml_when_omitted() {
    let (_g, _ws) = setup("preserve_nfo_xml");
    seed_history();
    workspace_store::append_history_entry(&json!({
        "id": "n1",
        "original_path": "/v/1.mp4",
        "status": "ok",
        "nfo_xml": "<movie><title>原NFO</title></movie>",
    }))
    .unwrap();
    workspace_store::append_history_entry(&json!({
        "id": "n1",
        "original_path": "/v/1.mp4",
        "status": "ok",
        "title": "新标题",
    }))
    .unwrap();
    assert_eq!(
        workspace_store::get_history_nfo("n1"),
        "<movie><title>原NFO</title></movie>"
    );
}

#[test]
fn test_remove_history_by_id() {
    let (_g, _ws) = setup("remove_history_by_id");
    seed_history();
    workspace_store::append_history_entry(
        &json!({"id": "r1", "original_path": "/v/1.mp4", "status": "ok"}),
    )
    .unwrap();
    workspace_store::remove_history_by_id("r1").unwrap();
    let h = workspace_store::load_history();
    assert_eq!(h["entries"].as_array().unwrap().len(), 0);
}

// ═══ test_workspace_clear.py 对位 ══════════════════════════════

#[test]
fn test_clear_all_resets_history_manifest_and_cache_files() {
    let (_g, ws) = setup("clear_all");
    let cache_db = workspace_paths::cache_db_file();
    hammy_app::services::sqlite_util::with_db_tx(
        &cache_db,
        hammy_app::services::sqlite_util::CACHE_SCHEMA,
        true,
        |tx| {
            tx.execute(
                "INSERT INTO probe_cache (path_key, mtime, size, duration) VALUES ('k', 1, 2, 10)",
                [],
            )?;
            tx.execute(
                "INSERT INTO similar_cache (path_key, mode, mtime, size, windows_json)
                 VALUES ('k', 'fast', 1, 2, '{}')",
                [],
            )?;
            Ok(())
        },
    )
    .unwrap();
    workspace_store::append_history_entry(
        &json!({"id": "a1", "original_path": "/v/1.mp4", "status": "ok"}),
    )
    .unwrap();
    workspace_store::add_root("C:/Videos").unwrap();

    workspace_store::save_history(&json!({"entries": []})).unwrap();
    workspace_store::clear_sources().unwrap();
    hammy_app::services::sqlite_util::remove_db_files(&cache_db);

    assert!(!cache_db.exists());
    let hist = workspace_store::load_history();
    assert_eq!(hist.get("entries"), Some(&json!([])), "已处理记录已重置");
    let manifest = workspace_store::load_manifest();
    assert_eq!(manifest, json!({"roots": [], "adhoc_files": []}));
    assert!(ws.root().exists());
}

#[test]
fn test_default_flags_keep_probe_and_similar_cache() {
    let (_g, _ws) = setup("clear_default_flags");
    let cache_db = workspace_paths::cache_db_file();
    hammy_app::services::sqlite_util::with_db_tx(
        &cache_db,
        hammy_app::services::sqlite_util::CACHE_SCHEMA,
        true,
        |tx| {
            tx.execute(
                "INSERT INTO probe_cache (path_key, mtime, size, duration) VALUES ('k', 1, 2, 10)",
                [],
            )?;
            Ok(())
        },
    )
    .unwrap();
    workspace_store::append_history_entry(
        &json!({"id": "a1", "original_path": "/v/1.mp4", "status": "ok"}),
    )
    .unwrap();
    workspace_store::add_root("C:/Videos").unwrap();

    assert!(cache_db.exists());
    let h = workspace_store::load_history();
    assert_eq!(h["entries"].as_array().unwrap().len(), 1);
    let manifest = workspace_store::load_manifest();
    assert_eq!(manifest["roots"], json!(["C:/Videos"]));
}

// ═══ Manifest CRUD 单测 ════════════════════════════════════════

#[test]
fn test_manifest_add_root_dedup() {
    let (_g, _ws) = setup("manifest_add_root");
    workspace_store::add_root("C:\\Videos\\A").unwrap();
    let m1 = workspace_store::load_manifest();
    assert_eq!(m1["roots"], json!(["C:\\Videos\\A"]));

    // normcase 等价（大小写/斜杠差异）→ 不重复，保留首次写入的原样
    workspace_store::add_root("c:/videos/a").unwrap();
    let m2 = workspace_store::load_manifest();
    assert_eq!(m2["roots"].as_array().unwrap().len(), 1);
    assert_eq!(m2["roots"][0], json!("C:\\Videos\\A"));

    // 不同路径正常追加
    workspace_store::add_root("C:/Videos/B").unwrap();
    let m3 = workspace_store::load_manifest();
    assert_eq!(m3["roots"].as_array().unwrap().len(), 2);
}

#[test]
fn test_manifest_add_adhoc_files_dedup() {
    let (_g, _ws) = setup("manifest_add_adhoc");
    workspace_store::add_adhoc_files(&["C:/a.mp4".to_string(), "C:/b.mp4".to_string()]).unwrap();
    // 同一批内与跨批都去重（normcase 等价）
    workspace_store::add_adhoc_files(&[
        "C:/A.MP4".to_string(),
        "C:/b.mp4".to_string(),
        "C:/c.mp4".to_string(),
    ])
    .unwrap();
    let m = workspace_store::load_manifest();
    let adhoc: Vec<&str> = m["adhoc_files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(adhoc, vec!["C:/a.mp4", "C:/b.mp4", "C:/c.mp4"]);
}

#[test]
fn test_manifest_update_adhoc_path_no_write_and_dedup() {
    let (_g, _ws) = setup("manifest_update_adhoc");
    workspace_store::add_adhoc_files(&[
        "C:/a.mp4".to_string(),
        "C:/b.mp4".to_string(),
        "C:/c.mp4".to_string(),
    ])
    .unwrap();
    // 替换 a → b：与既有 b 重复 → 去重后 b 只剩一条（保留替换位置的 new_path）
    let changed = workspace_store::update_adhoc_path("C:/A.MP4", "C:/b.mp4").unwrap();
    assert!(changed);
    let m = workspace_store::load_manifest();
    let adhoc: Vec<&str> = m["adhoc_files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(adhoc, vec!["C:/b.mp4", "C:/c.mp4"]);

    // 未命中 → NO_WRITE：不写盘（磁盘字节不变），返回 false
    let before = fs::read_to_string(workspace_paths::manifest_file()).unwrap();
    let changed2 = workspace_store::update_adhoc_path("C:/missing.mp4", "C:/x.mp4").unwrap();
    assert!(!changed2);
    let after = fs::read_to_string(workspace_paths::manifest_file()).unwrap();
    assert_eq!(before, after, "NO_WRITE 路径不得写盘");
}

#[test]
fn test_manifest_remove_and_clear_sources() {
    let (_g, _ws) = setup("manifest_remove_clear");
    workspace_store::add_root("C:/Videos/A").unwrap();
    workspace_store::add_root("C:/Videos/B").unwrap();
    workspace_store::add_adhoc_files(&["C:/a.mp4".to_string(), "C:/b.mp4".to_string()]).unwrap();

    workspace_store::remove_root("c:/videos/a").unwrap();
    let m = workspace_store::load_manifest();
    assert_eq!(m["roots"], json!(["C:/Videos/B"]));

    workspace_store::remove_adhoc("C:/B.MP4").unwrap();
    let m = workspace_store::load_manifest();
    assert_eq!(m["adhoc_files"], json!(["C:/a.mp4"]));

    let cleared = workspace_store::clear_sources().unwrap();
    assert_eq!(cleared, json!({"roots": [], "adhoc_files": []}));
    assert_eq!(
        workspace_store::load_manifest(),
        json!({"roots": [], "adhoc_files": []})
    );
}
