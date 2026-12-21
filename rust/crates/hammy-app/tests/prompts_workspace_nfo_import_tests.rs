//! prompts / workspace_service / nfo_import 集成测试。
//!
//! 1. Python `test_term_library.py` 全部 16 个测试 1:1 直译（名字/断言对应）；
//! 2. Python `test_workspace_service.py`（TestRemoveHistoryForPath 4 个）与
//!    `test_workspace_clear.py`（TestClearWorkspaceCache 2 个）1:1 直译；
//! 3. Python `test_nfo_import.py`（TestNfoImport 7 个）1:1 直译 + 损坏 NFO
//!    容错补充；
//! 4. Python 无对应测试文件的语义自写：预设 CRUD/激活切换/还原/对账/清理/统计。
//!
//! 环境隔离：`set_workspace_root_for_tests` 重定向 workspace 根 + `reset_for_tests`
//! 复位进程内状态（Python 测试 patch 路径常量 + 复位模块级缓存的对位）。
//! 本文件是**独立测试二进制**（cargo 按二进制串行运行），单文件内用 TEST_LOCK
//! 串行——避免与 hammy-app 单元测试二进制内 discovery/llama_integration 的
//! workspace root 全局 override 互相踩踏。纯函数测试（XML 解析器、thumb_time
//! 正则、顶层键数计数器）留在各模块 `#[cfg(test)]` 内联。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use serde_json::{json, Value};

use hammy_app::services::config_store::update_config;
use hammy_app::services::nfo_import;
use hammy_app::services::prompts::{
    build_prompt, delete_preset, get_active, get_preset, get_prompts_page, list_presets,
    load_term_library, normalize_disabled_groups, normalize_term_library_items, save_preset,
    save_term_library, set_active,
};
use hammy_app::services::workspace_paths;
use hammy_app::services::workspace_service::{
    clear_workspace_cache, find_cached_nfo, prune_missing_history, reconcile_history,
    remove_history_for_path, restore_video, restore_videos, workspace_stats,
};
use hammy_app::services::workspace_store;
use hammy_app::services::workspace_store::{append_history_entry, load_history};

// ═══ 测试环境 ══════════════════════════════════════════════════

static SEQ: AtomicUsize = AtomicUsize::new(0);
static TEST_LOCK: Mutex<()> = Mutex::new(());

struct TempWs(PathBuf);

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
        "hammy_app_svcint_test_{tag}_{}_{}_{}",
        std::process::id(),
        uniq,
        SEQ.fetch_add(1, Ordering::SeqCst),
    ));
    fs::create_dir_all(&root).unwrap();
    workspace_paths::set_workspace_root_for_tests(root.clone());
    workspace_store::reset_for_tests();
    (guard, TempWs(root))
}

/// Python setUp 的 `hist_file.write_text(json.dumps({"entries": []}))`。
fn seed_history() {
    fs::write(workspace_paths::history_file(), "{\"entries\": []}").unwrap();
}

fn read_disk() -> Value {
    serde_json::from_str(&fs::read_to_string(workspace_paths::history_file()).unwrap()).unwrap()
}

fn entries(v: &Value) -> &[Value] {
    v["entries"].as_array().map(|a| a.as_slice()).unwrap_or(&[])
}

fn entry_count() -> usize {
    load_history()["entries"]
        .as_array()
        .map(Vec::len)
        .unwrap_or(0)
}

// ═══ test_term_library.py 直译 ════════════════════════════════

/// TestNormalizePriorityItems::test_filter_and_strip
#[test]
fn priority_items_filter_and_strip() {
    let items = json!([
        {"keyword": " a ", "description": " d ", "related": " r1 , r2 ", "group": " g "},
        {"keyword": ""},
        "x",
        {"description": "no kw"},
    ]);
    assert_eq!(
        normalize_term_library_items(&items),
        json!([{"keyword": "a", "description": "d", "related": "r1 , r2", "group": "g"}])
    );
}

/// TestNormalizePriorityItems::test_missing_fields_default_empty
#[test]
fn priority_items_missing_fields_default_empty() {
    assert_eq!(
        normalize_term_library_items(&json!([{"keyword": "k"}])),
        json!([{"keyword": "k", "description": "", "related": "", "group": ""}])
    );
}

/// TestNormalizePriorityItems::test_non_list
#[test]
fn priority_items_non_list() {
    assert_eq!(normalize_term_library_items(&json!("nope")), json!([]));
}

/// TestNormalizeDisabledGroups::test_dedup_and_strip
#[test]
fn disabled_groups_dedup_and_strip() {
    assert_eq!(
        normalize_disabled_groups(&json!([" a ", "a", "", null, "b"])),
        json!(["a", "", "b"])
    );
}

/// TestNormalizeDisabledGroups::test_non_list
#[test]
fn disabled_groups_non_list() {
    assert_eq!(normalize_disabled_groups(&json!("a")), json!([]));
    assert_eq!(normalize_disabled_groups(&Value::Null), json!([]));
}

/// TestDisabledGroupsRoundtrip::test_roundtrip_keeps_live_groups
#[test]
fn roundtrip_keeps_live_groups() {
    let (_g, ws) = setup("pt_live_groups");
    let items = json!([{"keyword": "a", "group": "画质"}, {"keyword": "b", "group": ""}]);
    save_term_library(&items, &json!("enhanced"), Some(&json!(["画质", ""]))).unwrap();
    let disk: Value =
        serde_json::from_str(&fs::read_to_string(ws.0.join("term_library.json")).unwrap()).unwrap();
    assert_eq!(disk["disabled_groups"], json!(["画质", ""]));
    assert_eq!(load_term_library()["disabled_groups"], json!(["画质", ""]));
}

/// TestDisabledGroupsRoundtrip::test_stale_groups_pruned_on_save
#[test]
fn stale_groups_pruned_on_save() {
    let (_g, ws) = setup("pt_stale");
    let items = json!([{"keyword": "a", "group": "画质"}]);
    save_term_library(
        &items,
        &json!("enhanced"),
        Some(&json!(["画质", "已删组", ""])),
    )
    .unwrap();
    let disk: Value =
        serde_json::from_str(&fs::read_to_string(ws.0.join("term_library.json")).unwrap()).unwrap();
    assert_eq!(disk["disabled_groups"], json!(["画质"]));
    assert_eq!(load_term_library()["disabled_groups"], json!(["画质"]));
}

/// TestDisabledGroupsRoundtrip::test_default_param_empty
#[test]
fn disabled_groups_default_param_empty() {
    let (_g, ws) = setup("pt_dg_default");
    save_term_library(&json!([{"keyword": "a", "group": ""}]), &json!("on"), None).unwrap();
    let disk: Value =
        serde_json::from_str(&fs::read_to_string(ws.0.join("term_library.json")).unwrap()).unwrap();
    assert_eq!(disk["disabled_groups"], json!([]));
}

/// TestDisabledGroupsRoundtrip::test_load_legacy_file_without_field
#[test]
fn load_legacy_file_without_field() {
    let (_g, ws) = setup("pt_legacy");
    fs::write(
        ws.0.join("term_library.json"),
        r#"{"mode": "on", "items": [{"keyword": "a"}]}"#,
    )
    .unwrap();
    let loaded = load_term_library();
    assert_eq!(loaded["disabled_groups"], json!([]));
    assert_eq!(loaded["items"][0]["keyword"], json!("a"));
}

/// TestSaveLoadRoundtrip::test_roundtrip_on
#[test]
fn roundtrip_on() {
    let (_g, ws) = setup("pt_rt_on");
    save_term_library(
        &json!([{"keyword": "海边", "description": "海边的场景"}]),
        &json!("on"),
        None,
    )
    .unwrap();
    let disk: Value =
        serde_json::from_str(&fs::read_to_string(ws.0.join("term_library.json")).unwrap()).unwrap();
    assert_eq!(disk["mode"], json!("on"));
    let loaded = load_term_library();
    assert_eq!(loaded["mode"], json!("on"));
    assert_eq!(
        loaded["items"],
        json!([{"keyword": "海边", "description": "海边的场景", "related": "", "group": ""}])
    );
}

/// TestSaveLoadRoundtrip::test_roundtrip_new_fields
#[test]
fn roundtrip_new_fields() {
    let (_g, _ws) = setup("pt_rt_new");
    let items = json!([{
        "keyword": "4K", "description": "高分辨率",
        "related": "2160p UHD,超清", "group": "画质",
    }]);
    save_term_library(&items, &json!("enhanced"), None).unwrap();
    assert_eq!(load_term_library()["items"], items);
}

/// TestSaveLoadRoundtrip::test_roundtrip_enhanced / test_roundtrip_off
#[test]
fn roundtrip_enhanced_and_off() {
    let (_g, _ws) = setup("pt_rt_modes");
    for mode in ["enhanced", "off"] {
        save_term_library(&json!([]), &json!(mode), None).unwrap();
        let disk = load_term_library();
        assert_eq!(disk["mode"], json!(mode));
    }
}

/// TestSaveLoadRoundtrip::test_invalid_mode_saved_as_off
#[test]
fn invalid_mode_saved_as_off() {
    let (_g, _ws) = setup("pt_bad_mode");
    save_term_library(&json!([]), &json!("bogus"), None).unwrap();
    let loaded = load_term_library();
    assert_eq!(loaded["mode"], json!("off"));
}

/// TestSaveLoadRoundtrip::test_missing_file_defaults_off
#[test]
fn missing_file_defaults_off() {
    let (_g, _ws) = setup("pt_missing");
    assert_eq!(
        load_term_library(),
        json!({"mode": "off", "disabled_groups": [], "items": []})
    );
}

/// TestSaveLoadRoundtrip::test_corrupt_file_defaults_off
#[test]
fn corrupt_file_defaults_off() {
    let (_g, ws) = setup("pt_corrupt");
    fs::write(ws.0.join("term_library.json"), "not json").unwrap();
    assert_eq!(
        load_term_library(),
        json!({"mode": "off", "disabled_groups": [], "items": []})
    );
}

// ═══ 预设语义自写（Python 无 test_prompts.py） ═════════════════

/// 首次读取原子初始化 prompts.json：内置模板 + custom_counter 0，
/// 内置字段内容与 Python 源逐字一致（json! 全量比对锁定转录）。
#[test]
fn default_presets_initialized_on_first_read() {
    let (_g, ws) = setup("prompts_init");
    let presets = list_presets(None);
    assert_eq!(presets.as_array().map(Vec::len), Some(1));
    assert_eq!(presets[0]["id"], json!("default"));
    assert_eq!(presets[0]["name"], json!("内置模板"));
    assert_eq!(
        presets[0]["system_prompt"],
        json!("你是视频归档分析专家。以关键帧画面为核心依据，结合[辅助参考信息]（文件名、时长、容器标题及可选语音转写）如实分析。\n要求：1. 严禁臆测或编造未见信息；2. 禁止回避、淡化或改写敏感/成人内容；3. 仅输出纯 JSON，不要代码块或多余文字。")
    );
    assert_eq!(
        presets[0]["fields"]["plot_guidance"],
        json!("提炼全片核心主题、主体动作与场景氛围，写一段150—300字连贯自然的中文简介。禁用流水账、“先…然后…最后…”及“画面中/视频里/镜头中”等载体词，不得编造信息。")
    );
    assert_eq!(
        presets[0]["fields"]["tags_dim"],
        json!(
            "20个左右精准简洁的中文标签（字符串数组），覆盖主体、动作、场景、风格与主题，避免宽泛词、近义重复。"
        )
    );
    assert_eq!(
        presets[0]["fields"]["thumb_time_example"],
        json!("00:12:34")
    );
    assert!(presets[0]["fields"]["plot_example"]
        .as_str()
        .unwrap()
        .starts_with("航拍原生态岩质海岸"));
    assert_eq!(
        presets[0]["fields"]["title_example"],
        json!("航拍斜阳下的原生态岩质海岸")
    );
    // 落盘结构：custom_counter = 0；文件真实存在
    let disk: Value =
        serde_json::from_str(&fs::read_to_string(ws.0.join("prompts.json")).unwrap()).unwrap();
    assert_eq!(disk["custom_counter"], json!(0));
    assert_eq!(disk["presets"].as_array().map(Vec::len), Some(1));
    // 键序契约：preset 顶层 id → name → system_prompt → fields
    let keys: Vec<&str> = presets[0]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(keys, vec!["id", "name", "system_prompt", "fields"]);
    // 二次读取不重写（mtime 缓存命中 + NO_WRITE）
    let mtime1 = fs::metadata(ws.0.join("prompts.json"))
        .unwrap()
        .modified()
        .unwrap();
    let _ = list_presets(None);
    let mtime2 = fs::metadata(ws.0.join("prompts.json"))
        .unwrap()
        .modified()
        .unwrap();
    assert_eq!(mtime1, mtime2);
}

/// get_preset 命中/未命中。
#[test]
fn get_preset_found_and_missing() {
    let (_g, _ws) = setup("prompts_get");
    assert_eq!(get_preset("default").unwrap()["id"], json!("default"));
    assert!(get_preset("nope").is_none());
}

/// save_preset 新建分配 custom_N（计数递增）；id 键追加在对象末尾。
#[test]
fn save_new_preset_assigns_custom_id() {
    let (_g, ws) = setup("prompts_save_new");
    let r = save_preset(&json!({"name": "A", "system_prompt": "s"})).unwrap();
    assert_eq!(r, json!({"ok": true, "id": "custom_1"}));
    let r2 = save_preset(&json!({"name": "B", "system_prompt": "s"})).unwrap();
    assert_eq!(r2, json!({"ok": true, "id": "custom_2"}));
    let disk: Value =
        serde_json::from_str(&fs::read_to_string(ws.0.join("prompts.json")).unwrap()).unwrap();
    assert_eq!(disk["custom_counter"], json!(2));
    let arr = disk["presets"].as_array().unwrap();
    assert_eq!(arr.len(), 3);
    assert_eq!(arr[1]["name"], json!("A"));
    // Python: preset["id"] = pid 新键追加到末尾 → 键序 name → system_prompt → id
    let keys: Vec<&str> = arr[1]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(keys, vec!["name", "system_prompt", "id"]);
    assert_eq!(arr[1]["id"], json!("custom_1"));
}

/// save_preset 覆盖同 id 自定义模板（数量不变、字段替换）；未知 id 追加。
#[test]
fn save_existing_preset_overwrites() {
    let (_g, _ws) = setup("prompts_save_over");
    save_preset(&json!({"name": "C", "system_prompt": "s1"})).unwrap();
    let r = save_preset(&json!({"id": "custom_1", "name": "改", "system_prompt": "s2"})).unwrap();
    assert_eq!(r, json!({"ok": true, "id": "custom_1"}));
    let presets = list_presets(None);
    let arr = presets.as_array().unwrap();
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[1]["name"], json!("改"));
    assert_eq!(arr[1]["system_prompt"], json!("s2"));
    // 未知 id → 追加
    save_preset(&json!({"id": "external", "name": "X", "system_prompt": ""})).unwrap();
    assert_eq!(list_presets(None).as_array().unwrap().len(), 3);
}

/// delete_preset：default 与激活项拒绝（文案逐字），自定义项可删。
#[test]
fn delete_preset_guards_and_ok() {
    let (_g, _ws) = setup("prompts_del");
    save_preset(&json!({"name": "C", "system_prompt": ""})).unwrap(); // custom_1
    let r = delete_preset("default").unwrap();
    assert_eq!(r, json!({"ok": false, "error": "内置模板不允许删除"}));
    // 激活 custom_1 后删除被拒
    set_active("custom_1").unwrap();
    let r = delete_preset("custom_1").unwrap();
    assert_eq!(
        r,
        json!({"ok": false, "error": "已启用的模板不允许删除，请先启用其他模板"})
    );
    // 切回 default 后可删除
    set_active("default").unwrap();
    let r = delete_preset("custom_1").unwrap();
    assert_eq!(r, json!({"ok": true}));
    assert!(get_preset("custom_1").is_none());
}

/// set_active 与 config.json 联动；不存在的模板被拒（文案逐字）。
#[test]
fn set_active_updates_config() {
    let (_g, ws) = setup("prompts_active");
    save_preset(&json!({"name": "C", "system_prompt": ""})).unwrap();
    let r = set_active("custom_1").unwrap();
    assert_eq!(r, json!({"ok": true}));
    let cfg: Value =
        serde_json::from_str(&fs::read_to_string(ws.0.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg["active_prompt_id"], json!("custom_1"));
    let r = set_active("missing").unwrap();
    assert_eq!(r, json!({"ok": false, "error": "模板不存在"}));
}

/// get_active 默认回落：无 config → default 模板；use_example 默认 false。
#[test]
fn get_active_default_fallback() {
    let (_g, _ws) = setup("prompts_get_active");
    let active = get_active(false);
    assert_eq!(active["preset"]["id"], json!("default"));
    assert!(active["system_prompt"]
        .as_str()
        .unwrap()
        .starts_with("你是视频归档分析专家"));
    assert_eq!(active["use_example"], json!(false));
    assert!(active["prompt"]
        .as_str()
        .unwrap()
        .contains("仅返回纯 JSON 格式数据"));
    assert!(!active["prompt"].as_str().unwrap().contains("示例："));
    // 键序契约：preset → prompt → system_prompt → use_example
    let keys: Vec<&str> = active
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        vec!["preset", "prompt", "system_prompt", "use_example"]
    );
}

/// get_active use_example=true（经 config 写入）时 prompt 含示例段。
#[test]
fn get_active_use_example() {
    let (_g, _ws) = setup("prompts_use_example");
    update_config(|cfg| {
        cfg.insert("prompt_use_example".to_string(), json!(true));
        hammy_app::services::workspace_store::Mutate::Modified
    })
    .unwrap();
    let active = get_active(false);
    assert_eq!(active["use_example"], json!(true));
    let p = active["prompt"].as_str().unwrap();
    assert!(p.contains("\n\n示例：\n"));
    assert!(p.contains("\"plot\": \"航拍原生态岩质海岸，碧空如洗"));
}

/// get_active 激活 id 不存在时回落列表第一个（prompts.json 被外部清空的容错）。
#[test]
fn active_fallback_to_first_when_id_missing() {
    let (_g, _ws) = setup("prompts_fallback");
    update_config(|cfg| {
        cfg.insert("active_prompt_id".to_string(), json!("missing"));
        hammy_app::services::workspace_store::Mutate::Modified
    })
    .unwrap();
    let active = get_active(false);
    assert_eq!(active["preset"]["id"], json!("default"));
}

/// build_prompt 黄金串：结构层模板逐字节对位（头部/骨架/示例段/thumb_time）。
#[test]
fn build_prompt_golden() {
    let header = "仅返回纯 JSON 格式数据，不要包含 markdown 代码块标记或其他解释文字。\nJSON 结构如下（请严格按此顺序输出）：";
    let preset = json!({"fields": {"plot_guidance": "P", "tags_dim": "T", "title_guidance": "L"}});
    // 默认（含头部、无示例、无 thumb_time）
    assert_eq!(
        build_prompt(&preset, true, false, false, "zh"),
        format!(
            "{header}\n{{\n    \"plot\": \"P\",\n    \"tags\": [\"标签1\", \"标签2\", ...] (T),\n    \"title\": \"L\"\n}}"
        )
    );
    // include_header=False
    assert_eq!(
        build_prompt(&preset, false, false, false, "zh"),
        "{\n    \"plot\": \"P\",\n    \"tags\": [\"标签1\", \"标签2\", ...] (T),\n    \"title\": \"L\"\n}"
    );
    // tags_dim 为空 → 括号引导省略
    let no_dim = json!({"fields": {"plot_guidance": "P", "title_guidance": "L"}});
    assert_eq!(
        build_prompt(&no_dim, false, false, false, "zh"),
        "{\n    \"plot\": \"P\",\n    \"tags\": [\"标签1\", \"标签2\", ...],\n    \"title\": \"L\"\n}"
    );
    // with_thumb_time=True：thumb_time 字段内联在 title 之后
    assert!(build_prompt(&preset, false, true, false, "zh")
        .ends_with("\"title\": \"L\",\n    \"thumb_time\": \"\"\n}"));
    // use_example=True：空行 + 示例： + 示例骨架（tags_example 默认 '"标签1", "标签2"'）
    assert_eq!(
        build_prompt(&preset, true, false, true, "zh"),
        format!(
            "{header}\n{{\n    \"plot\": \"P\",\n    \"tags\": [\"标签1\", \"标签2\", ...] (T),\n    \"title\": \"L\"\n}}\n\n示例：\n{{\n    \"plot\": \"\",\n    \"tags\": [\"标签1\", \"标签2\"],\n    \"title\": \"\"\n}}"
        )
    );
    // with_thumb_time + use_example：示例段同样带 thumb_time
    assert!(build_prompt(&preset, false, true, true, "zh")
        .ends_with("\"title\": \"\",\n    \"thumb_time\": \"\"\n}"));
}

/// get_prompts_page 聚合：presets 与 active 同源。
#[test]
fn get_prompts_page_shape() {
    let (_g, _ws) = setup("prompts_page");
    let page = get_prompts_page();
    assert_eq!(page["presets"].as_array().map(Vec::len), Some(1));
    assert_eq!(page["active"]["preset"]["id"], json!("default"));
}

// ═══ test_workspace_service.py 直译（TestRemoveHistoryForPath） ══

/// test_removes_entry_by_new_path：命中 new_path → 条目删除、缩略图与
/// 缓存 NFO 清理（Python mock invalidate_thumbnail；Rust 用真实实现 +
/// 预置缩略图文件断言其被删除）。
#[test]
fn removes_entry_by_new_path() {
    let (_g, ws) = setup("svc_rm_hit");
    seed_history();
    append_history_entry(&json!({
        "id": "vid1", "original_path": "E:\\lib\\orig.mp4",
        "new_path": "E:\\lib\\new.mp4", "status": "ok",
    }))
    .unwrap();
    let nfo = ws.0.join("nfo").join("vid1.nfo");
    fs::create_dir_all(ws.0.join("nfo")).unwrap();
    fs::write(&nfo, "<movie/>").unwrap();
    let thumb = ws.0.join("thumbnails").join("vid1.jpg");
    fs::create_dir_all(ws.0.join("thumbnails")).unwrap();
    fs::write(&thumb, b"jpg").unwrap();

    assert!(remove_history_for_path("E:\\lib\\new.mp4").unwrap());
    assert!(entries(&read_disk()).is_empty());
    assert!(!nfo.exists());
    assert!(!thumb.exists());
}

/// test_original_path_copy_does_not_delete_entry：original_path 不命中。
#[test]
fn original_path_copy_does_not_delete_entry() {
    let (_g, ws) = setup("svc_rm_orig");
    seed_history();
    append_history_entry(&json!({
        "id": "vid1", "original_path": "E:\\lib\\orig.mp4",
        "new_path": "E:\\lib\\new.mp4", "status": "ok",
    }))
    .unwrap();
    let thumb = ws.0.join("thumbnails").join("vid1.jpg");
    fs::create_dir_all(ws.0.join("thumbnails")).unwrap();
    fs::write(&thumb, b"jpg").unwrap();

    // 去重移除的是 original_path 上的待处理副本
    assert!(!remove_history_for_path("E:\\lib\\orig.mp4").unwrap());
    let hist = read_disk();
    let es = entries(&hist);
    assert_eq!(es.len(), 1);
    assert_eq!(es[0]["id"], json!("vid1"));
    assert!(thumb.exists());
}

/// test_skipped_entry_matched_via_new_path：skipped 条目
/// new_path == original_path 也可命中。
#[test]
fn skipped_entry_matched_via_new_path() {
    let (_g, _ws) = setup("svc_rm_skipped");
    seed_history();
    append_history_entry(&json!({
        "id": "vid2", "original_path": "E:\\lib\\same.mp4",
        "new_path": "E:\\lib\\same.mp4", "status": "skipped",
    }))
    .unwrap();
    assert!(remove_history_for_path("E:\\lib\\same.mp4").unwrap());
    assert!(entries(&read_disk()).is_empty());
}

/// test_no_match_returns_false。
#[test]
fn no_match_returns_false() {
    let (_g, _ws) = setup("svc_rm_miss");
    seed_history();
    append_history_entry(&json!({
        "id": "vid1", "original_path": "E:\\lib\\orig.mp4",
        "new_path": "E:\\lib\\new.mp4", "status": "ok",
    }))
    .unwrap();
    assert!(!remove_history_for_path("E:\\elsewhere\\x.mp4").unwrap());
    assert_eq!(entries(&read_disk()).len(), 1);
}

// ═══ test_workspace_clear.py 直译（TestClearWorkspaceCache） ═══

fn seed_caches(root: &Path) -> (PathBuf, PathBuf) {
    let probe_file = root.join("probe_cache.json");
    let similar_file = root.join("similar_cache.json");
    fs::write(&probe_file, r#"{"k": {"mtime": 1, "size": 2}}"#).unwrap();
    fs::write(&similar_file, r#"{"k": {"mode": "fast"}}"#).unwrap();
    (probe_file, similar_file)
}

/// test_clear_all_clears_probe_and_similar_cache：与前端「清除全部」
/// 按钮的调用形态一致。Python 还断言 discovery 进程内热缓存清空与
/// flush 不回写——属 discovery 内部状态，Rust 侧归 discovery 自身测试。
#[test]
fn clear_all_clears_probe_and_similar_cache() {
    let (_g, ws) = setup("svc_clear_all");
    let (probe_file, similar_file) = seed_caches(&ws.0);
    let r = clear_workspace_cache(true, true, true, false, true, true).unwrap();
    assert_eq!(r["ok"], json!(true));
    assert_eq!(r["cleared"]["probe"], json!(true));
    assert_eq!(r["cleared"]["similar"], json!(true));
    assert_eq!(r["cleared"]["history"], json!(1));
    assert!(!probe_file.exists());
    assert!(!similar_file.exists());
    // 已处理记录已重置
    let hist = read_disk();
    assert!(entries(&hist).is_empty());
}

/// test_default_flags_keep_probe_and_similar_cache。
#[test]
fn default_flags_keep_probe_and_similar_cache() {
    let (_g, ws) = setup("svc_clear_keep");
    let (probe_file, similar_file) = seed_caches(&ws.0);
    let r = clear_workspace_cache(false, false, false, false, false, false).unwrap();
    assert_eq!(r["cleared"]["probe"], json!(false));
    assert_eq!(r["cleared"]["similar"], json!(false));
    assert!(probe_file.exists());
    assert!(similar_file.exists());
}

// ═══ workspace_service 语义自写（Python 无对应测试文件） ═══════

/// find_cached_nfo：命中/未命中。
#[test]
fn find_cached_nfo_cases() {
    let (_g, ws) = setup("svc_find_nfo");
    assert!(find_cached_nfo("vid1").is_none());
    fs::create_dir_all(ws.0.join("nfo")).unwrap();
    fs::write(ws.0.join("nfo").join("vid1.nfo"), "<movie/>").unwrap();
    let p = find_cached_nfo("vid1").unwrap();
    assert!(p.to_string_lossy().ends_with("vid1.nfo"));
}

/// restore_video：未找到记录 / 状态非法 / 文件名未变化。
#[test]
fn restore_video_early_returns() {
    let (_g, _ws) = setup("svc_restore_early");
    seed_history();
    let r = restore_video("nope").unwrap();
    assert_eq!(r, json!({"ok": false, "message": "未找到还原记录"}));

    append_history_entry(&json!({
        "id": "v1", "original_path": "C:\\a\\o.mp4",
        "new_path": "C:\\a\\n.mp4", "status": "error",
    }))
    .unwrap();
    let r = restore_video("v1").unwrap();
    assert_eq!(r["ok"], json!(false));
    assert_eq!(r["message"], json!("该视频状态为 error，无法还原"));

    // 文件名未变化 → 从已处理中移除（history 回到待处理）
    append_history_entry(&json!({
        "id": "v2", "original_path": "C:\\a\\same.mp4",
        "new_path": "C:\\a\\same.mp4", "status": "skipped",
    }))
    .unwrap();
    let r = restore_video("v2").unwrap();
    assert_eq!(
        r,
        json!({"ok": true, "message": "文件名未变化，已从已处理中移除"})
    );
    let hist = read_disk();
    assert_eq!(entries(&hist).len(), 1); // 只剩 v1
}

/// restore_video 完整还原：改名回原名、.srt 伴随文件回原名、
/// 已导出 NFO 与海报删除、manifest adhoc 路径回写、history 移除。
#[test]
fn restore_video_full_rename() {
    let (_g, ws) = setup("svc_restore_full");
    seed_history();
    let dir = ws.0.join("lib");
    fs::create_dir_all(&dir).unwrap();
    let new_path = dir.join("新名.mp4");
    let original_path = dir.join("原名.mp4");
    fs::write(&new_path, b"video").unwrap();
    fs::write(dir.join("新名.srt"), b"srt").unwrap();
    fs::write(dir.join("新名.nfo"), b"<movie/>").unwrap();
    fs::write(dir.join("新名-poster.jpg"), b"jpg").unwrap();
    // manifest adhoc 指向新名
    workspace_store::add_adhoc_files(&[new_path.to_string_lossy().into_owned()]).unwrap();

    append_history_entry(&json!({
        "id": "vid9",
        "original_path": original_path.to_string_lossy(),
        "new_path": new_path.to_string_lossy(),
        "status": "ok",
    }))
    .unwrap();

    let r = restore_video("vid9").unwrap();
    assert_eq!(r["ok"], json!(true));
    assert_eq!(r["message"], json!("已还原: 新名.mp4 → 原名.mp4"));
    assert_eq!(
        r["original_path"],
        json!(original_path.to_string_lossy().to_string())
    );
    assert!(original_path.exists());
    assert!(!new_path.exists());
    assert!(dir.join("原名.srt").exists());
    assert!(!dir.join("新名.srt").exists());
    assert!(!dir.join("新名.nfo").exists());
    assert!(!dir.join("新名-poster.jpg").exists());
    assert!(entries(&read_disk()).is_empty());
    // manifest adhoc 路径已回写为原名
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(workspace_paths::manifest_file()).unwrap())
            .unwrap();
    assert_eq!(
        manifest["adhoc_files"][0],
        json!(original_path.to_string_lossy().to_string())
    );
}

/// restore_video：新文件已不存在 / 原名已占用。
#[test]
fn restore_video_conflict_paths() {
    let (_g, ws) = setup("svc_restore_conflict");
    seed_history();
    let dir = ws.0.join("lib");
    fs::create_dir_all(&dir).unwrap();
    let original_path = dir.join("原名.mp4");
    fs::write(&original_path, b"keep").unwrap();
    append_history_entry(&json!({
        "id": "v1",
        "original_path": original_path.to_string_lossy(),
        "new_path": dir.join("gone.mp4").to_string_lossy(),
        "status": "ok",
    }))
    .unwrap();
    let r = restore_video("v1").unwrap();
    assert_eq!(r["ok"], json!(false));
    assert_eq!(
        r["message"],
        json!(format!(
            "新文件已不存在: {}",
            dir.join("gone.mp4").to_string_lossy()
        ))
    );

    // 原名已存在 → 跳过避免覆盖
    fs::write(dir.join("new.mp4"), b"video").unwrap();
    append_history_entry(&json!({
        "id": "v2",
        "original_path": original_path.to_string_lossy(),
        "new_path": dir.join("new.mp4").to_string_lossy(),
        "status": "ok",
    }))
    .unwrap();
    let r = restore_video("v2").unwrap();
    assert_eq!(r["ok"], json!(false));
    assert_eq!(
        r["message"],
        json!(format!(
            "原文件名已存在，跳过避免覆盖: {}",
            original_path.to_string_lossy()
        ))
    );
}

/// restore_videos：批量计数 + messages 截断到 10。
#[test]
fn restore_videos_counts_and_message_cap() {
    let (_g, _ws) = setup("svc_restore_batch");
    seed_history();
    for i in 0..12 {
        append_history_entry(&json!({
            "id": format!("bad{i}"),
            "original_path": format!("C:\\x\\o{i}.mp4"),
            "new_path": format!("C:\\x\\n{i}.mp4"),
            "status": "ok",
        }))
        .unwrap();
    }
    let vids: Vec<String> = (0..12).map(|i| format!("bad{i}")).collect();
    let r = restore_videos(&vids).unwrap();
    assert_eq!(r["ok"], json!(false));
    assert_eq!(r["ok_count"], json!(0));
    assert_eq!(r["failed_count"], json!(12));
    assert_eq!(r["messages"].as_array().map(Vec::len), Some(10));
    // 未找到记录也是 failed（ok=false），与 Python 一致
    let vids: Vec<String> = vec!["miss1".to_string(), "miss2".to_string()];
    let r = restore_videos(&vids).unwrap();
    assert_eq!(r["ok"], json!(false));
    assert_eq!(r["failed_count"], json!(2));
}

/// reconcile_history / prune_missing_history：缺失记录清理 + 缩略图/NFO 缓存联动。
#[test]
fn reconcile_and_prune_missing_history() {
    let (_g, ws) = setup("svc_prune");
    seed_history();
    let alive_path = ws.0.join("alive.mp4");
    fs::write(&alive_path, b"v").unwrap();
    append_history_entry(&json!({
        "id": "alive1",
        "original_path": "",
        "new_path": alive_path.to_string_lossy(),
        "status": "ok",
    }))
    .unwrap();
    append_history_entry(&json!({
        "id": "gone1",
        "original_path": "",
        "new_path": ws.0.join("missing.mp4").to_string_lossy(),
        "status": "ok",
    }))
    .unwrap();
    let nfo_dir_p = ws.0.join("nfo");
    let thumb_dir_p = ws.0.join("thumbnails");
    fs::create_dir_all(&nfo_dir_p).unwrap();
    fs::create_dir_all(&thumb_dir_p).unwrap();
    fs::write(thumb_dir_p.join("gone1.jpg"), b"t").unwrap();
    fs::write(thumb_dir_p.join("alive1.jpg"), b"t").unwrap();
    fs::write(nfo_dir_p.join("gone1.nfo"), b"n").unwrap();

    let rec = reconcile_history();
    assert_eq!(rec, json!({"total": 2, "alive": 1, "missing": 1}));

    let r = prune_missing_history().unwrap();
    assert_eq!(r, json!({"removed": 1, "thumbs": 1, "nfos": 1}));
    assert!(!thumb_dir_p.join("gone1.jpg").exists());
    assert!(thumb_dir_p.join("alive1.jpg").exists()); // 存活记录的缓存不动
    assert!(!nfo_dir_p.join("gone1.nfo").exists());
    let hist = read_disk();
    let es = entries(&hist);
    assert_eq!(es.len(), 1);
    assert_eq!(es[0]["id"], json!("alive1"));
}

/// workspace_stats 字段形态：thumb/nfo 目录计数与体积、probe JSON 顶层键数。
#[test]
fn workspace_stats_fields() {
    let (_g, ws) = setup("svc_stats");
    seed_history();
    let alive_path = ws.0.join("alive.mp4");
    fs::write(&alive_path, b"v").unwrap();
    append_history_entry(&json!({
        "id": "a1",
        "original_path": "",
        "new_path": alive_path.to_string_lossy(),
        "status": "ok",
    }))
    .unwrap();
    let thumb_dir_p = ws.0.join("thumbnails");
    let nfo_dir_p = ws.0.join("nfo");
    fs::create_dir_all(&thumb_dir_p).unwrap();
    fs::create_dir_all(&nfo_dir_p).unwrap();
    fs::write(thumb_dir_p.join("a1.jpg"), vec![0u8; 100]).unwrap();
    fs::write(nfo_dir_p.join("a1.nfo"), vec![0u8; 30]).unwrap();
    fs::write(ws.0.join("probe_cache.json"), r#"{"a": 1, "b": 2}"#).unwrap();

    let s = workspace_stats();
    assert_eq!(s["ok"], json!(true));
    assert_eq!(s["history_count"], json!(1));
    assert_eq!(s["missing_count"], json!(0));
    assert_eq!(s["thumb"], json!({"count": 1, "size": 100}));
    assert_eq!(s["nfo"], json!({"count": 1, "size": 30}));
    assert_eq!(s["probe"], json!({"count": 2, "size": 16}));
    assert_eq!(s["similar"], json!({"count": 0, "size": 0}));
}

/// clear_workspace_cache 各开关组合：thumbs/nfo 计数、manifest 重置。
#[test]
fn clear_workspace_cache_switches() {
    let (_g, ws) = setup("svc_clear_switches");
    seed_history();
    append_history_entry(&json!({
        "id": "a1", "original_path": "", "new_path": "C:\\x.mp4", "status": "ok",
    }))
    .unwrap();
    let thumb_dir_p = ws.0.join("thumbnails");
    let nfo_dir_p = ws.0.join("nfo");
    fs::create_dir_all(&thumb_dir_p).unwrap();
    fs::create_dir_all(&nfo_dir_p).unwrap();
    fs::write(thumb_dir_p.join("1.jpg"), b"t").unwrap();
    fs::write(thumb_dir_p.join("2.jpg"), b"t").unwrap();
    fs::create_dir_all(thumb_dir_p.join("sub")).unwrap(); // 子目录不计入
    fs::write(nfo_dir_p.join("1.nfo"), b"n").unwrap();
    workspace_store::add_root("C:\\src").unwrap();

    // 只清 thumbs（Python 默认全开；此处逐开关验证）
    let r = clear_workspace_cache(false, true, false, false, false, false).unwrap();
    assert_eq!(r["cleared"]["thumbs"], json!(2));
    assert!(thumb_dir_p.join("sub").exists()); // 目录保留
    assert_eq!(entries(&read_disk()).len(), 1);

    // manifest 开关
    let r = clear_workspace_cache(false, false, false, true, false, false).unwrap();
    assert_eq!(r["cleared"]["manifest"], json!(true));
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(workspace_paths::manifest_file()).unwrap())
            .unwrap();
    assert_eq!(manifest["roots"], json!([]));

    // history + nfo 开关
    let r = clear_workspace_cache(true, false, true, false, false, false).unwrap();
    assert_eq!(r["cleared"]["history"], json!(1));
    assert_eq!(r["cleared"]["nfo"], json!(1));
    assert!(entries(&read_disk()).is_empty());
}

/// build_prompt 原值语义：null 字段 str(None) = "None"（缺失才取默认）；
/// tags_dim 真值判断作用于原值（0 falsy → 不内联括号；truthy 数字 → " (5)"）。
#[test]
fn build_prompt_raw_value_semantics() {
    let preset = json!({"fields": {"plot_guidance": null, "tags_dim": 0, "title_guidance": "L"}});
    let p = build_prompt(&preset, false, false, false, "zh");
    assert!(p.contains("\"plot\": \"None\""));
    assert!(p.contains("...],\n"), "tags_dim=0 → falsy 原值 → 无括号段");
    assert!(p.contains("\"title\": \"L\""));
    let truthy_num = json!({"fields": {"tags_dim": 5}});
    assert!(build_prompt(&truthy_num, false, false, false, "zh").contains("] (5),"));
}

/// save_preset 原值 id：truthy 非字符串 id 作为更新键原样追加（Python
/// `if not pid` 真值链，未命中不改动 id）；falsy（0）按新建分配 custom_N。
#[test]
fn save_preset_raw_id_semantics() {
    let (_g, _ws) = setup("prompts_save_rawid");
    let r = save_preset(&json!({"id": 5, "name": "N", "system_prompt": ""})).unwrap();
    assert_eq!(r, json!({"ok": true, "id": 5}));
    let presets = list_presets(None);
    let arr = presets.as_array().unwrap();
    assert_eq!(arr.len(), 2, "内置 + 原样追加（id 保持 5）");
    assert_eq!(arr[1]["id"], json!(5));
    let r2 = save_preset(&json!({"id": 0, "name": "Z", "system_prompt": ""})).unwrap();
    assert_eq!(r2["id"], json!("custom_1"));
}

/// restore_video 原值语义：status=null → str(None)="None" 文案；
/// original_path=null → falsy → 「文件名未变化」分支。
#[test]
fn restore_video_null_fields_raw_semantics() {
    let (_g, _ws) = setup("svc_restore_null");
    seed_history();
    append_history_entry(&json!({"id": "n1", "status": null})).unwrap();
    let r = restore_video("n1").unwrap();
    assert_eq!(
        r,
        json!({"ok": false, "message": "该视频状态为 None，无法还原"})
    );

    append_history_entry(&json!({
        "id": "n2", "original_path": null,
        "new_path": "C:\\a\\n.mp4", "status": "ok",
    }))
    .unwrap();
    let r = restore_video("n2").unwrap();
    assert_eq!(
        r,
        json!({"ok": true, "message": "文件名未变化，已从已处理中移除"})
    );
}

// ═══ test_nfo_import.py 直译 ═══════════════════════════════════

/// Python 测试对位 `_make_nfo_xml`：经 engine 的 NFO writer 生成
/// 与 Python `_build_nfo_xml` 逐字节一致的 XML（含 hammy 标记块）。
fn make_nfo(dir: &Path, name: &str, status: &str, thumb_time: &str, original_name: &str) {
    let mut info = json!({
        "duration": 120.0,
        "size": 1000,
        "video": {"codec": "h264", "width": 1280, "height": 720, "duration": 120.0},
    });
    if !thumb_time.is_empty() {
        info["thumb_time"] = json!(thumb_time);
    }
    let target = hammy_engine::nfo::write_nfo(
        "C:/nonexistent/video.mp4",
        "标题",
        "剧情",
        &["t1".to_string(), "t2".to_string()],
        &info,
        original_name,
        Some(dir.to_string_lossy().as_ref()),
        Some(name),
        status,
    );
    assert!(!target.is_empty(), "NFO 生成失败");
}

fn write_nfo_file(dir: &Path, name: &str, status: &str, thumb_time: &str) {
    make_nfo(dir, name, status, thumb_time, "原始.mp4");
}

fn make_video(src: &Path, stem: &str, ext: &str) -> PathBuf {
    let v = src.join(format!("{stem}{ext}"));
    fs::write(&v, b"fake").unwrap();
    v
}

/// test_import_roundtrip：导入计数、history 条目字段、NFO 缓存落盘位置。
#[test]
fn import_roundtrip() {
    let (_g, ws) = setup("nfo_roundtrip");
    seed_history();
    let src = ws.0.join("src");
    fs::create_dir_all(&src).unwrap();
    let v = make_video(&src, "video", ".mp4");
    write_nfo_file(&src, "video.nfo", "ok", "00:01:30");
    let counts = nfo_import::import_from_sources(&[src.to_string_lossy().into_owned()]).unwrap();
    assert_eq!(counts["imported"], json!(1));
    let hist = load_history();
    let es = hist["entries"].as_array().unwrap();
    assert_eq!(es.len(), 1);
    let entry = &es[0];
    assert_eq!(
        entry["id"],
        json!(workspace_paths::stable_id(&v.to_string_lossy()))
    );
    assert_eq!(entry["new_path"], json!(v.to_string_lossy().to_string()));
    assert_eq!(entry["original_name"], json!("原始.mp4"));
    assert_eq!(
        entry["original_path"],
        json!(src.join("原始.mp4").to_string_lossy().to_string())
    );
    assert_eq!(entry["status"], json!("ok"));
    assert_eq!(entry["title"], json!("标题"));
    assert_eq!(entry["tags"], json!(["t1", "t2"]));
    assert_eq!(entry["info"]["duration"], json!(120));
    assert_eq!(entry["info"]["resolution"], json!("1280x720"));
    assert_eq!(entry["info"]["codec"], json!("h264"));
    assert_eq!(entry["thumb_time"], json!("00:01:30"));
    // NFO 缓存：<id>.nfo 落在 _workspace/nfo
    let cached = workspace_paths::nfo_dir().join(format!("{}.nfo", entry["id"].as_str().unwrap()));
    assert!(cached.exists());
}

/// test_reimport_idempotent。
#[test]
fn reimport_idempotent() {
    let (_g, ws) = setup("nfo_idempotent");
    seed_history();
    let src = ws.0.join("src");
    fs::create_dir_all(&src).unwrap();
    make_video(&src, "video", ".mp4");
    write_nfo_file(&src, "video.nfo", "ok", "");
    let src_str = src.to_string_lossy().into_owned();
    nfo_import::import_from_sources(std::slice::from_ref(&src_str)).unwrap();
    let counts = nfo_import::import_from_sources(&[src_str]).unwrap();
    assert_eq!(counts["imported"], json!(0));
    assert_eq!(counts["skipped_dup"], json!(1));
    assert_eq!(entry_count(), 1);
}

/// test_no_sibling_video。
#[test]
fn no_sibling_video() {
    let (_g, ws) = setup("nfo_no_video");
    seed_history();
    let src = ws.0.join("src");
    fs::create_dir_all(&src).unwrap();
    write_nfo_file(&src, "lonely.nfo", "ok", "");
    let counts = nfo_import::import_from_sources(&[src.to_string_lossy().into_owned()]).unwrap();
    assert_eq!(counts["skipped_no_video"], json!(1));
    assert_eq!(entry_count(), 0);
}

/// test_ambiguous_stem：同 stem 多视频 → 视而不导。
#[test]
fn ambiguous_stem() {
    let (_g, ws) = setup("nfo_ambiguous");
    seed_history();
    let src = ws.0.join("src");
    fs::create_dir_all(&src).unwrap();
    make_video(&src, "video", ".mp4");
    make_video(&src, "video", ".mkv");
    write_nfo_file(&src, "video.nfo", "ok", "");
    let counts = nfo_import::import_from_sources(&[src.to_string_lossy().into_owned()]).unwrap();
    assert_eq!(counts["skipped_no_video"], json!(1));
}

/// test_plain_nfo_ignored：无 hammy 标记 → skipped_bad。
#[test]
fn plain_nfo_ignored() {
    let (_g, ws) = setup("nfo_plain");
    seed_history();
    let src = ws.0.join("src");
    fs::create_dir_all(&src).unwrap();
    make_video(&src, "video", ".mp4");
    fs::write(
        src.join("video.nfo"),
        "<?xml version=\"1.0\" encoding=\"utf-8\"?><movie><title>x</title></movie>",
    )
    .unwrap();
    let counts = nfo_import::import_from_sources(&[src.to_string_lossy().into_owned()]).unwrap();
    assert_eq!(counts["skipped_bad"], json!(1));
    assert_eq!(entry_count(), 0);
}

/// test_adhoc_video_sibling_nfo：直接传视频文件路径 → 查同 stem 兄弟 NFO。
#[test]
fn adhoc_video_sibling_nfo() {
    let (_g, ws) = setup("nfo_adhoc");
    seed_history();
    let src = ws.0.join("src");
    fs::create_dir_all(&src).unwrap();
    let v = make_video(&src, "adhoc", ".mp4");
    write_nfo_file(&src, "adhoc.nfo", "ok", "");
    let counts = nfo_import::import_from_sources(&[v.to_string_lossy().into_owned()]).unwrap();
    assert_eq!(counts["imported"], json!(1));
}

/// test_existing_new_path_dedup：new_path 已在 history → skipped_dup。
#[test]
fn existing_new_path_dedup() {
    let (_g, ws) = setup("nfo_dedup");
    seed_history();
    let src = ws.0.join("src");
    fs::create_dir_all(&src).unwrap();
    let v = make_video(&src, "video", ".mp4");
    append_history_entry(&json!({
        "id": "other", "original_path": "E:\\elsewhere\\a.mp4",
        "new_path": v.to_string_lossy(), "status": "ok",
    }))
    .unwrap();
    write_nfo_file(&src, "video.nfo", "ok", "");
    let counts = nfo_import::import_from_sources(&[src.to_string_lossy().into_owned()]).unwrap();
    assert_eq!(counts["skipped_dup"], json!(1));
    assert_eq!(entry_count(), 1);
}

// ═══ 容错补充：损坏 NFO 容错路径 ═══════════════════

/// 损坏 NFO：非法 XML / 截断文件 / 版本不符 → skipped_bad，不影响其余导入。
#[test]
fn corrupt_nfo_tolerated() {
    let (_g, ws) = setup("nfo_corrupt");
    seed_history();
    let src = ws.0.join("src");
    fs::create_dir_all(&src).unwrap();
    make_video(&src, "good", ".mp4");
    make_video(&src, "bad1", ".mp4");
    make_video(&src, "bad2", ".mp4");
    make_video(&src, "bad3", ".mp4");
    write_nfo_file(&src, "good.nfo", "ok", "");
    // 非法 XML（有 hammy 字样但结构损坏）
    fs::write(src.join("bad1.nfo"), "<<<hammy><hammy version=\"1\">").unwrap();
    // 截断 XML（按 UTF-8 字符边界截半）：用 engine 生成完整 NFO 作为样本
    let full_path = hammy_engine::nfo::write_nfo(
        "C:/nonexistent/video.mp4",
        "标题",
        "剧情",
        &["t1".to_string(), "t2".to_string()],
        &json!({"duration": 120.0, "size": 1000,
                "video": {"codec": "h264", "width": 1280, "height": 720, "duration": 120.0}}),
        "原始.mp4",
        Some(src.to_string_lossy().as_ref()),
        Some("bad2.nfo"),
        "ok",
    );
    assert!(!full_path.is_empty());
    let full = fs::read_to_string(&full_path).unwrap();
    let mut cut = full.len() / 2;
    while !full.is_char_boundary(cut) {
        cut -= 1;
    }
    fs::write(src.join("bad2.nfo"), &full[..cut]).unwrap();
    // 有 hammy 标记但版本不符
    fs::write(
        src.join("bad3.nfo"),
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<movie><hammy version=\"9\"><status>ok</status></hammy></movie>",
    )
    .unwrap();
    let counts = nfo_import::import_from_sources(&[src.to_string_lossy().into_owned()]).unwrap();
    assert_eq!(counts["skipped_bad"], json!(3));
    assert_eq!(counts["imported"], json!(1));
    assert_eq!(entry_count(), 1);
}

/// UTF-8 BOM 的 NFO（如记事本手改）：expat 识别剥除 BOM → 可导入。
#[test]
fn bom_nfo_imported() {
    let (_g, ws) = setup("nfo_bom");
    seed_history();
    let src = ws.0.join("src");
    fs::create_dir_all(&src).unwrap();
    make_video(&src, "v", ".mp4");
    write_nfo_file(&src, "v.nfo", "ok", "");
    let xml = fs::read_to_string(src.join("v.nfo")).unwrap();
    fs::write(src.join("v.nfo"), format!("\u{feff}{xml}")).unwrap();
    let counts = nfo_import::import_from_sources(&[src.to_string_lossy().into_owned()]).unwrap();
    assert_eq!(counts["imported"], json!(1));
    assert_eq!(entry_count(), 1);
}

/// 状态非 ok/skipped 的标记 → skipped_bad；status 大小写归一。
#[test]
fn marker_status_filter() {
    let (_g, ws) = setup("nfo_status");
    seed_history();
    let src = ws.0.join("src");
    fs::create_dir_all(&src).unwrap();
    make_video(&src, "v", ".mp4");
    // status 设为非法值：先生成完整 NFO，读出内容替换 status
    write_nfo_file(&src, "v.nfo", "ok", "");
    let xml = fs::read_to_string(src.join("v.nfo")).unwrap();
    let bad = xml.replace("<status>ok</status>", "<status>failed</status>");
    fs::write(src.join("v.nfo"), bad).unwrap();
    let counts = nfo_import::import_from_sources(&[src.to_string_lossy().into_owned()]).unwrap();
    assert_eq!(counts["skipped_bad"], json!(1));
    // 大小写不敏感（strip().lower()）
    let ok2 = xml.replace("<status>ok</status>", "<status> OK </status>");
    fs::write(src.join("v.nfo"), ok2).unwrap();
    let counts = nfo_import::import_from_sources(&[src.to_string_lossy().into_owned()]).unwrap();
    assert_eq!(counts["imported"], json!(1));
}

/// 跳过目录：_failed/_duplicates（大小写不敏感）不递归收集。
#[test]
fn skip_dirs_not_walked() {
    let (_g, ws) = setup("nfo_skipdirs");
    seed_history();
    let src = ws.0.join("src");
    let failed = src.join("_failed");
    let dup = src.join("_Duplicates"); // 大小写不敏感
    fs::create_dir_all(&failed).unwrap();
    fs::create_dir_all(&dup).unwrap();
    make_video(&failed, "a", ".mp4");
    write_nfo_file(&failed, "a.nfo", "ok", "");
    write_nfo_file(&dup, "b.nfo", "ok", "");
    let counts = nfo_import::import_from_sources(&[src.to_string_lossy().into_owned()]).unwrap();
    assert_eq!(counts["imported"], json!(0));
    assert_eq!(counts["skipped_no_video"], json!(0));
    assert_eq!(counts["skipped_bad"], json!(0));
    // 根目录自身即 _duplicates → 空
    let counts = nfo_import::import_from_sources(&[dup.to_string_lossy().into_owned()]).unwrap();
    assert_eq!(counts["imported"], json!(0));
}

/// 路径函数联通性（确保测试使用 workspace root override）。
#[test]
fn paths_wired_to_root() {
    let (_g, ws) = setup("nfo_paths");
    assert_eq!(workspace_paths::history_file(), ws.0.join("history.json"));
    assert_eq!(workspace_paths::nfo_dir(), ws.0.join("nfo"));
}
