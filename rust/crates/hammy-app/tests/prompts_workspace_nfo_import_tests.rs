//! prompts / workspace_service / nfo_import 集成测试。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use serde_json::{json, Value};

use hammy_app::services::config_store::update_config;
use hammy_app::services::nfo_import;
use hammy_app::services::prompts::{
    add_term, build_prompt, delete_preset, delete_terms, get_active, get_preset, get_tagger_term,
    import_terms, list_presets, load_term_library, normalize_disabled_groups,
    normalize_term_library_items, save_preset, save_term_library, set_active,
    set_term_library_disabled_groups, set_term_library_mode, update_term,
};
use hammy_app::services::sqlite_util;
use hammy_app::services::workspace_paths;
use hammy_app::services::workspace_service::{
    clear_workspace_cache, prune_missing_history, reconcile_history, remove_history_for_path,
    restore_video, restore_videos, workspace_stats,
};
use hammy_app::services::workspace_store;
use hammy_app::services::workspace_store::{append_history_entry, load_history};

static SEQ: AtomicUsize = AtomicUsize::new(0);
static TEST_LOCK: Mutex<()> = Mutex::new(());

struct TempWs(PathBuf);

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

fn seed_history() {
    workspace_store::save_history(&json!({"entries": []})).unwrap();
}

fn entries(v: &Value) -> &[Value] {
    v["entries"].as_array().map(|a| a.as_slice()).unwrap_or(&[])
}

fn entry_count() -> usize {
    load_history()["entries"].as_array().map(Vec::len).unwrap_or(0)
}

// ═══ 词条库 ════════════════════════════════════════════════════

#[test]
fn term_normalization_cases() {
    assert_eq!(
        normalize_term_library_items(&json!([
            {"keyword": " a ", "description": " d ", "related": " r1 ", "group": " g "},
            {"keyword": ""}, "x", {"description": "no kw"}, {"keyword": "k"},
        ])),
        json!([
            {"keyword": "a", "description": "d", "related": "r1", "group": "g"},
            {"keyword": "k", "description": "", "related": "", "group": ""},
        ])
    );
    assert_eq!(normalize_term_library_items(&json!("nope")), json!([]));
    assert_eq!(normalize_disabled_groups(&json!([" a ", "a", "", null, "b"])), json!(["a", "", "b"]));
    assert_eq!(normalize_disabled_groups(&json!("a")), json!([]));
}

#[test]
fn term_library_roundtrip_modes_and_disabled_groups() {
    let (_g, _ws) = setup("pt_rt");
    assert_eq!(load_term_library(), json!({"mode": "off", "disabled_groups": [], "items": []}));

    let items = json!([
        {"keyword": "4K", "description": "高分辨率", "related": "2160p UHD", "group": "画质"},
        {"keyword": "b", "group": ""},
    ]);
    for (raw, want) in [("on", "on"), ("enhanced", "enhanced"), ("off", "off"), ("bogus", "off")] {
        save_term_library(&items, &json!(raw), Some(&json!(["画质", "已删组", ""]))).unwrap();
        let loaded = load_term_library();
        assert_eq!(loaded["mode"], json!(want));
        assert_eq!(loaded["disabled_groups"], json!(["画质", ""]));
        assert_eq!(loaded["items"][0]["related"], json!("2160p UHD"));
    }
}

#[test]
fn term_incremental_crud_and_import() {
    let (_g, _ws) = setup("pt_inc");
    assert_eq!(set_term_library_mode(&json!("enhanced")).unwrap()["mode"], json!("enhanced"));
    let r = add_term(&json!({
        "keyword": "灵梦", "description": "巫女", "related": "hakurei_reimu", "group": "Hammy-tagger"
    })).unwrap();
    assert_eq!(r["ok"], json!(true));
    let id = r["item"]["id"].clone();
    assert_eq!(get_tagger_term("hakurei_reimu").unwrap()["keyword"], json!("灵梦"));
    assert_eq!(add_term(&json!({"keyword": "灵梦"})).unwrap()["ok"], json!(false));

    let upd = update_term(&id, &json!({
        "keyword": "博丽灵梦", "description": "主役", "related": "hakurei_reimu", "group": "Hammy-tagger"
    })).unwrap();
    assert_eq!((&upd["ok"], &upd["item"]["keyword"]), (&json!(true), &json!("博丽灵梦")));

    set_term_library_disabled_groups(&json!(["Hammy-tagger", "不存在"])).unwrap();
    assert_eq!(load_term_library()["disabled_groups"], json!(["Hammy-tagger"]));

    let imp = import_terms(&json!([
        {"keyword": "博丽灵梦", "related": "other", "group": "Hammy-tagger"},
        {"keyword": "魔理沙", "related": "kirisame_marisa", "group": "Hammy-tagger"},
    ])).unwrap();
    assert_eq!((&imp["imported"], &imp["skipped"]), (&json!(1), &json!(1)));
    assert_eq!(delete_terms(&json!([id])).unwrap()["deleted"], json!(1));
}

// ═══ 提示词预设 ════════════════════════════════════════════════

#[test]
fn presets_init_crud_active_and_delete_guards() {
    let (_g, ws) = setup("prompts_crud");
    let presets = list_presets(None);
    assert_eq!((presets.as_array().map(Vec::len), &presets[0]["id"]), (Some(1), &json!("default")));
    assert!(ws.0.join("prompts.json").is_file());

    // 新建递增 custom_N，覆盖同 id，追加未知 id
    assert_eq!(save_preset(&json!({"name": "A", "system_prompt": "s1"})).unwrap(), json!({"ok": true, "id": "custom_1"}));
    assert_eq!(save_preset(&json!({"name": "B", "system_prompt": "s"})).unwrap()["id"], json!("custom_2"));
    assert_eq!(save_preset(&json!({"id": "custom_1", "name": "改", "system_prompt": "s2"})).unwrap()["id"], json!("custom_1"));
    assert_eq!(get_preset("custom_1").unwrap()["name"], json!("改"));

    // 激活切换与删除守卫
    assert_eq!(set_active("custom_1").unwrap()["ok"], json!(true));
    assert_eq!(set_active("missing").unwrap()["ok"], json!(false));
    assert_eq!(delete_preset("default").unwrap()["ok"], json!(false));
    assert_eq!(delete_preset("custom_1").unwrap()["ok"], json!(false));
    set_active("default").unwrap();
    assert_eq!(delete_preset("custom_1").unwrap()["ok"], json!(true));
    assert!(get_preset("custom_1").is_none());
}

#[test]
fn get_active_and_build_prompt_variants() {
    let (_g, _ws) = setup("prompts_active_build");
    let active = get_active(false);
    assert_eq!((&active["preset"]["id"], &active["use_example"]), (&json!("default"), &json!(false)));
    assert!(!active["prompt"].as_str().unwrap().contains("示例："));

    update_config(|cfg| {
        cfg.insert("prompt_use_example".into(), json!(true));
        cfg.insert("active_prompt_id".into(), json!("missing"));
        workspace_store::Mutate::Modified
    }).unwrap();
    let active2 = get_active(false);
    assert_eq!((&active2["preset"]["id"], &active2["use_example"]), (&json!("default"), &json!(true)));
    assert!(active2["prompt"].as_str().unwrap().contains("\n\n示例：\n"));

    let preset = json!({"fields": {"plot_guidance": "P", "tags_dim": "T", "title_guidance": "L"}});
    let p_hdr = build_prompt(&preset, true, false, false, "zh");
    assert!(p_hdr.contains("仅返回纯 JSON") && p_hdr.contains("tags 要求：T"));
    assert!(!build_prompt(&json!({"fields": {"plot_guidance": "P", "title_guidance": "L"}}), false, false, false, "zh").contains("tags 要求："));
    assert!(build_prompt(&preset, false, true, true, "zh").ends_with("\"title\": \"\",\n    \"thumb_time\": \"\"\n}"));
}

// ═══ workspace_service ═════════════════════════════════════════

#[test]
fn remove_history_for_path_matches_new_path_only() {
    let (_g, ws) = setup("svc_rm");
    seed_history();
    append_history_entry(&json!({
        "id": "vid1", "original_path": "E:\\lib\\orig.mp4",
        "new_path": "E:\\lib\\new.mp4", "status": "ok",
    })).unwrap();
    append_history_entry(&json!({
        "id": "vid2", "original_path": "E:\\lib\\same.mp4",
        "new_path": "E:\\lib\\same.mp4", "status": "skipped",
    })).unwrap();
    let thumb = ws.0.join("thumbnails").join("vid1.jpg");
    fs::create_dir_all(ws.0.join("thumbnails")).unwrap();
    fs::write(&thumb, b"jpg").unwrap();

    // original_path 与无关路径不命中
    assert!(!remove_history_for_path("E:\\lib\\orig.mp4").unwrap());
    assert!(!remove_history_for_path("E:\\elsewhere\\x.mp4").unwrap());
    assert!(thumb.exists());

    // new_path 命中并清理缩略图；skipped 同路径亦命中
    assert!(remove_history_for_path("E:\\lib\\new.mp4").unwrap());
    assert!(!thumb.exists());
    assert!(remove_history_for_path("E:\\lib\\same.mp4").unwrap());
    assert!(entries(&load_history()).is_empty());
}

#[test]
fn clear_workspace_cache_switches_and_stats() {
    let (_g, ws) = setup("svc_clear");
    seed_history();
    let alive = ws.0.join("alive.mp4");
    fs::write(&alive, b"v").unwrap();
    append_history_entry(&json!({
        "id": "a1", "original_path": "", "new_path": alive.to_string_lossy(), "status": "ok",
    })).unwrap();
    let thumb_dir = ws.0.join("thumbnails");
    fs::create_dir_all(thumb_dir.join("sub")).unwrap();
    fs::write(thumb_dir.join("1.jpg"), vec![0u8; 100]).unwrap();
    fs::write(thumb_dir.join("2.jpg"), b"t").unwrap();
    workspace_store::add_root("C:\\src").unwrap();
    let cache_db = workspace_paths::cache_db_file();
    sqlite_util::with_db_tx(&cache_db, sqlite_util::CACHE_SCHEMA, true, |tx| {
        tx.execute("INSERT INTO probe_cache (path_key, mtime, size, duration) VALUES ('k', 1, 2, 10)", [])?;
        tx.execute("INSERT INTO similar_cache (path_key, mode, mtime, size, windows_json) VALUES ('k', 'fast', 1, 2, '{}')", [])?;
        Ok(())
    }).unwrap();

    let stats = workspace_stats();
    assert_eq!((&stats["history_count"], &stats["thumb"]["count"], &stats["probe"]["count"]),
               (&json!(1), &json!(2), &json!(1)));

    // 默认开关不删 cache.db
    let r_noop = clear_workspace_cache(false, false, false, false, false).unwrap();
    assert_eq!((&r_noop["cleared"]["probe"], &r_noop["cleared"]["similar"]), (&json!(false), &json!(false)));
    assert!(cache_db.exists());

    // 单项清理 + 全量清理
    assert_eq!(clear_workspace_cache(false, true, false, false, false).unwrap()["cleared"]["thumbs"], json!(2));
    assert!(thumb_dir.join("sub").exists());
    let r_all = clear_workspace_cache(true, false, true, true, true).unwrap();
    assert_eq!((&r_all["cleared"]["history"], &r_all["cleared"]["manifest"], &r_all["cleared"]["probe"]),
               (&json!(1), &json!(true), &json!(true)));
    assert!(!cache_db.exists());
    assert!(entries(&load_history()).is_empty());
}

#[test]
fn restore_video_full_conflicts_and_batch_cap() {
    let (_g, ws) = setup("svc_restore");
    seed_history();
    assert_eq!(restore_video("nope").unwrap()["ok"], json!(false));

    // error 状态不可还原；同路径 skipped 直接移出已处理
    append_history_entry(&json!({"id": "v_err", "original_path": "C:\\o.mp4", "new_path": "C:\\n.mp4", "status": "error"})).unwrap();
    assert_eq!(restore_video("v_err").unwrap()["ok"], json!(false));
    append_history_entry(&json!({"id": "v_same", "original_path": "C:\\s.mp4", "new_path": "C:\\s.mp4", "status": "skipped"})).unwrap();
    assert_eq!(restore_video("v_same").unwrap()["ok"], json!(true));

    // 完整还原：视频/字幕回原名、NFO/海报删除、adhoc 回写
    let dir = ws.0.join("lib");
    fs::create_dir_all(&dir).unwrap();
    let (new_p, orig_p) = (dir.join("新名.mp4"), dir.join("原名.mp4"));
    fs::write(&new_p, b"video").unwrap();
    fs::write(dir.join("新名.srt"), b"srt").unwrap();
    fs::write(dir.join("新名.nfo"), b"<movie/>").unwrap();
    fs::write(dir.join("新名-poster.jpg"), b"jpg").unwrap();
    workspace_store::add_adhoc_files(&[new_p.to_string_lossy().into_owned()]).unwrap();
    append_history_entry(&json!({
        "id": "vid9", "original_path": orig_p.to_string_lossy(), "new_path": new_p.to_string_lossy(), "status": "ok",
    })).unwrap();

    assert_eq!(restore_video("vid9").unwrap()["ok"], json!(true));
    assert!(orig_p.exists() && !new_p.exists() && dir.join("原名.srt").exists());
    assert!(!dir.join("新名.nfo").exists() && !dir.join("新名-poster.jpg").exists());
    assert_eq!(workspace_store::load_manifest()["adhoc_files"][0], json!(orig_p.to_string_lossy()));

    // 冲突守卫：新文件缺失 / 原名已占用
    fs::write(dir.join("new2.mp4"), b"v").unwrap();
    append_history_entry(&json!({"id": "c1", "original_path": orig_p.to_string_lossy(), "new_path": dir.join("gone.mp4").to_string_lossy(), "status": "ok"})).unwrap();
    append_history_entry(&json!({"id": "c2", "original_path": orig_p.to_string_lossy(), "new_path": dir.join("new2.mp4").to_string_lossy(), "status": "ok"})).unwrap();
    assert_eq!(restore_video("c1").unwrap()["ok"], json!(false));
    assert_eq!(restore_video("c2").unwrap()["ok"], json!(false));

    // 批量还原消息截断至 10
    let vids: Vec<String> = (0..12).map(|i| format!("miss{i}")).collect();
    let rb = restore_videos(&vids).unwrap();
    assert_eq!((&rb["ok"], &rb["failed_count"], rb["messages"].as_array().map(Vec::len)), (&json!(false), &json!(12), Some(10)));
}

#[test]
fn reconcile_and_prune_missing_history() {
    let (_g, ws) = setup("svc_prune");
    seed_history();
    let alive = ws.0.join("alive.mp4");
    fs::write(&alive, b"v").unwrap();
    append_history_entry(&json!({"id": "alive1", "original_path": "", "new_path": alive.to_string_lossy(), "status": "ok"})).unwrap();
    append_history_entry(&json!({"id": "gone1", "original_path": "", "new_path": ws.0.join("missing.mp4").to_string_lossy(), "status": "ok"})).unwrap();
    let td = ws.0.join("thumbnails");
    fs::create_dir_all(&td).unwrap();
    fs::write(td.join("gone1.jpg"), b"t").unwrap();
    fs::write(td.join("alive1.jpg"), b"t").unwrap();

    assert_eq!(reconcile_history(), json!({"total": 2, "alive": 1, "missing": 1}));
    assert_eq!(prune_missing_history().unwrap(), json!({"removed": 1, "thumbs": 1}));
    assert!(!td.join("gone1.jpg").exists() && td.join("alive1.jpg").exists());
    assert_eq!(entry_count(), 1);
}

// ═══ nfo_import ════════════════════════════════════════════════

fn write_nfo(dir: &Path, name: &str, status: &str, thumb_time: &str) {
    let mut info = json!({
        "duration": 120.0, "size": 1000,
        "video": {"codec": "h264", "width": 1280, "height": 720, "duration": 120.0},
    });
    if !thumb_time.is_empty() {
        info["thumb_time"] = json!(thumb_time);
    }
    let xml = hammy_engine::nfo::build_nfo_xml(
        "标题", "剧情", &["t1".into(), "t2".into()], &info, "原始.mp4", status,
    );
    hammy_engine::nfo::write_nfo_xml(dir.join(name).to_string_lossy().as_ref(), &xml).unwrap();
}

fn make_video(src: &Path, stem: &str, ext: &str) -> PathBuf {
    let v = src.join(format!("{stem}{ext}"));
    fs::write(&v, b"fake").unwrap();
    v
}

#[test]
fn nfo_import_roundtrip_idempotent_and_adhoc() {
    let (_g, ws) = setup("nfo_rt");
    seed_history();
    let src = ws.0.join("src");
    fs::create_dir_all(&src).unwrap();
    let v = make_video(&src, "video", ".mp4");
    write_nfo(&src, "video.nfo", "ok", "00:01:30");

    let src_s = src.to_string_lossy().into_owned();
    let c1 = nfo_import::import_from_sources(std::slice::from_ref(&src_s)).unwrap();
    assert_eq!(c1["imported"], json!(1));
    let hist = load_history();
    let e = &entries(&hist)[0];
    assert_eq!(e["id"], json!(workspace_paths::stable_id(&v.to_string_lossy())));
    assert_eq!((&e["title"], &e["thumb_time"], &e["info"]["resolution"]),
               (&json!("标题"), &json!("00:01:30"), &json!("1280x720")));
    assert!(workspace_store::get_history_nfo(e["id"].as_str().unwrap()).contains("<title>标题</title>"));

    // 幂等重复导入跳过；直接传单视频文件找兄弟 NFO
    assert_eq!(nfo_import::import_from_sources(&[src_s]).unwrap()["skipped_dup"], json!(1));
    let v2 = make_video(&src, "adhoc", ".mp4");
    write_nfo(&src, "adhoc.nfo", "ok", "");
    assert_eq!(nfo_import::import_from_sources(&[v2.to_string_lossy().into_owned()]).unwrap()["imported"], json!(1));
}

#[test]
fn nfo_import_filters_missing_ambiguous_plain_and_skip_dirs() {
    let (_g, ws) = setup("nfo_filters");
    seed_history();
    let src = ws.0.join("src");
    let failed = src.join("_failed");
    let dup = src.join("_Duplicates");
    fs::create_dir_all(&failed).unwrap();
    fs::create_dir_all(&dup).unwrap();

    // 孤立 NFO + 同 stem 多视频 + 无 hammy 标记 NFO + 跳过目录
    write_nfo(&src, "lonely.nfo", "ok", "");
    make_video(&src, "amb", ".mp4");
    make_video(&src, "amb", ".mkv");
    write_nfo(&src, "amb.nfo", "ok", "");
    make_video(&src, "plain", ".mp4");
    fs::write(src.join("plain.nfo"), "<?xml version=\"1.0\"?><movie><title>x</title></movie>").unwrap();
    make_video(&failed, "a", ".mp4");
    write_nfo(&failed, "a.nfo", "ok", "");
    write_nfo(&dup, "b.nfo", "ok", "");

    let c = nfo_import::import_from_sources(&[src.to_string_lossy().into_owned()]).unwrap();
    assert_eq!((&c["imported"], &c["skipped_no_video"], &c["skipped_bad"]), (&json!(0), &json!(2), &json!(1)));
    assert_eq!(nfo_import::import_from_sources(&[dup.to_string_lossy().into_owned()]).unwrap()["imported"], json!(0));
}

#[test]
fn nfo_import_corrupt_bom_and_status_tolerance() {
    let (_g, ws) = setup("nfo_tol");
    seed_history();
    let src = ws.0.join("src");
    fs::create_dir_all(&src).unwrap();
    for name in ["good", "bad1", "bad2", "bad3", "bad_st"] {
        make_video(&src, name, ".mp4");
    }
    write_nfo(&src, "good.nfo", "ok", "");
    let xml = fs::read_to_string(src.join("good.nfo")).unwrap();
    // BOM + 大小写空白状态应被正常导入
    fs::write(src.join("good.nfo"), format!("\u{feff}{}", xml.replace("<status>ok</status>", "<status> OK </status>"))).unwrap();
    fs::write(src.join("bad1.nfo"), "<<<hammy><hammy version=\"1\">").unwrap();
    let mut cut = xml.len() / 2;
    while !xml.is_char_boundary(cut) { cut -= 1; }
    fs::write(src.join("bad2.nfo"), &xml[..cut]).unwrap();
    fs::write(src.join("bad3.nfo"), "<?xml version=\"1.0\"?><movie><hammy version=\"9\"><status>ok</status></hammy></movie>").unwrap();
    fs::write(src.join("bad_st.nfo"), xml.replace("<status>ok</status>", "<status>failed</status>")).unwrap();

    let c = nfo_import::import_from_sources(&[src.to_string_lossy().into_owned()]).unwrap();
    assert_eq!((&c["imported"], &c["skipped_bad"], entry_count()), (&json!(1), &json!(4), 1));
}
