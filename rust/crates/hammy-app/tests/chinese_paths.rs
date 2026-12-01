//! 中文路径专项验证（用户实测环境：中文目录下 Python 版正常、Rust 版出问题）。
//!
//! 覆盖：中文应用根/工作区根 + 中文文件名下的收集/探测/抽帧/重命名/NFO/
//! 缩略图/history/配置/转录参数与 SRT 导出/子进程中文输出回读
//!（PYTHONUTF8=1 修复）。真 ffmpeg 路径走 PATH（与便携版一致）。

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use hammy_engine::collector::VideoCollector;
use hammy_engine::config::Config;
use hammy_engine::dependencies::FFmpegTools;
use hammy_engine::naming::rename_video;
use hammy_engine::similarity::AtomicCancel;
use hammy_engine::subprocess::RealSubprocessRunner;
use hammy_engine::video::{probe_and_extract_keyframes, VideoCtx};
use serde_json::{json, Value};

/// 触盘测试串行锁（workspace 根 override 为进程级状态）。
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn temp_chinese(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "hammy_中文测试_{tag}_{}_{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn set_roots(ws: &Path, app: &Path) {
    hammy_app::services::workspace_paths::set_workspace_root_for_tests(ws.to_path_buf());
    hammy_app::services::workspace_store::reset_for_tests();
    hammy_app::services::env::set_app_root_for_tests(app.to_path_buf());
    hammy_app::services::workspace_store::reset_for_tests();
}

fn find_ffmpeg() -> Option<PathBuf> {
    let out = Command::new("where")
        .arg("ffmpeg")
        .output()
        .ok()?;
    let s = String::from_utf8_lossy(&out.stdout);
    s.lines()
        .next()
        .map(|l| PathBuf::from(l.trim()))
        .filter(|p| p.is_file())
}

/// 真实小视频生成（colorBars 1s，240p，faststart）。
fn make_video(dir: &Path, name: &str, ffmpeg: &Path) -> PathBuf {
    let vp = dir.join(name);
    let out = Command::new(ffmpeg)
        .args([
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=10:duration=1",
            "-pix_fmt",
            "yuv420p",
            "-vcodec",
            "libx264",
            &vp.to_string_lossy(),
        ])
        .output()
        .expect("ffmpeg 生成测试视频");
    assert!(out.status.success(), "ffmpeg 失败: {:?}", out.status);
    assert!(vp.is_file());
    vp
}

// ═══ 子进程中文输出（PYTHONUTF8=1 修复的回归锁） ═══════════════════

#[test]
fn python_subprocess_chinese_output_roundtrip() {
    // 中文 Windows 下 Python 子进程默认按 locale(GBK) 写 stdout；Rust 按
    // UTF-8 读。未注入 PYTHONUTF8 时中文必然乱码——本用例锁修复。
    let (rc, stdout, _stderr) = hammy_infra::uv_env::run_subprocess(
        &[
            "python".to_string(),
            "-c".to_string(),
            "import sys, json; sys.stdout.write(json.dumps({'text': '中文转录内容', 'lang': '中文'}, ensure_ascii=False))".to_string(),
        ],
        30.0,
        std::path::Path::new("."),
    );
    assert_eq!(rc, 0, "python 子进程退出码: {rc}");
    let v: Value = serde_json::from_str(stdout.trim()).expect("JSON 行解析（乱码会在此失败）");
    assert_eq!(v["text"], "中文转录内容");
    assert_eq!(v["lang"], "中文");

    // stderr 通道同样按 UTF-8
    let (rc2, _, stderr) = hammy_infra::uv_env::run_subprocess(
        &[
            "python".to_string(),
            "-c".to_string(),
            "import sys; sys.stderr.write('中文错误提示')".to_string(),
        ],
        30.0,
        std::path::Path::new("."),
    );
    assert_eq!(rc2, 0);
    assert!(stderr.contains("中文错误提示"), "stderr: {stderr}");
}

// ═══ 中文工作区 + 中文文件名全链路 ═════════════════════════════════

#[test]
fn collect_probe_extract_rename_nfo_chinese() {
    let _g = lock();
    let Some(ffmpeg) = find_ffmpeg() else {
        eprintln!("系统无 ffmpeg，跳过");
        return;
    };
    let app = temp_chinese("app");
    let ws = temp_chinese("ws");
    set_roots(&ws, &app);

    // 中文嵌套目录 + 中文+空格文件名
    let lib = app.join("视频库").join("第一季");
    fs::create_dir_all(&lib).unwrap();
    let vp = make_video(&lib, "测试 视频 甲.mp4", &ffmpeg);
    let vp_str = vp.to_string_lossy().to_string();

    // 收集
    let videos = VideoCollector::collect(&[app.join("视频库").to_string_lossy().to_string()]);
    assert_eq!(videos.len(), 1, "中文目录收集: {videos:?}");
    assert_eq!(videos[0], vp_str);

    // 探测 + 抽帧（黑帧/黑边裁剪管线一并走到）
    let tools = FFmpegTools {
        ffmpeg: ffmpeg.to_string_lossy().to_string(),
        ffprobe: ffmpeg.with_file_name("ffprobe.exe").to_string_lossy().to_string(),
    };
    assert!(!tools.ffprobe.is_empty() && Path::new(&tools.ffprobe).is_file());
    let stop = AtomicCancel::new();
    let ctx = VideoCtx {
        tools: &tools,
        runner: &RealSubprocessRunner,
    };
    let cfg = Config {
        sampling_points: 3,
        frames_per_point: 1,
        frame_time_tags: 2,
        ..Config::default()
    };
    let (info, frames) =
        probe_and_extract_keyframes(&vp_str, &cfg, &stop, None, &ctx)
            .expect("中文路径抽帧");
    assert!(info.duration > 0.0, "duration: {}", info.duration);
    assert!(!frames.is_empty(), "抽帧数: {}", frames.len());
    // 点位语义（0.3.0）：帧带点位索引
    assert!(frames.iter().all(|f| f.point_index >= 0));

    // 重命名（中文标题）+ 伴随字幕跟随（rename_video 内建伴随重命名）
    let srt = lib.join("测试 视频 甲.zh.srt");
    fs::write(&srt, "1\n00:00:00,000 --> 00:00:01,000\n字幕内容\n").unwrap();

    let new_stem = "20260101_太空漫游";
    let (new_path, status) = rename_video(&vp_str, new_stem, None);
    assert_eq!(status, "ok", "中文重命名");
    assert!(Path::new(&new_path).is_file());
    assert!(Path::new(&new_path)
        .file_name()
        .unwrap()
        .to_string_lossy()
        .contains("太空漫游"));

    // NFO 写入（中文目录）
    hammy_engine::nfo::write_nfo(
        &new_path,
        "太空漫游",
        "中文剧情简介",
        &["科幻".to_string()],
        &json!({"duration": info.duration}),
        "测试 视频 甲.mp4",
        None,
        None,
        "ok",
    );
    let nfo = Path::new(&new_path).with_extension("nfo");
    assert!(nfo.is_file(), "NFO: {}", nfo.display());
    let nfo_text = fs::read_to_string(&nfo).unwrap();
    assert!(nfo_text.contains("太空漫游"));
    assert!(nfo_text.contains("中文剧情简介"));

    // 伴随字幕已跟随新名（中文伴随路径）
    let srt_new = lib.join("20260101_太空漫游.zh.srt");
    assert!(srt_new.is_file(), "伴随字幕: {}", srt_new.display());
    assert!(fs::read_to_string(&srt_new).unwrap().contains("字幕内容"));
}

#[test]
fn workspace_store_history_thumbs_chinese() {
    let _g = lock();
    let Some(_ff) = find_ffmpeg() else {
        eprintln!("系统无 ffmpeg，跳过缩略图段");
        return;
    };
    let ffmpeg = find_ffmpeg().unwrap();
    let app = temp_chinese("应用目录");
    let ws = temp_chinese("工作区目录");
    set_roots(&ws, &app);

    // history 增查（中文路径 + 中文标题）
    let vid = hammy_app::services::workspace_paths::stable_id("视频库/测试.mp4");
    let entry = json!({
        "id": vid,
        "original_path": "视频库/测试.mp4",
        "new_path": "视频库/20260101_中文标题.mp4",
        "status": "ok",
        "title": "中文标题",
    });
    hammy_app::services::workspace_store::append_history_entry(&entry).unwrap();
    let got = hammy_app::services::workspace_store::get_history_by_id(&vid).unwrap();
    assert_eq!(got["title"], "中文标题");

    // read_json_cached mtime 缓存（中文路径）
    let cached =
        hammy_app::services::workspace_store::read_json_cached(&hammy_app::services::workspace_paths::history_file());
    assert!(!cached["entries"].as_array().unwrap().is_empty());

    // config 读写（中文工作区根）
    hammy_app::services::config_store::save_config(&json!({"theme": "dark"})).unwrap();
    let cfg = hammy_app::services::config_store::load_config().unwrap();
    assert_eq!(cfg["theme"], "dark");

    // 缩略图：中文路径视频 ffmpeg 抽帧直出 + 缓存帧路径直出
    //（生产在 main.rs 启动时 ensure_workspace；测试对齐）
    hammy_app::services::workspace_store::ensure_workspace().unwrap();
    let lib = app.join("视频库");
    fs::create_dir_all(&lib).unwrap();
    let vp = make_video(&lib, "缩略图 测试.mp4", &ffmpeg);
    let vid2 = hammy_app::services::workspace_paths::stable_id(&vp.to_string_lossy());
    let url = hammy_app::services::discovery::generate_thumbnail(
        &vp.to_string_lossy(),
        &vid2,
    );
    assert!(url.is_some(), "中文路径缩略图生成");
    assert!(url.as_deref().unwrap_or("").starts_with("data:image/jpeg;base64,"));

    // 缓存帧 → 缩略图（0.3.0 generate_thumbnail_from_jpeg）
    let cache = hammy_app::services::workspace_paths::thumb_path(&vid2);
    let jpeg = fs::read(cache).unwrap();
    hammy_app::services::discovery::invalidate_thumbnail(&vid2);
    let url2 = hammy_app::services::discovery::generate_thumbnail_from_jpeg(&vid2, &jpeg);
    assert!(url2.is_some(), "缓存帧直出缩略图");
}

#[test]
fn transcribe_srt_export_chinese_paths() {
    let _g = lock();
    let app = temp_chinese("trans_app");
    let ws = temp_chinese("trans_ws");
    set_roots(&ws, &app);

    // 0.3.0 转录参数：中文路径进 params JSON（UTF-8 转义无损）
    let params = hammy_app::services::transcribe::build_transcribe_params_for_test();
    let text = params.to_string();
    assert!(text.contains("视频库"), "params: {text}");

    // SRT 落盘（中文内容 + 中文工作区）+ 索引带 model
    let srt_dir = hammy_app::services::workspace_paths::transcribe_srt_dir();
    fs::create_dir_all(&srt_dir).unwrap();
    let vid = hammy_app::services::workspace_paths::stable_id("视频库/视频 甲.mp4");
    let srt_body = "1\r\n00:00:00,000 --> 00:00:02,000\r\n你好，世界。\r\n";
    fs::write(srt_dir.join(format!("{vid}.srt")), srt_body).unwrap();
    let ts_file = hammy_app::services::workspace_paths::transcribe_transcripts_file();
    fs::create_dir_all(ts_file.parent().unwrap()).unwrap();
    fs::write(
        &ts_file,
        json!({vid.clone(): {"language": "zh", "model": "whisper-turbo"}}).to_string(),
    )
    .unwrap();

    // 导出字幕到中文视频目录（export_srt 的 copy 路径）
    let video_dir = app.join("导出目录");
    fs::create_dir_all(&video_dir).unwrap();
    let vp = video_dir.join("视频 甲.mp4");
    fs::write(&vp, b"x").unwrap();
    let r = hammy_app::services::transcribe::export_srt(&[(
        vid.clone(),
        vp.to_string_lossy().to_string(),
    )]);
    assert_eq!(r["ok"], true, "导出: {r}");
    let dest = video_dir.join("视频 甲.srt");
    assert!(dest.is_file());
    let content = fs::read_to_string(&dest).unwrap();
    assert!(content.contains("你好，世界。"));
    // Python text-mode 对位：\n → CRLF
    assert!(content.contains("\r\n"), "导出内容换行: {content:?}");

    // stale 判定：whisper-turbo 有时间戳 → 无拦截
    let block = hammy_app::services::transcribe::srt_export_block_reason_for_test();
    assert!(block.is_none());
}

#[test]
fn tagger_paths_and_store_chinese() {
    let _g = lock();
    let app = temp_chinese("tagger_app");
    let ws = temp_chinese("tagger_ws");
    set_roots(&ws, &app);

    // 模块路径派生（中文应用根）
    let tagger_dir = hammy_app::services::tagger::tagger_dir();
    assert!(tagger_dir.to_string_lossy().contains("中文"));
    assert_eq!(
        hammy_app::services::tagger::repo_dir(),
        hammy_app::services::tagger::model_dir()
            .join("DoremySL")
            .join("Hammy-tagger-onnx")
    );

    // 标签存储（中文工作区 + 中文标签名 + general 段）
    let tags_file = hammy_app::services::workspace_paths::tagger_tags_file();
    fs::create_dir_all(tags_file.parent().unwrap()).unwrap();
    fs::write(
        &tags_file,
        json!({
            "vid1": {
                "character_tags": [{"name": "初音ミク", "score": 0.9}],
                "ip_tags": [{"name": "ボーカロイド", "score": 0.95}],
                "general_tags": [
                    {"name": "1girl", "score": 0.8},
                    {"name": "solo", "score": 0.7},
                    {"name": "long_hair", "score": 0.6}
                ],
                "category": "2d"
            }
        })
        .to_string(),
    )
    .unwrap();
    let r = hammy_app::services::tagger::get_tagger_tags("vid1");
    assert_eq!(r["ok"], true);
    assert_eq!(r["character_tags"][0]["name"], "初音ミク");
    assert_eq!(r["general_tags"].as_array().unwrap().len(), 3);

    // 单条删除（0.3.0 delete_tagger_tag）：general 段不影响 char_ip 判定
    let r = hammy_app::services::tagger::delete_tagger_tag("vid1", "general_tags", "1girl");
    assert_eq!(r["ok"], true);
    assert_eq!(r["char_ip"], true, "角色/IP 段仍在");
    let r = hammy_app::services::tagger::get_tagger_tags("vid1");
    assert_eq!(r["general_tags"].as_array().unwrap().len(), 2);
    // 删除完角色段后 char_ip 翻假
    let _ = hammy_app::services::tagger::delete_tagger_tag("vid1", "character_tags", "初音ミク");
    let r = hammy_app::services::tagger::delete_tagger_tag("vid1", "ip_tags", "ボーカロイド");
    assert_eq!(r["char_ip"], false);
    // 无效组拒绝
    let r = hammy_app::services::tagger::delete_tagger_tag("vid1", "tags", "x");
    assert_eq!(r["ok"], false);
}

#[test]
fn term_recall_strict_group_chinese_filenames() {
    // 0.3.1：纯 CJK 目标一律 CJK 词边界（与分组无关）对中文文件名的召回语义
    let items = serde_json::json!([
        {"keyword": "日常", "group": "Hammy-tagger"},
        {"keyword": "原神", "group": "Hammy-tagger"},
        {"keyword": "officelady", "group": ""}
    ]);
    let tr = hammy_engine::term_recall::TermRecall::from_json(&items, 40, None, None, 20, "on");
    let mut parts = std::collections::BTreeMap::new();
    parts.insert("filename".to_string(), "我的日常vlog记录".to_string());
    // CJK 词边界：邻接汉字拒（「日常」前有「的」）
    assert!(tr.recall_literal(&parts).is_empty());
    let mut parts = std::collections::BTreeMap::new();
    parts.insert("filename".to_string(), "【日常】制作花絮".to_string());
    let got = tr.recall_literal(&parts);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].keyword, "日常");
    // 拉丁目标边界不受影响（紧凑命中 officelady 主题）
    let mut parts = std::collections::BTreeMap::new();
    parts.insert("aux".to_string(), "officelady主题的短剧".to_string());
    let got = tr.recall_literal(&parts);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].keyword, "officelady");
}

#[test]
fn stable_id_unicode_consistency() {
    // 中文路径 stable_id 稳定且与 ASCII 路径不冲突
    let a = hammy_app::services::workspace_paths::stable_id("视频库/测试.mp4");
    let b = hammy_app::services::workspace_paths::stable_id("视频库/测试.mp4");
    assert_eq!(a, b);
    let c = hammy_app::services::workspace_paths::stable_id("视频库/测试.mp3");
    assert_ne!(a, c);
    assert_eq!(a.len(), 16, "md5 前 16 位（Python stable_id 同款截断）");
}

#[test]
fn runner_engine_config_video_defaults_030() {
    // 0.3.2 默认采样 7/3/672（配置缺省路径）
    let cfg = hammy_app::runner::build_engine_config(&json!({}), None).unwrap();
    assert_eq!(cfg.sampling_points, 11);
    assert_eq!(cfg.frames_per_point, 2);
    assert_eq!(cfg.frame_max_side, 672);
}
