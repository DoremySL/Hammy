//! golden 对拍（--ignored 集成测试）。
//!
//! 用 Python 原版引擎（tools/collect_golden.py）导出的基准数据逐字段比对：
//! probe 元数据、关键帧时间戳、采样点位、抽帧（ts/尺寸逐帧；未裁剪帧 md5
//! 字节级，裁剪帧字节依赖编码器仅比尺寸）、NFO XML（字节级）、重命名 stem、
//! partial_hash、collector 扫描序、去重分组。
//!
//! 运行：cargo test -p hammy-engine --test real_golden -- --ignored
//! （需本机 ffmpeg + 测试视频；golden.json 含本机视频元数据不入库，
//! 需先运行 tools/collect_golden.py 采集，缺失时自动跳过；
//! 测试视频根可用 HAMMY_TEST_VIDEOS 覆盖）

use base64::Engine;
use hammy_engine::collector::VideoCollector;
use hammy_engine::config::Config;
use hammy_engine::dedup::find_duplicates;
use hammy_engine::dependencies::{FFmpegTools, find_tool};
use hammy_engine::naming::{build_new_stem, rename_video};
use hammy_engine::nfo::{build_nfo_xml, write_nfo_xml};
use hammy_engine::similarity::AtomicCancel;
use hammy_engine::subprocess::RealSubprocessRunner;
use hammy_engine::utils::to_long_path;
use hammy_engine::video::{
    _staggered_keyframe_probe, VideoCtx, probe_and_extract_keyframes, probe_meta,
    select_point_samples,
};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const GOLDEN_MTIME: u64 = 1_600_000_000;

fn tools() -> &'static FFmpegTools {
    static T: OnceLock<FFmpegTools> = OnceLock::new();
    T.get_or_init(|| {
        let root = std::env::temp_dir();
        let mut t = FFmpegTools {
            ffmpeg: std::env::var("HAMMY_FFMPEG").unwrap_or_default(),
            ffprobe: std::env::var("HAMMY_FFPROBE").unwrap_or_default(),
        };
        if t.ffmpeg.is_empty() {
            t.ffmpeg = find_tool("ffmpeg", &root);
        }
        if t.ffprobe.is_empty() {
            t.ffprobe = find_tool("ffprobe", &root);
        }
        t
    })
}

fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/golden")
}

/// golden.json（本机视频元数据，不入库）；缺失返回 None（先运行 collect_golden.py）。
fn videos_fixture() -> Option<&'static Value> {
    static F: OnceLock<Option<Value>> = OnceLock::new();
    F.get_or_init(|| {
        let text = std::fs::read_to_string(golden_dir().join("golden.json")).ok()?;
        Some(serde_json::from_str(&text).expect("golden.json 解析失败"))
    })
    .as_ref()
}

/// tree.json（合成数据，随库分发）。
fn tree_fixture() -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    F.get_or_init(|| {
        let text = std::fs::read_to_string(golden_dir().join("tree.json"))
            .expect("tree.json 缺失：先运行 tools/collect_golden.py");
        serde_json::from_str(&text).expect("tree.json 解析失败")
    })
}

fn test_video(name: &str) -> PathBuf {
    // 测试视频根可由 HAMMY_TEST_VIDEOS 覆盖（缺省为仓库同级 测试视频/）
    match std::env::var("HAMMY_TEST_VIDEOS") {
        Ok(root) => PathBuf::from(root).join(name),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../测试视频")
            .join(name),
    }
}

/// Python 侧 meta 形态归一：显式 None 字段删除（Rust serde skip_none）；
/// 空视频流 {} → null（Rust Option::None）。
fn normalize_py_meta(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut out = serde_json::Map::new();
            for (k, val) in m {
                match val {
                    Value::Null => {}
                    other => {
                        out.insert(k.clone(), normalize_py_meta(other));
                    }
                }
            }
            if out
                .get("video")
                .is_some_and(|v| v == &serde_json::json!({}))
            {
                out.insert("video".into(), Value::Null);
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(normalize_py_meta).collect()),
        other => other.clone(),
    }
}

#[test]
#[ignore]
fn golden_videos() {
    let Some(fixture) = videos_fixture() else {
        eprintln!(
            "golden.json 缺失：先运行 tools/collect_golden.py（含本机视频元数据，不入库），跳过"
        );
        return;
    };
    let runner = RealSubprocessRunner;
    let ctx = VideoCtx {
        tools: tools(),
        runner: &runner,
    };
    let cfg = Config::default();
    let stop = AtomicCancel::new();

    for entry in fixture["videos"].as_array().expect("videos array") {
        let name = entry["video"].as_str().unwrap();
        let src = test_video(name);
        assert!(src.exists(), "测试视频缺失: {}", src.display());
        let work = tempfile::tempdir().expect("tempdir");
        // 子目录样本取 basename 放临时目录（两侧采集脚本同策略）
        let vp = work.path().join(Path::new(name).file_name().unwrap());
        std::fs::copy(&src, &vp).expect("copy");
        // 固定 mtime（镜像 Python 采集脚本；重命名日期实际取自副本创建时间，
        // 对拍时段归一处理）
        let g = GOLDEN_MTIME as i64;
        let mt = filetime::FileTime::from_unix_time(g, 0);
        filetime::set_file_times(to_long_path(&vp), mt, mt).expect("utime");
        let vp_str = vp.to_string_lossy().to_string();

        // ── probe 元数据 ──
        let meta = probe_meta(&vp_str, &stop, &ctx);
        let mine = serde_json::to_value(&meta).unwrap();
        let theirs = normalize_py_meta(&entry["meta"]);
        assert_eq!(
            mine, theirs,
            "[{name}] meta 不一致\nmine={mine}\ntheirs={theirs}"
        );

        // ── 关键帧时间戳（错位短读探针）──
        let key_ts =
            _staggered_keyframe_probe(&vp_str, &cfg, &stop, meta.duration, meta.start_time, &ctx)
                .expect("staggered probe")
                .unwrap_or_default();
        let theirs_ts: Vec<f64> = entry["key_ts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(key_ts, theirs_ts, "[{name}] key_ts 不一致");

        // ── 采样点位 ──
        let sampled = select_point_samples(
            meta.duration,
            &key_ts,
            cfg.sampling_points,
            cfg.frames_per_point,
        );
        let theirs_sampled: Vec<f64> = entry["sampled_ts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(
            sampled.iter().map(|(t, _)| *t).collect::<Vec<_>>(),
            theirs_sampled,
            "[{name}] sampled_ts 不一致"
        );

        // ── 抽帧（ts/尺寸逐帧比对；未裁剪帧 md5 字节级，裁剪帧字节依赖编码器不比）──
        let (_info2, frames) = probe_and_extract_keyframes(&vp_str, &cfg, &stop, None, &ctx)
            .expect("probe_and_extract");
        let theirs_frames = entry["frames"].as_array().unwrap();
        assert_eq!(
            frames.len(),
            theirs_frames.len(),
            "[{name}] 帧数不一致: mine={} theirs={}",
            frames.len(),
            theirs_frames.len()
        );
        for (f, want) in frames.iter().zip(theirs_frames) {
            let raw = base64::engine::general_purpose::STANDARD
                .decode(&f.b64)
                .expect("base64 解码失败");
            assert_eq!(f.ts, want["ts"].as_f64().unwrap(), "[{name}] 帧 ts 不一致");
            let mut dec = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(&raw));
            dec.decode().expect("[{name}] 帧解码失败");
            let info = dec.info().expect("[{name}] 帧信息缺失");
            assert_eq!(
                info.width as i64,
                want["w"].as_i64().unwrap(),
                "[{name}] 帧宽不一致 (ts={})",
                f.ts
            );
            assert_eq!(
                info.height as i64,
                want["h"].as_i64().unwrap(),
                "[{name}] 帧高不一致 (ts={})",
                f.ts
            );
            if let Some(want_md5) = want["md5"].as_str() {
                assert_eq!(
                    md5_hash(&raw),
                    want_md5,
                    "[{name}] 帧 md5 不一致 (ts={})",
                    f.ts
                );
            }
        }

        // ── NFO XML（字节级）──
        let cache = tempfile::tempdir().unwrap();
        let xml = build_nfo_xml(
            "测试标题",
            "测试剧情",
            &["tag1".to_string(), "tag2".to_string()],
            &serde_json::to_value(&meta).unwrap(),
            hammy_engine::naming::path_stem(Path::new(name)).as_str(),
            "ok",
        );
        assert!(!xml.is_empty(), "[{name}] NFO 生成失败");
        let out = cache.path().join("golden.nfo");
        write_nfo_xml(out.to_string_lossy().as_ref(), &xml).unwrap();
        let disk_xml = std::fs::read_to_string(&out).unwrap();
        let norm = normalize_processed_at(&disk_xml);
        assert_eq!(
            norm,
            entry["nfo_xml"].as_str().unwrap(),
            "[{name}] NFO XML 不一致"
        );

        // ── 重命名（stem 日期段归一：取自副本创建时间，两侧各自运行）──
        let stem = build_new_stem(
            &vp_str,
            &serde_json::to_value(&meta).unwrap(),
            "测试标题",
            &cfg,
        );
        let theirs_stem = entry["new_stem"].as_str().unwrap();
        assert_eq!(
            &stem[13..],
            &theirs_stem[13..],
            "[{name}] stem 标题段不一致: {stem} vs {theirs_stem}"
        );
        assert_date_part(&stem[..13], name);
        assert_date_part(&theirs_stem[..13], name);

        let (new_path, status) = rename_video(&vp_str, &stem, None);
        assert_eq!(
            status,
            entry["rename_status"].as_str().unwrap(),
            "[{name}] rename status"
        );
        let renamed = Path::new(&new_path)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();
        assert_eq!(
            &renamed[13..],
            &entry["renamed_to"].as_str().unwrap()[13..],
            "[{name}] renamed_to 不一致"
        );
        drop(new_path);

        // ── partial_hash ──
        // 重命名后文件已移动，用原始视频副本重算
        let vp2 = work.path().join("again.mp4");
        std::fs::copy(&src, &vp2).unwrap();
        let ph = hammy_engine::dedup::partial_hash(&vp2.to_string_lossy());
        assert_eq!(
            ph.as_deref(),
            entry["partial_hash"].as_str(),
            "[{name}] partial_hash 不一致"
        );
    }
}

#[test]
#[ignore]
fn golden_tree() {
    let tree = golden_dir().join("tree");
    assert!(tree.exists(), "tree fixture 缺失");

    // ── collector 扫描序 ──
    let videos = VideoCollector::collect(&[tree.to_string_lossy().to_string()]);
    let rels: Vec<String> = videos
        .iter()
        .map(|p| {
            Path::new(p)
                .strip_prefix(&tree)
                .unwrap()
                .to_string_lossy()
                .to_string()
        })
        .collect();
    let theirs: Vec<String> = tree_fixture()["scan"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        rels, theirs,
        "扫描顺序不一致\nmine={rels:?}\ntheirs={theirs:?}"
    );

    // ── 去重分组 ──
    let mut paths: Vec<String> = ["video.mp4", "video (1).mp4", "other.mp4", "unique.mp4"]
        .iter()
        .map(|n| tree.join("dups").join(n).to_string_lossy().to_string())
        .collect();
    paths.push(
        tree.join("dups")
            .join("deep2")
            .join("x.mp4")
            .to_string_lossy()
            .to_string(),
    );
    let groups = find_duplicates(&paths, None);
    let mine: Vec<Value> = groups
        .iter()
        .map(|g| {
            serde_json::json!({
                "keeps": rels_of(&g.keeps, &tree),
                "remove": rels_of(&g.remove, &tree),
                "size": g.size,
            })
        })
        .collect();
    let theirs_groups: Vec<Value> = tree_fixture()["dup_groups"].as_array().unwrap().clone();
    assert_eq!(mine, theirs_groups, "去重分组不一致");

    // ── partial_hash ──
    let ph = hammy_engine::dedup::partial_hash(&paths[0]);
    assert_eq!(
        ph.as_deref(),
        tree_fixture()["dup_hash"].as_str(),
        "partial_hash 不一致"
    );
}

fn rels_of(paths: &[String], tree: &Path) -> Vec<String> {
    paths
        .iter()
        .map(|p| {
            Path::new(p)
                .strip_prefix(tree)
                .unwrap()
                .to_string_lossy()
                .to_string()
        })
        .collect()
}

fn normalize_processed_at(xml: &str) -> String {
    let mut out = String::with_capacity(xml.len());
    for line in xml.lines() {
        if line.trim_start().starts_with("<processed_at>") {
            out.push_str("        <processed_at>T</processed_at>\n");
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn assert_date_part(s: &str, name: &str) {
    assert_eq!(s.len(), 13, "[{name}] 日期段长度: {s}");
    for (i, c) in s.bytes().enumerate() {
        if i == 8 {
            assert_eq!(c, b'-', "[{name}] 日期段: {s}");
        } else {
            assert!(c.is_ascii_digit(), "[{name}] 日期段: {s}");
        }
    }
}

/// md5（测试辅助；与 Python hashlib.md5 一致）
fn md5_hash(data: &[u8]) -> String {
    use md5::Digest;
    let mut h = md5::Md5::new();
    h.update(data);
    let d = h.finalize();
    d.iter().map(|b| format!("{b:02x}")).collect()
}
