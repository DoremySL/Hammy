//! 真 ffmpeg 集成测试（--ignored，需本机 ffmpeg + 测试视频）。
//! 运行：cargo test --lib -- --ignored
//! 工具路径通过环境变量 HAMMY_FFMPEG / HAMMY_FFPROBE 提供（缺省走 find_tool）。
#![allow(dead_code)]

use hammy_engine::config::Config;
use hammy_engine::dependencies::{FFmpegTools, find_tool};
use hammy_engine::similarity::AtomicCancel;
use hammy_engine::subprocess::RealSubprocessRunner;
use hammy_engine::video::{VideoCtx, probe_and_extract_keyframes};
use std::path::PathBuf;
use std::sync::OnceLock;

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

fn test_video(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../测试视频")
        .join(name)
}

#[test]
#[ignore]
fn real_probe_and_extract_mp4() {
    let path = test_video("1 (2).mp4");
    if !path.exists() {
        eprintln!("测试视频缺失，跳过: {}", path.display());
        return;
    }
    let runner = RealSubprocessRunner;
    let ctx = VideoCtx {
        tools: tools(),
        runner: &runner,
    };
    let cfg = Config::default();
    let stop = AtomicCancel::new();
    let (meta, frames) =
        probe_and_extract_keyframes(&path.to_string_lossy(), &cfg, &stop, None, &ctx)
            .expect("probe_and_extract_keyframes 失败");
    println!(
        "duration={}s format={} size={}",
        meta.duration, meta.format_name, meta.size
    );
    println!(
        "video={}x{} codec={:?}",
        meta.video.as_ref().and_then(|v| v.width).unwrap_or(0),
        meta.video.as_ref().and_then(|v| v.height).unwrap_or(0),
        meta.video.as_ref().and_then(|v| v.codec.clone())
    );
    println!("audio_count={} frames={}", meta.audio.len(), frames.len());
    assert!(meta.duration > 0.0, "duration 应为正");
    assert!(meta.video.is_some(), "应有视频流");
    // 注意：select_sampled_timestamps 跨点位去重（Python 同语义），
    // 实际帧数可以少于 点位×每点帧数
    assert!(!frames.is_empty(), "auto 模式应抽到帧");
    // 每帧应为合法 JPEG（SOI 魔数）且 base64 可解
    use base64::Engine;
    for f in &frames {
        let raw = base64::engine::general_purpose::STANDARD
            .decode(&f.b64)
            .expect("base64 解码失败");
        assert!(raw.starts_with(&[0xff, 0xd8]), "帧不是 JPEG");
        assert!(raw.len() > 1000, "帧过小: {} bytes", raw.len());
    }
}

#[test]
#[ignore]
fn real_weak_container_rejected() {
    // 弱索引容器（未转封装）不进抽取：返回元数据 + 空帧
    let path = test_video("hammy_bench 多种编码与容器/batch_01.ts");
    if !path.exists() {
        eprintln!("测试视频缺失，跳过");
        return;
    }
    let runner = RealSubprocessRunner;
    let ctx = VideoCtx {
        tools: tools(),
        runner: &runner,
    };
    let stop = AtomicCancel::new();
    let (meta, frames) = probe_and_extract_keyframes(
        &path.to_string_lossy(),
        &Config::default(),
        &stop,
        None,
        &ctx,
    )
    .expect("probe_and_extract_keyframes 失败");
    println!("duration={} frames={}", meta.duration, frames.len());
    assert!(meta.duration > 0.0);
    assert!(frames.is_empty(), "弱索引容器应明确失败（0 帧）");
}
