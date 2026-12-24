//! 性能基准（`#[ignore]` 计时测试）：`cargo test --release -p hammy-engine bench -- --ignored --nocapture`。

use std::time::Instant;

use crate::collector::is_video_file;
use crate::naming::match_subtitle_files;
use crate::similarity::{align, scan_mode};
use crate::term_recall::TermRecall;
use serde_json::json;

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 33
}

fn bench_items(n: usize) -> serde_json::Value {
    let mut items = Vec::with_capacity(n);
    for i in 0..n {
        let desc = format!("测试描述 {i}： 场景说明文本");
        let related = if i % 3 == 0 {
            format!("alias_{i} alt-name-{i}")
        } else if i % 3 == 1 {
            format!("别名{i}")
        } else {
            String::new()
        };
        items.push(json!({
            "keyword": if i % 4 == 0 {
                json!(format!("标签{i}"))
            } else if i % 4 == 1 {
                json!(format!("latin_tag_{i}"))
            } else if i % 4 == 2 {
                json!(format!("Multi Word {i}"))
            } else {
                json!(format!("compound_tag-{i}"))
            },
            "description": desc,
            "related": related,
            "group": if i % 5 == 0 { "分组A" } else { "分组B" },
        }));
    }
    json!(items)
}

fn query_text(seed: &mut u64, items_len: usize) -> String {
    let mut words = Vec::new();
    for _ in 0..3 {
        let i = (lcg(seed) as usize) % items_len;
        if i.is_multiple_of(4) {
            words.push(format!("标签{i}"));
        } else if i % 4 == 1 {
            words.push(format!("latin_tag_{i}"));
        } else if i % 4 == 2 {
            words.push(format!("multi word {i}"));
        } else {
            words.push(format!("compound_tag-{i}"));
        }
    }
    words.push("背景是夜晚的城市街道，主角缓慢走进一栋旧公寓".to_string());
    words.join("，")
}

#[test]
#[ignore]
fn bench_term_recall_build() {
    let items = bench_items(2000);
    let t = Instant::now();
    let tr = TermRecall::from_json(&items, 40, None, None, 20, "on");
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(tr.total_items, 2000);
    println!("bench_term_recall_build: {ms:.1} ms");
}

#[test]
#[ignore]
fn bench_term_recall_recall() {
    let items = bench_items(2000);
    let tr = TermRecall::from_json(&items, 40, None, None, 20, "on");
    let mut seed = 0xDEADBEEFu64;
    let queries: Vec<String> = (0..200)
        .map(|_| {
            let mut s2 = seed;
            let q = query_text(&mut s2, 2000);
            seed = s2;
            q
        })
        .collect();
    let t = Instant::now();
    let mut hits = 0usize;
    for q in &queries {
        let mut parts = std::collections::BTreeMap::new();
        parts.insert("filename".to_string(), q.clone());
        parts.insert("aux".to_string(), String::new());
        hits += tr.merged_injection(&parts, &[], &[]).1.len();
    }
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    assert!(hits > 0);
    println!("bench_term_recall_recall: {ms:.1} ms（{hits} 次命中）");
}

#[test]
#[ignore]
fn bench_similarity_align() {
    let mut seed = 0xC0FFEEu64;
    let n = 300;
    let mut fa: Vec<(f64, u64)> = Vec::with_capacity(n);
    let mut fb: Vec<(f64, u64)> = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64;
        let h = lcg(&mut seed);
        fa.push((t, h));
        // b 相对 a 平移 0.3s 且一半帧哈希一致（半相似，迫使主循环跑满）
        let j = i as f64 + 0.3;
        let h2 = if i % 2 == 0 { h } else { lcg(&mut seed) };
        fb.push((j, h2));
    }
    let mode = scan_mode("normal").unwrap();
    let t = Instant::now();
    let mut r = None;
    for _ in 0..10 {
        r = align(&[fa.clone()], &[fb.clone()], 0.3, 300.0, 300.3, false, mode);
    }
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    assert!(r.is_some(), "300 帧半相似对必须可行对齐");
    println!("bench_similarity_align(10 次): {ms:.1} ms");
}

#[test]
#[ignore]
fn bench_preprocess() {
    use crate::preprocess::{preprocess_frame_signature, thumbnail_jpeg};
    use jpeg_encoder::ColorType;
    let (w, h) = (672u16, 380u16);
    let mut bufs = Vec::with_capacity(200);
    for i in 0..200 {
        // 一半带黑边（上/下各 40 行黑）→ 裁剪重编码路径；一半干净 → 原样复用
        let mut px = vec![0u8; w as usize * h as usize * 3];
        let top = if i % 2 == 0 { 40usize } else { 0 };
        let bottom = h as usize - if i % 2 == 0 { 40 } else { 0 };
        for y in top..bottom {
            for x in 0..w as usize {
                let j = (y * w as usize + x) * 3;
                // 横向渐变：避免整帧纯色被 flat 检查剔除
                let d = (x % 60) as u8;
                px[j] = 200 - d;
                px[j + 1] = 180;
                px[j + 2] = 160 + d;
            }
        }
        let mut buf = std::io::Cursor::new(Vec::new());
        let enc = jpeg_encoder::Encoder::new(&mut buf, 92);
        enc.encode(&px, w, h, ColorType::Rgb).unwrap();
        bufs.push(buf.into_inner());
    }
    let t = Instant::now();
    let mut alive = 0usize;
    for b in &bufs {
        if preprocess_frame_signature(b, None).is_some() {
            alive += 1;
        }
    }
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(alive, 200);
    println!("bench_preprocess(200 帧 672×380，半数黑边): {ms:.1} ms");
    let t = Instant::now();
    for b in &bufs {
        let _ = thumbnail_jpeg(b, 320);
    }
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    println!("bench_thumbnail_jpeg(200 帧 → 320): {ms:.1} ms");
}

#[test]
#[ignore]
fn bench_naming_subtitle_match() {
    let videos: Vec<String> = (0..200)
        .map(|i| format!("视频库/视频_编号{i}.mp4"))
        .collect();
    let mut seed = 0x1234ABCDu64;
    let mut subs: Vec<String> = Vec::new();
    for i in 0..400u64 {
        let v = (lcg(&mut seed) as usize) % 200;
        let lang = ["chi", "eng", "jpn"][i as usize % 3];
        subs.push(format!("视频库/视频_编号{v}.{lang}.srt"));
    }
    let t = Instant::now();
    let out = match_subtitle_files(&videos, &subs);
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    assert!(!out.is_empty());
    println!(
        "bench_naming_subtitle_match: {ms:.1} ms（{} 组）",
        out.len()
    );
}

#[test]
#[ignore]
fn bench_collector_is_video_file() {
    let exts = [
        "mp4", "mkv", "avi", "wmv", "ts", "txt", "jpg", "nfo", "srt", "MP4", "Mkv", "ssa",
    ];
    let mut seed = 0xBEEFu64;
    let paths: Vec<String> = (0..20000)
        .map(|i| {
            let e = exts[(lcg(&mut seed) as usize) % exts.len()];
            format!("视频库/file_{i}.{e}")
        })
        .collect();
    let t = Instant::now();
    let mut n = 0usize;
    for p in &paths {
        if is_video_file(p) {
            n += 1;
        }
    }
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    assert!(n > 0);
    println!("bench_collector_is_video_file: {ms:.1} ms（{n} 视频判定）");
}
