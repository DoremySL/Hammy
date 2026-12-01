//! 性能基准（`#[ignore]` 计时测试）：`cargo test --release -p hammy-app bench -- --ignored --nocapture`。

use std::time::Instant;

use serde_json::json;

use crate::services::workspace_paths::set_workspace_root_for_tests;
use crate::services::workspace_store::{
    append_history_entry, begin_batch, flush_batch, reset_for_tests,
};

/// 确定性伪随机数（LCG）。
fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 33
}

fn hist_entry(i: u64, seed: &mut u64) -> serde_json::Value {
    json!({
        "id": format!("vid_{:08x}", lcg(seed)),
        "original_path": format!("D:/lib/视频_编号{i}.mp4"),
        "new_path": format!("D:/lib/[2024.01] 标题示例 {i} [1280x720].mp4"),
        "title": format!("标题示例 {i}"),
        "plot": "这是一段用于填充 history 体积的剧情简介文本，长度接近真实记录。".repeat(3),
        "tags": ["标签A", "标签B", "标签C"],
        "status": "done",
    })
}

/// 基准：批量模式追加 history（预置 2000 条，追加 500 条——每条去重需扫全表）。
#[test]
#[ignore]
fn bench_history_append() {
    use crate::services::test_util::test_lock;
    let _g = test_lock();
    let dir = std::env::temp_dir().join(format!("hammy_bench_hist_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    set_workspace_root_for_tests(dir.clone());
    reset_for_tests();
    let mut seed = 0x5EEDu64;
    for i in 0..2000u64 {
        append_history_entry(&hist_entry(i, &mut seed)).unwrap();
    }
    begin_batch();
    let t = Instant::now();
    let mut s2 = seed;
    for i in 2000..2500u64 {
        let e = hist_entry(i, &mut s2);
        append_history_entry(&e).unwrap();
    }
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let _ = flush_batch(false);
    println!("bench_history_append(500 条入 2000 条库): {ms:.1} ms");
    let _ = std::fs::remove_dir_all(&dir);
}

/// 基准：history 按 id 查找（2000 条库 × 500 次查询）。
#[test]
#[ignore]
fn bench_history_by_id() {
    use crate::services::test_util::test_lock;
    let _g = test_lock();
    let dir = std::env::temp_dir().join(format!("hammy_bench_hist_q_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    set_workspace_root_for_tests(dir.clone());
    reset_for_tests();
    let mut seed = 0x5EEDu64;
    let mut ids = Vec::new();
    for i in 0..2000u64 {
        let e = hist_entry(i, &mut seed);
        ids.push(e["id"].as_str().unwrap().to_string());
        append_history_entry(&e).unwrap();
    }
    let t = Instant::now();
    let mut found = 0usize;
    for i in 0..500usize {
        if crate::services::workspace_store::get_history_by_id(&ids[i * 4 % 2000]).is_some() {
            found += 1;
        }
    }
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(found, 500);
    println!("bench_history_by_id(2000 条库 × 500 次): {ms:.1} ms");
    let _ = std::fs::remove_dir_all(&dir);
}
