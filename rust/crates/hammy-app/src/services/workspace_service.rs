//! workspace_service — 业务逻辑：还原、对账、清理、统计（Python `gui_app/workspace_service.py` 对位）。

use std::fs;
use std::io;
use std::path::Path;

use serde_json::{json, Value};

use hammy_engine::naming::{path_stem, rename_companion_files};
use hammy_engine::utils::{normcase_normpath, path_exists, to_long_path};

use crate::services::discovery::{clear_probe_cache, clear_thumbnail_cache, invalidate_thumbnail};
use crate::services::py_compat::truthy;
use crate::services::sqlite_util::{
    remove_db_files, with_db, with_db_tx, CACHE_SCHEMA, WORKSPACE_SCHEMA,
};
use crate::services::workspace_paths::{cache_db_file, thumb_dir, workspace_db_file};
use crate::services::workspace_store::{
    get_history_by_id, remove_history_by_id, remove_history_by_keys, save_history,
    save_manifest_inner, update_adhoc_path_inner,
};

// ═══ 还原功能 ══════════════════════════════════════════════════

/// Python 对位 f"{entry.get(k, '')}" 的 str() 渲染（缺失 → ""、null → "None"、bool → "True"/"False"）。
fn py_status_display(v: Option<&Value>) -> String {
    match v {
        None => String::new(),
        Some(Value::Null) => "None".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Some(Value::Number(n)) => n.to_string(),
        Some(other) => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// 取路径卷前缀（盘符或 UNC 根），用于跨卷报错提示。
fn drive_prefix(p: &str) -> String {
    match Path::new(p).components().next() {
        Some(std::path::Component::Prefix(pre)) => pre.as_os_str().to_string_lossy().into_owned(),
        _ => String::new(),
    }
}

fn file_name_of(p: &str) -> String {
    Path::new(p)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// 还原一个视频：把现名 rename 回原名 + 删除视频目录里已导出的 NFO。
pub fn restore_video(vid: &str) -> io::Result<Value> {
    // Python `with workspace_store._lock` 对位：全程持有复合操作锁
    let _g = crate::services::workspace_store::store_lock();
    restore_video_inner(vid)
}

fn restore_video_inner(vid: &str) -> io::Result<Value> {
    let Some(entry) = get_history_by_id(vid) else {
        return Ok(json!({"ok": false, "message": "未找到还原记录"}));
    };
    // Python: entry.get(k, "") —— 真值判断与相等比较作用于原值
    let original_raw = entry.get("original_path");
    let new_raw = entry.get("new_path");
    let status_raw = entry.get("status");
    let original_path = match original_raw {
        Some(Value::String(s)) => s.clone(),
        _ => String::new(),
    };
    let new_path = match new_raw {
        Some(Value::String(s)) => s.clone(),
        _ => String::new(),
    };

    // Python: status not in ("ok", "skipped") —— 原值比较（仅字面量命中）
    if !matches!(status_raw, Some(Value::String(s)) if s == "ok" || s == "skipped") {
        return Ok(json!({
            "ok": false,
            "message": format!("该视频状态为 {}，无法还原", py_status_display(status_raw)),
        }));
    }

    // Python: if not original_path or not new_path or original_path == new_path（原值比较）
    if !truthy(original_raw) || !truthy(new_raw) || original_raw == new_raw {
        // 文件名未变化，无需重命名，但删除 history 使其回到待处理
        remove_history_by_id(vid)?;
        return Ok(json!({"ok": true, "message": "文件名未变化，已从已处理中移除"}));
    }

    if !path_exists(&new_path) {
        return Ok(json!({
            "ok": false,
            "message": format!("新文件已不存在: {new_path}"),
        }));
    }

    if path_exists(&original_path) {
        return Ok(json!({
            "ok": false,
            "message": format!("原文件名已存在，跳过避免覆盖: {original_path}"),
        }));
    }

    if let Err(e) = fs::rename(to_long_path(&new_path), to_long_path(&original_path)) {
        let new_drive = drive_prefix(&new_path);
        let orig_drive = drive_prefix(&original_path);
        if !new_drive.eq_ignore_ascii_case(&orig_drive) {
            return Ok(json!({
                "ok": false,
                "message": format!(
                    "跨磁盘卷无法原子重命名（{new_drive} → {orig_drive}）。\
            请手动移动文件：\n  {new_path}\n  → {original_path}"
                ),
            }));
        }
        return Ok(json!({
            "ok": false,
            "message": format!("重命名失败: {e}"),
        }));
    }

    rename_companion_files(
        Path::new(&new_path),
        Path::new(&original_path),
        &[".srt", ".zh.srt"],
    );

    // 删除视频目录里已导出的 NFO 与海报（若有）
    let exported_nfo = Path::new(&new_path).with_extension("nfo");
    if path_exists(&exported_nfo) {
        let _ = fs::remove_file(to_long_path(&exported_nfo));
    }

    let new_p = Path::new(&new_path);
    let exported_poster = new_p
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .join(format!("{}-poster.jpg", path_stem(new_p)));
    if path_exists(&exported_poster) {
        let _ = fs::remove_file(to_long_path(&exported_poster));
    }

    update_adhoc_path_inner(&new_path, &original_path)?;

    remove_history_by_id(vid)?;

    Ok(json!({
        "ok": true,
        "message": format!("已还原: {} → {}", file_name_of(&new_path), file_name_of(&original_path)),
        "original_path": original_path,
        "new_path": new_path,
    }))
}

/// 批量还原多个视频的原文件名。
pub fn restore_videos(vids: &[String]) -> io::Result<Value> {
    let _g = crate::services::workspace_store::store_lock();
    let mut ok = 0usize;
    let mut failed = 0usize;
    let mut msgs: Vec<String> = Vec::new();
    for vid in vids {
        let r = restore_video_inner(vid)?;
        if r.get("ok").and_then(Value::as_bool).unwrap_or(false) {
            ok += 1;
        } else {
            failed += 1;
            // Python: if r.get("message"):（真值判断）
            match r.get("message") {
                Some(Value::String(m)) if !m.is_empty() => msgs.push(m.clone()),
                _ => {}
            }
        }
    }
    let messages: Vec<Value> = msgs.into_iter().take(10).map(Value::String).collect();
    Ok(json!({
        "ok": failed == 0,
        "ok_count": ok,
        "failed_count": failed,
        "messages": messages,
    }))
}

/// 按现路径（含 skipped 的原路径）批量删除匹配的 history 条目并清理缩略图。
pub fn remove_history_for_paths(paths: &[String]) -> io::Result<usize> {
    let targets: std::collections::HashSet<String> = paths
        .iter()
        .filter(|p| !p.is_empty())
        .map(|p| normcase_normpath(p))
        .collect();
    if targets.is_empty() {
        return Ok(0);
    }
    let _g = crate::services::workspace_store::store_lock();
    let db = workspace_db_file();
    if !db.exists() {
        return Ok(0);
    }
    let rows = with_db(&db, WORKSPACE_SCHEMA, false, |conn| {
        let mut stmt =
            conn.prepare("SELECT id, status, original_path, new_path FROM history")?;
        let res = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(res)
    })?;

    let mut matched: Vec<(String, String)> = Vec::new();
    let mut vids: Vec<String> = Vec::new();
    for (vid, status, orig_p, new_p) in rows {
        let hit = (!new_p.is_empty() && targets.contains(&normcase_normpath(&new_p)))
            || (status == "skipped"
                && !orig_p.is_empty()
                && targets.contains(&normcase_normpath(&orig_p)));
        if hit {
            if !vid.is_empty() {
                vids.push(vid.clone());
            }
            matched.push((vid, orig_p));
        }
    }
    if matched.is_empty() {
        return Ok(0);
    }
    remove_history_by_keys(&matched)?;
    for vid in &vids {
        invalidate_thumbnail(vid);
    }
    Ok(matched.len())
}

/// 按现路径（含 skipped 的原路径）删除匹配的 history 条目，同时清理缩略图。
pub fn remove_history_for_path(path: &str) -> io::Result<bool> {
    Ok(remove_history_for_paths(std::slice::from_ref(&path.to_string()))? > 0)
}

// ═══ Reconcile：history 与磁盘对账 ═════════════════════════════

/// 统计 history 中文件在磁盘上的实际状态。返回 {total, alive, missing}。
pub fn reconcile_history() -> Value {
    let db = workspace_db_file();
    if !db.exists() {
        return json!({"total": 0, "alive": 0, "missing": 0});
    }
    let rows = with_db(&db, WORKSPACE_SCHEMA, false, |conn| {
        let mut stmt = conn.prepare("SELECT new_path, original_path FROM history")?;
        let res = stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(res)
    })
    .unwrap_or_default();
    let total = rows.len();
    let mut alive = 0usize;
    for (new_p, orig_p) in &rows {
        let np = if !new_p.is_empty() { new_p } else { orig_p };
        if !np.is_empty() && path_exists(np) {
            alive += 1;
        }
    }
    json!({"total": total, "alive": alive, "missing": total - alive})
}

/// 清理 history 中磁盘上已不存在的记录 + 孤立缩略图。返回 {removed, thumbs}。
pub fn prune_missing_history() -> io::Result<Value> {
    let _g = crate::services::workspace_store::store_lock();
    let db = workspace_db_file();
    if !db.exists() {
        return Ok(json!({"removed": 0, "thumbs": 0}));
    }
    let rows = with_db(&db, WORKSPACE_SCHEMA, false, |conn| {
        let mut stmt = conn.prepare("SELECT id, original_path, new_path FROM history")?;
        let res = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(res)
    })?;
    let mut missing: Vec<(String, String)> = Vec::new();
    let mut removed_vids: Vec<String> = Vec::new();
    for (id, orig_p, new_p) in rows {
        let np = if !new_p.is_empty() { &new_p } else { &orig_p };
        if np.is_empty() || !path_exists(np) {
            if !id.is_empty() {
                removed_vids.push(id.clone());
            }
            missing.push((id, orig_p));
        }
    }
    if !missing.is_empty() {
        remove_history_by_keys(&missing)?;
    }

    let mut removed_thumbs = 0usize;
    let thumbs = thumb_dir();
    for vid in &removed_vids {
        let tp = thumbs.join(format!("{vid}.jpg"));
        let existed = path_exists(&tp);
        invalidate_thumbnail(vid);
        if existed && !path_exists(&tp) {
            removed_thumbs += 1;
        }
    }
    Ok(json!({
        "removed": missing.len(),
        "thumbs": removed_thumbs,
    }))
}

// ═══ 清除全部缓存 ══════════════════════════════════════════════

/// 删除目录下所有文件，返回成功删除的数量（单文件失败吞掉）。
fn _clear_dir(d: &Path) -> io::Result<usize> {
    if !d.exists() {
        return Ok(0);
    }
    let mut count = 0usize;
    for entry in fs::read_dir(d)? {
        let entry = entry?;
        if !entry.path().is_file() {
            continue;
        }
        if fs::remove_file(entry.path()).is_ok() {
            count += 1;
        }
    }
    Ok(count)
}

fn _compact_cache_db() -> io::Result<()> {
    let db = cache_db_file();
    if !db.exists() {
        return Ok(());
    }
    let empty = with_db(&db, CACHE_SCHEMA, true, |conn| {
        let c1: i64 = conn.query_row("SELECT COUNT(*) FROM probe_cache", [], |r| r.get(0))?;
        let c2: i64 =
            conn.query_row("SELECT COUNT(*) FROM probe_kf_cache", [], |r| r.get(0))?;
        let c3: i64 =
            conn.query_row("SELECT COUNT(*) FROM similar_cache", [], |r| r.get(0))?;
        let total = c1 + c2 + c3;
        if total > 0 {
            conn.execute("VACUUM", [])?;
        }
        Ok(total == 0)
    })?;
    if empty {
        remove_db_files(&db);
    }
    Ok(())
}

/// 清除工作区缓存（视频本体不受影响）。
pub fn clear_workspace_cache(
    clear_history: bool,
    clear_thumbs: bool,
    clear_manifest: bool,
    clear_probe: bool,
    clear_similar: bool,
) -> io::Result<Value> {
    let _g = crate::services::workspace_store::store_lock();
    let mut cleared = json!({
        "history": 0,
        "thumbs": 0,
        "manifest": false,
        "probe": false,
        "similar": false,
    });
    if clear_history {
        save_history(&json!({"entries": []}))?;
        cleared["history"] = json!(1);
    }
    if clear_thumbs {
        clear_thumbnail_cache();
        cleared["thumbs"] = json!(_clear_dir(&thumb_dir())?);
    }
    if clear_manifest {
        save_manifest_inner(&json!({
            "roots": [],
            "adhoc_files": []
        }))?;
        cleared["manifest"] = json!(true);
    }
    if clear_probe {
        clear_probe_cache();
        hammy_engine::video::clear_probe_cache();
        cleared["probe"] = json!(true);
    }
    if clear_similar {
        let db = cache_db_file();
        if db.exists() {
            let _ = with_db_tx(&db, CACHE_SCHEMA, true, |tx| {
                tx.execute("DELETE FROM similar_cache", [])?;
                Ok(())
            });
        }
        cleared["similar"] = json!(true);
    }
    if clear_probe || clear_similar {
        let _ = _compact_cache_db();
    }
    Ok(json!({"ok": true, "cleared": cleared}))
}

// ═══ 缓存统计（仅在打开缓存清理页时调用） ═════════════════════

/// 单次遍历目录，返回 {count, size}。
fn _dir_stats(d: &Path) -> Value {
    let mut count = 0u64;
    let mut size = 0u64;
    if let Ok(read) = fs::read_dir(d) {
        for entry in read.flatten() {
            let Ok(md) = fs::metadata(entry.path()) else {
                continue;
            };
            if md.is_file() {
                count += 1;
                size += md.len();
            }
        }
    }
    json!({"count": count, "size": size})
}

fn _cache_stats() -> (Value, Value) {
    let zero = || json!({"count": 0, "size": 0});
    let db = cache_db_file();
    if !db.exists() {
        return (zero(), zero());
    }
    with_db(&db, CACHE_SCHEMA, true, |conn| {
        let (c1, s1): (i64, i64) = conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(octet_length(path_key) + octet_length(resolution)
             + octet_length(codec) + octet_length(audio_codec) + 24), 0) FROM probe_cache",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let (c2, s2): (i64, i64) = conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(octet_length(cache_key) + octet_length(fp)
             + octet_length(meta_json) + octet_length(key_ts_json)), 0) FROM probe_kf_cache",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let (sc, ss): (i64, i64) = conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(octet_length(path_key) + octet_length(mode)
             + octet_length(windows_json) + 16), 0) FROM similar_cache",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        Ok((
            json!({"count": c1 + c2, "size": s1 + s2}),
            json!({"count": sc, "size": ss}),
        ))
    })
    .unwrap_or_else(|_| (zero(), zero()))
}

/// 缓存清理页统计：已处理/失效记录 + 缓存条数与体积。
pub fn workspace_stats() -> Value {
    let rec = reconcile_history();
    let (probe, similar) = _cache_stats();
    json!({
        "ok": true,
        "history_count": rec["total"].clone(),
        "missing_count": rec["missing"].clone(),
        "thumb": _dir_stats(&thumb_dir()),
        "probe": probe,
        "similar": similar,
    })
}

// ═══ 单元测试：仅覆盖不依赖 workspace root override 的纯函数 ═══
// （触盘测试在 tests/prompts_workspace_nfo_import_tests.rs 独立二进制串行运行。）

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drive_prefix_cases() {
        assert_eq!(drive_prefix("C:\\x\\y"), "C:");
        assert_eq!(drive_prefix("\\\\server\\share\\x"), "\\\\server\\share");
        assert_eq!(drive_prefix("x/y"), "");
    }
}
