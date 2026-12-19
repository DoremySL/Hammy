//! workspace_service — 业务逻辑：缓存路径解析、还原、对账、清理、统计（Python `gui_app/workspace_service.py` 对位）。

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::SystemTime;

use serde_json::{json, Value};

use hammy_engine::naming::path_stem;
use hammy_engine::utils::{normcase_normpath, path_exists, path_stat, to_long_path};

use crate::services::discovery::{clear_probe_cache, invalidate_thumbnail};
use crate::services::workspace_paths::{
    nfo_dir, probe_cache_file, probe_kf_cache_file, similar_cache_file, thumb_dir,
};
use crate::services::workspace_store::{
    get_history_by_id, load_history, remove_history_by_id_inner, save_history_inner,
    save_manifest_inner, update_adhoc_path_inner,
};

// ═══ 缓存路径解析 ══════════════════════════════════════════════

/// 查找缓存的 NFO 文件（<stable_id>.nfo，处理时由管线直接以此名写入）。
pub fn find_cached_nfo(vid: &str) -> Option<PathBuf> {
    let p = nfo_dir().join(format!("{vid}.nfo"));
    if p.exists() {
        Some(p)
    } else {
        None
    }
}

// ═══ 还原功能 ══════════════════════════════════════════════════

/// Python 对位 `entry.get(k, "")` 的「原值」真值（null/缺失/False/0/空容器均为 falsy）。
fn py_field_truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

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

/// Python 对位 `e.get("new_path") or e.get("original_path") or ""`：返回首个 Python 真值。
fn or_chain_str<'a>(e: &'a Value, keys: &[&str]) -> Option<&'a str> {
    for k in keys {
        match e.get(k) {
            Some(Value::String(s)) if !s.is_empty() => return Some(s),
            _ => {}
        }
    }
    None
}

/// Python 对位 `os.path.splitdrive`（ntpath.splitroot 语义；python 3.14 探针锁定，
/// 普通 UNC 为「第四个分隔符」规则，扩展前缀 `\\?\`/`\\.\` 见测试）。
fn _split_drive(p: &str) -> (String, String) {
    let b = p.as_bytes();
    let is_sep = |c: u8| c == b'\\' || c == b'/';
    // 1) 盘符
    if b.len() >= 2 && b[1] == b':' && (b[0] as char).is_ascii_alphabetic() {
        return (p[..2].to_string(), p[2..].to_string());
    }
    // 2) UNC / 扩展前缀
    if b.len() >= 2 && is_sep(b[0]) && is_sep(b[1]) {
        // 在归一副本（/ → \）上找边界；字符 1:1 对应，按原串切分
        let norm: Vec<u8> = b
            .iter()
            .map(|&c| if c == b'/' { b'\\' } else { c })
            .collect();
        let find_from = |from: usize| {
            norm[from..]
                .iter()
                .position(|&c| c == b'\\')
                .map(|i| i + from)
        };
        // 扩展前缀 \\?\ / \\.\
        if b.len() > 2 && (b[2] == b'?' || b[2] == b'.') {
            // \\?\UNC\server\share 续接（大小写不敏感；\\.\ 无续接）
            if b[2] == b'?'
                && b.len() >= 8
                && norm[4..7].eq_ignore_ascii_case(b"UNC")
                && is_sep(norm[7])
            {
                return match find_from(8).and_then(|i1| find_from(i1 + 1).map(|i2| (i1, i2))) {
                    Some((_, i2)) => (p[..i2].to_string(), p[i2..].to_string()),
                    // server/share 边界缺失 → 整串计入 drive
                    None => (p.to_string(), String::new()),
                };
            }
            // 前缀后的组件到下一个分隔符
            return match find_from(4) {
                None => (p.to_string(), String::new()),
                Some(i) => (p[..i].to_string(), p[i..].to_string()),
            };
        }
        // 普通 UNC：第四个分隔符规则（p[0]、p[1] 已计两个）
        let mut seps = 2usize;
        for (i, &c) in b.iter().enumerate().skip(2) {
            if is_sep(c) {
                seps += 1;
                if seps == 4 {
                    return (p[..i].to_string(), p[i..].to_string());
                }
            }
        }
        return (p.to_string(), String::new());
    }
    (String::new(), p.to_string())
}

fn file_name_of(p: &str) -> String {
    Path::new(p)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// 字幕等附件跟随还原；Python `_rename_companion_files` 对位（后缀子集由调用方传入）。
fn _rename_companion_files(new_video: &str, original_video: &str, suffixes: &[&str]) {
    let old_video = Path::new(new_video);
    let new_target = Path::new(original_video);
    let old_stem = path_stem(old_video);
    let new_stem = path_stem(new_target);
    let Some(parent) = new_target.parent() else {
        return;
    };
    for suffix in suffixes {
        let old_file = parent.join(format!("{old_stem}{suffix}"));
        if !old_file.is_file() {
            continue;
        }
        let new_file = parent.join(format!("{new_stem}{suffix}"));
        // Python: new_file.exists()（无长路径前缀）
        if new_file.exists() {
            log::debug!(
                "[伴随] 目标已存在，跳过: {}",
                file_name_of(&new_file.to_string_lossy())
            );
            continue;
        }
        // Python: os.replace(to_long_path(old), to_long_path(new))，异常吞掉
        match fs::rename(to_long_path(&old_file), to_long_path(&new_file)) {
            Ok(()) => log::debug!(
                "[伴随] {} -> {}",
                file_name_of(&old_file.to_string_lossy()),
                file_name_of(&new_file.to_string_lossy())
            ),
            Err(e) => log::debug!(
                "[伴随] 重命名失败 {}: {e}",
                file_name_of(&old_file.to_string_lossy())
            ),
        }
    }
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
    if !py_field_truthy(original_raw) || !py_field_truthy(new_raw) || original_raw == new_raw {
        // 文件名未变化，无需重命名，但删除 history 使其回到待处理
        remove_history_by_id_inner(vid)?;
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

    // Python: os.replace(to_long_path(new), to_long_path(original))
    if let Err(e) = fs::rename(to_long_path(&new_path), to_long_path(&original_path)) {
        let (new_drive, _) = _split_drive(&new_path);
        let (orig_drive, _) = _split_drive(&original_path);
        if new_drive != orig_drive {
            return Ok(json!({
                "ok": false,
                "message": format!(
                    "跨磁盘卷无法原子重命名（{new_drive} → {orig_drive}）。\
            请手动移动文件：\n  {new_path}\n  → {original_path}"
                ),
            }));
        }
        // Python 文案 f"重命名失败: {e}"
        return Ok(json!({
            "ok": false,
            "message": format!("重命名失败: {e}"),
        }));
    }

    // 字幕等附件跟随还原（.srt/.zh.srt 改回原名；NFO 由下方删除逻辑处理）
    _rename_companion_files(&new_path, &original_path, &[".srt", ".zh.srt"]);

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

    remove_history_by_id_inner(vid)?;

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

/// 按现路径（new_path）删除匹配的 history 条目（去重移动已处理视频后调用），同时清理缩略图与缓存 NFO。
pub fn remove_history_for_path(path: &str) -> io::Result<bool> {
    let _g = crate::services::workspace_store::store_lock();
    let target = normcase_normpath(path);
    let mut vid = String::new();
    {
        let h = load_history();
        for e in h
            .get("entries")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            // Python: p = e.get("new_path")；if p and normcase(normpath(p)) == target
            let Some(Value::String(p)) = e.get("new_path") else {
                continue;
            };
            if p.is_empty() {
                continue;
            }
            if normcase_normpath(p) == target {
                // Python: vid = e.get("id") or ""
                vid = e
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                break;
            }
        }
        if !vid.is_empty() {
            remove_history_by_id_inner(&vid)?;
        }
    }
    if vid.is_empty() {
        return Ok(false);
    }
    invalidate_thumbnail(&vid);
    // Python: (NFO_DIR / f"{vid}.nfo").unlink(missing_ok=True) except OSError: pass
    let _ = fs::remove_file(nfo_dir().join(format!("{vid}.nfo")));
    Ok(true)
}

// ═══ Reconcile：history 与磁盘对账 ═════════════════════════════

/// 统计 history 中文件在磁盘上的实际状态。返回 {total, alive, missing}。
pub fn reconcile_history() -> Value {
    let h = load_history();
    let entries = h.get("entries").and_then(Value::as_array);
    let total = entries.map(|a| a.len()).unwrap_or(0);
    let mut alive = 0usize;
    for e in entries.into_iter().flatten() {
        // Python: np = e.get("new_path") or e.get("original_path") or ""
        if let Some(np) = or_chain_str(e, &["new_path", "original_path"]) {
            // Python: os.path.exists(np)（无长路径前缀）
            if Path::new(np).exists() {
                alive += 1;
            }
        }
    }
    json!({"total": total, "alive": alive, "missing": total - alive})
}

/// 清理 history 中磁盘上已不存在的记录 + 孤立缓存。返回 {removed, thumbs, nfos}。
pub fn prune_missing_history() -> io::Result<Value> {
    let _g = crate::services::workspace_store::store_lock();
    let h = load_history();
    let entries = h
        .get("entries")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut keep: Vec<Value> = Vec::new();
    let mut removed_entries: Vec<Value> = Vec::new();
    for e in entries {
        // Python: np = e.get("new_path") or e.get("original_path") or ""
        match or_chain_str(&e, &["new_path", "original_path"]) {
            Some(np) if Path::new(np).exists() => keep.push(e),
            _ => removed_entries.push(e),
        }
    }
    // Python: h["entries"] = keep; save_history(h)（保留 h 其余顶层键）
    let mut h = h;
    if let Some(obj) = h.as_object_mut() {
        obj.insert("entries".to_string(), Value::Array(keep));
    }
    save_history_inner(&h)?;

    let mut removed_thumbs = 0usize;
    let mut removed_nfos = 0usize;
    let thumbs = thumb_dir();
    let nfos = nfo_dir();
    for e in &removed_entries {
        // Python: vid = e.get("id") or ""；if vid: ...
        let Some(Value::String(vid)) = e.get("id") else {
            continue;
        };
        if vid.is_empty() {
            continue;
        }
        let tp = thumbs.join(format!("{vid}.jpg"));
        if tp.exists() {
            // Python: tp.unlink() except OSError: pass
            if fs::remove_file(&tp).is_ok() {
                removed_thumbs += 1;
            }
        }
        let nf = nfos.join(format!("{vid}.nfo"));
        if nf.exists() && fs::remove_file(&nf).is_ok() {
            removed_nfos += 1;
        }
    }
    Ok(json!({
        "removed": removed_entries.len(),
        "thumbs": removed_thumbs,
        "nfos": removed_nfos,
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
        // Python: if f.is_file()（跟随符号链接；目录不删）
        if !entry.path().is_file() {
            continue;
        }
        // Python: f.unlink() except OSError: pass
        if fs::remove_file(entry.path()).is_ok() {
            count += 1;
        }
    }
    Ok(count)
}

/// 清除工作区缓存（视频本体不受影响；六个开关由调用方显式传全）。
pub fn clear_workspace_cache(
    clear_history: bool,
    clear_thumbs: bool,
    clear_nfo: bool,
    clear_manifest: bool,
    clear_probe: bool,
    clear_similar: bool,
) -> io::Result<Value> {
    let _g = crate::services::workspace_store::store_lock();
    // 键序契约：history → thumbs → nfo → manifest → probe → similar
    let mut cleared = json!({
        "history": 0,
        "thumbs": 0,
        "nfo": 0,
        "manifest": false,
        "probe": false,
        "similar": false,
    });
    if clear_history {
        save_history_inner(&json!({"entries": []}))?;
        cleared["history"] = json!(1);
    }
    if clear_thumbs {
        cleared["thumbs"] = json!(_clear_dir(&thumb_dir())?);
    }
    if clear_nfo {
        cleared["nfo"] = json!(_clear_dir(&nfo_dir())?);
    }
    if clear_manifest {
        save_manifest_inner(&json!({
            "roots": [],
            "adhoc_files": []
        }))?;
        cleared["manifest"] = json!(true);
    }
    if clear_probe {
        // 探针缓存：磁盘文件 + 进程内热缓存一并清（discovery/关键帧探针各自负责）
        clear_probe_cache();
        hammy_engine::video::clear_probe_cache();
        cleared["probe"] = json!(true);
    }
    if clear_similar {
        // Python: SIMILAR_CACHE_FILE.unlink(missing_ok=True) except OSError: pass
        let _ = fs::remove_file(similar_cache_file());
        cleared["similar"] = json!(true);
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
            // Python: f.is_file() 跟随符号链接 → fs::metadata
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

/// JSON 顶层键数缓存的内存上限（Python `_JSON_COUNT_LIMIT = 64 * 1024 * 1024`）。
const _JSON_COUNT_LIMIT: u64 = 64 * 1024 * 1024;
/// 计数备忘录条目上限（Python：超过 32 全清）。
const _JSON_COUNT_MEMO_MAX: usize = 32;

/// Python 模块级 `_json_count_memo: Dict[(str, mtime, size), int]` 对位。
type _JsonCountMemo = HashMap<(String, Option<SystemTime>, u64), i64>;

static _JSON_COUNT_MEMO: LazyLock<Mutex<_JsonCountMemo>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn memo_lock() -> std::sync::MutexGuard<'static, _JsonCountMemo> {
    _JSON_COUNT_MEMO.lock().unwrap_or_else(|e| e.into_inner())
}

/// 在 text[start..] 处解析一个 JSON 值，返回 (值, 消耗字节数)；Python 对位 `dec.raw_decode(text, i)`。
fn json_raw_decode(text: &str, start: usize) -> Option<(Value, usize)> {
    let de = serde_json::Deserializer::from_str(&text[start..]);
    let mut stream = de.into_iter::<Value>();
    let v = stream.next()?.ok()?;
    Some((v, stream.byte_offset()))
}

/// 增量统计 JSON 顶层对象的键数（手写状态机，结构非法 → 0）。
fn _count_top_level_keys(text: &str) -> i64 {
    let b = text.as_bytes();
    let n = b.len();
    let skip_ws = |mut i: usize| -> usize {
        while i < n && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
            i += 1;
        }
        i
    };
    let mut i = skip_ws(0);
    if i >= n || b[i] != b'{' {
        return 0;
    }
    i = skip_ws(i + 1);
    let mut count: i64 = 0;
    while i < n {
        match b[i] {
            b'}' => return count,
            b',' => {
                i = skip_ws(i + 1);
            }
            b'"' => {
                let (_, consumed) = match json_raw_decode(text, i) {
                    Some(x) => x,
                    None => return 0,
                };
                i = skip_ws(i + consumed);
                if i >= n || b[i] != b':' {
                    return 0;
                }
                // 值（raw_decode 起点 = 冒号后的首个非空白处，consumed 相对该起点）
                let vstart = skip_ws(i + 1);
                let (_, consumed) = match json_raw_decode(text, vstart) {
                    Some(x) => x,
                    None => return 0,
                };
                count += 1;
                i = skip_ws(vstart + consumed);
            }
            _ => return 0,
        }
    }
    0
}

/// 单 JSON 缓存统计；count 为 -1 表示文件过大未解析条数。
fn _json_stats(p: &Path) -> Value {
    let st = match path_stat(p) {
        Ok(st) => st,
        Err(_) => return json!({"count": 0, "size": 0}),
    };
    let size = st.len();
    if size == 0 {
        return json!({"count": 0, "size": 0});
    }
    if size > _JSON_COUNT_LIMIT {
        return json!({"count": -1, "size": size});
    }
    let key = (p.to_string_lossy().into_owned(), st.modified().ok(), size);
    let cached = {
        let memo = memo_lock();
        memo.get(&key).copied()
    };
    let cached = match cached {
        Some(c) => c,
        None => {
            // Python: p.read_text(encoding="utf-8") 失败（OSError/ValueError）→ 0
            let cached = fs::read_to_string(to_long_path(p))
                .map(|t| _count_top_level_keys(&t))
                .unwrap_or(0);
            let mut memo = memo_lock();
            if memo.len() > _JSON_COUNT_MEMO_MAX {
                memo.clear();
            }
            memo.insert(key, cached);
            cached
        }
    };
    json!({"count": cached, "size": size})
}

/// 合并两个缓存统计；count=-1（过大未解析）保持 -1。
fn _sum_stats(a: Value, b: Value) -> Value {
    let ac = a["count"].as_i64().unwrap_or(0);
    let bc = b["count"].as_i64().unwrap_or(0);
    let count = if ac < 0 || bc < 0 { -1 } else { ac + bc };
    json!({
        "count": count,
        "size": a["size"].as_i64().unwrap_or(0) + b["size"].as_i64().unwrap_or(0),
    })
}

/// 缓存清理页统计：已处理/失效记录 + 四类缓存的条数与体积。
pub fn workspace_stats() -> Value {
    let rec = reconcile_history();
    json!({
        "ok": true,
        "history_count": rec["total"].clone(),
        "missing_count": rec["missing"].clone(),
        "thumb": _dir_stats(&thumb_dir()),
        "nfo": _dir_stats(&nfo_dir()),
        "probe": _sum_stats(_json_stats(&probe_cache_file()),
                            _json_stats(&probe_kf_cache_file())),
        "similar": _json_stats(&similar_cache_file()),
    })
}

// ═══ 单元测试：仅覆盖不依赖 workspace root override 的纯函数 ═══
// （触盘测试在 tests/prompts_workspace_nfo_import_tests.rs 独立二进制串行运行。）

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_file_for(tag: &str) -> PathBuf {
        let uniq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "hammy_svc_unit_{tag}_{}_{}",
            std::process::id(),
            uniq
        ))
    }

    /// _count_top_level_keys：嵌套/转义/尾逗号/非法输入。
    #[test]
    fn count_top_level_keys_cases() {
        assert_eq!(_count_top_level_keys(""), 0);
        assert_eq!(_count_top_level_keys("[]"), 0);
        assert_eq!(_count_top_level_keys("{}"), 0);
        assert_eq!(_count_top_level_keys(" {\"a\": 1} "), 1);
        assert_eq!(
            _count_top_level_keys(r#"{"a": 1, "b\\": {"c": 2}, "d": [1, {"e": 3}]}"#),
            3
        );
        // 尾逗号：Python 状态机在 ',' 后遇 '}' 返回已计数
        assert_eq!(_count_top_level_keys("{\"a\": 1,}"), 1);
        assert_eq!(_count_top_level_keys("{\"a\": 1"), 0);
        assert_eq!(_count_top_level_keys("{\"a\" 1}"), 0);
        assert_eq!(_count_top_level_keys("not json"), 0);
        assert_eq!(_count_top_level_keys("{\"a\": oops}"), 0);
    }

    /// _json_stats 计数备忘录：同文件同签名复用缓存；文件变化后重算。
    #[test]
    fn json_stats_memo() {
        let p = temp_file_for("json_memo");
        fs::write(&p, r#"{"a": 1, "b": 2}"#).unwrap();
        assert_eq!(_json_stats(&p), json!({"count": 2, "size": 16}));
        assert_eq!(_json_stats(&p), json!({"count": 2, "size": 16}));
        // 内容变化（size 变化 → 键变化）→ 重算
        fs::write(&p, r#"{"a": 1}"#).unwrap();
        assert_eq!(_json_stats(&p), json!({"count": 1, "size": 8}));
        // 空文件 / 缺失
        fs::write(&p, "").unwrap();
        assert_eq!(_json_stats(&p), json!({"count": 0, "size": 0}));
        let absent = temp_file_for("json_memo_absent");
        assert_eq!(_json_stats(&absent), json!({"count": 0, "size": 0}));
        // 损坏文件：解析失败 → count 0（10 字节避开 (path, mtime, size) 备忘录在粗粒度 mtime 下的同键碰撞）
        fs::write(&p, "not a json").unwrap();
        assert_eq!(_json_stats(&p)["count"], json!(0));
        let _ = fs::remove_file(&p);
    }

    /// os.path.splitdrive（python 3.14 探针参考值）。
    #[test]
    fn split_drive_python_reference() {
        assert_eq!(_split_drive("C:\\x\\y"), ("C:".into(), "\\x\\y".into()));
        assert_eq!(_split_drive("c:x"), ("c:".into(), "x".into()));
        assert_eq!(_split_drive("C:"), ("C:".into(), "".into()));
        assert_eq!(_split_drive("C:/"), ("C:".into(), "/".into()));
        assert_eq!(
            _split_drive("\\\\server\\share"),
            ("\\\\server\\share".into(), "".into())
        );
        assert_eq!(
            _split_drive("\\\\server\\share\\x"),
            ("\\\\server\\share".into(), "\\x".into())
        );
        assert_eq!(
            _split_drive("//server/share/x"),
            ("//server/share".into(), "/x".into())
        );
        assert_eq!(
            _split_drive("\\\\/server/x"),
            ("\\\\/server".into(), "/x".into())
        );
        // 第四个分隔符规则：多余前导分隔符计入计数
        assert_eq!(
            _split_drive("\\\\x\\y\\z"),
            ("\\\\x\\y".into(), "\\z".into())
        );
        assert_eq!(_split_drive("//a//b/c"), ("//a/".into(), "/b/c".into()));
        // 3 个前导分隔符：p[2] 为分隔符 → 非 \\?\ 扩展前缀，走第四分隔符
        assert_eq!(
            _split_drive("\\\\\\?\\C:\\x"),
            ("\\\\\\?".into(), "\\C:\\x".into())
        );
        // 前两个分隔符混排 + \\?\ 扩展前缀
        assert_eq!(
            _split_drive("\\/?\\C:\\x"),
            ("\\/?\\C:".into(), "\\x".into())
        );
        assert_eq!(
            _split_drive("\\\\?\\C:\\x\\y"),
            ("\\\\?\\C:".into(), "\\x\\y".into())
        );
        assert_eq!(
            _split_drive("\\\\?\\UNC\\s\\s\\x"),
            ("\\\\?\\UNC\\s\\s".into(), "\\x".into())
        );
        // UNC 续接大小写不敏感；仅 \\?\ 有（\\.\\ 无）
        assert_eq!(
            _split_drive("\\\\?\\unc\\s\\s\\x"),
            ("\\\\?\\unc\\s\\s".into(), "\\x".into())
        );
        assert_eq!(
            _split_drive("\\\\.\\UNC\\s\\s\\x"),
            ("\\\\.\\UNC".into(), "\\s\\s\\x".into())
        );
        // 非 UNC 续接（UNCX）→ 前缀 + 首个组件
        assert_eq!(
            _split_drive("\\\\?\\UNCX\\s\\s\\x"),
            ("\\\\?\\UNCX".into(), "\\s\\s\\x".into())
        );
        assert_eq!(_split_drive("\\\\?\\C:"), ("\\\\?\\C:".into(), "".into()));
        assert_eq!(_split_drive("\\\\?\\"), ("\\\\?\\".into(), "".into()));
        assert_eq!(_split_drive("/"), ("".into(), "/".into()));
        assert_eq!(_split_drive("x/y"), ("".into(), "x/y".into()));
    }
}
