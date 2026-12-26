//! workspace_store — JSON 原子读写 + Manifest CRUD + History SQLite 存储。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::SystemTime;

use rusqlite::OptionalExtension;
use serde_json::{json, Map, Value};

use hammy_engine::utils::{normcase_normpath, path_exists, path_stat, to_long_path};

use crate::services::sqlite_util::{
    connect_db, reset_db_tracking_for_tests, with_db, with_db_tx, WORKSPACE_SCHEMA,
};
use crate::services::workspace_paths::{
    cache_db_file, manifest_file, thumb_dir, workspace_db_file, workspace_root,
};

// ═══ 全局状态 ══════════════════════════════════════════════════

static JSON_LOCK: Mutex<()> = Mutex::new(());
static STORE_LOCK: Mutex<()> = Mutex::new(());

type ReadCache = HashMap<String, (Option<(SystemTime, u64)>, Value)>;
static READ_CACHE: LazyLock<Mutex<ReadCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));

fn json_lock() -> MutexGuard<'static, ()> {
    JSON_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn store_lock() -> MutexGuard<'static, ()> {
    STORE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn read_cache_lock() -> MutexGuard<'static, ReadCache> {
    READ_CACHE.lock().unwrap_or_else(|e| e.into_inner())
}

/// update_json 的 mutator 返回值：Modified 写盘、NoWrite 跳过写入。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mutate {
    /// 按当前（可能已被 mutator 原地修改的）内容原子写盘。
    Modified,
    /// 跳过写盘，`update_json` 直接返回读到的当前值。
    NoWrite,
}

/// 把 `v` 就地 coerce 成 object（非 object 时替换为 default）；是否写盘由 mutator 返回值决定。
pub(crate) fn coerce_object_mut(v: &mut Value, default: Value) -> &mut Map<String, Value> {
    if !v.is_object() {
        *v = default;
    }
    match v.as_object_mut() {
        Some(m) => m,
        // 刚确保 is_object，不可达
        None => unreachable!("coerce_object_mut: 替换后仍非 object"),
    }
}

// ═══ 损坏备份 ══════════════════════════════════════════════════

/// JSON 解析失败时把原文件备份为 <name>.json.bak 再回退默认（失败静默，Python `except OSError: pass` 对位）。
fn _backup_corrupt_json(path: &Path) {
    let src = to_long_path(path);
    let mut name = src
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".bak");
    let dst = src.with_file_name(name);
    let display_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    // Python: shutil.copy2 → fs::copy（失败整体吞掉）
    let _ = (|| -> io::Result<()> {
        let md = fs::metadata(&src)?;
        if md.len() > 0 {
            fs::copy(&src, &dst)?;
            log::warn!(
                "[workspace_store] {display_name} 内容损坏，已备份为 {display_name}.bak 并回退默认值"
            );
        }
        Ok(())
    })();
}

// ═══ 初始化 ════════════════════════════════════════════════════

/// 首次运行时创建 _workspace 目录结构与数据库表。
pub fn ensure_workspace() -> io::Result<()> {
    fs::create_dir_all(to_long_path(workspace_root()))?;
    fs::create_dir_all(to_long_path(thumb_dir()))?;
    if !path_exists(manifest_file()) {
        write_json(&manifest_file(), &_default_manifest())?;
    }
    let _ = connect_db(&workspace_db_file(), WORKSPACE_SCHEMA, false)?;
    hammy_engine::video::init_probe_cache(&cache_db_file().to_string_lossy());
    Ok(())
}

// ═══ JSON 读写（线程安全） ═════════════════════════════════════

/// 读取 JSON；文件缺失/损坏/不可读时返回 default（损坏先备份 .bak）。
pub fn read_json(path: &Path, default: Value) -> Value {
    if !path_exists(path) {
        return default;
    }
    match fs::read_to_string(to_long_path(path)) {
        Ok(text) => match serde_json::from_str::<Value>(&text) {
            Ok(v) => v,
            Err(_) => {
                _backup_corrupt_json(path);
                default
            }
        },
        Err(e) => {
            // 非 UTF-8/半截写入与 JSON 损坏同等对待（先备份再回落；Python 侧 UnicodeDecodeError 直接上抛）
            if e.kind() == std::io::ErrorKind::InvalidData {
                _backup_corrupt_json(path);
            }
            default
        }
    }
}

fn current_sig(path: &Path) -> Option<(SystemTime, u64)> {
    // Python: stat OSError → None；签名 (st_mtime_ns, st_size)
    path_stat(path)
        .ok()
        .and_then(|md| md.modified().ok().map(|m| (m, md.len())))
}

/// read_json 的 mtime 缓存版：签名未变返回缓存深拷贝；写后主动失效。
pub fn read_json_cached(path: &Path) -> Value {
    let _g = json_lock();
    let key = path.to_string_lossy().into_owned();
    let sig = current_sig(path);
    {
        let cache = read_cache_lock();
        if let Some((s, v)) = cache.get(&key) {
            if *s == sig {
                return v.clone();
            }
        }
    }
    let data = read_json(path, json!({}));
    let data = if data.is_object() { data } else { json!({}) };
    read_cache_lock().insert(key, (sig, data.clone()));
    data
}

/// Python 对位 `path.with_suffix(path.suffix + ".tmp")`（manifest.json → manifest.json.tmp）。
fn tmp_sibling(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".tmp");
    path.with_file_name(name)
}

/// 须持 [`JSON_LOCK`]；serde_json pretty（2 空格、非 ASCII 不转义）对位 Python `json.dump(..., ensure_ascii=False, indent=2)`。
fn write_json_locked(path: &Path, data: &Value) -> io::Result<()> {
    let path = to_long_path(path);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(data)
        .map_err(|e| io::Error::other(format!("JSON 序列化失败: {e}")))?;
    let tmp = tmp_sibling(&path);
    fs::write(&tmp, text.as_bytes())?;
    // 原子替换：失败直接上抛，旧文件保留（旧的或新的二选一）
    fs::rename(&tmp, &path)
}

/// Python 对位 `write_json`：原子写盘（写失败向上传播，与 Python 一致）。
pub fn write_json(path: &Path, data: &Value) -> io::Result<()> {
    let _g = json_lock();
    write_json_locked(path, data)?;
    read_cache_lock().remove(&*path.to_string_lossy());
    Ok(())
}

/// 原子读-改-写（须持全局锁）：mutator 收当前值原地改后返回 Modified/NoWrite。
pub fn update_json<F>(
    path: &Path,
    default_factory: Option<fn() -> Value>,
    mutator: F,
) -> io::Result<Value>
where
    F: FnOnce(&mut Value) -> Mutate,
{
    let _g = json_lock();
    let default_val = || default_factory.map(|f| f()).unwrap_or(Value::Null);
    let mut current: Value = if path_exists(path) {
        match fs::read_to_string(to_long_path(path)) {
            Ok(text) => match serde_json::from_str::<Value>(&text) {
                Ok(v) => {
                    if !v.is_object() {
                        _backup_corrupt_json(path);
                        default_val()
                    } else {
                        v
                    }
                }
                Err(_) => {
                    _backup_corrupt_json(path);
                    default_val()
                }
            },
            // 非 UTF-8（外部工具重存）：对位 Python 的「原文件保留」，留 .bak 再回默认
            Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                _backup_corrupt_json(path);
                default_val()
            }
            // 不可读（OSError 对位）→ 默认值
            Err(_) => default_val(),
        }
    } else {
        default_val()
    };
    match mutator(&mut current) {
        Mutate::NoWrite => Ok(current),
        Mutate::Modified => {
            write_json_locked(path, &current)?;
            // 写后失效，read_json_cached 下次重读
            read_cache_lock().remove(&*path.to_string_lossy());
            Ok(current)
        }
    }
}

// ═══ Manifest：用户添加的源 ════════════════════════════════════

fn _default_manifest() -> Value {
    json!({"roots": [], "adhoc_files": []})
}

pub fn load_manifest() -> Value {
    read_json(&manifest_file(), _default_manifest())
}

pub fn save_manifest(data: &Value) -> io::Result<()> {
    let _g = store_lock();
    save_manifest_inner(data)
}

pub(crate) fn save_manifest_inner(data: &Value) -> io::Result<()> {
    write_json(&manifest_file(), data)
}

/// 在单个临界区内读-改-写 manifest（非 dict 时回落默认结构）。
fn _update_manifest<F>(mutator: F) -> io::Result<Value>
where
    F: FnOnce(&mut Map<String, Value>) -> Mutate,
{
    let _g = store_lock();
    _update_manifest_inner(mutator)
}

/// 须持 [`STORE_LOCK`] 的读-改-写实现。
fn _update_manifest_inner<F>(mutator: F) -> io::Result<Value>
where
    F: FnOnce(&mut Map<String, Value>) -> Mutate,
{
    let mut missing: Option<&'static str> = None;
    let result = update_json(&manifest_file(), Some(_default_manifest), |current| {
        let m = coerce_object_mut(current, _default_manifest());
        // Python 直接索引 m["roots"]/m["adhoc_files"]：缺键即报错
        if let Some(k) = ["roots", "adhoc_files"]
            .into_iter()
            .find(|k| !m.contains_key(*k))
        {
            missing = Some(k);
            return Mutate::NoWrite;
        }
        mutator(m)
    })?;
    match missing {
        Some(k) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("manifest 缺少键: {k}"),
        )),
        None => Ok(result),
    }
}

/// 追加一个根（文件夹或文件）。返回更新后的 manifest。
pub fn add_root(path: &str) -> io::Result<Value> {
    let norm = normcase_normpath(path);
    let path = path.to_string();
    _update_manifest(move |m| {
        if let Some(roots) = m.get_mut("roots").and_then(Value::as_array_mut) {
            // normcase(normpath(r)) 去重；重复时不追加（内容原样写回）
            let exists = roots.iter().any(|r| {
                r.as_str()
                    .map(|s| normcase_normpath(s) == norm)
                    .unwrap_or(false)
            });
            if !exists {
                roots.push(Value::String(path));
            }
        }
        Mutate::Modified
    })
}

/// 追加零散文件（normcase(normpath) 去重，保留首次写入的原样路径）。
pub fn add_adhoc_files(paths: &[String]) -> io::Result<Value> {
    let paths: Vec<String> = paths.to_vec();
    _update_manifest(move |m| {
        if let Some(adhoc) = m.get_mut("adhoc_files").and_then(Value::as_array_mut) {
            let mut existing: HashSet<String> = adhoc
                .iter()
                .filter_map(|p| p.as_str().map(normcase_normpath))
                .collect();
            for p in &paths {
                let n = normcase_normpath(p);
                if !existing.contains(&n) {
                    adhoc.push(Value::String(p.clone()));
                    existing.insert(n);
                }
            }
        }
        Mutate::Modified
    })
}

/// 按 normcase(normpath) 过滤列表（非字符串条目保留；Python 侧会抛 TypeError，此处降级）。
fn _remove_from_list(list: &[Value], path: &str) -> Vec<Value> {
    let target = normcase_normpath(path);
    list.iter()
        .filter(|r| {
            r.as_str()
                .map(|s| normcase_normpath(s) != target)
                .unwrap_or(true)
        })
        .cloned()
        .collect()
}

pub fn remove_root(path: &str) -> io::Result<Value> {
    let path = path.to_string();
    _update_manifest(move |m| {
        if let Some(roots) = m.get_mut("roots").and_then(Value::as_array_mut) {
            *roots = _remove_from_list(roots, &path);
        }
        Mutate::Modified
    })
}

pub fn remove_adhoc(path: &str) -> io::Result<Value> {
    let path = path.to_string();
    _update_manifest(move |m| {
        if let Some(adhoc) = m.get_mut("adhoc_files").and_then(Value::as_array_mut) {
            *adhoc = _remove_from_list(adhoc, &path);
        }
        Mutate::Modified
    })
}

/// 把 manifest 中 adhoc_files 的 old_path 替换为 new_path（含去重；未命中不写盘）。
pub fn update_adhoc_path(old_path: &str, new_path: &str) -> io::Result<bool> {
    let _g = store_lock();
    update_adhoc_path_inner(old_path, new_path)
}

pub(crate) fn update_adhoc_path_inner(old_path: &str, new_path: &str) -> io::Result<bool> {
    let target = normcase_normpath(old_path);
    let new_path = new_path.to_string();
    let changed = Cell::new(false);
    _update_manifest_inner(|m| {
        let matches_target = |p: &Value| {
            p.as_str()
                .map(|s| normcase_normpath(s) == target)
                .unwrap_or(false)
        };
        let new_list: Vec<Value> = m
            .get("adhoc_files")
            .and_then(Value::as_array)
            .map(|adhoc| {
                adhoc
                    .iter()
                    .map(|p| {
                        if matches_target(p) {
                            changed.set(true);
                            Value::String(new_path.clone())
                        } else {
                            p.clone()
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        if !changed.get() {
            return Mutate::NoWrite;
        }
        let mut seen: HashSet<String> = HashSet::new();
        let mut deduped: Vec<Value> = Vec::new();
        for p in new_list {
            let n = p.as_str().map(normcase_normpath).unwrap_or_default();
            if !seen.contains(&n) {
                seen.insert(n);
                deduped.push(p);
            }
        }
        m.insert("adhoc_files".to_string(), Value::Array(deduped));
        Mutate::Modified
    })?;
    Ok(changed.get())
}

/// 清空全部源（manifest 回默认结构）并返回更新后的 manifest。
pub fn clear_sources() -> io::Result<Value> {
    let _g = store_lock();
    save_manifest_inner(&_default_manifest())?;
    Ok(load_manifest())
}

// ═══ History：每个视频的改名记录 + 标签（SQLite） ═════════════

fn _val_str(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    }
}

fn _val_f64(v: Option<&Value>) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::Bool(b)) => f64::from(i32::from(*b)),
        Some(Value::String(s)) => s.parse::<f64>().unwrap_or(0.0),
        _ => 0.0,
    }
}

fn _val_i64(v: Option<&Value>) -> i64 {
    match v {
        Some(Value::Number(n)) => n
            .as_i64()
            .unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as i64),
        Some(Value::Bool(b)) => i64::from(*b),
        Some(Value::String(s)) => s.parse::<i64>().unwrap_or(0),
        _ => 0,
    }
}

fn _num_json(v: f64) -> Value {
    if v.is_finite() && v.fract() == 0.0 && v >= (i64::MIN as f64) && v < (i64::MAX as f64) {
        json!(v as i64)
    } else {
        json!(v)
    }
}

fn _row_to_entry(
    id: String,
    original_path: String,
    new_path: String,
    original_name: String,
    new_name: String,
    status: String,
    title: String,
    plot: String,
    thumb_time: String,
    duration: f64,
    size: i64,
    resolution: String,
    codec: String,
    processed_at: f64,
    tags: Vec<String>,
) -> Value {
    let mut entry = json!({
        "id": id,
        "original_path": original_path,
        "new_path": new_path,
        "original_name": original_name,
        "new_name": new_name,
        "status": status,
        "title": title,
        "plot": plot,
        "tags": tags,
        "info": {
            "duration": _num_json(duration),
            "size": size,
            "resolution": resolution,
            "codec": codec,
        },
        "processed_at": _num_json(processed_at),
    });
    if !thumb_time.is_empty() {
        entry["thumb_time"] = json!(thumb_time);
    }
    entry
}

fn _upsert_entry_tx(tx: &rusqlite::Transaction<'_>, entry: &Value) -> rusqlite::Result<()> {
    let vid = _val_str(entry.get("id"));
    let orig = _val_str(entry.get("original_path"));
    let info = entry.get("info").and_then(Value::as_object);
    let nfo_xml = if let Some(v) = entry.get("nfo_xml") {
        _val_str(Some(v))
    } else {
        tx.query_row(
            "SELECT nfo_xml FROM history WHERE id = ?1 AND original_path = ?2",
            rusqlite::params![vid, orig],
            |r| r.get::<_, String>(0),
        )
        .unwrap_or_default()
    };

    tx.execute(
        "INSERT OR REPLACE INTO history (
            id, original_path, new_path, original_name, new_name,
            status, title, plot, thumb_time, duration, size,
            resolution, codec, processed_at, nfo_xml
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
        rusqlite::params![
            vid,
            orig,
            _val_str(entry.get("new_path")),
            _val_str(entry.get("original_name")),
            _val_str(entry.get("new_name")),
            _val_str(entry.get("status")),
            _val_str(entry.get("title")),
            _val_str(entry.get("plot")),
            _val_str(entry.get("thumb_time")),
            _val_f64(info.and_then(|m| m.get("duration"))),
            _val_i64(info.and_then(|m| m.get("size"))),
            _val_str(info.and_then(|m| m.get("resolution"))),
            _val_str(info.and_then(|m| m.get("codec"))),
            _val_f64(entry.get("processed_at")),
            nfo_xml,
        ],
    )?;

    if let Some(tags) = entry.get("tags").and_then(Value::as_array) {
        if !tags.is_empty() {
            let mut stmt = tx.prepare(
                "INSERT INTO history_tags (id, original_path, pos, tag) VALUES (?1, ?2, ?3, ?4)",
            )?;
            for (i, t) in tags.iter().enumerate() {
                let tag_s = _val_str(Some(t));
                stmt.execute(rusqlite::params![vid, orig, i as i64, tag_s])?;
            }
        }
    }
    Ok(())
}

pub fn load_history() -> Value {
    let db = workspace_db_file();
    let entries = with_db(&db, WORKSPACE_SCHEMA, false, |conn| {
        let mut tag_map: HashMap<(String, String), Vec<String>> = HashMap::new();
        {
            let mut tstmt =
                conn.prepare("SELECT id, original_path, tag FROM history_tags ORDER BY pos ASC")?;
            let mut trows = tstmt.query([])?;
            while let Some(r) = trows.next()? {
                let k = (r.get::<_, String>(0)?, r.get::<_, String>(1)?);
                tag_map.entry(k).or_default().push(r.get::<_, String>(2)?);
            }
        }
        let mut stmt = conn.prepare(
            "SELECT id, original_path, new_path, original_name, new_name, status,
                    title, plot, thumb_time, duration, size, resolution, codec, processed_at
             FROM history ORDER BY rowid ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::new();
        while let Some(r) = rows.next()? {
            let id: String = r.get(0)?;
            let orig: String = r.get(1)?;
            let tags = tag_map
                .remove(&(id.clone(), orig.clone()))
                .unwrap_or_default();
            out.push(_row_to_entry(
                id,
                orig,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
                r.get(6)?,
                r.get(7)?,
                r.get(8)?,
                r.get(9)?,
                r.get(10)?,
                r.get(11)?,
                r.get(12)?,
                r.get(13)?,
                tags,
            ));
        }
        Ok(out)
    })
    .unwrap_or_default();
    json!({"entries": entries})
}

/// 仅读取 (id, status, original_path, new_path)，供路径索引/去重判重。
pub fn load_history_paths() -> Vec<(String, String, String, String)> {
    let db = workspace_db_file();
    if !db.exists() {
        return Vec::new();
    }
    with_db(&db, WORKSPACE_SCHEMA, false, |conn| {
        let mut stmt =
            conn.prepare("SELECT id, status, original_path, new_path FROM history")?;
        let rows = stmt.query_map([], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
        })?;
        rows.collect()
    })
    .unwrap_or_default()
}

pub fn save_history(data: &Value) -> io::Result<()> {
    let entries = data
        .get("entries")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    with_db_tx(&workspace_db_file(), WORKSPACE_SCHEMA, false, |tx| {
        tx.execute("DELETE FROM history", [])?;
        for entry in &entries {
            _upsert_entry_tx(tx, entry)?;
        }
        Ok(())
    })
}

/// 写入或覆盖一条处理记录（主键 id + original_path）。
pub fn append_history_entry(entry: &Value) -> io::Result<()> {
    with_db_tx(&workspace_db_file(), WORKSPACE_SCHEMA, false, |tx| {
        _upsert_entry_tx(tx, entry)
    })
}

/// 按 id 查找 history 记录（首个命中）。
pub fn get_history_by_id(vid: &str) -> Option<Value> {
    let db = workspace_db_file();
    with_db(&db, WORKSPACE_SCHEMA, false, |conn| {
        let mut stmt = conn.prepare(
            "SELECT id, original_path, new_path, original_name, new_name, status,
                    title, plot, thumb_time, duration, size, resolution, codec, processed_at
             FROM history WHERE id = ?1 LIMIT 1",
        )?;
        let mut rows = stmt.query([vid])?;
        let Some(r) = rows.next()? else {
            return Ok(None);
        };
        let id: String = r.get(0)?;
        let orig: String = r.get(1)?;
        let mut tstmt = conn.prepare(
            "SELECT tag FROM history_tags WHERE id = ?1 AND original_path = ?2 ORDER BY pos ASC",
        )?;
        let tags: Vec<String> = tstmt
            .query_map(rusqlite::params![id, orig], |tr| tr.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(Some(_row_to_entry(
            id,
            orig,
            r.get(2)?,
            r.get(3)?,
            r.get(4)?,
            r.get(5)?,
            r.get(6)?,
            r.get(7)?,
            r.get(8)?,
            r.get(9)?,
            r.get(10)?,
            r.get(11)?,
            r.get(12)?,
            r.get(13)?,
            tags,
        )))
    })
    .ok()
    .flatten()
}

/// 读取导出 NFO 所需字段 (original_path, new_path, nfo_xml)。
pub fn get_history_export_info(vid: &str) -> Option<(String, String, String)> {
    let db = workspace_db_file();
    if !db.exists() {
        return None;
    }
    with_db(&db, WORKSPACE_SCHEMA, false, |conn| {
        let mut stmt = conn.prepare(
            "SELECT original_path, new_path, nfo_xml FROM history WHERE id = ?1 LIMIT 1",
        )?;
        let mut rows = stmt.query([vid])?;
        match rows.next()? {
            Some(r) => Ok(Some((r.get(0)?, r.get(1)?, r.get(2)?))),
            None => Ok(None),
        }
    })
    .ok()
    .flatten()
}

/// 读取指定视频的 NFO XML；不存在返回空串。
pub fn get_history_nfo(vid: &str) -> String {
    let db = workspace_db_file();
    if !db.exists() {
        return String::new();
    }
    with_db(&db, WORKSPACE_SCHEMA, false, |conn| {
        let mut stmt = conn.prepare("SELECT nfo_xml FROM history WHERE id = ?1 LIMIT 1")?;
        let mut rows = stmt.query([vid])?;
        match rows.next()? {
            Some(r) => r.get(0),
            None => Ok(String::new()),
        }
    })
    .unwrap_or_default()
}

/// 删除指定 id 的 history 记录。
pub fn remove_history_by_id(vid: &str) -> io::Result<()> {
    with_db_tx(&workspace_db_file(), WORKSPACE_SCHEMA, false, |tx| {
        tx.execute("DELETE FROM history WHERE id = ?1", [vid])?;
        Ok(())
    })
}

/// 按 (id, original_path) 批量删除 history 记录。
pub fn remove_history_by_keys(keys: &[(String, String)]) -> io::Result<()> {
    if keys.is_empty() {
        return Ok(());
    }
    with_db_tx(&workspace_db_file(), WORKSPACE_SCHEMA, false, |tx| {
        let mut stmt =
            tx.prepare("DELETE FROM history WHERE id = ?1 AND original_path = ?2")?;
        for (id, orig) in keys {
            stmt.execute(rusqlite::params![id, orig])?;
        }
        Ok(())
    })
}

/// 从 history_tags 及缓存 nfo_xml 中删除指定视频的一条标签。
pub fn delete_history_tag(vid: &str, tag: &str) -> io::Result<bool> {
    let db = workspace_db_file();
    if !db.exists() {
        return Ok(false);
    }
    let target = tag.trim();
    if target.is_empty() {
        return Ok(false);
    }
    with_db_tx(&db, WORKSPACE_SCHEMA, false, |tx| {
        let row: Option<(String, String)> = tx
            .query_row(
                "SELECT original_path, nfo_xml FROM history WHERE id = ?1 LIMIT 1",
                [vid],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((orig, nfo_xml)) = row else {
            return Ok(false);
        };
        let affected = tx.execute(
            "DELETE FROM history_tags WHERE id = ?1 AND original_path = ?2 AND TRIM(tag) = ?3",
            rusqlite::params![vid, orig, target],
        )?;
        if affected == 0 {
            return Ok(false);
        }
        let new_xml = hammy_engine::nfo::remove_nfo_tag(&nfo_xml, target);
        if new_xml != nfo_xml {
            tx.execute(
                "UPDATE history SET nfo_xml = ?1 WHERE id = ?2 AND original_path = ?3",
                rusqlite::params![new_xml, vid, orig],
            )?;
        }
        Ok(true)
    })
}

// ═══ 测试辅助 ══════════════════════════════════════════════════

/// 【测试辅助】重置进程内缓存。
#[doc(hidden)]
pub fn reset_for_tests() {
    read_cache_lock().clear();
    reset_db_tracking_for_tests();
}
