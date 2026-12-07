//! workspace_store — JSON 原子读写 + History 缓存/批量落盘 + Manifest CRUD
//!（Python `gui_app/workspace_store.py` 对位；全局 [`JSON_LOCK`] 串行化，NO_WRITE 哨兵跳过写盘）。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::SystemTime;

use serde_json::{json, Map, Value};

use hammy_engine::utils::{normcase_normpath, path_exists, path_stat, to_long_path};

use crate::services::workspace_paths::{
    history_file, manifest_file, nfo_dir, probe_kf_cache_file, thumb_dir, workspace_root,
};

// ═══ 全局状态 ══════════════════════════════════════════════════

/// 全局互斥锁：串行化所有 JSON 读写（Python `_lock = threading.RLock()` 对位）。
static JSON_LOCK: Mutex<()> = Mutex::new(());
/// 复合操作锁：跨多个读-改-写步骤持有（Python service 层 `with _lock` 对位）。
/// 锁序固定 STORE_LOCK → JSON_LOCK；可重入语义经 `*_inner` 变体实现。
static STORE_LOCK: Mutex<()> = Mutex::new(());

/// read_json_cached 的进程内缓存：{路径: ((mtime, size), 解析结果)}。
type ReadCache = HashMap<String, (Option<(SystemTime, u64)>, Value)>;
static READ_CACHE: LazyLock<Mutex<ReadCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// History 进程内缓存（按 mtime 失效）+ 批量落盘状态；Python `_hist_cache/_hist_mtime/_batch_mode/_batch_dirty` 对位。
struct HistState {
    cache: Option<Value>,
    mtime: Option<SystemTime>,
    batch_mode: bool,
    batch_dirty: bool,
}
static HIST: Mutex<HistState> = Mutex::new(HistState {
    cache: None,
    mtime: None,
    batch_mode: false,
    batch_dirty: false,
});

fn json_lock() -> MutexGuard<'static, ()> {
    JSON_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// 复合操作锁（workspace_service 多步骤序列化用；勿在持 JSON_LOCK 时获取）。
pub fn store_lock() -> MutexGuard<'static, ()> {
    STORE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn hist_lock() -> MutexGuard<'static, HistState> {
    HIST.lock().unwrap_or_else(|e| e.into_inner())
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

/// Python 对位 `dict.get(k)`：缺失与 JSON null 都视为 None。
fn py_get<'a>(v: &'a Value, k: &str) -> Option<&'a Value> {
    match v.get(k) {
        None | Some(Value::Null) => None,
        x => x,
    }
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

/// 首次运行时创建 _workspace 目录结构。
pub fn ensure_workspace() -> io::Result<()> {
    fs::create_dir_all(to_long_path(workspace_root()))?;
    fs::create_dir_all(to_long_path(thumb_dir()))?;
    fs::create_dir_all(to_long_path(nfo_dir()))?;
    if !path_exists(manifest_file()) {
        write_json(&manifest_file(), &_default_manifest())?;
    }
    if !path_exists(history_file()) {
        write_json(&history_file(), &json!({"entries": []}))?;
    }
    // 关键帧探针缓存：加载到引擎进程内（失败/首次运行均为空）
    hammy_engine::video::init_probe_cache(&probe_kf_cache_file().to_string_lossy());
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
    write_json_locked(path, data)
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
                    }
                    v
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

// ═══ History：每个视频的改名记录 + 标签 ════════════════════════

fn _current_history_mtime() -> Option<SystemTime> {
    path_stat(history_file())
        .ok()
        .and_then(|md| md.modified().ok())
}

/// 读取 history 到进程内缓存；磁盘 mtime 未变则直接复用缓存（Python 返回活对象，Rust 返回快照）。须持 [`JSON_LOCK`]。
fn _load_history_locked() -> Value {
    _ensure_history_loaded_locked();
    hist_lock()
        .cache
        .clone()
        .unwrap_or_else(|| json!({"entries": []}))
}

/// 须持 [`JSON_LOCK`]；确保 history 缓存新鲜（缓存命中时零克隆）。
fn _ensure_history_loaded_locked() {
    let mtime = _current_history_mtime();
    {
        let h = hist_lock();
        if h.cache.is_some() && h.mtime == mtime {
            return;
        }
    }
    let mut data = read_json(&history_file(), json!({"entries": []}));
    if !(data.is_object() && data.get("entries").is_some_and(Value::is_array)) {
        data = json!({"entries": []});
    }
    let mut h = hist_lock();
    h.cache = Some(data.clone());
    h.mtime = mtime;
}

pub fn load_history() -> Value {
    let _g = json_lock();
    _load_history_locked()
}

/// 须持 [`JSON_LOCK`]。
fn _save_history_locked(data: &Value) -> io::Result<()> {
    write_json_locked(&history_file(), data)?;
    let mut h = hist_lock();
    h.cache = Some(data.clone());
    h.mtime = _current_history_mtime();
    Ok(())
}

pub fn save_history(data: &Value) -> io::Result<()> {
    let _g = store_lock();
    save_history_inner(data)
}

pub(crate) fn save_history_inner(data: &Value) -> io::Result<()> {
    let _g = json_lock();
    _save_history_locked(data)
}

/// 进入批量处理模式：append_history_entry 只更新内存缓存，延迟到 flush_batch 落盘。
pub fn begin_batch() {
    let _g = store_lock();
    begin_batch_inner();
}

fn begin_batch_inner() {
    let _g = json_lock();
    _load_history_locked(); // 预热缓存
    let mut h = hist_lock();
    h.batch_mode = true;
    h.batch_dirty = false;
}

/// 结束批量模式并把累积的 history 变更一次性原子落盘（`keep_mode=true` 落盘后仍保持批量模式）。
pub fn flush_batch(keep_mode: bool) -> io::Result<()> {
    let _g = store_lock();
    flush_batch_inner(keep_mode)
}

fn flush_batch_inner(keep_mode: bool) -> io::Result<()> {
    let _g = json_lock();
    let (dirty, cached) = {
        let mut h = hist_lock();
        let dirty = h.batch_dirty;
        if !keep_mode {
            h.batch_mode = false;
        }
        h.batch_dirty = false;
        (dirty, h.cache.clone())
    };
    if dirty {
        if let Some(cached) = cached {
            _save_history_locked(&cached)?;
        }
    }
    Ok(())
}

/// 追加一条处理记录（去重：同 id+original_path 覆盖；缓存上原地 retain+push）。
pub fn append_history_entry(entry: &Value) -> io::Result<()> {
    let _g = store_lock();
    append_history_entry_inner(entry)
}

fn append_history_entry_inner(entry: &Value) -> io::Result<()> {
    let _g = json_lock();
    _ensure_history_loaded_locked(); // 确保缓存已载（免克隆）
    let key = (py_get(entry, "id"), py_get(entry, "original_path"));
    let batch_mode;
    {
        let mut h = hist_lock();
        batch_mode = h.batch_mode;
        let Some(cache) = h.cache.as_mut() else {
            return Ok(()); // 不可达：_load_history_locked 必置 Some
        };
        if let Some(obj) = cache.as_object_mut() {
            match obj.get_mut("entries").and_then(Value::as_array_mut) {
                Some(arr) => {
                    arr.retain(|e| (py_get(e, "id"), py_get(e, "original_path")) != key);
                    arr.push(entry.clone());
                }
                // entries 缺失/非数组：整键替换为新单条数组
                None => {
                    obj.insert("entries".to_string(), Value::Array(vec![entry.clone()]));
                }
            }
        }
        if batch_mode {
            h.batch_dirty = true;
        }
    }
    if !batch_mode {
        let data = hist_lock().cache.clone().unwrap_or_default();
        _save_history_locked(&data)?;
    }
    Ok(())
}

/// 按 id 查找 history 记录（首个命中；锁内直查缓存，仅克隆命中单条）。
pub fn get_history_by_id(vid: &str) -> Option<Value> {
    let _g = json_lock();
    _ensure_history_loaded_locked();
    let h = hist_lock();
    h.cache
        .as_ref()?
        .get("entries")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|e| matches!(py_get(e, "id"), Some(Value::String(s)) if s == vid))
        .cloned()
}

/// 删除指定 id 的 history 记录（还原后调用）。
pub fn remove_history_by_id(vid: &str) -> io::Result<()> {
    let _g = store_lock();
    remove_history_by_id_inner(vid)
}

pub(crate) fn remove_history_by_id_inner(vid: &str) -> io::Result<()> {
    let _g = json_lock();
    let mut h = _load_history_locked();
    if let Some(obj) = h.as_object_mut() {
        let kept: Vec<Value> = obj
            .get("entries")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|e| !matches!(py_get(e, "id"), Some(Value::String(s)) if s == vid))
            .cloned()
            .collect();
        obj.insert("entries".to_string(), Value::Array(kept));
    }
    _save_history_locked(&h)
}

// ═══ 测试辅助 ══════════════════════════════════════════════════

/// 【测试辅助】重置进程内缓存与批量状态。
#[doc(hidden)]
pub fn reset_for_tests() {
    {
        let mut h = hist_lock();
        h.cache = None;
        h.mtime = None;
        h.batch_mode = false;
        h.batch_dirty = false;
    }
    read_cache_lock().clear();
}
