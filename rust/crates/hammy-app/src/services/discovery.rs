//! discovery — 多源视频发现、已处理过滤与缩略图/探针
//!（Python `gui_app/discovery.py` 对位）。
//! JSON 形态键序与 Python dict 一致；路径归一 normcase(normpath)；子进程经
//! [`runner`] seam 注入；并发原语自实现；os.walk 语义手写对位。

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, RwLock};
use std::time::UNIX_EPOCH;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde_json::{json, Map, Value};

use hammy_engine::collector::{is_mpeg_ts, is_video_file, py_norm_input};
use hammy_engine::dedup::DUPLICATES_DIR;
use hammy_engine::env::{VIDEO_EXTS_AMBIGUOUS, VIDEO_EXTS_CERTAIN};
use hammy_engine::format_fix::CONVERT_EXTS;
use hammy_engine::subprocess::{AtomicCancel, CancelFlag, SubprocessRunner};
use hammy_engine::utils::{
    force_rmtree, is_junction, normcase_normpath, parse_hms_seconds, path_exists, path_stat,
    safe_float, safe_int, to_long_path,
};

use crate::services::constants::{
    PROBE_POOL_WORKERS, PROBE_TIMEOUT, THUMB_LRU_MAX, THUMB_MAX_SIDE, THUMB_TIMEOUT,
};
use crate::services::env::{ffmpeg_exe, ffprobe_exe};
use crate::services::py_compat::truthy;
use crate::services::sqlite_util::{with_db, with_db_tx, CACHE_SCHEMA};
use crate::services::workspace_paths::{cache_db_file, stable_id, thumb_path};
use crate::services::workspace_store::{
    get_history_by_id, load_history, load_history_paths, load_manifest,
};

// ═══ 通用小工具 ════════════════════════════════════════════════

/// Python 对位 `_norm(p) = os.path.normcase(os.path.normpath(p))`。
fn _norm(p: &str) -> String {
    normcase_normpath(p)
}

/// `(int(st.st_mtime), st.st_size)` 对位。
/// mtime 取整秒（as_secs；Python `int(st_mtime)` 对正数同为截断）。
fn md_mtime_size(md: &fs::Metadata) -> (i64, u64) {
    let mtime = match md.modified() {
        Ok(t) => match t.duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_secs() as i64,
            Err(e) => -(e.duration().as_secs() as i64),
        },
        Err(_) => 0,
    };
    (mtime, md.len())
}

/// 同上；stat 失败（OSError）→ `(0, 0)`。
fn stat_mtime_size(p: &Path) -> (i64, u64) {
    path_stat(p).map(|md| md_mtime_size(&md)).unwrap_or((0, 0))
}

/// Python f-string 标量显示对位（`f"{v}"`）：width/height/codec_name 均为标量，
/// 容器值不会出现（保持 total match 以免 panic）。
fn py_display(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Null => "None".to_string(),
        _ => String::new(),
    }
}

// ═══ 视频发现 ══════════════════════════════════════════════════

/// manifest 中字符串列表字段（roots/adhoc_files）；非字符串条目降级跳过。
fn manifest_str_list(m: &Value, key: &str) -> Vec<String> {
    m.get(key)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect()
}

/// Python 对位 `_EXCLUDED_STATUS`：排除目录名（小写）→ 状态。
fn excluded_status(dir_name_lower: &str) -> Option<&'static str> {
    if dir_name_lower == "_failed" {
        Some("failed")
    } else if dir_name_lower == DUPLICATES_DIR {
        Some("duplicate")
    } else {
        None
    }
}

/// 目录遍历得到的视频：(路径, mtime, size, 是否弱索引封装)。
/// weak：`.ts` 入列时已通过 MPEG-TS 嗅探记 `Some(true)`，其余未知为 `None`。
struct VideoItem {
    path: String,
    mtime: i64,
    size: u64,
    weak: Option<bool>,
}

/// Python 对位 `_video_item`：是视频则返回条目数据；`.ts` 入列时已通过 MPEG-TS
/// 嗅探，不再二次读文件头。`md` 为目录列表自带的元数据（None → mtime/size 记 0）。
fn _video_item(path: &str, md: Option<&fs::Metadata>) -> Option<VideoItem> {
    let ext = _ext_lower(path);
    let weak = if VIDEO_EXTS_CERTAIN.contains(&ext.as_str()) {
        None
    } else if VIDEO_EXTS_AMBIGUOUS.contains(&ext.as_str()) && is_mpeg_ts(path) {
        Some(true)
    } else {
        return None;
    };
    let (mtime, size) = md.map(md_mtime_size).unwrap_or((0, 0));
    Some(VideoItem {
        path: path.to_string(),
        mtime,
        size,
        weak,
    })
}

/// Python 对位 `_walk_dir`：单遍枚举目录树，文件信息取自目录列表；
/// 返回 (视频, _failed 里的视频, 去重目录里的视频)。排除目录不深入。
fn _walk_dir(
    top: &Path,
    status: Option<&'static str>,
    seen: &mut HashSet<String>,
) -> (Vec<VideoItem>, Vec<VideoItem>, Vec<VideoItem>) {
    let (mut videos, mut failed, mut dup) = (Vec::new(), Vec::new(), Vec::new());
    let (files, subdirs) = list_entries(top);
    for (path, md) in files {
        let full = path.to_string_lossy().into_owned();
        let Some(item) = _video_item(&full, md.as_ref()) else {
            continue;
        };
        match status {
            Some("failed") => failed.push(item),
            Some(_) => dup.push(item),
            None => {
                if seen.insert(_norm(&full)) {
                    videos.push(item);
                }
            }
        }
    }
    if status.is_some() {
        return (videos, failed, dup); // 排除目录不深入
    }
    for d in subdirs {
        let name = d.file_name().map(|n| n.to_string_lossy().to_lowercase());
        let (v, f, x) = _walk_dir(&d, name.as_deref().and_then(excluded_status), seen);
        videos.extend(v);
        failed.extend(f);
        dup.extend(x);
    }
    (videos, failed, dup)
}

/// Python 对位 `_add_single`：单文件根 / 零散文件，不在目录遍历里，文件信息单独取。
fn _add_single(videos: &mut Vec<VideoItem>, seen: &mut HashSet<String>, path: &str) {
    let Ok(md) = path_stat(path) else {
        return;
    };
    if let Some(item) = _video_item(path, Some(&md)) {
        if seen.insert(_norm(path)) {
            videos.push(item);
        }
    }
}

/// Python 对位 `_collect_videos`：遍历 manifest 中所有根 + 零散文件；
/// 返回 (视频, _failed 里的视频, 去重目录里的视频)。
fn _collect_videos() -> (Vec<VideoItem>, Vec<VideoItem>, Vec<VideoItem>) {
    let m = load_manifest();
    let (mut videos, mut failed, mut dup) = (Vec::new(), Vec::new(), Vec::new());
    let mut seen: HashSet<String> = HashSet::new();
    for root in manifest_str_list(&m, "roots") {
        // os.path.exists 过滤（文件或目录均可）
        if !path_exists(&root) {
            continue;
        }
        let root = py_norm_input(&root);
        if path_stat(&root).is_ok_and(|md| md.is_file()) {
            _add_single(&mut videos, &mut seen, &root);
            continue;
        }
        let base = Path::new(&root)
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let (v, f, d) = _walk_dir(Path::new(&root), excluded_status(&base), &mut seen);
        videos.extend(v);
        failed.extend(f);
        dup.extend(d);
    }
    for path in manifest_str_list(&m, "adhoc_files") {
        // os.path.isfile 过滤零散文件
        if path_stat(&path).is_ok_and(|md| md.is_file()) {
            _add_single(&mut videos, &mut seen, &path);
        }
    }
    (videos, failed, dup)
}

/// Python 对位 `collect_all`：合并扫描 manifest 中所有根 + 零散文件。
pub fn collect_all() -> Vec<String> {
    _collect_videos().0.into_iter().map(|v| v.path).collect()
}

/// 合并扫描所有根 + 零散文件，返回 (路径列表, 路径->文件大小映射)。
pub fn collect_with_sizes() -> (Vec<String>, HashMap<String, u64>) {
    let items = _collect_videos().0;
    let mut paths = Vec::with_capacity(items.len());
    let mut sizes = HashMap::new();
    for v in items {
        if v.size > 0 {
            sizes.insert(v.path.clone(), v.size);
        }
        paths.push(v.path);
    }
    (paths, sizes)
}

/// 单次 read_dir 列出目录：返回 (文件 [(路径, 元数据)], 子目录)，均排序。
/// 分类对位 os.walk：junction 归子目录并递归；指向目录的真符号链接两边都不收
/// （dirnames 有其名但 islink 不递归，filenames 也不收）；scandir entry.is_dir()
/// 跟随符号链接（stat 失败按文件计）。读取失败 → 两列皆空。
/// Windows 上文件元数据取自目录列表，不逐个 stat。
fn list_entries(dir: &Path) -> (Vec<(PathBuf, Option<fs::Metadata>)>, Vec<PathBuf>) {
    let mut files = Vec::new();
    let mut subdirs = Vec::new();
    let Ok(rd) = fs::read_dir(dir) else {
        return (files, subdirs);
    };
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if ft.is_dir() && !ft.is_symlink() {
            subdirs.push(path);
        } else if ft.is_symlink() {
            // readdir 对 reparse 点报 is_symlink：junction 归子目录
            if is_junction(&path) {
                subdirs.push(path);
            } else {
                let md = fs::metadata(&path);
                if !md.as_ref().map(|m| m.is_dir()).unwrap_or(false) {
                    files.push((path, md.ok()));
                }
            }
        } else {
            files.push((path, entry.metadata().ok()));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    subdirs.sort();
    (files, subdirs)
}

/// 列出目录下要递归的子目录（排序；见 [`list_entries`]）。
fn list_subdirs(dir: &Path) -> Vec<PathBuf> {
    list_entries(dir).1
}

/// 列出目录下的文件（排序；见 [`list_entries`]）。
fn list_files(dir: &Path) -> Vec<PathBuf> {
    list_entries(dir).0.into_iter().map(|(p, _)| p).collect()
}

/// 全子树文件收集（os.walk(d) 无剪枝对位，供 has_video 存在性判断；顺序无关）。
fn walk_all_files(dir: &Path, out: &mut Vec<PathBuf>) {
    out.extend(list_files(dir));
    for d in list_subdirs(dir) {
        walk_all_files(&d, out);
    }
}

/// 单目录 prune（Python try 块体对位；错误由调用方吞掉）。
fn prune_one(d: &str) -> io::Result<()> {
    let p = Path::new(d);
    let base = p
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let is_dir = path_stat(p).is_ok_and(|md| md.is_dir());
    if !is_dir || (base != "_failed" && base != DUPLICATES_DIR) {
        return Ok(());
    }
    let mut files = Vec::new();
    walk_all_files(p, &mut files);
    let has_video = files.iter().any(|f| is_video_file(&f.to_string_lossy()));
    if !has_video {
        // shutil.rmtree(p, ignore_errors=True) 对位（engine force_rmtree 附带只读位清理）
        let _ = force_rmtree(p);
    }
    Ok(())
}

/// Python 对位 `prune_excluded_dirs`：排除目录（_failed/_duplicates）中已无任何
/// 视频时整目录删除。单目录失败不影响其余（Python `except Exception: pass` 对位）。
pub fn prune_excluded_dirs(dirs: &[String]) {
    for d in dirs {
        let _ = prune_one(d);
    }
}

// ═══ 已处理识别 ════════════════════════════════════════════════

fn insert_done_paths(done: &mut HashSet<String>, status: &str, orig_p: &str, new_p: &str) {
    if status == "ok" || status == "skipped" {
        if !new_p.is_empty() {
            done.insert(_norm(new_p));
        }
        if status == "skipped" && !orig_p.is_empty() {
            done.insert(_norm(orig_p));
        }
    }
}

/// 返回 (done_paths, by_path)。
fn _build_history_path_index() -> (HashSet<String>, HashMap<String, Value>) {
    let h = load_history();
    let mut done = HashSet::new();
    let mut by_path: HashMap<String, Value> = HashMap::new();
    let empty = Vec::new();
    let entries = h.get("entries").and_then(Value::as_array).unwrap_or(&empty);
    for e in entries {
        let status = e.get("status").and_then(Value::as_str).unwrap_or("");
        let new_p = e.get("new_path").and_then(Value::as_str).unwrap_or("");
        let orig_p = e.get("original_path").and_then(Value::as_str).unwrap_or("");
        if !new_p.is_empty() {
            by_path.insert(_norm(new_p), e.clone());
        }
        if !orig_p.is_empty() {
            by_path.insert(_norm(orig_p), e.clone());
        }
        insert_done_paths(&mut done, status, orig_p, new_p);
    }
    (done, by_path)
}

/// 已处理视频路径集合（normcase）。
pub fn processed_paths() -> HashSet<String> {
    let mut done = HashSet::new();
    for (_, status, orig_p, new_p) in load_history_paths() {
        insert_done_paths(&mut done, &status, &orig_p, &new_p);
    }
    done
}

// ═══ 并发原语（自实现，不引入依赖）═════════════════════════════

/// 计数信号量（Python `threading.Semaphore` 对位）。
struct Semaphore {
    permits: Mutex<usize>,
    cv: Condvar,
}

impl Semaphore {
    const fn new(n: usize) -> Self {
        Self {
            permits: Mutex::new(n),
            cv: Condvar::new(),
        }
    }

    /// 阻塞获取一个许可；Drop 时归还（Python `with _ffmpeg_semaphore:` 对位）。
    fn acquire(&self) -> SemaphoreGuard<'_> {
        let mut n = self.permits.lock().unwrap_or_else(|e| e.into_inner());
        while *n == 0 {
            n = self.cv.wait(n).unwrap_or_else(|e| e.into_inner());
        }
        *n -= 1;
        SemaphoreGuard(self)
    }
}

struct SemaphoreGuard<'a>(&'a Semaphore);

impl Drop for SemaphoreGuard<'_> {
    fn drop(&mut self) {
        let mut n = self.0.permits.lock().unwrap_or_else(|e| e.into_inner());
        *n += 1;
        self.0.cv.notify_one();
    }
}

/// 限制同时运行的 ffmpeg/ffprobe 进程数，避免前端批量并发请求时进程风暴
/// （Python `_ffmpeg_semaphore = threading.Semaphore(PROBE_POOL_WORKERS)` 对位）。
static FFMPEG_SEMAPHORE: Semaphore = Semaphore::new(PROBE_POOL_WORKERS);

/// 缩略图内存 LRU（Python `OrderedDict` + `move_to_end` 对位）：
/// `map` 存 vid → data_url，`order` 维护访问序（队首最老，队首即逐出端）。
struct ThumbLru {
    map: HashMap<String, String>,
    order: VecDeque<String>,
}

static THUMB_LRU: LazyLock<Mutex<ThumbLru>> = LazyLock::new(|| {
    Mutex::new(ThumbLru {
        map: HashMap::new(),
        order: VecDeque::new(),
    })
});

fn thumb_lru_lock() -> MutexGuard<'static, ThumbLru> {
    THUMB_LRU.lock().unwrap_or_else(|e| e.into_inner())
}

/// 命中即置新（`move_to_end` 对位）。
fn thumb_lru_get(vid: &str) -> Option<String> {
    let mut lru = thumb_lru_lock();
    let url = lru.map.get(vid).cloned()?;
    if let Some(pos) = lru.order.iter().position(|k| k == vid) {
        lru.order.remove(pos);
    }
    lru.order.push_back(vid.to_string());
    Some(url)
}

/// Python 对位 `_thumb_lru_put`：插入/更新后置新，超上限逐出最老（队首）。
fn thumb_lru_put(vid: &str, url: &str) {
    let mut lru = thumb_lru_lock();
    // 已存在则先摘除旧位置再重插队尾（赋值不改序 + move_to_end 语义）
    if let Some(pos) = lru.order.iter().position(|k| k == vid) {
        lru.order.remove(pos);
    }
    lru.order.push_back(vid.to_string());
    lru.map.insert(vid.to_string(), url.to_string());
    while lru.order.len() > THUMB_LRU_MAX {
        if let Some(old) = lru.order.pop_front() {
            lru.map.remove(&old);
        }
    }
}

fn thumb_lru_remove(vid: &str) {
    let mut lru = thumb_lru_lock();
    lru.map.remove(vid);
    if let Some(pos) = lru.order.iter().position(|k| k == vid) {
        lru.order.remove(pos);
    }
}

/// 清空缩略图内存 LRU 缓存。
pub fn clear_thumbnail_cache() {
    let mut lru = thumb_lru_lock();
    lru.map.clear();
    lru.order.clear();
}

/// vid 级缩略图生成去重（Python `_thumb_inflight` set 对位）：同一 vid 并发请求
/// 时只生成一次；Drop 时移除（Python `finally: discard` 对位）。
static THUMB_INFLIGHT: LazyLock<Mutex<HashSet<String>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

fn thumb_inflight_lock() -> MutexGuard<'static, HashSet<String>> {
    THUMB_INFLIGHT.lock().unwrap_or_else(|e| e.into_inner())
}

struct InflightGuard(String);

impl Drop for InflightGuard {
    fn drop(&mut self) {
        thumb_inflight_lock().remove(&self.0);
    }
}

// ═══ 子进程运行 seam ═══════════════════════════════════════════

/// runner 注入点（Python 测试 `mock.patch` subprocess.run 的对位 seam）：
/// 复用引擎 `SubprocessRunner` trait；默认 `RealSubprocessRunner` 走
/// `run_subprocess_with_cancel`（注册表/Job Object/CREATE_NO_WINDOW/超时强杀）。
static RUNNER: RwLock<Option<Arc<dyn SubprocessRunner>>> = RwLock::new(None);

fn runner() -> Arc<dyn SubprocessRunner> {
    let guard = RUNNER.read().unwrap_or_else(|e| e.into_inner());
    if let Some(r) = guard.as_ref() {
        return r.clone();
    }
    drop(guard);
    Arc::new(hammy_engine::subprocess::RealSubprocessRunner)
}

/// 【测试辅助】注入/还原子进程 runner（None → 还原真实实现）。
#[doc(hidden)]
pub fn set_probe_runner_for_tests(r: Option<Arc<dyn SubprocessRunner>>) {
    *RUNNER.write().unwrap_or_else(|e| e.into_inner()) = r;
}

/// 引擎原语 → Python `subprocess.run` 语义映射：Err = spawn 失败上抛，
/// Ok((None, _)) = 超时/取消中断尝试链，Ok((code, Some(out))) = 正常结束。
fn run_capture(cmd: &[String], timeout: f64) -> Result<(Option<i32>, Option<Vec<u8>>), String> {
    let cancel = AtomicCancel::new(); // 恒不取消：仅超时语义
    let (code, stdout, _stderr) = runner().run(cmd, timeout, &cancel)?;
    Ok((code, stdout))
}

// ═══ 探针缓存（SQLite cache.db probe_cache 表） ═════════════════

/// 探针元数据子集（支持取消）：先读缓存（mtime+size 校验），未命中真探针并写回。
pub fn probe_video_cancellable(path: &str, cancel: &dyn CancelFlag) -> Value {
    if cancel.is_cancelled() {
        return json!({});
    }
    let key = _norm(path);
    let (mtime, size) = stat_mtime_size(Path::new(path));
    let db = cache_db_file();
    if db.exists() {
        let hit = with_db(&db, CACHE_SCHEMA, true, |conn| {
            let mut stmt = conn.prepare(
                "SELECT mtime, size, duration, resolution, codec, audio_codec, has_audio
                 FROM probe_cache WHERE path_key = ?1",
            )?;
            let mut rows = stmt.query([&key])?;
            let Some(r) = rows.next()? else {
                return Ok(None);
            };
            let rm: i64 = r.get(0)?;
            let rs: u64 = r.get::<_, i64>(1)?.max(0) as u64;
            let dur: f64 = r.get(2)?;
            if rm == mtime && rs == size && dur != 0.0 {
                let mut out = Map::new();
                out.insert("duration".to_string(), json!(dur));
                out.insert("size".to_string(), json!(rs));
                out.insert("resolution".to_string(), json!(r.get::<_, String>(3)?));
                out.insert("codec".to_string(), json!(r.get::<_, String>(4)?));
                out.insert("audio_codec".to_string(), json!(r.get::<_, String>(5)?));
                out.insert("has_audio".to_string(), json!(r.get::<_, i64>(6)? != 0));
                return Ok(Some(Value::Object(out)));
            }
            Ok(None)
        });
        if let Ok(Some(v)) = hit {
            return v;
        }
    }

    let info = _ffprobe_video(path, cancel);
    if matches!(&info, Value::Object(o) if !o.is_empty()) {
        let dur = safe_float(info.get("duration").unwrap_or(&Value::Null), 0.0);
        let res = info
            .get("resolution")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let codec = info
            .get("codec")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let acodec = info
            .get("audio_codec")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let has_audio = i64::from(
            info.get("has_audio")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        );
        let _ = with_db_tx(&db, CACHE_SCHEMA, true, |tx| {
            tx.execute(
                "INSERT OR REPLACE INTO probe_cache (
                    path_key, mtime, size, duration, resolution, codec, audio_codec, has_audio
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                rusqlite::params![key, mtime, size as i64, dur, res, codec, acodec, has_audio],
            )?;
            Ok(())
        });
    }
    info
}

/// 探针元数据子集：先读缓存（mtime+size 校验），未命中真探针并写回。
pub fn probe_video(path: &str) -> Value {
    let cancel = AtomicCancel::new();
    probe_video_cancellable(path, &cancel)
}

/// 剔除不在 keep 集合中的 probe_cache 条目。
pub fn prune_probe_cache(paths: &[String]) -> io::Result<()> {
    let db = cache_db_file();
    if !db.exists() {
        return Ok(());
    }
    let keep: HashSet<String> = paths.iter().map(|p| _norm(p)).collect();
    with_db_tx(&db, CACHE_SCHEMA, true, |tx| {
        let stale: Vec<String> = {
            let mut stmt = tx.prepare("SELECT path_key FROM probe_cache")?;
            let res = stmt
                .query_map([], |r| r.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?
                .into_iter()
                .filter(|k| !keep.contains(k))
                .collect();
            res
        };
        if !stale.is_empty() {
            let mut del = tx.prepare("DELETE FROM probe_cache WHERE path_key = ?1")?;
            for k in &stale {
                del.execute([k])?;
            }
        }
        Ok(())
    })
}

/// 清空探针缓存表。
pub fn clear_probe_cache() {
    let db = cache_db_file();
    if !db.exists() {
        return;
    }
    let _ = with_db_tx(&db, CACHE_SCHEMA, true, |tx| {
        tx.execute("DELETE FROM probe_cache", [])?;
        Ok(())
    });
}

/// Python 对位 `_ffprobe_video`：ffprobe 获取视频元数据子集。
/// 信号量限并发；超时/spawn 失败/解析失败 → `{}`（Python 外层 `except Exception`
/// 对位）。
fn _ffprobe_video(path: &str, cancel: &dyn CancelFlag) -> Value {
    if cancel.is_cancelled() {
        return json!({});
    }
    let _permit = FFMPEG_SEMAPHORE.acquire();
    if cancel.is_cancelled() {
        return json!({});
    }
    let cmd = vec![
        ffprobe_exe(),
        "-v".to_string(),
        "quiet".to_string(),
        "-print_format".to_string(),
        "json".to_string(),
        "-show_format".to_string(),
        "-show_streams".to_string(),
        to_long_path(path).to_string_lossy().into_owned(),
    ];
    match runner().run(&cmd, PROBE_TIMEOUT, cancel) {
        Ok((Some(0), Some(stdout), _)) => _parse_ffprobe_stdout(&stdout),
        _ => json!({}),
    }
}

/// Python `_ffprobe_video` 的解析体对位（json.loads + 字段提取，任何一步失败
/// 回 `{}`——此处按形态显式分支）。
fn _parse_ffprobe_stdout(stdout: &[u8]) -> Value {
    // json.loads(result.stdout)：解析失败 → {}
    let Ok(data) = serde_json::from_slice::<Value>(stdout) else {
        return json!({});
    };
    // Python：data 非 dict → data.get AttributeError → {}
    if !data.is_object() {
        return json!({});
    }
    // 空对象视为无效（Python 会生成全零元数据并缓存，但命中条件恒假）
    if data.as_object().is_some_and(|o| o.is_empty()) {
        return json!({});
    }
    // fmt = data.get("format", {})：缺失 → {}；非 dict（含显式 null）→ Python
    // AttributeError → {}
    let fmt_empty = Map::new();
    let fmt = match data.get("format") {
        None => &fmt_empty,
        Some(Value::Object(m)) => m,
        Some(_) => return json!({}),
    };
    // streams = data.get("streams", [])：非 list（含 null）→ Python TypeError → {}
    let streams: Vec<Value> = match data.get("streams") {
        None => Vec::new(),
        Some(Value::Array(a)) => a.clone(),
        Some(_) => return json!({}),
    };
    // next((s for s in streams if s.get("codec_type") == "video"), None) 对位
    let pick = |ty: &str| -> Value {
        streams
            .iter()
            .find(|s| s.get("codec_type").and_then(Value::as_str) == Some(ty))
            .cloned()
            .unwrap_or(Value::Null)
    };
    let vs = pick("video");
    let astream = pick("audio");

    // duration = int(float(fmt.get("duration", 0)))：float/int 转换异常 → 0
    // （"12.5" → 12；"N/A"/缺失/null → 0；NaN → int(nan) 抛 ValueError 被内层
    // except 捕获 → 0，Rust as-cast 对 NaN 同为 0）
    // 特例：±inf → int(inf) 抛 OverflowError，**不在**内层 except (TypeError,
    // ValueError) 捕获集内 → 传播到外层 except Exception → 整体返回 {}
    let duration = match fmt.get("duration") {
        None => 0.0f64,
        Some(v) => {
            let f = safe_float(v, 0.0);
            if f.is_infinite() {
                return json!({});
            }
            f
        }
    };
    // size = int(fmt.get("size", 0))：int 直转（字符串整数可解析，"12.5" 抛异常 → 0）
    let size = fmt.get("size").map(|v| safe_int(v, 0)).unwrap_or(0);

    let mut resolution = String::new();
    let mut codec = String::new();
    if let Some(vs_obj) = vs.as_object() {
        // Python `if vs and vs.get("width")`：空 dict/None/0 宽度均跳过
        if !vs_obj.is_empty() && truthy(vs_obj.get("width")) {
            match vs_obj.get("height") {
                Some(h) => {
                    resolution = format!(
                        "{}x{}",
                        py_display(vs_obj.get("width").unwrap()),
                        py_display(h)
                    );
                }
                // Python vs['height'] KeyError → 外层 except → 整体 {}
                None => return json!({}),
            }
        }
        if !vs_obj.is_empty() && truthy(vs_obj.get("codec_name")) {
            codec = py_display(vs_obj.get("codec_name").unwrap());
        }
    }
    // audio_codec = astream.get("codec_name", "") if astream else ""：
    // astream 缺失（Null 哨兵）或键缺失 → ""；显式 null → Python get 返回 None
    //（JSON null）
    let audio_codec = match astream.get("codec_name") {
        None => json!(""),
        Some(Value::Null) => Value::Null,
        Some(v) => v.clone(),
    };
    let has_audio = !astream.is_null();
    json!({
        "duration": duration,
        "size": size,
        "resolution": resolution,
        "codec": codec,
        "audio_codec": audio_codec,
        "has_audio": has_audio,
    })
}

// ═══ 缩略图 ════════════════════════════════════════════════════

/// history 中 AI 给出的 thumb_time（HH:MM:SS）→ 秒；无效返回 None。
fn _history_thumb_seconds(vid: &str) -> Option<f64> {
    let raw = get_history_by_id(vid)
        .and_then(|e| e.get("thumb_time").cloned())
        .filter(|v| !v.is_null());
    let raw = raw.as_ref().and_then(Value::as_str)?;
    parse_hms_seconds(raw.trim()).map(|s| s as f64)
}

/// Python 对位 `invalidate_thumbnail`：清除某视频的缩略图内存与磁盘缓存。
pub fn invalidate_thumbnail(vid: &str) {
    thumb_lru_remove(vid);
    // thumb_path(vid).unlink(missing_ok=True) 对位
    let _ = fs::remove_file(to_long_path(thumb_path(vid)));
}

/// Python 对位 `_run_frame_extract`：按 seek 抽一帧（JPEG bytes）。
/// argv 与 Python 逐参数一致。
///
/// 返回 None 表示 Python 异常路径（超时 / spawn 失败），由调用方中断尝试链。
fn _run_frame_extract(
    path: &str,
    ss: f64,
    quality: i64,
    vf: Option<&str>,
) -> Option<(Option<i32>, Vec<u8>)> {
    let mut cmd = vec![
        ffmpeg_exe(),
        "-y".to_string(),
        "-nostats".to_string(),
        "-ss".to_string(),
        format!("{ss:.6}"),
        "-i".to_string(),
        to_long_path(path).to_string_lossy().into_owned(),
        "-vframes".to_string(),
        "1".to_string(),
        "-q:v".to_string(),
        quality.to_string(),
    ];
    if let Some(vf) = vf {
        cmd.push("-vf".to_string());
        cmd.push(vf.to_string());
    }
    cmd.extend([
        "-f".to_string(),
        "image2pipe".to_string(),
        "-vcodec".to_string(),
        "mjpeg".to_string(),
        "-".to_string(),
    ]);
    // subprocess.run(cmd, capture_output=True, timeout=THUMB_TIMEOUT, **SUBPROCESS_KWARGS)
    // 对位（引擎原语已封装 CREATE_NO_WINDOW + 注册表/Job Object + 超时强杀）
    run_capture(&cmd, THUMB_TIMEOUT)
        .ok()
        .and_then(|(code, out)| out.map(|o| (code, o)))
}

/// Python 对位 `_thumb_seek_attempts`：取帧点位——history 的 thumb_time 优先，
/// 其余取时长 10% 处逐级回退（f64 点位）。
fn _thumb_seek_attempts(path: &str, vid: &str) -> Vec<f64> {
    let info = probe_video(path);
    // duration = int(info.get("duration") or 0)
    let duration = match info.get("duration") {
        Some(Value::Number(n)) => n.as_i64().unwrap_or_else(|| {
            n.as_f64()
                .map_or(0, |f| if f.is_finite() { f.trunc() as i64 } else { 0 })
        }),
        _ => 0,
    };
    // attempts = [0.0] if duration < 2 else [duration // 10, 1.0, 0.0]
    let mut attempts: Vec<f64> = if duration < 2 {
        vec![0.0]
    } else {
        vec![(duration / 10) as f64, 1.0, 0.0]
    };
    if let Some(ss) = _history_thumb_seconds(vid) {
        attempts.insert(0, ss);
    }
    attempts
}

/// Python 对位 `generate_poster`：按 history thumb_time 抽全分辨率海报帧
/// （JPEG bytes），失败回退默认取帧链。
pub fn generate_poster(path: &str, vid: &str) -> Option<Vec<u8>> {
    let attempts = _thumb_seek_attempts(path, vid);
    let _permit = FFMPEG_SEMAPHORE.acquire();
    for ss in &attempts {
        match _run_frame_extract(path, *ss, 2, None) {
            Some((Some(0), out)) if out.starts_with(&[0xff, 0xd8]) => return Some(out),
            Some(_) => {}        // 非零退出/非法输出 → 尝试下一个点位（循环继续）
            None => return None, // 异常路径：整链中断（Python except 对位）
        }
    }
    None
}

/// 从抽帧缓存帧直接生成缩略图（省一次 ffmpeg 抽帧）。
/// Python 对位 `generate_thumbnail_from_jpeg`：画面为预处理后的
/// 裁剪帧（无黑边）；失败返回 None，调用方回退 ffmpeg 路径。
pub fn generate_thumbnail_from_jpeg(vid: &str, jpeg: &[u8]) -> Option<String> {
    // Python: if not jpeg or jpeg[:2] != b"ÿØ": return None
    if jpeg.len() < 2 || jpeg[0] != 0xff || jpeg[1] != 0xd8 {
        return None;
    }
    // PIL thumbnail + save(JPEG, quality=80) 对位（hammy_engine::preprocess）
    let data = hammy_engine::preprocess::thumbnail_jpeg(jpeg, THUMB_MAX_SIDE)?;
    let cache = thumb_path(vid);
    let _ = write_thumb_cache(&cache, &data);
    let url = format!("data:image/jpeg;base64,{}", STANDARD.encode(&data));
    thumb_lru_put(vid, &url);
    Some(url)
}

/// Python 对位 `generate_thumbnail(path, vid, max_side=THUMB_MAX_SIDE)`：
/// 生成缩略图——优先读内存 LRU → 磁盘缓存 → ffmpeg 抽帧。
pub fn generate_thumbnail(path: &str, vid: &str) -> Option<String> {
    generate_thumbnail_with_max_side(path, vid, THUMB_MAX_SIDE)
}

/// `generate_thumbnail` 带显式 max_side 的对位（Python 默认参展开）。
pub fn generate_thumbnail_with_max_side(path: &str, vid: &str, max_side: u32) -> Option<String> {
    // 第 1 级：内存 LRU（命中即 move_to_end）
    if let Some(cached) = thumb_lru_get(vid) {
        return Some(cached);
    }

    // 第 2 级：磁盘缓存
    let cache = thumb_path(vid);
    if path_exists(&cache) {
        if let Ok(data) = fs::read(to_long_path(&cache)) {
            if data.starts_with(&[0xff, 0xd8]) {
                // JPEG 魔数校验
                let url = format!("data:image/jpeg;base64,{}", STANDARD.encode(&data));
                thumb_lru_put(vid, &url);
                return Some(url);
            }
            // 非 JPEG：清坏缓存（unlink missing_ok 对位）
            let _ = fs::remove_file(to_long_path(&cache));
            // 读失败按 OSError 吞掉（Python except OSError: pass 对位）
        }
    }

    // vid 级去重：并发请求只生成一次；前端下次轮询时会命中缓存
    {
        let mut inflight = thumb_inflight_lock();
        if inflight.contains(vid) {
            return None;
        }
        inflight.insert(vid.to_string());
    }
    let _inflight = InflightGuard(vid.to_string()); // Drop → finally: discard 对位

    // 第 3 级：ffmpeg 抽帧
    let attempts = _thumb_seek_attempts(path, vid);
    let vf = format!("scale={max_side}:-1");
    let _permit = FFMPEG_SEMAPHORE.acquire();
    let mut last: Option<(Option<i32>, Vec<u8>)> = None;
    let mut aborted = false;
    for ss in &attempts {
        match _run_frame_extract(path, *ss, 5, Some(&vf)) {
            Some((code, out)) => {
                let ok = code == Some(0) && out.starts_with(&[0xff, 0xd8]);
                last = Some((code, out));
                if ok {
                    break;
                }
            }
            None => {
                aborted = true; // 异常路径：剩余点位不再尝试（Python except 对位）
                break;
            }
        }
    }
    if !aborted {
        if let Some((Some(0), out)) = last {
            if out.starts_with(&[0xff, 0xd8]) {
                let _ = write_thumb_cache(&cache, &out);
                let url = format!("data:image/jpeg;base64,{}", STANDARD.encode(&out));
                thumb_lru_put(vid, &url);
                return Some(url);
            }
        }
    }
    None
}

static THUMB_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// 唯一临时文件写入 + 原子替换；失败清理残留临时文件。
fn write_thumb_cache(dst: &Path, data: &[u8]) -> io::Result<()> {
    let seq = THUMB_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dst.with_extension(format!("jpg.{}.{seq}.tmp", std::process::id()));
    let tmp_l = to_long_path(&tmp);
    let res = fs::write(&tmp_l, data).and_then(|_| fs::rename(&tmp_l, to_long_path(dst)));
    if res.is_err() {
        let _ = fs::remove_file(&tmp_l);
    }
    res
}

// ═══ 扫描入口 ══════════════════════════════════════════════════

/// Python 对位 `make_entry`：扫描条目构造（键序 = Python dict 字面量序；
/// extra 原位覆盖）。`meta = (mtime, size)` 由目录遍历给出；时长和分辨率不在
/// 扫描时探针，由前端按需请求。
pub fn make_entry(
    path: &str,
    meta: (i64, u64),
    status: &str,
    extra: Option<&Map<String, Value>>,
) -> Value {
    let p = Path::new(path);
    let mut entry = Map::new();
    entry.insert("id".to_string(), json!(stable_id(path)));
    entry.insert("path".to_string(), json!(path));
    entry.insert(
        "name".to_string(),
        json!(p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()),
    );
    entry.insert("dir".to_string(), json!(py_parent_str(p)));
    entry.insert("size".to_string(), json!(meta.1));
    entry.insert("mtime".to_string(), json!(meta.0));
    entry.insert("duration".to_string(), json!(0));
    entry.insert("resolution".to_string(), json!(""));
    entry.insert("status".to_string(), json!(status));
    if let Some(extra) = extra {
        for (k, v) in extra {
            entry.insert(k.clone(), v.clone());
        }
    }
    Value::Object(entry)
}

/// Python `str(Path(path).parent)` 对位：父目录渲染（Windows 分隔符归一 '/'→'\'，
/// pathlib 解析期渲染语义）；无父目录时 Python 为 "."（`Path(".")`）。
fn py_parent_str(p: &Path) -> String {
    let parent = p
        .parent()
        .map(|d| d.to_string_lossy().into_owned())
        .unwrap_or_default();
    if parent.is_empty() {
        ".".to_string()
    } else {
        parent.replace('/', "\\")
    }
}

const _PS_PACK_START: [u8; 4] = [0x00, 0x00, 0x01, 0xba];
const _TS_EXTS: [&str; 3] = [".ts", ".mts", ".m2ts"];

fn _ext_lower(path: &str) -> String {
    // Python os.path.splitext：前导点不算扩展名分隔（"..mp4" 无扩展名）
    let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let rest = name.trim_start_matches('.');
    match rest.rfind('.') {
        Some(i) => rest[i..].to_lowercase(),
        None => String::new(),
    }
}

/// 文件头嗅探弱索引封装（MPEG-TS / MPEG-PS / FLV）。
fn _sniff_weak_container(path: &str) -> bool {
    let ext = _ext_lower(path);
    if _TS_EXTS.contains(&ext.as_str()) {
        return is_mpeg_ts(path);
    }
    let Ok(mut f) = fs::File::open(to_long_path(path)) else {
        return false;
    };
    let mut head = [0u8; 4];
    let n = f.read(&mut head).unwrap_or(0);
    if ext == ".flv" {
        return n >= 3 && &head[..3] == b"FLV";
    }
    n == 4 && head == _PS_PACK_START
}

/// 弱索引封装视频：后缀 ∈ CONVERT_EXTS 且文件头匹配。
fn _is_stream_video(path: &str) -> bool {
    CONVERT_EXTS.contains(&_ext_lower(path).as_str()) && _sniff_weak_container(path)
}

/// 全量扫描（根 + 零散 + 失败目录），返回 `{pending, stream, processed, failed, roots, adhoc_files, adhoc_count}`。
pub fn scan_all() -> Value {
    let (done_paths, history_by_path) = _build_history_path_index();

    let mut pending: Vec<Value> = Vec::new();
    let mut stream: Vec<Value> = Vec::new();
    let mut processed: Vec<Value> = Vec::new();
    let mut failed: Vec<Value> = Vec::new();
    let mut failed_norm: HashSet<String> = HashSet::new(); // 已收录的失败视频，O(1) 去重

    let (all_videos, failed_dir, dup_dir) = _collect_videos();
    for item in &all_videos {
        let vp = &item.path;
        let norm = _norm(vp);
        let meta = (item.mtime, item.size);
        if done_paths.contains(&norm) {
            // 用 history 中的稳定 id（原路径哈希），保持改名后命中缓存
            let hist = history_by_path.get(&norm);
            let vid_val = match hist {
                Some(h) => h.get("id").cloned().unwrap_or(Value::Null),
                None => json!(stable_id(vp)),
            };
            let mut extra = Map::new();
            extra.insert("id".to_string(), vid_val);
            let mut entry = make_entry(vp, meta, "processed", Some(&extra));
            if let Some(h) = hist {
                let obj = entry.as_object_mut().expect("make_entry 恒为 object");
                obj.insert(
                    "title".to_string(),
                    h.get("title").cloned().unwrap_or(json!("")),
                );
                obj.insert(
                    "plot".to_string(),
                    h.get("plot").cloned().unwrap_or(json!("")),
                );
                obj.insert(
                    "tags".to_string(),
                    h.get("tags").cloned().unwrap_or(json!([])),
                );
                obj.insert(
                    "original_name".to_string(),
                    h.get("original_name").cloned().unwrap_or(json!("")),
                );
                obj.insert(
                    "processed_at".to_string(),
                    h.get("processed_at").cloned().unwrap_or(json!(0)),
                );
                // 处理时已探针的元数据直接回填：免去前端重新探针，也供按时长排序
                // （hinfo = hist.get("info") or {}；真值判断对位）
                let hinfo = h
                    .get("info")
                    .filter(|v| truthy(Some(v)))
                    .cloned()
                    .unwrap_or(json!({}));
                // duration/resolution/size 为既有键（原位更新）；codec 为新键（追加）
                for key in ["duration", "resolution", "codec", "size"] {
                    if truthy(hinfo.get(key)) {
                        obj.insert(
                            key.to_string(),
                            hinfo.get(key).cloned().unwrap_or(Value::Null),
                        );
                    }
                }
            }
            processed.push(entry);
        } else if item.weak.unwrap_or(false) || _is_stream_video(vp) {
            // 弱索引封装可直接处理：同时列入待处理与格式修复桶
            stream.push(make_entry(vp, meta, "stream", None));
            pending.push(make_entry(vp, meta, "pending", None));
        } else {
            pending.push(make_entry(vp, meta, "pending", None));
        }
    }

    for (group, status) in [(&failed_dir, "failed"), (&dup_dir, "duplicate")] {
        for item in group {
            let norm = _norm(&item.path);
            if failed_norm.contains(&norm) {
                continue;
            }
            failed.push(make_entry(
                &item.path,
                (item.mtime, item.size),
                status,
                None,
            ));
            failed_norm.insert(norm);
        }
    }

    let m = load_manifest();
    let roots = m
        .get("roots")
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()));
    let adhoc_files = m
        .get("adhoc_files")
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()));
    let adhoc_count = adhoc_files.as_array().map_or(0, |a| a.len());
    json!({
        "pending": pending,
        "stream": stream,
        "processed": processed,
        "failed": failed,
        "roots": roots,
        "adhoc_files": adhoc_files,
        "adhoc_count": adhoc_count,
    })
}

// ═══ 测试辅助 ══════════════════════════════════════════════════

/// 【测试辅助】清空进程内缓存态（缩略图 LRU/runner 注入/DB 初始化追踪）。
#[doc(hidden)]
pub fn reset_state_for_tests() {
    crate::services::sqlite_util::reset_db_tracking_for_tests();
    {
        let mut lru = thumb_lru_lock();
        lru.map.clear();
        lru.order.clear();
    }
    thumb_inflight_lock().clear();
    *RUNNER.write().unwrap_or_else(|e| e.into_inner()) = None;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::env::set_app_root_for_tests;
    use crate::services::workspace_paths::set_workspace_root_for_tests;
    use crate::services::workspace_store::{ensure_workspace, reset_for_tests, save_history};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    /// 无 tempfile 依赖的临时目录（temp_dir + 进程号 + 序号）。
    fn make_temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hammy_discovery_test_{}_{}_{}",
            tag,
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir); // 残留清理
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// 测试环境：workspace 根 / app 根重定向到临时目录 + 全部进程级态重置。
    /// 持共享测试锁（`test_util::test_lock`，与 runner/llama_integration 等模块
    /// 的内联测试互斥——workspace/app 根 override 是进程级全局态）直到自身
    /// Drop（Drop 先清临时目录、后还锁）。
    struct TestEnv {
        _guard: MutexGuard<'static, ()>,
        ws: PathBuf,   // workspace 根（manifest/history/probe_cache/thumbnails 所在）
        tree: PathBuf, // 视频树根
    }

    impl Drop for TestEnv {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.ws);
            let _ = fs::remove_dir_all(&self.tree);
        }
    }

    fn setup(tag: &str) -> TestEnv {
        let guard = crate::services::test_util::test_lock();
        let ws = make_temp_root(tag);
        let tree = make_temp_root(&format!("{tag}_tree"));
        set_workspace_root_for_tests(ws.clone());
        reset_for_tests();
        // app 根同步重定向 + 便携 ffmpeg 目录布局：把 ffprobe/ffmpeg 路径钉到
        // 临时目录（argv 断言确定性；mock runner 拦截后不会真执行）
        set_app_root_for_tests(ws.clone());
        fs::create_dir_all(ws.join("ffmpeg")).unwrap();
        fs::write(ws.join("ffmpeg").join("ffprobe.exe"), b"").unwrap();
        fs::write(ws.join("ffmpeg").join("ffmpeg.exe"), b"").unwrap();
        ensure_workspace().unwrap();
        reset_state_for_tests();
        TestEnv {
            _guard: guard,
            ws,
            tree,
        }
    }

    fn path_str(p: &Path) -> String {
        p.to_string_lossy().into_owned()
    }

    #[test]
    fn weak_container_sniff() {
        let dir = tempfile::tempdir().unwrap();
        let ts = dir.path().join("a.ts");
        fs::write(&ts, vec![0x47u8; 188 * 4]).unwrap();
        assert!(_is_stream_video(&path_str(&ts)));
        let ps = dir.path().join("b.mpg");
        fs::write(&ps, [&[0u8, 0, 1, 0xba][..], &[0u8; 188]].concat()).unwrap();
        assert!(_is_stream_video(&path_str(&ps)));
        let flv = dir.path().join("c.flv");
        fs::write(&flv, b"FLV\x01\x05\x00\x00\x00\x09").unwrap();
        assert!(_is_stream_video(&path_str(&flv)));
        let fake = dir.path().join("d.mpg");
        fs::write(&fake, b"junk").unwrap();
        assert!(!_is_stream_video(&path_str(&fake)));
        assert!(!_is_stream_video("a.txt"));
    }

    fn set_mtime(p: &Path, secs: u64) {
        let f = fs::OpenOptions::new().write(true).open(p).unwrap();
        f.set_modified(UNIX_EPOCH + Duration::from_secs(secs))
            .unwrap();
    }

    fn touch(p: &Path, content: &[u8]) -> String {
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, content).unwrap();
        path_str(p)
    }

    // ── ffprobe 参考响应 ──

    fn probe_json(duration: &str, start: &str, size: &str) -> Vec<u8> {
        format!(
            r#"{{"streams":[{{"index":0,"codec_name":"h264","codec_type":"video","width":1920,"height":1080,"pix_fmt":"yuv420p"}},{{"index":1,"codec_name":"aac","codec_type":"audio","channels":2}}],"format":{{"duration":"{duration}","size":"{size}","start_time":"{start}","format_name":"mov,mp4"}}}}"#
        )
        .into_bytes()
    }

    const FFPROBE_NO_AUDIO: &[u8] =
        br#"{"streams":[{"codec_name":"h264","codec_type":"video","width":640,"height":360}],"format":{"duration":"3","size":"77","start_time":"0"}}"#;

    const JPEG: &[u8] = &[0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46];

    type MockReply = Result<Option<Vec<u8>>, String>;

    /// mock runner：按命令类型路由回复——argv 含 `image2pipe`（抽帧）走 ffmpeg
    /// 队列，否则（ffprobe）走 probe 队列；队列耗尽回空输出。按类型路由使回复
    /// 对齐不受探针缓存命中与否影响（重试时探针可能命中内存缓存而不消费回复）。
    /// 记录每次 argv。
    #[derive(Clone)]
    struct MockRunner {
        calls: Arc<Mutex<Vec<Vec<String>>>>,
        probe_replies: Arc<Mutex<Vec<MockReply>>>,
        ffmpeg_replies: Arc<Mutex<Vec<MockReply>>>,
    }

    impl MockRunner {
        fn new() -> Self {
            Self {
                calls: Arc::new(Mutex::new(Vec::new())),
                probe_replies: Arc::new(Mutex::new(Vec::new())),
                ffmpeg_replies: Arc::new(Mutex::new(Vec::new())),
            }
        }
        fn call_count(&self) -> usize {
            self.calls.lock().unwrap().len()
        }
        fn calls(&self) -> Vec<Vec<String>> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl SubprocessRunner for MockRunner {
        fn run(
            &self,
            cmd: &[String],
            _timeout: f64,
            _cancel: &dyn hammy_engine::subprocess::CancelFlag,
        ) -> Result<(Option<i32>, Option<Vec<u8>>, Option<Vec<u8>>), String> {
            self.calls.lock().unwrap().push(cmd.to_vec());
            let is_ffmpeg = cmd.iter().any(|a| a == "image2pipe");
            let mut q = if is_ffmpeg {
                self.ffmpeg_replies
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
            } else {
                self.probe_replies.lock().unwrap_or_else(|e| e.into_inner())
            };
            if q.is_empty() {
                Ok((Some(0), Some(Vec::new()), Some(Vec::new())))
            } else {
                Ok((Some(0), q.remove(0)?, Some(Vec::new())))
            }
        }
    }

    /// 安装仅探测（ffprobe）回复的 mock。
    fn install_probe_mock(replies: Vec<MockReply>) -> MockRunner {
        let mut m = MockRunner::new();
        m.probe_replies = Arc::new(Mutex::new(replies));
        set_probe_runner_for_tests(Some(Arc::new(m.clone())));
        m
    }

    /// 固定非零退出码的 runner（ffprobe 坏文件）。
    struct NonZeroRunner;

    impl SubprocessRunner for NonZeroRunner {
        fn run(
            &self,
            _cmd: &[String],
            _timeout: f64,
            _cancel: &dyn hammy_engine::subprocess::CancelFlag,
        ) -> Result<(Option<i32>, Option<Vec<u8>>, Option<Vec<u8>>), String> {
            Ok((Some(1), Some(probe_json("1.5", "0", "3")), Some(Vec::new())))
        }
    }

    /// 安装探测 + 抽帧两类回复的 mock。
    fn install_mock(probe: Vec<MockReply>, ffmpeg: Vec<MockReply>) -> MockRunner {
        let mut m = MockRunner::new();
        m.probe_replies = Arc::new(Mutex::new(probe));
        m.ffmpeg_replies = Arc::new(Mutex::new(ffmpeg));
        set_probe_runner_for_tests(Some(Arc::new(m.clone())));
        m
    }

    fn save_manifest_checked(data: &Value) {
        crate::services::workspace_store::save_manifest(data).unwrap();
    }

    // ═══ LRU ═══

    #[test]
    fn thumb_lru_put_get_evict_and_refresh() {
        let _e = setup("lru");
        thumb_lru_put("a", "u1");
        thumb_lru_put("b", "u2");
        // 命中即 move_to_end：a 置新 → b 变最老
        assert_eq!(thumb_lru_get("a"), Some("u1".to_string()));
        thumb_lru_put("c", "u3");
        // 填到上限（500）恰好容纳，不逐出
        for i in 0..(THUMB_LRU_MAX - 3) {
            thumb_lru_put(&format!("k{i}"), "u");
        }
        assert_eq!(thumb_lru_get("a"), Some("u1".to_string()));
        // 超限 1 条 → 逐出最老的 b（a/c 因被再访问而存活：move_to_end 语义锁定）
        thumb_lru_put("k_overflow", "u");
        assert_eq!(thumb_lru_get("b"), None);
        assert_eq!(thumb_lru_get("a"), Some("u1".to_string()));
        assert_eq!(thumb_lru_get("c"), Some("u3".to_string()));
        // 继续超限 → 逐出当前最老的未再访问键 k0
        thumb_lru_put("k_overflow2", "u");
        assert_eq!(thumb_lru_get("k0"), None);
        assert_eq!(thumb_lru_get("c"), Some("u3".to_string()));
    }

    #[test]
    fn history_path_index_done_failed_by_path() {
        let _e = setup("hist_index");
        save_history(&json!({"entries": [
            {"id": "v1", "status": "ok", "original_path": "C:\\V\\a.mp4", "new_path": "C:/V/b.mp4"},
            {"id": "v2", "status": "skipped", "original_path": "C:\\V\\c.mp4", "new_path": "C:\\V\\c.mp4"},
            {"id": "v3", "status": "error", "original_path": "C:\\V\\d.mp4", "new_path": "C:\\V\\d2.mp4"},
            {"id": "v4", "status": "frame_error", "original_path": "C:\\V\\e.mp4"},
            {"id": "v5", "status": "weird", "new_path": "C:\\V\\x.mp4"},
            {"id": "v6", "status": "ok", "new_path": "C:\\V\\B.mp4"},
        ]}))
        .unwrap();

        let (done, by_path) = _build_history_path_index();
        assert_eq!(
            done,
            HashSet::from([_norm("C:/V/b.mp4"), _norm("C:\\V\\c.mp4")])
        );
        assert_eq!(by_path.len(), 7);
        assert_eq!(by_path[&_norm("C:\\V\\b.mp4")]["id"], json!("v6"));
        assert_eq!(by_path[&_norm("C:/V/A.MP4")]["id"], json!("v1"));
        assert_eq!(by_path[&_norm("C:\\V\\x.mp4")]["id"], json!("v5"));
        assert_eq!(processed_paths(), done);
        assert!(done.contains(&_norm("c:/v/B.mp4")));
        assert!(!done.contains(&_norm("C:\\V\\d.mp4")));
    }

    #[test]
    fn make_entry_fields_and_extra_override() {
        let tree = tempfile::tempdir().unwrap();
        let fstr = touch(&tree.path().join("movie.mp4"), b"0123456789");

        let entry = make_entry(&fstr, (1700000000, 10), "pending", None);
        assert_eq!(entry["id"], json!(stable_id(&fstr)));
        assert_eq!(entry["path"], json!(fstr));
        assert_eq!(entry["name"], json!("movie.mp4"));
        assert_eq!(entry["dir"], json!(path_str(tree.path())));
        assert_eq!(entry["size"], json!(10));
        assert_eq!(entry["mtime"], json!(1700000000));
        assert_eq!(entry["duration"], json!(0));
        assert_eq!(entry["resolution"], json!(""));
        assert_eq!(entry["status"], json!("pending"));

        let mut extra = Map::new();
        extra.insert("id".to_string(), json!("hist-x"));
        let entry2 = make_entry(&fstr, (0, 0), "processed", Some(&extra));
        assert_eq!(entry2["id"], json!("hist-x"));
        assert_eq!(entry2["status"], json!("processed"));
    }

    #[test]
    fn collect_all_merges_roots_and_adhoc() {
        let e = setup("collect_all");
        let a1 = touch(&e.tree.join("a1.mp4"), b"x");
        let _a2 = touch(&e.tree.join("sub").join("a2.mp4"), b"x");
        touch(&e.tree.join("_failed").join("f.mp4"), b"x");
        let note = touch(&e.tree.join("note.txt"), b"x");
        let b1 = touch(&e.tree.join("tree_b").join("b1.mkv"), b"x");
        let loose = touch(&e.ws.join("loose.mp4"), b"x");

        save_manifest_checked(&json!({
            "roots": [
                json!(path_str(&e.tree)),
                json!(b1),
                json!(path_str(&e.tree.join("no_such_dir"))),
            ],
            "adhoc_files": [
                json!(a1),
                json!(note),
                json!(loose),
                json!(path_str(&e.tree.join("ghost.mp4"))),
            ],
        }));

        let videos = collect_all();
        let names: Vec<String> = videos
            .iter()
            .map(|v| {
                Path::new(v)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(names, vec!["a1.mp4", "a2.mp4", "b1.mkv", "loose.mp4"]);
    }

    #[test]
    fn scan_all_failed_bucket_from_excluded_dirs() {
        let e = setup("scan_excluded");
        let f1 = touch(&e.tree.join("_failed").join("f1.mp4"), b"x");
        touch(&e.tree.join("_failed").join("f2.txt"), b"x");
        touch(&e.tree.join("_failed").join("sub").join("deeper.mp4"), b"x");
        let d1 = touch(&e.tree.join("_duplicates").join("d1.mkv"), b"x");
        touch(
            &e.tree.join("_duplicates").join("sub").join("deep.mp4"),
            b"x",
        );
        let sf1 = touch(&e.tree.join("sub").join("_failed").join("sf1.mp4"), b"x");
        touch(&e.tree.join("normal.mp4"), b"x");

        save_manifest_checked(&json!({
            "roots": [json!(path_str(&e.tree))],
            "adhoc_files": [],
        }));

        let result = scan_all();
        let failed: Vec<(String, String)> = result["failed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| {
                (
                    f["path"].as_str().unwrap().to_string(),
                    f["status"].as_str().unwrap().to_string(),
                )
            })
            .collect();
        assert_eq!(
            failed,
            vec![
                (f1, "failed".to_string()),
                (sf1, "failed".to_string()),
                (d1, "duplicate".to_string()),
            ]
        );
        assert_eq!(result["pending"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn scan_all_weak_container_goes_to_stream_and_pending() {
        let e = setup("scan_stream");
        let ts = vec![0x47u8; 188 * 4];
        touch(&e.tree.join("a.mp4"), b"junk");
        touch(&e.tree.join("b.ts"), &ts);
        touch(&e.tree.join("c.mts"), &ts);
        touch(
            &e.tree.join("d.mpg"),
            &[&[0u8, 0, 1, 0xba][..], &[0u8; 188]].concat(),
        );
        touch(&e.tree.join("f.flv"), b"FLV\x01\x05\x00\x00\x00\x09");
        touch(&e.tree.join("g.mpg"), b"junk");
        touch(&e.tree.join("script.ts"), b"export const x = 1;");

        save_manifest_checked(&json!({
            "roots": [json!(path_str(&e.tree))],
            "adhoc_files": [],
        }));
        save_history(&json!({"entries": []})).unwrap();

        let result = scan_all();
        let names = |key: &str| -> Vec<String> {
            result[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x["name"].as_str().unwrap().to_string())
                .collect()
        };
        assert_eq!(names("stream"), vec!["b.ts", "c.mts", "d.mpg", "f.flv"]);
        assert_eq!(
            names("pending"),
            vec!["a.mp4", "b.ts", "c.mts", "d.mpg", "f.flv", "g.mpg"]
        );
    }

    #[test]
    fn prune_excluded_dirs_removes_empty_and_keeps_with_video() {
        let e = setup("prune_excluded");
        let empty_dup = e.tree.join("x").join("_duplicates");
        touch(&empty_dup.join("only.txt"), b"x");
        let failed_with_video = e.tree.join("y").join("_failed");
        touch(&failed_with_video.join("nested").join("v.mp4"), b"x");
        let other = e.tree.join("other");
        touch(&other.join("only.txt"), b"x");

        prune_excluded_dirs(&[
            path_str(&empty_dup),
            path_str(&failed_with_video),
            path_str(&other),
        ]);
        assert!(!empty_dup.exists());
        assert!(failed_with_video.exists());
        assert!(other.exists());
    }

    #[test]
    fn probe_video_cache_hit_and_invalidation() {
        let e = setup("probe_cache");
        let v = e.tree.join("v.mp4");
        let vstr = touch(&v, b"hello");
        set_mtime(&v, 1_700_000_000);

        let m = install_probe_mock(vec![
            Ok(Some(probe_json("12.5", "0.500000", "5"))),
            Ok(Some(probe_json("12.5", "0.500000", "5"))),
            Ok(Some(probe_json("12.5", "0.500000", "5"))),
        ]);

        let info = probe_video(&vstr);
        assert_eq!(m.call_count(), 1);
        assert_eq!(info["duration"], json!(12.5));
        assert_eq!(info["size"], json!(5));
        assert_eq!(info["resolution"], json!("1920x1080"));
        assert_eq!(info["codec"], json!("h264"));
        assert_eq!(info["audio_codec"], json!("aac"));
        assert_eq!(info["has_audio"], json!(true));

        let info2 = probe_video(&vstr);
        assert_eq!(m.call_count(), 1);
        assert_eq!(info2, info);

        set_mtime(&v, 1_700_500_000);
        let _ = probe_video(&vstr);
        assert_eq!(m.call_count(), 2);
        assert_eq!(probe_video(&vstr)["duration"], json!(12.5));
        assert_eq!(m.call_count(), 2);

        fs::write(&v, b"0123456789").unwrap();
        set_mtime(&v, 1_700_500_000);
        let _ = probe_video(&vstr);
        assert_eq!(m.call_count(), 3);
    }

    #[test]
    fn probe_cache_persist_reload_and_prune() {
        let e = setup("probe_flush");
        let v1 = touch(&e.tree.join("v.mp4"), b"hello");
        let v2 = touch(&e.tree.join("b.mp4"), b"world");
        set_mtime(Path::new(&v1), 1_700_000_000);
        set_mtime(Path::new(&v2), 1_700_000_001);

        let m = install_probe_mock(vec![
            Ok(Some(probe_json("12.5", "0.500000", "5"))),
            Ok(Some(probe_json("9.9", "0", "1000"))),
        ]);
        let i1 = probe_video(&v1);
        let i2 = probe_video(&v2);
        assert_eq!(m.call_count(), 2);
        assert_eq!(i2["size"], json!(1000));
        assert_eq!(i2["duration"], json!(9.9));
        let db = cache_db_file();
        assert!(db.exists());

        reset_state_for_tests();
        let m2 = install_probe_mock(vec![]);
        let info = probe_video(&v1);
        assert_eq!(m2.call_count(), 0);
        assert_eq!(info, i1);

        set_mtime(Path::new(&v1), 1_701_000_000);
        let info = probe_video(&v1);
        assert_eq!(m2.call_count(), 1);
        assert_eq!(info, json!({}));

        prune_probe_cache(std::slice::from_ref(&v2)).unwrap();
        let count: i64 = with_db(&db, CACHE_SCHEMA, true, |conn| {
            conn.query_row("SELECT COUNT(*) FROM probe_cache", [], |r| r.get(0))
        })
        .unwrap();
        assert_eq!(count, 1);

        clear_probe_cache();
        let count_after: i64 = with_db(&db, CACHE_SCHEMA, true, |conn| {
            conn.query_row("SELECT COUNT(*) FROM probe_cache", [], |r| r.get(0))
        })
        .unwrap();
        assert_eq!(count_after, 0);
    }

    #[test]
    fn probe_video_failures_not_cached() {
        let e = setup("probe_fail");
        let vstr = touch(&e.tree.join("v.mp4"), b"x");

        for reply in [
            Ok(Some(b"{not json".to_vec())),
            Ok(None),
            Ok(Some(b"{}".to_vec())),
        ] {
            let _m = install_probe_mock(vec![reply]);
            assert_eq!(probe_video(&vstr), json!({}));
            assert!(!cache_db_file().exists());
        }

        set_probe_runner_for_tests(Some(Arc::new(NonZeroRunner)));
        assert_eq!(probe_video(&vstr), json!({}));
        set_probe_runner_for_tests(None);
        assert!(!cache_db_file().exists());
    }

    #[test]
    fn probe_video_no_audio_stream() {
        let e = setup("probe_noaudio");
        let v = e.tree.join("v.mp4");
        let vstr = touch(&v, b"xxxxx");
        set_mtime(&v, 1_700_000_000);
        let m = install_probe_mock(vec![Ok(Some(FFPROBE_NO_AUDIO.to_vec()))]);
        let info = probe_video(&vstr);
        assert_eq!(m.call_count(), 1);
        assert_eq!(info["duration"], json!(3.0));
        assert_eq!(info["size"], json!(77));
        assert_eq!(info["resolution"], json!("640x360"));
        assert_eq!(info["codec"], json!("h264"));
        assert_eq!(info["audio_codec"], json!(""));
        assert_eq!(info["has_audio"], json!(false));
    }

    #[test]
    fn thumbnail_disk_cache_and_invalidation() {
        let e = setup("argv_thumb");
        let v = e.tree.join("v.mp4");
        let vstr = touch(&v, b"hello");
        set_mtime(&v, 1_700_000_000);
        save_history(&json!({"entries": [{"id": "vid_t", "thumb_time": "00:00:07"}]}))
            .unwrap();
        let m = install_mock(
            vec![Ok(Some(probe_json("25", "1.500000", "5")))],
            vec![Ok(Some(JPEG.to_vec()))],
        );
        let url = generate_thumbnail(&vstr, "vid_t").unwrap();
        assert_eq!(
            url,
            format!("data:image/jpeg;base64,{}", STANDARD.encode(JPEG))
        );
        let calls = m.calls();
        assert_eq!(calls.len(), 2);
        assert!(calls[1].windows(2).any(|w| w == ["-ss", "7.000000"]));
        assert!(calls[1].iter().any(|a| a == "-vf"));

        let cache = thumb_path("vid_t");
        assert!(fs::read(&cache).unwrap().starts_with(&[0xff, 0xd8]));

        let m2 = install_probe_mock(vec![]);
        assert_eq!(generate_thumbnail(&vstr, "vid_t").unwrap(), url);
        assert_eq!(m2.call_count(), 0);

        invalidate_thumbnail("vid_t");
        assert!(!cache.exists());
        assert_eq!(thumb_lru_get("vid_t"), None);
    }

    #[test]
    fn timeout_aborts_attempt_chain() {
        let e = setup("timeout_chain");
        let vstr = touch(&e.tree.join("v.mp4"), b"hello");
        set_mtime(Path::new(&vstr), 1_700_000_000);
        let m = install_mock(
            vec![Ok(Some(probe_json("25", "0.000000", "5")))],
            vec![Ok(None)],
        );
        assert_eq!(generate_poster(&vstr, "vid_x"), None);
        assert_eq!(m.call_count(), 2);
    }

    #[test]
    fn spawn_failure_falls_back_to_next_attempt() {
        let e = setup("spawn_fail");
        let vstr = touch(&e.tree.join("v.mp4"), b"hello");
        set_mtime(Path::new(&vstr), 1_700_000_000);
        let m = install_mock(
            vec![Err("FileNotFoundError".to_string())],
            vec![Ok(Some(JPEG.to_vec()))],
        );
        let out = generate_poster(&vstr, "vid_y").unwrap();
        assert_eq!(out, JPEG);
        let calls = m.calls();
        assert_eq!(calls.len(), 2);
        assert!(calls[1].windows(2).any(|w| w == ["-ss", "0.000000"]));
    }

    #[test]
    fn history_thumb_seconds_parsing() {
        let _e = setup("thumb_time");
        save_history(&json!({"entries": [
            {"id": "t1", "thumb_time": "00:01:05"},
            {"id": "t2", "thumb_time": "1:23:45"},
            {"id": "t3", "thumb_time": "123:45:67"},
            {"id": "t4", "thumb_time": "  0:00:10  "},
            {"id": "t5", "thumb_time": "1:2:3"},
            {"id": "t6", "thumb_time": "aa:bb:cc"},
            {"id": "t7", "thumb_time": "0:00:001"},
            {"id": "t8", "thumb_time": "0:00:10extra"},
            {"id": "t9", "thumb_time": ""},
            {"id": "t10", "thumb_time": 65},
            {"id": "t11", "thumb_time": null},
            {"id": "t12"},
        ]}))
        .unwrap();
        assert_eq!(_history_thumb_seconds("t1"), Some(65.0));
        assert_eq!(_history_thumb_seconds("t2"), Some(5025.0));
        assert_eq!(_history_thumb_seconds("t3"), Some(445567.0));
        assert_eq!(_history_thumb_seconds("t4"), Some(10.0));
        for id in ["t5", "t6", "t7", "t8", "t9", "t10", "t11", "t12", "ghost"] {
            assert_eq!(_history_thumb_seconds(id), None, "case {id}");
        }
    }

    #[test]
    fn scan_all_full_chain() {
        let e = setup("scan_all");
        let done_p = touch(&e.tree.join("v_done.mp4"), b"x");
        let loose_in_tree = touch(&e.tree.join("v_loose.mp4"), b"x");
        let pend_p = touch(&e.tree.join("v_pend.mp4"), b"x");
        let fail_p = touch(&e.tree.join("_failed").join("v_fail.mp4"), b"x");
        let dup_p = touch(&e.tree.join("_duplicates").join("v_dup.mkv"), b"x");
        let loose_p = touch(&e.ws.join("loose.mp4"), b"x");

        save_history(&json!({"entries": [
            {
                "id": "hist1", "status": "ok",
                "original_path": done_p, "new_path": done_p,
                "title": "T1", "plot": "P1", "tags": ["a", "b"],
                "original_name": "v_done", "processed_at": 1700000000,
                "info": {"duration": 33, "resolution": "640x360", "codec": "h265", "size": 999},
            },
            {
                "id": "hist2", "status": "error", "original_path": fail_p,
            },
        ]}))
        .unwrap();
        save_manifest_checked(&json!({
            "roots": [json!(path_str(&e.tree))],
            "adhoc_files": [json!(fail_p), json!(loose_p)],
        }));

        let result = scan_all();
        assert_eq!(result["roots"], json!([path_str(&e.tree)]));
        assert_eq!(result["adhoc_count"], json!(2));

        let proc_list = result["processed"].as_array().unwrap();
        assert_eq!(proc_list.len(), 1);
        let pe = &proc_list[0];
        assert_eq!(pe["id"], json!("hist1"));
        assert_eq!(pe["path"], json!(path_str(&e.tree.join("v_done.mp4"))));
        assert_eq!(pe["status"], json!("processed"));
        assert_eq!(pe["title"], json!("T1"));
        assert_eq!(pe["plot"], json!("P1"));
        assert_eq!(pe["tags"], json!(["a", "b"]));
        assert_eq!(pe["original_name"], json!("v_done"));
        assert_eq!(pe["processed_at"], json!(1700000000));
        assert_eq!(pe["duration"], json!(33));
        assert_eq!(pe["resolution"], json!("640x360"));
        assert_eq!(pe["size"], json!(999));
        assert_eq!(pe["codec"], json!("h265"));

        let pend_list = result["pending"].as_array().unwrap();
        let pend_names: Vec<&str> = pend_list
            .iter()
            .map(|x| x["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            pend_names,
            vec!["v_loose.mp4", "v_pend.mp4", "v_fail.mp4", "loose.mp4"]
        );
        for p in pend_list {
            assert_eq!(p["status"], json!("pending"));
            assert!(p["mtime"].as_i64().unwrap() > 0);
            assert_eq!(p["size"], json!(1));
        }
        assert_eq!(pend_list[0]["path"], json!(loose_in_tree));
        assert_eq!(pend_list[1]["path"], json!(pend_p));
        assert_eq!(pend_list[2]["path"], json!(fail_p));
        assert_eq!(pend_list[3]["path"], json!(loose_p));

        let fail_list = result["failed"].as_array().unwrap();
        assert_eq!(fail_list.len(), 2);
        assert_eq!(fail_list[0]["path"], json!(fail_p));
        assert_eq!(fail_list[0]["status"], json!("failed"));
        assert_eq!(fail_list[1]["path"], json!(dup_p));
        assert_eq!(fail_list[1]["status"], json!("duplicate"));
        for f in fail_list {
            assert!(f.get("title").is_none());
        }
    }
}
