//! discovery — 多源视频发现、已处理过滤与缩略图/探针
//!（Python `gui_app/discovery.py` 对位）。
//! JSON 形态键序与 Python dict 一致；路径归一 normcase(normpath)；子进程经
//! [`runner`] seam 注入；并发原语自实现；os.walk 语义手写对位。

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};

use hammy_engine::collector::{is_mpeg_ts, is_video_file, py_norm_input};
use hammy_engine::dedup::DUPLICATES_DIR;
use hammy_engine::env::{VIDEO_EXTS_AMBIGUOUS, VIDEO_EXTS_CERTAIN};
use hammy_engine::format_fix::CONVERT_EXTS;
use hammy_engine::subprocess::{AtomicCancel, SubprocessRunner};
use hammy_engine::utils::{
    force_rmtree, is_junction, normcase_normpath, path_exists, path_stat, py_decimal, safe_float,
    safe_int, to_long_path,
};

use crate::services::constants::{
    PROBE_POOL_WORKERS, PROBE_TIMEOUT, THUMB_LRU_MAX, THUMB_MAX_SIDE, THUMB_TIMEOUT,
};
use crate::services::env::{ffmpeg_exe, ffprobe_exe};
use crate::services::workspace_paths::{probe_cache_file, stable_id, thumb_path};
use crate::services::workspace_store::{
    get_history_by_id, load_history, load_manifest, read_json, write_json,
};

// ═══ 通用小工具 ════════════════════════════════════════════════

/// Python 对位 `_norm(p) = os.path.normcase(os.path.normpath(p))`。
fn _norm(p: &str) -> String {
    normcase_normpath(p)
}

/// `(int(st.st_mtime), st.st_size)` 对位。
/// mtime 取整秒（as_secs；Python `int(st_mtime)` 对正数同为截断）。
fn md_mtime_size(md: &fs::Metadata) -> (i64, u64) {
    let mtime = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    (mtime, md.len())
}

/// 同上；stat 失败（OSError）→ `(0, 0)`。
fn stat_mtime_size(p: &Path) -> (i64, u64) {
    path_stat(p).map(|md| md_mtime_size(&md)).unwrap_or((0, 0))
}

/// Python `time.time()` 对位（epoch 起秒，f64）。
fn epoch_secs_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Python 真值判断对位（`bool(value)`）：None/false/0/空串/空容器为假。
fn py_truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_none_or(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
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

/// Python `ent.get(k) == 数值` 对位：None/字符串/bool 不等，int/float 数值相等。
fn num_eq(v: Option<&Value>, target: f64) -> bool {
    v.and_then(Value::as_f64).is_some_and(|f| f == target)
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

/// Python 对位 `_is_processed`：history 中有记录（且 status 为 ok/skipped）。
fn _is_processed(path: &str, history_paths: &HashSet<String>) -> bool {
    history_paths.contains(&_norm(path))
}

/// Python 对位 `_build_history_path_index`：返回 (done_paths, failed_paths,
/// by_path)；by_path 新名/原名双映射后写覆盖，done 按 ok/skipped 记路径。
fn _build_history_path_index() -> (HashSet<String>, HashSet<String>, HashMap<String, Value>) {
    let h = load_history();
    let mut done = HashSet::new();
    let mut failed = HashSet::new();
    let mut by_path: HashMap<String, Value> = HashMap::new();
    // 借用迭代（免 entries 全量深拷贝；仅 by_path 落表时克隆命中条目）
    let empty = Vec::new();
    let entries = h.get("entries").and_then(Value::as_array).unwrap_or(&empty);
    for e in entries {
        let status = e.get("status").and_then(Value::as_str).unwrap_or("");
        // Python `if p:`：缺失/null/空串均跳过（非字符串条目 Python 会 TypeError，
        // 此处 as_str 降级跳过——实际数据恒为字符串）
        let new_p = e
            .get("new_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let orig_p = e
            .get("original_path")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        for p in [new_p, orig_p].into_iter().flatten() {
            by_path.insert(_norm(p), e.clone());
        }
        if status == "ok" || status == "skipped" {
            if let Some(p) = new_p {
                done.insert(_norm(p));
            }
            if status == "skipped" {
                if let Some(p) = orig_p {
                    done.insert(_norm(p));
                }
            }
        } else if status == "error" || status == "frame_error" {
            for p in [new_p, orig_p].into_iter().flatten() {
                failed.insert(_norm(p));
            }
        }
    }
    (done, failed, by_path)
}

/// Python 对位 `processed_paths`：已处理视频路径集合（normcase）。
pub fn processed_paths() -> HashSet<String> {
    let (done, _, _) = _build_history_path_index();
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

// ═══ 探针缓存 ══════════════════════════════════════════════════

/// 探针内存缓存态（Python `_probe_mem/_probe_loaded/_probe_dirty/_probe_last_flush`
/// 四个模块级变量对位，同受一把锁保护）。
#[derive(Default)]
struct ProbeState {
    mem: HashMap<String, Value>, // normcase 路径 → 条目
    loaded: bool,
    dirty: bool,
    last_flush: f64,
}

static PROBE: LazyLock<Mutex<ProbeState>> = LazyLock::new(|| Mutex::new(ProbeState::default()));

fn probe_lock() -> MutexGuard<'static, ProbeState> {
    PROBE.lock().unwrap_or_else(|e| e.into_inner())
}

/// 探针缓存攒批落盘防抖（Python `flush_probe_cache` 默认参 debounce=1.5 对位）。
const PROBE_FLUSH_DEBOUNCE: f64 = 1.5;

/// Python 对位 `probe_video`：探针元数据子集——先读缓存（mtime+size 校验），
/// 未命中真探针并写回。
pub fn probe_video(path: &str) -> Value {
    let key = _norm(path);
    // stat 失败（OSError）→ (0, 0)，继续走缓存比对（Python 同款）
    let (mtime, size) = stat_mtime_size(Path::new(path));
    {
        let mut st = probe_lock();
        if !st.loaded {
            // read_json(PROBE_CACHE_FILE, {}) 后 merge 进内存（Python dict.update 对位）；
            // 非 object 的损坏形态 Python 会抛 TypeError，此处宽松为空
            let disk = read_json(&probe_cache_file(), json!({}));
            if let Value::Object(m) = disk {
                st.mem.extend(m);
            }
            st.loaded = true;
        }
        // 命中条件：mtime+size 相等 且 duration 真值
        let hit = st.mem.get(&key).is_some_and(|ent| {
            num_eq(ent.get("mtime"), mtime as f64)
                && num_eq(ent.get("size"), size as f64)
                && py_truthy(ent.get("duration"))
        });
        if hit {
            let ent = st.mem.get(&key).unwrap();
            // Python `{k: ent.get(k) for k in (...)}` 对位：键序一致、缺失键 → null
            let mut out = Map::new();
            for k in [
                "duration",
                "size",
                "resolution",
                "codec",
                "audio_codec",
                "has_audio",
            ] {
                out.insert(k.to_string(), ent.get(k).cloned().unwrap_or(Value::Null));
            }
            return Value::Object(out);
        }
    }
    let info = _ffprobe_video(path);
    if matches!(&info, Value::Object(o) if !o.is_empty()) {
        // `entry = {"mtime": mtime, "size": size, **info}` 对位：内层 "size"
        // （ffprobe format.size）覆盖外层占位值，键位置保留在插入序 2
        let mut entry = Map::new();
        entry.insert("mtime".to_string(), json!(mtime));
        entry.insert("size".to_string(), json!(size));
        if let Value::Object(im) = &info {
            for (k, v) in im {
                entry.insert(k.clone(), v.clone());
            }
        }
        let mut st = probe_lock();
        st.mem.insert(key, Value::Object(entry));
        st.dirty = true;
    }
    info
}

/// Python 对位 `flush_probe_cache(force=False, debounce=1.5)`（默认防抖 1.5s）。
pub fn flush_probe_cache(force: bool) -> io::Result<()> {
    flush_probe_cache_debounced(force, PROBE_FLUSH_DEBOUNCE)
}

/// `flush_probe_cache` 全参对位：快照锁内拷贝、锁外写盘（Python `dict(_probe_mem)`
/// 语义——json.dump 期间不持锁遍历原 dict）。不 dirty 时直接返回（不写盘）。
pub fn flush_probe_cache_debounced(force: bool, debounce: f64) -> io::Result<()> {
    let now = epoch_secs_f64();
    let snapshot = {
        let mut st = probe_lock();
        if !st.dirty {
            return Ok(());
        }
        if !force && now - st.last_flush < debounce {
            return Ok(());
        }
        let snapshot: Map<String, Value> =
            st.mem.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        st.dirty = false;
        st.last_flush = now;
        snapshot
    };
    write_json(&probe_cache_file(), &Value::Object(snapshot))
}

/// Python 对位 `prune_probe_cache(paths)`：剔除不在 keep 集合中的内存条目并强制
/// 落盘。未加载（本进程未碰过探针）时不动（Python `if not _probe_loaded: return`
/// 对位）。
pub fn prune_probe_cache(paths: &[String]) -> io::Result<()> {
    if !probe_lock().loaded {
        return Ok(());
    }
    let keep: HashSet<String> = paths.iter().map(|p| _norm(p)).collect();
    {
        let mut st = probe_lock();
        let stale: Vec<String> = st
            .mem
            .keys()
            .filter(|k| !keep.contains(*k))
            .cloned()
            .collect();
        for k in &stale {
            st.mem.remove(k);
        }
        if !stale.is_empty() {
            st.dirty = true;
        }
    }
    flush_probe_cache_debounced(true, PROBE_FLUSH_DEBOUNCE)
}

/// Python 对位 `clear_probe_cache`：清空内存条目，磁盘文件一并删除
/// （`PROBE_CACHE_FILE.unlink(missing_ok=True)` 对位）。
pub fn clear_probe_cache() {
    {
        let mut st = probe_lock();
        st.mem.clear();
        st.dirty = false;
    }
    let _ = fs::remove_file(to_long_path(probe_cache_file()));
}

/// Python 对位 `_ffprobe_video`：ffprobe 获取视频元数据子集。
/// 信号量限并发；超时/spawn 失败/解析失败 → `{}`（Python 外层 `except Exception`
/// 对位）。
fn _ffprobe_video(path: &str) -> Value {
    let _permit = FFMPEG_SEMAPHORE.acquire();
    // 命令 argv 与 Python 逐参数一致（discovery.py:238-241）
    let cmd = vec![
        ffprobe_exe(),
        "-v".to_string(),
        "quiet".to_string(),
        "-print_format".to_string(),
        "json".to_string(),
        "-show_format".to_string(),
        "-show_streams".to_string(),
        path.to_string(),
    ];
    match run_capture(&cmd, PROBE_TIMEOUT) {
        // Python: result.returncode != 0 → {}（坏文件不落缓存）
        Ok((Some(0), Some(stdout))) => _parse_ffprobe_stdout(&stdout),
        _ => json!({}), // 超时/spawn 失败/非零退出码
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
        None => 0i64,
        Some(v) => {
            let f = safe_float(v, 0.0);
            if f.is_infinite() {
                return json!({});
            }
            f.trunc() as i64
        }
    };
    // size = int(fmt.get("size", 0))：int 直转（字符串整数可解析，"12.5" 抛异常 → 0）
    let size = fmt.get("size").map(|v| safe_int(v, 0)).unwrap_or(0);

    let mut resolution = String::new();
    let mut codec = String::new();
    if let Some(vs_obj) = vs.as_object() {
        // Python `if vs and vs.get("width")`：空 dict/None/0 宽度均跳过
        if !vs_obj.is_empty() && py_truthy(vs_obj.get("width")) {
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
        if !vs_obj.is_empty() && py_truthy(vs_obj.get("codec_name")) {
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

/// `_THUMB_TIME_RE = r"\d{1,3}:\d{2}:\d{2}"` 的 fullmatch 对位（严格 3 段：
/// 时 1-3 位、分/秒各 2 位，ASCII 数字；整串匹配）。手写分段解析对位
/// （hammy-app 未依赖 regex crate；Python `\d` 的 Unicode 数字分支不出现）。
fn thumb_time_fullmatch(s: &str) -> bool {
    let parts: Vec<&str> = s.split(':').collect();
    let digits = |p: &str, min: usize, max: usize| {
        let n = p.chars().count();
        (min..=max).contains(&n) && p.chars().all(|c| py_decimal(c).is_some())
    };
    parts.len() == 3 && digits(parts[0], 1, 3) && digits(parts[1], 2, 2) && digits(parts[2], 2, 2)
}

/// Python 对位 `_history_thumb_seconds`：history 中 AI 给出的 thumb_time
/// （HH:MM:SS）→ 秒；无效返回 None。
fn _history_thumb_seconds(vid: &str) -> Option<f64> {
    // (get_history_by_id(vid) or {}).get("thumb_time")：缺失/显式 null → None
    let raw = get_history_by_id(vid)
        .and_then(|e| e.get("thumb_time").cloned())
        .filter(|v| !v.is_null());
    // isinstance(raw, str) 对位
    let raw = raw.as_ref().and_then(Value::as_str)?;
    let t = raw.trim(); // Python raw.strip()
    if !thumb_time_fullmatch(t) {
        return None;
    }
    let mut parts = t.split(':');
    // fullmatch 已保证三段为十进制数字
    let num = |p: &str| -> i64 {
        p.chars()
            .fold(0i64, |acc, c| acc * 10 + py_decimal(c).unwrap_or(0) as i64)
    };
    let h = num(parts.next()?);
    let m = num(parts.next()?);
    let s = num(parts.next()?);
    Some((h * 3600 + m * 60 + s) as f64)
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
        format!("{ss:.6}"), // f"{ss:.6f}" 对位
        "-i".to_string(),
        path.to_string(),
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
    // 原子写入磁盘缓存（tmp + os.replace，失败按 OSError: pass 吞掉）
    let tmp = cache.with_extension("jpg.tmp");
    let _ = write_then_replace(&tmp, &cache, &data);
    let url = format!("data:image/jpeg;base64,{}", b64_encode(&data));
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
                let url = format!("data:image/jpeg;base64,{}", b64_encode(&data));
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
                // 原子写入磁盘缓存（tmp + os.replace，避免并发写出截断 JPEG）
                let tmp = cache.with_extension("jpg.tmp"); // with_suffix(".jpg.tmp") 对位
                let _ = write_then_replace(&tmp, &cache, &out);
                let url = format!("data:image/jpeg;base64,{}", b64_encode(&out));
                thumb_lru_put(vid, &url);
                return Some(url);
            }
        }
    }
    None
}

/// tmp 写入 + `os.replace` 原子替换（Windows std::fs::rename 自带覆盖语义；
/// rename 失败清目标重试一次，与 workspace_store 同款兜底）。
fn write_then_replace(tmp: &Path, dst: &Path, data: &[u8]) -> io::Result<()> {
    fs::write(to_long_path(tmp), data)?;
    match fs::rename(to_long_path(tmp), to_long_path(dst)) {
        Ok(()) => Ok(()),
        Err(_) => {
            let _ = fs::remove_file(to_long_path(dst));
            fs::rename(to_long_path(tmp), to_long_path(dst))
        }
    }
}

/// 标准字母表 base64 编码（Python `base64.b64encode` 对位，带 `=` 填充）。
/// hammy-app 未依赖 base64 crate，内联实现（RFC 4648 向量单测锁定）。
fn b64_encode(data: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TBL[(n >> 18) as usize & 63] as char);
        out.push(TBL[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            TBL[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TBL[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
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

/// 弱索引封装视频：后缀 ∈ CONVERT_EXTS 且文件头匹配。Python `_is_stream_video`。
fn _is_stream_video(path: &str) -> bool {
    CONVERT_EXTS.contains(&_ext_lower(path).as_str()) && _sniff_weak_container(path)
}

/// 可处理视频 = 全部发现视频（弱索引封装已可直接处理）。Python `processable_videos` 对位。
pub fn processable_videos() -> Vec<String> {
    collect_all()
}

/// Python 对位 `scan_all`：全量扫描（根 + 零散 + 失败目录），返回
/// `{pending, processed, failed, roots, adhoc_files, adhoc_count}`；
/// 弱索引封装单列 stream 桶。
pub fn scan_all() -> Value {
    let (done_paths, failed_paths, history_by_path) = _build_history_path_index();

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
        if _is_processed(vp, &done_paths) {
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
                    .filter(|v| py_truthy(Some(v)))
                    .cloned()
                    .unwrap_or(json!({}));
                // duration/resolution/size 为既有键（原位更新）；codec 为新键（追加）
                for key in ["duration", "resolution", "codec", "size"] {
                    if py_truthy(hinfo.get(key)) {
                        obj.insert(
                            key.to_string(),
                            hinfo.get(key).cloned().unwrap_or(Value::Null),
                        );
                    }
                }
            }
            processed.push(entry);
        } else if failed_paths.contains(&norm) {
            failed.push(make_entry(vp, meta, "failed", None));
            failed_norm.insert(norm);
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

/// 【测试辅助】清空进程内缓存态（探针缓存/缩略图 LRU/runner 注入）。
#[doc(hidden)]
pub fn reset_state_for_tests() {
    {
        let mut st = probe_lock();
        *st = ProbeState::default();
    }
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

    fn keys(v: &Value) -> Vec<String> {
        v.as_object().unwrap().keys().cloned().collect()
    }

    fn touch(p: &Path, content: &[u8]) -> String {
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, content).unwrap();
        path_str(p)
    }

    /// 重新钉住 workspace 根到本测试目录。本模块测试已持共享测试锁
    /// （test_util::test_lock），持锁者之间不再互踩；此 pin 为防御性保障
    /// （进程级 override 可能被未持锁的外部代码/历史状态带偏），条件写——
    /// 已是本目录则不动。
    fn pin_root(e: &TestEnv) {
        if crate::services::workspace_paths::workspace_root() != e.ws {
            set_workspace_root_for_tests(e.ws.clone());
        }
    }

    /// 重新钉住 app 根（ffmpeg/ffprobe 解析缓存随之失效重解析）。同
    /// [`pin_root`]：llama_integration 等测试也并发翻转 app 根 override。
    fn pin_app_root(e: &TestEnv) {
        if crate::services::env::app_root() != e.ws {
            set_app_root_for_tests(e.ws.clone());
        }
    }

    /// 纯读调用的抗干扰重试：连续两次结果一致才采信（对冲瞬态翻转）。
    fn retry_stable<T: PartialEq + Clone>(mut f: impl FnMut() -> T) -> T {
        let mut prev = f();
        for _ in 0..200 {
            let cur = f();
            if cur == prev {
                return cur;
            }
            prev = cur;
        }
        prev
    }

    // ── ffprobe 参考响应（Python 参考响应形态：duration/size/start_time 均为字符串）──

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

    // ═══ b64 / LRU（自实现原语）═══

    #[test]
    fn b64_encode_rfc4648_vectors() {
        assert_eq!(b64_encode(b""), "");
        assert_eq!(b64_encode(b"f"), "Zg==");
        assert_eq!(b64_encode(b"fo"), "Zm8=");
        assert_eq!(b64_encode(b"foo"), "Zm9v");
        assert_eq!(b64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(b64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(b64_encode(b"foobar"), "Zm9vYmFy");
    }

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

    // ═══ 已处理识别 ═══

    /// Python `_build_history_path_index` 语义锁定：done/failed/by_path 三集合。
    #[test]
    fn history_path_index_done_failed_by_path() {
        let _e = setup("hist_index");
        save_history(&json!({"entries": [
            // ok：done 记 new_path（斜杠/大小写差异由 _norm 归一）
            {"id": "v1", "status": "ok", "original_path": "C:\\V\\a.mp4", "new_path": "C:/V/b.mp4"},
            // skipped：done 记 new_path + original_path
            {"id": "v2", "status": "skipped", "original_path": "C:\\V\\c.mp4", "new_path": "C:\\V\\c.mp4"},
            // error：failed 记两路
            {"id": "v3", "status": "error", "original_path": "C:\\V\\d.mp4", "new_path": "C:\\V\\d2.mp4"},
            // frame_error：failed 记 original_path（无 new_path）
            {"id": "v4", "status": "frame_error", "original_path": "C:\\V\\e.mp4"},
            // 未知 status：不进 done/failed，但路径仍进 by_path
            {"id": "v5", "status": "weird", "new_path": "C:\\V\\x.mp4"},
            // 后写覆盖：norm(b) 的 by_path 指向 v6
            {"id": "v6", "status": "ok", "new_path": "C:\\V\\B.mp4"},
        ]}))
        .unwrap();

        let (done, failed, by_path) = retry_stable(|| {
            pin_root(&_e);
            _build_history_path_index()
        });
        assert_eq!(
            done,
            HashSet::from([_norm("C:/V/b.mp4"), _norm("C:\\V\\c.mp4")])
        );
        assert_eq!(
            failed,
            HashSet::from([
                _norm("C:\\V\\d.mp4"),
                _norm("C:\\V\\d2.mp4"),
                _norm("C:\\V\\e.mp4"),
            ])
        );
        // by_path：任意 status 凡带路径均入（a/b/c/d/d2/e/x 共 7 键）；后写覆盖先写
        assert_eq!(by_path.len(), 7);
        let e6 = &by_path[&_norm("C:\\V\\b.mp4")];
        assert_eq!(e6["id"], json!("v6"));
        let e1 = &by_path[&_norm("C:/V/A.MP4")];
        assert_eq!(e1["id"], json!("v1"));
        let e5 = &by_path[&_norm("C:\\V\\x.mp4")];
        assert_eq!(e5["id"], json!("v5"));
        // processed_paths == done；done 大小写不敏感命中
        pin_root(&_e);
        assert_eq!(processed_paths(), done);
        assert!(_is_processed("c:/v/B.mp4", &done));
        assert!(!_is_processed("C:\\V\\d.mp4", &done));
    }

    // ═══ make_entry ═══

    #[test]
    fn make_entry_fields_key_order_and_extra_override() {
        let tree = tempfile::tempdir().unwrap();
        let fstr = touch(&tree.path().join("movie.mp4"), b"0123456789");

        let entry = make_entry(&fstr, (1700000000, 10), "pending", None);
        assert_eq!(
            keys(&entry),
            vec![
                "id",
                "path",
                "name",
                "dir",
                "size",
                "mtime",
                "duration",
                "resolution",
                "status",
            ]
        );
        assert_eq!(entry["id"], json!(stable_id(&fstr)));
        assert_eq!(entry["path"], json!(fstr));
        assert_eq!(entry["name"], json!("movie.mp4"));
        assert_eq!(entry["dir"], json!(path_str(tree.path())));
        assert_eq!(entry["size"], json!(10));
        assert_eq!(entry["mtime"], json!(1700000000));
        assert_eq!(entry["duration"], json!(0));
        assert_eq!(entry["resolution"], json!(""));
        assert_eq!(entry["status"], json!("pending"));

        // extra 覆盖既有键：id 被覆盖但键位保持在首位（dict.update 语义）
        let mut extra = Map::new();
        extra.insert("id".to_string(), json!("hist-x"));
        let entry2 = make_entry(&fstr, (0, 0), "processed", Some(&extra));
        assert_eq!(keys(&entry2)[0], "id");
        assert_eq!(entry2["id"], json!("hist-x"));
    }

    // ═══ collect_all ═══

    #[test]
    fn collect_all_merges_roots_and_adhoc() {
        let e = setup("collect_all");
        let a1 = touch(&e.tree.join("a1.mp4"), b"x");
        let _a2 = touch(&e.tree.join("sub").join("a2.mp4"), b"x");
        touch(&e.tree.join("_failed").join("f.mp4"), b"x"); // 收集器跳过 _failed
        let note = touch(&e.tree.join("note.txt"), b"x");
        let b1 = touch(&e.tree.join("tree_b").join("b1.mkv"), b"x");
        let loose = touch(&e.ws.join("loose.mp4"), b"x");

        pin_root(&e);
        save_manifest_checked(&json!({
            "roots": [
                json!(path_str(&e.tree)),                     // 目录根
                json!(b1),                                    // 文件根（os.path.exists 通过，收集去重）
                json!(path_str(&e.tree.join("no_such_dir"))), // 不存在 → 过滤
            ],
            "adhoc_files": [
                json!(a1),        // 与根扫描重复 → 去重
                json!(note),      // 存在但非视频 → 过滤
                json!(loose),     // 零散视频 → 追加
                json!(path_str(&e.tree.join("ghost.mp4"))), // 不存在 → isfile 过滤
            ],
        }));

        let videos = retry_stable(|| {
            pin_root(&e);
            collect_all()
        });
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

    // ═══ 排除目录 ═══

    #[test]
    fn scan_all_failed_bucket_from_excluded_dirs() {
        let e = setup("scan_excluded");
        let f1 = touch(&e.tree.join("_failed").join("f1.mp4"), b"x");
        touch(&e.tree.join("_failed").join("f2.txt"), b"x"); // 非视频跳过
        touch(&e.tree.join("_failed").join("sub").join("deeper.mp4"), b"x"); // 不深入
        let d1 = touch(&e.tree.join("_duplicates").join("d1.mkv"), b"x");
        touch(
            &e.tree.join("_duplicates").join("sub").join("deep.mp4"),
            b"x",
        ); // 不深入
        let sf1 = touch(&e.tree.join("sub").join("_failed").join("sf1.mp4"), b"x");
        touch(&e.tree.join("normal.mp4"), b"x"); // 不在排除目录 → 不收录

        pin_root(&e);
        save_manifest_checked(&json!({
            "roots": [json!(path_str(&e.tree))],
            "adhoc_files": [],
        }));

        let result = retry_stable(|| {
            pin_root(&e);
            scan_all()
        });
        // 失败在前（同状态内按目录名、文件名排序），重复在后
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

    // ═══ 弱索引封装分桶 ═══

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
        touch(&e.tree.join("g.mpg"), b"junk"); // 文件头不符：只进待处理
        touch(&e.tree.join("script.ts"), b"export const x = 1;"); // 非 MPEG-TS：不收集

        pin_root(&e);
        save_manifest_checked(&json!({
            "roots": [json!(path_str(&e.tree))],
            "adhoc_files": [],
        }));
        save_history(&json!({"entries": []})).unwrap();

        let result = retry_stable(|| {
            pin_root(&e);
            scan_all()
        });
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

    // ═══ prune_excluded_dirs ═══

    #[test]
    fn prune_excluded_dirs_removes_empty_and_keeps_with_video() {
        let e = setup("prune_excluded");
        // 只有非视频 → 整目录删除
        let empty_dup = e.tree.join("x").join("_duplicates");
        touch(&empty_dup.join("only.txt"), b"x");
        // 子目录里有视频 → 保留（os.walk 全子树判断）
        let failed_with_video = e.tree.join("y").join("_failed");
        touch(&failed_with_video.join("nested").join("v.mp4"), b"x");
        // 名字不在排除集 → 保留
        let other = e.tree.join("other");
        touch(&other.join("only.txt"), b"x");

        prune_excluded_dirs(&[
            path_str(&empty_dup),
            path_str(&failed_with_video),
            path_str(&other),
        ]);
        assert!(!empty_dup.exists(), "无视频的 _duplicates 应整目录删除");
        assert!(failed_with_video.exists(), "子树含视频的 _failed 应保留");
        assert!(other.exists(), "非排除目录名不 prune");
    }

    // ═══ probe 缓存 ═══

    #[test]
    fn probe_video_cache_hit_and_invalidation() {
        let e = setup("probe_cache");
        let v = e.tree.join("v.mp4");
        let vstr = touch(&v, b"hello"); // 5 字节（与响应 size 一致 → 可命中）
        set_mtime(&v, 1_700_000_000);

        let m = install_probe_mock(vec![
            Ok(Some(probe_json("12.5", "0.500000", "5"))),
            Ok(Some(probe_json("12.5", "0.500000", "5"))),
            Ok(Some(probe_json("12.5", "0.500000", "5"))),
        ]);

        // 首次：miss → 真探针
        pin_root(&e);
        let info = probe_video(&vstr);
        assert_eq!(m.call_count(), 1);
        // 返回形态：7 键 + Python 推导式键序
        assert_eq!(
            keys(&info),
            vec![
                "duration",
                "size",
                "resolution",
                "codec",
                "audio_codec",
                "has_audio",
            ]
        );
        assert_eq!(info["duration"], json!(12)); // int(float("12.5"))
        assert_eq!(info["size"], json!(5));
        assert_eq!(info["resolution"], json!("1920x1080"));
        assert_eq!(info["codec"], json!("h264"));
        assert_eq!(info["audio_codec"], json!("aac"));
        assert_eq!(info["has_audio"], json!(true));

        // 二次：缓存命中，不再跑 ffprobe
        pin_root(&e);
        let info2 = probe_video(&vstr);
        assert_eq!(m.call_count(), 1);
        assert_eq!(info2, info);

        // mtime 变化 → miss → 回填
        set_mtime(&v, 1_700_500_000);
        pin_root(&e);
        let _ = probe_video(&vstr);
        assert_eq!(m.call_count(), 2);
        pin_root(&e);
        assert_eq!(probe_video(&vstr)["duration"], json!(12)); // 回填后再命中
        assert_eq!(m.call_count(), 2);

        // size 变化（mtime 拨回原值隔离）→ miss
        fs::write(&v, b"0123456789").unwrap(); // 10 字节
        set_mtime(&v, 1_700_500_000);
        pin_root(&e);
        let _ = probe_video(&vstr);
        assert_eq!(m.call_count(), 3);
    }

    #[test]
    fn probe_cache_flush_reload_and_entry_shape() {
        let e = setup("probe_flush");
        let v = e.tree.join("v.mp4");
        let vstr = touch(&v, b"hello");
        set_mtime(&v, 1_700_000_000);

        let m = install_probe_mock(vec![Ok(Some(probe_json("12.5", "0.500000", "5")))]);
        pin_root(&e);
        let _ = probe_video(&vstr);
        assert_eq!(m.call_count(), 1);

        // flush 落盘：条目键序 = Python {"mtime","size",**info}（size 被内层覆盖）
        pin_root(&e);
        flush_probe_cache(true).unwrap();
        pin_root(&e);
        let cache_file = probe_cache_file();
        assert!(cache_file.exists());
        let key = _norm(&vstr);
        let disk = read_json(&cache_file, json!({}));
        let ent = &disk[&key];
        assert_eq!(
            keys(ent),
            vec![
                "mtime",
                "size",
                "duration",
                "resolution",
                "codec",
                "audio_codec",
                "has_audio",
            ]
        );
        assert_eq!(ent["mtime"], json!(1_700_000_000i64));
        assert_eq!(ent["size"], json!(5));
        assert_eq!(ent["duration"], json!(12));
        assert_eq!(ent["has_audio"], json!(true));

        // 模拟新进程：内存清空 → 从磁盘加载 → 命中且不再探针
        reset_state_for_tests();
        let m2 = install_probe_mock(vec![]); // 若误探针会吃到空输出（解析失败 → {}）
        pin_root(&e);
        let info = probe_video(&vstr);
        assert_eq!(m2.call_count(), 0, "应命中磁盘缓存而非真探针");
        assert_eq!(info["duration"], json!(12));

        // 磁盘加载后 mtime 失效仍然生效
        set_mtime(&v, 1_701_000_000);
        pin_root(&e);
        let info = probe_video(&vstr);
        assert_eq!(m2.call_count(), 1);
        assert_eq!(info, json!({}), "空输出解析失败 → 空结果");
    }

    /// probe 条目的 size 覆盖语义：`{"mtime", "size", **info}` 中内层
    /// ffprobe format.size 覆盖外层 stat 占位值（同名键、值域不同）。
    #[test]
    fn probe_entry_size_overwritten_by_ffprobe_size() {
        let e = setup("probe_size");
        let v = e.tree.join("b.mp4");
        let vstr = touch(&v, b"012345678"); // stat 9 字节
        set_mtime(&v, 1_700_123_456);

        let _m = install_probe_mock(vec![Ok(Some(probe_json("9.9", "0", "1000")))]);
        pin_root(&e);
        let _ = probe_video(&vstr);
        pin_root(&e);
        flush_probe_cache(true).unwrap();
        pin_root(&e);
        let key = _norm(&vstr);
        let disk = read_json(&probe_cache_file(), json!({}));
        let ent = &disk[&key];
        assert_eq!(ent["size"], json!(1000), "ffprobe size 覆盖 stat size（9）");
        assert_eq!(ent["mtime"], json!(1_700_123_456i64));
        assert_eq!(ent["duration"], json!(9)); // int(float("9.9"))
    }

    #[test]
    fn probe_cache_flush_debounce() {
        let e = setup("probe_debounce");
        let v1 = touch(&e.tree.join("a.mp4"), b"aaa");
        let v2 = touch(&e.tree.join("b.mp4"), b"bbb");
        set_mtime(Path::new(&v1), 1_700_000_000);
        set_mtime(Path::new(&v2), 1_700_000_001);
        let _m = install_probe_mock(vec![
            Ok(Some(probe_json("1.5", "0", "3"))),
            Ok(Some(probe_json("2.5", "0", "3"))),
        ]);
        // 首次 flush：last_flush=0 → 通过防抖 → 落盘
        pin_root(&e);
        let _ = probe_video(&v1);
        pin_root(&e);
        flush_probe_cache(false).unwrap();
        pin_root(&e);
        let cache_file = probe_cache_file(); // 路径捕获一次（本测试自己的 ws）
        let snap1 = read_json(&cache_file, json!({}));
        assert!(snap1.as_object().unwrap().contains_key(&_norm(&v1)));

        // 再探 b.mp4（dirty）→ 把 last_flush 拨到当前 → 非强制 flush 被防抖跳过
        pin_root(&e);
        let _ = probe_video(&v2);
        probe_lock().last_flush = epoch_secs_f64();
        pin_root(&e);
        flush_probe_cache(false).unwrap();
        let snap2 = read_json(&cache_file, json!({}));
        assert_eq!(snap1, snap2, "防抖窗口内不应落盘");
        assert!(!snap2.as_object().unwrap().contains_key(&_norm(&v2)));

        // 强制 flush → 立即落盘
        pin_root(&e);
        flush_probe_cache(true).unwrap();
        let snap3 = read_json(&cache_file, json!({}));
        assert!(snap3.as_object().unwrap().contains_key(&_norm(&v2)));
    }

    #[test]
    fn probe_cache_prune_and_clear() {
        let e = setup("probe_prune");
        let v1 = touch(&e.tree.join("a.mp4"), b"aaa");
        let v2 = touch(&e.tree.join("b.mp4"), b"bbb");
        set_mtime(Path::new(&v1), 1_700_000_000);
        set_mtime(Path::new(&v2), 1_700_000_001);
        let m = install_probe_mock(vec![
            Ok(Some(probe_json("1.5", "0", "3"))),
            Ok(Some(probe_json("2.5", "0", "3"))),
        ]);
        pin_root(&e);
        let cache_file = probe_cache_file(); // 路径捕获一次（本测试自己的 ws）
        pin_root(&e);
        let _ = probe_video(&v1);
        pin_root(&e);
        let _ = probe_video(&v2);
        pin_root(&e);
        flush_probe_cache(true).unwrap();
        assert_eq!(m.call_count(), 2);

        // prune 保留 v2 → v1 被剔除并强制落盘
        pin_root(&e);
        prune_probe_cache(std::slice::from_ref(&v2)).unwrap();
        let disk = read_json(&cache_file, json!({}));
        assert!(!disk.as_object().unwrap().contains_key(&_norm(&v1)));
        assert!(disk.as_object().unwrap().contains_key(&_norm(&v2)));

        // 未加载（新进程态）→ prune 空转：不读不写
        reset_state_for_tests();
        let text_before = fs::read_to_string(&cache_file).unwrap();
        pin_root(&e);
        prune_probe_cache(&[]).unwrap();
        assert_eq!(
            fs::read_to_string(&cache_file).unwrap(),
            text_before,
            "未加载时 prune 不落盘"
        );

        // clear：内存与磁盘一并清空（先重装 mock 重新探针）
        let _m2 = install_probe_mock(vec![Ok(Some(probe_json("1.5", "0", "3")))]);
        pin_root(&e);
        let _ = probe_video(&v1);
        pin_root(&e);
        clear_probe_cache();
        assert!(!cache_file.exists(), "clear 后磁盘文件应删除");
        let st = probe_lock();
        assert!(st.mem.is_empty());
        assert!(!st.dirty);
    }

    #[test]
    fn probe_video_invalid_json_not_cached() {
        let e = setup("probe_badjson");
        let vstr = touch(&e.tree.join("v.mp4"), b"x");
        let _m = install_probe_mock(vec![Ok(Some(b"{not json".to_vec()))]);
        pin_root(&e);
        let info = probe_video(&vstr);
        assert_eq!(info, json!({}));
        // 失败结果不入缓存：dirty 恒 false → flush 不写盘
        pin_root(&e);
        flush_probe_cache(true).unwrap();
        assert!(!probe_cache_file().exists());
    }

    #[test]
    fn probe_video_timeout_not_cached() {
        let e = setup("probe_timeout");
        let vstr = touch(&e.tree.join("v.mp4"), b"x");
        let _m = install_probe_mock(vec![Ok(None)]); // Python TimeoutExpired 对位
        pin_root(&e);
        let info = probe_video(&vstr);
        assert_eq!(info, json!({}));
        pin_root(&e);
        flush_probe_cache(true).unwrap();
        assert!(!probe_cache_file().exists());
    }

    #[test]
    fn probe_video_nonzero_exit_not_cached() {
        let e = setup("probe_nonzero");
        let vstr = touch(&e.tree.join("v.mp4"), b"x");
        set_probe_runner_for_tests(Some(Arc::new(NonZeroRunner)));
        pin_root(&e);
        let info = probe_video(&vstr);
        set_probe_runner_for_tests(None);
        assert_eq!(info, json!({}));
        pin_root(&e);
        flush_probe_cache(true).unwrap();
        assert!(!probe_cache_file().exists());
    }

    #[test]
    fn probe_video_empty_json_not_cached() {
        let e = setup("probe_emptyjson");
        let vstr = touch(&e.tree.join("v.mp4"), b"x");
        let _m = install_probe_mock(vec![Ok(Some(b"{}".to_vec()))]);
        pin_root(&e);
        let info = probe_video(&vstr);
        assert_eq!(info, json!({}));
        pin_root(&e);
        flush_probe_cache(true).unwrap();
        assert!(!probe_cache_file().exists());
    }

    /// 无音频流：audio_codec ""、has_audio false。
    #[test]
    fn probe_video_no_audio_stream() {
        let e = setup("probe_noaudio");
        let v = e.tree.join("v.mp4");
        let vstr = touch(&v, b"xxxxx"); // 5 字节
        set_mtime(&v, 1_700_000_000);
        let m = install_probe_mock(vec![Ok(Some(FFPROBE_NO_AUDIO.to_vec()))]);
        pin_root(&e);
        let info = probe_video(&vstr);
        assert_eq!(m.call_count(), 1);
        assert_eq!(info["duration"], json!(3));
        assert_eq!(info["size"], json!(77));
        assert_eq!(info["resolution"], json!("640x360"));
        assert_eq!(info["codec"], json!("h264"));
        assert_eq!(info["audio_codec"], json!(""));
        assert_eq!(info["has_audio"], json!(false));
    }

    // ═══ ffprobe/ffmpeg argv 锁定（mock runner，不依赖真 ffmpeg）═══

    #[test]
    fn ffprobe_argv_locked() {
        let e = setup("argv_ffprobe");
        let v = e.tree.join("v.mp4");
        let vstr = touch(&v, b"hello");
        set_mtime(&v, 1_700_000_000);

        // ffprobe 路径经 app_root 便携布局钉定
        pin_app_root(&e);
        let expected_probe = path_str(&e.ws.join("ffmpeg").join("ffprobe.exe"));
        // 抗干扰重试：llama_integration 等测试并发翻转 app 根，库内 ffprobe_exe()
        // 可能在解析瞬间拿到 ""——先预热+校验解析缓存，再跑探针并校验 argv[0]
        let mut info = Value::Null;
        let mut calls = Vec::new();
        for _ in 0..200 {
            pin_root(&e);
            pin_app_root(&e);
            // 每轮冷启动：清探针缓存等进程态，保证探针恒 miss（calls 恒 2 条）
            reset_state_for_tests();
            if ffprobe_exe() != expected_probe {
                continue; // 解析被翻转：下一轮 pin 会纠正回来
            }
            let m = install_probe_mock(vec![Ok(Some(probe_json("12.5", "0.500000", "5")))]);
            info = probe_video(&vstr);
            calls = m.calls();
            if calls.len() == 1 && calls[0][0] == expected_probe {
                break;
            }
        }
        assert_eq!(calls.len(), 1);
        assert_eq!(info["duration"], json!(12));
        assert_eq!(
            calls[0],
            vec![
                expected_probe,
                "-v".to_string(),
                "quiet".to_string(),
                "-print_format".to_string(),
                "json".to_string(),
                "-show_format".to_string(),
                "-show_streams".to_string(),
                vstr,
            ]
        );
    }

    #[test]
    fn poster_argv_and_jpeg_return() {
        let e = setup("argv_poster");
        let v = e.tree.join("v.mp4");
        let vstr = touch(&v, b"hello");
        set_mtime(&v, 1_700_000_000);
        // duration=25 → attempts ["2","1","0"]；首个点位成功
        let expected_ffmpeg = vec![
            path_str(&e.ws.join("ffmpeg").join("ffmpeg.exe")),
            "-y".to_string(),
            "-nostats".to_string(),
            "-ss".to_string(),
            "2.000000".to_string(),
            "-i".to_string(),
            vstr.clone(),
            "-vframes".to_string(),
            "1".to_string(),
            "-q:v".to_string(),
            "2".to_string(),
            // 海报帧无 -vf
            "-f".to_string(),
            "image2pipe".to_string(),
            "-vcodec".to_string(),
            "mjpeg".to_string(),
            "-".to_string(),
        ];
        // 抗干扰重试：同 ffprobe_argv_locked（app 根瞬态翻转 → ffmpeg_exe() 为 ""）
        let mut out: Option<Vec<u8>> = None;
        let mut calls = Vec::new();
        for _ in 0..200 {
            pin_root(&e);
            pin_app_root(&e);
            // 每轮冷启动：清探针缓存，保证探针恒 miss（calls 恒 2 条）
            reset_state_for_tests();
            if ffmpeg_exe() != expected_ffmpeg[0] {
                continue;
            }
            let m = install_mock(
                vec![Ok(Some(probe_json("25", "0.000000", "5")))],
                vec![Ok(Some(JPEG.to_vec()))],
            );
            out = generate_poster(&vstr, "vid_p");
            calls = m.calls();
            if out.is_some() && calls.len() == 2 && calls[1] == expected_ffmpeg {
                break;
            }
        }
        assert_eq!(out.unwrap(), JPEG);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1], expected_ffmpeg);
    }

    #[test]
    fn thumbnail_argv_with_vf_and_disk_cache() {
        let e = setup("argv_thumb");
        let v = e.tree.join("v.mp4");
        let vstr = touch(&v, b"hello");
        set_mtime(&v, 1_700_000_000);
        // history thumb_time=00:00:07 优先 → 首个 ss = 7
        pin_root(&e);
        save_history(&json!({"entries": [
            {"id": "vid_t", "thumb_time": "00:00:07"},
        ]}))
        .unwrap();
        let expected_ffmpeg = vec![
            path_str(&e.ws.join("ffmpeg").join("ffmpeg.exe")),
            "-y".to_string(),
            "-nostats".to_string(),
            "-ss".to_string(),
            "7.000000".to_string(),
            "-i".to_string(),
            vstr.clone(),
            "-vframes".to_string(),
            "1".to_string(),
            "-q:v".to_string(),
            "5".to_string(),
            "-vf".to_string(),
            format!("scale={THUMB_MAX_SIDE}:-1"),
            "-f".to_string(),
            "image2pipe".to_string(),
            "-vcodec".to_string(),
            "mjpeg".to_string(),
            "-".to_string(),
        ];
        // 抗干扰重试：同 ffprobe_argv_locked（app 根瞬态翻转 → ffmpeg_exe() 为 ""）
        let mut url: Option<String> = None;
        let mut calls = Vec::new();
        for _ in 0..200 {
            pin_root(&e);
            pin_app_root(&e);
            // 每轮冷启动：清探针缓存/LRU + 删磁盘缩略图缓存，保证走满三级缓存
            reset_state_for_tests();
            let _ = fs::remove_file(thumb_path("vid_t"));
            if ffmpeg_exe() != expected_ffmpeg[0] || ffprobe_exe().is_empty() {
                continue;
            }
            let m = install_mock(
                vec![Ok(Some(probe_json("25", "1.500000", "5")))],
                vec![Ok(Some(JPEG.to_vec()))],
            );
            url = generate_thumbnail(&vstr, "vid_t");
            calls = m.calls();
            if url.is_some() && calls.len() == 2 && calls[1] == expected_ffmpeg {
                break;
            }
        }
        let url = url.unwrap();
        assert_eq!(url, format!("data:image/jpeg;base64,{}", b64_encode(JPEG)));
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1], expected_ffmpeg);

        // 磁盘缓存原子写入（JPEG 魔数）
        pin_root(&e);
        let cache = thumb_path("vid_t");
        let cached = fs::read(&cache).unwrap();
        assert!(cached.starts_with(&[0xff, 0xd8]));

        // 二次调用：LRU 命中（第 1 级），不再有子进程
        pin_root(&e);
        pin_app_root(&e);
        let m2 = install_probe_mock(vec![]); // 若误探针/抽帧会吃到空回复而被察觉
        let url2 = generate_thumbnail(&vstr, "vid_t").unwrap();
        assert_eq!(url2, url);
        assert_eq!(m2.call_count(), 0);

        // invalidate：LRU 与磁盘一并清除
        pin_root(&e);
        invalidate_thumbnail("vid_t");
        assert!(!cache.exists());
        assert_eq!(thumb_lru_get("vid_t"), None);
    }

    /// 超时（Python TimeoutExpired）中断整条尝试链：首个点位超时后不再尝试后续点位。
    #[test]
    fn timeout_aborts_attempt_chain() {
        let e = setup("timeout_chain");
        let vstr = touch(&e.tree.join("v.mp4"), b"hello");
        set_mtime(Path::new(&vstr), 1_700_000_000);
        let m = install_mock(
            vec![Ok(Some(probe_json("25", "0.000000", "5")))], // duration=25 → 3 个点位
            vec![Ok(None)],                                    // 首个 ffmpeg 点位超时
        );
        pin_root(&e);
        pin_app_root(&e);
        assert_eq!(generate_poster(&vstr, "vid_x"), None);
        assert_eq!(m.call_count(), 2, "超时后剩余点位不应再尝试");
    }

    /// spawn 失败（Python FileNotFoundError）：探针失败不致命中缓存，
    /// 抽帧回退默认点位链（duration 0 → ["0"]）。
    #[test]
    fn spawn_failure_falls_back_to_next_attempt() {
        let e = setup("spawn_fail");
        let vstr = touch(&e.tree.join("v.mp4"), b"hello");
        set_mtime(Path::new(&vstr), 1_700_000_000);
        let m = install_mock(
            vec![Err("FileNotFoundError".to_string())], // ffprobe spawn 失败
            vec![Ok(Some(JPEG.to_vec()))],              // ffmpeg 首个点位成功
        );
        pin_root(&e);
        pin_app_root(&e);
        let out = generate_poster(&vstr, "vid_y").unwrap();
        assert_eq!(out, JPEG);
        let calls = m.calls();
        assert_eq!(calls.len(), 2);
        pin_app_root(&e);
        assert_eq!(calls[0][0], ffprobe_exe());
        pin_app_root(&e);
        assert_eq!(calls[1][0], ffmpeg_exe());
        // duration 探针失败 → 0 → attempts ["0"] → ss "0.000000"
        assert_eq!(calls[1][4], "0.000000");
        assert_eq!(calls[1][9], "-q:v");
        assert_eq!(calls[1][10], "2");
    }

    // ═══ thumb_time 解析 ═══

    #[test]
    fn history_thumb_seconds_parsing() {
        let _e = setup("thumb_time");
        pin_root(&_e);
        save_history(&json!({"entries": [
            {"id": "t1", "thumb_time": "00:01:05"},
            {"id": "t2", "thumb_time": "1:23:45"},
            {"id": "t3", "thumb_time": "123:45:67"},
            {"id": "t4", "thumb_time": "  0:00:10  "}, // strip 生效
            {"id": "t5", "thumb_time": "1:2:3"},        // 分/秒非两位 → 拒绝
            {"id": "t6", "thumb_time": "aa:bb:cc"},     // 非数字 → 拒绝
            {"id": "t7", "thumb_time": "0:00:001"},     // 秒 3 位 → 拒绝
            {"id": "t8", "thumb_time": "0:00:10extra"}, // fullmatch 尾部多余 → 拒绝
            {"id": "t9", "thumb_time": ""},             // 空串 → 拒绝
            {"id": "t10", "thumb_time": 65},            // 非字符串 → 拒绝
            {"id": "t11", "thumb_time": null},          // 显式 null → 拒绝
            {"id": "t12"},                              // 缺失 → 拒绝
        ]}))
        .unwrap();
        // 根相对读取（history 缓存按 mtime 失效）：每次调用前重新钉住
        let secs = |id: &str| {
            pin_root(&_e);
            _history_thumb_seconds(id)
        };
        assert_eq!(secs("t1"), Some(65.0));
        assert_eq!(secs("t2"), Some(5025.0));
        assert_eq!(secs("t3"), Some(445567.0));
        assert_eq!(secs("t4"), Some(10.0));
        for id in ["t5", "t6", "t7", "t8", "t9", "t10", "t11", "t12"] {
            assert_eq!(secs(id), None, "case {id} 应拒绝");
        }
        // history 无此 id → None
        assert_eq!(secs("ghost"), None);
    }

    // ═══ scan_all 全链路 ═══

    #[test]
    fn scan_all_full_chain() {
        let e = setup("scan_all");
        // 文件树：v_done（已处理）/ v_loose（根内零散）/ v_pend（待处理）/
        // _failed/v_fail（失败，同时以 adhoc 引用 → failed_norm 去重锁定）/
        // _duplicates/v_dup（重复）/ ws/loose.mp4（真零散 adhoc）
        let done_p = touch(&e.tree.join("v_done.mp4"), b"x");
        let loose_in_tree = touch(&e.tree.join("v_loose.mp4"), b"x");
        let pend_p = touch(&e.tree.join("v_pend.mp4"), b"x");
        let fail_p = touch(&e.tree.join("_failed").join("v_fail.mp4"), b"x");
        let dup_p = touch(&e.tree.join("_duplicates").join("v_dup.mkv"), b"x");
        let loose_p = touch(&e.ws.join("loose.mp4"), b"x");

        pin_root(&e);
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
        pin_root(&e);
        save_manifest_checked(&json!({
            "roots": [json!(path_str(&e.tree))],
            "adhoc_files": [
                json!(fail_p), // adhoc 指向 _failed 内文件：主循环 failed 分支收录，
                               // 排除目录的同路径条目被 failed_norm 去重
                json!(loose_p),
            ],
        }));

        let result = retry_stable(|| {
            pin_root(&e);
            scan_all()
        });
        assert_eq!(
            keys(&result),
            vec![
                "pending",
                "stream",
                "processed",
                "failed",
                "roots",
                "adhoc_files",
                "adhoc_count"
            ]
        );

        // roots/adhoc 原样透出（manifest 字符串，不归一）
        assert_eq!(result["roots"], json!([path_str(&e.tree)]));
        assert_eq!(result["adhoc_count"], json!(2));

        // processed：hist 字段回填 + info 元数据覆盖（codec 为新键追加在尾）
        let proc_list = result["processed"].as_array().unwrap();
        assert_eq!(proc_list.len(), 1);
        let pe = &proc_list[0];
        assert_eq!(
            keys(pe),
            vec![
                "id",
                "path",
                "name",
                "dir",
                "size",
                "mtime",
                "duration",
                "resolution",
                "status",
                "title",
                "plot",
                "tags",
                "original_name",
                "processed_at",
                "codec",
            ]
        );
        assert_eq!(pe["id"], json!("hist1"));
        assert_eq!(pe["path"], json!(path_str(&e.tree.join("v_done.mp4"))));
        assert_eq!(pe["status"], json!("processed"));
        assert_eq!(pe["title"], json!("T1"));
        assert_eq!(pe["plot"], json!("P1"));
        assert_eq!(pe["tags"], json!(["a", "b"]));
        assert_eq!(pe["original_name"], json!("v_done"));
        assert_eq!(pe["processed_at"], json!(1700000000));
        assert_eq!(pe["duration"], json!(33)); // hist info 覆盖（探针缺省 0）
        assert_eq!(pe["resolution"], json!("640x360"));
        assert_eq!(pe["size"], json!(999)); // hist info 覆盖（stat 兜底为 1 字节）
        assert_eq!(pe["codec"], json!("h265"));

        // pending：树内非失败文件 + 真零散（顺序 = 根扫描排序 + adhoc 追加）
        let pend_list = result["pending"].as_array().unwrap();
        let pend_names: Vec<&str> = pend_list
            .iter()
            .map(|x| x["name"].as_str().unwrap())
            .collect();
        assert_eq!(pend_names, vec!["v_loose.mp4", "v_pend.mp4", "loose.mp4"]);
        for p in pend_list {
            assert_eq!(p["status"], json!("pending"));
            assert_eq!(
                keys(p),
                vec![
                    "id",
                    "path",
                    "name",
                    "dir",
                    "size",
                    "mtime",
                    "duration",
                    "resolution",
                    "status",
                ]
            );
            assert!(p["mtime"].as_i64().unwrap() > 0);
            assert_eq!(p["size"], json!(1)); // 文件大小取自目录列表（adhoc 单独 stat）
        }
        assert_eq!(pend_list[0]["path"], json!(loose_in_tree));
        assert_eq!(pend_list[1]["path"], json!(pend_p));
        assert_eq!(pend_list[2]["path"], json!(loose_p));

        // failed：主循环失败（adhoc 命中 error 历史）在前 + 排除目录追加在后；
        // _failed 内的 v_fail 只出现一次（failed_norm 去重）
        let fail_list = result["failed"].as_array().unwrap();
        assert_eq!(fail_list.len(), 2);
        assert_eq!(fail_list[0]["path"], json!(fail_p));
        assert_eq!(fail_list[0]["status"], json!("failed"));
        assert_eq!(fail_list[1]["path"], json!(dup_p));
        assert_eq!(fail_list[1]["status"], json!("duplicate"));
        for f in fail_list {
            // 失败条目无 hist 字段
            assert_eq!(
                keys(f),
                vec![
                    "id",
                    "path",
                    "name",
                    "dir",
                    "size",
                    "mtime",
                    "duration",
                    "resolution",
                    "status",
                ]
            );
        }
    }
}
