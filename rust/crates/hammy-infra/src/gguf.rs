//! GGUF 字节流解析与 llama 模型扫描缓存（Python gui_app/llama_cpp.py 的 GGUF/扫描部分对位）。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

use regex::Regex;
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

// ═══ GGUF 头部 KV 解析 ═══════════════════════════════════════════

/// GGUF 值模型（Python dict 值只能是 int/float/bool/str/list）。
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    /// int 类型族（u64 高位回绕与 Python 任意精度有微差，实际模型头不会出现）
    Int(i64),
    /// f32/f64（f32 展宽 f64，对位 `struct.unpack("<f")`）
    Float(f64),
    /// bool（GGUF t=7，非零字节即 True）
    Bool(bool),
    /// string（t=8，`errors="replace"` 对位 `from_utf8_lossy`）
    Str(String),
    /// array（t=9，支持全部标量元素类型）
    Array(Vec<GgufValue>),
}

/// GGUF 头部读取上限（Python `max_bytes: int = 16 << 20`）。
const MAX_HEAD_BYTES: usize = 16 << 20;

/// Python 对位 `_read_gguf_meta`（非法头 → 空 map；截断容忍返回已解析部分）。
pub fn read_gguf_meta(path: &Path) -> BTreeMap<String, GgufValue> {
    let head = match read_head(path, MAX_HEAD_BYTES) {
        Some(h) => h,
        None => return BTreeMap::new(), // OSError → {}
    };
    if head.len() < 28 || &head[..4] != b"GGUF" {
        return BTreeMap::new();
    }
    // GGUF 规范为小端；版本号 1/2/3 之外的文件按无效处理
    let ver = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
    if !matches!(ver, 1..=3) {
        return BTreeMap::new();
    }
    let mut out = BTreeMap::new();
    let mut c = Cursor {
        data: &head,
        pos: 8,
    };
    // v1 计数按 64 位读（与 Python 同缺陷保持一致，勿"修复"）
    if c.rd_u64().is_none() {
        return out;
    }
    let Some(kv_count) = c.rd_u64() else {
        return out;
    };
    for _ in 0..kv_count {
        // 顺序读完全部 KV（键数有限，均在头部；不读张量区）
        let Some(n) = c.rd_u64() else {
            return out;
        };
        let key = String::from_utf8_lossy(c.take_clamped(n as usize)).into_owned();
        let Some(t) = c.rd_u32() else {
            return out;
        };
        match parse_kv_value(&mut c, t) {
            Ok(v) => {
                out.insert(key, v);
            }
            Err(KvFail::UnknownType) => break, // 未知类型：放弃继续解析
            Err(KvFail::Truncated) => return out,
        }
    }
    out
}

fn read_head(path: &Path, max_bytes: usize) -> Option<Vec<u8>> {
    // Python: open(path, "rb").read(max_bytes)；OSError → None
    let mut limited = File::open(path).ok()?.take(max_bytes as u64);
    let mut buf = Vec::new();
    limited.read_to_end(&mut buf).ok()?;
    Some(buf)
}

/// 顺序游标（`exact` 对位 `struct.unpack_from` 越界报错；`take_clamped` 对位切片截短）。
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take_clamped(&mut self, n: usize) -> &'a [u8] {
        let start = self.pos.min(self.data.len());
        let end = start.saturating_add(n).min(self.data.len());
        self.pos = start.saturating_add(n);
        &self.data[start..end]
    }

    fn exact(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let s = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(s)
    }

    fn rd_u8(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn rd_i8(&mut self) -> Option<i8> {
        Some(self.rd_u8()? as i8)
    }

    fn rd_u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.exact(2)?.try_into().ok()?))
    }

    fn rd_i16(&mut self) -> Option<i16> {
        Some(i16::from_le_bytes(self.exact(2)?.try_into().ok()?))
    }

    fn rd_u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.exact(4)?.try_into().ok()?))
    }

    fn rd_i32(&mut self) -> Option<i32> {
        Some(i32::from_le_bytes(self.exact(4)?.try_into().ok()?))
    }

    fn rd_u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.exact(8)?.try_into().ok()?))
    }

    fn rd_i64(&mut self) -> Option<i64> {
        Some(i64::from_le_bytes(self.exact(8)?.try_into().ok()?))
    }

    fn rd_f32(&mut self) -> Option<f32> {
        Some(f32::from_le_bytes(self.exact(4)?.try_into().ok()?))
    }

    fn rd_f64(&mut self) -> Option<f64> {
        Some(f64::from_le_bytes(self.exact(8)?.try_into().ok()?))
    }
}

/// KV 解析失败方式（Python break 与异常是两条不同路径，显式区分）。
enum KvFail {
    UnknownType,
    Truncated,
}

/// Python 对位 `_GGUF_INT_TYPES` 映射。
fn parse_int(c: &mut Cursor, t: u32) -> Option<GgufValue> {
    let v = match t {
        0 => i64::from(c.rd_u8()?),
        1 => i64::from(c.rd_i8()?),
        2 => i64::from(c.rd_u16()?),
        3 => i64::from(c.rd_i16()?),
        4 => i64::from(c.rd_u32()?),
        5 => i64::from(c.rd_i32()?),
        // u64 高位回绕（Python 任意精度微差，实际不出现）
        10 => c.rd_u64()? as i64,
        11 => c.rd_i64()?,
        _ => return None,
    };
    Some(GgufValue::Int(v))
}

fn parse_kv_value(c: &mut Cursor, t: u32) -> Result<GgufValue, KvFail> {
    match t {
        0 | 1 | 2 | 3 | 4 | 5 | 10 | 11 => parse_int(c, t).ok_or(KvFail::Truncated),
        6 => Ok(GgufValue::Float(f64::from(
            c.rd_f32().ok_or(KvFail::Truncated)?,
        ))),
        7 => Ok(GgufValue::Bool(
            // Python: bool(head[pos])——非零字节即 True
            c.rd_u8().ok_or(KvFail::Truncated)? != 0,
        )),
        8 => {
            // Python: head[pos:pos+n] 越界只截短不报错（decode errors="replace"）
            let n = c.rd_u64().ok_or(KvFail::Truncated)? as usize;
            Ok(GgufValue::Str(
                String::from_utf8_lossy(c.take_clamped(n)).into_owned(),
            ))
        }
        9 => parse_array(c),
        12 => Ok(GgufValue::Float(c.rd_f64().ok_or(KvFail::Truncated)?)),
        _ => Err(KvFail::UnknownType),
    }
}

fn parse_array(c: &mut Cursor) -> Result<GgufValue, KvFail> {
    let at = c.rd_u32().ok_or(KvFail::Truncated)?;
    let cnt = c.rd_u64().ok_or(KvFail::Truncated)?;
    let mut arr = Vec::new();
    for _ in 0..cnt {
        match parse_kv_value(c, at) {
            Ok(v) => arr.push(v),
            Err(KvFail::Truncated) => return Err(KvFail::Truncated),
            Err(KvFail::UnknownType) => break,
        }
    }
    Ok(GgufValue::Array(arr))
}

// ═══ 模型信息提取 ═══════════════════════════════════════════════

/// Python `_extract_model_info` 返回 dict 对位（字段序 = Python 构造序）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ModelInfo {
    pub ctx: i64,
    pub layers: i64,
    pub experts: i64,
    pub nextn: i64,
    pub moe: bool,
}

/// Python 对位 `_extract_model_info`（键名带架构前缀，读不到返回 0）。
pub fn extract_model_info(meta: &BTreeMap<String, GgufValue>) -> ModelInfo {
    let arch_raw = meta.get("general.architecture");
    // isinstance(arch, list) → arch[0] if arch else ""
    let arch_val: Option<&GgufValue> = match arch_raw {
        Some(GgufValue::Array(items)) => items.first(),
        other => other,
    };
    // prefix = (str(arch) + ".") if arch else ""
    let prefix = match arch_val {
        Some(v) if py_truthy(v) => format!("{}.", py_str(v)),
        _ => String::new(),
    };
    let ctx = g(
        meta,
        &[&format!("{prefix}context_length"), "llama.context_length"],
    );
    let layers = g(
        meta,
        &[&format!("{prefix}block_count"), "llama.block_count"],
    );
    let experts = g(
        meta,
        &[&format!("{prefix}expert_count"), "llama.expert_count"],
    );
    let nextn = g(
        meta,
        &[
            &format!("{prefix}nextn_predict_layers"),
            "llama.nextn_predict_layers",
        ],
    );
    ModelInfo {
        ctx,
        layers,
        experts,
        nextn,
        moe: experts > 1, // MoE 判定标准为专家数 > 1
    }
}

/// Python `g()` 对位：首个命中键定结果；值为数组跳过；int() 失败立即 0。
fn g(meta: &BTreeMap<String, GgufValue>, keys: &[&str]) -> i64 {
    for k in keys {
        match meta.get(*k) {
            None => continue,
            Some(GgufValue::Array(_)) => continue, // 异常文件：值为数组时跳过该键
            Some(v) => return py_int_or_0(v),
        }
    }
    0
}

/// Python `int(v)`（异常 → 0）对位：float 向零截断、字符串 trim 解析无 float 回落。
fn py_int_or_0(v: &GgufValue) -> i64 {
    match v {
        GgufValue::Int(i) => *i,
        GgufValue::Float(f) => {
            if f.is_nan() || f.is_infinite() {
                0
            } else {
                f.trunc() as i64
            }
        }
        GgufValue::Bool(b) => i64::from(*b),
        GgufValue::Str(s) => s.trim().parse::<i64>().unwrap_or(0),
        GgufValue::Array(_) => 0, // 不可达：g() 对数组走 continue
    }
}

/// Python 真值（`if arch`）。
fn py_truthy(v: &GgufValue) -> bool {
    match v {
        GgufValue::Int(i) => *i != 0,
        GgufValue::Float(f) => *f != 0.0,
        GgufValue::Bool(b) => *b,
        GgufValue::Str(s) => !s.is_empty(),
        GgufValue::Array(items) => !items.is_empty(),
    }
}

/// Python `str(v)` 对位（微差：float 指数写法）。
fn py_str(v: &GgufValue) -> String {
    match v {
        GgufValue::Int(i) => i.to_string(),
        GgufValue::Float(f) => format!("{f}"),
        GgufValue::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        GgufValue::Str(s) => s.clone(),
        GgufValue::Array(items) => {
            // Python str(list)：元素按 repr 渲染（字符串带引号）
            let parts: Vec<String> = items
                .iter()
                .map(|it| match it {
                    GgufValue::Str(s) => py_repr_str(s),
                    other => py_str(other), // repr(int/float/bool) == str(...)
                })
                .collect();
            format!("[{}]", parts.join(", "))
        }
    }
}

// ═══ 名字判定 / mmproj ══════════════════════════════════════════

/// Python 对位 `_is_mmproj_name`：`"mmproj" in name.lower()`。
pub fn is_mmproj_name(name: &str) -> bool {
    name.to_lowercase().contains("mmproj")
}

/// Python 对位 `_is_mtp_name`：mtp 开头的 gguf 是投机解码草稿模型。
pub fn is_mtp_name(name: &str) -> bool {
    name.to_lowercase().starts_with("mtp")
}

static RE_SHARD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(.+)-(\d+)-of-\d+\.gguf$").expect("static regex"));

/// 分片文件名 → (模型前缀, 分片序号)；非分片返回 None。
fn shard_info(name: &str) -> Option<(&str, u64)> {
    RE_SHARD.captures(name).map(|m| {
        // 巨大数字串解析失败按非首片处理
        let idx = m
            .get(2)
            .map(|x| x.as_str().parse::<u64>().unwrap_or(u64::MAX))
            .unwrap_or(u64::MAX);
        (m.get(1).map(|x| x.as_str()).unwrap_or(""), idx)
    })
}

/// Python 对位 `_is_first_shard`（仅第 1 片含元数据，扫描跳过其余片）。
pub fn is_first_shard(name: &str) -> bool {
    shard_info(name).map_or(true, |(_, idx)| idx == 1)
}

/// Python 对位 `_path_in_dir`（分隔符双向归一，杜绝前缀误判）。
pub fn path_in_dir(p: &str, d: &str) -> bool {
    if d.is_empty() {
        return false;
    }
    let p = p.replace('\\', "/");
    let d = d.replace('\\', "/");
    let d = d.trim_end_matches('/');
    p == d || p.starts_with(&format!("{d}/"))
}

/// Python 对位 `scan_mmprojs`：模型目录（含子目录）及上一级目录的 mmproj 投影文件。
pub fn scan_mmprojs(model_path: &Path) -> Vec<String> {
    // Python: d = Path(model_path).parent（裸文件名 → "." → 当前目录）
    let d = match model_path.parent() {
        Some(p) if p.as_os_str().is_empty() => Path::new("."),
        Some(p) => p,
        None => return Vec::new(),
    };
    if !d.is_dir() {
        return Vec::new();
    }
    let base_key = normalize_dir_key(d);
    let base = PathBuf::from(&base_key);
    let mut out: HashSet<String> = HashSet::new();
    for entry in WalkDir::new(&base).min_depth(1) {
        let Ok(e) = entry else { continue };
        let name = e.file_name().to_string_lossy();
        if !is_gguf_name(&name) || !is_mmproj_name(&name) {
            continue;
        }
        out.insert(join_dir_key(&base_key, &rel_path_str(&base, e.path())));
    }
    // Python: d.parent.glob("*.gguf")，仅上一级目录的直属文件
    if let Some(parent) = d.parent().filter(|p| !p.as_os_str().is_empty()) {
        if let Ok(rd) = fs::read_dir(parent) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if is_gguf_name(&name) && is_mmproj_name(&name) && e.path().is_file() {
                    out.insert(normalize_dir_key(&e.path()));
                }
            }
        }
    }
    let mut out: Vec<String> = out.into_iter().collect();
    out.sort();
    out
}

static RE_TOKEN_SPLIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[^a-zA-Z0-9]+").expect("static regex"));

/// Python 对位 `_find_draft_model`：模型目录子树或上一级目录内 mtp 开头的 .gguf，取体积最小。
pub fn find_draft_model(model_path: &Path) -> Option<PathBuf> {
    let dir = match model_path.parent() {
        Some(p) if p.as_os_str().is_empty() => PathBuf::from("."),
        Some(p) => p.to_path_buf(),
        None => return None,
    };
    let mut candidates: Vec<(u64, String, PathBuf)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut add = |p: PathBuf| {
        let key = p.to_string_lossy().to_string();
        if !seen.insert(key.clone()) {
            return;
        }
        if let Ok(st) = p.metadata() {
            candidates.push((st.len(), key, p));
        }
    };
    let is_mtp_file = |p: &Path| {
        p.is_file()
            && p.extension()
                .map(|x| x.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false)
            && p.file_name()
                .map(|n| n.to_string_lossy().to_lowercase().starts_with("mtp"))
                .unwrap_or(false)
    };
    let mut stack = vec![dir.clone()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if is_mtp_file(&p) {
                add(p);
            }
        }
    }
    if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
        if let Ok(rd) = std::fs::read_dir(parent) {
            for e in rd.flatten() {
                let p = e.path();
                if is_mtp_file(&p) {
                    add(p);
                }
            }
        }
    }
    // Python min((size, str(p), p))：体积优先，平局按路径字符串序
    candidates.sort();
    candidates.into_iter().next().map(|(_, _, p)| p)
}

/// Python 对位 `_pick_mmproj`（词集交集打分；平局取 sorted 后第一个）。
pub fn pick_mmproj(model_path: &str, mmprojs: &[String]) -> String {
    let Some(first) = mmprojs.first() else {
        return String::new();
    };
    if mmprojs.len() == 1 {
        return first.clone();
    }
    let stem = path_stem(model_path);
    let lower = stem.to_lowercase();
    let m_tokens = stem_tokens(&lower);
    let mut sorted: Vec<&str> = mmprojs.iter().map(String::as_str).collect();
    sorted.sort(); // Python sorted(mmprojs)：按码点序（UTF-8 字节序同构）
    let mut best = sorted[0];
    let mut best_score = mmproj_score(&m_tokens, best);
    for cand in &sorted[1..] {
        let s = mmproj_score(&m_tokens, cand);
        if s > best_score {
            best = cand;
            best_score = s;
        }
    }
    best.to_string()
}

fn stem_tokens(stem_lower: &str) -> HashSet<&str> {
    // Python re.split(r"[^a-zA-Z0-9]+", ...)：首尾分隔符产生空串，两侧一致
    RE_TOKEN_SPLIT.split(stem_lower).collect()
}

fn mmproj_score(m_tokens: &HashSet<&str>, p: &str) -> usize {
    let stem = path_stem(p);
    let lower = stem.to_lowercase();
    let p_tokens = stem_tokens(&lower);
    m_tokens.intersection(&p_tokens).count()
}

/// Python `Path(p).stem`（去最后一个扩展名；`.gguf` 这类点文件 stem 不变）。
fn path_stem(p: &str) -> String {
    Path::new(p)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

// ═══ 模型扫描缓存（目录指纹 → 内存 → 磁盘三层）═══════════════════

/// 指纹内存层 TTL（Python `_FP_TTL_SEC = 60.0`）。
pub const FP_TTL_SEC: f64 = 60.0;

/// `scan_models` 条目（字段序 = Python dict 构造序，JSON 键序一致）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEntry {
    pub name: String,
    pub path: String,
    pub size_mb: f64,
    pub mmprojs: Vec<String>,
    pub pick_mmproj: String,
    pub mtp_draft: String,
    pub moe: bool,
    pub expert_count: i64,
    pub ctx: i64,
    pub layers: i64,
    pub nextn: i64,
}

/// 磁盘缓存文件 `llama_scan_cache.json`：`{"dirs": {dir: {fingerprint, models}}}`。
#[derive(Debug, Default, Serialize, Deserialize)]
struct ScanCacheFile {
    #[serde(default)]
    dirs: BTreeMap<String, ScanDirCache>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ScanDirCache {
    #[serde(default)]
    fingerprint: String,
    #[serde(default)]
    models: Vec<ModelEntry>,
}

/// 进程内缓存（Python `_fp_cache` + `_last_scan`，同一把 `_scan_cache_lock`）。
#[derive(Default)]
struct ScanCaches {
    fp: HashMap<String, (String, Instant)>,
    last_scan: HashMap<String, (String, Vec<ModelEntry>)>,
}

static SCAN_CACHES: LazyLock<Mutex<ScanCaches>> =
    LazyLock::new(|| Mutex::new(ScanCaches::default()));

static SCAN_RUN_LOCK: Mutex<()> = Mutex::new(());

/// 清空进程内扫描缓存（模拟重启 / 测试隔离用；生产无调用点）。
#[cfg(test)]
pub fn clear_scan_memory_caches() {
    *SCAN_CACHES.lock().unwrap_or_else(|e| e.into_inner()) = ScanCaches::default();
}

/// 带 force 的变体（UI 刷新按钮走 force=True，跳过指纹 TTL 内存层）。
pub fn scan_models_opt(models_dir: &Path, cache_file: &Path, force: bool) -> Vec<ModelEntry> {
    scan_models_impl(models_dir, cache_file, force, FP_TTL_SEC, &scan_full)
}

/// Python `scan_models` 全量对位；`scan_full_fn` 为测试 seam（闭包不得重入）。
pub fn scan_models_impl(
    models_dir: &Path,
    cache_file: &Path,
    force: bool,
    fp_ttl_sec: f64,
    scan_full_fn: &dyn Fn(&Path) -> Vec<ModelEntry>,
) -> Vec<ModelEntry> {
    let base_key = normalize_dir_key(models_dir);
    let base = PathBuf::from(&base_key);
    if !base.is_dir() {
        // 目录不存在：直接返回 []，不读写缓存
        return Vec::new();
    }
    let _scan_guard = SCAN_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cached_fp = {
        let caches = SCAN_CACHES.lock().unwrap_or_else(|e| e.into_inner());
        if force {
            None
        } else {
            caches
                .fp
                .get(&base_key)
                .and_then(|(fp, at)| (at.elapsed().as_secs_f64() < fp_ttl_sec).then(|| fp.clone()))
        }
    };
    let fp = match cached_fp {
        Some(fp) => fp,
        None => {
            let fp = dir_fingerprint(&base);
            let mut caches = SCAN_CACHES.lock().unwrap_or_else(|e| e.into_inner());
            caches
                .fp
                .insert(base_key.clone(), (fp.clone(), Instant::now()));
            fp
        }
    };
    {
        let caches = SCAN_CACHES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((last_fp, models)) = caches.last_scan.get(&base_key)
            && *last_fp == fp
        {
            return models.clone();
        }
    }
    // 磁盘层：缺失/损坏/指纹不符一律全量重扫
    let disk = load_scan_cache(cache_file);
    if let Some(cached) = disk.dirs.get(&base_key)
        && cached.fingerprint == fp
    {
        let models = cached.models.clone();
        SCAN_CACHES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_scan
            .insert(base_key, (fp, models.clone()));
        return models;
    }
    let out = scan_full_fn(&base);
    save_scan_cache(cache_file, &base_key, &fp, &out);
    SCAN_CACHES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .last_scan
        .insert(base_key, (fp, out.clone()));
    out
}

/// Python 对位 `_dir_fingerprint`（gguf (relpath, size, mtime_ns) 排序 repr 串的 SHA-1）。
fn dir_fingerprint(base: &Path) -> String {
    let mut entries: Vec<(String, i64, i64)> = Vec::new();
    for entry in WalkDir::new(base).min_depth(1) {
        let Ok(e) = entry else { continue }; // 不可读目录：跳过（rglob 同）
        if !is_gguf_name(&e.file_name().to_string_lossy()) {
            continue;
        }
        let rel = rel_path_str(base, e.path());
        // Python OSError → (rel, -1, -1)
        match fs::metadata(e.path()).map(|md| (md.len() as i64, mtime_ns(&md))) {
            Ok((size, mtime)) => entries.push((rel, size, mtime)),
            Err(_) => entries.push((rel, -1, -1)),
        }
    }
    entries.sort(); // Python sorted(entries)：元组字典序
    let mut h = Sha1::new();
    for e in &entries {
        // Python: digest.update(repr(e).encode("utf-8", "surrogatepass"))
        h.update(py_repr_entry(e).as_bytes());
    }
    h.hexdigest()
}

/// Python 对位 `_scan_full`（排除 mmproj/mtp/非首分片，合片统计大小，聚合 mmproj）。
pub fn scan_full(base: &Path) -> Vec<ModelEntry> {
    let base_key = normalize_dir_key(base);
    let base_norm = PathBuf::from(&base_key);
    let mut all_gguf: Vec<(String, String)> = Vec::new(); // (str(p), name)
    for entry in WalkDir::new(&base_norm).min_depth(1) {
        let Ok(e) = entry else { continue };
        let name = e.file_name().to_string_lossy().into_owned();
        if !is_gguf_name(&name) {
            continue;
        }
        let pstr = join_dir_key(&base_key, &rel_path_str(&base_norm, e.path()));
        all_gguf.push((pstr, name));
    }
    // Python sorted(rglob)：PureWindowsPath 逐段 normcase 比较
    all_gguf.sort_by_key(|a| path_sort_key(&a.0));
    // Python mmprojs_all 为普通字符串排序（大小写敏感，与 Path 排序独立）
    let mut mmprojs_all: Vec<String> = all_gguf
        .iter()
        .filter(|(_, name)| is_mmproj_name(name))
        .map(|(p, _)| p.clone())
        .collect();
    mmprojs_all.sort();
    // 分片按 (所属目录, 前缀) 归组，用于合片统计大小
    let mut shards: HashMap<(String, String), Vec<String>> = HashMap::new();
    for (pstr, name) in &all_gguf {
        if let Some((prefix, _)) = shard_info(name) {
            shards
                .entry((parent_dir_str(pstr), prefix.to_string()))
                .or_default()
                .push(pstr.clone());
        }
    }
    let mut out = Vec::new();
    let mut draft_cache: HashMap<String, Option<PathBuf>> = HashMap::new();
    for (pstr, name) in &all_gguf {
        if is_mmproj_name(name) || is_mtp_name(name) || !is_first_shard(name) {
            continue;
        }
        let (files, display_name) = match shard_info(name) {
            Some((prefix, _)) => {
                let key = (parent_dir_str(pstr), prefix.to_string());
                (
                    shards
                        .get(&key)
                        .cloned()
                        .unwrap_or_else(|| vec![pstr.clone()]),
                    format!("{prefix}.gguf"),
                )
            }
            None => (vec![pstr.clone()], name.clone()),
        };
        let mut size_mb = 0.0;
        for f in &files {
            if let Ok(md) = fs::metadata(f) {
                size_mb += md.len() as f64 / (1024.0 * 1024.0);
            }
        }
        let info = extract_model_info(&read_gguf_meta(Path::new(pstr)));
        let pdir = parent_dir_str(pstr); // Python str(p.parent)
        let pdir_key = path_sort_key(&pdir);
        let pparent_key = path_sort_key(&parent_dir_str(&pdir));
        let mmprojs: Vec<String> = mmprojs_all
            .iter()
            .filter(|m| {
                path_in_dir(m, &pdir) || {
                    let mdir_key = path_sort_key(&parent_dir_str(m));
                    mdir_key == pdir_key || mdir_key == pparent_key
                }
            })
            .cloned()
            .collect();
        let pick_mmproj = pick_mmproj(pstr, &mmprojs);
        let draft = if draft_cache.contains_key(&pdir) {
            draft_cache[&pdir].clone()
        } else {
            let d = find_draft_model(Path::new(pstr));
            draft_cache.insert(pdir.clone(), d.clone());
            d
        };
        out.push(ModelEntry {
            name: display_name,
            path: pstr.clone(),
            size_mb: py_round1(size_mb),
            mmprojs,
            pick_mmproj,
            mtp_draft: draft.map(|p| normalize_dir_key(&p)).unwrap_or_default(),
            moe: info.moe,
            expert_count: info.experts,
            ctx: info.ctx,
            layers: info.layers,
            nextn: info.nextn,
        });
    }
    out
}

// ═══ 路径 / 指纹辅助 ════════════════════════════════════════════

/// Python `str(Path)`（Windows）对位：分隔符 `\`、去尾分隔符（盘符根保留）。
fn normalize_dir_key(path: &Path) -> String {
    let mut s = path.to_string_lossy().replace('/', "\\");
    while s.len() > 3 && s.ends_with('\\') {
        s.pop();
    }
    s
}

fn join_dir_key(base_key: &str, rel: &str) -> String {
    if base_key.ends_with('\\') {
        format!("{base_key}{rel}")
    } else {
        format!("{base_key}\\{rel}")
    }
}

/// Python PureWindowsPath 比较键：分隔符归一 + 逐段小写。
fn path_sort_key(p: &str) -> Vec<String> {
    p.replace('/', "\\")
        .split('\\')
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Windows 路径相等（分隔符归一 + Unicode 小写，逐段比较）。
pub fn same_path(a: &str, b: &str) -> bool {
    path_sort_key(a) == path_sort_key(b)
}

/// Python `str(p.relative_to(base))`：Windows 相对路径以 `\` 连接。
fn rel_path_str(base: &Path, p: &Path) -> String {
    p.strip_prefix(base)
        .unwrap_or(p)
        .to_string_lossy()
        .replace('/', "\\")
}

/// Python `str(p.parent)`：取最后一个 `\` 之前的部分（p 恒含 base 前缀）。
fn parent_dir_str(p: &str) -> String {
    match p.rfind('\\') {
        Some(i) => p[..i].to_string(),
        None => p.to_string(),
    }
}

/// Python `rglob("*.gguf")` 名字匹配（Windows fnmatch 大小写不敏感）。
fn is_gguf_name(name: &str) -> bool {
    name.to_lowercase().ends_with(".gguf")
}

/// Python `st_mtime_ns` 对位。
fn mtime_ns(md: &fs::Metadata) -> i64 {
    match md.modified() {
        Ok(t) => match t.duration_since(std::time::UNIX_EPOCH) {
            // 2262 年后 as_nanos 溢出 i64（Python 任意精度；实际不出现）
            Ok(d) => d.as_nanos() as i64,
            Err(e) => -(e.duration().as_nanos() as i64), // 1970 前为负纳秒
        },
        // 取不到时间：按 Python stat 失败分支 (rel, -1, -1) 处理
        Err(_) => -1,
    }
}

/// Python `round(x, 1)` 对位（十进制正确舍入，常规值一致）。
fn py_round1(x: f64) -> f64 {
    if !x.is_finite() {
        return x; // round(inf/nan) 原样返回
    }
    format!("{x:.1}").parse().unwrap_or(x)
}

/// Python `repr((relpath, size, mtime_ns))` 字节级复刻（指纹跨语言一致的前提）。
fn py_repr_entry(e: &(String, i64, i64)) -> String {
    format!("({}, {}, {})", py_repr_str(&e.0), e.1, e.2)
}

/// Python `repr(str)` 对位（引号切换/转义表同源）。
fn py_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{7}' => out.push_str("\\a"),
            '\u{8}' => out.push_str("\\b"),
            '\u{b}' => out.push_str("\\v"),
            '\u{c}' => out.push_str("\\f"),
            _ if c == quote => {
                out.push('\\');
                out.push(c);
            }
            _ if (c as u32) < 0x20 || (c as u32) == 0x7f => {
                let cp = c as u32;
                out.push_str(&format!("\\x{cp:02x}"));
            }
            _ => out.push(c),
        }
    }
    out.push(quote);
    out
}

// ═══ 缓存文件 I/O ═══════════════════════════════════════════════

/// Python 对位 `_load_scan_cache`：缺失/损坏/形状不符按无缓存处理。
fn load_scan_cache(cache_file: &Path) -> ScanCacheFile {
    fs::read_to_string(cache_file)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

/// Python 对位 `_save_scan_cache`：按目录分键；写失败静默（tmp + rename 原子写）。
fn save_scan_cache(cache_file: &Path, models_dir: &str, fingerprint: &str, models: &[ModelEntry]) {
    let mut data = load_scan_cache(cache_file);
    data.dirs.insert(
        models_dir.to_string(),
        ScanDirCache {
            fingerprint: fingerprint.to_string(),
            models: models.to_vec(),
        },
    );
    let Ok(json) = serde_json::to_string_pretty(&data) else {
        return;
    };
    let mut tmp_name = cache_file.as_os_str().to_os_string();
    tmp_name.push(".tmp"); // Python: path.with_suffix(path.suffix + ".tmp")
    let tmp = PathBuf::from(tmp_name);
    if let Some(parent) = cache_file.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if fs::write(&tmp, json).is_ok() {
        let _ = fs::rename(&tmp, cache_file); // os.replace
    }
}

// ═══ SHA-1（FIPS 180-1，输出与 Python hashlib.sha1 逐字节一致）════
//
// 自实现（依赖清单无 sha1 crate）；pub 供 src-tauri 单实例互斥键复用。
pub mod sha1 {
    /// 增量 SHA-1（单线程本地使用，不做常数时间防护）。
    pub struct Sha1 {
        state: [u32; 5],
        len_bits: u64,
        buf: [u8; 64],
        buf_len: usize,
    }

    impl Default for Sha1 {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Sha1 {
        pub fn new() -> Self {
            Self {
                state: [
                    0x6745_2301,
                    0xEFCD_AB89,
                    0x98BA_DCFE,
                    0x1032_5476,
                    0xC3D2_E1F0,
                ],
                len_bits: 0,
                buf: [0; 64],
                buf_len: 0,
            }
        }

        pub fn update(&mut self, data: &[u8]) {
            self.len_bits = self.len_bits.wrapping_add((data.len() as u64) * 8);
            for &b in data {
                self.buf[self.buf_len] = b;
                self.buf_len += 1;
                if self.buf_len == 64 {
                    let block = self.buf;
                    self.compress(&block);
                    self.buf_len = 0;
                }
            }
        }

        pub fn hexdigest(mut self) -> String {
            let bit_len = self.len_bits;
            self.update(&[0x80]);
            while self.buf_len != 56 {
                self.update(&[0]);
            }
            self.update(&bit_len.to_be_bytes());
            let mut out = String::with_capacity(40);
            for word in &self.state {
                out.push_str(&format!("{word:08x}"));
            }
            out
        }

        fn compress(&mut self, block: &[u8]) {
            let mut w = [0u32; 80];
            for (i, wi) in w.iter_mut().take(16).enumerate() {
                *wi = u32::from_be_bytes(block[4 * i..4 * i + 4].try_into().expect("16 words"));
            }
            for i in 16..80 {
                w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
            }
            let [mut a, mut b, mut c, mut d, mut e] = self.state;
            for (i, wi) in w.iter().enumerate() {
                let (f, k) = match i {
                    0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                    20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                    40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                    _ => (b ^ c ^ d, 0xCA62_C1D6),
                };
                let tmp = a
                    .rotate_left(5)
                    .wrapping_add(f)
                    .wrapping_add(e)
                    .wrapping_add(k)
                    .wrapping_add(*wi);
                e = d;
                d = c;
                c = b.rotate_left(30);
                b = a;
                a = tmp;
            }
            self.state[0] = self.state[0].wrapping_add(a);
            self.state[1] = self.state[1].wrapping_add(b);
            self.state[2] = self.state[2].wrapping_add(c);
            self.state[3] = self.state[3].wrapping_add(d);
            self.state[4] = self.state[4].wrapping_add(e);
        }
    }
}

use sha1::Sha1;

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::thread;
    use std::time::Duration;

    use GgufValue::{Array, Bool, Int, Str};

    // ── 测试辅助（Python 测试文件顶部构造函数直译）──

    /// Python `_str`：struct.pack("<Q", len) + utf-8 字节
    fn str_payload(v: &str) -> Vec<u8> {
        let mut out = (v.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(v.as_bytes());
        out
    }

    /// Python `_u32`
    fn u32_payload(v: u32) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }

    /// Python `_u64`
    fn u64_payload(v: u64) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }

    /// Python `_gguf_bytes`：构造最小 GGUF 文件字节。
    fn gguf_bytes(pairs: &[(&str, u32, Vec<u8>)], version: u32) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        out.extend_from_slice(&(pairs.len() as u64).to_le_bytes()); // metadata_kv_count
        for (key, vt, payload) in pairs {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&vt.to_le_bytes());
            out.extend_from_slice(payload);
        }
        out
    }

    /// Python `_min_gguf`：16 字节非法头（b"GGUF" + "<IQ" 3,0）。
    fn min_gguf() -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out
    }

    fn meta(pairs: &[(&str, GgufValue)]) -> BTreeMap<String, GgufValue> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    }

    fn get<'a>(m: &'a BTreeMap<String, GgufValue>, k: &str) -> &'a GgufValue {
        m.get(k).expect("key present")
    }

    fn names_of(models: &[ModelEntry]) -> Vec<String> {
        models.iter().map(|m| m.name.clone()).collect()
    }

    fn info(pairs: &[(&str, GgufValue)]) -> ModelInfo {
        extract_model_info(&meta(pairs))
    }

    // ── test_gguf_model_info.py::TestExtractModelInfo ──

    /// Python 测试直译：TestExtractModelInfo::test_arch_prefix_keys
    #[test]
    fn test_arch_prefix_keys() {
        let r = info(&[
            ("general.architecture", Str("qwen2".into())),
            ("qwen2.context_length", Int(131072)),
            ("qwen2.block_count", Int(80)),
            ("qwen2.expert_count", Int(64)),
        ]);
        assert_eq!(
            r,
            ModelInfo {
                ctx: 131072,
                layers: 80,
                experts: 64,
                nextn: 0,
                moe: true
            }
        );
    }

    /// Python 测试直译：TestExtractModelInfo::test_arch_prefix_fallback_llama
    #[test]
    fn test_arch_prefix_fallback_llama() {
        let r = info(&[
            ("general.architecture", Str("qwen2".into())),
            ("qwen2.context_length", Int(32768)),
            ("llama.context_length", Int(1024)),
            ("llama.block_count", Int(16)),
        ]);
        assert_eq!(r.ctx, 32768); // 架构键优先
        assert_eq!(r.layers, 16); // 架构键缺失回退 llama
    }

    /// Python 测试直译：TestExtractModelInfo::test_llama_fallback_keys
    #[test]
    fn test_llama_fallback_keys() {
        let r = info(&[
            ("general.architecture", Str("llama".into())),
            ("llama.context_length", Int(8192)),
            ("llama.block_count", Int(32)),
        ]);
        assert_eq!(r.ctx, 8192);
        assert_eq!(r.layers, 32);
        assert!(!r.moe);
    }

    /// Python 测试直译：TestExtractModelInfo::test_no_arch_key
    #[test]
    fn test_no_arch_key() {
        let r = info(&[("llama.context_length", Int(4096))]);
        assert_eq!(r.ctx, 4096);
    }

    /// Python 测试直译：TestExtractModelInfo::test_arch_as_list
    #[test]
    fn test_arch_as_list() {
        let r = info(&[
            ("general.architecture", Array(vec![Str("deepseek2".into())])),
            ("deepseek2.context_length", Int(163840)),
            ("deepseek2.block_count", Int(61)),
            ("deepseek2.expert_count", Int(256)),
        ]);
        assert_eq!(r.ctx, 163840);
        assert!(r.moe);
    }

    /// Python 测试直译：TestExtractModelInfo::test_one_expert_not_moe
    #[test]
    fn test_one_expert_not_moe() {
        let r = info(&[
            ("general.architecture", Str("qwen2".into())),
            ("qwen2.expert_count", Int(1)),
        ]);
        assert!(!r.moe);
        assert_eq!(r.experts, 1);
    }

    /// Python 测试直译：TestExtractModelInfo::test_zero_expert_not_moe
    #[test]
    fn test_zero_expert_not_moe() {
        let r = info(&[("llama.expert_count", Int(0))]);
        assert!(!r.moe);
    }

    /// Python 测试直译：TestExtractModelInfo::test_empty_meta
    #[test]
    fn test_empty_meta() {
        let r = extract_model_info(&BTreeMap::new());
        assert_eq!(
            r,
            ModelInfo {
                ctx: 0,
                layers: 0,
                experts: 0,
                nextn: 0,
                moe: false
            }
        );
    }

    /// Python 测试直译：TestExtractModelInfo::test_unparseable_value
    #[test]
    fn test_unparseable_value() {
        let r = info(&[
            ("general.architecture", Str("llama".into())),
            ("llama.context_length", Str("很多".into())),
        ]);
        assert_eq!(r.ctx, 0);
    }

    /// Python 测试直译：TestExtractModelInfo::test_list_value_skipped
    #[test]
    fn test_list_value_skipped() {
        let r = info(&[
            ("general.architecture", Str("llama".into())),
            ("llama.context_length", Array(vec![Int(32768)])),
        ]);
        assert_eq!(r.ctx, 0);
    }

    // ── test_gguf_model_info.py::TestReadGgufMetaFullKv ──

    /// Python 测试直译：TestReadGgufMetaFullKv::test_context_after_expert_keys
    #[test]
    fn test_context_after_expert_keys() {
        let data = gguf_bytes(
            &[
                ("llama.expert_count", 4, u32_payload(8)),
                ("llama.expert_used_count", 4, u32_payload(2)),
                ("llama.context_length", 4, u32_payload(32768)),
                ("llama.block_count", 4, u32_payload(64)),
            ],
            3,
        );
        let td = tempfile::tempdir().unwrap();
        let p = td.path().join("moe.gguf");
        fs::write(&p, data).unwrap();
        let m = read_gguf_meta(&p);
        assert_eq!(get(&m, "llama.context_length"), &Int(32768));
        assert_eq!(get(&m, "llama.block_count"), &Int(64));
        assert_eq!(get(&m, "llama.expert_count"), &Int(8));
    }

    /// Python 测试直译：TestReadGgufMetaFullKv::test_bad_version_rejected
    #[test]
    fn test_bad_version_rejected() {
        let data = gguf_bytes(
            &[
                ("general.architecture", 8, str_payload("qwen2")),
                ("qwen2.context_length", 4, u32_payload(131072)),
            ],
            5,
        );
        let td = tempfile::tempdir().unwrap();
        let p = td.path().join("bad-ver.gguf");
        fs::write(&p, data).unwrap();
        assert!(read_gguf_meta(&p).is_empty());
    }

    /// Python 测试直译：TestReadGgufMetaFullKv::test_uint64_expert
    #[test]
    fn test_uint64_expert() {
        let data = gguf_bytes(
            &[
                ("llama.expert_count", 10, u64_payload(8)),
                ("llama.context_length", 4, u32_payload(32768)),
            ],
            3,
        );
        let td = tempfile::tempdir().unwrap();
        let p = td.path().join("u64.gguf");
        fs::write(&p, data).unwrap();
        let m = read_gguf_meta(&p);
        assert_eq!(get(&m, "llama.expert_count"), &Int(8));
        assert_eq!(get(&m, "llama.context_length"), &Int(32768));
    }

    // ── test_gguf_model_info.py::TestIsFirstShard ──

    /// Python 测试直译：TestIsFirstShard::test_non_sharded
    #[test]
    fn test_non_sharded() {
        assert!(is_first_shard("model.gguf"));
        assert!(is_first_shard("model-q4_K_M.gguf"));
        assert!(is_first_shard("llama-2-7b.gguf"));
    }

    /// Python 测试直译：TestIsFirstShard::test_first_shard_kept
    #[test]
    fn test_first_shard_kept() {
        assert!(is_first_shard("model-00001-of-00003.gguf"));
        assert!(is_first_shard("model-00001-of-00001.gguf"));
    }

    /// Python 测试直译：TestIsFirstShard::test_later_shards_skipped
    #[test]
    fn test_later_shards_skipped() {
        assert!(!is_first_shard("model-00002-of-00003.gguf"));
        assert!(!is_first_shard("model-00010-of-00010.gguf"));
    }

    // ── test_gguf_model_info.py::TestScanModelsShards ──

    /// Python 测试直译：TestScanModelsShards::test_only_first_shard_listed
    #[test]
    fn test_only_first_shard_listed() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        fs::write(
            d.join("model-00001-of-00002.gguf"),
            gguf_bytes(
                &[
                    ("general.architecture", 8, str_payload("qwen2")),
                    ("qwen2.context_length", 4, u32_payload(32768)),
                    ("qwen2.block_count", 4, u32_payload(64)),
                    ("qwen2.expert_count", 4, u32_payload(8)),
                ],
                3,
            ),
        )
        .unwrap();
        fs::write(
            d.join("model-00002-of-00002.gguf"),
            gguf_bytes(&[("general.name", 8, str_payload("shard2"))], 3),
        )
        .unwrap();
        fs::write(
            d.join("plain.gguf"),
            gguf_bytes(&[("general.name", 8, str_payload("x"))], 3),
        )
        .unwrap();
        let cache = d.join("llama_scan_cache.json");
        let models = scan_models_impl(d, &cache, false, 0.0, &scan_full);
        let got: BTreeMap<String, ModelEntry> =
            models.iter().map(|m| (m.name.clone(), m.clone())).collect();
        let mut expect = std::collections::BTreeSet::new();
        expect.insert("model.gguf".to_string());
        expect.insert("plain.gguf".to_string());
        assert_eq!(
            got.keys()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            expect
        );
        let first = &got["model.gguf"];
        assert_eq!(first.ctx, 32768);
        assert_eq!(first.layers, 64);
        assert!(first.moe);
        assert_eq!(first.expert_count, 8);
    }

    /// Python 测试直译：TestScanModelsShards::test_missing_keys_default_zero
    #[test]
    fn test_missing_keys_default_zero() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        fs::write(
            d.join("m.gguf"),
            gguf_bytes(&[("general.name", 8, str_payload("x"))], 3),
        )
        .unwrap();
        let models = scan_models_impl(d, &d.join("llama_scan_cache.json"), false, 0.0, &scan_full);
        assert_eq!(models[0].ctx, 0);
        assert_eq!(models[0].layers, 0);
        assert!(!models[0].moe);
    }

    /// Python 测试直译：TestScanModelsShards::test_arch_prefix_keys_in_scan
    #[test]
    fn test_arch_prefix_keys_in_scan() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        fs::write(
            d.join("deepseek.gguf"),
            gguf_bytes(
                &[
                    ("general.architecture", 8, str_payload("deepseek2")),
                    ("deepseek2.context_length", 4, u32_payload(163840)),
                    ("deepseek2.block_count", 4, u32_payload(61)),
                    ("deepseek2.expert_count", 4, u32_payload(256)),
                ],
                3,
            ),
        )
        .unwrap();
        let models = scan_models_impl(d, &d.join("llama_scan_cache.json"), false, 0.0, &scan_full);
        assert_eq!(models[0].ctx, 163840);
        assert_eq!(models[0].layers, 61);
        assert!(models[0].moe);
    }

    // ── test_gguf_moe.py::TestReadGgufMeta ──

    /// Python 测试直译：TestReadGgufMeta::test_parse_expert_keys
    #[test]
    fn test_parse_expert_keys() {
        let data = gguf_bytes(
            &[
                ("general.name", 8, str_payload("TestMoE")),
                ("llama.expert_count", 4, u32_payload(8)),
                ("llama.expert_used_count", 4, u32_payload(2)),
            ],
            3,
        );
        let td = tempfile::tempdir().unwrap();
        let p = td.path().join("moe.gguf");
        fs::write(&p, data).unwrap();
        let m = read_gguf_meta(&p);
        assert_eq!(get(&m, "llama.expert_count"), &Int(8));
        assert_eq!(get(&m, "llama.expert_used_count"), &Int(2));
        assert_eq!(get(&m, "general.name"), &Str("TestMoE".to_string()));
    }

    /// Python 测试直译：TestReadGgufMeta::test_expert_count_uint64_type
    #[test]
    fn test_expert_count_uint64_type() {
        let data = gguf_bytes(&[("llama.expert_count", 10, u64_payload(8))], 3);
        let td = tempfile::tempdir().unwrap();
        let p = td.path().join("moe.gguf");
        fs::write(&p, data).unwrap();
        let r = extract_model_info(&read_gguf_meta(&p));
        assert!(r.moe);
    }

    /// Python 测试直译：TestReadGgufMeta::test_string_kv_then_array_kv
    #[test]
    fn test_string_kv_then_array_kv() {
        let mut array_payload = u32_payload(4); // 元素类型 u32
        array_payload.extend_from_slice(&u64_payload(2)); // 元素个数 2
        array_payload.extend_from_slice(&u32_payload(1));
        array_payload.extend_from_slice(&u32_payload(2));
        let data = gguf_bytes(
            &[
                ("general.name", 8, str_payload("x")),
                ("test.array", 9, array_payload),
                ("llama.expert_count", 4, u32_payload(4)),
            ],
            3,
        );
        let td = tempfile::tempdir().unwrap();
        let p = td.path().join("moe.gguf");
        fs::write(&p, data).unwrap();
        let m = read_gguf_meta(&p);
        assert_eq!(get(&m, "llama.expert_count"), &Int(4));
        assert_eq!(get(&m, "test.array"), &Array(vec![Int(1), Int(2)]));
    }

    /// 回归：数组元素为 bool/f32/f64 时也能解析（Qwen4 recurrent_layers 为 array<bool>）。
    #[test]
    fn test_array_bool_elements() {
        let mut array_payload = u32_payload(7); // 元素类型 bool
        array_payload.extend_from_slice(&u64_payload(3));
        array_payload.extend_from_slice(&[1u8, 0, 1]);
        let data = gguf_bytes(
            &[
                ("test.bools", 9, array_payload),
                ("llama.block_count", 4, u32_payload(41)),
            ],
            3,
        );
        let td = tempfile::tempdir().unwrap();
        let p = td.path().join("qwen4.gguf");
        fs::write(&p, data).unwrap();
        let m = read_gguf_meta(&p);
        assert_eq!(
            get(&m, "test.bools"),
            &Array(vec![Bool(true), Bool(false), Bool(true)])
        );
        assert_eq!(get(&m, "llama.block_count"), &Int(41));
    }

    /// Python 测试直译：TestReadGgufMeta::test_non_gguf_magic
    #[test]
    fn test_non_gguf_magic() {
        let td = tempfile::tempdir().unwrap();
        let p = td.path().join("x.gguf");
        let mut data = b"GGUX".to_vec();
        data.extend_from_slice(&[0u8; 64]);
        fs::write(&p, data).unwrap();
        assert!(read_gguf_meta(&p).is_empty());
    }

    /// Python 测试直译：TestReadGgufMeta::test_truncated_kv_region
    #[test]
    fn test_truncated_kv_region() {
        let data = gguf_bytes(&[("general.name", 8, str_payload("x"))], 3);
        let mut head = data;
        // Python struct.pack_into("<Q", head, 16, 5) 对位：kv_count 设为 5 模拟截断
        head[16..24].copy_from_slice(&5u64.to_le_bytes());
        let td = tempfile::tempdir().unwrap();
        let p = td.path().join("x.gguf");
        fs::write(&p, head).unwrap();
        let m = read_gguf_meta(&p);
        assert_eq!(get(&m, "general.name"), &Str("x".to_string()));
    }

    /// Python 测试直译：TestReadGgufMeta::test_missing_file
    #[test]
    fn test_missing_file() {
        let p = Path::new("N:/不存在的文件.gguf");
        assert!(read_gguf_meta(p).is_empty());
        let r = extract_model_info(&read_gguf_meta(p));
        assert!(!r.moe);
    }

    // ── test_gguf_moe.py::TestScanModelsMoeFlag ──

    /// Python 测试直译：TestScanModelsMoeFlag::test_moe_flags_in_scan
    #[test]
    fn test_moe_flags_in_scan() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        fs::write(
            d.join("moe.gguf"),
            gguf_bytes(&[("llama.expert_count", 4, u32_payload(8))], 3),
        )
        .unwrap();
        fs::write(
            d.join("plain.gguf"),
            gguf_bytes(&[("general.name", 8, str_payload("Plain"))], 3),
        )
        .unwrap();
        fs::write(
            d.join("vision.mmproj-Q4_K_M.gguf"),
            gguf_bytes(&[("general.name", 8, str_payload("Proj"))], 3),
        )
        .unwrap();
        let models = scan_models_impl(d, &d.join("llama_scan_cache.json"), false, 0.0, &scan_full);
        let got: BTreeMap<String, ModelEntry> =
            models.iter().map(|m| (m.name.clone(), m.clone())).collect();
        let mut expect = std::collections::BTreeSet::new();
        expect.insert("moe.gguf".to_string());
        expect.insert("plain.gguf".to_string());
        assert_eq!(
            got.keys()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            expect
        );
        assert!(got["moe.gguf"].moe);
        assert_eq!(got["moe.gguf"].expert_count, 8);
        assert!(!got["plain.gguf"].moe);
        assert_eq!(got["plain.gguf"].expert_count, 0);
    }

    // ── test_llama_scan_cache.py（_CacheTestCase：临时缓存文件 + _FP_TTL_SEC=0）──

    /// Python 测试直译：TestScanCacheHit::test_second_scan_reuses_cache
    #[test]
    fn test_second_scan_reuses_cache() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        fs::write(d.join("m.gguf"), min_gguf()).unwrap();
        let cache = d.join("llama_scan_cache.json");
        let calls = Cell::new(0);
        let scan = |p: &Path| {
            calls.set(calls.get() + 1);
            scan_full(p)
        };
        let r1 = scan_models_impl(d, &cache, false, 0.0, &scan);
        let r2 = scan_models_impl(d, &cache, false, 0.0, &scan);
        assert_eq!(calls.get(), 1);
        assert_eq!(r1, r2);
        assert_eq!(names_of(&r1), vec!["m.gguf"]);
    }

    /// Python 测试直译：TestScanCacheHit::test_scan_result_persisted
    #[test]
    fn test_scan_result_persisted() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        fs::write(d.join("m.gguf"), min_gguf()).unwrap();
        let cache = d.join("llama_scan_cache.json");
        scan_models_impl(d, &cache, false, 0.0, &scan_full);
        let data: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&cache).unwrap()).unwrap();
        let entry = &data["dirs"][normalize_dir_key(d).as_str()];
        assert!(!entry["fingerprint"].as_str().unwrap().is_empty());
        assert_eq!(entry["models"][0]["name"], "m.gguf");
    }

    /// Python 测试直译：TestScanCacheHit::test_cache_reused_after_new_process
    #[test]
    fn test_cache_reused_after_new_process() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        fs::write(d.join("m.gguf"), min_gguf()).unwrap();
        let cache = d.join("llama_scan_cache.json");
        scan_models_impl(d, &cache, false, 0.0, &scan_full);
        clear_scan_memory_caches();
        let calls = Cell::new(0);
        let scan = |p: &Path| {
            calls.set(calls.get() + 1);
            scan_full(p)
        };
        let r = scan_models_impl(d, &cache, false, 0.0, &scan);
        assert_eq!(calls.get(), 0);
        assert_eq!(names_of(&r), vec!["m.gguf"]);
    }

    /// Python 测试直译：TestScanCacheInvalidation::test_new_model_invalidates
    #[test]
    fn test_new_model_invalidates() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        fs::write(d.join("a.gguf"), min_gguf()).unwrap();
        let cache = d.join("llama_scan_cache.json");
        let calls = Cell::new(0);
        let scan = |p: &Path| {
            calls.set(calls.get() + 1);
            scan_full(p)
        };
        scan_models_impl(d, &cache, false, 0.0, &scan);
        fs::write(d.join("b.gguf"), min_gguf()).unwrap();
        let r = scan_models_impl(d, &cache, false, 0.0, &scan);
        assert_eq!(calls.get(), 2);
        assert_eq!(r.len(), 2);
    }

    /// Python 测试直译：TestScanCacheInvalidation::test_mtime_change_invalidates
    ///（Rust 用同尺寸重写 + sleep 保证 mtime 前进）
    #[test]
    fn test_mtime_change_invalidates() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        let p = d.join("m.gguf");
        fs::write(&p, min_gguf()).unwrap();
        let cache = d.join("llama_scan_cache.json");
        let calls = Cell::new(0);
        let scan = |q: &Path| {
            calls.set(calls.get() + 1);
            scan_full(q)
        };
        scan_models_impl(d, &cache, false, 0.0, &scan);
        thread::sleep(Duration::from_millis(60)); // NTFS 100ns 粒度
        fs::write(&p, min_gguf()).unwrap(); // 大小变化为 0：仅 mtime 变化
        scan_models_impl(d, &cache, false, 0.0, &scan);
        assert_eq!(calls.get(), 2);
    }

    /// Python 测试直译：TestScanCacheInvalidation::test_size_change_invalidates
    #[test]
    fn test_size_change_invalidates() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        let p = d.join("m.gguf");
        fs::write(&p, min_gguf()).unwrap();
        let cache = d.join("llama_scan_cache.json");
        let calls = Cell::new(0);
        let scan = |q: &Path| {
            calls.set(calls.get() + 1);
            scan_full(q)
        };
        scan_models_impl(d, &cache, false, 0.0, &scan);
        let mut bigger = min_gguf();
        bigger.extend_from_slice(&[0u8; 16]); // 大小变化
        fs::write(&p, bigger).unwrap();
        scan_models_impl(d, &cache, false, 0.0, &scan);
        assert_eq!(calls.get(), 2);
    }

    /// Python 测试直译：TestScanCacheInvalidation::test_mmproj_change_invalidates
    #[test]
    fn test_mmproj_change_invalidates() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        fs::write(d.join("m.gguf"), min_gguf()).unwrap();
        let cache = d.join("llama_scan_cache.json");
        let calls = Cell::new(0);
        let scan = |p: &Path| {
            calls.set(calls.get() + 1);
            scan_full(p)
        };
        scan_models_impl(d, &cache, false, 0.0, &scan);
        fs::write(d.join("mmproj-BF16.gguf"), min_gguf()).unwrap();
        let r = scan_models_impl(d, &cache, false, 0.0, &scan);
        assert_eq!(calls.get(), 2);
        let expected = d.join("mmproj-BF16.gguf").to_string_lossy().to_string();
        assert_eq!(r[0].mmprojs, vec![expected]);
    }

    /// Python 测试直译：TestScanCacheIsolation::test_cache_per_models_dir
    #[test]
    fn test_cache_per_models_dir() {
        let td1 = tempfile::tempdir().unwrap();
        let td2 = tempfile::tempdir().unwrap();
        let (d1, d2) = (td1.path(), td2.path());
        fs::write(d1.join("a.gguf"), min_gguf()).unwrap();
        fs::write(d2.join("b.gguf"), min_gguf()).unwrap();
        let (cache1, cache2) = (
            d1.join("llama_scan_cache.json"),
            d2.join("llama_scan_cache.json"),
        );
        let calls = Cell::new(0);
        let scan = |p: &Path| {
            calls.set(calls.get() + 1);
            scan_full(p)
        };
        scan_models_impl(d1, &cache1, false, 0.0, &scan);
        scan_models_impl(d2, &cache2, false, 0.0, &scan);
        let r1 = scan_models_impl(d1, &cache1, false, 0.0, &scan);
        let r2 = scan_models_impl(d2, &cache2, false, 0.0, &scan);
        assert_eq!(calls.get(), 2);
        assert_eq!(names_of(&r1), vec!["a.gguf"]);
        assert_eq!(names_of(&r2), vec!["b.gguf"]);
    }

    /// Python 测试直译：TestScanCacheFallback::test_corrupt_cache_falls_back
    #[test]
    fn test_corrupt_cache_falls_back() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        fs::write(d.join("m.gguf"), min_gguf()).unwrap();
        let cache = d.join("llama_scan_cache.json");
        fs::write(&cache, "{ not json !!").unwrap();
        let r = scan_models_impl(d, &cache, false, 0.0, &scan_full);
        assert_eq!(names_of(&r), vec!["m.gguf"]);
    }

    /// Python 测试直译：TestScanCacheFallback::test_cache_wrong_shape_falls_back
    #[test]
    fn test_cache_wrong_shape_falls_back() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        fs::write(d.join("m.gguf"), min_gguf()).unwrap();
        let cache = d.join("llama_scan_cache.json");
        fs::write(&cache, "[1, 2, 3]").unwrap(); // 非 dict
        let r = scan_models_impl(d, &cache, false, 0.0, &scan_full);
        assert_eq!(names_of(&r), vec!["m.gguf"]);
    }

    /// Python 测试直译：TestScanCacheFallback::test_missing_dir_no_cache_touch
    #[test]
    fn test_missing_dir_no_cache_touch() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path().join("not-exist");
        let cache = td.path().join("llama_scan_cache.json");
        let r = scan_models_impl(&d, &cache, false, 0.0, &scan_full);
        assert!(r.is_empty());
        assert!(!cache.exists());
    }

    // ── 补充语义锁定（Python 无直接用例，按源码行为锁定）──

    #[test]
    fn pick_mmproj_score_and_tie() {
        let r = pick_mmproj(
            "C:/models/llama.gguf",
            &[
                "C:/models/mmproj-qwen2.5vl.gguf".to_string(),
                "C:/models/mmproj-llama-vl.gguf".to_string(),
            ],
        );
        assert_eq!(r, "C:/models/mmproj-llama-vl.gguf");
        // 平局取 sorted 后第一个（Python max 返回首个最大值）
        let tie = pick_mmproj(
            "C:/models/m.gguf",
            &["b.mmproj.gguf".to_string(), "a.mmproj.gguf".to_string()],
        );
        assert_eq!(tie, "a.mmproj.gguf");
        assert_eq!(pick_mmproj("m.gguf", &["x.gguf".to_string()]), "x.gguf");
        assert_eq!(pick_mmproj("m.gguf", &[]), "");
    }

    #[test]
    fn scan_mmprojs_walks_subdirs() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        fs::write(d.join("vision.mmproj-Q4_K_M.gguf"), min_gguf()).unwrap();
        fs::create_dir(d.join("sub")).unwrap();
        fs::write(d.join("sub").join("mmproj-b.gguf"), min_gguf()).unwrap();
        fs::write(d.join("plain.gguf"), min_gguf()).unwrap();
        let got = scan_mmprojs(&d.join("plain.gguf"));
        assert_eq!(got.len(), 2);
        assert!(got[0].ends_with("sub\\mmproj-b.gguf"));
        assert!(got[1].ends_with("vision.mmproj-Q4_K_M.gguf"));
    }

    #[test]
    fn scan_full_mmproj_aggregation() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        fs::create_dir(d.join("sub")).unwrap();
        fs::write(d.join("sub").join("model.gguf"), min_gguf()).unwrap();
        fs::write(d.join("sub").join("mmproj-a.gguf"), min_gguf()).unwrap();
        fs::write(d.join("mmproj-top.gguf"), min_gguf()).unwrap();
        let models = scan_full(d);
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert!(m.path.ends_with("sub\\model.gguf"));
        assert_eq!(m.mmprojs.len(), 2);
        assert!(m.mmprojs.iter().any(|p| p.ends_with("sub\\mmproj-a.gguf")));
        assert!(m.mmprojs.iter().any(|p| p.ends_with("mmproj-top.gguf")));
        assert!(m.pick_mmproj.ends_with("mmproj-top.gguf"));
    }

    #[test]
    fn py_round1_cases() {
        assert_eq!(py_round1(0.0), 0.0);
        assert_eq!(py_round1(32.0 / (1024.0 * 1024.0)), 0.0);
        assert_eq!(py_round1(4700.35), 4700.4); // 4700.35 的 double 略大于十进制值
        assert_eq!(py_round1(0.35), 0.3); // 0.35 的 double 略小于十进制值
        assert_eq!(py_round1(0.25), 0.2); // 平局到偶
        assert_eq!(py_round1(1.05), 1.1); // 1.05 的 double 略大于十进制值
        assert_eq!(
            py_round1(12288.0 / 1024.0 / 1024.0 * 1024.0 * 1024.0),
            12288.0
        );
    }

    #[test]
    fn py_repr_str_matches_python() {
        // Python repr：'a\\b' → "'a\\\\b'"（反斜杠翻倍）
        assert_eq!(py_repr_str("a\\b"), "'a\\\\b'");
        assert_eq!(py_repr_str("plain"), "'plain'");
        // 含 ' 且不含 " → 换双引号包裹
        assert_eq!(py_repr_str("it's"), "\"it's\"");
        assert_eq!(py_repr_str("it's \"x\""), "'it\\'s \"x\"'");
        // 控制字符 \xNN 小写十六进制
        assert_eq!(py_repr_str("a\u{1}b"), "'a\\x01b'");
        assert_eq!(py_repr_str("\u{7f}"), "'\\x7f'");
    }

    #[test]
    fn fingerprint_matches_python_hashlib_input() {
        // Python: digest.update(repr(e).encode("utf-8", "surrogatepass"))
        let e = ("m.gguf".to_string(), 16i64, 123i64);
        let repr = py_repr_entry(&e);
        assert_eq!(repr, "('m.gguf', 16, 123)");
        // Python 预计算参考值（hashlib.sha1(b"('m.gguf', 16, 123)").hexdigest()）
        let mut h = Sha1::new();
        h.update(repr.as_bytes());
        assert_eq!(h.hexdigest(), "484efd884c78c3bf9405d57e5af50df85ab9f414");
        // repr(('a\\b', 1, 2)) == "('a\\\\b', 1, 2)"
        let repr2 = py_repr_entry(&("a\\b".to_string(), 1i64, 2i64));
        assert_eq!(repr2, "('a\\\\b', 1, 2)");
        let mut h2 = Sha1::new();
        h2.update(repr2.as_bytes());
        assert_eq!(h2.hexdigest(), "81273fb38329837ccd90f299517670d7b640c158");
        let repr3 = py_repr_entry(&("sub\\m.gguf".to_string(), 32i64, -1i64));
        assert_eq!(repr3, "('sub\\\\m.gguf', 32, -1)");
        let mut h3 = Sha1::new();
        h3.update(repr3.as_bytes());
        assert_eq!(h3.hexdigest(), "7574468abda3bf181733335df76c71ed15f326da");
    }

    #[test]
    fn sha1_standard_vectors() {
        // NIST/RFC 3174 公开向量（= Python hashlib.sha1 输出）
        let digest = |data: &[u8]| {
            let mut h = Sha1::new();
            h.update(data);
            h.hexdigest()
        };
        assert_eq!(digest(b""), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(digest(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(
            digest(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );
        assert_eq!(
            digest(b"The quick brown fox jumps over the lazy dog"),
            "2fd4e1c67a2d28fced849ee1bb76e7391b93eb12"
        );
        // 分块 update 与一次性 update 等价（增量正确性）
        let mut a = Sha1::new();
        a.update(b"aaaaabbbbbccccc");
        let mut b = Sha1::new();
        b.update(b"aaaaa");
        b.update(b"bbbbb");
        b.update(b"ccccc");
        assert_eq!(a.hexdigest(), b.hexdigest());
        // 百万 'a'（RFC 3174 向量 4）
        let mut m = Sha1::new();
        for _ in 0..1000 {
            m.update(&[b'a'; 1000]);
        }
        assert_eq!(m.hexdigest(), "34aa973cd4c4daa4f61eeb2bdbad27316534016f");
    }

    #[test]
    fn path_in_dir_cases() {
        assert!(path_in_dir("C:\\a\\b.gguf", "C:\\a"));
        assert!(path_in_dir("C:/a/b.gguf", "C:\\a"));
        assert!(path_in_dir("C:\\a\\sub\\b.gguf", "C:\\a"));
        // 前缀误判防护
        assert!(!path_in_dir("C:\\abc\\b.gguf", "C:\\a"));
        assert!(!path_in_dir("C:\\a", "C:\\a\\sub"));
        assert!(!path_in_dir("C:\\a\\b.gguf", ""));
        assert!(path_in_dir("C:\\a", "C:\\a"));
        // 盘符根：d="C:\\" 归一后 "C:"
        assert!(path_in_dir("C:\\x.gguf", "C:\\"));
    }

    #[test]
    fn is_gguf_and_names() {
        assert!(is_gguf_name("m.gguf"));
        assert!(is_gguf_name("M.GGUF")); // Windows fnmatch 大小写不敏感
        assert!(!is_gguf_name("m.gguf.txt"));
        assert!(is_mmproj_name("vision.mmproj-Q4_K_M.gguf"));
        assert!(!is_mmproj_name("model.gguf"));
        assert!(is_mtp_name("MTP-draft.gguf"));
        assert!(!is_mtp_name("draft-mtp.gguf"));
    }

    #[test]
    fn mtime_ns_positive_and_consistent() {
        let td = tempfile::tempdir().unwrap();
        let p = td.path().join("t.txt");
        fs::write(&p, b"x").unwrap();
        let md = fs::metadata(&p).unwrap();
        let ns = mtime_ns(&md);
        assert!(ns > 0, "mtime_ns should be positive: {ns}");
        assert_eq!(ns, mtime_ns(&fs::metadata(&p).unwrap()));
    }
}
