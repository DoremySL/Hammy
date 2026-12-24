//! GGUF 字节流解析与 llama 模型扫描缓存（Python gui_app/llama_cpp.py 的 GGUF/扫描部分对位）。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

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
        let Some(n) = c.rd_u64() else {
            return out;
        };
        let Some(key_bytes) = c.exact(n as usize) else {
            return out;
        };
        let key = String::from_utf8_lossy(key_bytes).into_owned();
        let Some(t) = c.rd_u32() else {
            return out;
        };
        if t == 9 && key.starts_with("tokenizer.") {
            if skip_kv_value(&mut c, t).is_err() {
                return out;
            }
            continue;
        }
        match parse_kv_value(&mut c, t) {
            Ok(Some(v)) => {
                out.insert(key, v);
            }
            Ok(None) => {}
            Err(KvFail::UnknownType) => break,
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
    fn exact(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let s = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(s)
    }

    fn skip(&mut self, n: usize) -> Option<()> {
        let end = self.pos.checked_add(n)?;
        if end > self.data.len() {
            return None;
        }
        self.pos = end;
        Some(())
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

fn fixed_gguf_size(t: u32) -> Option<usize> {
    match t {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn skip_kv_value(c: &mut Cursor, t: u32) -> Result<(), KvFail> {
    if let Some(sz) = fixed_gguf_size(t) {
        return c.skip(sz).ok_or(KvFail::Truncated);
    }
    match t {
        8 => {
            let n = c.rd_u64().ok_or(KvFail::Truncated)?;
            let n = usize::try_from(n).map_err(|_| KvFail::Truncated)?;
            c.skip(n).ok_or(KvFail::Truncated)
        }
        9 => {
            let at = c.rd_u32().ok_or(KvFail::Truncated)?;
            let cnt = c.rd_u64().ok_or(KvFail::Truncated)?;
            if let Some(sz) = fixed_gguf_size(at) {
                let bytes = usize::try_from(cnt)
                    .ok()
                    .and_then(|k| k.checked_mul(sz))
                    .ok_or(KvFail::Truncated)?;
                return c.skip(bytes).ok_or(KvFail::Truncated);
            }
            for _ in 0..cnt {
                skip_kv_value(c, at)?;
            }
            Ok(())
        }
        _ => Err(KvFail::UnknownType),
    }
}

fn parse_kv_value(c: &mut Cursor, t: u32) -> Result<Option<GgufValue>, KvFail> {
    match t {
        0 | 1 | 2 | 3 | 4 | 5 | 10 | 11 => parse_int(c, t).map(Some).ok_or(KvFail::Truncated),
        6 => Ok(Some(GgufValue::Float(f64::from(
            c.rd_f32().ok_or(KvFail::Truncated)?,
        )))),
        7 => Ok(Some(GgufValue::Bool(
            c.rd_u8().ok_or(KvFail::Truncated)? != 0,
        ))),
        8 => {
            let n = c.rd_u64().ok_or(KvFail::Truncated)?;
            let n = usize::try_from(n).map_err(|_| KvFail::Truncated)?;
            let bytes = c.exact(n).ok_or(KvFail::Truncated)?;
            Ok(Some(GgufValue::Str(
                String::from_utf8_lossy(bytes).into_owned(),
            )))
        }
        9 => parse_array(c),
        12 => Ok(Some(GgufValue::Float(
            c.rd_f64().ok_or(KvFail::Truncated)?,
        ))),
        _ => Err(KvFail::UnknownType),
    }
}

fn parse_array(c: &mut Cursor) -> Result<Option<GgufValue>, KvFail> {
    let at = c.rd_u32().ok_or(KvFail::Truncated)?;
    let cnt = c.rd_u64().ok_or(KvFail::Truncated)?;
    if cnt > 256 {
        if let Some(sz) = fixed_gguf_size(at) {
            let bytes = usize::try_from(cnt)
                .ok()
                .and_then(|k| k.checked_mul(sz))
                .ok_or(KvFail::Truncated)?;
            c.skip(bytes).ok_or(KvFail::Truncated)?;
        } else {
            for _ in 0..cnt {
                skip_kv_value(c, at)?;
            }
        }
        return Ok(None);
    }
    let mut arr = Vec::with_capacity(cnt as usize);
    for _ in 0..cnt {
        if let Some(v) = parse_kv_value(c, at)? {
            arr.push(v);
        }
    }
    Ok(Some(GgufValue::Array(arr)))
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

/// 从 GGUF 元数据提取 ctx/层数/专家数/NextN 层数（读不到返回 0）。
pub fn extract_model_info(meta: &BTreeMap<String, GgufValue>) -> ModelInfo {
    let arch = match meta.get("general.architecture") {
        Some(v) if py_truthy(v) => py_str(v),
        _ => {
            return ModelInfo {
                ctx: 0,
                layers: 0,
                experts: 0,
                nextn: 0,
                moe: false,
            };
        }
    };
    let prefix = format!("{arch}.");
    let ctx = g(meta, &[&format!("{prefix}context_length")]);
    let layers = g(meta, &[&format!("{prefix}block_count")]);
    let experts = g(meta, &[&format!("{prefix}expert_count")]);
    let nextn = g(meta, &[&format!("{prefix}nextn_predict_layers")]);
    ModelInfo {
        ctx,
        layers,
        experts,
        nextn,
        moe: experts > 1,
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

/// 路径包含判定（大小写与分隔符归一，杜绝前缀误判）。
pub fn path_in_dir(p: &str, d: &str) -> bool {
    if d.is_empty() {
        return false;
    }
    let p = hammy_engine::utils::normcase_normpath(p).replace('\\', "/");
    let d = hammy_engine::utils::normcase_normpath(d).replace('\\', "/");
    let d = d.trim_end_matches('/');
    p == d || p.starts_with(&format!("{d}/"))
}

fn same_dir(a: &Path, b: &Path) -> bool {
    hammy_engine::utils::normcase_normpath(&a.to_string_lossy())
        == hammy_engine::utils::normcase_normpath(&b.to_string_lossy())
}

/// 模型目录（含子目录）及上一级目录（不越出 root）的 mmproj 投影文件。
pub fn scan_mmprojs(model_path: &Path) -> Vec<String> {
    scan_mmprojs_in(model_path, None)
}

pub fn scan_mmprojs_in(model_path: &Path, root: Option<&Path>) -> Vec<String> {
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
    let at_root = root.is_some_and(|r| same_dir(d, r));
    if !at_root
        && let Some(parent) = d.parent().filter(|p| !p.as_os_str().is_empty())
        && let Ok(rd) = fs::read_dir(parent)
    {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if is_gguf_name(&name) && is_mmproj_name(&name) && e.path().is_file() {
                out.insert(normalize_dir_key(&e.path()));
            }
        }
    }
    let mut out: Vec<String> = out.into_iter().collect();
    out.sort();
    out
}

static RE_TOKEN_SPLIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[^a-zA-Z0-9]+").expect("static regex"));

/// 查找投机解码草稿模型（mtp*.gguf），多个时取体积最小；不越出 root。
pub fn find_draft_model(model_path: &Path) -> Option<PathBuf> {
    find_draft_model_in(model_path, None)
}

pub fn find_draft_model_in(model_path: &Path, root: Option<&Path>) -> Option<PathBuf> {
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
    let at_root = root.is_some_and(|r| same_dir(&dir, r));
    if !at_root
        && let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty())
        && let Ok(rd) = std::fs::read_dir(parent)
    {
        for e in rd.flatten() {
            let p = e.path();
            if is_mtp_file(&p) {
                add(p);
            }
        }
    }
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

#[derive(Default)]
struct ScanCaches {
    last_scan: HashMap<String, (String, Vec<ModelEntry>)>,
}

static SCAN_CACHES: LazyLock<Mutex<ScanCaches>> =
    LazyLock::new(|| Mutex::new(ScanCaches::default()));

static SCAN_RUN_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub fn clear_scan_memory_caches() {
    *SCAN_CACHES.lock().unwrap_or_else(|e| e.into_inner()) = ScanCaches::default();
}

pub fn scan_models_opt(models_dir: &Path, cache_file: &Path, force: bool) -> Vec<ModelEntry> {
    scan_models_impl(models_dir, cache_file, force, 0.0, &scan_full)
}

pub fn scan_models_impl(
    models_dir: &Path,
    cache_file: &Path,
    _force: bool,
    _fp_ttl_sec: f64,
    scan_full_fn: &dyn Fn(&Path) -> Vec<ModelEntry>,
) -> Vec<ModelEntry> {
    let base_key = normalize_dir_key(models_dir);
    let base = PathBuf::from(&base_key);
    if !base.is_dir() {
        return Vec::new();
    }
    let _scan_guard = SCAN_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fp = dir_fingerprint(&base);
    {
        let caches = SCAN_CACHES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((last_fp, models)) = caches.last_scan.get(&base_key)
            && *last_fp == fp
        {
            return models.clone();
        }
    }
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
        let pdir = parent_dir_str(pstr);
        let pdir_key = path_sort_key(&pdir);
        let base_norm_key = path_sort_key(&base_key);
        let pparent_key = (pdir_key != base_norm_key).then(|| path_sort_key(&parent_dir_str(&pdir)));
        let mmprojs: Vec<String> = mmprojs_all
            .iter()
            .filter(|m| {
                path_in_dir(m, &pdir) || {
                    let mdir_key = path_sort_key(&parent_dir_str(m));
                    mdir_key == pdir_key || pparent_key.as_ref() == Some(&mdir_key)
                }
            })
            .cloned()
            .collect();
        let pick_mmproj = pick_mmproj(pstr, &mmprojs);
        let draft = if draft_cache.contains_key(&pdir) {
            draft_cache[&pdir].clone()
        } else {
            let d = find_draft_model_in(Path::new(pstr), Some(&base_norm));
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

    fn str_payload(v: &str) -> Vec<u8> {
        let mut out = (v.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(v.as_bytes());
        out
    }

    fn u32_payload(v: u32) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }

    fn u64_payload(v: u64) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }

    fn gguf_bytes(pairs: &[(&str, u32, Vec<u8>)], version: u32) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(pairs.len() as u64).to_le_bytes());
        for (key, vt, payload) in pairs {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&vt.to_le_bytes());
            out.extend_from_slice(payload);
        }
        out
    }

    fn min_gguf() -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out
    }

    fn info(pairs: &[(&str, GgufValue)]) -> ModelInfo {
        let m: BTreeMap<String, GgufValue> = pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
        extract_model_info(&m)
    }

    fn names_of(models: &[ModelEntry]) -> Vec<String> {
        models.iter().map(|m| m.name.clone()).collect()
    }

    #[test]
    fn extract_model_info_cases() {
        assert_eq!(
            info(&[
                ("general.architecture", Str("qwen2".into())),
                ("qwen2.context_length", Int(131072)),
                ("qwen2.block_count", Int(80)),
                ("qwen2.expert_count", Int(64)),
            ]),
            ModelInfo { ctx: 131072, layers: 80, experts: 64, nextn: 0, moe: true }
        );
        let non_moe = info(&[
            ("general.architecture", Str("qwen2".into())),
            ("qwen2.context_length", Int(8192)),
            ("qwen2.block_count", Int(32)),
            ("qwen2.expert_count", Int(1)),
        ]);
        assert_eq!((non_moe.ctx, non_moe.layers, non_moe.experts, non_moe.moe), (8192, 32, 1, false));
        assert!(!info(&[("llama.expert_count", Int(0))]).moe);
        assert_eq!(extract_model_info(&BTreeMap::new()), ModelInfo { ctx: 0, layers: 0, experts: 0, nextn: 0, moe: false });
        assert_eq!(info(&[("general.architecture", Str("llama".into())), ("llama.context_length", Str("bad".into()))]).ctx, 0);
        assert_eq!(info(&[("general.architecture", Str("llama".into())), ("llama.context_length", Array(vec![Int(32768)]))]).ctx, 0);
    }

    #[test]
    fn read_gguf_meta_valid_and_array_types() {
        let td = tempfile::tempdir().unwrap();
        let mut arr_u32 = u32_payload(4);
        arr_u32.extend_from_slice(&u64_payload(2));
        arr_u32.extend_from_slice(&u32_payload(1));
        arr_u32.extend_from_slice(&u32_payload(2));

        let mut arr_bool = u32_payload(7);
        arr_bool.extend_from_slice(&u64_payload(3));
        arr_bool.extend_from_slice(&[1u8, 0, 1]);

        let p = td.path().join("moe.gguf");
        fs::write(
            &p,
            gguf_bytes(
                &[
                    ("general.name", 8, str_payload("TestMoE")),
                    ("test.array", 9, arr_u32),
                    ("test.bools", 9, arr_bool),
                    ("llama.expert_count", 10, u64_payload(8)),
                    ("llama.context_length", 4, u32_payload(32768)),
                    ("llama.block_count", 4, u32_payload(64)),
                ],
                3,
            ),
        )
        .unwrap();
        let m = read_gguf_meta(&p);
        assert_eq!(m.get("general.name"), Some(&Str("TestMoE".into())));
        assert_eq!(m.get("test.array"), Some(&Array(vec![Int(1), Int(2)])));
        assert_eq!(m.get("test.bools"), Some(&Array(vec![Bool(true), Bool(false), Bool(true)])));
        assert_eq!(m.get("llama.expert_count"), Some(&Int(8)));
        assert_eq!(m.get("llama.context_length"), Some(&Int(32768)));
        assert_eq!(m.get("llama.block_count"), Some(&Int(64)));
    }

    #[test]
    fn read_gguf_meta_rejects_bad_and_tolerates_truncation() {
        let td = tempfile::tempdir().unwrap();
        let bad_ver = td.path().join("bad-ver.gguf");
        fs::write(&bad_ver, gguf_bytes(&[("general.architecture", 8, str_payload("qwen2"))], 5)).unwrap();
        assert!(read_gguf_meta(&bad_ver).is_empty());

        let bad_magic = td.path().join("bad-magic.gguf");
        let mut raw = b"GGUX".to_vec();
        raw.extend_from_slice(&[0u8; 64]);
        fs::write(&bad_magic, raw).unwrap();
        assert!(read_gguf_meta(&bad_magic).is_empty());

        let trunc = td.path().join("trunc.gguf");
        let mut head = gguf_bytes(&[("general.name", 8, str_payload("x"))], 3);
        head[16..24].copy_from_slice(&5u64.to_le_bytes());
        fs::write(&trunc, head).unwrap();
        assert_eq!(read_gguf_meta(&trunc).get("general.name"), Some(&Str("x".into())));

        assert!(read_gguf_meta(Path::new("N:/不存在的文件.gguf")).is_empty());
    }

    #[test]
    fn shards_and_scan_models_listing() {
        assert!(is_first_shard("model.gguf") && is_first_shard("model-00001-of-00003.gguf"));
        assert!(!is_first_shard("model-00002-of-00003.gguf") && !is_first_shard("model-00010-of-00010.gguf"));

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
        fs::write(d.join("model-00002-of-00002.gguf"), gguf_bytes(&[("general.name", 8, str_payload("shard2"))], 3)).unwrap();
        fs::write(d.join("plain.gguf"), gguf_bytes(&[("general.name", 8, str_payload("x"))], 3)).unwrap();
        fs::write(d.join("vision.mmproj-Q4_K_M.gguf"), gguf_bytes(&[("general.name", 8, str_payload("p"))], 3)).unwrap();

        let models = scan_models_impl(d, &d.join("llama_scan_cache.json"), false, 0.0, &scan_full);
        let got: BTreeMap<String, ModelEntry> = models.into_iter().map(|m| (m.name.clone(), m)).collect();
        assert_eq!(got.keys().cloned().collect::<Vec<_>>(), vec!["model.gguf", "plain.gguf"]);
        assert_eq!((got["model.gguf"].ctx, got["model.gguf"].layers, got["model.gguf"].moe, got["model.gguf"].expert_count), (32768, 64, true, 8));
        assert_eq!((got["plain.gguf"].ctx, got["plain.gguf"].moe), (0, false));
    }

    #[test]
    fn scan_cache_hit_persistence_and_new_process() {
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
        assert_eq!((calls.get(), &r1), (1, &r2));
        assert_eq!(names_of(&r1), vec!["m.gguf"]);

        let data: serde_json::Value = serde_json::from_str(&fs::read_to_string(&cache).unwrap()).unwrap();
        assert_eq!(data["dirs"][normalize_dir_key(d).as_str()]["models"][0]["name"], "m.gguf");

        clear_scan_memory_caches();
        let r3 = scan_models_impl(d, &cache, false, 0.0, &scan);
        assert_eq!((calls.get(), names_of(&r3)), (1, vec!["m.gguf".to_string()]));
    }

    #[test]
    fn scan_cache_invalidation_on_add_mtime_size_and_mmproj() {
        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        let p = d.join("a.gguf");
        fs::write(&p, min_gguf()).unwrap();
        let cache = d.join("llama_scan_cache.json");
        let calls = Cell::new(0);
        let scan = |q: &Path| {
            calls.set(calls.get() + 1);
            scan_full(q)
        };
        scan_models_impl(d, &cache, false, 0.0, &scan);
        assert_eq!(calls.get(), 1);

        // mtime 变化
        thread::sleep(Duration::from_millis(60));
        fs::write(&p, min_gguf()).unwrap();
        scan_models_impl(d, &cache, false, 0.0, &scan);
        assert_eq!(calls.get(), 2);

        // size 变化
        let mut bigger = min_gguf();
        bigger.extend_from_slice(&[0u8; 16]);
        fs::write(&p, bigger).unwrap();
        scan_models_impl(d, &cache, false, 0.0, &scan);
        assert_eq!(calls.get(), 3);

        // 新增模型 + 新增 mmproj
        fs::write(d.join("b.gguf"), min_gguf()).unwrap();
        fs::write(d.join("mmproj-BF16.gguf"), min_gguf()).unwrap();
        let r = scan_models_impl(d, &cache, false, 0.0, &scan);
        assert_eq!((calls.get(), r.len()), (4, 2));
        assert_eq!(r[0].mmprojs, vec![d.join("mmproj-BF16.gguf").to_string_lossy().to_string()]);
    }

    #[test]
    fn scan_cache_isolation_and_corrupt_fallback() {
        let td1 = tempfile::tempdir().unwrap();
        let td2 = tempfile::tempdir().unwrap();
        let (d1, d2) = (td1.path(), td2.path());
        fs::write(d1.join("a.gguf"), min_gguf()).unwrap();
        fs::write(d2.join("b.gguf"), min_gguf()).unwrap();
        let (c1, c2) = (d1.join("c.json"), d2.join("c.json"));
        let calls = Cell::new(0);
        let scan = |p: &Path| {
            calls.set(calls.get() + 1);
            scan_full(p)
        };
        scan_models_impl(d1, &c1, false, 0.0, &scan);
        scan_models_impl(d2, &c2, false, 0.0, &scan);
        assert_eq!(names_of(&scan_models_impl(d1, &c1, false, 0.0, &scan)), vec!["a.gguf"]);
        assert_eq!(names_of(&scan_models_impl(d2, &c2, false, 0.0, &scan)), vec!["b.gguf"]);
        assert_eq!(calls.get(), 2);

        for bad in ["{ not json !!", "[1, 2, 3]"] {
            fs::write(&c1, bad).unwrap();
            assert_eq!(names_of(&scan_models_impl(d1, &c1, false, 0.0, &scan_full)), vec!["a.gguf"]);
        }

        let missing_cache = td1.path().join("missing_cache.json");
        assert!(scan_models_impl(&td1.path().join("not-exist"), &missing_cache, false, 0.0, &scan_full).is_empty());
        assert!(!missing_cache.exists());
    }

    #[test]
    fn mmproj_picking_and_subdir_aggregation() {
        assert_eq!(
            pick_mmproj("C:/models/llama.gguf", &["C:/models/mmproj-qwen2.5vl.gguf".into(), "C:/models/mmproj-llama-vl.gguf".into()]),
            "C:/models/mmproj-llama-vl.gguf"
        );
        assert_eq!(pick_mmproj("C:/models/m.gguf", &["b.mmproj.gguf".into(), "a.mmproj.gguf".into()]), "a.mmproj.gguf");
        assert_eq!(pick_mmproj("m.gguf", &[]), "");

        let td = tempfile::tempdir().unwrap();
        let d = td.path();
        fs::create_dir(d.join("sub")).unwrap();
        fs::write(d.join("sub").join("model.gguf"), min_gguf()).unwrap();
        fs::write(d.join("sub").join("mmproj-a.gguf"), min_gguf()).unwrap();
        fs::write(d.join("mmproj-top.gguf"), min_gguf()).unwrap();

        let found = scan_mmprojs(&d.join("sub").join("model.gguf"));
        assert_eq!(found.len(), 2);
        let models = scan_full(d);
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].mmprojs.len(), 2);
        assert!(models[0].pick_mmproj.ends_with("mmproj-top.gguf"));
    }

    #[test]
    fn sha1_and_path_in_dir_sanity() {
        let mut h = Sha1::new();
        h.update(b"ab");
        h.update(b"c");
        assert_eq!(h.hexdigest(), "a9993e364706816aba3e25717850c26c9cd0d89d");

        assert!(path_in_dir("C:\\a\\b.gguf", "C:\\a"));
        assert!(path_in_dir("C:/a/sub/b.gguf", "C:\\a"));
        assert!(path_in_dir("C:\\x.gguf", "C:\\"));
        assert!(!path_in_dir("C:\\abc\\b.gguf", "C:\\a"));
        assert!(!path_in_dir("C:\\a\\b.gguf", ""));
    }
}
