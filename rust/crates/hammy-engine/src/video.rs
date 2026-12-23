//! 视频探测、关键帧抽取（Python `batch_rename/video.py` 对位；ffprobe/ffmpeg argv 与 Python 逐参数一致，mock 单测锁定）。

use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use base64::Engine;
use log::debug;
use md5::{Digest, Md5};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::Config;
use crate::dependencies::FFmpegTools;
use crate::subprocess::{CancelFlag, SubprocessRunner};
use crate::types::Frame;
use crate::utils::{path_stat, safe_float, safe_float_opt, safe_int, safe_int_opt, to_long_path};

// ── 抽帧策略常量 ──
const _NUDGE_SEC: f64 = 0.05; // 逐帧 seek 越过关键帧边界的偏移
const _STAGGER_TARGET_MAX: i64 = 12; // 错位探针每点位目标数上限（含点位本身）
// 按输出顺序重编 pts，避免相邻段 dts 撞同一刻度（低概率竞态）
const _CONCAT_PTS_FIX: &str = ",setpts=N/FRAME_RATE/TB";
// 弱索引容器 + RealMedia：探针/seek 不可靠，抽取走 select 单遍慢速路径
const _SLOW_EXTS: [&str; 9] = [
    ".ts", ".mts", ".m2ts", ".mpg", ".mpeg", ".vob", ".flv", ".rm", ".rmvb",
];
const _RV_EXTS: [&str; 2] = [".rm", ".rmvb"]; // rv 解码器不支持 skip_frame nokey
const _PROBE_WINDOW_HALF_MIN: f64 = 5.0; // 点位分区半径下限（秒）
const _PROBE_WINDOW_HALF_MAX: f64 = 60.0; // 点位分区半径上限
const _KF_MIN_GAP_SEC: f64 = 1.0; // 关键帧最小间隔（去密）

// ── 探针缓存 ──
const _PROBE_CACHE_SCHEMA: i64 = 3; // 缓存结构/算法版本
const _PROBE_FP_CHUNK: u64 = 256 * 1024; // 内容指纹读取的头尾字节数

// ── 子进程超时（秒）──
const _PROBE_META_TIMEOUT_SEC: f64 = 15.0;
pub const _PROBE_KEYFRAMES_TIMEOUT_SEC: f64 = 60.0;
pub const _EXTRACT_FRAME_TIMEOUT_SEC: f64 = 30.0;
const _EXTRACT_CONCAT_TIMEOUT_SEC: f64 = 120.0;
const _EXTRACT_SLOW_TIMEOUT_SEC: f64 = 300.0; // select 单遍整片解码超时

/// 运行上下文：工具路径 + 子进程 runner 注入点。
pub struct VideoCtx<'a> {
    pub tools: &'a FFmpegTools,
    pub runner: &'a dyn SubprocessRunner,
}

// ── 元数据结构（B 层数据契约：字段序 = Python dict 构造序）──

/// Python 对位 `meta["video"]` dict；无视频流时 None。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VideoStream {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub codec: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bit_rate: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pix_fmt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub field_order: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub display_aspect_ratio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_space: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_range: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_transfer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_primaries: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level: Option<i64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AudioStream {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub codec: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channels: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channel_layout: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bit_rate: Option<i64>,
}

/// `_parse_format` 的 meta dict 对位；字段序 = Python 字面量序。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VideoMeta {
    #[serde(default)]
    pub duration: f64,
    #[serde(default)]
    pub start_time: f64,
    #[serde(default)]
    pub creation_time: String,
    #[serde(default)]
    pub size: i64,
    #[serde(default)]
    pub bit_rate: i64,
    #[serde(default)]
    pub format_name: String,
    #[serde(default)]
    pub encoder: String,
    #[serde(default)]
    pub container_title: String,
    #[serde(default, serialize_with = "serialize_video")]
    pub video: Option<VideoStream>,
    #[serde(default)]
    pub audio: Vec<AudioStream>,
    /// AI 二轮分析注入的缩略图时间点（探测阶段恒空串，不序列化）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub thumb_time: String,
}

/// Python 无视频流时输出 `{}`（而非 null）。
fn serialize_video<S>(v: &Option<VideoStream>, s: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match v {
        Some(v) => serde::Serialize::serialize(v, s),
        None => serde_json::Map::new().serialize(s),
    }
}

/// Python 对位 `_parse_frame_rate`："30000/1001" → 29.97。
fn _parse_frame_rate(rate_str: &str) -> f64 {
    if rate_str.is_empty() {
        return 0.0;
    }
    if let Some((num, den)) = rate_str.split_once('/') {
        let d = safe_float(&Value::from(den), 0.0);
        if d != 0.0 {
            safe_float(&Value::from(num), 0.0) / d
        } else {
            0.0
        }
    } else {
        safe_float(&Value::from(rate_str), 0.0)
    }
}

fn get_str(v: Option<&Value>) -> Result<Option<&str>, String> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(other) => Err(format!("expected string, got {other}")),
    }
}

/// Python 对位 `_parse_format`：结构异常 → Err（probe_video 捕获 → meta = {}）。
fn _parse_format(fmt: &Value) -> Result<VideoMeta, String> {
    let fmt_obj = match fmt {
        Value::Object(m) => m,
        Value::Null => &serde_json::Map::new(),
        _ => return Err("format is not a dict".to_string()),
    };
    let mut meta = VideoMeta {
        duration: safe_float(fmt_obj.get("duration").unwrap_or(&Value::Null), 0.0),
        start_time: safe_float(fmt_obj.get("start_time").unwrap_or(&Value::Null), 0.0).max(0.0),
        size: safe_int(fmt_obj.get("size").unwrap_or(&Value::Null), 0),
        bit_rate: safe_int(fmt_obj.get("bit_rate").unwrap_or(&Value::Null), 0),
        format_name: get_str(fmt_obj.get("format_name"))?
            .unwrap_or("")
            .to_string(),
        ..VideoMeta::default()
    };

    let tags = match fmt_obj.get("tags") {
        None => serde_json::Map::new(),
        Some(Value::Object(m)) => m.clone(),
        _ => return Err("tags is not a dict".to_string()),
    };
    let ct = get_str(tags.get("creation_time"))?;
    meta.creation_time = match ct {
        Some(ct) if !ct.is_empty() && !ct.starts_with("0000") => ct.to_string(),
        _ => String::new(),
    };
    meta.encoder = get_str(tags.get("encoder"))?.unwrap_or("").to_string();
    meta.container_title = get_str(tags.get("title"))?.unwrap_or("").to_string();
    Ok(meta)
}

/// Python 对位 `_parse_streams`。结构异常 → Err。
fn _parse_streams(data: &Value) -> Result<(Option<VideoStream>, Vec<AudioStream>), String> {
    let streams: Vec<Value> = match data.get("streams") {
        None => Vec::new(),
        Some(Value::Array(a)) => a.clone(),
        Some(Value::Object(m)) if m.is_empty() => Vec::new(),
        Some(_) => return Err("streams is not a list".to_string()),
    };
    let mut video: Option<VideoStream> = None;
    let mut audio_list: Vec<AudioStream> = Vec::new();

    for stream in &streams {
        let Value::Object(stream) = stream else {
            return Err("stream is not a dict".to_string());
        };
        let codec_type = match get_str(stream.get("codec_type")) {
            Ok(ct) => ct,
            Err(_) => continue,
        };
        if codec_type == Some("video") && video.is_none() {
            let fr = _parse_frame_rate(get_str(stream.get("r_frame_rate"))?.unwrap_or(""));
            video = Some(VideoStream {
                codec: get_str(stream.get("codec_name"))?.map(str::to_string),
                width: safe_int_opt(stream.get("width")),
                height: safe_int_opt(stream.get("height")),
                frame_rate: (fr > 0.0).then_some(fr),
                bit_rate: safe_int_opt(stream.get("bit_rate")),
                pix_fmt: get_str(stream.get("pix_fmt"))?.map(str::to_string),
                profile: get_str(stream.get("profile"))?.map(str::to_string),
                field_order: get_str(stream.get("field_order"))?.map(str::to_string),
                duration: safe_float_opt(stream.get("duration")),
                display_aspect_ratio: get_str(stream.get("display_aspect_ratio"))?
                    .map(str::to_string),
                color_space: get_str(stream.get("color_space"))?.map(str::to_string),
                color_range: get_str(stream.get("color_range"))?.map(str::to_string),
                color_transfer: get_str(stream.get("color_transfer"))?.map(str::to_string),
                color_primaries: get_str(stream.get("color_primaries"))?.map(str::to_string),
                level: safe_int_opt(stream.get("level")),
            });
        } else if codec_type == Some("audio") {
            let language = match stream.get("tags") {
                None => None,
                Some(Value::Object(t)) => get_str(t.get("language"))?.map(str::to_string),
                Some(_) => return Err("tags is not a dict".to_string()),
            };
            audio_list.push(AudioStream {
                codec: get_str(stream.get("codec_name"))?.map(str::to_string),
                channels: safe_int_opt(stream.get("channels")),
                sample_rate: safe_int_opt(stream.get("sample_rate")),
                channel_layout: get_str(stream.get("channel_layout"))?.map(str::to_string),
                language,
                bit_rate: safe_int_opt(stream.get("bit_rate")),
            });
        }
    }
    Ok((video, audio_list))
}

/// Python 对位 `_parse_metadata`。
fn _parse_metadata(data: &Value) -> Result<VideoMeta, String> {
    let format = match data.get("format") {
        None | Some(Value::Null) => &Value::Null,
        Some(v) => v,
    };
    let mut meta = _parse_format(format)?;
    let (video, audio) = _parse_streams(data)?;
    meta.video = video;
    meta.audio = audio;
    Ok(meta)
}

/// Python 对位 `_kf_from_csv_line`：解析 "pts_time,flags" → 关键帧时间戳。
fn _kf_from_csv_line(raw: &[u8]) -> Option<f64> {
    let line = String::from_utf8_lossy(raw);
    let parts: Vec<&str> = line.trim().split(',').collect();
    if parts.len() < 2 || !parts[1].contains('K') {
        return None;
    }
    let pts = parts[0].trim();
    if pts.is_empty() || pts == "N/A" {
        return None;
    }
    let v: f64 = pts.parse().ok()?;
    (v >= 0.0).then_some(v)
}

/// 点位均匀分布：points 个位置（单点位取中点）。
fn _point_positions(duration: f64, points: i64) -> Vec<f64> {
    if points > 1 {
        return (0..points)
            .map(|i| duration * i as f64 / (points - 1) as f64)
            .collect();
    }
    vec![duration / 2.0]
}

/// 点位互斥分区：(点位序号, 位置, lo, hi)；半径 = min(间距/2, 60, max(5, 间距/6))。
fn _point_regions(duration: f64, points: i64) -> Vec<(usize, f64, f64, f64)> {
    let positions = _point_positions(duration, points);
    let spacing = if points > 1 {
        duration / (points - 1) as f64
    } else {
        duration
    };
    let radius = (spacing / 2.0)
        .min(_PROBE_WINDOW_HALF_MAX)
        .min((spacing / 6.0).max(_PROBE_WINDOW_HALF_MIN));
    positions
        .into_iter()
        .enumerate()
        .map(|(i, p)| (i, p, (p - radius).max(0.0), (p + radius).min(duration)))
        .collect()
}

// ── 探针缓存（SQLite probe_kf_cache 表）──

static PROBE_DB_PATH: Mutex<Option<PathBuf>> = Mutex::new(None);
static PROBE_INIT_LOCK: Mutex<()> = Mutex::new(());
static INITIALIZED_PROBE_DBS: LazyLock<Mutex<HashSet<String>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));
const _PROBE_KF_DDL: &str = "CREATE TABLE IF NOT EXISTS probe_kf_cache (
    cache_key TEXT PRIMARY KEY,
    fp TEXT NOT NULL,
    meta_json TEXT NOT NULL,
    key_ts_json TEXT NOT NULL
)";

fn _remove_probe_db_files(path: &Path) {
    let base = path.to_string_lossy();
    for suffix in ["", "-wal", "-shm"] {
        let _ = std::fs::remove_file(to_long_path(Path::new(&format!("{base}{suffix}"))));
    }
}

fn _connect_probe(path: &Path, init_wal: bool) -> rusqlite::Result<rusqlite::Connection> {
    let conn = rusqlite::Connection::open(path)?;
    conn.busy_timeout(std::time::Duration::from_secs(30))?;
    if init_wal {
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
    }
    conn.execute_batch("PRAGMA busy_timeout=5000;")?;
    Ok(conn)
}

fn _open_probe_db(path: &Path) -> rusqlite::Result<rusqlite::Connection> {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(to_long_path(parent));
    }
    let key = path.to_string_lossy().into_owned();
    let _g = PROBE_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut inited = INITIALIZED_PROBE_DBS.lock().unwrap_or_else(|e| e.into_inner());
    let need_init = !path.exists() || !inited.contains(&key);
    match _connect_probe(path, need_init) {
        Ok(conn) => {
            if need_init {
                if conn.execute_batch(_PROBE_KF_DDL).is_err() {
                    drop(conn);
                    inited.remove(&key);
                    _remove_probe_db_files(path);
                    let conn = _connect_probe(path, true)?;
                    conn.execute_batch(_PROBE_KF_DDL)?;
                    inited.insert(key);
                    return Ok(conn);
                }
                inited.insert(key);
            }
            Ok(conn)
        }
        Err(_) => {
            inited.remove(&key);
            _remove_probe_db_files(path);
            let conn = _connect_probe(path, true)?;
            conn.execute_batch(_PROBE_KF_DDL)?;
            inited.insert(key);
            Ok(conn)
        }
    }
}

/// 绑定探针缓存库并清理过期 schema 条目。
pub fn init_probe_cache(path: &str) {
    let p = PathBuf::from(path);
    *PROBE_DB_PATH.lock().unwrap_or_else(|e| e.into_inner()) = Some(p.clone());
    if !p.exists() {
        return;
    }
    if let Ok(conn) = _open_probe_db(&p) {
        let _ = conn.execute(
            "DELETE FROM probe_kf_cache WHERE cache_key NOT LIKE ?1",
            [format!("%:{_PROBE_CACHE_SCHEMA}")],
        );
    }
}

/// 清空关键帧探针缓存表。
pub fn clear_probe_cache() {
    let p = PROBE_DB_PATH.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let Some(p) = p else {
        return;
    };
    if !p.exists() {
        return;
    }
    if let Ok(conn) = _open_probe_db(&p) {
        let _ = conn.execute("DELETE FROM probe_kf_cache", []);
    }
}

/// 成功探针结果写入缓存；meta 存副本，避免调用方后续修改污染条目。
fn _cache_store(video_path: &str, config: &Config, kind: &str, meta: &VideoMeta, key_ts: &[f64]) {
    let Some(p) = PROBE_DB_PATH.lock().unwrap_or_else(|e| e.into_inner()).clone() else {
        return;
    };
    let Some((key, size)) = _cache_key(video_path, config, kind) else {
        return;
    };
    let Some(fp) = _file_fingerprint(video_path, size) else {
        return;
    };
    let (Ok(meta_json), Ok(key_ts_json)) = (serde_json::to_string(meta), serde_json::to_string(key_ts)) else {
        return;
    };
    if let Ok(conn) = _open_probe_db(&p) {
        if let Err(e) = conn.execute(
            "INSERT OR REPLACE INTO probe_kf_cache (cache_key, fp, meta_json, key_ts_json) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![key, fp, meta_json, key_ts_json],
        ) {
            debug!("探针缓存写入失败: {e}");
        }
    }
}

/// 文件头尾各 256KB 的 MD5，用于缓存命中的内容校验。
fn _file_fingerprint(video_path: &str, size: u64) -> Option<String> {
    let mut f = File::open(to_long_path(video_path)).ok()?;
    let mut h = Md5::new();
    let mut buf = vec![0u8; _PROBE_FP_CHUNK as usize];
    let n = f.read(&mut buf).ok()?;
    h.update(&buf[..n]);
    if size > _PROBE_FP_CHUNK {
        f.seek(SeekFrom::Start(size - _PROBE_FP_CHUNK)).ok()?;
        let n = f.read(&mut buf).ok()?;
        h.update(&buf[..n]);
    }
    Some(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// 缓存键：文件大小/mtime + 采样配置 + 探针种类 + schema。
fn _cache_key(video_path: &str, config: &Config, kind: &str) -> Option<(String, u64)> {
    let md = path_stat(video_path).ok()?;
    let mtime = md
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos();
    let key = format!(
        "{}:{}:{}:{}:{}:{}",
        md.len(),
        mtime,
        config.sampling_points,
        config.frames_per_point,
        kind,
        _PROBE_CACHE_SCHEMA
    );
    Some((key, md.len()))
}

/// 命中且内容指纹一致时返回 (meta, key_ts)。
fn _cache_lookup(video_path: &str, config: &Config, kind: &str) -> Option<(VideoMeta, Vec<f64>)> {
    let (key, size) = _cache_key(video_path, config, kind)?;
    let p = PROBE_DB_PATH.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
    if !p.exists() {
        return None;
    }
    let conn = _open_probe_db(&p).ok()?;
    let (cached_fp, meta_json, key_ts_json): (String, String, String) = conn
        .query_row(
            "SELECT fp, meta_json, key_ts_json FROM probe_kf_cache WHERE cache_key = ?1",
            [&key],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .ok()?;
    drop(conn);
    if _file_fingerprint(video_path, size)? != cached_fp {
        return None;
    }
    let meta: VideoMeta = serde_json::from_str(&meta_json).ok()?;
    let key_ts: Vec<f64> = serde_json::from_str(&key_ts_json).ok()?;
    Some((meta, key_ts))
}

/// 一次 ffprobe 读取：`-read_intervals spec` → stdout；失败/取消/非零退出 → None。
fn _probe_csv(
    video_path: &str,
    spec: &str,
    stop: &dyn CancelFlag,
    ctx: &VideoCtx,
) -> Result<Option<Vec<u8>>, String> {
    let cmd = vec![
        ctx.tools.ffprobe.clone(),
        "-v".into(),
        "quiet".into(),
        "-select_streams".into(),
        "v:0".into(),
        "-show_entries".into(),
        "packet=pts_time,flags".into(),
        "-of".into(),
        "csv=p=0".into(),
        "-read_intervals".into(),
        spec.to_string(),
        video_path.to_string(),
    ];
    let (code, stdout, _) = ctx.runner.run(&cmd, _PROBE_KEYFRAMES_TIMEOUT_SEC, stop)?;
    if code != Some(0) {
        return Ok(None);
    }
    Ok(stdout.filter(|s| !s.is_empty()))
}

/// ffprobe 元数据 JSON → VideoMeta；失败/取消返回默认值。
pub fn probe_meta(video_path: &str, stop: &dyn CancelFlag, ctx: &VideoCtx) -> VideoMeta {
    let entries = "format=duration,start_time,size,bit_rate,format_name:\
format_tags=creation_time,title,encoder:\
stream=codec_name,codec_type,width,height,r_frame_rate,\
bit_rate,pix_fmt,profile,field_order,duration,\
display_aspect_ratio,color_space,color_range,color_transfer,\
color_primaries,level,\
sample_rate,channels,channel_layout:\
stream_tags=language";
    let meta_cmd = vec![
        ctx.tools.ffprobe.clone(),
        "-v".into(),
        "quiet".into(),
        "-print_format".into(),
        "json".into(),
        "-show_entries".into(),
        entries.to_string(),
        video_path.to_string(),
    ];
    let Ok((code, stdout, _)) = ctx.runner.run(&meta_cmd, _PROBE_META_TIMEOUT_SEC, stop) else {
        return VideoMeta::default();
    };
    if code != Some(0) {
        return VideoMeta::default();
    }
    let Some(stdout) = stdout.filter(|s| !s.is_empty()) else {
        return VideoMeta::default();
    };
    let data: Value = match serde_json::from_slice(&stdout) {
        Ok(d) => d,
        Err(e) => {
            // Python 仅在 json.loads 失败时记录 debug
            let name = Path::new(video_path)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            debug!("ffprobe 元数据解析失败 ({name}): {e}");
            return VideoMeta::default();
        }
    };
    _parse_metadata(&data).unwrap_or_default()
}

/// CSV 行 → 关键帧 pts（升序去重）。
fn _kf_times(stdout: &[u8]) -> Vec<f64> {
    let mut key_ts: Vec<f64> = Vec::new();
    for raw in stdout.split(|b| *b == b'\n') {
        if raw.is_empty() {
            continue;
        }
        if let Some(v) = _kf_from_csv_line(raw) {
            key_ts.push(v);
        }
    }
    key_ts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    key_ts.dedup_by(|a, b| *a == *b);
    key_ts
}

/// 每点位分区内均匀取 n 个目标并附上点位本身，各读落点 3 包；
/// 返回关键帧内容时间，探针失败返回 None。
pub fn _staggered_keyframe_probe(
    video_path: &str,
    config: &Config,
    stop: &dyn CancelFlag,
    duration: f64,
    start_time: f64,
    ctx: &VideoCtx,
) -> Result<Option<Vec<f64>>, String> {
    let regions = _point_regions(duration, config.sampling_points);
    let n = (_STAGGER_TARGET_MAX - 1).min((config.frames_per_point + 1).max(2));
    let mut targets: Vec<f64> = Vec::new();
    for (_, p, lo, hi) in regions {
        let w = hi - lo;
        targets.push(p);
        if w > 1e-6 {
            targets.extend((0..n).map(|i| lo + w * i as f64 / (n - 1) as f64));
        }
    }
    // 目标按毫秒去重（与 read_intervals 精度一致），坐标换算为容器 pts
    let mut rounded: Vec<f64> = targets
        .iter()
        .map(|t| crate::utils::py_round3(*t))
        .collect();
    rounded.sort_by(|a, b| a.total_cmp(b));
    rounded.dedup();
    let spec = rounded
        .iter()
        .map(|t| format!("{:.3}%+#3", t + start_time))
        .collect::<Vec<_>>()
        .join(",");
    let Some(stdout) = _probe_csv(video_path, &spec, stop, ctx)? else {
        return Ok(None);
    };
    Ok(Some(
        _kf_times(&stdout)
            .into_iter()
            .map(|t| t - start_time)
            .collect(),
    ))
}

/// 点位短读关键帧（内容时间）；探针失败返回 None。
fn _point_key_ts(
    video_path: &str,
    config: &Config,
    stop: &dyn CancelFlag,
    duration: f64,
    start_time: f64,
    ctx: &VideoCtx,
) -> Result<Option<Vec<f64>>, String> {
    let positions = _point_positions(duration, config.sampling_points);
    let spec = positions
        .iter()
        .map(|p| format!("{:.3}%+#3", p + start_time))
        .collect::<Vec<_>>()
        .join(",");
    let Some(stdout) = _probe_csv(video_path, &spec, stop, ctx)? else {
        return Ok(None);
    };
    Ok(Some(
        _kf_times(&stdout)
            .into_iter()
            .map(|t| t - start_time)
            .collect(),
    ))
}

/// 按时间戳抽取单帧：ffmpeg 输出 JPEG 经 stdout 管道返回，失败/取消返回 None。
fn _extract_single_frame(
    video_path: &str,
    ts: f64,
    vf: &str,
    stop: &dyn CancelFlag,
    ctx: &VideoCtx,
) -> Result<Option<Vec<u8>>, String> {
    if stop.is_cancelled() {
        return Ok(None);
    }
    let cmd = vec![
        ctx.tools.ffmpeg.clone(),
        "-y".into(),
        // -ss 为内容相对时间，偏移越过关键帧边界
        "-ss".into(),
        format!("{:.6}", ts + _NUDGE_SEC),
        "-i".into(),
        video_path.to_string(),
        "-vframes".into(),
        "1".into(),
        "-vf".into(),
        vf.to_string(),
        "-pix_fmt".into(),
        "yuvj444p".into(),
        "-q:v".into(),
        "2".into(),
        "-f".into(),
        "image2".into(),
        "pipe:1".into(),
    ];
    let (code, stdout, stderr) = ctx.runner.run(&cmd, _EXTRACT_FRAME_TIMEOUT_SEC, stop)?;
    let name = Path::new(video_path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    if code == Some(0)
        && let Some(stdout) = &stdout
        && stdout.starts_with(&[0xff, 0xd8])
    {
        return Ok(Some(stdout.clone()));
    }
    if let Some(stdout) = &stdout {
        if let Some(stderr) = stderr.filter(|s| !s.is_empty()) {
            let msg: String = stderr.utf8_chunks().map(|c| c.valid()).collect();
            debug!(
                "ffmpeg 抽帧返回异常 ({name}@{ts:.3}s): {}",
                msg.chars().take(200).collect::<String>()
            );
        } else {
            let header: String = stdout[..stdout.len().min(4)]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            debug!(
                "ffmpeg 抽帧输出非 JPEG 或过小 ({name}@{ts:.3}s, size={} bytes, header={header})",
                stdout.len(),
            );
        }
    }
    Ok(None)
}

/// 默认抽帧滤镜：等比缩到长边不超过 frame_max_side。
fn _default_frame_vf(config: &Config) -> String {
    format!(
        "scale=min({}\\,iw):min({}\\,ih):force_original_aspect_ratio=decrease:flags=lanczos",
        config.frame_max_side, config.frame_max_side
    )
}

fn _extract_frame(
    video_path: &str,
    ts: f64,
    point_index: i64,
    config: &Config,
    stop: &dyn CancelFlag,
    frame_vf: Option<&str>,
    ctx: &VideoCtx,
) -> Result<Option<Frame>, String> {
    let vf = frame_vf
        .map(str::to_string)
        .unwrap_or_else(|| _default_frame_vf(config));
    let jpeg = _extract_single_frame(video_path, ts, &vf, stop, ctx)?;
    Ok(jpeg.filter(|j| !j.is_empty()).map(|j| Frame {
        ts,
        b64: base64::engine::general_purpose::STANDARD.encode(j),
        point_index,
    }))
}

/// 帧率 → 帧间隔（未知帧率按 30fps 取 0.033）。Python 对位 `_frame_tau`。
fn _frame_tau(frame_rate: f64) -> f64 {
    if frame_rate > 1.0 {
        1.0 / frame_rate
    } else {
        0.033
    }
}

/// showinfo stderr → 每帧重基 pts（仅解析数值行；N/A 行由数量校验拦截）。
fn _showinfo_pts(stderr: &[u8]) -> Vec<f64> {
    stderr
        .split(|b| *b == b'\n')
        .filter(|l| find_sub(l, 0, b"Parsed_showinfo_").is_some())
        .filter_map(|l| {
            let pos = find_sub(l, 0, b"pts_time:")?;
            let rest = &l[pos + b"pts_time:".len()..];
            let end = rest
                .iter()
                .position(|b| !(b.is_ascii_digit() || *b == b'.' || *b == b'-'))
                .unwrap_or(rest.len());
            std::str::from_utf8(&rest[..end]).ok()?.parse().ok()
        })
        .collect()
}

/// 按 SOI/EOI 魔数切分 image2pipe 串联输出的 JPEG（返回字节区间）。
fn _split_jpegs(data: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while let Some(start) = find_sub(data, i, &[0xff, 0xd8]) {
        let Some(end) = find_sub(data, start, &[0xff, 0xd9]) else {
            break;
        };
        let end = end + 2;
        out.push((start, end));
        i = end;
    }
    out
}

fn find_sub(hay: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    if from >= hay.len() {
        return None;
    }
    hay[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| p + from)
}

/// stderr 末三行摘要（日志用）。
fn _stderr_tail(stderr: Option<&[u8]>) -> String {
    stderr
        .map(|e| {
            let text = String::from_utf8_lossy(e);
            let lines: Vec<&str> = text.lines().rev().take(3).collect();
            lines.iter().rev().copied().collect::<Vec<_>>().join(" | ")
        })
        .unwrap_or_default()
}

/// 配帧数与样本数一致才交付 Frame（点位索引随样本携带），否则 None（调用方拆分重试）；Python 对位 `_pair_samples`。
fn _pair_samples(
    video_path: &str,
    samples: &[(f64, i64)],
    jpegs: &[&[u8]],
    kind: &str,
    stderr: Option<&[u8]>,
) -> Option<Vec<Frame>> {
    if jpegs.len() != samples.len() {
        let name = Path::new(video_path)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        debug!(
            "{kind} 抽帧配帧不齐 ({name}): jpegs={} targets={} stderr={}",
            jpegs.len(),
            samples.len(),
            _stderr_tail(stderr)
        );
        return None;
    }
    Some(
        samples
            .iter()
            .zip(jpegs)
            .map(|((t, pi), j)| Frame {
                ts: *t,
                b64: base64::engine::general_purpose::STANDARD.encode(*j),
                point_index: *pi,
            })
            .collect(),
    )
}

/// segments: [(inpoint, outpoint)] → ffconcat 脚本（NamedTempFile 守卫 drop 即删）。
fn _write_ffconcat_script(
    video_path: &str,
    segments: &[(f64, f64)],
) -> Result<tempfile::NamedTempFile, String> {
    // 单引号转义对位 Python replace("'", "'\\''")
    let safe_path = video_path.replace('\'', "'\\''");
    let mut lines = vec!["ffconcat version 1.0".to_string()];
    for (lo, hi) in segments {
        lines.push(format!("file '{safe_path}'"));
        lines.push(format!("inpoint {lo:.6}"));
        lines.push(format!("outpoint {hi:.6}"));
    }
    let mut f = tempfile::Builder::new()
        .suffix(".ffconcat")
        .tempfile()
        .map_err(|e| e.to_string())?;
    use std::io::Write;
    f.write_all((lines.join("\n") + "\n").as_bytes())
        .map_err(|e| e.to_string())?;
    Ok(f)
}

/// 关键帧点位单进程多段抽取：出帧数与样本一一配对成功才交付，否则 None 回退逐帧。
#[allow(clippy::too_many_arguments)]
fn _extract_frames_concat(
    video_path: &str,
    samples: &[(f64, i64)],
    config: &Config,
    stop: &dyn CancelFlag,
    frame_rate: f64,
    frame_vf: Option<&str>,
    start_time: f64,
    ctx: &VideoCtx,
) -> Result<Option<Vec<Frame>>, String> {
    if stop.is_cancelled() {
        return Ok(None);
    }
    // 脚本内时间 = 相对时间 + start_time（ffconcat 按文件绝对时间定位；
    // inpoint +1ms 使 seek 命中目标关键帧）
    let tau = _frame_tau(frame_rate);
    let epochs: Vec<(f64, f64)> = samples
        .iter()
        .map(|(t, _)| (t + start_time + 0.001, t + start_time + 0.5 * tau))
        .collect();
    let script = _write_ffconcat_script(video_path, &epochs)?;
    let cmd = vec![
        ctx.tools.ffmpeg.clone(),
        "-y".into(),
        "-threads".into(),
        "1".into(),
        "-skip_frame".into(),
        "nokey".into(),
        "-f".into(),
        "concat".into(),
        "-safe".into(),
        "0".into(),
        "-i".into(),
        script.path().to_string_lossy().to_string(),
        "-fps_mode".into(),
        "passthrough".into(),
        "-vf".into(),
        // showinfo 须在 setpts 前：读取重基前原始 pts 供段序恢复
        format!(
            "{},showinfo{}",
            frame_vf
                .map(str::to_string)
                .unwrap_or_else(|| _default_frame_vf(config)),
            _CONCAT_PTS_FIX
        ),
        "-pix_fmt".into(),
        "yuvj444p".into(),
        "-q:v".into(),
        "2".into(),
        "-f".into(),
        "image2pipe".into(),
        "-vcodec".into(),
        "mjpeg".into(),
        "pipe:1".into(),
    ];
    let (code, stdout, stderr) = ctx.runner.run(&cmd, _EXTRACT_CONCAT_TIMEOUT_SEC, stop)?;
    if code != Some(0) {
        return Ok(None);
    }
    let Some(stdout) = stdout.filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let jpeg_ranges = _split_jpegs(&stdout);
    // 开放 GOP HEVC 段边界可能错序：按重基 pts 升序还原段序；缺失/数量/重复 → None 回退
    let pts = _showinfo_pts(stderr.as_deref().unwrap_or(&[]));
    let mut chk = pts.clone();
    chk.sort_by(|a, b| a.total_cmp(b));
    let dup = chk.windows(2).any(|w| w[0] == w[1]);
    if jpeg_ranges.len() != samples.len() || pts.len() != jpeg_ranges.len() || dup {
        debug!(
            "concat 帧序校验失败 ({}): jpegs={} targets={} pts={} stderr={}",
            Path::new(video_path)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default(),
            jpeg_ranges.len(),
            samples.len(),
            pts.len(),
            _stderr_tail(stderr.as_deref())
        );
        return Ok(None);
    }
    let mut order: Vec<usize> = (0..jpeg_ranges.len()).collect();
    order.sort_by(|a, b| pts[*a].total_cmp(&pts[*b]));
    let ordered: Vec<&[u8]> = order
        .iter()
        .map(|&i| {
            let (start, end) = jpeg_ranges[i];
            &stdout[start..end]
        })
        .collect();
    Ok(_pair_samples(
        video_path,
        samples,
        &ordered,
        "concat",
        stderr.as_deref(),
    ))
}

/// 关键帧充足时，均匀采样出 points 个关键帧索引。
fn _anchor_keyframe_indices(n_keyframes: usize, points: i64) -> Vec<usize> {
    let step = if points > 1 {
        (n_keyframes - 1) as f64 / (points - 1) as f64
    } else {
        0.0
    };
    (0..points as usize)
        .map(|i| crate::utils::python_round(i as f64 * step) as usize)
        .collect()
}

/// 候选关键帧按最小间隔过滤（只保留与上一保留项差 > 1s 的）。Python 对位 `_kf_gap_filter`。
fn _kf_gap_filter(cand: &[f64], last: Option<f64>) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::new();
    let mut last = last;
    for t in cand {
        if last.is_none_or(|l| t - l > _KF_MIN_GAP_SEC) {
            out.push(*t);
            last = Some(*t);
        }
    }
    out
}

/// 采样选帧（点位互斥分区语义）：分区内按 per_point 取样，无关键帧分区跳过（高 GOP ≈ 画面变化少，不补普通帧）；跨分区去重 + 全局 1s 最小间隔；Python 对位 `select_point_samples`。
pub fn select_point_samples(
    duration: f64,
    key_ts: &[f64],
    points: i64,
    per_point: i64,
) -> Vec<(f64, i64)> {
    if duration <= 0.0 {
        if key_ts.is_empty() {
            return vec![(0.0, 0)];
        }
        let filtered = _kf_gap_filter(key_ts, None);
        if (filtered.len() as i64) < points {
            return filtered
                .into_iter()
                .enumerate()
                .map(|(i, t)| (t, i as i64))
                .collect();
        }
        return _anchor_keyframe_indices(filtered.len(), points)
            .into_iter()
            .enumerate()
            .map(|(r, i)| (filtered[i], r as i64))
            .collect();
    }
    let regions = _point_regions(duration, points);
    let mut out: Vec<(f64, i64)> = Vec::new();
    let mut seen: Vec<f64> = Vec::new();
    let mut last_kf: Option<f64> = None;
    for (pi, p, lo, hi) in regions {
        // 边界帧不重复使用
        let mut near: Vec<f64> = key_ts
            .iter()
            .copied()
            .filter(|t| *t >= lo && *t <= hi && !seen.contains(t))
            .collect();
        if !near.is_empty() {
            near = _kf_gap_filter(&near, last_kf);
        }
        if near.is_empty() {
            continue; // 分区内无关键帧：跳过
        }
        let chosen: Vec<f64> = if (near.len() as i64) <= per_point {
            near.clone()
        } else if per_point == 1 {
            // Python min 平局取第一个
            vec![
                *near
                    .iter()
                    .min_by(|a, b| {
                        (*a - p)
                            .abs()
                            .partial_cmp(&(*b - p).abs())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap(),
            ]
        } else {
            _anchor_keyframe_indices(near.len(), per_point)
                .into_iter()
                .map(|i| near[i])
                .collect()
        };
        seen.extend(chosen.iter().copied());
        out.extend(chosen.iter().map(|t| (*t, pi as i64)));
        last_kf = Some(chosen.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    }
    out
}

/// concat 抽帧；配帧不齐则对半重试，单段才退逐帧。Python 对位 `_extract_frames_resilient`。
#[allow(clippy::too_many_arguments)]
fn _extract_frames_resilient(
    video_path: &str,
    samples: &[(f64, i64)],
    config: &Config,
    stop: &dyn CancelFlag,
    frame_rate: f64,
    frame_vf: Option<&str>,
    start_time: f64,
    ctx: &VideoCtx,
) -> Result<Vec<Frame>, String> {
    if stop.is_cancelled() || samples.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(frames) = _extract_frames_concat(
        video_path, samples, config, stop, frame_rate, frame_vf, start_time, ctx,
    )? {
        return Ok(frames);
    }
    if samples.len() == 1 {
        let (t, pi) = samples[0];
        return Ok(
            _extract_frame(video_path, t, pi, config, stop, frame_vf, ctx)?
                .into_iter()
                .collect(),
        );
    }
    let mid = samples.len() / 2;
    let mut frames = _extract_frames_resilient(
        video_path,
        &samples[..mid],
        config,
        stop,
        frame_rate,
        frame_vf,
        start_time,
        ctx,
    )?;
    frames.extend(_extract_frames_resilient(
        video_path,
        &samples[mid..],
        config,
        stop,
        frame_rate,
        frame_vf,
        start_time,
        ctx,
    )?);
    Ok(frames)
}

/// Python 对位 `meta.get("duration") or (meta.get("video") or {}).get("duration") or 0.0`。
fn _meta_duration(meta: &VideoMeta) -> f64 {
    if meta.duration != 0.0 {
        meta.duration
    } else {
        meta.video.as_ref().and_then(|v| v.duration).unwrap_or(0.0)
    }
}

// ── 慢速路径（弱索引容器 + RealMedia）──

/// 弱索引容器后缀判定。
fn _ext_of(path: &str) -> Option<String> {
    Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{}", e.to_lowercase()))
}

fn _is_slow_container(path: &str) -> bool {
    _ext_of(path).is_some_and(|ext| _SLOW_EXTS.contains(&ext.as_str()))
}

fn _is_rv(path: &str) -> bool {
    _ext_of(path).is_some_and(|ext| _RV_EXTS.contains(&ext.as_str()))
}

/// nokey 解码读 I 帧内容时间（showinfo pts 为解码输出基；帧丢弃至空设备）。
fn _key_ts_nokey_decode(
    video_path: &str,
    stop: &dyn CancelFlag,
    ctx: &VideoCtx,
) -> Result<Option<Vec<f64>>, String> {
    let devnull = if cfg!(windows) { "nul" } else { "/dev/null" };
    let cmd = vec![
        ctx.tools.ffmpeg.clone(),
        "-v".into(),
        "info".into(),
        "-skip_frame".into(),
        "nokey".into(),
        "-i".into(),
        video_path.to_string(),
        "-vf".into(),
        "showinfo".into(),
        "-f".into(),
        "rawvideo".into(),
        "-vcodec".into(),
        "rawvideo".into(),
        devnull.to_string(),
    ];
    let (code, _, stderr) = ctx.runner.run(&cmd, _PROBE_KEYFRAMES_TIMEOUT_SEC, stop)?;
    if code != Some(0) {
        return Ok(None);
    }
    let mut ts = _showinfo_pts(stderr.as_deref().unwrap_or(&[]));
    ts.sort_by(|a, b| a.total_cmp(b));
    ts.dedup();
    Ok(if ts.is_empty() { None } else { Some(ts) })
}

/// rm/rmvb 包扫描关键帧（容器 pts，毫秒网格精确）。
fn _key_ts_packet_scan(
    video_path: &str,
    stop: &dyn CancelFlag,
    ctx: &VideoCtx,
) -> Result<Option<Vec<f64>>, String> {
    let cmd = vec![
        ctx.tools.ffprobe.clone(),
        "-v".into(),
        "quiet".into(),
        "-select_streams".into(),
        "v:0".into(),
        "-show_entries".into(),
        "packet=pts_time,flags".into(),
        "-of".into(),
        "csv=p=0".into(),
        video_path.to_string(),
    ];
    let (code, stdout, _) = ctx.runner.run(&cmd, _PROBE_KEYFRAMES_TIMEOUT_SEC, stop)?;
    if code != Some(0) {
        return Ok(None);
    }
    let mut ts: Vec<f64> = stdout
        .unwrap_or_default()
        .split(|b| *b == b'\n')
        .filter_map(_kf_from_csv_line)
        .collect();
    ts.sort_by(|a, b| a.total_cmp(b));
    ts.dedup();
    Ok(if ts.is_empty() { None } else { Some(ts) })
}

/// 慢速路径关键帧（内容时间）：包扫描为主，非 rv 失败回退 nokey 解码。
fn _key_ts_slow(
    video_path: &str,
    stop: &dyn CancelFlag,
    ctx: &VideoCtx,
    start_time: f64,
) -> Result<Option<Vec<f64>>, String> {
    if let Some(ts) = _key_ts_packet_scan(video_path, stop, ctx)? {
        return Ok(Some(
            ts.iter()
                .map(|t| crate::utils::py_round3(t - start_time))
                .collect(),
        ));
    }
    if _is_rv(video_path) {
        return Ok(None);
    }
    _key_ts_nokey_decode(video_path, stop, ctx)
}

/// select 单遍解码抽帧；非 rv 跳过非关键帧解码。
fn _extract_frames_select(
    video_path: &str,
    samples: &[(f64, i64)],
    config: &Config,
    stop: &dyn CancelFlag,
    frame_rate: f64,
    frame_vf: Option<&str>,
    ctx: &VideoCtx,
) -> Result<Option<Vec<Frame>>, String> {
    if stop.is_cancelled() {
        return Ok(None);
    }
    let tau = _frame_tau(frame_rate);
    let exprs: Vec<String> = samples
        .iter()
        .map(|(t, _)| format!("gte(t\\,{:.6})*lt(t\\,{:.6})", t - 0.001, t + 0.5 * tau))
        .collect();
    let vf = format!(
        "select='{}',{}",
        exprs.join("+"),
        frame_vf
            .map(str::to_string)
            .unwrap_or_else(|| _default_frame_vf(config)),
    );
    let mut cmd = vec![ctx.tools.ffmpeg.clone(), "-y".into()];
    if !_is_rv(video_path) {
        cmd.extend(["-skip_frame".into(), "nokey".into()]);
    }
    cmd.extend([
        "-i".into(),
        video_path.to_string(),
        "-vf".into(),
        vf,
        "-fps_mode".into(),
        "passthrough".into(),
        "-pix_fmt".into(),
        "yuvj444p".into(),
        "-q:v".into(),
        "2".into(),
        "-f".into(),
        "image2pipe".into(),
        "-vcodec".into(),
        "mjpeg".into(),
        "pipe:1".into(),
    ]);
    let (code, stdout, stderr) = ctx.runner.run(&cmd, _EXTRACT_SLOW_TIMEOUT_SEC, stop)?;
    let (Some(0), Some(stdout)) = (code, stdout.filter(|s| !s.is_empty())) else {
        debug!(
            "select 抽帧失败 ({}): rc={} stderr={}",
            Path::new(video_path)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default(),
            code.map_or_else(|| "None".to_string(), |c| c.to_string()),
            _stderr_tail(stderr.as_deref())
        );
        return Ok(None);
    };
    let jpeg_ranges = _split_jpegs(&stdout);
    let jpegs: Vec<&[u8]> = jpeg_ranges
        .iter()
        .map(|&(start, end)| &stdout[start..end])
        .collect();
    Ok(_pair_samples(
        video_path,
        samples,
        &jpegs,
        "select",
        stderr.as_deref(),
    ))
}

/// 弱索引容器/RealMedia：慢速关键帧发现 + select 单遍抽取。
fn _probe_and_extract_slow(
    video_path: &str,
    config: &Config,
    stop: &dyn CancelFlag,
    frame_vf: Option<&str>,
    per_point: i64,
    ctx: &VideoCtx,
) -> Result<(VideoMeta, Vec<Frame>), String> {
    let (meta, key_ts) = match _cache_lookup(video_path, config, "direct") {
        Some(cached) => cached,
        None => {
            let meta = probe_meta(video_path, stop, ctx);
            if stop.is_cancelled() || meta == VideoMeta::default() {
                return Ok((meta, Vec::new()));
            }
            let duration = _meta_duration(&meta);
            let key_ts = if duration > 0.0 {
                _key_ts_slow(video_path, stop, ctx, meta.start_time)?
            } else {
                None
            };
            if stop.is_cancelled() {
                return Ok((meta, Vec::new()));
            }
            if let Some(ts) = &key_ts
                && meta != VideoMeta::default()
            {
                _cache_store(video_path, config, "direct", &meta, ts);
            }
            (meta, key_ts.unwrap_or_default())
        }
    };
    let duration = _meta_duration(&meta);
    let samples = if duration <= 0.0 {
        vec![(0.0, 0)]
    } else {
        select_point_samples(duration, &key_ts, config.sampling_points, per_point)
    };
    let frame_rate = meta
        .video
        .as_ref()
        .and_then(|v| v.frame_rate)
        .unwrap_or(0.0);
    let name = Path::new(video_path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    debug!(
        "[slow] {name}: 关键帧×{}，select ×{}",
        key_ts.len(),
        samples.len()
    );
    let mut frames = _extract_frames_select(
        video_path, &samples, config, stop, frame_rate, frame_vf, ctx,
    )?
    .unwrap_or_default();
    if !stop.is_cancelled() {
        frames = crate::preprocess::preprocess_frames(frames);
    }
    Ok((meta, frames))
}

/// 错位短读探针 → 选点 → 分块 concat 抽取。
fn _probe_and_extract_direct(
    video_path: &str,
    config: &Config,
    stop: &dyn CancelFlag,
    frame_vf: Option<&str>,
    ctx: &VideoCtx,
) -> Result<(VideoMeta, Vec<Frame>), String> {
    let (meta, key_ts) = match _cache_lookup(video_path, config, "direct") {
        Some(cached) => cached,
        None => {
            let meta = probe_meta(video_path, stop, ctx);
            if stop.is_cancelled() {
                return Ok((meta, Vec::new()));
            }
            let duration = _meta_duration(&meta);
            let key_ts = if duration > 0.0 {
                _staggered_keyframe_probe(video_path, config, stop, duration, meta.start_time, ctx)?
            } else {
                None
            };
            if stop.is_cancelled() {
                return Ok((meta, Vec::new()));
            }
            if let Some(ts) = &key_ts
                && meta != VideoMeta::default()
            {
                _cache_store(video_path, config, "direct", &meta, ts);
            }
            (meta, key_ts.unwrap_or_default())
        }
    };
    let duration = _meta_duration(&meta);
    let samples = if duration <= 0.0 {
        vec![(0.0, 0)]
    } else {
        select_point_samples(
            duration,
            &key_ts,
            config.sampling_points,
            config.frames_per_point,
        )
    };
    let frame_rate = meta
        .video
        .as_ref()
        .and_then(|v| v.frame_rate)
        .unwrap_or(0.0);
    let name = Path::new(video_path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    debug!("[direct] {name}: 错位探针完成，concat ×{}", samples.len());
    let mut frames = _extract_frames_resilient(
        video_path,
        &samples,
        config,
        stop,
        frame_rate,
        frame_vf,
        meta.start_time,
        ctx,
    )?;
    if !stop.is_cancelled() {
        frames = crate::preprocess::preprocess_frames(frames);
    }
    Ok((meta, frames))
}

/// Tagger 点位短读：每点位读落点关键帧，作为该点位样本。
pub fn probe_and_extract_point_keyframes(
    video_path: &str,
    config: &Config,
    stop: &dyn CancelFlag,
    frame_vf: Option<&str>,
    ctx: &VideoCtx,
) -> Result<(VideoMeta, Vec<Frame>), String> {
    if stop.is_cancelled() || ctx.tools.ffprobe.is_empty() || ctx.tools.ffmpeg.is_empty() {
        return Ok((VideoMeta::default(), Vec::new()));
    }
    if _is_slow_container(video_path) {
        return _probe_and_extract_slow(video_path, config, stop, frame_vf, 1, ctx);
    }
    let (meta, key_ts) = match _cache_lookup(video_path, config, "point") {
        Some(cached) => cached,
        None => {
            let meta = probe_meta(video_path, stop, ctx);
            if stop.is_cancelled() {
                return Ok((meta, Vec::new()));
            }
            let duration = _meta_duration(&meta);
            if duration <= 0.0 {
                return probe_and_extract_keyframes(video_path, config, stop, frame_vf, ctx);
            }
            let key_ts = _point_key_ts(video_path, config, stop, duration, meta.start_time, ctx)?;
            if stop.is_cancelled() {
                return Ok((meta, Vec::new()));
            }
            if let Some(ts) = &key_ts
                && meta != VideoMeta::default()
            {
                _cache_store(video_path, config, "point", &meta, ts);
            }
            (meta, key_ts.unwrap_or_default())
        }
    };
    let positions = _point_positions(_meta_duration(&meta), config.sampling_points);
    // 关键帧归到最近点位，供同点去重与每点取帧
    let samples: Vec<(f64, i64)> = key_ts
        .iter()
        .map(|t| {
            let pi = positions
                .iter()
                .enumerate()
                .min_by(|a, b| {
                    (*a.1 - t)
                        .abs()
                        .partial_cmp(&(*b.1 - t).abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i)
                .unwrap_or(0) as i64;
            (*t, pi)
        })
        .collect();
    let frame_rate = meta
        .video
        .as_ref()
        .and_then(|v| v.frame_rate)
        .unwrap_or(0.0);
    let mut frames = _extract_frames_resilient(
        video_path,
        &samples,
        config,
        stop,
        frame_rate,
        frame_vf,
        meta.start_time,
        ctx,
    )?;
    if !stop.is_cancelled() {
        frames = crate::preprocess::preprocess_frames(frames);
    }
    Ok((meta, frames))
}

/// 探测视频元数据 + 关键帧 → 选点 → 抽帧 → 预处理（黑帧/纯色剔除、黑边裁剪、同点位去重）后返回。
pub fn probe_and_extract_keyframes(
    video_path: &str,
    config: &Config,
    stop: &dyn CancelFlag,
    frame_vf: Option<&str>,
    ctx: &VideoCtx,
) -> Result<(VideoMeta, Vec<Frame>), String> {
    if stop.is_cancelled() {
        return Ok((VideoMeta::default(), Vec::new()));
    }
    if ctx.tools.ffprobe.is_empty() || ctx.tools.ffmpeg.is_empty() {
        log::error!(
            "ffmpeg/ffprobe 不可用（依赖未加载或未安装），无法处理视频。请先调用 ensure_dependencies() 或安装 ffmpeg。"
        );
        return Ok((VideoMeta::default(), Vec::new()));
    }
    if _is_slow_container(video_path) {
        return _probe_and_extract_slow(
            video_path,
            config,
            stop,
            frame_vf,
            config.frames_per_point,
            ctx,
        );
    }
    _probe_and_extract_direct(video_path, config, stop, frame_vf, ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::{Arc, Mutex};

    type RunFn = Box<
        dyn Fn(&[String], f64) -> Result<(Option<i32>, Option<Vec<u8>>, Option<Vec<u8>>), String>
            + Send
            + Sync,
    >;

    struct MockRunner {
        f: RunFn,
        calls: Mutex<Vec<(Vec<String>, f64)>>,
    }

    impl MockRunner {
        fn new(f: RunFn) -> Self {
            Self {
                f,
                calls: Mutex::new(Vec::new()),
            }
        }
        fn fixed(out: Vec<u8>) -> Self {
            Self::new(Box::new(move |_, _| {
                Ok((Some(0), Some(out.clone()), Some(Vec::new())))
            }))
        }
    }

    impl SubprocessRunner for MockRunner {
        fn run(
            &self,
            cmd: &[String],
            timeout: f64,
            _cancel: &dyn CancelFlag,
        ) -> Result<(Option<i32>, Option<Vec<u8>>, Option<Vec<u8>>), String> {
            self.calls.lock().unwrap().push((cmd.to_vec(), timeout));
            (self.f)(cmd, timeout)
        }
    }

    fn ctx<'a>(tools: &'a FFmpegTools, runner: &'a MockRunner) -> VideoCtx<'a> {
        VideoCtx { tools, runner }
    }

    fn empty_tools() -> FFmpegTools {
        FFmpegTools::default()
    }

    // ═══ TestParseFormatCreationTime ═══

    #[test]
    fn microseconds_preserved() {
        let meta =
            _parse_format(&json!({"tags": {"creation_time": "2023-06-01T10:00:00.000000Z"}}))
                .unwrap();
        assert_eq!(meta.creation_time, "2023-06-01T10:00:00.000000Z");
    }

    #[test]
    fn no_microseconds_preserved() {
        let meta =
            _parse_format(&json!({"tags": {"creation_time": "2023-06-01T10:00:00Z"}})).unwrap();
        assert_eq!(meta.creation_time, "2023-06-01T10:00:00Z");
    }

    #[test]
    fn zero_placeholder_filtered() {
        let meta =
            _parse_format(&json!({"tags": {"creation_time": "0000-00-00T00:00:00.000000Z"}}))
                .unwrap();
        assert_eq!(meta.creation_time, "");
    }

    #[test]
    fn empty_tags() {
        let meta = _parse_format(&json!({"tags": {}})).unwrap();
        assert_eq!(meta.creation_time, "");
    }

    // ═══ TestParseFrameRate ═══

    #[test]
    fn fraction() {
        assert!((_parse_frame_rate("30000/1001") - 29.97).abs() < 1e-2);
    }

    #[test]
    fn plain() {
        assert_eq!(_parse_frame_rate("25"), 25.0);
    }

    #[test]
    fn empty() {
        assert_eq!(_parse_frame_rate(""), 0.0);
    }

    #[test]
    fn zero_denominator() {
        assert_eq!(_parse_frame_rate("0/0"), 0.0);
    }

    // ═══ TestAnchorIndices ═══

    #[test]
    fn anchor_indices() {
        assert_eq!(_anchor_keyframe_indices(100, 5), vec![0, 25, 50, 74, 99]);
    }

    #[test]
    fn anchor_indices_two() {
        assert_eq!(_anchor_keyframe_indices(4, 2), vec![0, 3]);
    }

    // ═══ TestKfFromCsvLine ═══

    #[test]
    fn keyframe() {
        assert_eq!(_kf_from_csv_line(b"1.234567,K_"), Some(1.234567));
    }

    #[test]
    fn non_keyframe() {
        assert_eq!(_kf_from_csv_line(b"1.234567,__"), None);
    }

    #[test]
    fn invalid_lines() {
        assert_eq!(_kf_from_csv_line(b"N/A,K"), None);
        assert_eq!(_kf_from_csv_line(b"abc,K"), None);
        assert_eq!(_kf_from_csv_line(b"1.0"), None);
        assert_eq!(_kf_from_csv_line(b"-0.5,K"), None);
    }

    // ═══ 探针短读 ═══

    #[test]
    fn kf_times_parses_and_dedups() {
        assert_eq!(
            _kf_times(b"1.0,K_\n2.0,__\n3.0,K_\n1.0,K_\n"),
            vec![1.0, 3.0]
        );
    }

    #[test]
    fn probe_csv_cancel_returns_none() {
        let tools = empty_tools();
        let runner = MockRunner::new(Box::new(|_, _| Ok((None, None, None))));
        let out = _probe_csv(
            "Z:\\a.mkv",
            "0.000%+#3",
            &crate::similarity::AtomicCancel::new(),
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert_eq!(out, None);
    }

    #[test]
    fn probe_csv_nonzero_exit_returns_none() {
        let tools = empty_tools();
        let runner = MockRunner::new(Box::new(|_, _| {
            Ok((Some(1), Some(b"1.0,K_\n".to_vec()), None))
        }));
        let out = _probe_csv(
            "Z:\\a.mkv",
            "0.000%+#3",
            &crate::similarity::AtomicCancel::new(),
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert_eq!(out, None);
    }

    #[test]
    fn staggered_probe_targets_and_start_time_shift() {
        let tools = empty_tools();
        let runner = MockRunner::fixed(b"101.442,K_\n151.442,K_\n".to_vec());
        let cfg = routing_cfg(2, 3); // 每点位 n=4 个目标
        let kf = _staggered_keyframe_probe(
            "Z:\\a.ts",
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            100.0,
            1.442,
            &ctx(&tools, &runner),
        )
        .unwrap()
        .unwrap();
        assert_eq!(kf, vec![100.0, 150.0]);
        let calls = runner.calls.lock().unwrap();
        let cmd = &calls[0].0;
        let idx = cmd.iter().position(|c| c == "-read_intervals").unwrap();
        let spec = &cmd[idx + 1];
        // 2 分区 × 4 目标，坐标换算为容器 pts
        assert_eq!(spec.split(',').count(), 8);
        assert!(spec.starts_with("1.442%+#3"));
        assert!(spec.ends_with("101.442%+#3"));
    }

    #[test]
    fn point_probe_uses_sampling_points() {
        let tools = empty_tools();
        let runner = MockRunner::fixed(b"1.0,K_\n50.0,K_\n".to_vec());
        let cfg = routing_cfg(5, 1);
        let kf = _point_key_ts(
            "Z:\\a.mkv",
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            100.0,
            0.0,
            &ctx(&tools, &runner),
        )
        .unwrap()
        .unwrap();
        assert_eq!(kf, vec![1.0, 50.0]);
        let calls = runner.calls.lock().unwrap();
        let cmd = &calls[0].0;
        let idx = cmd.iter().position(|c| c == "-read_intervals").unwrap();
        assert_eq!(cmd[idx + 1].split(',').count(), 5);
    }

    #[test]
    fn staggered_probe_includes_point_itself() {
        // 每点一帧时点位本身必须被探测，否则取到的是分区边缘关键帧
        let tools = empty_tools();
        let runner = MockRunner::fixed(Vec::new());
        let cfg = routing_cfg(7, 1);
        let _ = _staggered_keyframe_probe(
            "Z:\\a.ts",
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            3600.0,
            1.442,
            &ctx(&tools, &runner),
        )
        .unwrap();
        let calls = runner.calls.lock().unwrap();
        let cmd = &calls[0].0;
        let idx = cmd.iter().position(|c| c == "-read_intervals").unwrap();
        let targets: Vec<f64> = cmd[idx + 1]
            .split(',')
            .filter_map(|s| s.strip_suffix("%+#3"))
            .filter_map(|v| v.parse().ok())
            .collect();
        for p in _point_positions(3600.0, 7) {
            // 点位换算为容器 pts
            assert!(
                targets.iter().any(|t| (*t - 1.442 - p).abs() < 5e-4),
                "point {p} missing in {targets:?}"
            );
        }
        // 5 个内部点位各 3 个目标 + 两端点位各 2 个（点位与端点重合已去重）
        assert_eq!(targets.len(), 19);
    }

    // ═══ TestSelectPointSamples（Python tests/test_point_samples.py 直译）═══

    fn round3(v: &[(f64, i64)]) -> Vec<(f64, i64)> {
        v.iter()
            .map(|(t, pi)| ((t * 1000.0).round() / 1000.0, *pi))
            .collect()
    }

    #[test]
    fn window_sampling_with_point_index() {
        let s = select_point_samples(100.0, &[1.0, 24.9, 51.0, 99.0], 5, 1);
        assert_eq!(s, vec![(1.0, 0), (24.9, 1), (51.0, 2), (99.0, 4)]);
    }

    #[test]
    fn empty_window_skipped() {
        let s = select_point_samples(100.0, &[1.0, 24.9, 51.0, 99.0], 5, 1);
        assert!(!s.iter().any(|(_, pi)| *pi == 3));
    }

    #[test]
    fn per_point_one_takes_nearest() {
        let s = select_point_samples(100.0, &[45.0, 53.0], 3, 1);
        assert_eq!(round3(&s), vec![(53.0, 1)]);
    }

    #[test]
    fn per_point_multi_uses_anchors() {
        let s = select_point_samples(100.0, &[45.0, 46.5, 53.5, 55.0], 3, 2);
        assert_eq!(round3(&s), vec![(45.0, 1), (55.0, 1)]);
    }

    #[test]
    fn boundary_belongs_to_later_point() {
        let s = select_point_samples(10.0, &[10.0], 3, 1);
        assert_eq!(s, vec![(10.0, 2)]);
    }

    #[test]
    fn dense_keyframes_stay_chronological() {
        let kf: Vec<f64> = (0..60).step_by(2).map(|t| t as f64).collect();
        let s = select_point_samples(60.0, &kf, 10, 2);
        let ts: Vec<f64> = s.iter().map(|(t, _)| *t).collect();
        let points: Vec<i64> = s.iter().map(|(_, pi)| *pi).collect();
        assert_eq!(ts, {
            let mut v = ts.clone();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v
        });
        assert_eq!(points.clone(), {
            let mut v = points.clone();
            v.sort();
            v
        });
        assert_eq!(
            points
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            10
        );
    }

    #[test]
    fn no_keyframes_skips_all() {
        assert_eq!(
            select_point_samples(8.0, &[], 5, 1),
            Vec::<(f64, i64)>::new()
        );
    }

    #[test]
    fn keyframes_outside_regions_skipped() {
        assert_eq!(
            select_point_samples(100.0, &[50.0], 2, 1),
            Vec::<(f64, i64)>::new()
        );
    }

    #[test]
    fn invariant_ascending_and_monotonic() {
        let s = select_point_samples(90.0, &[2.0, 30.5, 60.0, 60.9, 89.0], 4, 1);
        let ts: Vec<f64> = s.iter().map(|(t, _)| *t).collect();
        let pis: Vec<i64> = s.iter().map(|(_, pi)| *pi).collect();
        assert_eq!(ts, {
            let mut v = ts.clone();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v
        });
        assert_eq!(pis, {
            let mut v = pis.clone();
            v.sort();
            v
        });
    }

    #[test]
    fn nonpositive_duration_fallbacks() {
        assert_eq!(select_point_samples(0.0, &[], 5, 1), vec![(0.0, 0)]);
        // 间隔恰 1.0s 不满足 > 1.0 → 稀疏只留首帧
        assert_eq!(
            select_point_samples(-1.0, &[1.0, 2.0], 5, 1),
            vec![(1.0, 0)]
        );
        // 间隔恰 1.0s 不满足 > 1.0 → 稀疏为 [0,2,4,6]；≥ points → 锚点取 3
        let s = select_point_samples(0.0, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 1);
        assert_eq!(s, vec![(0.0, 0), (4.0, 1), (6.0, 2)]);
    }

    // ═══ TestFrameTau ═══

    #[test]
    fn frame_tau() {
        assert!((_frame_tau(29.97) - 1.0 / 29.97).abs() < 1e-12);
        assert_eq!(_frame_tau(0.0), 0.033);
        assert_eq!(_frame_tau(1.0), 0.033);
    }

    // ═══ 元数据探针 ═══

    #[test]
    fn probe_meta_parses_json() {
        let meta_json = serde_json::to_vec(&json!(
            {"format": {"duration": "90.0", "format_name": "matroska"}}
        ))
        .unwrap();
        let tools = empty_tools();
        let runner = MockRunner::fixed(meta_json);
        let meta = probe_meta(
            "Z:\\a.mkv",
            &crate::similarity::AtomicCancel::new(),
            &ctx(&tools, &runner),
        );
        assert_eq!(meta.duration, 90.0);
        assert_eq!(runner.calls.lock().unwrap().len(), 1);
    }

    #[test]
    fn probe_meta_nonzero_exit_returns_default() {
        let tools = empty_tools();
        let runner = MockRunner::new(Box::new(|_, _| Ok((Some(1), Some(b"{}".to_vec()), None))));
        let meta = probe_meta(
            "Z:\\a.mkv",
            &crate::similarity::AtomicCancel::new(),
            &ctx(&tools, &runner),
        );
        assert_eq!(meta, VideoMeta::default());
    }

    // ── cmd 构造 C 层锁定（与 Python argv 逐参数 diff）──

    #[test]
    fn extract_single_frame_cmd() {
        let tools = empty_tools();
        let runner = MockRunner::fixed(b"\xff\xd8fake".to_vec());
        let cfg = Config::default();
        let f = _extract_frame(
            "Z:\\v.mp4",
            12.5,
            2,
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            None,
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert!(f.is_some());
        let f = f.unwrap();
        assert_eq!(f.point_index, 2);
        let calls = runner.calls.lock().unwrap();
        let (cmd, timeout) = &calls[0];
        // -ss = 内容时间 + nudge
        assert_eq!(
            cmd,
            &vec![
                "".to_string(), // ffmpeg 未定位（Python 测试同样为空）
                "-y".into(),
                "-ss".into(),
                "12.550000".into(),
                "-i".into(),
                "Z:\\v.mp4".into(),
                "-vframes".into(),
                "1".into(),
                "-vf".into(),
                "scale=min(672\\,iw):min(672\\,ih):force_original_aspect_ratio=decrease:flags=lanczos".into(),
                "-pix_fmt".into(),
                "yuvj444p".into(),
                "-q:v".into(),
                "2".into(),
                "-f".into(),
                "image2".into(),
                "pipe:1".into(),
            ]
        );
        assert_eq!(*timeout, _EXTRACT_FRAME_TIMEOUT_SEC);
    }

    /// concat：ffconcat 脚本内容与 cmd 锁定（脚本在 runner 调用现场读取）。
    #[test]
    fn extract_frames_concat_cmd() {
        let tools = empty_tools();
        let jpeg = b"\xff\xd8\x01\xff\xd9".to_vec();
        let script_captured: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let cap = script_captured.clone();
        let runner = MockRunner::new(Box::new(move |cmd: &[String], _| {
            if let Some(idx) = cmd.iter().position(|c| c == "-i") {
                let p = &cmd[idx + 1];
                if p.ends_with(".ffconcat") {
                    *cap.lock().unwrap() = Some(std::fs::read_to_string(p).unwrap());
                }
            }
            Ok((Some(0), Some(jpeg.clone()), Some(showinfo_stderr(1))))
        }));
        let cfg = Config::default();
        let frames = _extract_frames_concat(
            "Z:\\v.mkv",
            &[(10.0, 1)],
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            0.0,
            None,
            0.0,
            &ctx(&tools, &runner),
        )
        .unwrap()
        .unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].point_index, 1);
        let calls = runner.calls.lock().unwrap();
        let (cmd, timeout) = &calls[0];
        assert_eq!(cmd[1], "-y");
        assert_eq!(cmd[2], "-threads");
        assert_eq!(cmd[3], "1");
        assert_eq!(cmd[4], "-skip_frame");
        assert_eq!(cmd[5], "nokey");
        assert_eq!(cmd[6], "-f");
        assert_eq!(cmd[7], "concat");
        assert_eq!(cmd[8], "-safe");
        assert_eq!(cmd[9], "0");
        assert_eq!(cmd[10], "-i");
        let script_path = &cmd[11];
        assert!(script_path.ends_with(".ffconcat"), "script: {script_path}");
        let content = script_captured.lock().unwrap().clone().unwrap();
        assert_eq!(
            content,
            "ffconcat version 1.0\nfile 'Z:\\v.mkv'\ninpoint 10.001000\noutpoint 10.016500\n"
        );
        assert!(cmd.contains(&"-fps_mode".to_string()));
        assert_eq!(*timeout, _EXTRACT_CONCAT_TIMEOUT_SEC);
    }

    #[test]
    fn concat_epochs_offset_by_start_time() {
        let tools = empty_tools();
        let jpeg = b"\xff\xd8\x01\xff\xd9".to_vec();
        let script_captured: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let cap = script_captured.clone();
        let runner = MockRunner::new(Box::new(move |cmd: &[String], _| {
            if let Some(idx) = cmd.iter().position(|c| c == "-i") {
                let p = &cmd[idx + 1];
                if p.ends_with(".ffconcat") {
                    *cap.lock().unwrap() = Some(std::fs::read_to_string(p).unwrap());
                }
            }
            Ok((Some(0), Some(jpeg.clone()), Some(showinfo_stderr(1))))
        }));
        let cfg = Config::default();
        let frames = _extract_frames_concat(
            "Z:\\v.mkv",
            &[(10.0, 0)],
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            0.0,
            None,
            2.8,
            &ctx(&tools, &runner),
        )
        .unwrap()
        .unwrap();
        // 返回的 Frame.ts 仍是相对时间
        assert_eq!(frames[0].ts, 10.0);
        let content = script_captured.lock().unwrap().clone().unwrap();
        assert!(content.contains("inpoint 12.801000"), "script: {content}");
    }

    /// 配帧不齐 → None（回退逐帧）；Python 对位 `_pair_samples` 日志形态。
    #[test]
    fn concat_mismatch_returns_none() {
        let tools = empty_tools();
        let runner = MockRunner::fixed(b"\xff\xd8\x01\xff\xd9".to_vec()); // 1 帧 vs 2 样本
        let cfg = Config::default();
        let r = _extract_frames_concat(
            "Z:\\v.mkv",
            &[(10.0, 0), (50.0, 1)],
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            0.0,
            None,
            0.0,
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert!(r.is_none());
    }

    /// 单引号转义（Python replace("'", "'\\''") 对位）。
    #[test]
    fn concat_script_escapes_quotes() {
        let tools = empty_tools();
        let jpeg = b"\xff\xd8\x01\xff\xd9".to_vec();
        let script_captured: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let cap = script_captured.clone();
        let runner = MockRunner::new(Box::new(move |cmd: &[String], _| {
            if let Some(idx) = cmd.iter().position(|c| c == "-i") {
                let p = &cmd[idx + 1];
                if p.ends_with(".ffconcat") {
                    *cap.lock().unwrap() = Some(std::fs::read_to_string(p).unwrap());
                }
            }
            Ok((Some(0), Some(jpeg.clone()), Some(showinfo_stderr(1))))
        }));
        let cfg = Config::default();
        let _ = _extract_frames_concat(
            "Z:\\it's.mp4",
            &[(10.0, 0)],
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            0.0,
            None,
            0.0,
            &ctx(&tools, &runner),
        )
        .unwrap();
        let content = script_captured.lock().unwrap().clone().unwrap();
        assert!(
            content.contains("file 'Z:\\it'\\''s.mp4'"),
            "script: {content}"
        );
    }

    #[test]
    fn extract_cancelled_returns_none() {
        let tools = empty_tools();
        let runner = MockRunner::fixed(Vec::new());
        let stop = crate::similarity::AtomicCancel::new();
        stop.cancel();
        let cfg = Config::default();
        let r = _extract_frames_concat(
            "Z:\\v.mkv",
            &[(1.0, 0)],
            &cfg,
            &stop,
            0.0,
            None,
            0.0,
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert!(r.is_none());
        assert!(runner.calls.lock().unwrap().is_empty());
    }

    /// n 条 showinfo 行（pts 递增），供 concat 校验通过的 mock stderr。
    fn showinfo_stderr(n: usize) -> Vec<u8> {
        let mut s = String::new();
        for i in 0..n {
            s.push_str(&format!(
                "[Parsed_showinfo_0 @ 0] n: {i} pts: {i} pts_time:{:.4}\n",
                i as f64 * 0.01
            ));
        }
        s.into_bytes()
    }

    // ═══ showinfo 段序修复（开放 GOP HEVC 配对错位）═══

    #[test]
    fn concat_pts_out_of_order_repaired() {
        // 输出 [J1, J0] + pts [0.9, 0.1] → 按重基 pts 还原 [J0, J1]
        let tools = empty_tools();
        let j0 = noise_jpeg_variant(0);
        let j1 = noise_jpeg_variant(1);
        let out: Vec<u8> = [j1.clone(), j0.clone()].concat();
        let stderr = b"[Parsed_showinfo_0 @ 0] n: 0 pts: 0 pts_time:0.9000\n\
[Parsed_showinfo_0 @ 0] n: 1 pts: 1 pts_time:0.1000\n"
            .to_vec();
        let runner = MockRunner::new(Box::new(move |_, _| {
            Ok((Some(0), Some(out.clone()), Some(stderr.clone())))
        }));
        let cfg = Config::default();
        let frames = _extract_frames_concat(
            "Z:\\v.mkv",
            &[(0.0, 0), (50.0, 1)],
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            30.0,
            None,
            0.0,
            &ctx(&tools, &runner),
        )
        .unwrap()
        .unwrap();
        let enc = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
        assert_eq!(frames[0].b64, enc(&j0));
        assert_eq!(frames[1].b64, enc(&j1));
    }

    #[test]
    fn concat_pts_count_mismatch_returns_none() {
        // 2 帧 1 行 pts → 校验失败 → None（回退 bisect/逐帧）
        let tools = empty_tools();
        let out: Vec<u8> = [noise_jpeg_variant(0), noise_jpeg_variant(1)].concat();
        let stderr = showinfo_stderr(1);
        let runner = MockRunner::new(Box::new(move |_, _| {
            Ok((Some(0), Some(out.clone()), Some(stderr.clone())))
        }));
        let cfg = Config::default();
        let r = _extract_frames_concat(
            "Z:\\v.mkv",
            &[(0.0, 0), (50.0, 1)],
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            30.0,
            None,
            0.0,
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert!(r.is_none());
    }

    // ═══ 慢速路径路由（弱索引容器 + RealMedia）═══

    #[test]
    fn routing_slow_mpg_uses_select() {
        let tools = FFmpegTools {
            ffmpeg: "ffmpeg-mock".into(),
            ffprobe: "ffprobe-mock".into(),
        };
        let meta = meta_json("mpeg", "0.0");
        let j0 = noise_jpeg_variant(0);
        let j1 = noise_jpeg_variant(1);
        let runner = MockRunner::new(Box::new(move |cmd: &[String], _| {
            if cmd.iter().any(|c| c == "-print_format") {
                return Ok((
                    Some(0),
                    Some(serde_json::to_vec(&meta).unwrap()),
                    Some(Vec::new()),
                ));
            }
            if cmd.iter().any(|c| c == "csv=p=0") {
                return Ok((
                    Some(0),
                    Some(b"0.0,K_\n50.0,K_\n".to_vec()),
                    Some(Vec::new()),
                ));
            }
            if cmd.iter().any(|c| c.contains("select='")) {
                let out: Vec<u8> = [j0.clone(), j1.clone()].concat();
                return Ok((Some(0), Some(out), Some(Vec::new())));
            }
            Ok((Some(0), Some(Vec::new()), Some(Vec::new())))
        }));
        let (info, frames) = probe_and_extract_keyframes(
            "Z:\\v.mpg",
            &routing_cfg(3, 1),
            &crate::similarity::AtomicCancel::new(),
            None,
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert_eq!(info.duration, 100.0);
        assert_eq!(frames.len(), 2);
        let calls = runner.calls.lock().unwrap();
        // 包扫描（全量 csv，非 intervals），不走 nokey 解码探针
        assert!(
            calls.iter().any(|(c, _)| c.iter().any(|x| x == "csv=p=0")
                && !c.iter().any(|x| x == "-read_intervals"))
        );
        assert!(!calls.iter().any(|(c, _)| c.iter().any(|x| x == "rawvideo")));
        // select 单遍抽取，非 rv 跳过非关键帧
        assert!(
            calls
                .iter()
                .any(|(c, _)| c.iter().any(|x| x.contains("select='")))
        );
        assert!(!calls.iter().any(|(c, _)| c.iter().any(|x| x == "concat")));
        assert!(
            calls
                .iter()
                .any(|(c, _)| c.iter().any(|x| x.contains("select='"))
                    && c.iter().any(|x| x == "-skip_frame"))
        );
    }

    #[test]
    fn routing_slow_probe_falls_back_to_nokey() {
        let tools = FFmpegTools {
            ffmpeg: "ffmpeg-mock".into(),
            ffprobe: "ffprobe-mock".into(),
        };
        let meta = meta_json("mpeg", "0.0");
        let j0 = noise_jpeg_variant(0);
        let j1 = noise_jpeg_variant(1);
        let kf_stderr = b"[Parsed_showinfo_0 @ 0] n: 0 pts: 0 pts_time:0.000000\n\
[Parsed_showinfo_0 @ 0] n: 1 pts: 1 pts_time:50.000000\n"
            .to_vec();
        let runner = MockRunner::new(Box::new(move |cmd: &[String], _| {
            if cmd.iter().any(|c| c == "-print_format") {
                return Ok((
                    Some(0),
                    Some(serde_json::to_vec(&meta).unwrap()),
                    Some(Vec::new()),
                ));
            }
            if cmd.iter().any(|c| c == "csv=p=0") {
                return Ok((Some(1), Some(Vec::new()), Some(Vec::new())));
            }
            if cmd.iter().any(|c| c == "rawvideo") {
                return Ok((Some(0), Some(Vec::new()), Some(kf_stderr.clone())));
            }
            if cmd.iter().any(|c| c.contains("select='")) {
                let out: Vec<u8> = [j0.clone(), j1.clone()].concat();
                return Ok((Some(0), Some(out), Some(Vec::new())));
            }
            Ok((Some(0), Some(Vec::new()), Some(Vec::new())))
        }));
        let (_, frames) = probe_and_extract_keyframes(
            "Z:\\v.mpg",
            &routing_cfg(3, 1),
            &crate::similarity::AtomicCancel::new(),
            None,
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert_eq!(frames.len(), 2);
        let calls = runner.calls.lock().unwrap();
        assert!(
            calls
                .iter()
                .any(|(c, _)| c.iter().any(|x| x == "rawvideo") && c.iter().any(|x| x == "nul"))
        );
    }

    #[test]
    fn routing_rm_uses_packet_scan() {
        let tools = FFmpegTools {
            ffmpeg: "ffmpeg-mock".into(),
            ffprobe: "ffprobe-mock".into(),
        };
        let meta = meta_json("rm", "0.0");
        let j0 = noise_jpeg_variant(0);
        let j1 = noise_jpeg_variant(1);
        let runner = MockRunner::new(Box::new(move |cmd: &[String], _| {
            if cmd.iter().any(|c| c == "-print_format") {
                return Ok((
                    Some(0),
                    Some(serde_json::to_vec(&meta).unwrap()),
                    Some(Vec::new()),
                ));
            }
            if cmd.iter().any(|c| c == "-read_intervals") {
                return Ok((Some(0), Some(Vec::new()), Some(Vec::new())));
            }
            if cmd.iter().any(|c| c == "csv=p=0") {
                // rm 包扫描关键帧（无 -read_intervals 的全量 csv）
                return Ok((
                    Some(0),
                    Some(b"0.0,K_\n50.0,K_\n".to_vec()),
                    Some(Vec::new()),
                ));
            }
            if cmd.iter().any(|c| c.contains("select='")) {
                let out: Vec<u8> = [j0.clone(), j1.clone()].concat();
                return Ok((Some(0), Some(out), Some(Vec::new())));
            }
            Ok((Some(0), Some(Vec::new()), Some(Vec::new())))
        }));
        let (info, frames) = probe_and_extract_keyframes(
            "Z:\\v.rm",
            &routing_cfg(3, 1),
            &crate::similarity::AtomicCancel::new(),
            None,
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert_eq!(info.duration, 100.0);
        assert_eq!(frames.len(), 2);
        let calls = runner.calls.lock().unwrap();
        // 包扫描（全量 csv，非 intervals）
        assert!(
            calls.iter().any(|(c, _)| c.iter().any(|x| x == "csv=p=0")
                && !c.iter().any(|x| x == "-read_intervals"))
        );
        // rv 不走 nokey 解码
        assert!(!calls.iter().any(|(c, _)| c.iter().any(|x| x == "rawvideo")));
        // select 抽取；rv 不加 skip_frame
        assert!(
            calls
                .iter()
                .any(|(c, _)| c.iter().any(|x| x.contains("select='"))
                    && !c.iter().any(|x| x == "-skip_frame"))
        );
    }

    /// python_round 银行家舍入锁定。
    #[test]
    fn python_round_half_even() {
        assert_eq!(crate::utils::python_round(0.5), 0);
        assert_eq!(crate::utils::python_round(1.5), 2);
        assert_eq!(crate::utils::python_round(2.5), 2);
        assert_eq!(crate::utils::python_round(-0.5), 0);
        assert_eq!(crate::utils::python_round(-1.5), -2);
        assert_eq!(crate::utils::python_round(24.75), 25);
        assert_eq!(crate::utils::python_round(49.5), 50);
        assert_eq!(crate::utils::python_round(74.25), 74);
    }

    // ═══ TestExtractRouting（黑盒复刻：经真实 select/probe seam 驱动路由）═══
    //
    // 以命令形态区分路由（concat→"-f concat"、单帧→"-f image2"）。

    /// 统计 mock runner 收到的命令形态。
    struct RouteCounter {
        concat: Mutex<Vec<(Vec<f64>, f64)>>,
        single: Mutex<Vec<f64>>,
    }

    impl RouteCounter {
        fn new() -> Self {
            Self {
                concat: Mutex::new(Vec::new()),
                single: Mutex::new(Vec::new()),
            }
        }
        fn observe(&self, cmd: &[String]) {
            let has = |k: &str| cmd.iter().any(|c| c == k);
            if has("-f") && cmd.iter().any(|c| c == "concat") {
                // inpoint 行数 = 样本数，逐行取回时间戳
                let inpoints: Vec<f64> = cmd
                    .iter()
                    .position(|c| c == "-i")
                    .and_then(|i| std::fs::read_to_string(&cmd[i + 1]).ok())
                    .map(|s| {
                        s.lines()
                            .filter(|l| l.starts_with("inpoint"))
                            .filter_map(|l| l.strip_prefix("inpoint "))
                            .filter_map(|v| v.parse().ok())
                            .collect()
                    })
                    .unwrap_or_default();
                self.concat.lock().unwrap().push((inpoints, 0.0));
            } else if has("-f") && cmd.iter().any(|c| c == "image2") {
                let idx = cmd.iter().position(|c| c == "-ss").unwrap();
                self.single
                    .lock()
                    .unwrap()
                    .push(cmd[idx + 1].parse().unwrap());
            }
        }
    }

    /// meta JSON + 关键帧 CSV → 跑 probe_and_extract_keyframes；concat_jpegs 限制每次 concat 输出帧数。
    fn run_routing(
        meta: Value,
        key_csv: &[u8],
        concat_jpegs: usize,
        per_frame_yields: bool,
        cfg: Config,
    ) -> (Vec<Frame>, Arc<RouteCounter>) {
        let counter = Arc::new(RouteCounter::new());
        let c2 = counter.clone();
        let key_csv = key_csv.to_vec();
        // 逐帧输出按调用序变化内容（同点位去重只删真正相似的帧）
        let seq = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runner = MockRunner::new(Box::new(move |cmd: &[String], _| {
            c2.observe(cmd);
            if cmd.iter().any(|c| c == "-read_intervals") {
                return Ok((Some(0), Some(key_csv.clone()), Some(Vec::new())));
            }
            if cmd.iter().any(|c| c == "-print_format") {
                return Ok((
                    Some(0),
                    Some(serde_json::to_vec(&meta).unwrap()),
                    Some(Vec::new()),
                ));
            }
            // 抽帧调用：concat 按 ffconcat 脚本 inpoint 数返回对应数量 JPEG
            if cmd.iter().any(|c| c == "concat") {
                let inpoints: Vec<f64> = cmd
                    .iter()
                    .position(|c| c == "-i")
                    .and_then(|i| std::fs::read_to_string(&cmd[i + 1]).ok())
                    .map(|s| {
                        s.lines()
                            .filter_map(|l| l.strip_prefix("inpoint "))
                            .filter_map(|v| v.parse().ok())
                            .collect()
                    })
                    .unwrap_or_default();
                let mut out = Vec::new();
                let n = inpoints.len().min(concat_jpegs);
                for t in inpoints.iter().take(concat_jpegs) {
                    out.extend(noise_jpeg_variant((t * 1000.0) as u32 + 100));
                }
                return Ok((Some(0), Some(out), Some(showinfo_stderr(n))));
            }
            let seed = seq.fetch_add(1, std::sync::atomic::Ordering::SeqCst) as u32 + 1;
            Ok((
                Some(0),
                Some(if per_frame_yields {
                    noise_jpeg_variant(seed)
                } else {
                    Vec::new()
                }),
                Some(Vec::new()),
            ))
        }));
        let tools = FFmpegTools {
            ffmpeg: "ffmpeg-mock".into(),
            ffprobe: "ffprobe-mock".into(),
        };
        let (info, frames) = probe_and_extract_keyframes(
            "x.mp4",
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            None,
            &ctx(&tools, &runner),
        )
        .unwrap();
        let _ = info;
        (frames, counter)
    }

    fn meta_json(format_name: &str, start_time: &str) -> Value {
        json!({
            "format": {"duration": "100.0", "start_time": start_time, "format_name": format_name},
            "streams": [{"codec_type": "video", "r_frame_rate": "24/1"}],
        })
    }

    fn routing_cfg(points: i64, per_point: i64) -> Config {
        Config {
            sampling_points: points,
            frames_per_point: per_point,
            ..Config::default()
        }
    }

    /// 合法噪声 JPEG（预处理后存活）；seed 不同则内容不同，避免同点位去重误删。
    fn noise_jpeg_variant(seed: u32) -> Vec<u8> {
        let (w, h) = (64u16, 64u16);
        let mut px = Vec::with_capacity(w as usize * h as usize * 3);
        for i in 0..(w as usize * h as usize) {
            let v = ((i as u32 * 37 + seed) % 200 + 30) as u8;
            px.extend_from_slice(&[v, v.wrapping_add(7), v.wrapping_add(13)]);
        }
        let mut buf = std::io::Cursor::new(Vec::new());
        jpeg_encoder::Encoder::new(&mut buf, 95)
            .encode(&px, w, h, jpeg_encoder::ColorType::Rgb)
            .unwrap();
        buf.into_inner()
    }

    #[test]
    fn routing_direct_concat_all_samples() {
        // 关键帧 0/50 落在点位 0/1 分区 → 2 样本、一次 concat
        let (frames, counter) = run_routing(
            meta_json("matroska,webm", "0.0"),
            b"0.0,K_\n50.0,K_\n",
            64,
            true,
            routing_cfg(3, 1),
        );
        let concats = counter.concat.lock().unwrap();
        assert_eq!(concats.len(), 1);
        let mut inpoints: Vec<f64> = concats.iter().flat_map(|c| c.0.clone()).collect();
        inpoints.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // 脚本 inpoint = 相对时间 + start_time + 1ms
        assert_eq!(inpoints, vec![0.001, 50.001]);
        assert!(counter.single.lock().unwrap().is_empty());
        assert_eq!(frames.len(), 2);
    }

    #[test]
    fn routing_concat_receives_start_time() {
        let (frames, counter) = run_routing(
            meta_json("matroska,webm", "2.8"),
            // CSV 为绝对 pts（相对 + start_time）
            b"2.8,K_\n52.8,K_\n",
            64,
            true,
            routing_cfg(3, 1),
        );
        let mut inpoints: Vec<f64> = counter
            .concat
            .lock()
            .unwrap()
            .iter()
            .flat_map(|c| c.0.clone())
            .collect();
        inpoints.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // 脚本 inpoint = 相对时间 + start_time + 1ms
        assert_eq!(inpoints, vec![2.801, 52.801]);
        assert!(counter.single.lock().unwrap().is_empty());
        assert_eq!(frames.len(), 2);
    }

    #[test]
    fn routing_no_samples_no_concat() {
        // 无关键帧 → 无样本 → 不走 concat（上游按抽帧失败归类）
        let (frames, counter) = run_routing(
            meta_json("matroska,webm", "0.0"),
            b"2.0,__\n",
            0,
            true,
            routing_cfg(3, 1),
        );
        assert!(counter.concat.lock().unwrap().is_empty());
        assert!(counter.single.lock().unwrap().is_empty());
        assert!(frames.is_empty());
    }

    #[test]
    fn routing_unsupported_ext_rejected() {
        let tools = FFmpegTools {
            ffmpeg: "ffmpeg-mock".into(),
            ffprobe: "ffprobe-mock".into(),
        };
        let counter = Arc::new(RouteCounter::new());
        let c2 = counter.clone();
        let meta = meta_json("mpegts", "0.0");
        let runner = MockRunner::new(Box::new(move |cmd: &[String], _| {
            c2.observe(cmd);
            Ok((
                Some(0),
                Some(serde_json::to_vec(&meta).unwrap()),
                Some(Vec::new()),
            ))
        }));
        let (info, frames) = probe_and_extract_keyframes(
            "x.ts",
            &routing_cfg(3, 1),
            &crate::similarity::AtomicCancel::new(),
            None,
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert_eq!(info.duration, 100.0);
        assert!(frames.is_empty());
        assert!(counter.concat.lock().unwrap().is_empty());
        assert!(counter.single.lock().unwrap().is_empty());
    }

    #[test]
    fn bad_segment_bisects_to_single_frame() {
        // 8 样本一次 concat；含 2.0 的多段配帧不齐 → 对半重试，单段 [2.0] 失败退逐帧
        let samples: Vec<(f64, i64)> = (0..8).map(|i| (i as f64, 0)).collect();
        let counter = Arc::new(RouteCounter::new());
        let c2 = counter.clone();
        let runner = MockRunner::new(Box::new(move |cmd: &[String], _| {
            c2.observe(cmd);
            if cmd.iter().any(|c| c == "-f") && cmd.iter().any(|c| c == "concat") {
                let inpoints: Vec<f64> = cmd
                    .iter()
                    .position(|c| c == "-i")
                    .and_then(|i| std::fs::read_to_string(&cmd[i + 1]).ok())
                    .map(|s| {
                        s.lines()
                            .filter_map(|l| l.strip_prefix("inpoint "))
                            .filter_map(|v| v.parse().ok())
                            .collect()
                    })
                    .unwrap_or_default();
                // 脚本 inpoint 已带 +1ms，坏样本落在 2.001
                let bad = inpoints.iter().any(|t| (t - 2.001).abs() < 1e-9);
                // 含坏样本的段（含单跑）一律空输出 → None
                let mut out = Vec::new();
                if !bad {
                    for t in &inpoints {
                        out.extend(noise_jpeg_variant((*t * 1000.0) as u32 + 100));
                    }
                }
                let n = if bad { 0 } else { inpoints.len() };
                return Ok((Some(0), Some(out), Some(showinfo_stderr(n))));
            }
            let ts: f64 = cmd[cmd.iter().position(|c| c == "-ss").unwrap() + 1]
                .parse()
                .unwrap();
            Ok((
                Some(0),
                Some(noise_jpeg_variant((ts * 1000.0) as u32)),
                Some(Vec::new()),
            ))
        }));
        let tools = FFmpegTools {
            ffmpeg: "ffmpeg-mock".into(),
            ffprobe: "ffprobe-mock".into(),
        };
        let frames = _extract_frames_resilient(
            "x.mp4",
            &samples,
            &routing_cfg(5, 1),
            &crate::similarity::AtomicCancel::new(),
            24.0,
            None,
            0.0,
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert!(
            frames
                .iter()
                .map(|f| f.ts)
                .eq(samples.iter().map(|(t, _)| *t))
        );
        // bisect 轨迹：全段 → 2 半 → 左半 → 2 段 → [2.0] 单跑失败 → [3.0] 右半
        let ts_seq: Vec<Vec<f64>> = counter
            .concat
            .lock()
            .unwrap()
            .iter()
            .map(|(v, _)| v.clone())
            .collect();
        let flat: Vec<f64> = ts_seq.iter().flatten().copied().collect();
        assert_eq!(
            flat,
            vec![
                0.001, 1.001, 2.001, 3.001, 4.001, 5.001, 6.001, 7.001, 0.001, 1.001, 2.001, 3.001,
                0.001, 1.001, 2.001, 3.001, 2.001, 3.001, 4.001, 5.001, 6.001, 7.001
            ]
        );
        let singles = counter.single.lock().unwrap();
        assert_eq!(singles.len(), 1);
        assert!(singles.contains(&2.05));
    }

    /// -ss = 内容时间 + nudge。
    #[test]
    fn single_frame_applies_nudge() {
        let tools = empty_tools();
        let runner = MockRunner::fixed(b"\xff\xd8\xff\xe0tail".to_vec());
        let cfg = Config::default();
        let jpeg = _extract_frame(
            "v.mp4",
            0.5,
            0,
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            Some("scale"),
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert!(jpeg.is_some());
        let calls = runner.calls.lock().unwrap();
        let cmd = &calls[0].0;
        let idx = cmd.iter().position(|c| c == "-ss").unwrap();
        assert_eq!(cmd[idx + 1], "0.550000");
    }

    // ═══ 探针缓存（全局状态，测试间串行）═══

    static CACHE_TEST_LOCK: Mutex<()> = Mutex::new(());

    type ProbeCounts = Arc<(
        std::sync::atomic::AtomicUsize,
        std::sync::atomic::AtomicUsize,
    )>;

    /// 探针 + concat 的 mock；counts=(元数据探针次数, 关键帧探针次数)。
    fn cache_runner(meta: Value, key_csv: Vec<u8>, counts: ProbeCounts) -> MockRunner {
        MockRunner::new(Box::new(move |cmd: &[String], _| {
            if cmd.iter().any(|c| c == "-print_format") {
                counts.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                return Ok((
                    Some(0),
                    Some(serde_json::to_vec(&meta).unwrap()),
                    Some(Vec::new()),
                ));
            }
            if cmd.iter().any(|c| c == "-read_intervals") {
                counts.1.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                return Ok((Some(0), Some(key_csv.clone()), Some(Vec::new())));
            }
            if cmd.iter().any(|c| c == "concat") {
                let inpoints: Vec<f64> = cmd
                    .iter()
                    .position(|c| c == "-i")
                    .and_then(|i| std::fs::read_to_string(&cmd[i + 1]).ok())
                    .map(|s| {
                        s.lines()
                            .filter_map(|l| l.strip_prefix("inpoint "))
                            .filter_map(|v| v.parse().ok())
                            .collect()
                    })
                    .unwrap_or_default();
                let count = inpoints.len();
                let mut out = Vec::new();
                for t in inpoints {
                    out.extend(noise_jpeg_variant((t * 1000.0) as u32 + 100));
                }
                return Ok((Some(0), Some(out), Some(showinfo_stderr(count))));
            }
            Ok((Some(0), Some(Vec::new()), Some(Vec::new())))
        }))
    }

    fn cache_counts() -> ProbeCounts {
        Arc::new((
            std::sync::atomic::AtomicUsize::new(0),
            std::sync::atomic::AtomicUsize::new(0),
        ))
    }

    fn count(c: &ProbeCounts, i: usize) -> usize {
        if i == 0 {
            c.0.load(std::sync::atomic::Ordering::SeqCst)
        } else {
            c.1.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    #[test]
    fn probe_cache_hit_and_config_isolation() {
        let _g = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let video = dir.path().join("a.mp4");
        std::fs::write(&video, vec![b'A'; 1024]).unwrap();
        let cache_file = dir.path().join("probe_kf_cache.db");
        init_probe_cache(&cache_file.to_string_lossy());
        let counts = cache_counts();
        let runner = cache_runner(
            meta_json("matroska,webm", "0.0"),
            b"0.0,K_\n50.0,K_\n".to_vec(),
            counts.clone(),
        );
        let tools = FFmpegTools {
            ffmpeg: "ffmpeg-mock".into(),
            ffprobe: "ffprobe-mock".into(),
        };
        let stop = crate::similarity::AtomicCancel::new();
        let vp = video.to_string_lossy().to_string();
        let vctx = ctx(&tools, &runner);
        let cfg = routing_cfg(5, 3);
        let (_, frames1) = _probe_and_extract_direct(&vp, &cfg, &stop, None, &vctx).unwrap();
        let (_, frames2) = _probe_and_extract_direct(&vp, &cfg, &stop, None, &vctx).unwrap();
        assert_eq!(count(&counts, 0), 1);
        assert_eq!(count(&counts, 1), 1);
        assert_eq!(
            frames1.iter().map(|f| f.ts).collect::<Vec<_>>(),
            frames2.iter().map(|f| f.ts).collect::<Vec<_>>()
        );
        assert!(cache_file.exists());
        // frames_per_point 变化 → 键变化 → 重新探针
        _probe_and_extract_direct(&vp, &routing_cfg(5, 4), &stop, None, &vctx).unwrap();
        assert_eq!(count(&counts, 0), 2);
        assert_eq!(count(&counts, 1), 2);
        clear_probe_cache();
    }

    #[test]
    fn probe_cache_content_change_invalidates() {
        let _g = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let video = dir.path().join("a.mp4");
        std::fs::write(&video, vec![b'A'; 1024]).unwrap();
        let mt = filetime::FileTime::from_unix_time(1_600_000_000, 0);
        filetime::set_file_mtime(&video, mt).unwrap();
        init_probe_cache(&dir.path().join("p.db").to_string_lossy());
        let counts = cache_counts();
        let runner = cache_runner(
            meta_json("matroska,webm", "0.0"),
            b"0.0,K_\n50.0,K_\n".to_vec(),
            counts.clone(),
        );
        let tools = FFmpegTools {
            ffmpeg: "ffmpeg-mock".into(),
            ffprobe: "ffprobe-mock".into(),
        };
        let stop = crate::similarity::AtomicCancel::new();
        let vp = video.to_string_lossy().to_string();
        let vctx = ctx(&tools, &runner);
        let cfg = routing_cfg(5, 3);
        _probe_and_extract_direct(&vp, &cfg, &stop, None, &vctx).unwrap();
        let old_key = _cache_key(&vp, &cfg, "direct").unwrap().0;
        // 同大小同 mtime、内容不同 → 指纹不匹配，重探
        std::fs::write(&video, vec![b'B'; 1024]).unwrap();
        filetime::set_file_mtime(&video, mt).unwrap();
        assert_eq!(_cache_key(&vp, &cfg, "direct").unwrap().0, old_key);
        _probe_and_extract_direct(&vp, &cfg, &stop, None, &vctx).unwrap();
        assert_eq!(count(&counts, 0), 2);
        assert_eq!(count(&counts, 1), 2);
        clear_probe_cache();
    }

    #[test]
    fn probe_cache_failure_not_written() {
        let _g = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let video = dir.path().join("a.mp4");
        std::fs::write(&video, vec![b'A'; 1024]).unwrap();
        let cache_file = dir.path().join("p.db");
        init_probe_cache(&cache_file.to_string_lossy());
        let counts = cache_counts();
        let c2 = counts.clone();
        let runner = MockRunner::new(Box::new(move |cmd: &[String], _| {
            if cmd.iter().any(|c| c == "-print_format") {
                c2.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                return Ok((
                    Some(0),
                    Some(serde_json::to_vec(&meta_json("matroska,webm", "0.0")).unwrap()),
                    Some(Vec::new()),
                ));
            }
            if cmd.iter().any(|c| c == "-read_intervals") {
                c2.1.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                // 非零退出（即使有部分输出）不得写缓存
                return Ok((Some(1), Some(b"0.0,K_\n".to_vec()), Some(Vec::new())));
            }
            Ok((Some(0), Some(Vec::new()), Some(Vec::new())))
        }));
        let tools = FFmpegTools {
            ffmpeg: "ffmpeg-mock".into(),
            ffprobe: "ffprobe-mock".into(),
        };
        let stop = crate::similarity::AtomicCancel::new();
        let vp = video.to_string_lossy().to_string();
        let vctx = ctx(&tools, &runner);
        let cfg = routing_cfg(5, 3);
        _probe_and_extract_direct(&vp, &cfg, &stop, None, &vctx).unwrap();
        _probe_and_extract_direct(&vp, &cfg, &stop, None, &vctx).unwrap();
        assert_eq!(count(&counts, 0), 2);
        assert_eq!(count(&counts, 1), 2);
        assert!(!cache_file.exists());
        clear_probe_cache();
    }

    /// 点位路径：关键帧按最近点位归号（Python tests/test_extract_routing.py TestPointKeyframes 对位）。
    #[test]
    fn point_keyframes_map_to_nearest_point() {
        let _g = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_probe_cache();
        let counts = cache_counts();
        let runner = cache_runner(
            meta_json("matroska,webm", "0.0"),
            b"0.0,K_\n25.5,K_\n74.0,K_\n99.0,K_\n".to_vec(),
            counts.clone(),
        );
        let tools = FFmpegTools {
            ffmpeg: "ffmpeg-mock".into(),
            ffprobe: "ffprobe-mock".into(),
        };
        let stop = crate::similarity::AtomicCancel::new();
        let (_, frames) = probe_and_extract_point_keyframes(
            "x.mp4",
            &routing_cfg(5, 1),
            &stop,
            None,
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert_eq!(
            frames
                .iter()
                .map(|f| (f.ts, f.point_index))
                .collect::<Vec<_>>(),
            vec![(0.0, 0), (25.5, 1), (74.0, 3), (99.0, 4)]
        );
        clear_probe_cache();
    }
}
