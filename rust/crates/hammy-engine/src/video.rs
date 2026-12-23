//! 视频探测与关键帧抽取。

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use log::debug;
use md5::{Digest, Md5};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::Config;
use crate::dependencies::FFmpegTools;
use crate::preprocess::{RawFrame, preprocess_frames};
use crate::subprocess::{CancelFlag, SubprocessRunner};
use crate::types::Frame;
use crate::utils::{path_stat, safe_float, safe_float_opt, safe_int, safe_int_opt, to_long_path};

// ── 抽帧策略常量 ──
const _NUDGE_SEC: f64 = 0.05;
const _STAGGER_TARGET_MAX: i64 = 12;
const _CONCAT_PTS_FIX: &str = ",setpts=N/TB";
const _CONCAT_SEG_DUR: f64 = 1.0;
const _CONCAT_PTS_TOL: f64 = 0.025;
const _SLOW_EXTS: [&str; 9] = [
    ".ts", ".mts", ".m2ts", ".mpg", ".mpeg", ".vob", ".flv", ".rm", ".rmvb",
];
const _RV_EXTS: [&str; 2] = [".rm", ".rmvb"];
const _PROBE_WINDOW_HALF_MIN: f64 = 5.0;
const _PROBE_WINDOW_HALF_MAX: f64 = 60.0;
const _KF_MIN_GAP_SEC: f64 = 1.0;

// ── 探针缓存 ──
const _PROBE_CACHE_SCHEMA: i64 = 4;
const _PROBE_FP_CHUNK: u64 = 256 * 1024;

// ── 子进程超时（秒）──
const _PROBE_META_TIMEOUT_SEC: f64 = 15.0;
pub const _PROBE_KEYFRAMES_TIMEOUT_SEC: f64 = 60.0;
pub const _EXTRACT_FRAME_TIMEOUT_SEC: f64 = 30.0;
const _EXTRACT_CONCAT_TIMEOUT_SEC: f64 = 120.0;
const _EXTRACT_SLOW_TIMEOUT_SEC: f64 = 300.0;

/// 运行上下文：工具路径与子进程执行器。
pub struct VideoCtx<'a> {
    pub tools: &'a FFmpegTools,
    pub runner: &'a dyn SubprocessRunner,
}

// ── 元数据结构 ──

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
    pub container_title: String,
    #[serde(default, serialize_with = "serialize_video")]
    pub video: Option<VideoStream>,
    #[serde(default)]
    pub audio: Vec<AudioStream>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub thumb_time: String,
}

fn serialize_video<S>(v: &Option<VideoStream>, s: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match v {
        Some(v) => serde::Serialize::serialize(v, s),
        None => serde_json::Map::new().serialize(s),
    }
}

/// 分数帧率转浮点数。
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

/// 解析 ffprobe format 段。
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
    meta.container_title = get_str(tags.get("title"))?.unwrap_or("").to_string();
    Ok(meta)
}

/// 解析 ffprobe streams 段。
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
            let avg = _parse_frame_rate(get_str(stream.get("avg_frame_rate"))?.unwrap_or(""));
            let fr = if avg > 0.0 {
                avg
            } else {
                _parse_frame_rate(get_str(stream.get("r_frame_rate"))?.unwrap_or(""))
            };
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

/// ffprobe 探测容器与流元数据。
pub fn probe_meta(video_path: &str, stop: &dyn CancelFlag, ctx: &VideoCtx) -> VideoMeta {
    let entries = "format=duration,start_time,size:\
format_tags=creation_time,title:\
stream=codec_name,codec_type,width,height,avg_frame_rate,r_frame_rate,\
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
        to_long_path(video_path).to_string_lossy().into_owned(),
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

/// 绑定探针缓存库并清理过期 schema。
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

/// 文件头尾指纹 MD5。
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

/// 生成探针缓存键。
fn _cache_key(video_path: &str, config: &Config, kind: &str) -> Option<(String, u64)> {
    let md = path_stat(video_path).ok()?;
    let mtime = md
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos();
    let per_point = if kind == "direct" {
        config.frames_per_point
    } else {
        0
    };
    let key = format!(
        "{}:{}:{}:{}:{}:{}",
        md.len(),
        mtime,
        config.sampling_points,
        per_point,
        kind,
        _PROBE_CACHE_SCHEMA
    );
    Some((key, md.len()))
}

/// 查询探针缓存并校验指纹。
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

/// 写入探针缓存。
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
    let (Ok(meta_json), Ok(key_ts_json)) =
        (serde_json::to_string(meta), serde_json::to_string(key_ts))
    else {
        return;
    };
    if let Ok(conn) = _open_probe_db(&p)
        && let Err(e) = conn.execute(
            "INSERT OR REPLACE INTO probe_kf_cache (cache_key, fp, meta_json, key_ts_json) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![key, fp, meta_json, key_ts_json],
        )
    {
        debug!("探针缓存写入失败: {e}");
    }
}

// ── 点位与关键帧探测 ──

/// 解析关键帧 CSV 行。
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

/// 点位居中分布位置。
fn _point_positions(duration: f64, points: i64) -> Vec<f64> {
    (0..points)
        .map(|i| duration * (i as f64 + 0.5) / points as f64)
        .collect()
}

/// 点位互斥分区 (索引, 位置, 起点, 终点)。
fn _point_regions(duration: f64, points: i64) -> Vec<(usize, f64, f64, f64)> {
    let positions = _point_positions(duration, points);
    let spacing = duration / points as f64;
    let radius = (spacing / 2.0)
        .min(_PROBE_WINDOW_HALF_MAX)
        .min((spacing / 6.0).max(_PROBE_WINDOW_HALF_MIN));
    positions
        .into_iter()
        .enumerate()
        .map(|(i, p)| (i, p, (p - radius).max(0.0), (p + radius).min(duration)))
        .collect()
}

/// 按 read_intervals 读取 packet CSV。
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
        to_long_path(video_path).to_string_lossy().into_owned(),
    ];
    let (code, stdout, _) = ctx.runner.run(&cmd, _PROBE_KEYFRAMES_TIMEOUT_SEC, stop)?;
    if code != Some(0) {
        return Ok(None);
    }
    Ok(stdout.filter(|s| !s.is_empty()))
}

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

/// 分区内错位短读探针，返回关键帧内容时间。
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
            targets.extend((1..=n).map(|i| lo + w * i as f64 / n as f64));
        }
    }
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

// ── 单帧与 concat 抽帧 ──

/// 抽帧缩放滤镜：短边不超长边上限，长边封顶两倍。
fn _extract_frame_vf(config: &Config) -> String {
    let s = config.frame_max_side;
    let cap = s * 2;
    let k = format!("min(1\\,min({s}/min(iw\\,ih)\\,{cap}/max(iw\\,ih)))");
    format!("scale='max(1\\,round(iw*{k}))':'max(1\\,round(ih*{k}))':flags=lanczos")
}

/// 按时间戳抽取单帧 JPEG。
fn _extract_single_frame(
    video_path: &str,
    ts: f64,
    vf: &str,
    stop: &dyn CancelFlag,
    duration: f64,
    ctx: &VideoCtx,
) -> Result<Option<Vec<u8>>, String> {
    if stop.is_cancelled() {
        return Ok(None);
    }
    let mut seek = ts + _NUDGE_SEC;
    if duration > 0.0 {
        seek = seek.min((duration - _NUDGE_SEC).max(0.0));
    }
    let cmd = vec![
        ctx.tools.ffmpeg.clone(),
        "-y".into(),
        "-threads".into(),
        "1".into(),
        "-ss".into(),
        format!("{seek:.6}"),
        "-i".into(),
        to_long_path(video_path).to_string_lossy().into_owned(),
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

fn _extract_frame(
    video_path: &str,
    ts: f64,
    point_index: i64,
    config: &Config,
    stop: &dyn CancelFlag,
    duration: f64,
    ctx: &VideoCtx,
) -> Result<Option<RawFrame>, String> {
    let vf = _extract_frame_vf(config);
    let jpeg = _extract_single_frame(video_path, ts, &vf, stop, duration, ctx)?;
    Ok(jpeg.filter(|j| !j.is_empty()).map(|j| (ts, j, point_index)))
}

/// 帧间隔估计。
fn _frame_tau(frame_rate: f64) -> f64 {
    if frame_rate > 1.0 {
        (1.0 / frame_rate).clamp(0.01, 0.1)
    } else {
        0.033
    }
}

/// 解析 showinfo 输出的 pts_time。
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

/// 按 SOI/EOI 切分串联 JPEG 流。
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

fn _stderr_tail(stderr: Option<&[u8]>) -> String {
    stderr
        .map(|e| {
            let text = String::from_utf8_lossy(e);
            let lines: Vec<&str> = text.lines().rev().take(3).collect();
            lines.iter().rev().copied().collect::<Vec<_>>().join(" | ")
        })
        .unwrap_or_default()
}

/// 生成 ffconcat 临时脚本。
fn _write_ffconcat_script(
    video_path: &str,
    segments: &[(f64, f64)],
) -> Result<tempfile::NamedTempFile, String> {
    let safe_path = to_long_path(video_path)
        .to_string_lossy()
        .replace('\'', "'\\''");
    let mut lines = vec!["ffconcat version 1.0".to_string()];
    for (lo, hi) in segments {
        lines.push(format!("file '{safe_path}'"));
        lines.push(format!("inpoint {lo:.6}"));
        lines.push(format!("outpoint {hi:.6}"));
        lines.push(format!("duration {_CONCAT_SEG_DUR:.1}"));
    }
    let mut f = tempfile::Builder::new()
        .suffix(".ffconcat")
        .tempfile()
        .map_err(|e| e.to_string())?;
    f.write_all((lines.join("\n") + "\n").as_bytes())
        .map_err(|e| e.to_string())?;
    Ok(f)
}

/// 单进程 concat 批量抽帧，返回 (帧列表或 None, 实际出图数)。
fn _extract_frames_concat(
    video_path: &str,
    samples: &[(f64, i64)],
    config: &Config,
    stop: &dyn CancelFlag,
    frame_rate: f64,
    start_time: f64,
    ctx: &VideoCtx,
) -> Result<(Option<Vec<RawFrame>>, usize), String> {
    if stop.is_cancelled() {
        return Ok((None, 0));
    }
    let half_tau = 0.5 * _frame_tau(frame_rate);
    let epochs: Vec<(f64, f64)> = samples
        .iter()
        .map(|(t, _)| (t + start_time + 0.001, t + start_time + half_tau))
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
        format!("{},showinfo{}", _extract_frame_vf(config), _CONCAT_PTS_FIX),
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
        return Ok((None, 0));
    }
    let Some(stdout) = stdout.filter(|s| !s.is_empty()) else {
        return Ok((None, 0));
    };
    let jpeg_ranges = _split_jpegs(&stdout);
    let pts = _showinfo_pts(stderr.as_deref().unwrap_or(&[]));
    let order = if pts.len() == jpeg_ranges.len() {
        let mut ord: Vec<usize> = (0..jpeg_ranges.len()).collect();
        ord.sort_by(|a, b| pts[*a].total_cmp(&pts[*b]));
        ord
    } else {
        Vec::new()
    };
    let bad_step = order
        .windows(2)
        .any(|w| ((pts[w[1]] - pts[w[0]]) - _CONCAT_SEG_DUR).abs() > _CONCAT_PTS_TOL);
    if jpeg_ranges.len() != samples.len() || pts.len() != jpeg_ranges.len() || bad_step {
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
        return Ok((None, jpeg_ranges.len()));
    }
    let out = samples
        .iter()
        .zip(order)
        .map(|(&(t, pi), i)| {
            let (start, end) = jpeg_ranges[i];
            (t, stdout[start..end].to_vec(), pi)
        })
        .collect();
    Ok((Some(out), jpeg_ranges.len()))
}

/// concat 抽帧，失败时二分或退回逐帧。
#[allow(clippy::too_many_arguments)]
fn _extract_frames_resilient(
    video_path: &str,
    samples: &[(f64, i64)],
    config: &Config,
    stop: &dyn CancelFlag,
    frame_rate: f64,
    start_time: f64,
    duration: f64,
    ctx: &VideoCtx,
) -> Result<Vec<RawFrame>, String> {
    if stop.is_cancelled() || samples.is_empty() {
        return Ok(Vec::new());
    }
    if samples.len() == 1 {
        let (t, pi) = samples[0];
        return Ok(_extract_frame(video_path, t, pi, config, stop, duration, ctx)?
            .into_iter()
            .collect());
    }
    let (frames, produced) =
        _extract_frames_concat(video_path, samples, config, stop, frame_rate, start_time, ctx)?;
    if let Some(frames) = frames {
        return Ok(frames);
    }
    if produced == 0 {
        let mut out = Vec::new();
        for &(t, pi) in samples {
            if stop.is_cancelled() {
                break;
            }
            if let Some(frame) = _extract_frame(video_path, t, pi, config, stop, duration, ctx)? {
                out.push(frame);
            }
        }
        return Ok(out);
    }
    let mid = samples.len() / 2;
    let mut frames = _extract_frames_resilient(
        video_path,
        &samples[..mid],
        config,
        stop,
        frame_rate,
        start_time,
        duration,
        ctx,
    )?;
    frames.extend(_extract_frames_resilient(
        video_path,
        &samples[mid..],
        config,
        stop,
        frame_rate,
        start_time,
        duration,
        ctx,
    )?);
    Ok(frames)
}

// ── 分区选帧 ──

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

/// 按点位分区选取关键帧 (时间戳, 点位索引)。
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
        let mut near: Vec<f64> = key_ts
            .iter()
            .copied()
            .filter(|t| *t >= lo && *t <= hi && !seen.contains(t))
            .collect();
        if !near.is_empty() {
            near = _kf_gap_filter(&near, last_kf);
        }
        if near.is_empty() {
            continue;
        }
        let chosen: Vec<f64> = if (near.len() as i64) <= per_point {
            near.clone()
        } else if per_point == 1 {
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

fn _meta_duration(meta: &VideoMeta) -> f64 {
    if meta.duration != 0.0 {
        meta.duration
    } else {
        meta.video.as_ref().and_then(|v| v.duration).unwrap_or(0.0)
    }
}

// ── 慢速路径（弱索引容器与 RealMedia）──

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

/// 构建单遍 select 滤镜表达式。
fn _select_filter_expr(duration: f64, points: i64, per_point: i64, is_rv: bool) -> String {
    let expr = if duration > 0.0 {
        let regions = _point_regions(duration, points);
        let spacing = duration / points as f64;
        let region_w = regions[0].3 - regions[0].2;
        let inter_gap = (spacing - region_w).max(0.0);
        let gap = _KF_MIN_GAP_SEC.max(inter_gap.min(region_w / (per_point * 2).max(4) as f64));
        let reg_expr = regions
            .iter()
            .map(|&(_, _, lo, hi)| {
                format!(
                    "between(t\\,{:.3}\\,{:.3})",
                    (lo - 0.001).max(0.0),
                    hi + 0.001
                )
            })
            .collect::<Vec<_>>()
            .join("+");
        format!("({reg_expr})*(isnan(prev_selected_t)+gte(t-prev_selected_t\\,{gap:.3}))")
    } else {
        format!("isnan(prev_selected_t)+gte(t-prev_selected_t\\,{_KF_MIN_GAP_SEC:.3})")
    };
    if is_rv {
        format!("key*({expr})")
    } else {
        expr
    }
}

/// 单遍 select 抽帧并按真实 pts 分区选点。
fn _extract_frames_select(
    video_path: &str,
    duration: f64,
    config: &Config,
    stop: &dyn CancelFlag,
    per_point: i64,
    ctx: &VideoCtx,
) -> Result<Vec<RawFrame>, String> {
    if stop.is_cancelled() {
        return Ok(Vec::new());
    }
    let is_rv = _is_rv(video_path);
    let expr = _select_filter_expr(duration, config.sampling_points, per_point, is_rv);
    let vf = format!("select='{expr}',{},showinfo", _extract_frame_vf(config));
    let mut cmd = vec![ctx.tools.ffmpeg.clone(), "-y".into()];
    if !is_rv {
        cmd.extend(["-skip_frame".into(), "nokey".into()]);
    }
    cmd.extend([
        "-i".into(),
        to_long_path(video_path).to_string_lossy().into_owned(),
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
        return Ok(Vec::new());
    };
    let jpeg_ranges = _split_jpegs(&stdout);
    let pts = _showinfo_pts(stderr.as_deref().unwrap_or(&[]));
    if jpeg_ranges.is_empty() || pts.len() != jpeg_ranges.len() {
        debug!(
            "select 帧序不齐 ({}): jpegs={} pts={}",
            Path::new(video_path)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default(),
            jpeg_ranges.len(),
            pts.len()
        );
        return Ok(Vec::new());
    }
    let mut by_ts: HashMap<u64, Vec<u8>> = HashMap::new();
    let mut key_ts: Vec<f64> = Vec::new();
    for (raw_t, (start, end)) in pts.into_iter().zip(jpeg_ranges) {
        let t = if raw_t == 0.0 { 0.0 } else { raw_t };
        if let std::collections::hash_map::Entry::Vacant(e) = by_ts.entry(t.to_bits()) {
            e.insert(stdout[start..end].to_vec());
            key_ts.push(t);
        }
    }
    key_ts.sort_by(|a, b| a.total_cmp(b));
    let samples = select_point_samples(duration, &key_ts, config.sampling_points, per_point);
    Ok(samples
        .into_iter()
        .filter_map(|(t, pi)| by_ts.get(&t.to_bits()).map(|j| (t, j.clone(), pi)))
        .collect())
}

/// 弱索引容器与 RealMedia 单遍抽帧入口。
fn _probe_and_extract_slow(
    video_path: &str,
    config: &Config,
    stop: &dyn CancelFlag,
    per_point: i64,
    ctx: &VideoCtx,
) -> Result<(VideoMeta, Vec<Frame>), String> {
    let meta = probe_meta(video_path, stop, ctx);
    if stop.is_cancelled() || meta == VideoMeta::default() {
        return Ok((meta, Vec::new()));
    }
    let duration = _meta_duration(&meta);
    let raw_frames = _extract_frames_select(video_path, duration, config, stop, per_point, ctx)?;
    let name = Path::new(video_path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    debug!("[slow] {name}: 单遍 select ×{}", raw_frames.len());
    let frames = if !stop.is_cancelled() && !raw_frames.is_empty() {
        preprocess_frames(raw_frames, Some(config.frame_max_side as u32))
    } else {
        Vec::new()
    };
    Ok((meta, frames))
}

// ── 快速路径与对外入口 ──

/// 点位短读关键帧时间戳。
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

/// 错位短读探针与 concat 抽帧。
fn _probe_and_extract_direct(
    video_path: &str,
    config: &Config,
    stop: &dyn CancelFlag,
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
                _staggered_keyframe_probe(video_path, config, stop, duration, meta.start_time, ctx)?
            } else {
                None
            };
            if stop.is_cancelled() {
                return Ok((meta, Vec::new()));
            }
            if let Some(ts) = &key_ts {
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
    let raw_frames = _extract_frames_resilient(
        video_path,
        &samples,
        config,
        stop,
        frame_rate,
        meta.start_time,
        duration,
        ctx,
    )?;
    let frames = if !stop.is_cancelled() {
        preprocess_frames(raw_frames, Some(config.frame_max_side as u32))
    } else {
        Vec::new()
    };
    Ok((meta, frames))
}

/// Tagger 点位短读抽帧入口。
pub fn probe_and_extract_point_keyframes(
    video_path: &str,
    config: &Config,
    stop: &dyn CancelFlag,
    ctx: &VideoCtx,
) -> Result<(VideoMeta, Vec<Frame>), String> {
    if stop.is_cancelled() || ctx.tools.ffprobe.is_empty() || ctx.tools.ffmpeg.is_empty() {
        return Ok((VideoMeta::default(), Vec::new()));
    }
    if _is_slow_container(video_path) {
        return _probe_and_extract_slow(video_path, config, stop, 1, ctx);
    }
    let (meta, key_ts) = match _cache_lookup(video_path, config, "point") {
        Some(cached) => cached,
        None => {
            let meta = probe_meta(video_path, stop, ctx);
            if stop.is_cancelled() || meta == VideoMeta::default() {
                return Ok((meta, Vec::new()));
            }
            let duration = _meta_duration(&meta);
            let key_ts = if duration > 0.0 {
                _point_key_ts(video_path, config, stop, duration, meta.start_time, ctx)?
            } else {
                None
            };
            if stop.is_cancelled() {
                return Ok((meta, Vec::new()));
            }
            if let Some(ts) = &key_ts {
                _cache_store(video_path, config, "point", &meta, ts);
            }
            (meta, key_ts.unwrap_or_default())
        }
    };
    let duration = _meta_duration(&meta);
    let samples: Vec<(f64, i64)> = if duration <= 0.0 {
        vec![(0.0, 0)]
    } else {
        let positions = _point_positions(duration, config.sampling_points);
        key_ts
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
            .collect()
    };
    let frame_rate = meta
        .video
        .as_ref()
        .and_then(|v| v.frame_rate)
        .unwrap_or(0.0);
    let raw_frames = _extract_frames_resilient(
        video_path,
        &samples,
        config,
        stop,
        frame_rate,
        meta.start_time,
        duration,
        ctx,
    )?;
    let frames = if !stop.is_cancelled() {
        preprocess_frames(raw_frames, Some(config.frame_max_side as u32))
    } else {
        Vec::new()
    };
    Ok((meta, frames))
}

/// 探测元数据并按策略抽取关键帧。
pub fn probe_and_extract_keyframes(
    video_path: &str,
    config: &Config,
    stop: &dyn CancelFlag,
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
        return _probe_and_extract_slow(video_path, config, stop, config.frames_per_point, ctx);
    }
    _probe_and_extract_direct(video_path, config, stop, ctx)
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

    fn showinfo_stderr(n: usize) -> Vec<u8> {
        let mut s = String::new();
        for i in 0..n {
            s.push_str(&format!(
                "[Parsed_showinfo_0 @ 0] n: {i} pts: {i} pts_time:{:.4}\n",
                i as f64 * _CONCAT_SEG_DUR
            ));
        }
        s.into_bytes()
    }

    fn round3(v: &[(f64, i64)]) -> Vec<(f64, i64)> {
        v.iter()
            .map(|(t, pi)| ((t * 1000.0).round() / 1000.0, *pi))
            .collect()
    }

    fn meta_json(format_name: &str, start_time: &str) -> Value {
        json!({
            "format": {"duration": "100.0", "start_time": start_time, "format_name": format_name},
            "streams": [{"codec_type": "video", "avg_frame_rate": "24/1", "r_frame_rate": "24/1"}],
        })
    }

    fn routing_cfg(points: i64, per_point: i64) -> Config {
        Config {
            sampling_points: points,
            frames_per_point: per_point,
            ..Config::default()
        }
    }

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

    // ═══ 解析与基础工具 ═══

    #[test]
    fn creation_time_parsing() {
        assert_eq!(
            _parse_format(&json!({"tags": {"creation_time": "2023-06-01T10:00:00.000000Z"}}))
                .unwrap()
                .creation_time,
            "2023-06-01T10:00:00.000000Z"
        );
        assert_eq!(
            _parse_format(&json!({"tags": {"creation_time": "0000-00-00T00:00:00.000000Z"}}))
                .unwrap()
                .creation_time,
            ""
        );
        assert_eq!(_parse_format(&json!({"tags": {}})).unwrap().creation_time, "");
    }

    #[test]
    fn frame_rate_and_tau() {
        assert!((_parse_frame_rate("30000/1001") - 29.97).abs() < 1e-2);
        assert_eq!(_parse_frame_rate("25"), 25.0);
        assert_eq!(_parse_frame_rate(""), 0.0);
        assert_eq!(_parse_frame_rate("0/0"), 0.0);

        let (v, _) = _parse_streams(&json!({"streams": [{
            "codec_type": "video", "avg_frame_rate": "30000/1001", "r_frame_rate": "1000/1"
        }]}))
        .unwrap();
        assert!((v.unwrap().frame_rate.unwrap() - 29.97).abs() < 1e-2);

        let (v2, _) = _parse_streams(&json!({"streams": [{
            "codec_type": "video", "avg_frame_rate": "0/0", "r_frame_rate": "25/1"
        }]}))
        .unwrap();
        assert_eq!(v2.unwrap().frame_rate, Some(25.0));

        assert_eq!(_frame_tau(1000.0), 0.01);
        assert_eq!(_frame_tau(2.0), 0.1);
        assert_eq!(_frame_tau(0.0), 0.033);
        assert!((_frame_tau(29.97) - 1.0 / 29.97).abs() < 1e-12);
    }

    #[test]
    fn anchor_indices_and_csv() {
        assert_eq!(_anchor_keyframe_indices(100, 5), vec![0, 25, 50, 74, 99]);
        assert_eq!(_anchor_keyframe_indices(4, 2), vec![0, 3]);
        assert_eq!(_kf_from_csv_line(b"1.234567,K_"), Some(1.234567));
        assert_eq!(_kf_from_csv_line(b"1.234567,__"), None);
        assert_eq!(_kf_from_csv_line(b"N/A,K"), None);
        assert_eq!(_kf_from_csv_line(b"-0.5,K"), None);
        assert_eq!(_kf_times(b"1.0,K_\n2.0,__\n3.0,K_\n1.0,K_\n"), vec![1.0, 3.0]);
    }

    // ═══ 点位分区与错位探针 ═══

    #[test]
    fn point_regions_centered() {
        let r = _point_regions(20.0, 5);
        let bounds: Vec<(f64, f64)> = r
            .iter()
            .map(|&(_, _, lo, hi)| ((lo * 1000.0).round() / 1000.0, (hi * 1000.0).round() / 1000.0))
            .collect();
        assert_eq!(
            bounds,
            vec![(0.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 20.0)]
        );
        let r1 = _point_regions(6.0, 1);
        assert_eq!((r1[0].2, r1[0].3), (0.0, 6.0));
        let r_cap = _point_regions(7200.0, 9);
        assert_eq!((r_cap[0].2.round(), r_cap[0].3.round()), (340.0, 460.0));
    }

    #[test]
    fn staggered_probe_right_biased_targets() {
        let tools = empty_tools();
        let runner = MockRunner::fixed(b"26.442,K_\n76.442,K_\n".to_vec());
        let cfg = routing_cfg(2, 3);
        let kf = _staggered_keyframe_probe(
            "Z:\\a.mp4",
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            100.0,
            1.442,
            &ctx(&tools, &runner),
        )
        .unwrap()
        .unwrap();
        assert_eq!(kf, vec![25.0, 75.0]);
        let calls = runner.calls.lock().unwrap();
        let cmd = &calls[0].0;
        let idx = cmd.iter().position(|c| c == "-read_intervals").unwrap();
        let targets: Vec<f64> = cmd[idx + 1]
            .split(',')
            .filter_map(|s| s.strip_suffix("%+#3"))
            .filter_map(|v| v.parse::<f64>().ok())
            .map(|v| ((v - 1.442) * 1000.0).round() / 1000.0)
            .collect();
        assert_eq!(targets.len(), 8);
        for (_, p, lo, hi) in _point_regions(100.0, 2) {
            let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
            assert!(!targets.contains(&r3(lo)));
            assert!(targets.contains(&r3(p)));
            assert!(targets.contains(&r3(hi)));
        }
    }

    #[test]
    fn staggered_probe_includes_point_itself() {
        let tools = empty_tools();
        let runner = MockRunner::fixed(Vec::new());
        let cfg = routing_cfg(7, 1);
        let _ = _staggered_keyframe_probe(
            "Z:\\a.mp4",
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
            assert!(targets.iter().any(|t| (*t - 1.442 - p).abs() < 5e-4));
        }
        assert_eq!(targets.len(), 14);
    }

    // ═══ 分区选帧 ═══

    #[test]
    fn select_point_samples_centered() {
        let s = select_point_samples(100.0, &[11.0, 29.9, 51.0, 89.0], 5, 1);
        assert_eq!(s, vec![(11.0, 0), (29.9, 1), (51.0, 2), (89.0, 4)]);
        assert_eq!(round3(&select_point_samples(100.0, &[45.0, 53.0], 3, 1)), vec![(53.0, 1)]);
        assert_eq!(
            round3(&select_point_samples(100.0, &[45.0, 46.5, 53.5, 55.0], 3, 2)),
            vec![(45.0, 1), (55.0, 1)]
        );
        assert_eq!(select_point_samples(12.0, &[4.0], 3, 1), vec![(4.0, 0)]);
        assert_eq!(select_point_samples(8.0, &[], 5, 1), Vec::<(f64, i64)>::new());
        assert_eq!(select_point_samples(100.0, &[50.0], 2, 1), Vec::<(f64, i64)>::new());
        assert_eq!(select_point_samples(0.0, &[], 5, 1), vec![(0.0, 0)]);
        assert_eq!(
            select_point_samples(0.0, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 1),
            vec![(0.0, 0), (4.0, 1), (6.0, 2)]
        );
    }

    // ═══ 元数据与命令格式 ═══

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
    }

    #[test]
    fn extract_single_frame_cmd_and_clamp() {
        let tools = empty_tools();
        let runner = MockRunner::fixed(b"\xff\xd8fake".to_vec());
        let cfg = Config::default();
        let f = _extract_frame(
            "Z:\\v.mp4",
            9.98,
            2,
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            10.0,
            &ctx(&tools, &runner),
        )
        .unwrap()
        .unwrap();
        assert_eq!(f.2, 2);
        let calls = runner.calls.lock().unwrap();
        let (cmd, timeout) = &calls[0];
        assert!(cmd.contains(&"-threads".to_string()));
        let ss_idx = cmd.iter().position(|c| c == "-ss").unwrap();
        assert_eq!(cmd[ss_idx + 1], "9.950000");
        let i_idx = cmd.iter().position(|c| c == "-i").unwrap();
        assert_eq!(cmd[i_idx + 1], to_long_path("Z:\\v.mp4").to_string_lossy());
        assert_eq!(*timeout, _EXTRACT_FRAME_TIMEOUT_SEC);
    }

    #[test]
    fn extract_frames_concat_cmd_and_script() {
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
        let (frames, produced) = _extract_frames_concat(
            "Z:\\it's.mkv",
            &[(10.0, 1)],
            &cfg,
            &crate::similarity::AtomicCancel::new(),
            0.0,
            2.8,
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert_eq!(produced, 1);
        let frames = frames.unwrap();
        assert_eq!(frames[0].0, 10.0);
        assert_eq!(frames[0].2, 1);
        let content = script_captured.lock().unwrap().clone().unwrap();
        let lp = to_long_path("Z:\\it's.mkv")
            .to_string_lossy()
            .replace('\'', "'\\''");
        assert_eq!(
            content,
            format!("ffconcat version 1.0\nfile '{lp}'\ninpoint 12.801000\noutpoint 12.816500\nduration 1.0\n")
        );
        let calls = runner.calls.lock().unwrap();
        let vf_idx = calls[0].0.iter().position(|c| c == "-vf").unwrap();
        assert!(calls[0].0[vf_idx + 1].ends_with(",showinfo,setpts=N/TB"));
    }

    // ═══ concat 帧序与严格步长校验 ═══

    #[test]
    fn concat_pts_out_of_order_repaired() {
        let tools = empty_tools();
        let j0 = noise_jpeg_variant(0);
        let j1 = noise_jpeg_variant(1);
        let out: Vec<u8> = [j1.clone(), j0.clone()].concat();
        let stderr = b"[Parsed_showinfo_0 @ 0] n: 0 pts: 0 pts_time:1.0840\n\
[Parsed_showinfo_0 @ 0] n: 1 pts: 1 pts_time:0.0840\n"
            .to_vec();
        let runner = MockRunner::new(Box::new(move |_, _| {
            Ok((Some(0), Some(out.clone()), Some(stderr.clone())))
        }));
        let (frames, produced) = _extract_frames_concat(
            "Z:\\v.mp4",
            &[(0.0, 0), (50.0, 1)],
            &Config::default(),
            &crate::similarity::AtomicCancel::new(),
            30.0,
            0.0,
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert_eq!(produced, 2);
        let frames = frames.unwrap();
        assert_eq!(frames[0].1, j0);
        assert_eq!(frames[1].1, j1);
    }

    #[test]
    fn concat_pts_non_grid_and_duplicate_rejected() {
        let tools = empty_tools();
        for pts_vals in [vec![0.0, 1.0, 3.0, 3.958], vec![0.0, 1.0, 1.0, 2.0]] {
            let out: Vec<u8> = (0..pts_vals.len())
                .flat_map(|i| noise_jpeg_variant(i as u32))
                .collect();
            let stderr: Vec<u8> = pts_vals
                .iter()
                .enumerate()
                .map(|(i, p)| format!("[Parsed_showinfo_0 @ 0] n: {i} pts_time:{p}\n"))
                .collect::<String>()
                .into_bytes();
            let runner = MockRunner::new(Box::new(move |_, _| {
                Ok((Some(0), Some(out.clone()), Some(stderr.clone())))
            }));
            let samples: Vec<(f64, i64)> = (0..pts_vals.len())
                .map(|i| (i as f64 * 10.0, i as i64))
                .collect();
            let (frames, produced) = _extract_frames_concat(
                "Z:\\v.mkv",
                &samples,
                &Config::default(),
                &crate::similarity::AtomicCancel::new(),
                24.0,
                0.0,
                &ctx(&tools, &runner),
            )
            .unwrap();
            assert!(frames.is_none());
            assert_eq!(produced, pts_vals.len());
        }
    }

    // ═══ 慢速单遍 select 路径 ═══

    #[test]
    fn routing_slow_single_pass_select() {
        let tools = FFmpegTools {
            ffmpeg: "ffmpeg-mock".into(),
            ffprobe: "ffprobe-mock".into(),
        };
        let meta = meta_json("mpeg", "0.0");
        let j0 = noise_jpeg_variant(0);
        let j1 = noise_jpeg_variant(1);
        let stderr = b"[Parsed_showinfo_2 @ 0] n:0 pts_time:16.0\n\
[Parsed_showinfo_2 @ 0] n:1 pts_time:50.0\n"
            .to_vec();
        let runner = MockRunner::new(Box::new(move |cmd: &[String], _| {
            if cmd.iter().any(|c| c == "-print_format") {
                return Ok((
                    Some(0),
                    Some(serde_json::to_vec(&meta).unwrap()),
                    Some(Vec::new()),
                ));
            }
            let out: Vec<u8> = [j0.clone(), j1.clone()].concat();
            Ok((Some(0), Some(out), Some(stderr.clone())))
        }));
        let (info, frames) = probe_and_extract_keyframes(
            "Z:\\v.mpg",
            &routing_cfg(3, 1),
            &crate::similarity::AtomicCancel::new(),
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert_eq!(info.duration, 100.0);
        assert_eq!(frames.len(), 2);
        let calls = runner.calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        let ff_cmd = &calls[1].0;
        assert!(ff_cmd.contains(&"-skip_frame".to_string()));
        assert!(!ff_cmd.contains(&"-threads".to_string()));
        let vf = &ff_cmd[ff_cmd.iter().position(|c| c == "-vf").unwrap() + 1];
        assert!(vf.contains("select='") && !vf.contains("key*("));
    }

    #[test]
    fn routing_rm_uses_key_select() {
        let tools = FFmpegTools {
            ffmpeg: "ffmpeg-mock".into(),
            ffprobe: "ffprobe-mock".into(),
        };
        let meta = meta_json("rm", "0.0");
        let j0 = noise_jpeg_variant(0);
        let stderr = b"[Parsed_showinfo_2 @ 0] n:0 pts_time:50.0\n".to_vec();
        let runner = MockRunner::new(Box::new(move |cmd: &[String], _| {
            if cmd.iter().any(|c| c == "-print_format") {
                return Ok((
                    Some(0),
                    Some(serde_json::to_vec(&meta).unwrap()),
                    Some(Vec::new()),
                ));
            }
            Ok((Some(0), Some(j0.clone()), Some(stderr.clone())))
        }));
        let (_, frames) = probe_and_extract_keyframes(
            "Z:\\v.rm",
            &routing_cfg(3, 1),
            &crate::similarity::AtomicCancel::new(),
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert_eq!(frames.len(), 1);
        let calls = runner.calls.lock().unwrap();
        let ff_cmd = &calls[1].0;
        assert!(!ff_cmd.contains(&"-skip_frame".to_string()));
        let vf = &ff_cmd[ff_cmd.iter().position(|c| c == "-vf").unwrap() + 1];
        assert!(vf.contains("key*("));
    }

    // ═══ 二分与单帧短路 ═══

    #[test]
    fn bad_segment_bisects_and_single_skips_concat() {
        let samples: Vec<(f64, i64)> = (0..8).map(|i| (i as f64, 0)).collect();
        let concat_lens: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
        let single_ss: Arc<Mutex<Vec<f64>>> = Arc::new(Mutex::new(Vec::new()));
        let cl = concat_lens.clone();
        let ss = single_ss.clone();
        let runner = MockRunner::new(Box::new(move |cmd: &[String], _| {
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
                cl.lock().unwrap().push(inpoints.len());
                let bad = inpoints.iter().any(|t| (t - 2.001).abs() < 1e-9);
                let n = if bad { inpoints.len() - 1 } else { inpoints.len() };
                let mut out = Vec::new();
                for t in inpoints.iter().take(n) {
                    out.extend(noise_jpeg_variant((*t * 1000.0) as u32 + 100));
                }
                return Ok((Some(0), Some(out), Some(showinfo_stderr(n))));
            }
            let ts: f64 = cmd[cmd.iter().position(|c| c == "-ss").unwrap() + 1]
                .parse()
                .unwrap();
            ss.lock().unwrap().push(ts);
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
            0.0,
            100.0,
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert_eq!(frames.len(), 8);
        assert_eq!(*concat_lens.lock().unwrap(), vec![8, 4, 2, 2, 4]);
        assert_eq!(*single_ss.lock().unwrap(), vec![2.05, 3.05]);
    }

    #[test]
    fn zero_produced_short_circuits_to_single_frame() {
        let samples: Vec<(f64, i64)> = (0..4).map(|i| (i as f64, 0)).collect();
        let concat_calls: Arc<Mutex<usize>> = Arc::new(Mutex::new(0));
        let single_calls: Arc<Mutex<usize>> = Arc::new(Mutex::new(0));
        let cc = concat_calls.clone();
        let sc = single_calls.clone();
        let runner = MockRunner::new(Box::new(move |cmd: &[String], _| {
            if cmd.iter().any(|c| c == "concat") {
                *cc.lock().unwrap() += 1;
                return Ok((Some(1), Some(Vec::new()), Some(Vec::new())));
            }
            *sc.lock().unwrap() += 1;
            Ok((Some(0), Some(noise_jpeg_variant(1)), Some(Vec::new())))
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
            0.0,
            100.0,
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert_eq!(frames.len(), 4);
        assert_eq!(*concat_calls.lock().unwrap(), 1);
        assert_eq!(*single_calls.lock().unwrap(), 4);
    }

    // ═══ 探针缓存 ═══

    static CACHE_TEST_LOCK: Mutex<()> = Mutex::new(());

    type ProbeCounts = Arc<(
        std::sync::atomic::AtomicUsize,
        std::sync::atomic::AtomicUsize,
    )>;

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
            Ok((Some(0), Some(noise_jpeg_variant(7)), Some(Vec::new())))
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
    fn probe_cache_hit_and_point_isolation() {
        let _g = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let video = dir.path().join("a.mp4");
        std::fs::write(&video, vec![b'A'; 1024]).unwrap();
        let cache_file = dir.path().join("probe_kf_cache.db");
        init_probe_cache(&cache_file.to_string_lossy());
        let counts = cache_counts();
        let runner = cache_runner(
            meta_json("matroska,webm", "0.0"),
            b"10.0,K_\n50.0,K_\n".to_vec(),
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
        let (_, f1) = _probe_and_extract_direct(&vp, &cfg, &stop, &vctx).unwrap();
        let (_, f2) = _probe_and_extract_direct(&vp, &cfg, &stop, &vctx).unwrap();
        assert_eq!(count(&counts, 0), 1);
        assert_eq!(count(&counts, 1), 1);
        assert_eq!(f1.len(), f2.len());
        _probe_and_extract_direct(&vp, &routing_cfg(5, 4), &stop, &vctx).unwrap();
        assert_eq!(count(&counts, 0), 2);
        // point 缓存不随 frames_per_point 失效
        probe_and_extract_point_keyframes(&vp, &routing_cfg(5, 2), &stop, &vctx).unwrap();
        probe_and_extract_point_keyframes(&vp, &routing_cfg(5, 6), &stop, &vctx).unwrap();
        assert_eq!(count(&counts, 0), 3);
        clear_probe_cache();
    }

    #[test]
    fn point_keyframes_map_to_nearest_point() {
        let _g = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_probe_cache();
        let counts = cache_counts();
        let runner = cache_runner(
            meta_json("matroska,webm", "0.0"),
            b"9.0,K_\n31.5,K_\n69.0,K_\n91.0,K_\n".to_vec(),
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
            &ctx(&tools, &runner),
        )
        .unwrap();
        assert_eq!(
            frames
                .iter()
                .map(|f| (f.ts, f.point_index))
                .collect::<Vec<_>>(),
            vec![(9.0, 0), (31.5, 1), (69.0, 3), (91.0, 4)]
        );
        clear_probe_cache();
    }
}
