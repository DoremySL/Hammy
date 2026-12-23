"""视频探测与关键帧抽取。"""
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any, Set

from .env import logger, SUBPROCESS_KWARGS
from .subprocess_registry import register_subprocess, unregister_subprocess
from .dependencies import ffmpeg_tools
from .config import Config
from .preprocess import RawFrame, preprocess_frames
from .utils import safe_int, safe_float, path_stat, to_long_path
from .types import Frame


# ── 抽帧策略常量 ──
_NUDGE_SEC = 0.05
_STAGGER_TARGET_MAX = 12
_CONCAT_PTS_FIX = ",setpts=N/TB"
_CONCAT_SEG_DUR = 1.0
_CONCAT_PTS_TOL = 0.025
_SHOWINFO_PTS_RE = re.compile(rb"Parsed_showinfo_\d+[^\r\n]*?pts_time:([-0-9.]+)")
_SLOW_EXTS = (".ts", ".mts", ".m2ts", ".mpg", ".mpeg", ".vob", ".flv", ".rm", ".rmvb")
_RV_EXTS = (".rm", ".rmvb")

# ── 探针缓存 ──
_PROBE_CACHE_SCHEMA = 4
_PROBE_FP_CHUNK = 256 * 1024

# ── 子进程超时（秒）──
_PROBE_META_TIMEOUT_SEC = 15.0
_PROBE_KEYFRAMES_TIMEOUT_SEC = 60.0
_EXTRACT_FRAME_TIMEOUT_SEC = 30.0
_EXTRACT_CONCAT_TIMEOUT_SEC = 120.0
_EXTRACT_SLOW_TIMEOUT_SEC = 300.0

# ── 点位分区半径（秒）──
_PROBE_WINDOW_HALF_MIN = 5.0
_PROBE_WINDOW_HALF_MAX = 60.0
_KF_MIN_GAP_SEC = 1.0


def run_subprocess_with_cancel(cmd: list, timeout: float, stop_event: threading.Event,
                               text: bool = False) -> Tuple[Optional[int], Any, Any]:
    """运行可取消子进程；取消或超时返回 (None, None, None)。"""
    p = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        encoding="utf-8" if text else None, errors="replace" if text else None,
        **SUBPROCESS_KWARGS)
    register_subprocess(p)
    try:
        deadline = time.time() + timeout
        while True:
            if stop_event.is_set() or time.time() > deadline:
                p.terminate()
                try:
                    p.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    p.kill()
                    try:
                        p.communicate(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
                return None, None, None
            try:
                out, err = p.communicate(timeout=0.1)
            except subprocess.TimeoutExpired:
                continue
            return p.returncode, out, err
    finally:
        unregister_subprocess(p)


def _parse_frame_rate(rate_str: str) -> float:
    """分数帧率转浮点数。"""
    if not rate_str:
        return 0.0
    if '/' in rate_str:
        num, _, den = rate_str.partition('/')
        d = safe_float(den)
        return safe_float(num) / d if d else 0.0
    return safe_float(rate_str)


def _parse_format(fmt: Dict[str, Any]) -> Dict[str, Any]:
    """解析 ffprobe format 段。"""
    meta: Dict[str, Any] = {
        "duration": 0.0, "start_time": 0.0, "creation_time": "",
        "size": 0, "container_title": "",
        "video": {}, "audio": [],
    }
    meta["duration"] = safe_float(fmt.get("duration"))
    meta["start_time"] = max(0.0, safe_float(fmt.get("start_time")))
    meta["size"] = safe_int(fmt.get("size"))

    tags = fmt.get("tags", {})
    ct = tags.get("creation_time", "")
    meta["creation_time"] = ct if ct and not ct.startswith("0000") else ""
    meta["container_title"] = tags.get("title", "")
    return meta


def _parse_streams(data: Dict[str, Any]) -> Dict[str, Any]:
    """解析 ffprobe streams 段。"""
    video: Dict[str, Any] = {}
    audio_list: List[Dict[str, Any]] = []

    for stream in data.get("streams", []):
        codec_type = stream.get("codec_type")
        if codec_type == "video" and not video:
            fr = (_parse_frame_rate(stream.get("avg_frame_rate", ""))
                  or _parse_frame_rate(stream.get("r_frame_rate", "")))
            video = {
                "codec": stream.get("codec_name"),
                "width": safe_int(stream.get("width"), None),
                "height": safe_int(stream.get("height"), None),
                "frame_rate": fr if fr > 0 else None,
                "bit_rate": safe_int(stream.get("bit_rate"), None),
                "pix_fmt": stream.get("pix_fmt"),
                "profile": stream.get("profile"),
                "field_order": stream.get("field_order"),
                "duration": safe_float(stream.get("duration"), None),
                "display_aspect_ratio": stream.get("display_aspect_ratio"),
                "color_space": stream.get("color_space"),
                "color_range": stream.get("color_range"),
                "color_transfer": stream.get("color_transfer"),
                "color_primaries": stream.get("color_primaries"),
                "level": safe_int(stream.get("level"), None),
            }
        elif codec_type == "audio":
            audio_list.append({
                "codec": stream.get("codec_name"),
                "channels": safe_int(stream.get("channels"), None),
                "sample_rate": safe_int(stream.get("sample_rate"), None),
                "channel_layout": stream.get("channel_layout"),
                "language": stream.get("tags", {}).get("language"),
                "bit_rate": safe_int(stream.get("bit_rate"), None),
            })

    return {"video": video, "audio": audio_list}


def _parse_metadata(data: Dict[str, Any]) -> Dict[str, Any]:
    """合并 format 与 streams 元数据。"""
    meta = _parse_format(data.get("format", {}))
    streams = _parse_streams(data)
    meta["video"] = streams["video"]
    meta["audio"] = streams["audio"]
    return meta


def _probe_meta(video_path: str, stop_event: threading.Event) -> Dict[str, Any]:
    """ffprobe 探测容器与流元数据。"""
    entries = ("format=duration,start_time,size:"
               "format_tags=creation_time,title:"
               "stream=codec_name,codec_type,width,height,avg_frame_rate,r_frame_rate,"
               "bit_rate,pix_fmt,profile,field_order,duration,"
               "display_aspect_ratio,color_space,color_range,color_transfer,"
               "color_primaries,level,"
               "sample_rate,channels,channel_layout:"
               "stream_tags=language")
    cmd = [
        ffmpeg_tools.ffprobe, "-v", "quiet", "-print_format", "json",
        "-show_entries", entries, to_long_path(video_path),
    ]
    try:
        rc, stdout, _ = run_subprocess_with_cancel(cmd, _PROBE_META_TIMEOUT_SEC, stop_event)
        if rc == 0 and stdout:
            return _parse_metadata(json.loads(stdout))
    except ValueError:
        logger.debug(f"ffprobe 元数据解析失败 ({Path(video_path).name})", exc_info=True)
    return {}


# ── 探针缓存（SQLite probe_kf_cache 表）──

_probe_db_path: Optional[Path] = None
_probe_init_lock = threading.Lock()
_initialized_probe_dbs: Set[str] = set()
_PROBE_KF_DDL = (
    "CREATE TABLE IF NOT EXISTS probe_kf_cache ("
    "cache_key TEXT PRIMARY KEY, "
    "fp TEXT NOT NULL, "
    "meta_json TEXT NOT NULL, "
    "key_ts_json TEXT NOT NULL)"
)


def _connect_probe(path: Path, init_wal: bool) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=30.0)
    if init_wal:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def _open_probe_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    key = str(path)
    conn = None
    try:
        with _probe_init_lock:
            need_init = not path.exists() or key not in _initialized_probe_dbs
            conn = _connect_probe(path, init_wal=need_init)
            if need_init:
                conn.execute(_PROBE_KF_DDL)
                _initialized_probe_dbs.add(key)
        return conn
    except sqlite3.DatabaseError:
        if conn is not None:
            conn.close()
        with _probe_init_lock:
            _initialized_probe_dbs.discard(key)
            for suffix in ("", "-wal", "-shm"):
                Path(key + suffix).unlink(missing_ok=True)
            conn = _connect_probe(path, init_wal=True)
            conn.execute(_PROBE_KF_DDL)
            _initialized_probe_dbs.add(key)
        return conn


def init_probe_cache(path: str) -> None:
    """绑定探针缓存库并清理过期 schema。"""
    global _probe_db_path
    _probe_db_path = Path(path)
    if not _probe_db_path.exists():
        return
    conn = _open_probe_db(_probe_db_path)
    try:
        conn.execute(
            "DELETE FROM probe_kf_cache WHERE cache_key NOT LIKE ?",
            (f"%:{_PROBE_CACHE_SCHEMA}",),
        )
        conn.commit()
    finally:
        conn.close()


def clear_probe_cache() -> None:
    """清空关键帧探针缓存表。"""
    if _probe_db_path is None or not _probe_db_path.exists():
        return
    conn = _open_probe_db(_probe_db_path)
    try:
        conn.execute("DELETE FROM probe_kf_cache")
        conn.commit()
    finally:
        conn.close()


def _file_fingerprint(video_path: str, size: int) -> Optional[str]:
    """文件头尾指纹 MD5。"""
    try:
        with open(to_long_path(video_path), "rb") as f:
            h = hashlib.md5()
            h.update(f.read(_PROBE_FP_CHUNK))
            if size > _PROBE_FP_CHUNK:
                f.seek(size - _PROBE_FP_CHUNK)
                h.update(f.read(_PROBE_FP_CHUNK))
    except OSError:
        return None
    return h.hexdigest()


def _cache_key(video_path: str, config: Config, kind: str) -> Optional[Tuple[str, int]]:
    """生成探针缓存键。"""
    try:
        st = path_stat(video_path)
    except OSError:
        return None
    per_point = config.frames_per_point if kind == "direct" else 0
    key = ":".join(str(x) for x in (st.st_size, st.st_mtime_ns,
                                    config.sampling_points, per_point,
                                    kind, _PROBE_CACHE_SCHEMA))
    return key, st.st_size


def _cache_lookup(video_path: str, config: Config,
                  kind: str) -> Optional[Tuple[Dict[str, Any], List[float]]]:
    """查询探针缓存并校验指纹。"""
    got = _cache_key(video_path, config, kind)
    if got is None or _probe_db_path is None or not _probe_db_path.exists():
        return None
    key, size = got
    conn = _open_probe_db(_probe_db_path)
    try:
        row = conn.execute(
            "SELECT fp, meta_json, key_ts_json FROM probe_kf_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    cached_fp, meta_json, key_ts_json = row
    fp = _file_fingerprint(video_path, size)
    if fp is None or fp != cached_fp:
        return None
    try:
        meta = json.loads(meta_json)
        key_ts = json.loads(key_ts_json)
    except ValueError:
        return None
    if not isinstance(meta, dict) or not isinstance(key_ts, list):
        return None
    return meta, [float(t) for t in key_ts]


def _cache_store(video_path: str, config: Config, kind: str,
                 meta: Dict[str, Any], key_ts: List[float]) -> None:
    """写入探针缓存。"""
    if _probe_db_path is None:
        return
    got = _cache_key(video_path, config, kind)
    if got is None:
        return
    key, size = got
    fp = _file_fingerprint(video_path, size)
    if fp is None:
        return
    meta_json = json.dumps(meta, ensure_ascii=False)
    key_ts_json = json.dumps(list(key_ts))
    conn = _open_probe_db(_probe_db_path)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO probe_kf_cache (cache_key, fp, meta_json, key_ts_json) "
            "VALUES (?, ?, ?, ?)",
            (key, fp, meta_json, key_ts_json),
        )
        conn.commit()
    finally:
        conn.close()


# ── 点位与关键帧探测 ──


def _kf_from_csv_line(raw: bytes) -> Optional[float]:
    """解析关键帧 CSV 行。"""
    parts = raw.decode("utf-8", errors="replace").strip().split(",")
    if len(parts) < 2 or "K" not in parts[1]:
        return None
    pts = parts[0].strip()
    if not pts or pts == "N/A":
        return None
    try:
        v = float(pts)
    except ValueError:
        return None
    return v if v >= 0 else None


def _point_positions(duration: float, points: int) -> List[float]:
    """点位居中分布位置。"""
    return [duration * (i + 0.5) / points for i in range(points)]


def _point_regions(duration: float, points: int) -> List[Tuple[int, float, float, float]]:
    """点位互斥分区 (索引, 位置, 起点, 终点)。"""
    positions = _point_positions(duration, points)
    spacing = duration / points
    radius = min(spacing / 2.0, _PROBE_WINDOW_HALF_MAX,
                 max(_PROBE_WINDOW_HALF_MIN, spacing / 6))
    return [(i, p, max(0.0, p - radius), min(duration, p + radius))
            for i, p in enumerate(positions)]


def _probe_csv(video_path: str, spec: str,
               stop_event: threading.Event) -> Optional[bytes]:
    """按 read_intervals 读取 packet CSV。"""
    cmd = [
        ffmpeg_tools.ffprobe, "-v", "quiet",
        "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,flags",
        "-of", "csv=p=0",
        "-read_intervals", spec,
        to_long_path(video_path),
    ]
    rc, stdout, _ = run_subprocess_with_cancel(cmd, _PROBE_KEYFRAMES_TIMEOUT_SEC, stop_event)
    if rc != 0 or not stdout:
        return None
    return stdout


def _staggered_keyframe_probe(video_path: str, config: Config, stop_event: threading.Event,
                              duration: float, start_time: float) -> Optional[List[float]]:
    """分区内错位短读探针，返回关键帧内容时间。"""
    regions = _point_regions(duration, config.sampling_points)
    n = min(_STAGGER_TARGET_MAX - 1, max(2, config.frames_per_point + 1))
    targets: List[float] = []
    for _, p, lo, hi in regions:
        w = hi - lo
        targets.append(p)
        if w > 1e-6:
            targets += [lo + w * i / n for i in range(1, n + 1)]
    spec = ",".join(f"{t + start_time:.3f}%+#3"
                    for t in sorted({round(t, 3) for t in targets}))
    stdout = _probe_csv(video_path, spec, stop_event)
    if stdout is None:
        return None
    found = {v for raw in stdout.splitlines()
             if (v := _kf_from_csv_line(raw)) is not None}
    return sorted(t - start_time for t in found)


# ── 单帧与 concat 抽帧 ──


def _extract_frame_vf(config: Config) -> str:
    """抽帧缩放滤镜：短边不超长边上限，长边封顶两倍。"""
    s = config.frame_max_side
    cap = s * 2
    k = f"min(1\\,min({s}/min(iw\\,ih)\\,{cap}/max(iw\\,ih)))"
    return f"scale='max(1\\,round(iw*{k}))':'max(1\\,round(ih*{k}))':flags=lanczos"


def _extract_single_frame(video_path: str, ts: float, vf: str,
                          stop_event: threading.Event,
                          duration: float = 0.0) -> Optional[bytes]:
    """按时间戳抽取单帧 JPEG。"""
    if stop_event.is_set():
        return None
    seek = ts + _NUDGE_SEC
    if duration > 0:
        seek = min(seek, max(0.0, duration - _NUDGE_SEC))
    cmd = [
        ffmpeg_tools.ffmpeg, "-y",
        "-threads", "1",
        "-ss", f"{seek:.6f}",
        "-i", to_long_path(video_path),
        "-vframes", "1",
        "-vf", vf,
        "-pix_fmt", "yuvj444p",
        "-q:v", "2",
        "-f", "image2", "pipe:1",
    ]
    rc, stdout, stderr = run_subprocess_with_cancel(cmd, _EXTRACT_FRAME_TIMEOUT_SEC, stop_event)
    if rc == 0 and stdout and stdout[:2] == b"\xff\xd8":
        return stdout
    if stdout is not None:
        if stderr:
            logger.debug(f"ffmpeg 抽帧返回异常 ({Path(video_path).name}@{ts:.3f}s): "
                         f"{stderr.decode('utf-8', 'ignore')[:200]}")
        else:
            logger.debug(f"ffmpeg 抽帧输出非 JPEG 或过小 ({Path(video_path).name}@{ts:.3f}s, "
                         f"size={len(stdout)} bytes, header={stdout[:4].hex()})")
    return None


def _extract_frame(video_path: str, ts: float, point_index: int, config: Config,
                   stop_event: threading.Event,
                   duration: float = 0.0) -> Optional[RawFrame]:
    jpeg = _extract_single_frame(video_path, ts, _extract_frame_vf(config),
                                 stop_event, duration=duration)
    if jpeg:
        return (ts, jpeg, point_index)
    return None


def _frame_tau(frame_rate: float) -> float:
    """帧间隔估计。"""
    if frame_rate > 1:
        return max(0.01, min(0.1, 1.0 / frame_rate))
    return 0.033


def _split_jpegs(data: bytes) -> List[bytes]:
    """按 SOI/EOI 切分串联 JPEG 流。"""
    out: List[bytes] = []
    i = 0
    while True:
        start = data.find(b"\xff\xd8", i)
        if start < 0:
            break
        end = data.find(b"\xff\xd9", start)
        if end < 0:
            break
        end += 2
        out.append(data[start:end])
        i = end
    return out


def _write_ffconcat_script(video_path: str, segments) -> str:
    """生成 ffconcat 临时脚本。"""
    safe_path = to_long_path(video_path).replace("'", "'\\''")
    lines = ["ffconcat version 1.0"]
    for lo, hi in segments:
        lines.append(f"file '{safe_path}'")
        lines.append(f"inpoint {lo:.6f}")
        lines.append(f"outpoint {hi:.6f}")
        lines.append(f"duration {_CONCAT_SEG_DUR}")
    fd, path = tempfile.mkstemp(suffix=".ffconcat")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
    except Exception:
        os.unlink(path)
        raise
    return path


def _extract_frames_concat(video_path: str, samples: List[Tuple[float, int]], config: Config,
                           stop_event: threading.Event, frame_rate: float,
                           start_time: float = 0.0) -> Tuple[Optional[List[RawFrame]], int]:
    """单进程 concat 批量抽帧，返回 (帧列表或 None, 实际出图数)。"""
    if stop_event.is_set():
        return None, 0
    half_tau = 0.5 * _frame_tau(frame_rate)
    epochs = [(t + start_time + 0.001, t + start_time + half_tau) for t, _ in samples]
    script = _write_ffconcat_script(video_path, epochs)
    try:
        cmd = [
            ffmpeg_tools.ffmpeg, "-y",
            "-threads", "1",
            "-skip_frame", "nokey",
            "-f", "concat", "-safe", "0", "-i", script,
            "-fps_mode", "passthrough",
            "-vf", _extract_frame_vf(config) + ",showinfo" + _CONCAT_PTS_FIX,
            "-pix_fmt", "yuvj444p", "-q:v", "2",
            "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
        ]
        rc, stdout, stderr = run_subprocess_with_cancel(cmd, _EXTRACT_CONCAT_TIMEOUT_SEC, stop_event)
        if rc != 0 or not stdout:
            return None, 0
        jpegs = _split_jpegs(stdout)
        stderr = stderr or b""
        pts = [float(x) for x in _SHOWINFO_PTS_RE.findall(stderr)]
        order = sorted(range(len(jpegs)), key=lambda i: pts[i]) if len(pts) == len(jpegs) else []
        bad_step = any(abs((pts[order[k]] - pts[order[k - 1]]) - _CONCAT_SEG_DUR) > _CONCAT_PTS_TOL
                       for k in range(1, len(order)))
        if len(jpegs) != len(samples) or len(pts) != len(jpegs) or bad_step:
            tail = " | ".join(stderr.decode("utf-8", "ignore").splitlines()[-3:])
            logger.debug(f"concat 帧序校验失败 ({Path(video_path).name}): "
                         f"jpegs={len(jpegs)} targets={len(samples)} pts={len(pts)} stderr={tail}")
            return None, len(jpegs)
        return [(t, jpegs[i], pi) for (t, pi), i in zip(samples, order)], len(jpegs)
    finally:
        try:
            os.unlink(script)
        except OSError:
            pass


def _extract_frames_resilient(video_path: str, samples: List[Tuple[float, int]],
                              config: Config, stop_event: threading.Event,
                              frame_rate: float, start_time: float = 0.0,
                              duration: float = 0.0) -> List[RawFrame]:
    """concat 抽帧，失败时二分或退回逐帧。"""
    if stop_event.is_set() or not samples:
        return []
    if len(samples) == 1:
        frame = _extract_frame(video_path, samples[0][0], samples[0][1], config,
                               stop_event, duration=duration)
        return [frame] if frame else []
    frames, produced = _extract_frames_concat(video_path, samples, config, stop_event,
                                              frame_rate, start_time=start_time)
    if frames is not None:
        return frames
    if produced == 0:
        out: List[RawFrame] = []
        for ts, pi in samples:
            if stop_event.is_set():
                break
            frame = _extract_frame(video_path, ts, pi, config, stop_event, duration=duration)
            if frame:
                out.append(frame)
        return out
    mid = len(samples) // 2
    return (_extract_frames_resilient(video_path, samples[:mid], config, stop_event,
                                      frame_rate, start_time=start_time, duration=duration)
            + _extract_frames_resilient(video_path, samples[mid:], config, stop_event,
                                        frame_rate, start_time=start_time, duration=duration))


# ── 分区选帧 ──


def _anchor_keyframe_indices(n_keyframes: int, points: int) -> List[int]:
    """均匀采样关键帧索引。"""
    step = (n_keyframes - 1) / (points - 1) if points > 1 else 0
    return [int(round(i * step)) for i in range(points)]


def _kf_gap_filter(cand: List[float], last: Optional[float]) -> List[float]:
    """按最小间隔过滤候选时间戳。"""
    out: List[float] = []
    for t in cand:
        if last is None or t - last > _KF_MIN_GAP_SEC:
            out.append(t)
            last = t
    return out


def select_point_samples(duration: float, key_ts: List[float],
                         points: int, per_point: int) -> List[Tuple[float, int]]:
    """按点位分区选取关键帧 (时间戳, 点位索引)。"""
    if duration <= 0:
        if not key_ts:
            return [(0.0, 0)]
        key_ts = _kf_gap_filter(key_ts, None)
        if len(key_ts) < points:
            return [(t, i) for i, t in enumerate(key_ts)]
        return [(key_ts[i], r)
                for r, i in enumerate(_anchor_keyframe_indices(len(key_ts), points))]
    regions = _point_regions(duration, points)
    out: List[Tuple[float, int]] = []
    seen: set = set()
    last_kf: Optional[float] = None
    for pi, p, lo, hi in regions:
        near = [t for t in key_ts if lo <= t <= hi and t not in seen]
        if near:
            near = _kf_gap_filter(near, last_kf)
        if not near:
            continue
        if len(near) <= per_point:
            chosen = near
        elif per_point == 1:
            chosen = [min(near, key=lambda t: abs(t - p))]
        else:
            chosen = [near[i] for i in _anchor_keyframe_indices(len(near), per_point)]
        seen.update(chosen)
        out.extend((t, pi) for t in chosen)
        last_kf = max(chosen)
    return out


# ── 慢速路径（弱索引容器与 RealMedia）──


def _is_slow_container(video_path: str) -> bool:
    return Path(video_path).suffix.lower() in _SLOW_EXTS


def _select_filter_expr(duration: float, points: int, per_point: int, is_rv: bool) -> str:
    """构建单遍 select 滤镜表达式。"""
    if duration > 0:
        regions = _point_regions(duration, points)
        spacing = duration / points
        region_w = regions[0][3] - regions[0][2]
        inter_gap = max(0.0, spacing - region_w)
        gap = max(_KF_MIN_GAP_SEC, min(inter_gap, region_w / max(4, per_point * 2)))
        reg_expr = "+".join(
            f"between(t\\,{max(0.0, lo - 0.001):.3f}\\,{hi + 0.001:.3f})"
            for _, _, lo, hi in regions
        )
        expr = f"({reg_expr})*(isnan(prev_selected_t)+gte(t-prev_selected_t\\,{gap:.3f}))"
    else:
        expr = f"isnan(prev_selected_t)+gte(t-prev_selected_t\\,{_KF_MIN_GAP_SEC:.3f})"
    return f"key*({expr})" if is_rv else expr


def _extract_frames_select(video_path: str, duration: float,
                           config: Config, stop_event: threading.Event,
                           per_point: int) -> List[RawFrame]:
    """单遍 select 抽帧并按真实 pts 分区选点。"""
    if stop_event.is_set():
        return []
    is_rv = Path(video_path).suffix.lower() in _RV_EXTS
    expr = _select_filter_expr(duration, config.sampling_points, per_point, is_rv)
    cmd = [ffmpeg_tools.ffmpeg, "-y"]
    if not is_rv:
        cmd += ["-skip_frame", "nokey"]
    cmd += [
        "-i", to_long_path(video_path),
        "-vf", f"select='{expr}',{_extract_frame_vf(config)},showinfo",
        "-fps_mode", "passthrough", "-pix_fmt", "yuvj444p", "-q:v", "2",
        "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
    ]
    rc, stdout, stderr = run_subprocess_with_cancel(cmd, _EXTRACT_SLOW_TIMEOUT_SEC, stop_event)
    if rc != 0 or not stdout:
        tail = " | ".join(stderr.decode("utf-8", "ignore").splitlines()[-3:]) if stderr else ""
        logger.debug(f"select 抽帧失败 ({Path(video_path).name}): rc={rc} stderr={tail}")
        return []
    jpegs = _split_jpegs(stdout)
    pts = [float(x) for x in _SHOWINFO_PTS_RE.findall(stderr or b"")]
    if not jpegs or len(pts) != len(jpegs):
        logger.debug(f"select 帧序不齐 ({Path(video_path).name}): jpegs={len(jpegs)} pts={len(pts)}")
        return []
    by_ts: Dict[float, bytes] = {}
    for t, j in zip(pts, jpegs):
        by_ts.setdefault(t, j)
    samples = select_point_samples(duration, sorted(by_ts), config.sampling_points, per_point)
    return [(t, by_ts[t], pi) for t, pi in samples if t in by_ts]


def _probe_and_extract_slow(video_path: str, config: Config, stop_event: threading.Event,
                            per_point: int) -> Tuple[Dict[str, Any], List[Frame]]:
    """弱索引容器与 RealMedia 单遍抽帧入口。"""
    meta = _probe_meta(video_path, stop_event)
    if stop_event.is_set() or not meta:
        return meta, []
    duration = meta.get("duration") or (meta.get("video") or {}).get("duration") or 0.0
    raw_frames = _extract_frames_select(video_path, duration, config, stop_event, per_point)
    logger.debug(f"[slow] {Path(video_path).name}: 单遍 select ×{len(raw_frames)}")
    frames = (preprocess_frames(raw_frames, max_side=config.frame_max_side)
              if not stop_event.is_set() and raw_frames else [])
    return meta, frames


# ── 快速路径与对外入口 ──


def _point_key_ts(video_path: str, config: Config, stop_event: threading.Event,
                  duration: float, start_time: float) -> Optional[List[float]]:
    """点位短读关键帧时间戳。"""
    positions = _point_positions(duration, config.sampling_points)
    spec = ",".join(f"{p + start_time:.3f}%+#3" for p in positions)
    stdout = _probe_csv(video_path, spec, stop_event)
    if stdout is None:
        return None
    found = {v for raw in stdout.splitlines()
             if (v := _kf_from_csv_line(raw)) is not None}
    return sorted(t - start_time for t in found)


def _probe_and_extract_direct(video_path: str, config: Config,
                              stop_event: threading.Event) -> Tuple[Dict[str, Any], List[Frame]]:
    """错位短读探针与 concat 抽帧。"""
    cached = _cache_lookup(video_path, config, "direct")
    if cached is not None:
        meta, key_ts = cached
    else:
        meta = _probe_meta(video_path, stop_event)
        if stop_event.is_set() or not meta:
            return meta, []
        duration = meta.get("duration") or (meta.get("video") or {}).get("duration") or 0.0
        start_time = meta.get("start_time", 0.0)
        key_ts = None
        if duration > 0:
            key_ts = _staggered_keyframe_probe(video_path, config, stop_event,
                                               duration, start_time)
            if stop_event.is_set():
                return meta, []
        if key_ts is not None:
            _cache_store(video_path, config, "direct", meta, key_ts)
        key_ts = key_ts or []
    duration = meta.get("duration") or (meta.get("video") or {}).get("duration") or 0.0
    start_time = meta.get("start_time", 0.0)
    if duration <= 0:
        samples = [(0.0, 0)]
    else:
        samples = select_point_samples(duration, key_ts,
                                       config.sampling_points, config.frames_per_point)
    frame_rate = (meta.get("video") or {}).get("frame_rate") or 0.0
    logger.debug(f"[direct] {Path(video_path).name}: 错位探针完成，concat ×{len(samples)}")
    raw_frames = _extract_frames_resilient(video_path, samples, config, stop_event,
                                           frame_rate, start_time=start_time,
                                           duration=duration)
    frames = (preprocess_frames(raw_frames, max_side=config.frame_max_side)
              if not stop_event.is_set() else [])
    return meta, frames


def probe_and_extract_point_keyframes(video_path: str, config: Config,
                                      stop_event: threading.Event) -> Tuple[Dict[str, Any], List[Frame]]:
    """Tagger 点位短读抽帧入口。"""
    if stop_event.is_set() or not ffmpeg_tools.ffprobe or not ffmpeg_tools.ffmpeg:
        return {}, []
    if _is_slow_container(video_path):
        return _probe_and_extract_slow(video_path, config, stop_event, 1)
    cached = _cache_lookup(video_path, config, "point")
    if cached is not None:
        meta, key_ts = cached
    else:
        meta = _probe_meta(video_path, stop_event)
        if stop_event.is_set() or not meta:
            return meta, []
        duration = meta.get("duration") or (meta.get("video") or {}).get("duration") or 0.0
        start_time = meta.get("start_time", 0.0)
        key_ts = None
        if duration > 0:
            key_ts = _point_key_ts(video_path, config, stop_event, duration, start_time)
            if stop_event.is_set():
                return meta, []
        if key_ts is not None:
            _cache_store(video_path, config, "point", meta, key_ts)
        key_ts = key_ts or []
    duration = meta.get("duration") or (meta.get("video") or {}).get("duration") or 0.0
    start_time = meta.get("start_time", 0.0)
    if duration <= 0:
        samples = [(0.0, 0)]
    else:
        positions = _point_positions(duration, config.sampling_points)
        samples = [(t, min(range(len(positions)), key=lambda i: abs(t - positions[i])))
                   for t in key_ts]
    frame_rate = (meta.get("video") or {}).get("frame_rate") or 0.0
    raw_frames = _extract_frames_resilient(video_path, samples, config, stop_event,
                                           frame_rate, start_time=start_time,
                                           duration=duration)
    frames = (preprocess_frames(raw_frames, max_side=config.frame_max_side)
              if not stop_event.is_set() else [])
    return meta, frames


def probe_and_extract_keyframes(video_path: str, config: Config,
                                stop_event: threading.Event) -> Tuple[Dict[str, Any], List[Frame]]:
    """探测元数据并按策略抽取关键帧。"""
    if stop_event.is_set():
        return {}, []
    if not ffmpeg_tools.ffprobe or not ffmpeg_tools.ffmpeg:
        logger.error("ffmpeg/ffprobe 不可用（依赖未加载或未安装），无法处理视频。"
                     "请先调用 ensure_dependencies() 或安装 ffmpeg。")
        return {}, []
    if _is_slow_container(video_path):
        return _probe_and_extract_slow(video_path, config, stop_event, config.frames_per_point)
    return _probe_and_extract_direct(video_path, config, stop_event)
