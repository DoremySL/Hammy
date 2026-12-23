"""视频探测、关键帧抽取。"""
import base64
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
from .preprocess import preprocess_frames
from .utils import safe_int, safe_float, path_stat, to_long_path
from .types import Frame


# ── 抽帧策略常量 ──
_NUDGE_SEC = 0.05              # 逐帧 seek 越过关键帧边界的偏移
_STAGGER_TARGET_MAX = 12       # 错位探针每点位目标数上限（含点位本身）
# 按输出顺序重编 pts，避免相邻段 dts 撞同一刻度（低概率竞态）
_CONCAT_PTS_FIX = ",setpts=N/FRAME_RATE/TB"
# showinfo 输出的 pts（concat 段序恢复/慢速关键帧发现；只看相对值，勿与采样时间比对）
_SHOWINFO_PTS_RE = re.compile(rb"Parsed_showinfo_\d+[^\r\n]*?pts_time:([-0-9.]+)")
# 弱索引容器 + RealMedia：探针/seek 不可靠，抽取走 select 单遍慢速路径
_SLOW_EXTS = (".ts", ".mts", ".m2ts", ".mpg", ".mpeg", ".vob", ".flv", ".rm", ".rmvb")
_RV_EXTS = (".rm", ".rmvb")    # rv 解码器不支持 skip_frame nokey

# ── 探针缓存 ──
_PROBE_CACHE_SCHEMA = 3          # 缓存结构/算法版本
_PROBE_FP_CHUNK = 256 * 1024     # 内容指纹读取的头尾字节数

# ── 子进程超时（秒）──
_PROBE_META_TIMEOUT_SEC = 15.0    # ffprobe 元数据 JSON 探测
_PROBE_KEYFRAMES_TIMEOUT_SEC = 60.0  # 关键帧短读探针超时
_EXTRACT_FRAME_TIMEOUT_SEC = 30.0    # ffmpeg 单帧抽取
_EXTRACT_CONCAT_TIMEOUT_SEC = 120.0  # ffmpeg concat 多段一次出全部帧
_EXTRACT_SLOW_TIMEOUT_SEC = 300.0    # select 单遍整片解码超时

# ── 点位分区半径（秒）──
_PROBE_WINDOW_HALF_MIN = 5.0    # 基础半径
_PROBE_WINDOW_HALF_MAX = 60.0    # 半径上限


def run_subprocess_with_cancel(cmd: list, timeout: float, stop_event: threading.Event,
                               text: bool = False) -> Tuple[Optional[int], Any, Any]:
    """运行子进程，支持 stop_event 取消；取消/超时返回 (None, None, None)。

    text=True 时输出为 str，否则为 bytes。"""
    p = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        encoding="utf-8" if text else None, errors="replace" if text else None,
        **SUBPROCESS_KWARGS)
    register_subprocess(p)
    try:
        deadline = time.time() + timeout
        while True:
            if stop_event.is_set() or time.time() > deadline:
                # 取消或超时：终止并丢弃输出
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
            # 短轮询，及时响应取消
            try:
                out, err = p.communicate(timeout=0.1)
            except subprocess.TimeoutExpired:
                continue
            return p.returncode, out, err
    finally:
        unregister_subprocess(p)


def _parse_frame_rate(rate_str: str) -> float:
    """将 ffprobe 返回的分数形式帧率转为浮点数，如 "30000/1001" → 29.97。"""
    if not rate_str:
        return 0.0
    if '/' in rate_str:
        num, _, den = rate_str.partition('/')
        d = safe_float(den)
        return safe_float(num) / d if d else 0.0
    return safe_float(rate_str)


def _parse_format(fmt: Dict[str, Any]) -> Dict[str, Any]:
    """解析 ffprobe format 部分，返回含 format 字段 + 空 video/audio 的 meta dict。"""
    meta: Dict[str, Any] = {
        "duration": 0.0, "start_time": 0.0, "creation_time": "",
        "size": 0, "bit_rate": 0, "format_name": "",
        "encoder": "", "container_title": "",
        "video": {}, "audio": [],
    }
    meta["duration"] = safe_float(fmt.get("duration"))
    # 流时间基（容器 pts = 内容时间 + start_time）
    meta["start_time"] = max(0.0, safe_float(fmt.get("start_time")))
    meta["size"] = safe_int(fmt.get("size"))
    meta["bit_rate"] = safe_int(fmt.get("bit_rate"))
    meta["format_name"] = fmt.get("format_name", "")

    tags = fmt.get("tags", {})
    ct = tags.get("creation_time", "")
    # 过滤 "0000-00-00..." 占位日期
    meta["creation_time"] = ct if ct and not ct.startswith("0000") else ""
    meta["encoder"] = tags.get("encoder", "")
    meta["container_title"] = tags.get("title", "")
    return meta


def _parse_streams(data: Dict[str, Any]) -> Dict[str, Any]:
    """解析 ffprobe streams，缺失字段用 None 表示。"""
    video: Dict[str, Any] = {}
    audio_list: List[Dict[str, Any]] = []

    for stream in data.get("streams", []):
        codec_type = stream.get("codec_type")
        if codec_type == "video" and not video:
            fr = _parse_frame_rate(stream.get("r_frame_rate", ""))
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
    """从 ffprobe JSON 中提取格式与流信息，返回统一的 metadata dict。"""
    meta = _parse_format(data.get("format", {}))
    streams = _parse_streams(data)
    meta["video"] = streams["video"]
    meta["audio"] = streams["audio"]
    return meta


def _probe_meta(video_path: str, stop_event: threading.Event) -> Dict[str, Any]:
    """ffprobe 元数据 JSON → meta dict；失败/取消返回 {}。"""
    entries = ("format=duration,start_time,size,bit_rate,format_name:"
               "format_tags=creation_time,title,encoder:"
               "stream=codec_name,codec_type,width,height,r_frame_rate,"
               "bit_rate,pix_fmt,profile,field_order,duration,"
               "display_aspect_ratio,color_space,color_range,color_transfer,"
               "color_primaries,level,"
               "sample_rate,channels,channel_layout:"
               "stream_tags=language")
    # 不限定 -select_streams，以获取音频流信息
    cmd = [
        ffmpeg_tools.ffprobe, "-v", "quiet", "-print_format", "json",
        "-show_entries", entries, video_path,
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
    """绑定探针缓存库并清理过期 schema 条目。"""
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
    """文件头尾各 256KB 的 MD5，用于缓存命中的内容校验。"""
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
    """缓存键：文件大小/mtime + 采样配置 + 探针种类 + schema。"""
    try:
        st = path_stat(video_path)
    except OSError:
        return None
    key = ":".join(str(x) for x in (st.st_size, st.st_mtime_ns,
                                    config.sampling_points, config.frames_per_point,
                                    kind, _PROBE_CACHE_SCHEMA))
    return key, st.st_size


def _cache_lookup(video_path: str, config: Config,
                  kind: str) -> Optional[Tuple[Dict[str, Any], List[float]]]:
    """命中且内容指纹一致时返回 (meta, key_ts)；否则 None。"""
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
    """成功探针结果写入缓存。"""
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


def _kf_from_csv_line(raw: bytes) -> Optional[float]:
    """解析关键帧 CSV 行 "pts_time,flags" → 关键帧时间戳；非关键帧/无效行返回 None。"""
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
    """点位均匀分布：points 个位置（单点位取中点）。"""
    if points > 1:
        return [duration * i / (points - 1) for i in range(points)]
    return [duration / 2]


def _point_regions(duration: float, points: int) -> List[Tuple[int, float, float, float]]:
    """点位互斥分区：返回 (索引, 位置, 起点, 终点)，相邻分区只共享边界。"""
    positions = _point_positions(duration, points)
    spacing = duration / (points - 1) if points > 1 else duration
    radius = min(spacing / 2.0, _PROBE_WINDOW_HALF_MAX,
                 max(_PROBE_WINDOW_HALF_MIN, spacing / 6))
    return [(i, p, max(0.0, p - radius), min(duration, p + radius))
            for i, p in enumerate(positions)]


def _probe_csv(video_path: str, spec: str,
               stop_event: threading.Event) -> Optional[bytes]:
    """按 read_intervals 读取 packet CSV；失败/取消返回 None。"""
    cmd = [
        ffmpeg_tools.ffprobe, "-v", "quiet",
        "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,flags",
        "-of", "csv=p=0",
        "-read_intervals", spec,
        video_path,
    ]
    rc, stdout, _ = run_subprocess_with_cancel(cmd, _PROBE_KEYFRAMES_TIMEOUT_SEC, stop_event)
    if rc != 0 or not stdout:
        return None
    return stdout


def _staggered_keyframe_probe(video_path: str, config: Config, stop_event: threading.Event,
                              duration: float, start_time: float) -> Optional[List[float]]:
    """每点位分区内均匀取 n 个目标并附上点位本身，各读落点 3 包；
    返回关键帧内容时间，探针失败返回 None。"""
    regions = _point_regions(duration, config.sampling_points)
    n = min(_STAGGER_TARGET_MAX - 1, max(2, config.frames_per_point + 1))
    targets: List[float] = []
    for _, p, lo, hi in regions:
        w = hi - lo
        targets.append(p)
        if w > 1e-6:
            targets += [lo + w * i / (n - 1) for i in range(n)]
    # 目标按毫秒去重（与 read_intervals 精度一致），坐标换算为容器 pts
    spec = ",".join(f"{t + start_time:.3f}%+#3"
                    for t in sorted({round(t, 3) for t in targets}))
    stdout = _probe_csv(video_path, spec, stop_event)
    if stdout is None:
        return None
    found = {v for raw in stdout.splitlines()
             if (v := _kf_from_csv_line(raw)) is not None}
    return sorted(t - start_time for t in found)


def _extract_single_frame(video_path: str, ts: float, vf: str,
                          stop_event: threading.Event) -> Optional[bytes]:
    """按内容时间戳抽取单帧：ffmpeg 输出 JPEG 经 stdout 管道返回，失败/取消返回 None。"""
    if stop_event.is_set():
        return None
    cmd = [
        ffmpeg_tools.ffmpeg, "-y",
        # -ss 为内容相对时间，偏移越过关键帧边界
        "-ss", f"{ts + _NUDGE_SEC:.6f}",
        "-i", video_path,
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


def _default_frame_vf(config: Config) -> str:
    """默认抽帧滤镜：等比缩到长边不超过 frame_max_side。"""
    return (f"scale=min({config.frame_max_side}\\,iw):min({config.frame_max_side}\\,ih)"
            f":force_original_aspect_ratio=decrease:flags=lanczos")


def _extract_frame(video_path: str, ts: float, point_index: int, config: Config,
                   stop_event: threading.Event,
                   frame_vf: Optional[str] = None) -> Optional[Frame]:
    jpeg = _extract_single_frame(video_path, ts, frame_vf or _default_frame_vf(config),
                                 stop_event)
    if jpeg:
        return Frame(ts, base64.b64encode(jpeg).decode(), point_index)
    return None


def _frame_tau(frame_rate: float) -> float:
    """帧间隔估计；帧率未知取 0.033s。"""
    return 1.0 / frame_rate if frame_rate > 1 else 0.033


def _split_jpegs(data: bytes) -> List[bytes]:
    """按 SOI/EOI 魔数切分 image2pipe 串联输出的 JPEG。"""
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


def _pair_samples(video_path: str, samples: List[Tuple[float, int]],
                 jpegs: List[bytes], stderr: bytes = b"") -> Optional[List[Frame]]:
    """样本与 JPEG 按序配对成 Frame；数量不齐返回 None（调用方拆分重试）。"""
    if len(jpegs) != len(samples):
        tail = " | ".join(stderr.decode("utf-8", "ignore").splitlines()[-3:])
        logger.debug(f"concat 抽帧配帧不齐 ({Path(video_path).name}): "
                     f"jpegs={len(jpegs)} targets={len(samples)} stderr={tail}")
        return None
    return [Frame(t, base64.b64encode(j).decode(), pi)
            for (t, pi), j in zip(samples, jpegs)]


def _write_ffconcat_script(video_path: str, segments) -> str:
    """segments: [(inpoint, outpoint)] → ffconcat 脚本。"""
    # 路径内的 ' 以 '\'' 拼接转义
    safe_path = video_path.replace("'", "'\\''")
    lines = ["ffconcat version 1.0"]
    for lo, hi in segments:
        lines.append(f"file '{safe_path}'")
        lines.append(f"inpoint {lo:.6f}")
        lines.append(f"outpoint {hi:.6f}")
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
                           frame_vf: Optional[str] = None,
                           start_time: float = 0.0) -> Optional[List[Frame]]:
    """单进程多段 concat：每段只覆盖目标关键帧；帧序经 showinfo 校验修复，不齐返回 None。"""
    if stop_event.is_set():
        return None
    # inpoint/outpoint 是容器 pts（inpoint +1ms 使 seek 命中目标关键帧）
    epochs = [(t + start_time + 0.001, t + start_time + 0.5 * _frame_tau(frame_rate))
              for t, _ in samples]
    script = _write_ffconcat_script(video_path, epochs)
    try:
        cmd = [
            ffmpeg_tools.ffmpeg, "-y",
            "-threads", "1",  # nokey 稀疏解码无法流水化
            "-skip_frame", "nokey",
            "-f", "concat", "-safe", "0", "-i", script,
            "-fps_mode", "passthrough",
            # showinfo 须在 setpts 前：读取重基前原始 pts 供段序恢复
            "-vf", (frame_vf or _default_frame_vf(config)) + ",showinfo" + _CONCAT_PTS_FIX,
            "-pix_fmt", "yuvj444p", "-q:v", "2",
            "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
        ]
        rc, stdout, stderr = run_subprocess_with_cancel(cmd, _EXTRACT_CONCAT_TIMEOUT_SEC, stop_event)
        if rc != 0 or not stdout:
            return None
        jpegs = _split_jpegs(stdout)
        # 开放 GOP HEVC 段边界可能错序：按重基 pts 升序还原段序
        pts = [float(x) for x in _SHOWINFO_PTS_RE.findall(stderr or b"")]
        if len(jpegs) != len(samples) or len(pts) != len(jpegs) or len(set(pts)) != len(pts):
            tail = " | ".join(stderr.decode("utf-8", "ignore").splitlines()[-3:])
            logger.debug(f"concat 帧序校验失败 ({Path(video_path).name}): "
                         f"jpegs={len(jpegs)} targets={len(samples)} pts={len(pts)} stderr={tail}")
            return None
        order = sorted(range(len(jpegs)), key=lambda i: pts[i])
        return _pair_samples(video_path, samples, [jpegs[i] for i in order], stderr or b"")
    finally:
        try:
            os.unlink(script)
        except OSError:
            pass


def _extract_frames_resilient(video_path: str, samples: List[Tuple[float, int]],
                              config: Config, stop_event: threading.Event,
                              frame_rate: float, frame_vf: Optional[str] = None,
                              start_time: float = 0.0) -> List[Frame]:
    """concat 抽帧；配帧不齐则对半重试，单段才退逐帧。"""
    if stop_event.is_set() or not samples:
        return []
    frames = _extract_frames_concat(video_path, samples, config, stop_event,
                                    frame_rate, frame_vf=frame_vf, start_time=start_time)
    if frames is not None:
        return frames
    if len(samples) == 1:
        frame = _extract_frame(video_path, samples[0][0], samples[0][1], config,
                               stop_event, frame_vf=frame_vf)
        return [frame] if frame else []
    mid = len(samples) // 2
    return (_extract_frames_resilient(video_path, samples[:mid], config, stop_event,
                                      frame_rate, frame_vf=frame_vf, start_time=start_time)
            + _extract_frames_resilient(video_path, samples[mid:], config, stop_event,
                                        frame_rate, frame_vf=frame_vf, start_time=start_time))


def _anchor_keyframe_indices(n_keyframes: int, points: int) -> List[int]:
    """关键帧充足时，均匀采样出 points 个关键帧索引。"""
    step = (n_keyframes - 1) / (points - 1) if points > 1 else 0
    return [int(round(i * step)) for i in range(points)]


_KF_MIN_GAP_SEC = 1.0  # 选中关键帧的最小间隔


def _kf_gap_filter(cand: List[float], last: Optional[float]) -> List[float]:
    """时间序增量过滤：剔除与上一选中关键帧间隔不足 1s 的候选。"""
    out: List[float] = []
    for t in cand:
        if last is None or t - last > _KF_MIN_GAP_SEC:
            out.append(t)
            last = t
    return out


def select_point_samples(duration: float, key_ts: List[float],
                         points: int, per_point: int) -> List[Tuple[float, int]]:
    """按点位分区选关键帧，无关键帧的分区跳过；返回 (时间戳, 点位索引)，key_ts 需升序。"""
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
        # 边界帧不重复使用
        near = [t for t in key_ts if lo <= t <= hi and t not in seen]
        if near:
            near = _kf_gap_filter(near, last_kf)
        if not near:
            continue   # 分区内无关键帧：跳过（高 GOP ≈ 画面变化少，不补普通帧）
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


# ── 慢速路径（弱索引容器 + RealMedia）──


def _is_slow_container(video_path: str) -> bool:
    return Path(video_path).suffix.lower() in _SLOW_EXTS


def _key_ts_nokey_decode(video_path: str, stop_event: threading.Event) -> Optional[List[float]]:
    """nokey 解码读 I 帧内容时间（showinfo pts 为解码输出基，帧丢弃至空设备）。"""
    cmd = [
        ffmpeg_tools.ffmpeg, "-v", "info", "-skip_frame", "nokey",
        "-i", to_long_path(video_path), "-vf", "showinfo",
        "-f", "rawvideo", "-vcodec", "rawvideo", os.devnull,
    ]
    rc, _, stderr = run_subprocess_with_cancel(cmd, _PROBE_KEYFRAMES_TIMEOUT_SEC, stop_event)
    if rc != 0 or stderr is None:
        return None
    found = {float(v) for v in _SHOWINFO_PTS_RE.findall(stderr or b"")}
    return sorted(found) if found else None


def _key_ts_packet_scan(video_path: str, stop_event: threading.Event) -> Optional[List[float]]:
    """rm/rmvb 包扫描关键帧（容器 pts，毫秒网格精确）。"""
    cmd = [ffmpeg_tools.ffprobe, "-v", "quiet", "-select_streams", "v:0",
           "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0",
           to_long_path(video_path)]
    rc, stdout, _ = run_subprocess_with_cancel(cmd, _PROBE_KEYFRAMES_TIMEOUT_SEC, stop_event)
    if rc != 0 or not stdout:
        return None
    found = {v for raw in stdout.splitlines()
             if (v := _kf_from_csv_line(raw)) is not None}
    return sorted(found) if found else None


def _key_ts_slow(video_path: str, stop_event: threading.Event,
                 start_time: float) -> Optional[List[float]]:
    """慢速路径关键帧（内容时间）：包扫描为主，非 rv 失败回退 nokey 解码。"""
    ts = _key_ts_packet_scan(video_path, stop_event)
    if ts is not None:
        return sorted(round(t - start_time, 3) for t in ts)
    if Path(video_path).suffix.lower() in _RV_EXTS:
        return None
    return _key_ts_nokey_decode(video_path, stop_event)


def _extract_frames_select(video_path: str, samples: List[Tuple[float, int]],
                           config: Config, stop_event: threading.Event,
                           frame_rate: float,
                           frame_vf: Optional[str] = None) -> Optional[List[Frame]]:
    """select 单遍解码抽帧；非 rv 跳过非关键帧解码。"""
    if stop_event.is_set():
        return None
    tau = _frame_tau(frame_rate)
    wins = [(t - 0.001, t + 0.5 * tau) for t, _ in samples]
    expr = "+".join(f"gte(t\\,{lo:.6f})*lt(t\\,{hi:.6f})" for lo, hi in wins)
    cmd = [ffmpeg_tools.ffmpeg, "-y"]
    if Path(video_path).suffix.lower() not in _RV_EXTS:
        cmd += ["-skip_frame", "nokey"]
    cmd += [
        "-i", to_long_path(video_path),
        "-vf", f"select='{expr}'," + (frame_vf or _default_frame_vf(config)),
        "-fps_mode", "passthrough", "-pix_fmt", "yuvj444p", "-q:v", "2",
        "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
    ]
    rc, stdout, stderr = run_subprocess_with_cancel(cmd, _EXTRACT_SLOW_TIMEOUT_SEC, stop_event)
    if rc != 0 or not stdout:
        tail = " | ".join(stderr.decode("utf-8", "ignore").splitlines()[-3:]) if stderr else ""
        logger.debug(f"select 抽帧失败 ({Path(video_path).name}): rc={rc} stderr={tail}")
        return None
    return _pair_samples(video_path, samples, _split_jpegs(stdout), stderr or b"")


def _probe_and_extract_slow(video_path: str, config: Config, stop_event: threading.Event,
                            frame_vf: Optional[str], per_point: int) -> Tuple[Dict[str, Any], List[Frame]]:
    """弱索引容器/RealMedia：慢速关键帧发现 + select 单遍抽取。"""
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
            key_ts = _key_ts_slow(video_path, stop_event, start_time)
            if stop_event.is_set():
                return meta, []
        if key_ts is not None and meta:
            _cache_store(video_path, config, "direct", meta, key_ts)
        key_ts = key_ts or []
    duration = meta.get("duration") or (meta.get("video") or {}).get("duration") or 0.0
    if duration <= 0:
        samples = [(0.0, 0)]
    else:
        samples = select_point_samples(duration, key_ts,
                                       config.sampling_points, per_point)
    frame_rate = (meta.get("video") or {}).get("frame_rate") or 0.0
    logger.debug(f"[slow] {Path(video_path).name}: 关键帧×{len(key_ts)}，select ×{len(samples)}")
    frames = _extract_frames_select(video_path, samples, config, stop_event,
                                    frame_rate, frame_vf=frame_vf) or []
    if not stop_event.is_set() and frames:
        frames = preprocess_frames(frames)
    return meta, frames


def _point_key_ts(video_path: str, config: Config, stop_event: threading.Event,
                  duration: float, start_time: float) -> Optional[List[float]]:
    """点位短读关键帧（内容时间）；探针失败返回 None。"""
    positions = _point_positions(duration, config.sampling_points)
    spec = ",".join(f"{p + start_time:.3f}%+#3" for p in positions)
    stdout = _probe_csv(video_path, spec, stop_event)
    if stdout is None:
        return None
    found = {v for raw in stdout.splitlines()
             if (v := _kf_from_csv_line(raw)) is not None}
    return sorted(t - start_time for t in found)


def _probe_and_extract_direct(video_path: str, config: Config, stop_event: threading.Event,
                              frame_vf: Optional[str] = None) -> Tuple[Dict[str, Any], List[Frame]]:
    """错位短读探针 → 选点 → concat 抽取。"""
    cached = _cache_lookup(video_path, config, "direct")
    if cached is not None:
        meta, key_ts = cached
    else:
        meta = _probe_meta(video_path, stop_event)
        if stop_event.is_set():
            return meta, []
        duration = meta.get("duration") or (meta.get("video") or {}).get("duration") or 0.0
        start_time = meta.get("start_time", 0.0)
        key_ts = None
        if duration > 0:
            key_ts = _staggered_keyframe_probe(video_path, config, stop_event,
                                               duration, start_time)
            if stop_event.is_set():
                return meta, []
        if key_ts is not None and meta:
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
    frames = _extract_frames_resilient(video_path, samples, config, stop_event,
                                       frame_rate, frame_vf=frame_vf,
                                       start_time=start_time)
    if not stop_event.is_set():
        frames = preprocess_frames(frames)
    return meta, frames


def probe_and_extract_point_keyframes(video_path: str, config: Config,
                                      stop_event: threading.Event,
                                      frame_vf: Optional[str] = None) -> Tuple[Dict[str, Any], List[Frame]]:
    """Tagger 点位短读：每点位读落点关键帧，作为该点位样本。"""
    if stop_event.is_set() or not ffmpeg_tools.ffprobe or not ffmpeg_tools.ffmpeg:
        return {}, []
    if _is_slow_container(video_path):
        return _probe_and_extract_slow(video_path, config, stop_event, frame_vf, 1)
    cached = _cache_lookup(video_path, config, "point")
    if cached is not None:
        meta, key_ts = cached
    else:
        meta = _probe_meta(video_path, stop_event)
        if stop_event.is_set():
            return meta, []
        duration = meta.get("duration") or (meta.get("video") or {}).get("duration") or 0.0
        start_time = meta.get("start_time", 0.0)
        if duration <= 0:
            return probe_and_extract_keyframes(video_path, config, stop_event, frame_vf)
        key_ts = _point_key_ts(video_path, config, stop_event, duration, start_time)
        if stop_event.is_set():
            return meta, []
        if key_ts is not None and meta:
            _cache_store(video_path, config, "point", meta, key_ts)
        key_ts = key_ts or []
    duration = meta.get("duration") or (meta.get("video") or {}).get("duration") or 0.0
    start_time = meta.get("start_time", 0.0)
    positions = _point_positions(duration, config.sampling_points)
    # 关键帧归到最近点位，供同点去重与每点取帧
    samples = [(t, min(range(len(positions)), key=lambda i: abs(t - positions[i])))
               for t in key_ts]
    frame_rate = (meta.get("video") or {}).get("frame_rate") or 0.0
    frames = _extract_frames_resilient(video_path, samples, config, stop_event,
                                       frame_rate, frame_vf=frame_vf,
                                       start_time=start_time)
    if not stop_event.is_set():
        frames = preprocess_frames(frames)
    return meta, frames


def probe_and_extract_keyframes(video_path: str, config: Config, stop_event: threading.Event,
                                frame_vf: Optional[str] = None) -> Tuple[Dict[str, Any], List[Frame]]:
    """探测元数据 + 关键帧选点 + 抽帧；frame_vf 可替换默认缩放滤镜。"""
    if stop_event.is_set():
        return {}, []
    if not ffmpeg_tools.ffprobe or not ffmpeg_tools.ffmpeg:
        # 依赖缺失时明确报错
        logger.error("ffmpeg/ffprobe 不可用（依赖未加载或未安装），无法处理视频。"
                     "请先调用 ensure_dependencies() 或安装 ffmpeg。")
        return {}, []
    if _is_slow_container(video_path):
        return _probe_and_extract_slow(video_path, config, stop_event, frame_vf,
                                       config.frames_per_point)
    return _probe_and_extract_direct(video_path, config, stop_event, frame_vf)
