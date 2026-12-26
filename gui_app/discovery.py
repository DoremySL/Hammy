"""多源视频发现、已处理过滤与缩略图/探针缓存。"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image

from .sqlite_util import CACHE_SCHEMA, connect_db
from .workspace_paths import CACHE_DB_FILE, stable_id, thumb_path
from .workspace_store import get_history_by_id, load_history, load_history_paths, load_manifest
from .constants import (
    PROBE_POOL_WORKERS,
    PROBE_TIMEOUT,
    THUMB_LRU_MAX,
    THUMB_MAX_SIDE,
    THUMB_TIMEOUT,
)
from .env import FFMPEG_EXE, FFPROBE_EXE
from batch_rename.env import SKIP_DIRS, SUBPROCESS_KWARGS, VIDEO_EXTS_AMBIGUOUS, VIDEO_EXTS_CERTAIN
from batch_rename.utils import norm_path, parse_hms_seconds, path_stat, to_long_path
from batch_rename.collector import is_video_file, is_mpeg_ts
from batch_rename.format_fix import CONVERT_EXTS
from batch_rename.dedup import DUPLICATES_DIR


# ── 视频发现 ──


_EXCLUDED_STATUS = {"_failed": "failed", DUPLICATES_DIR: "duplicate"}

# 路径, mtime, size, 是否弱索引封装（仅 .ts 在入列时已确认，其余未知为 None）
_Video = Tuple[str, int, int, Optional[bool]]


def _video_item(path: str, name: str, st: Optional[os.stat_result]) -> Optional[_Video]:
    """是视频则返回条目数据；.ts 入列时已通过 MPEG-TS 嗅探，不再二次读文件头。"""
    ext = os.path.splitext(name)[1].lower()
    if ext in VIDEO_EXTS_CERTAIN:
        weak = None
    elif ext in VIDEO_EXTS_AMBIGUOUS and is_mpeg_ts(path):
        weak = True
    else:
        return None
    mtime, size = (int(st.st_mtime), st.st_size) if st else (0, 0)
    return path, mtime, size, weak


def _walk_dir(top: str, status: Optional[str],
              seen: Set[str]) -> Tuple[List[_Video], List[_Video], List[_Video]]:
    """单遍枚举目录树，文件信息取自目录列表；返回 (视频, _failed 里的视频, 去重目录里的视频)。"""
    videos: List[_Video] = []
    failed: List[_Video] = []
    dup: List[_Video] = []
    try:
        with os.scandir(top) as it:
            entries = sorted(it, key=lambda e: e.name)
    except OSError:
        return videos, failed, dup
    subdirs = []
    for e in entries:
        if e.is_dir():
            subdirs.append(e)
            continue
        try:
            st = e.stat()
        except OSError:
            st = None
        item = _video_item(e.path, e.name, st)
        if item is None:
            continue
        if status:
            (failed if status == "failed" else dup).append(item)
        else:
            norm = norm_path(e.path)
            if norm not in seen:
                seen.add(norm)
                videos.append(item)
    if status:
        return videos, failed, dup  # 排除目录不深入
    for e in subdirs:
        if e.is_symlink():
            continue
        v, f, d = _walk_dir(e.path, _EXCLUDED_STATUS.get(e.name.lower()), seen)
        videos += v
        failed += f
        dup += d
    return videos, failed, dup


def _add_single(videos: List[_Video], seen: Set[str], path: str) -> None:
    """单文件根 / 零散文件：不在目录遍历里，文件信息单独取。"""
    try:
        st = path_stat(path)
    except OSError:
        return
    item = _video_item(path, os.path.basename(path), st)
    if item:
        norm = norm_path(path)
        if norm not in seen:
            seen.add(norm)
            videos.append(item)


def _collect_videos() -> Tuple[List[_Video], List[_Video], List[_Video]]:
    """遍历 manifest 中所有根 + 零散文件；返回 (视频, _failed 里的视频, 去重目录里的视频)。"""
    m = load_manifest()
    videos: List[_Video] = []
    failed: List[_Video] = []
    dup: List[_Video] = []
    seen: Set[str] = set()
    for root in m.get("roots", []):
        if not os.path.exists(root):
            continue
        root = str(Path(root))  # 斜杠形态归一，与旧实现一致
        if os.path.isfile(root):
            _add_single(videos, seen, root)
            continue
        v, f, d = _walk_dir(root, _EXCLUDED_STATUS.get(os.path.basename(root).lower()), seen)
        videos += v
        failed += f
        dup += d
    for path in m.get("adhoc_files", []):
        if os.path.isfile(path):
            _add_single(videos, seen, path)
    return videos, failed, dup


def collect_all() -> List[str]:
    """合并扫描 manifest 中所有根 + 零散文件。"""
    return [vp for vp, _, _, _ in _collect_videos()[0]]


def collect_with_sizes() -> Tuple[List[str], Dict[str, int]]:
    """合并扫描所有根 + 零散文件，返回 (路径列表, 路径->文件大小映射)。"""
    items = _collect_videos()[0]
    paths = [vp for vp, _, _, _ in items]
    sizes = {vp: size for vp, _, size, _ in items if size > 0}
    return paths, sizes


def prune_excluded_dirs(dirs: List[str]) -> None:
    """排除目录（_failed/_duplicates）中已无任何视频时整目录删除。"""
    for d in dirs:
        try:
            p = Path(d)
            if not p.is_dir() or os.path.basename(d).lower() not in SKIP_DIRS:
                continue
            has_video = any(is_video_file(os.path.join(dp, f))
                            for dp, _, fs in os.walk(d) for f in fs)
            if not has_video:
                shutil.rmtree(p, ignore_errors=True)
        except Exception:
            pass


# ── 已处理识别 ──


def _collect_done_paths(done: Set[str], status: Optional[str],
                        orig_p: Optional[str], new_p: Optional[str]) -> None:
    if status not in ("ok", "skipped"):
        return
    if new_p:
        done.add(norm_path(new_p))
    if status == "skipped" and orig_p:
        done.add(norm_path(orig_p))


def _build_history_path_index() -> Tuple[Set[str], Dict[str, Dict[str, Any]]]:
    """返回 (done_paths, by_path)。"""
    h = load_history()
    done: Set[str] = set()
    by_path: Dict[str, Dict[str, Any]] = {}
    for e in h.get("entries", []):
        new_p, orig_p = e.get("new_path"), e.get("original_path")
        for p in (new_p, orig_p):
            if p:
                by_path[norm_path(p)] = e
        _collect_done_paths(done, e.get("status"), orig_p, new_p)
    return done, by_path


def processed_paths() -> Set[str]:
    """已处理视频路径集合（normcase）：ok 的现路径 + skipped 的原路径。"""
    done: Set[str] = set()
    for _, status, orig_p, new_p in load_history_paths():
        _collect_done_paths(done, status, orig_p, new_p)
    return done


# ── 缩略图内存缓存 ──

_thumb_lru: OrderedDict[str, str] = OrderedDict()  # vid -> data_url
_thumb_lru_lock = threading.Lock()


def _thumb_lru_put(vid: str, url: str) -> None:
    with _thumb_lru_lock:
        _thumb_lru[vid] = url
        _thumb_lru.move_to_end(vid)
        while len(_thumb_lru) > THUMB_LRU_MAX:
            _thumb_lru.popitem(last=False)


# ── ffprobe / 缩略图 ──

# 限制同时运行的 ffmpeg/ffprobe 进程数，避免前端批量并发请求时进程风暴
_ffmpeg_semaphore = threading.Semaphore(PROBE_POOL_WORKERS)

# vid 级缩略图生成去重：同一 vid 并发请求时只生成一次
_thumb_inflight: Set[str] = set()
_thumb_inflight_lock = threading.Lock()


def probe_video(path: str, stop_event: Optional[threading.Event] = None) -> Dict[str, Any]:
    """探针元数据子集：先读缓存（mtime+size 校验），未命中真探针并写回。"""
    if stop_event is not None and stop_event.is_set():
        return {}
    key = norm_path(path)
    try:
        st = path_stat(path)
        mtime, size = int(st.st_mtime), st.st_size
    except OSError:
        mtime, size = 0, 0
    if CACHE_DB_FILE.exists():
        with connect_db(CACHE_DB_FILE, CACHE_SCHEMA, cache=True) as conn:
            row = conn.execute(
                "SELECT mtime, size, duration, resolution, codec, audio_codec, has_audio "
                "FROM probe_cache WHERE path_key = ?",
                (key,),
            ).fetchone()
            if row and row["mtime"] == mtime and row["size"] == size and row["duration"]:
                return {
                    "duration": row["duration"],
                    "size": row["size"],
                    "resolution": row["resolution"],
                    "codec": row["codec"],
                    "audio_codec": row["audio_codec"],
                    "has_audio": bool(row["has_audio"]),
                }
    info = _ffprobe_video(path, stop_event=stop_event)
    if info:
        with connect_db(CACHE_DB_FILE, CACHE_SCHEMA, cache=True) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO probe_cache (
                       path_key, mtime, size, duration, resolution, codec, audio_codec, has_audio
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    key, mtime, size,
                    float(info.get("duration") or 0.0),
                    str(info.get("resolution") or ""),
                    str(info.get("codec") or ""),
                    str(info.get("audio_codec") or ""),
                    int(bool(info.get("has_audio"))),
                ),
            )
    return info


def prune_probe_cache(paths) -> None:
    if not CACHE_DB_FILE.exists():
        return
    keep = {norm_path(p) for p in paths}
    with connect_db(CACHE_DB_FILE, CACHE_SCHEMA, cache=True) as conn:
        stale = [(r[0],) for r in conn.execute("SELECT path_key FROM probe_cache") if r[0] not in keep]
        if stale:
            conn.executemany("DELETE FROM probe_cache WHERE path_key = ?", stale)


def clear_probe_cache() -> None:
    """清空探针缓存表。"""
    if not CACHE_DB_FILE.exists():
        return
    with connect_db(CACHE_DB_FILE, CACHE_SCHEMA, cache=True) as conn:
        conn.execute("DELETE FROM probe_cache")


def _ffprobe_video(path: str, stop_event: Optional[threading.Event] = None) -> Dict[str, Any]:
    """ffprobe 获取视频元数据子集。"""
    with _ffmpeg_semaphore:
        if stop_event is not None and stop_event.is_set():
            return {}
        try:
            cmd = [
                FFPROBE_EXE, "-v", "quiet", "-print_format", "json",
                "-show_format", "-show_streams", to_long_path(path),
            ]
            if stop_event is not None:
                from batch_rename.video import run_subprocess_with_cancel
                rc, stdout, _ = run_subprocess_with_cancel(
                    cmd, PROBE_TIMEOUT, stop_event, text=True)
                if rc != 0 or not stdout:
                    return {}
            else:
                result = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=PROBE_TIMEOUT,
                    encoding="utf-8", errors="replace", **SUBPROCESS_KWARGS,
                )
                if result.returncode != 0:
                    return {}
                stdout = result.stdout
            data = json.loads(stdout)
            fmt = data.get("format", {})
            streams = data.get("streams", [])
            vs = next((s for s in streams if s.get("codec_type") == "video"), None)
            astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
            try:
                duration = float(fmt.get("duration") or 0)
            except (TypeError, ValueError):
                duration = 0.0
            try:
                size = int(fmt.get("size", 0))
            except (TypeError, ValueError):
                size = 0
            resolution = ""
            codec = ""
            if vs and vs.get("width"):
                resolution = f"{vs['width']}x{vs['height']}"
            if vs and vs.get("codec_name"):
                codec = vs["codec_name"]
            audio_codec = astream.get("codec_name", "") if astream else ""
            has_audio = astream is not None
            return {"duration": duration, "size": size,
                    "resolution": resolution, "codec": codec,
                    "audio_codec": audio_codec, "has_audio": has_audio}
        except Exception:
            return {}


def _history_thumb_seconds(vid: str) -> Optional[float]:
    """history 中 AI 给出的 thumb_time（HH:MM:SS）→ 秒；无效返回 None。"""
    return parse_hms_seconds((get_history_by_id(vid) or {}).get("thumb_time"))


def invalidate_thumbnail(vid: str) -> None:
    """清除某视频的缩略图内存与磁盘缓存。"""
    with _thumb_lru_lock:
        _thumb_lru.pop(vid, None)
    try:
        thumb_path(vid).unlink(missing_ok=True)
    except OSError:
        pass


def clear_thumbnail_cache() -> None:
    """清空内存缩略图 LRU 缓存。"""
    with _thumb_lru_lock:
        _thumb_lru.clear()


def _save_thumb_bytes(vid: str, data: bytes) -> str:
    """写磁盘缩略图缓存并返回 data URL（同时入内存 LRU）。"""
    cache = thumb_path(vid)
    tmp = cache.with_name(f"{vid}.{threading.get_ident()}.jpg.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, cache)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    url = f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"
    _thumb_lru_put(vid, url)
    return url


def _run_frame_extract(path: str, ss: float, quality: int,
                       vf: Optional[str] = None) -> "subprocess.CompletedProcess":
    """按 seek 抽一帧（JPEG bytes）：ss 为内容相对时间。"""
    vf_args = ["-vf", vf] if vf else []
    cmd = [
        FFMPEG_EXE, "-y", "-nostats",
        "-ss", f"{ss:.6f}", "-i", to_long_path(path),
        "-vframes", "1", "-q:v", str(quality), *vf_args,
        "-f", "image2pipe", "-vcodec", "mjpeg", "-",
    ]
    return subprocess.run(cmd, capture_output=True, timeout=THUMB_TIMEOUT, **SUBPROCESS_KWARGS)


def _thumb_seek_attempts(path: str, vid: str) -> List[float]:
    """取帧点位：history 的 thumb_time 优先，其余取时长 10% 处逐级回退。"""
    try:
        info = probe_video(path)
        duration = int(info.get("duration") or 0)
    except Exception:
        duration = 0
    attempts = [0.0] if duration < 2 else [duration // 10, 1.0, 0.0]
    thumb_ss = _history_thumb_seconds(vid)
    if thumb_ss is not None:
        attempts = [thumb_ss, *attempts]
    return attempts


def generate_poster(path: str, vid: str) -> Optional[bytes]:
    """按 history thumb_time 抽全分辨率海报帧（JPEG bytes），失败回退默认取帧链。"""
    try:
        attempts = _thumb_seek_attempts(path, vid)
        with _ffmpeg_semaphore:
            for ss in attempts:
                result = _run_frame_extract(path, ss, 2)
                if result.returncode == 0 and result.stdout and result.stdout[:2] == b'\xff\xd8':
                    return result.stdout
    except Exception:
        pass
    return None


def generate_thumbnail(path: str, vid: str, max_side: int = THUMB_MAX_SIDE) -> Optional[str]:
    """生成缩略图：优先读内存 LRU → 磁盘缓存 → ffmpeg 抽帧。"""
    # 第 1 级：内存 LRU
    with _thumb_lru_lock:
        cached = _thumb_lru.get(vid)
        if cached is not None:
            _thumb_lru.move_to_end(vid)
            return cached

    # 第 2 级：磁盘缓存
    cache = thumb_path(vid)
    if cache.exists():
        try:
            with open(cache, "rb") as f:
                data = f.read()
            if data[:2] == b'\xff\xd8':  # JPEG 魔数校验
                url = f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"
                _thumb_lru_put(vid, url)
                return url
            cache.unlink(missing_ok=True)
        except OSError:
            pass

    with _thumb_inflight_lock:
        if vid in _thumb_inflight:
            return None  # 前端下次轮询时会命中缓存
        _thumb_inflight.add(vid)

    # 第 3 级：ffmpeg 抽帧
    try:
        attempts = _thumb_seek_attempts(path, vid)
        result = None
        with _ffmpeg_semaphore:
            for ss in attempts:
                result = _run_frame_extract(path, ss, 5, f"scale={max_side}:-1")
                if result.returncode == 0 and result.stdout and result.stdout[:2] == b'\xff\xd8':
                    break
        if result is not None and result.returncode == 0 and result.stdout \
                and result.stdout[:2] == b'\xff\xd8':
            return _save_thumb_bytes(vid, result.stdout)
    except Exception:
        pass
    finally:
        with _thumb_inflight_lock:
            _thumb_inflight.discard(vid)
    return None


def generate_thumbnail_from_jpeg(vid: str, jpeg: bytes,
                                 max_side: int = THUMB_MAX_SIDE) -> Optional[str]:
    """用抽帧缓存帧直接生成缩略图（省一次抽帧）；失败返回 None 走 ffmpeg 路径。"""
    try:
        if not jpeg or jpeg[:2] != b"\xff\xd8":
            return None
        im = Image.open(io.BytesIO(jpeg))
        im.load()
        im.thumbnail((max_side, max_side), Image.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        data = buf.getvalue()
    except Exception:
        return None
    return _save_thumb_bytes(vid, data)
    return url


# ── 扫描入口 ──


def make_entry(path: str, fs: Tuple[int, int], status: str = "pending",
               extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """fs = (mtime, size) 由目录遍历给出；时长和分辨率不在扫描时探针，由前端按需请求。"""
    p = Path(path)
    entry = {
        "id": stable_id(path),
        "path": str(path),
        "name": p.name,
        "dir": str(p.parent),
        "size": fs[1],
        "mtime": fs[0],
        "duration": 0,
        "resolution": "",
        "status": status,
    }
    if extra:
        entry.update(extra)
    return entry


_PS_PACK_START = b"\x00\x00\x01\xba"
_TS_EXTS = (".ts", ".mts", ".m2ts")


def _sniff_weak_container(path: str) -> bool:
    """文件头嗅探弱索引封装（MPEG-TS / MPEG-PS / FLV）。"""
    ext = Path(path).suffix.lower()
    if ext in _TS_EXTS:
        return is_mpeg_ts(path)
    try:
        with open(to_long_path(path), "rb") as f:
            head = f.read(4)
    except OSError:
        return False
    if ext == ".flv":
        return head[:3] == b"FLV"
    return head == _PS_PACK_START


def _is_stream_video(path: str) -> bool:
    """弱索引封装：同时列入待处理与格式修复桶。"""
    return Path(path).suffix.lower() in CONVERT_EXTS and _sniff_weak_container(path)


def scan_all() -> Dict[str, Any]:
    """全量扫描：合并根 + 零散 + 失败目录；弱索引封装同时进 pending 与 stream 桶。"""
    done_paths, history_by_path = _build_history_path_index()

    pending: List[Dict[str, Any]] = []
    stream: List[Dict[str, Any]] = []
    processed: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    failed_norm: Set[str] = set()  # 已收录失败视频的归一化路径

    all_videos, failed_dir, dup_dir = _collect_videos()
    for vp, mtime, size, weak in all_videos:
        norm = norm_path(vp)
        fs = (mtime, size)
        if norm in done_paths:
            # 用 history 中的稳定 id（原路径哈希），保持改名后命中缓存
            hist = history_by_path.get(norm)
            vid = hist.get("id") if hist else stable_id(vp)
            entry = make_entry(vp, fs, "processed", extra={"id": vid})
            if hist:
                entry["title"] = hist.get("title", "")
                entry["plot"] = hist.get("plot", "")
                entry["tags"] = hist.get("tags", [])
                entry["original_name"] = hist.get("original_name", "")
                entry["processed_at"] = hist.get("processed_at", 0)
                # 回填处理时的探针元数据
                hinfo = hist.get("info") or {}
                if hinfo.get("duration"):
                    entry["duration"] = hinfo["duration"]
                if hinfo.get("resolution"):
                    entry["resolution"] = hinfo["resolution"]
                if hinfo.get("codec"):
                    entry["codec"] = hinfo["codec"]
                if hinfo.get("size"):
                    entry["size"] = hinfo["size"]
            processed.append(entry)
        elif weak or _is_stream_video(vp):
            # 弱索引封装可直接处理：同时列入待处理与格式修复桶
            stream.append(make_entry(vp, fs, "stream"))
            pending.append(make_entry(vp, fs, "pending"))
        else:
            pending.append(make_entry(vp, fs, "pending"))

    for group, status in ((failed_dir, "failed"), (dup_dir, "duplicate")):
        for vp, mtime, size, _ in group:
            norm = norm_path(vp)
            if norm in failed_norm:
                continue
            failed.append(make_entry(vp, (mtime, size), status))
            failed_norm.add(norm)

    m = load_manifest()
    return {
        "pending": pending,
        "stream": stream,
        "processed": processed,
        "failed": failed,
        "roots": m.get("roots", []),
        "adhoc_files": m.get("adhoc_files", []),
        "adhoc_count": len(m.get("adhoc_files", [])),
    }

