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
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image

from .workspace_paths import PROBE_CACHE_FILE, stable_id, thumb_path
from .workspace_store import get_history_by_id, load_history, load_manifest, read_json, write_json
from .constants import (
    PROBE_POOL_WORKERS,
    PROBE_TIMEOUT,
    THUMB_LRU_MAX,
    THUMB_MAX_SIDE,
    THUMB_TIMEOUT,
)
from .env import FFMPEG_EXE, FFPROBE_EXE
from batch_rename.env import SUBPROCESS_KWARGS
from batch_rename.utils import norm_path, path_stat, to_long_path
from batch_rename.collector import VideoCollector, is_video_file, is_mpeg_ts
from batch_rename.format_fix import CONVERT_EXTS
from batch_rename.dedup import DUPLICATES_DIR


# ── 视频发现 ──


def collect_all() -> List[str]:
    """合并扫描 manifest 中所有根 + 零散文件。"""
    m = load_manifest()
    roots = [r for r in m.get("roots", []) if os.path.exists(r)]
    adhoc = [f for f in m.get("adhoc_files", []) if os.path.isfile(f)]
    videos = VideoCollector.collect(roots)
    seen = {norm_path(v) for v in videos}
    for f in adhoc:
        n = norm_path(f)
        if n not in seen and is_video_file(f):
            videos.append(f)
            seen.add(n)
    return videos


def collect_excluded() -> List[Tuple[str, str]]:
    """递归扫描所有根文件夹下的 _failed/_duplicates，返回 (路径, status) 列表，失败在前。"""
    m = load_manifest()
    failed: List[Tuple[str, str]] = []
    dup: List[Tuple[str, str]] = []
    for root in m.get("roots", []):
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            base = os.path.basename(dirpath).lower()
            if base == "_failed":
                status = "failed"
            elif base == DUPLICATES_DIR:
                status = "duplicate"
            else:
                continue
            for f in filenames:
                full = os.path.join(dirpath, f)
                if is_video_file(full):
                    (failed if status == "failed" else dup).append((full, status))
            dirnames[:] = []  # 不深入排除目录的子目录
    return failed + dup


def prune_excluded_dirs(dirs: List[str]) -> None:
    """排除目录（_failed/_duplicates）中已无任何视频时整目录删除。"""
    for d in dirs:
        try:
            p = Path(d)
            if not p.is_dir() or os.path.basename(d).lower() not in ("_failed", DUPLICATES_DIR):
                continue
            has_video = any(is_video_file(os.path.join(dp, f))
                            for dp, _, fs in os.walk(d) for f in fs)
            if not has_video:
                shutil.rmtree(p, ignore_errors=True)
        except Exception:
            pass


# ── 已处理识别 ──


def _is_processed(path: str, history_paths: Set[str]) -> bool:
    """路径在已处理集合中。"""
    return norm_path(path) in history_paths


def _build_history_path_index() -> Tuple[Set[str], Set[str], Dict[str, Dict[str, Any]]]:
    """返回 (done_paths, failed_paths, by_path)。"""
    h = load_history()
    done = set()
    failed = set()
    by_path: Dict[str, Dict[str, Any]] = {}
    for e in h.get("entries", []):
        status = e.get("status")
        new_p, orig_p = e.get("new_path"), e.get("original_path")
        # by_path 同时映射新名/原名 → 条目（供已处理视频查 id / 标题）
        for p in (new_p, orig_p):
            if p:
                by_path[norm_path(p)] = e
        if status in ("ok", "skipped"):
            # done 只记 new_path：用户手动改回原名后，原名不在 done → 回到待处理重新处理
            if new_p:
                done.add(norm_path(new_p))
            if status == "skipped" and orig_p:
                done.add(norm_path(orig_p))
        elif status in ("error", "frame_error"):
            for p in (new_p, orig_p):
                if p:
                    failed.add(norm_path(p))
    return done, failed, by_path


def processed_paths() -> Set[str]:
    """已处理视频路径集合（normcase）：ok 的现路径 + skipped 的原路径。"""
    done, _, _ = _build_history_path_index()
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


_probe_mem: Dict[str, Dict[str, Any]] = {}
_probe_loaded = False
# 探针缓存攒批落盘：miss 只进内存，防抖后统一写盘
_probe_dirty = False
# _probe_mem 唯一锁：并发 probe/prune/flush 互斥；落盘写快照避免遍历期间变更
_probe_lock = threading.Lock()
_probe_last_flush = 0.0


def probe_video(path: str) -> Dict[str, Any]:
    """探针元数据子集：先读缓存（mtime+size 校验），未命中真探针并写回。"""
    global _probe_loaded, _probe_dirty
    key = norm_path(path)
    try:
        st = path_stat(path)
        mtime, size = int(st.st_mtime), st.st_size
    except OSError:
        mtime, size = 0, 0
    with _probe_lock:
        if not _probe_loaded:
            _probe_mem.update(read_json(PROBE_CACHE_FILE, {}))
            _probe_loaded = True
        ent = _probe_mem.get(key)
        if ent and ent.get("mtime") == mtime and ent.get("size") == size \
                and ent.get("duration"):
            return {k: ent.get(k) for k in ("duration", "size", "resolution",
                                            "codec", "audio_codec", "has_audio")}
    info = _ffprobe_video(path)
    if info:
        entry = {"mtime": mtime, "size": size, **info}
        with _probe_lock:
            _probe_mem[key] = entry
            _probe_dirty = True
    return info


def flush_probe_cache(force: bool = False, debounce: float = 1.5) -> None:
    global _probe_dirty, _probe_last_flush
    now = time.time()
    with _probe_lock:
        if not _probe_dirty:
            return
        if not force and now - _probe_last_flush < debounce:
            return
        snapshot = dict(_probe_mem)
        _probe_dirty = False
        _probe_last_flush = now
    write_json(PROBE_CACHE_FILE, snapshot)


def prune_probe_cache(paths) -> None:
    global _probe_dirty
    if not _probe_loaded:
        return
    keep = {norm_path(p) for p in paths}
    with _probe_lock:
        stale = [k for k in _probe_mem if k not in keep]
        for k in stale:
            del _probe_mem[k]
        if stale:
            _probe_dirty = True
    flush_probe_cache(force=True)


def clear_probe_cache() -> None:
    """清空探针缓存：内存条目与磁盘文件一并删除（清除全部缓存时调用）。"""
    global _probe_dirty
    with _probe_lock:
        _probe_mem.clear()
        _probe_dirty = False
    try:
        PROBE_CACHE_FILE.unlink(missing_ok=True)
    except OSError:
        pass


def _ffprobe_video(path: str) -> Dict[str, Any]:
    """ffprobe 获取视频元数据子集。"""
    with _ffmpeg_semaphore:
        try:
            cmd = [
                FFPROBE_EXE, "-v", "quiet", "-print_format", "json",
                "-show_format", "-show_streams", path,
            ]
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=PROBE_TIMEOUT,
                encoding="utf-8", errors="replace", **SUBPROCESS_KWARGS,
            )
            if result.returncode != 0:
                return {}
            data = json.loads(result.stdout)
            fmt = data.get("format", {})
            streams = data.get("streams", [])
            vs = next((s for s in streams if s.get("codec_type") == "video"), None)
            astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
            try:
                duration = int(float(fmt.get("duration", 0)))
            except (TypeError, ValueError):
                duration = 0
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


_THUMB_TIME_RE = re.compile(r"\d{1,3}:\d{2}:\d{2}")


def _history_thumb_seconds(vid: str) -> Optional[float]:
    """history 中 AI 给出的 thumb_time（HH:MM:SS）→ 秒；无效返回 None。"""
    raw = (get_history_by_id(vid) or {}).get("thumb_time")
    if isinstance(raw, str) and _THUMB_TIME_RE.fullmatch(raw.strip()):
        h, m, s = (int(x) for x in raw.strip().split(":"))
        return h * 3600 + m * 60 + s
    return None


def invalidate_thumbnail(vid: str) -> None:
    """清除某视频的缩略图内存与磁盘缓存。"""
    with _thumb_lru_lock:
        _thumb_lru.pop(vid, None)
    try:
        thumb_path(vid).unlink(missing_ok=True)
    except OSError:
        pass


def _run_frame_extract(path: str, ss: float, quality: int,
                       vf: Optional[str] = None) -> "subprocess.CompletedProcess":
    """按 seek 抽一帧（JPEG bytes）：ss 为内容相对时间。"""
    vf_args = ["-vf", vf] if vf else []
    cmd = [
        FFMPEG_EXE, "-y", "-nostats",
        "-ss", f"{ss:.6f}", "-i", path,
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
            # 原子写磁盘缓存
            try:
                tmp = cache.with_suffix(".jpg.tmp")
                with open(tmp, "wb") as f:
                    f.write(result.stdout)
                os.replace(tmp, cache)
            except OSError:
                pass
            url = f"data:image/jpeg;base64,{base64.b64encode(result.stdout).decode()}"
            _thumb_lru_put(vid, url)
            return url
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
    cache = thumb_path(vid)
    try:
        tmp = cache.with_suffix(".jpg.tmp")
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, cache)
    except OSError:
        pass
    url = f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"
    _thumb_lru_put(vid, url)
    return url


# ── 扫描入口 ──


def make_entry(path: str, info: Optional[Dict[str, Any]] = None,
               status: str = "pending", extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    p = Path(path)
    info = info or {}
    # mtime 供前端排序；size 探针缺失时 stat 兜底
    try:
        st = p.stat()
        mtime = int(st.st_mtime)
        fs_size = st.st_size
    except OSError:
        mtime, fs_size = 0, 0
    entry = {
        "id": stable_id(path),
        "path": str(path),
        "name": p.name,
        "dir": str(p.parent),
        "size": info.get("size", 0) or fs_size,
        "mtime": mtime,
        "duration": info.get("duration", 0),
        "resolution": info.get("resolution", ""),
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


def processable_videos() -> List[str]:
    """可处理视频：全部发现结果（弱索引封装已可直接处理）。"""
    return list(collect_all())


def scan_all() -> Dict[str, Any]:
    """全量扫描：合并根 + 零散 + 失败目录；弱索引封装同时进 pending 与 stream 桶。"""
    done_paths, failed_paths, history_by_path = _build_history_path_index()

    pending: List[Dict[str, Any]] = []
    stream: List[Dict[str, Any]] = []
    processed: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    failed_norm: Set[str] = set()  # 已收录失败视频的归一化路径

    all_videos = collect_all()
    for vp in all_videos:
        norm = norm_path(vp)
        info = {}  # 不在主线程同步探针；交给前端按需请求
        if _is_processed(vp, done_paths):
            # 用 history 中的稳定 id（原路径哈希），保持改名后命中缓存
            hist = history_by_path.get(norm)
            vid = hist.get("id") if hist else stable_id(vp)
            entry = make_entry(vp, info, "processed",
                                extra={"id": vid})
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
        elif norm in failed_paths:
            entry = make_entry(vp, info, "failed")
            failed.append(entry)
            failed_norm.add(norm)
        elif _is_stream_video(vp):
            # 弱索引封装可直接处理：同时列入待处理与格式修复桶
            stream.append(make_entry(vp, info, "stream"))
            pending.append(make_entry(vp, info, "pending"))
        else:
            pending.append(make_entry(vp, info, "pending"))

    for vp, status in collect_excluded():
        norm = norm_path(vp)
        if norm in failed_norm:
            continue
        failed.append(make_entry(vp, {}, status))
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

