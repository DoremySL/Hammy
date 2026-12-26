"""同内容不同版本视频比对核心：定点/分窗指纹 + 平移对齐 + 聚组。"""
from __future__ import annotations

from pathlib import Path
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .dedup import file_keep_key
from .dependencies import ffmpeg_tools
from .env import WEAK_CONTAINER_EXTS
from .phash import dhash_gray
from .utils import norm_path, to_long_path
from .video import run_subprocess_with_cancel

# ── 指纹 ──
SAMPLE_POS = (0.15, 0.32, 0.50, 0.68, 0.85)
_FAST_FFMPEG_ARGS = ("-skip_loop_filter", "all", "-flags2", "fast")
_FRAME_BYTES = 72
_WINDOW_TIMEOUT = 60.0

# ── 判定 ──
ASPECT_TOL = 0.02
DHASH_MAX_DIST = 10
MIN_MATCHED_WINDOWS = 3
POINT_PHASE1_DIST = 14
POINT_MATCH_DIST = 12
POINT_TIGHT_DIST = 5


@dataclass(frozen=True)
class ScanMode:
    """扫描模式参数。"""
    dur_tol: float
    delta_range: int
    window_sec: float
    window_min_match: int
    windows: Tuple[int, ...] = (0, 1, 2, 3, 4)
    phase1_windows: Tuple[int, ...] = (2,)
    check_aspect: bool = True
    tiered_dur_tol: bool = False

    def dur_tol_for(self, duration: float) -> float:
        """按时长返回预筛容差。"""
        if not self.tiered_dur_tol:
            return self.dur_tol
        if duration < 60.0:
            return 1.0
        if duration < 180.0:
            return 1.5
        return self.dur_tol


FAST = ScanMode(2.5, 0, 0.0, 0, (0, 1, 2, 3, 4), (1, 2),
                check_aspect=True, tiered_dur_tol=True)
NORMAL = ScanMode(15.0, 15, 20.0, 5, (0, 1, 2, 3, 4), (2,), check_aspect=True)
EXTREME = ScanMode(35.0, 35, 36.0, 5, (0, 1, 2, 3, 4), (2,), check_aspect=False)
SCAN_MODES = {"fast": FAST, "normal": NORMAL, "extreme": EXTREME}


def _is_flat(b: bytes) -> bool:
    s = sorted(b)
    return (s[54] - s[18]) <= 4


def _frames_from_raw(raw: bytes, t0: float) -> List[Tuple[float, int]]:
    out = []
    n = len(raw) // _FRAME_BYTES
    for k in range(n):
        b = raw[k * _FRAME_BYTES:(k + 1) * _FRAME_BYTES]
        if _is_flat(b):
            continue
        out.append((t0 + k, dhash_gray(b)))
    return out


def _window_span(duration: float, idx: int, mode: ScanMode) -> Tuple[int, float]:
    actual_sec = min(mode.window_sec, duration, max(4.0, duration * 0.4))
    max_pos = max(0.0, duration - actual_sec)
    pos = max(0, min(int(round(max_pos)),
                     int(round(SAMPLE_POS[idx] * duration - actual_sec * 0.5))))
    return pos, actual_sec


def fingerprint_windows(path: str, duration: float,
                        idxs: Sequence[int],
                        stop_event: threading.Event,
                        mode: ScanMode = NORMAL) -> Dict[int, List[Tuple[float, int]]]:
    """抽取指纹帧 [(t, hash)]：FAST 为单帧定点，其余模式为分窗 fps=1。"""
    if not ffmpeg_tools.ffmpeg:
        ffmpeg_tools.locate()
    raw_out = ["-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
    src = to_long_path(path)
    result: Dict[int, List[Tuple[float, int]]] = {}
    point_mode = mode.window_sec <= 0

    for i in idxs:
        if stop_event.is_set():
            break
        if point_mode:
            pos = round(SAMPLE_POS[i] * duration, 2)
            cmd = [ffmpeg_tools.ffmpeg, "-y", *_FAST_FFMPEG_ARGS,
                   "-ss", f"{pos:.3f}", "-i", src, "-frames:v", "1",
                   "-vf", "scale=9:8,format=gray", *raw_out]
            _, stdout, _ = run_subprocess_with_cancel(cmd, _WINDOW_TIMEOUT, stop_event)
            raw = stdout or b""
            if len(raw) >= _FRAME_BYTES and not _is_flat(raw[:_FRAME_BYTES]):
                result[i] = [(pos, dhash_gray(raw[:_FRAME_BYTES]))]
            else:
                result[i] = []
        else:
            pos, sec = _window_span(duration, i, mode)
            cmd = [ffmpeg_tools.ffmpeg, "-y", *_FAST_FFMPEG_ARGS,
                   "-ss", f"{pos:.3f}", "-i", src, "-t", f"{sec:.3f}",
                   "-vf", "fps=1,scale=9:8,format=gray", *raw_out]
            _, stdout, _ = run_subprocess_with_cancel(cmd, _WINDOW_TIMEOUT, stop_event)
            result[i] = _frames_from_raw(stdout or b"", pos)
    return result


# ── 匹配与对齐 ──

@dataclass(frozen=True)
class AlignResult:
    """对齐结果：平移量 δ 与匹配窗统计。"""
    delta: float
    matched_bins: int
    n_bins: int
    total: int


def _match_count_map(bin_a: List[Tuple[float, int]],
                     b_map: Dict[int, int], delta: int) -> int:
    if not bin_a or not b_map:
        return 0
    count = 0
    for t, h in bin_a:
        hb = b_map.get(int(round(t)) + delta)
        if hb is not None and (h ^ hb).bit_count() <= DHASH_MAX_DIST:
            count += 1
    return count


def match_points(fp_a: Dict[int, List[Tuple[float, int]]],
                 fp_b: Dict[int, List[Tuple[float, int]]],
                 idxs: Sequence[int],
                 quick: bool = False) -> Optional[AlignResult]:
    """定点单帧指纹匹配。"""
    if quick:
        for i in idxs:
            fa, fb = fp_a.get(i), fp_b.get(i)
            if fa and fb and (fa[0][1] ^ fb[0][1]).bit_count() <= POINT_PHASE1_DIST:
                return AlignResult(0.0, 1, len(idxs), 1)
        return None
    dists = []
    for i in idxs:
        fa, fb = fp_a.get(i), fp_b.get(i)
        if fa and fb:
            dists.append((fa[0][1] ^ fb[0][1]).bit_count())
    hits = sum(1 for d in dists if d <= POINT_MATCH_DIST)
    tight = sum(1 for d in dists if d <= POINT_TIGHT_DIST)
    if hits >= MIN_MATCHED_WINDOWS or tight >= 2:
        return AlignResult(0.0, hits, len(dists), hits)
    return None


def align(segs_a: List[List[Tuple[float, int]]], segs_b: List[List[Tuple[float, int]]],
          delta_dur: float, duration_a: float, duration_b: float = 0.0,
          quick: bool = False, mode: ScanMode = NORMAL) -> Optional[AlignResult]:
    """分窗整数秒平移对齐。"""
    if (not segs_a or not segs_b or len(segs_a) != len(segs_b)
            or not any(segs_a) or not any(segs_b)):
        return None
    if not any(a and b for a, b in zip(segs_a, segs_b)):
        return None

    n_bins = len(segs_a)
    if quick:
        avail = min(len(segs_a[0]), len(segs_b[0]))
        thr = min(mode.window_min_match, max(2, avail // 2))
    else:
        dur_min = min(duration_a, duration_b or duration_a)
        thr = min(mode.window_min_match, max(2, int(dur_min * 0.4) // 3))

    dicts_b = [{int(round(t)): h for t, h in b} for b in segs_b]
    best_delta, best_matched, best_total = 0, -1, -1
    for d in range(-mode.delta_range, mode.delta_range + 1):
        per = [_match_count_map(a, db, d) for a, db in zip(segs_a, dicts_b)]
        total = sum(per)
        matched = sum(1 for c in per if c >= thr)
        if (matched, total) > (best_matched, best_total):
            best_delta, best_matched, best_total = d, matched, total
    if best_total <= 0:
        return None
    ok = (best_matched >= 1) if quick else best_matched >= MIN_MATCHED_WINDOWS
    if not ok:
        return None
    return AlignResult(float(best_delta), best_matched, n_bins, best_total)


def match_pair(fp_a: Dict[int, List[Tuple[float, int]]],
               fp_b: Dict[int, List[Tuple[float, int]]],
               duration_a: float, duration_b: float,
               mode: ScanMode = NORMAL,
               quick: bool = False) -> Optional[AlignResult]:
    """统一比对入口：按模式分派定点匹配或分窗对齐。"""
    idxs = mode.phase1_windows if quick else mode.windows
    if mode.window_sec <= 0:
        return match_points(fp_a, fp_b, idxs, quick=quick)
    return align([fp_a.get(i, []) for i in idxs],
                 [fp_b.get(i, []) for i in idxs],
                 duration_b - duration_a, duration_a, duration_b,
                 quick=quick, mode=mode)


# ── 聚组与保留 ──

_CODEC_FACTOR = {"av1": 1.5, "hevc": 1.4, "vp9": 1.25, "h264": 1.0}
_CODEC_DEFAULT_FACTOR = 0.85
_RES_TIER_RATIO = 0.95


def _res_area(res: str) -> int:
    try:
        w, h = res.split("x")
        return int(w) * int(h)
    except (ValueError, AttributeError):
        return 0


def aspect_ratio(res: str) -> float:
    try:
        w, h = res.split("x")
        hf = float(h)
        return float(w) / hf if hf else 0.0
    except (ValueError, AttributeError):
        return 0.0


def _effective_bitrate(meta: Dict) -> float:
    factor = _CODEC_FACTOR.get((meta.get("codec") or "").lower(), _CODEC_DEFAULT_FACTOR)
    size = float(meta.get("size") or 0)
    dur = float(meta.get("duration") or 0)
    return (size / dur if dur > 0 else size) * factor


def _is_standard_container(path: str) -> bool:
    return Path(path).suffix.lower() not in WEAK_CONTAINER_EXTS


def _pick_best_member(members: Sequence[str], metas: Dict[str, Dict]) -> str:
    pool = [m for m in members if metas[m].get("has_audio")] or list(members)
    max_area = max(_res_area(metas[m].get("resolution", "")) for m in pool)
    if max_area > 0:
        pool = [m for m in pool if _res_area(metas[m].get("resolution", "")) >= max_area * _RES_TIER_RATIO]
    return min(
        pool,
        key=lambda m: (
            0 if _is_standard_container(m) else 1,
            -_effective_bitrate(metas[m]),
            file_keep_key(m),
        ),
    )


def cluster_groups(metas: Dict[str, Dict], accepted: List[Tuple[str, str, AlignResult]],
                   preferred: Optional[Set[str]] = None):
    """union-find 聚组，返回 [{paths, keeps, edges}]；preferred 优先保留已处理成员。"""
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in accepted:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    groups: Dict[str, List[str]] = {}
    edges_by: Dict[str, List[Tuple[str, str, AlignResult]]] = {}
    for a, b, r in accepted:
        root = find(a)
        groups.setdefault(root, [])
        edges_by.setdefault(root, []).append((a, b, r))
        for m in (a, b):
            if m not in groups[root]:
                groups[root].append(m)

    pref = preferred or set()
    out = []
    for root, members in groups.items():
        keeps = [m for m in members if norm_path(m) in pref]
        if not keeps:
            keeps = [_pick_best_member(members, metas)]
        out.append({"paths": members, "keeps": keeps, "edges": edges_by[root]})
    return out
