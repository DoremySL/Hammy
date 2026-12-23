"""公用帧预处理：黑帧纯色剔除、黑边裁剪、缩放、同点位去重。"""
import base64
import io
from typing import Dict, List, Optional, Tuple

from PIL import Image

from .env import logger
from .phash import dhash_gray, ncc
from .types import Frame

RawFrame = Tuple[float, bytes, int]

BAR_PIXEL = 20
BLACK_FRAME = 0.99
FLAT_SPAN = 2
FLAT_COVER = 0.99
BAR_RATIO = 0.99
BAR_MAX_TRIM = 0.45
JPEG_QUALITY = 95

_DEDUP_DHASH_MAX = 20
_DEDUP_NCC_MIN = 0.80
_BIN_TRANS = bytes(1 if v < BAR_PIXEL else 0 for v in range(256))


def _trim_bars(g: Image.Image) -> Tuple[int, int, int, int]:
    """扫描四边黑边并返回裁剪框。"""
    w, h = g.size
    raw = g.tobytes()
    row_thr, col_thr = w * BAR_RATIO, h * BAR_RATIO
    max_y, max_x = h * BAR_MAX_TRIM, w * BAR_MAX_TRIM

    top = 0
    while top < max_y and raw[top * w:(top + 1) * w].translate(_BIN_TRANS).count(1) >= row_thr:
        top += 1
    bottom = h
    while h - bottom < max_y and raw[(bottom - 1) * w:bottom * w].translate(_BIN_TRANS).count(1) >= row_thr:
        bottom -= 1
    left = 0
    while left < max_x and raw[left::w].translate(_BIN_TRANS).count(1) >= col_thr:
        left += 1
    right = w
    while w - right < max_x and raw[right - 1::w].translate(_BIN_TRANS).count(1) >= col_thr:
        right -= 1
    return left, top, right, bottom


def preprocess_frame_signature(jpeg: bytes,
                               max_side: Optional[int] = None) -> Optional[Tuple[bytes, int, bytes]]:
    """预处理单帧并返回 (JPEG, dhash, 灰度签名)；无效帧返回 None。"""
    try:
        im = Image.open(io.BytesIO(jpeg))
        im.load()
    except (OSError, ValueError):
        return None
    g = im.convert("L")
    w, h = g.size
    if w <= 0 or h <= 0:
        return None
    hist = g.histogram()
    if sum(hist[:BAR_PIXEL]) >= w * h * BLACK_FRAME:
        return None
    peak = max(range(256), key=hist.__getitem__)
    lo, hi = max(0, peak - FLAT_SPAN), min(256, peak + FLAT_SPAN + 1)
    if sum(hist[lo:hi]) >= w * h * FLAT_COVER:
        return None
    left, top, right, bottom = _trim_bars(g)
    cropped = (left, top, right, bottom) != (0, 0, w, h)
    cw, ch = right - left, bottom - top
    need_resize = max_side is not None and max(cw, ch) > max_side
    if not cropped and not need_resize:
        content, out = g, jpeg
    else:
        out_im = im.crop((left, top, right, bottom)) if cropped else im
        content = g.crop((left, top, right, bottom)) if cropped else g
        if need_resize:
            out_im.thumbnail((max_side, max_side), Image.HAMMING)
        buf = io.BytesIO()
        try:
            out_im.save(buf, "JPEG", quality=JPEG_QUALITY, subsampling=0)
        except (OSError, ValueError):
            return None
        out = buf.getvalue()
    dhash = dhash_gray(content.resize((9, 8), Image.BOX).tobytes())
    sig = content.resize((32, 32), Image.BOX).tobytes()
    return out, dhash, sig


def _dedup_point_frames(items: List[Tuple[float, bytes, int, int, bytes]]) -> List[Frame]:
    """同点位近似帧去重并编码为 Frame。"""
    kept: List[Frame] = []
    by_point: Dict[int, List[Tuple[int, bytes]]] = {}
    for ts, jpeg, pi, dh, sig in items:
        prev = by_point.get(pi, [])
        if any((dh ^ h).bit_count() <= _DEDUP_DHASH_MAX
               and ncc(sig, s) >= _DEDUP_NCC_MIN for h, s in prev):
            continue
        kept.append(Frame(ts, base64.b64encode(jpeg).decode(), pi))
        by_point.setdefault(pi, []).append((dh, sig))
    if len(kept) != len(items):
        logger.debug(f"同点位相似去重: {len(items)} -> {len(kept)}")
    return kept


def preprocess_frames(frames: List[RawFrame],
                      max_side: Optional[int] = None) -> List[Frame]:
    """批量帧预处理：滤帧、裁边、缩放、同点位去重。"""
    items: List[Tuple[float, bytes, int, int, bytes]] = []
    for ts, jpeg, pi in frames:
        result = preprocess_frame_signature(jpeg, max_side=max_side)
        if result is not None:
            done, dh, sig = result
            items.append((ts, done, pi, dh, sig))
    return _dedup_point_frames(items)
