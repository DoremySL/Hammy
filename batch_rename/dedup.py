"""简易视频去重：大小分组 + 中尾部分哈希 → 移入 _duplicates/ 子目录。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Set, Tuple

from .env import DUPLICATES_DIR, logger
from .failed import move_with_companion
from .utils import norm_path, partial_file_md5, path_exists, path_stat

# 中段 / 尾段各读取的字节数
_CHUNK = 1024 * 1024


# ── 部分哈希 ──
def partial_hash(path: str, size: Optional[int] = None) -> Optional[str]:
    """读取文件中段与尾段各 _CHUNK 字节计算 MD5，失败返回 None。"""
    return partial_file_md5(path, _CHUNK, size=size, mid_tail=True)


# ── 查找重复 ──
_COPY_MARKERS = re.compile(
    r"[（(\[]\d{1,3}[)）\]]|副本|拷贝|(?:^|[\s_-])(?:copy|dup)(?=$|[\s_\d-])|_\d{1,3}$",
    re.IGNORECASE,
)
_SUB_SUFFIXES = (".srt", ".zh.srt")


def _has_companion_sub(path: str) -> bool:
    p = Path(path)
    return any(path_exists(p.parent / f"{p.stem}{suf}") for suf in _SUB_SUFFIXES)


def file_keep_key(path: str) -> Tuple[int, int, int, int, str]:
    """文件与命名保留优先级排序键（越小越优先）。"""
    p = norm_path(path)
    pp = Path(p)
    stem = pp.stem
    return (
        0 if _has_companion_sub(path) else 1,
        len(_COPY_MARKERS.findall(stem)),
        len(pp.parts),
        len(stem),
        p,
    )


def find_duplicates(paths: List[str],
                    preferred: Optional[Set[str]] = None,
                    sizes: Optional[Dict[str, int]] = None) -> List[Dict]:
    """在视频列表中查找内容重复分组；preferred（normcase 集合）优先保留已处理成员。"""
    pref = preferred or set()
    size_map = sizes or {}
    by_size: Dict[int, List[str]] = {}
    for p in paths:
        size = size_map.get(p)
        if size is None:
            try:
                size = path_stat(p).st_size
            except OSError:
                continue
        by_size.setdefault(size, []).append(p)

    candidates = [
        (size, p)
        for size, same_size in by_size.items()
        if len(same_size) >= 2
        for p in same_size
    ]
    if not candidates:
        return []

    workers = min(8, os.cpu_count() or 4, len(candidates))
    with ThreadPoolExecutor(workers) as ex:
        digests = list(ex.map(lambda item: partial_hash(item[1], size=item[0]), candidates))

    by_key: Dict[Tuple[int, str], List[str]] = {}
    for (size, p), digest in zip(candidates, digests):
        if digest is None:
            continue
        by_key.setdefault((size, digest), []).append(p)

    groups: List[Dict] = []
    for (size, _), dup in by_key.items():
        if len(dup) < 2:
            continue
        dup_sorted = sorted(dup, key=file_keep_key)
        keeps = [p for p in dup_sorted if norm_path(p) in pref]
        if not keeps:
            keeps = [dup_sorted[0]]
        groups.append({
            "keeps": keeps,
            "remove": [p for p in dup_sorted if p not in keeps],
            "size": size,
        })
    return groups


# ── 执行移动 ──
def move_to_duplicates(remove_paths: List[str]) -> Tuple[List[str], List[str]]:
    """将判定为重复的文件移入其所在目录的 _duplicates/ 子目录。"""
    moved: List[str] = []
    errors: List[str] = []
    for full_path in remove_paths:
        ok, dest, err = move_with_companion(full_path, DUPLICATES_DIR)
        if not ok:
            logger.warning(f"无法移动重复文件 {full_path}: {err}")
            errors.append(full_path)
            continue
        moved.append(full_path)
        logger.info(f"已移除重复文件: {dest.parent.name}/{dest.name}")
    return moved, errors
