"""工具函数：文件 I/O、哈希、解析与摘要输出。"""
import hashlib
import os
import re
import shutil
import stat
from pathlib import Path
from typing import Any, Optional, Tuple, Union

from .env import LONG_PATH_PREFIX, logger
from .types import SummaryStats

THUMB_TIME_RE = re.compile(r"\d{1,3}:\d{2}:\d{2}")


# ── 文件操作 ──
def to_long_path(path: str) -> str:
    """Windows 长路径前缀，突破 260 字符限制。"""
    if path.startswith(LONG_PATH_PREFIX):
        return path
    abs_path = os.path.abspath(path)
    if abs_path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + abs_path[2:]
    return LONG_PATH_PREFIX + abs_path


def norm_path(p) -> str:
    """路径归一化（normcase + normpath），用于大小写/分隔符不敏感比较。"""
    return os.path.normcase(os.path.normpath(str(p)))


def path_exists(path: Union[str, Path]) -> bool:
    return os.path.exists(to_long_path(str(path)))


def path_stat(path: Union[str, Path]) -> os.stat_result:
    return os.stat(to_long_path(str(path)))


def os_error_text(e: OSError) -> str:
    """OS 错误简短文案：{strerror} (os error {code})。"""
    code = getattr(e, "winerror", None) or e.errno
    return f"{e.strerror} (os error {code})"


def rename_file(src: str, dst: str) -> Tuple[bool, str]:
    try:
        os.replace(to_long_path(src), to_long_path(dst))
        return True, ""
    except OSError as e:
        logger.error(f"系统重命名失败: {e}")
        return False, os_error_text(e)


def force_rmtree(path: Union[str, Path]) -> None:
    """rmtree，Windows 只读文件先去只读位再删。"""
    def _onexc(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    shutil.rmtree(path, onexc=_onexc)


def partial_file_md5(path: str, chunk_size: int,
                     size: Optional[int] = None,
                     mid_tail: bool = False) -> Optional[str]:
    """计算文件两段各 chunk_size 字节的 MD5（小文件读全量）；mid_tail 采中段+尾段，否则头+尾。"""
    if size is None:
        try:
            size = path_stat(path).st_size
        except OSError:
            return None
    h = hashlib.md5()
    try:
        with open(to_long_path(path), "rb") as f:
            if size <= chunk_size * 2:
                h.update(f.read())
            else:
                if mid_tail:
                    f.seek((size - chunk_size) // 2)
                h.update(f.read(chunk_size))
                f.seek(size - chunk_size)
                h.update(f.read(chunk_size))
    except OSError:
        return None
    return h.hexdigest()


# ── 类型转换与解析 ──
def norm_language(lang: Any) -> str:
    """提示词语言归一：'en' 或 'zh'。"""
    return "en" if str(lang or "").strip().lower() == "en" else "zh"


def parse_hms_seconds(raw: Any) -> Optional[int]:
    """解析 HH:MM:SS 为整数秒；无效返回 None。"""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not THUMB_TIME_RE.fullmatch(s):
        return None
    h, m, sec = (int(x) for x in s.split(":"))
    return h * 3600 + m * 60 + sec
def safe_int(v, default=0):
    """容错 int 转换，失败返回 default；传 None 可区分字段缺失。"""
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def safe_float(v, default=0.0):
    """容错 float 转换，失败返回 default；传 None 可区分字段缺失。"""
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def safe_get(d, key, default, cast=int):
    """容错取键转换（int/float 等），缺失/转换失败返回 default。"""
    try:
        return cast(d.get(key, default))
    except (TypeError, ValueError):
        return default


# ── 格式化 ──
def fmt_size(size: float) -> str:
    """字节 → 人类可读大小（如 1.50 GB / 850.0 MB / 12 KB / 500 B）。"""
    if size >= 1024 * 1024 * 1024:
        return f"{size / 1024 / 1024 / 1024:.2f} GB"
    if size >= 1024 * 1024:
        return f"{size / 1024 / 1024:.1f} MB"
    if size >= 1024:
        return f"{size / 1024:.0f} KB"
    return f"{size} B"


# ── 摘要输出 ──
def retry_hint(retries: int, success: bool = False) -> str:
    if retries <= 0:
        return ""
    return f" (重试 {retries} 次后成功)" if success else f" (重试 {retries} 次)"


def print_summary(summary: SummaryStats) -> None:
    """输出批处理结果汇总报告。"""
    time_str = f" (耗时 {summary.elapsed:.0f}秒)" if summary.elapsed else ""
    logger.info(f"批量重命名完成{time_str}")
    logger.info(f"成功: {summary.ok}")
    if summary.skipped > 0:
        logger.info(f"跳过: {summary.skipped}")
    if summary.error > 0:
        logger.info(f"失败: {summary.error}")
    if summary.cancelled > 0:
        logger.info(f"未处理（已取消）: {summary.cancelled}")
    if summary.processed_count > 0 and summary.elapsed:
        logger.info(f"平均: {summary.elapsed / summary.processed_count:.1f} 秒/视频")
