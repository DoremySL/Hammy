"""环境：常量、日志。"""
import logging
import subprocess

# ── 路径与文件系统常量 ──
LONG_PATH_PREFIX = "\\\\?\\"
FAILED_DIR = "_failed"
DUPLICATES_DIR = "_duplicates"
SKIP_DIRS = frozenset({FAILED_DIR, DUPLICATES_DIR})

# CERTAIN 直接收集；AMBIGUOUS 需魔数嗅探确认
VIDEO_EXTS_CERTAIN = frozenset(
    ".mp4 .mov .avi .mkv .m4v .wmv .flv .webm .mts .m2ts .mpg .mpeg .vob .3gp .3g2 .rm .rmvb".split()
)
VIDEO_EXTS_AMBIGUOUS = frozenset({".ts"})
WEAK_CONTAINER_EXTS = (".ts", ".mts", ".m2ts", ".mpg", ".mpeg", ".vob", ".flv")

# ── 子进程参数（Windows 隐藏控制台）──
SUBPROCESS_KWARGS = {"creationflags": subprocess.CREATE_NO_WINDOW}

# ── 全局日志器 ──
logger = logging.getLogger("BatchRename")
