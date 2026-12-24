"""GUI 层环境常量、路径与启动期依赖检测。"""
import os
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


def _resolve_ffmpeg(name: str) -> str:
    """解析 ffmpeg/ffprobe 路径：优先目录内 ffmpeg\\，其次系统 PATH 及常见安装路径。"""
    from batch_rename.dependencies import find_tool
    return find_tool(name)


def _find_python() -> str:
    """可用解释器：便携 python.exe → 当前进程解释器。"""
    portable = APP_ROOT / "python" / "python.exe"
    if portable.is_file():
        return str(portable)
    return sys.executable


PYTHON_EXE = _find_python()
FFMPEG_EXE = _resolve_ffmpeg("ffmpeg")
FFPROBE_EXE = _resolve_ffmpeg("ffprobe")

from batch_rename.env import VIDEO_EXTS_CERTAIN, VIDEO_EXTS_AMBIGUOUS  # noqa: E402

_VIDEO_EXTS = VIDEO_EXTS_CERTAIN | VIDEO_EXTS_AMBIGUOUS
_VIDEO_FILTER_GLOB = ";".join(f"*{ext}" for ext in sorted(_VIDEO_EXTS))
VIDEO_FILTER_WINFORMS = f"视频文件 ({_VIDEO_FILTER_GLOB})"


def check_all_startup_deps() -> dict:
    """启动期依赖检测（ffmpeg/ffprobe/openai）。"""
    missing = []
    if not os.path.isfile(FFMPEG_EXE):
        missing.append("ffmpeg.exe 未找到（目录内 ffmpeg\\ 或系统 PATH 均无）")
    if not os.path.isfile(FFPROBE_EXE):
        missing.append("ffprobe.exe 未找到（目录内 ffmpeg\\ 或系统 PATH 均无）")
    try:
        __import__("openai")
    except ImportError:
        missing.append("openai 库未安装（pip install openai）")
    return {
        "ok": not missing,
        "missing": missing,
        "python_path": PYTHON_EXE,
    }


def make_logger(prefix: str):
    """生成『callback 优先、缺省写 stderr（带模块前缀）』的日志函数。"""
    def _log(msg: str, callback=None) -> None:
        if callback:
            callback(msg)
        else:
            sys.stderr.write(f"[{prefix}] {msg}\n")
    return _log


def open_browser_url(url: str) -> dict:
    """用系统默认浏览器打开 URL。"""
    import webbrowser
    try:
        if not webbrowser.open(url):
            return {"ok": False, "error": "打开浏览器失败"}
        return {"ok": True, "url": url}
    except Exception as e:
        return {"ok": False, "error": f"打开浏览器失败: {e}"}
