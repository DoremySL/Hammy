"""GUI 层环境常量、路径与启动期依赖检测。"""
import os
import sys
from pathlib import Path

# 应用根目录（gui_app 的上一级）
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
# ffmpeg / ffprobe：优先目录内 ffmpeg\，其次系统 PATH（及常见安装路径）
FFMPEG_EXE = _resolve_ffmpeg("ffmpeg")
FFPROBE_EXE = _resolve_ffmpeg("ffprobe")

# 扩展名集合单一来源在引擎层
from batch_rename.env import VIDEO_EXTS_CERTAIN, VIDEO_EXTS_AMBIGUOUS  # noqa: E402

# 文件对话框过滤器（由引擎层扩展名集合生成）
_VIDEO_EXTS = VIDEO_EXTS_CERTAIN | VIDEO_EXTS_AMBIGUOUS
_VIDEO_FILTER_GLOB = ";".join(f"*{ext}" for ext in sorted(_VIDEO_EXTS))
VIDEO_FILTER_WINFORMS = f"视频文件 ({_VIDEO_FILTER_GLOB})"
VIDEO_FILTER_NATIVE = f"视频文件\0{_VIDEO_FILTER_GLOB}\0所有文件\0*.*\0\0"


def check_dependencies() -> dict:
    """启动期依赖检测。"""
    result = {
        "ok": True,
        "missing": [],
        "python": os.path.isfile(PYTHON_EXE),
        "python_path": PYTHON_EXE,
        "ffmpeg": False,
        "ffprobe": False,
        "openai": False,
        "webview": False,
    }

    # ffmpeg / ffprobe
    if os.path.isfile(FFMPEG_EXE):
        result["ffmpeg"] = True
    else:
        result["missing"].append("ffmpeg.exe 未找到（目录内 ffmpeg\\ 或系统 PATH 均无）")
    if os.path.isfile(FFPROBE_EXE):
        result["ffprobe"] = True
    else:
        result["missing"].append("ffprobe.exe 未找到（目录内 ffmpeg\\ 或系统 PATH 均无）")

    try:
        __import__("openai")
        result["openai"] = True
    except ImportError:
        result["missing"].append("openai 库未安装（pip install openai）")

    try:
        __import__("webview")
        result["webview"] = True
    except ImportError:
        result["missing"].append("pywebview 库未安装（pip install pywebview）")

    result["ok"] = not result["missing"]
    return result


def check_all_startup_deps() -> dict:
    """启动期全量依赖检测（基础 + WebView2 + .NET）。"""
    deps = check_dependencies()
    if sys.platform == "win32":
        wv2 = check_webview2_runtime()
        deps["webview2"] = wv2
        if not wv2:
            deps["missing"].append(
                "WebView2 Runtime 未安装（请从 microsoft.com 下载安装）"
            )
            deps["ok"] = False
        # pythonnet 走 netfx 运行时，无需 .NET Desktop Runtime
        if not check_dotnet_framework():
            deps["missing"].append(
                ".NET Framework 4.8 不可用（pythonnet + WinForms 需要）"
            )
            deps["ok"] = False
    return deps


def check_webview2_runtime() -> bool:
    """Windows 下检测 WebView2 Runtime 是否可用。"""
    if sys.platform != "win32":
        return True
    try:
        import winreg  # type: ignore
        for hive, path in (
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"),
            (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"),
        ):
            try:
                key = winreg.OpenKey(hive, path)
                winreg.CloseKey(key)
                return True
            except OSError:
                continue
        return False
    except (OSError, ImportError) as e:
        sys.stderr.write(f"[env] WebView2 检测异常（放行）: {e}\n")
        return True


def check_dotnet_framework() -> bool:
    """检测 .NET Framework 4.x 是否可用。"""
    if sys.platform != "win32":
        return True
    try:
        import winreg  # type: ignore
        key_path = r"SOFTWARE\Microsoft\NET Framework Setup\NDP\v4\Full"
        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                key = winreg.OpenKey(hive, key_path)
                try:
                    release, _ = winreg.QueryValueEx(key, "Release")
                finally:
                    winreg.CloseKey(key)
                return bool(release)
            except OSError:
                continue
        return False
    except (OSError, ImportError) as e:
        sys.stderr.write(f"[env] .NET Framework 检测异常（放行）: {e}\n")
        return True


def make_logger(prefix: str):
    """生成『callback 优先、缺省写 stderr（带模块前缀）』的日志函数。"""
    def _log(msg: str, callback=None) -> None:
        if callback:
            callback(msg)
        else:
            sys.stderr.write(f"[{prefix}] {msg}\n")
    return _log
