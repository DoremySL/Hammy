"""运行时依赖引导：ffmpeg/ffprobe 定位 + openai 库延迟绑定。"""
import os
import sys
import shutil
from pathlib import Path
from typing import Tuple


class DependencyError(RuntimeError):
    """运行时依赖缺失（ffmpeg/openai 等）。"""


class AIClientBindings:
    """openai 库的延迟绑定容器。"""
    OpenAI = None
    APIConnectionError = None
    APITimeoutError = None
    APIStatusError = None

    def load(self) -> None:
        """导入 openai 库并绑定错误类。失败则抛出 DependencyError。"""
        try:
            from openai import (
                OpenAI,
                APIConnectionError,
                APITimeoutError,
                APIStatusError,
            )
            self.OpenAI = OpenAI
            self.APIConnectionError = APIConnectionError
            self.APITimeoutError = APITimeoutError
            self.APIStatusError = APIStatusError
        except ImportError:
            raise DependencyError(
                f"未检测到 openai 库。\n"
                f"请安装：{sys.executable} -m pip install 'openai>=1.0'"
            )

    @property
    def retryable_errors(self) -> Tuple[type, ...]:
        """可重试的 openai 异常元组，未加载时抛 DependencyError。"""
        if self.APIConnectionError is None:
            raise DependencyError("openai 依赖未加载，请先调用 ensure_dependencies()")
        return (self.APIConnectionError, self.APITimeoutError)


class FFmpegTools:
    """ffmpeg/ffprobe 可执行文件路径。"""
    ffmpeg: str = ""
    ffprobe: str = ""

    def locate(self) -> None:
        """定位 ffmpeg/ffprobe，失败则抛出 DependencyError。"""
        self.ffmpeg = find_tool("ffmpeg")
        self.ffprobe = find_tool("ffprobe")
        missing = [n for n, p in (("ffmpeg", self.ffmpeg), ("ffprobe", self.ffprobe)) if not p]
        if missing:
            raise DependencyError(
                f"找不到: {', '.join(missing)}\n"
                "请安装 ffmpeg 并确保在系统 PATH 中或放在脚本目录的 ffmpeg/ 下。"
            )


bindings = AIClientBindings()
ffmpeg_tools = FFmpegTools()


def find_tool(name: str) -> str:
    """定位可执行文件：脚本目录 ffmpeg/ → PATH → 常见安装路径。"""
    exe = name + ".exe"
    local = Path(__file__).parent.parent / "ffmpeg" / exe
    if local.exists():
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        winget_packages = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        for pkg in winget_packages.glob("Gyan.FFmpeg*"):
            for p in pkg.rglob(exe):
                return str(p)
    for base in (
        r"C:\ffmpeg\bin",
        r"C:\Program Files\ffmpeg\bin",
        r"C:\Program Files (x86)\ffmpeg\bin",
    ):
        p = Path(base) / exe
        if p.exists():
            return str(p)
    for user_base in os.environ.get("LOCALAPPDATA", ""), os.environ.get("ProgramFiles", ""):
        if not user_base:
            continue
        for sub in ("ffmpeg", "Gyan.FFmpeg", "Gyan.FFmpeg.Shared"):
            p = Path(user_base) / sub / "bin" / exe
            if p.exists():
                return str(p)
    return ""


def ensure_dependencies() -> None:
    """确保 ffmpeg/ffprobe 与 openai 库可用。"""
    ffmpeg_tools.locate()
    bindings.load()
