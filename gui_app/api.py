"""api.py — JS <-> Python 桥接层（pywebview）。"""
from __future__ import annotations

from typing import Optional

from . import runner
from .api_mixins import (
    ConfigPresetMixin,
    ExperimentalMixin,
    MediaMixin,
    ModelDownloadMixin,
    ProcessingMixin,
    SourcesMixin,
    SystemMixin,
)
from .js_push import js_pusher


class Api(
    SourcesMixin,
    ProcessingMixin,
    MediaMixin,
    ConfigPresetMixin,
    SystemMixin,
    ExperimentalMixin,
    ModelDownloadMixin,
):
    """暴露给前端 JS 的 API 对象（Mixin 组合）。"""

    def __init__(self):
        self._window = None
        self._runner: Optional[runner.PipelineRunner] = None
        self._last_dir: str = ""

    def _set_window(self, window) -> None:
        self._window = window
        js_pusher.set_window(window)
