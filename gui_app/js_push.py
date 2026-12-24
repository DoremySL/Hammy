"""js_push.py — JS 推送队列。"""
from __future__ import annotations

import json
import sys
import threading
from typing import List, Tuple

from .constants import PUSH_QUEUE_MAX

_LOG_METHODS = frozenset({"appendLog", "appendLlamaLog"})


class JSPushQueue:
    """线程安全的 JS 推送队列。"""

    def __init__(self):
        self._queue: List[Tuple[bool, str]] = []
        self._lock = threading.Lock()
        self._window = None

    def set_window(self, window) -> None:
        self._window = window

    def push(self, method: str, *args) -> None:
        """构造 window.__ui.method(arg1, arg2, ...) 推入队列。"""
        try:
            js_args = ", ".join(json.dumps(a, ensure_ascii=False) for a in args)
            js = f"window.__ui&&window.__ui.{method}&&window.__ui.{method}({js_args});"
        except Exception as e:
            sys.stderr.write(f"[js_push] push 序列化失败 ({method}): {e}\n")
            return
        is_log = method in _LOG_METHODS
        with self._lock:
            self._queue.append((is_log, js))
            if len(self._queue) > PUSH_QUEUE_MAX:
                # 队列超限时优先丢弃最旧日志，保留状态控制事件
                overflow = len(self._queue) - PUSH_QUEUE_MAX
                kept: List[Tuple[bool, str]] = []
                for item in self._queue:
                    if overflow > 0 and item[0]:
                        overflow -= 1
                        continue
                    kept.append(item)
                self._queue = kept[-PUSH_QUEUE_MAX:]

    def flush(self) -> None:
        """把队列中的 JS 全部 evaluate（单一 flush 线程调用）。"""
        if self._window is None:
            return
        with self._lock:
            queue = self._queue[:]
            self._queue.clear()
        if not queue:
            return
        failed = 0
        first_err = None
        for _, js in queue:
            try:
                self._window.evaluate_js(js)
            except Exception as e:
                failed += 1
                if first_err is None:
                    first_err = e
        if failed:
            sys.stderr.write(
                f"[js_push] {failed}/{len(queue)} 条 JS 推送失败: {first_err}\n")


js_pusher = JSPushQueue()
