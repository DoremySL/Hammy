"""管线共享状态：统计计数与熔断器。"""
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Optional

from .types import SummaryStats
from .config import Config
from .env import logger


# ── 熔断器常量 ──
CIRCUIT_WINDOW_SEC = 120        # 失败时间窗（秒）
AI_FAILURE_THRESHOLD = 5        # AI 失败熔断阈值
_FRAME_FAILURE_THRESHOLD = 10    # 抽帧失败熔断阈值
_SUCCESS_RESET_STREAK = 3        # 连续成功达到此数则清空对应失败窗口（软复位）


@dataclass
class _CircuitBreaker:
    """单类任务滑动窗口熔断器。"""
    label: str
    window: deque = field(default_factory=deque)
    tripped: bool = False
    streak: int = 0

    def record_failure(self, now: float, window_sec: float, threshold: int,
                       stop_event: threading.Event, scenario: str) -> Tuple[bool, Optional[str]]:
        self.streak = 0
        if self.tripped:
            return True, None
        while self.window and now - self.window[0] > window_sec:
            self.window.popleft()
        self.window.append(now)
        failures = len(self.window)
        if failures >= threshold:
            stop_event.set()
            self.tripped = True
            return True, f"最近 {window_sec:.0f} 秒内{self.label}失败 {failures} 次（{scenario}）！已停止自动重命名。"
        return False, None

    def record_success(self) -> None:
        self.streak += 1
        if self.streak >= _SUCCESS_RESET_STREAK:
            self.window.clear()
            self.streak = 0


@dataclass
class PipelineStats:
    """生产者-消费者管线共享状态，线程安全。"""
    total: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    ok: int = 0
    error: int = 0
    skipped: int = 0
    cancelled: int = 0  # 停止时已入队未处理的任务数
    error_files: List[Tuple[str, str]] = field(default_factory=list)
    done: int = 0

    context_warning_shown: bool = False
    fatal_error: Optional[str] = None

    # 熔断窗口大小（秒）和阈值（ai_* 按 config 动态调整）
    ai_window_sec: float = CIRCUIT_WINDOW_SEC
    ai_failure_threshold: int = AI_FAILURE_THRESHOLD
    frame_window_sec: float = CIRCUIT_WINDOW_SEC
    frame_failure_threshold: int = _FRAME_FAILURE_THRESHOLD

    _ai_breaker: _CircuitBreaker = field(default_factory=lambda: _CircuitBreaker(" AI 任务"), init=False, repr=False)
    _frame_breaker: _CircuitBreaker = field(default_factory=lambda: _CircuitBreaker("抽帧"), init=False, repr=False)

    @property
    def ai_tripped(self) -> bool:
        return self._ai_breaker.tripped

    @property
    def frame_tripped(self) -> bool:
        return self._frame_breaker.tripped

    def inc(self, key: str):
        with self._lock:
            if key == "ok":
                self.ok += 1
            elif key == "error":
                self.error += 1
            elif key == "skipped":
                self.skipped += 1
            else:
                raise ValueError(f"无效的统计键: {key}")

    def add_error_file(self, vp: str):
        with self._lock:
            self.error_files.append((vp, Path(vp).name))

    def inc_cancelled(self) -> None:
        """停止时清点出队/队列中未处理的任务。"""
        with self._lock:
            self.cancelled += 1

    def inc_done(self) -> Tuple[int, int]:
        with self._lock:
            self.done += 1
            return self.done, self.total

    def record_failure(self, stop_event: threading.Event, scenario: str = "处理失败",
                       category: str = "ai") -> bool:
        """记录失败；窗口内失败数超阈值则熔断。"""
        now = time.time()
        with self._lock:
            if category == "frame":
                tripped, msg = self._frame_breaker.record_failure(
                    now, self.frame_window_sec, self.frame_failure_threshold, stop_event, scenario)
            else:
                tripped, msg = self._ai_breaker.record_failure(
                    now, self.ai_window_sec, self.ai_failure_threshold, stop_event, scenario)
        if msg:
            logger.critical(msg)
        return tripped

    def record_success(self, category: str = "ai"):
        """记录成功；连续成功则软复位熔断窗口。"""
        with self._lock:
            (self._frame_breaker if category == "frame" else self._ai_breaker).record_success()

    def show_context_warning(self, config: Config):
        with self._lock:
            if self.context_warning_shown:
                return
            self.context_warning_shown = True
        logger.warning("检测到上下文窗口溢出错误 (Context Length Exceeded)")
        logger.warning("建议方案：")
        logger.warning(f" 1. 减少采样点位 (当前: {config.sampling_points})")
        logger.warning(f" 2. 减少每点帧数 (当前: {config.frames_per_point})")
        logger.warning(f" 3. 降低抽帧分辨率 (当前长边: {config.frame_max_side})")
        logger.warning(" 4. 检查本地模型配置是否限制了 Context Window")

    def to_summary(self, elapsed: float) -> SummaryStats:
        with self._lock:
            return SummaryStats(
                ok=self.ok, skipped=self.skipped, error=self.error,
                cancelled=self.cancelled,
                elapsed=elapsed,
                processed_count=self.done,
            )
