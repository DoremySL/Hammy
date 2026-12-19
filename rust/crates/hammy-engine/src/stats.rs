//! 管线共享状态：统计计数与熔断器（Python `batch_rename/stats.py` 对位）。

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Instant;

use log::{error, warn};

use crate::config::Config;
use crate::env::{SEP_CHAR, SEP_WIDTH};
use crate::similarity::CancelFlag;
use crate::types::{RecordStatus, RenameRecord, SummaryStats};

// ── 熔断器常量 ──
pub const CIRCUIT_WINDOW_SEC: f64 = 120.0; // 失败时间窗（秒）
pub const AI_FAILURE_THRESHOLD: usize = 5; // AI 失败熔断阈值
pub const FRAME_FAILURE_THRESHOLD: usize = 10; // 抽帧失败熔断阈值
pub const SUCCESS_RESET_STREAK: usize = 3; // 连续成功达到此数则清空对应失败窗口（软复位）

/// 熔断类别（Python 对位 `category: str = "ai" | "frame"`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Circuit {
    Ai,
    Frame,
}

/// `inc()` 允许的统计键（Python 对位字符串 "ok"/"error"/"skipped"）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatKey {
    Ok,
    Error,
    Skipped,
}

struct StatsInner {
    total: usize,
    ok: usize,
    error: usize,
    skipped: usize,
    /// 停止时已入队但未处理的任务数（用于计数核对）
    cancelled: usize,
    results: Vec<RenameRecord>,
    error_files: Vec<(String, String)>,
    /// 致命错误（首个，Python 对位 `fatal_error`）
    fatal_error: Option<String>,
    done: usize,
    ai_window: VecDeque<Instant>,    // 失败时间戳
    frame_window: VecDeque<Instant>, // 失败时间戳
    ai_tripped: bool,
    frame_tripped: bool,
    context_warning_shown: bool,
    // 熔断窗口大小（秒）和阈值：均根据 config 动态调整
    ai_window_sec: f64,
    ai_failure_threshold: usize,
    frame_window_sec: f64,
    frame_failure_threshold: usize,
    // 连续成功计数（用于复位熔断窗口）
    ai_success_streak: usize,
    frame_success_streak: usize,
}

/// 生产者-消费者管线共享状态，线程安全。
pub struct PipelineStats {
    inner: Mutex<StatsInner>,
}

impl PipelineStats {
    pub fn new(total: usize) -> Self {
        Self::with_circuit_params(
            total,
            AI_FAILURE_THRESHOLD,
            CIRCUIT_WINDOW_SEC,
            FRAME_FAILURE_THRESHOLD,
            CIRCUIT_WINDOW_SEC,
        )
    }

    /// 测试/runner 构造：显式指定熔断参数。
    pub fn with_circuit_params(
        total: usize,
        ai_failure_threshold: usize,
        ai_window_sec: f64,
        frame_failure_threshold: usize,
        frame_window_sec: f64,
    ) -> Self {
        Self {
            inner: Mutex::new(StatsInner {
                total,
                ok: 0,
                error: 0,
                skipped: 0,
                cancelled: 0,
                results: Vec::new(),
                error_files: Vec::new(),
                fatal_error: None,
                done: 0,
                ai_window: VecDeque::new(),
                frame_window: VecDeque::new(),
                ai_tripped: false,
                frame_tripped: false,
                context_warning_shown: false,
                ai_window_sec,
                ai_failure_threshold,
                frame_window_sec,
                frame_failure_threshold,
                ai_success_streak: 0,
                frame_success_streak: 0,
            }),
        }
    }

    pub fn inc(&self, key: StatKey) {
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match key {
            StatKey::Ok => s.ok += 1,
            StatKey::Error => s.error += 1,
            StatKey::Skipped => s.skipped += 1,
        }
    }

    pub fn add_result(
        &self,
        status: RecordStatus,
        old_name: impl Into<String>,
        new_name: impl Into<String>,
    ) {
        self.add_result_with_message(status, old_name, new_name, String::new())
    }

    pub fn add_result_with_message(
        &self,
        status: RecordStatus,
        old_name: impl Into<String>,
        new_name: impl Into<String>,
        message: impl Into<String>,
    ) {
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        s.results.push(RenameRecord {
            status,
            old_name: old_name.into(),
            new_name: new_name.into(),
            message: message.into(),
        });
    }

    pub fn add_error_file(&self, vp: impl Into<String>) {
        let vp = vp.into();
        // Python 对位 Path(vp).name
        let name = std::path::Path::new(&vp)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        s.error_files.push((vp, name));
    }

    /// 停止时清点出队/队列中未处理的任务。
    pub fn inc_cancelled(&self) {
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        s.cancelled += 1;
    }

    /// 返回 (done, total)。
    pub fn inc_done(&self) -> (usize, usize) {
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        s.done += 1;
        (s.done, s.total)
    }

    /// 记录一次失败：时间窗内失败数达阈值时触发取消并返回 true。
    pub fn record_failure(&self, stop: &dyn CancelFlag, scenario: &str, category: Circuit) -> bool {
        let now = Instant::now();
        let mut tripped_msg: Option<String> = None;
        {
            let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            match category {
                Circuit::Frame => {
                    s.frame_success_streak = 0;
                    if s.frame_tripped {
                        return true;
                    }
                    let (window, threshold) = (s.frame_window_sec, s.frame_failure_threshold);
                    while let Some(front) = s.frame_window.front() {
                        if now.duration_since(*front).as_secs_f64() > window {
                            s.frame_window.pop_front();
                        } else {
                            break;
                        }
                    }
                    s.frame_window.push_back(now);
                    let failures = s.frame_window.len();
                    if failures >= threshold {
                        stop.cancel();
                        s.frame_tripped = true;
                        tripped_msg = Some(format!(
                            "最近 {window:.0} 秒内抽帧失败 {failures} 次（{scenario}）！已停止自动重命名。"
                        ));
                    }
                }
                Circuit::Ai => {
                    s.ai_success_streak = 0;
                    if s.ai_tripped {
                        return true;
                    }
                    let (window, threshold) = (s.ai_window_sec, s.ai_failure_threshold);
                    while let Some(front) = s.ai_window.front() {
                        if now.duration_since(*front).as_secs_f64() > window {
                            s.ai_window.pop_front();
                        } else {
                            break;
                        }
                    }
                    s.ai_window.push_back(now);
                    let failures = s.ai_window.len();
                    if failures >= threshold {
                        stop.cancel();
                        s.ai_tripped = true;
                        tripped_msg = Some(format!(
                            "最近 {window:.0} 秒内 AI 任务失败 {failures} 次（{scenario}）！已停止自动重命名。"
                        ));
                    }
                }
            }
        }
        // 日志在锁外输出
        if let Some(msg) = tripped_msg {
            error!("{msg}");
            return true;
        }
        false
    }

    /// 记录一次成功；连续成功达阈值则软复位对应熔断窗口。
    pub fn record_success(&self, category: Circuit) {
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match category {
            Circuit::Frame => {
                s.frame_success_streak += 1;
                if s.frame_success_streak >= SUCCESS_RESET_STREAK {
                    s.frame_window.clear();
                    s.frame_tripped = false;
                    s.frame_success_streak = 0;
                }
            }
            Circuit::Ai => {
                s.ai_success_streak += 1;
                if s.ai_success_streak >= SUCCESS_RESET_STREAK {
                    s.ai_window.clear();
                    s.ai_tripped = false;
                    s.ai_success_streak = 0;
                }
            }
        }
    }

    pub fn show_context_warning(&self, config: &Config) {
        {
            let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if s.context_warning_shown {
                return;
            }
            s.context_warning_shown = true;
        }
        let bar = SEP_CHAR.repeat(SEP_WIDTH);
        warn!("\n{bar}");
        warn!("检测到上下文窗口溢出错误 (Context Length Exceeded)");
        warn!("建议方案：");
        warn!(" 1. 减少采样点位 (当前: {})", config.sampling_points);
        warn!(" 2. 减少每点帧数 (当前: {})", config.frames_per_point);
        warn!(" 3. 降低抽帧分辨率 (当前长边: {})", config.frame_max_side);
        warn!(" 4. 检查本地模型配置是否限制了 Context Window");
        warn!("{bar}\n");
    }

    pub fn to_summary(&self, elapsed: f64) -> SummaryStats {
        let s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        SummaryStats {
            results: s.results.clone(),
            ok: s.ok,
            skipped: s.skipped,
            error: s.error,
            cancelled: s.cancelled,
            elapsed,
            // 实际处理数用 done（停止时未处理的任务不计入，避免虚报）
            processed_count: s.done,
        }
    }

    // ── 测试/诊断访问器（Python 侧字段直读）──

    pub fn ok(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).ok
    }

    pub fn error(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).error
    }

    pub fn skipped(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).skipped
    }

    pub fn cancelled(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cancelled
    }

    /// 熔断标志读取（测试断言用；生产由 to_summary 经内部字段输出）。
    #[cfg(test)]
    pub fn ai_tripped(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ai_tripped
    }

    /// 同 [`ai_tripped`]（帧缓存熔断标志，测试断言用）。
    #[cfg(test)]
    pub fn frame_tripped(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .frame_tripped
    }

    /// runner 设置熔断阈值（Python 对位直接赋值 `stats.ai_failure_threshold = max(2, min(workers+1, 5))`）。
    pub fn set_ai_failure_threshold(&self, v: usize) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ai_failure_threshold = v;
    }

    /// runner 设置 AI 失败窗口（Python 对位直接赋值）。
    pub fn set_ai_window_sec(&self, v: f64) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ai_window_sec = v;
    }

    pub fn ai_failure_threshold(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ai_failure_threshold
    }

    pub fn ai_window_sec(&self) -> f64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ai_window_sec
    }

    pub fn total(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).total
    }

    /// (path, name) 列表克隆（cleanup 用；Python 对位字段直读）。
    pub fn error_files(&self) -> Vec<(String, String)> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .error_files
            .clone()
    }

    /// 首个致命错误（Python 对位 `stats.fatal_error`）。
    pub fn fatal_error(&self) -> Option<String> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .fatal_error
            .clone()
    }

    /// 仅首个生效（Python 对位 `if stats.fatal_error is None: set`）。
    pub fn set_fatal_error_if_none(&self, msg: impl Into<String>) {
        let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if s.fatal_error.is_none() {
            s.fatal_error = Some(msg.into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::similarity::AtomicCancel;

    // ═══ TestCircuitBreakerAI（Python tests/test_stats.py 直译）═══

    #[test]
    fn trips_after_threshold() {
        let stats = PipelineStats::with_circuit_params(10, 3, 60.0, 10, 120.0);
        let stop = AtomicCancel::new();
        assert!(!stats.record_failure(&stop, "处理失败", Circuit::Ai));
        assert!(!stats.record_failure(&stop, "处理失败", Circuit::Ai));
        assert!(stats.record_failure(&stop, "处理失败", Circuit::Ai));
        assert!(stop.is_cancelled());
        assert!(stats.ai_tripped());
    }

    #[test]
    fn no_trip_below_threshold() {
        let stats = PipelineStats::with_circuit_params(10, 5, 60.0, 10, 120.0);
        let stop = AtomicCancel::new();
        for _ in 0..4 {
            assert!(!stats.record_failure(&stop, "处理失败", Circuit::Ai));
        }
        assert!(!stop.is_cancelled());
    }

    #[test]
    fn expired_failures_dont_count() {
        let stats = PipelineStats::with_circuit_params(10, 3, 0.1, 10, 120.0);
        let stop = AtomicCancel::new();
        stats.record_failure(&stop, "处理失败", Circuit::Ai);
        stats.record_failure(&stop, "处理失败", Circuit::Ai);
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert!(!stats.record_failure(&stop, "处理失败", Circuit::Ai));
        assert!(!stop.is_cancelled());
    }

    #[test]
    fn already_tripped_returns_true() {
        let stats = PipelineStats::with_circuit_params(10, 1, 60.0, 10, 120.0);
        let stop = AtomicCancel::new();
        stats.record_failure(&stop, "处理失败", Circuit::Ai);
        assert!(stats.record_failure(&stop, "处理失败", Circuit::Ai));
    }

    // ═══ TestCircuitBreakerFrame ═══

    #[test]
    fn frame_category_independent() {
        let stats = PipelineStats::with_circuit_params(10, 2, 60.0, 2, 60.0);
        let stop = AtomicCancel::new();
        stats.record_failure(&stop, "处理失败", Circuit::Ai);
        assert!(!stats.record_failure(&stop, "处理失败", Circuit::Frame));
        assert!(stats.record_failure(&stop, "处理失败", Circuit::Frame));
        assert!(stats.frame_tripped());
    }

    // ═══ TestSoftReset ═══

    #[test]
    fn consecutive_success_clears_window() {
        let stats = PipelineStats::with_circuit_params(10, 3, 60.0, 10, 120.0);
        let stop = AtomicCancel::new();
        stats.record_failure(&stop, "处理失败", Circuit::Ai);
        stats.record_failure(&stop, "处理失败", Circuit::Ai);
        stats.record_success(Circuit::Ai);
        stats.record_success(Circuit::Ai);
        stats.record_success(Circuit::Ai);
        assert!(!stats.record_failure(&stop, "处理失败", Circuit::Ai));
        assert!(!stats.record_failure(&stop, "处理失败", Circuit::Ai));
        assert!(!stop.is_cancelled());
    }

    #[test]
    fn failure_resets_success_streak() {
        let stats = PipelineStats::with_circuit_params(10, 4, 60.0, 10, 120.0);
        let stop = AtomicCancel::new();
        stats.record_failure(&stop, "处理失败", Circuit::Ai);
        stats.record_success(Circuit::Ai);
        stats.record_success(Circuit::Ai);
        stats.record_failure(&stop, "处理失败", Circuit::Ai);
        stats.record_success(Circuit::Ai);
        stats.record_success(Circuit::Ai);
        assert!(!stats.record_failure(&stop, "处理失败", Circuit::Ai));
        assert!(stats.record_failure(&stop, "处理失败", Circuit::Ai));
    }

    // ═══ TestIncAndDone ═══

    #[test]
    fn inc_counters() {
        let stats = PipelineStats::new(5);
        stats.inc(StatKey::Ok);
        stats.inc(StatKey::Ok);
        stats.inc(StatKey::Error);
        stats.inc(StatKey::Skipped);
        assert_eq!(stats.ok(), 2);
        assert_eq!(stats.error(), 1);
        assert_eq!(stats.skipped(), 1);
    }

    #[test]
    fn inc_done_returns_progress() {
        let stats = PipelineStats::new(3);
        assert_eq!(stats.inc_done(), (1, 3));
        assert_eq!(stats.inc_done(), (2, 3));
    }

    #[test]
    fn to_summary_uses_done() {
        let stats = PipelineStats::new(3);
        stats.inc(StatKey::Ok);
        stats.inc_cancelled();
        stats.inc_done();
        let summary = stats.to_summary(12.5);
        assert_eq!(summary.ok, 1);
        assert_eq!(summary.cancelled, 1);
        assert_eq!(summary.processed_count, 1);
        assert_eq!(summary.elapsed, 12.5);
    }
}
