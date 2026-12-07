//! 管线编排：抽帧生产者、辅助阶段 worker、AI 消费者、批处理编排器（Python `batch_rename/pipeline.py` 对位）。

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, TryRecvError, TrySendError, bounded};
use log::{debug, error, info, warn};

use crate::ai::{ChatTransport, analyze_frames, is_context_error};
pub use crate::ai::{ai_seconds_per_video, max_ai_seconds_per_video, worker_slot_ids};
use crate::config::Config;
use crate::dependencies::FFmpegTools;
use crate::env::SEP_INDENT;
use crate::failed::move_to_failed;
use crate::naming::{build_new_stem, rename_video};
use crate::nfo::write_nfo;
#[cfg(test)]
use crate::similarity::AtomicCancel;
use crate::similarity::CancelFlag;
use crate::stats::{AI_FAILURE_THRESHOLD, CIRCUIT_WINDOW_SEC, Circuit, PipelineStats, StatKey};
use crate::subprocess::SubprocessRunner;
use crate::term_recall::{Mode, TagItem, TermRecall};
use crate::types::{Frame, RecordStatus, SummaryStats};
use crate::utils::{print_summary, retry_hint};
use crate::video::{VideoCtx, VideoMeta, probe_and_extract_keyframes};

// ── 队列与线程池缓冲系数 ──
const _FRAME_WORKERS: usize = 4;
const _TASK_QUEUE_FACTOR: usize = 4;
/// 集成 Tagger 待推理队列上限（超出降级为无辅助标签）
const _TAGGER_QUEUE_MAX: usize = 64;
// ── join 超时兜底 ──
const _MIN_JOIN_TIMEOUT_SEC: f64 = 120.0;
const _JOIN_SLACK_FACTOR: f64 = 1.5;

/// 帧缓存上限（任务数）：不小于消费侧在途量，防饿死。Python 对位 `_cache_limit`。
pub fn cache_limit(config: &Config) -> usize {
    (config.ai_workers.max(0) as usize * 4 + 4).max(32)
}

/// 每文件完成回调 (original_path, new_path, status, info, title, plot, tags, thumb_lookup)：status ∈ {"ok","skipped","error","frame_error"}；thumb_lookup 仅 ok 且 frame_time_tags==2。
pub type OnFileDone = Arc<
    dyn Fn(&str, &str, &str, &VideoMeta, &str, &str, &[String], Option<&HashMap<i64, Frame>>)
        + Send
        + Sync,
>;

/// NFO 目标命名函数（缓存模式防同 stem 冲突）。
pub type NfoNamer = Arc<dyn Fn(&str) -> String + Send + Sync>;

/// 计数信号量（Python `threading.Semaphore` 的 try_acquire/release 子集；获取方 100ms 轮询）。
pub struct CountingSemaphore {
    permits: Mutex<usize>,
}

impl CountingSemaphore {
    pub fn new(permits: usize) -> Self {
        Self {
            permits: Mutex::new(permits),
        }
    }

    /// Python 对位 `acquire(blocking=False)`。
    pub fn try_acquire(&self) -> bool {
        let mut p = self.permits.lock().unwrap_or_else(|e| e.into_inner());
        if *p > 0 {
            *p -= 1;
            true
        } else {
            false
        }
    }

    pub fn release(&self) {
        let mut p = self.permits.lock().unwrap_or_else(|e| e.into_inner());
        *p += 1;
    }
}

// ── 任务上下文 ────────────────────────────────────────

/// 上下文可变状态（Python `TaskContext` 的 `_stages_left`/`_delivered`/`_released`/额度标志，同一把锁收敛）。
#[derive(Default)]
struct CtxState {
    stages_left: HashSet<String>,
    delivered: bool,
    released: bool,
    /// 帧缓存额度（FrameProducer 信号量）：提交抽帧前置位，release 时归位
    cache_slot: bool,
    /// 集成 Tagger run-ahead 额度：入 tagger 队列前置位，LLM 消费后归位
    aux_slot: bool,
    /// 已投递进就绪队列（Python 对位 `queued`；close 等待条件 = delivered ∧ queued）
    queued: bool,
}

/// 单视频任务上下文：辅助阶段状态 + LLM 就绪交付；全部阶段终态时经 on_ready 交付一次且仅一次。
pub struct TaskContext {
    pub vp: String,
    pub index: usize,
    /// LLM 组 prompt 用的辅助上下文（辅助 worker 完成时回填；prefill 直接携带）
    pub extra_meta: Mutex<String>,
    pub literal_meta: Mutex<Option<String>>,
    /// A 组优先注入条目（分数序）。Python 对位 `tagger_hits`。
    pub tagger_hits: Mutex<Vec<TagItem>>,
    /// ffprobe 元数据（Python dict info = {} → VideoMeta::default()）
    pub info: Mutex<VideoMeta>,
    /// None = 抽帧失败；LLM 消费时由 worker 取走（Python release 置 None 对位）
    pub frames: Mutex<Option<Vec<Frame>>>,
    /// 缩略图缓存：int(ts + 0.5) 秒 → Frame（与提示词时间标签同一取整口径）
    pub thumb_lookup: Mutex<Option<HashMap<i64, Frame>>>,
    state: Mutex<CtxState>,
    /// 帧缓存额度归位钩子（release 触发）
    pub release_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    /// run-ahead 额度归位钩子（release 触发）
    pub aux_release: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    /// 阶段全终态 → 交付回调（_run_workers 装配；构造期预完成时不触发）
    pub on_ready: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

impl TaskContext {
    pub fn new(
        vp: impl Into<String>,
        index: usize,
        aux_stages: &[String],
        extra_meta: impl Into<String>,
        literal_meta: Option<String>,
        tagger_hits: Vec<TagItem>,
    ) -> Self {
        let mut stages_left: HashSet<String> = aux_stages.iter().cloned().collect();
        stages_left.insert("frames".to_string());
        TaskContext {
            vp: vp.into(),
            index,
            extra_meta: Mutex::new(extra_meta.into()),
            literal_meta: Mutex::new(literal_meta),
            tagger_hits: Mutex::new(tagger_hits),
            info: Mutex::new(VideoMeta::default()),
            frames: Mutex::new(None),
            thumb_lookup: Mutex::new(None),
            state: Mutex::new(CtxState {
                stages_left,
                ..Default::default()
            }),
            release_hook: Mutex::new(None),
            aux_release: Mutex::new(None),
            on_ready: Mutex::new(None),
        }
    }

    /// Python 对位 `delivered` property。
    pub fn delivered(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .delivered
    }

    /// Python 对位 `queued` 标志。
    pub fn queued(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).queued
    }

    /// 投递进就绪队列后置位（on_ready 内调用）。
    pub fn mark_queued(&self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).queued = true;
    }

    /// 阶段是否尚未终态。Python 对位 `stage_pending`。
    pub fn stage_pending(&self, key: &str) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stages_left
            .contains(key)
    }

    /// 标记阶段终态；返回 True 表示本次调用触发了交付。Python 对位 `complete_stage`。
    pub fn complete_stage(&self, key: &str) -> bool {
        let deliver = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.stages_left.remove(key);
            if st.stages_left.is_empty() && !st.delivered {
                st.delivered = true;
                true
            } else {
                false
            }
        };
        if deliver {
            let cb = self
                .on_ready
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(cb) = cb {
                cb();
            }
        }
        deliver
    }

    /// 把未终态的阶段标记终态，避免「永久等待」；stage_key 指定时只兜底该阶段，None 兜底除 frames 外全部。Python 对位 `fail_remaining`。
    pub fn fail_remaining(&self, stage_key: Option<&str>) {
        let left: Vec<String> = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match stage_key {
                Some(k) => {
                    if st.stages_left.contains(k) {
                        vec![k.to_string()]
                    } else {
                        Vec::new()
                    }
                }
                None => {
                    let mut v: Vec<String> = st
                        .stages_left
                        .iter()
                        .filter(|k| k.as_str() != "frames")
                        .cloned()
                        .collect();
                    // Python 对位 `for k in sorted(left)`
                    v.sort();
                    v
                }
            }
        };
        for k in left {
            self.complete_stage(&k);
        }
    }

    /// LLM 消费完毕/取消后释放帧缓存与辅助额度（幂等，线程安全）；Python 对位 `release`。
    pub fn release(&self) {
        let (owned, aux) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.released {
                return;
            }
            st.released = true;
            let owned = st.cache_slot;
            st.cache_slot = false;
            let aux = st.aux_slot;
            st.aux_slot = false;
            (owned, aux)
        };
        *self.frames.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.thumb_lookup.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if owned {
            let hook = self
                .release_hook
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(f) = hook {
                // Python 对位 try/except Exception: pass
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f()));
            }
        }
        if aux {
            let hook = self
                .aux_release
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(f) = hook {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f()));
            }
        }
    }

    /// 取走帧数据（LLM 消费用；Python 先读后 release 置 None，此处等价取走）。
    pub fn take_frames(&self) -> Option<Vec<Frame>> {
        self.frames.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

// ── 辅助阶段 worker 协议 ──────────────────────────────

/// 辅助 worker 的管线视图（引擎 crate 不依赖 app crate，经视图对象解耦）。
pub struct AuxPipelineView {
    /// 全部任务上下文（index 即创建序）
    pub contexts: Arc<Vec<Arc<TaskContext>>>,
    /// tagger 队列接收端（None = 无 tagger 阶段）
    pub tagger_queue: Option<Receiver<Arc<TaskContext>>>,
    /// 抽帧生产者收尾信号（aux worker 据此判断抽帧收尾）
    pub producer_done: Arc<AtomicBool>,
    pub stop: Arc<dyn CancelFlag>,
}

/// 辅助阶段 worker 协议（Python 对位 rename_aux worker 的 `run(pipeline)`）；panic 由管线兜底其所辖阶段。
pub trait AuxWorker: Send + Sync {
    fn stage_key(&self) -> &'static str;
    fn run(&self, pipe: &AuxPipelineView);
}

// ── 抽帧生产者 ────────────────────────────────────────

/// 抽帧生产者：并发抽帧，结果写入任务上下文；帧缓存信号量限制「已抽帧未交付」任务数。
pub struct FrameProducer {
    contexts: Arc<Vec<Arc<TaskContext>>>,
    config: Config,
    stop: Arc<dyn CancelFlag>,
    ai_secs: f64,
    tools: Arc<FFmpegTools>,
    runner: Arc<dyn SubprocessRunner>,
    cache_sem: Arc<CountingSemaphore>,
}

impl FrameProducer {
    pub fn new(
        contexts: Arc<Vec<Arc<TaskContext>>>,
        config: Config,
        stop: Arc<dyn CancelFlag>,
        ai_secs: Option<f64>,
        tools: Arc<FFmpegTools>,
        runner: Arc<dyn SubprocessRunner>,
    ) -> Self {
        let ai_secs = ai_secs.unwrap_or_else(|| max_ai_seconds_per_video(&config));
        let cache_sem = Arc::new(CountingSemaphore::new(cache_limit(&config)));
        Self {
            contexts,
            config,
            stop,
            ai_secs,
            tools,
            runner,
            cache_sem,
        }
    }

    /// 缓存额度句柄（管线装配 release_hook 用）。
    pub fn cache_sem(&self) -> Arc<CountingSemaphore> {
        self.cache_sem.clone()
    }

    /// 获取缓存额度；停止或额度等待超限返回 false。Python 对位 `_submit_frame_task` 的 acquire 轮询。
    fn acquire_cache_slot(&self, ctx: &TaskContext) -> bool {
        let deadline = Instant::now() + Duration::from_secs_f64(self.ai_secs);
        loop {
            if self.stop.is_cancelled() {
                return false;
            }
            if self.cache_sem.try_acquire() {
                // 额度获取成功才置位 ctx.cache_slot，release 才归位（未提交不占额度）
                ctx.state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .cache_slot = true;
                return true;
            }
            if Instant::now() > deadline {
                error!("帧缓存额度等待超过 {:.0} 秒，强制停止管线。", self.ai_secs);
                self.stop.cancel();
                return false;
            }
            // Python 对位 stop_event.wait(0.1)
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// 抽帧 worker 主体：抽帧 → 写入上下文 → frames 阶段终态；Python 对位 `_extract_ctx`。
    fn extract_ctx(&self, ctx: &Arc<TaskContext>, vctx: &VideoCtx) {
        let r = probe_and_extract_keyframes(&ctx.vp, &self.config, self.stop.as_ref(), None, vctx);
        match r {
            Ok((info, frames)) => {
                // Python 对位 `ctx.info = info or {}`
                *ctx.info.lock().unwrap_or_else(|e| e.into_inner()) = info;
                if !frames.is_empty() && !self.stop.is_cancelled() {
                    // Python 对位 `ctx.thumb_lookup = {int(f.ts + 0.5): f for f in frames}`
                    let thumb_lookup = if self.config.frame_time_tags == 2 {
                        Some(
                            frames
                                .iter()
                                .map(|f| ((f.ts + 0.5) as i64, f.clone()))
                                .collect::<HashMap<i64, Frame>>(),
                        )
                    } else {
                        None
                    };
                    *ctx.thumb_lookup.lock().unwrap_or_else(|e| e.into_inner()) = thumb_lookup;
                    *ctx.frames.lock().unwrap_or_else(|e| e.into_inner()) = Some(frames);
                }
            }
            Err(e) => {
                error!("抽帧线程异常: {e}");
            }
        }
        // 抽帧失败也是 frames 阶段终态（交付后由 LLM 侧 frame_error 处理）
        ctx.complete_stage("frames");
    }

    /// 单个抽帧任务完成：需标签推理的送 tagger 队列，其余就地终态；Python 对位 `_collect`。
    fn collect(
        &self,
        ctx: &Arc<TaskContext>,
        tagger_queue: Option<&Sender<Arc<TaskContext>>>,
        aux_sem: Option<&Arc<CountingSemaphore>>,
    ) {
        if self.stop.is_cancelled() {
            return;
        }
        let has_frames = ctx
            .frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|f| !f.is_empty());
        if let Some(q) = tagger_queue
            && has_frames
            && ctx.stage_pending("tagger")
        {
            if let Some(sem) = aux_sem
                && !self.acquire_aux_slot(ctx, sem)
            {
                return;
            }
            // Python 对位 put_nowait：队列满 → 降级为无辅助标签
            match q.try_send(ctx.clone()) {
                Ok(()) => return,
                Err(TrySendError::Full(_)) => {
                    debug!(
                        "Tagger 队列已满，跳过 {} 的标签推理",
                        Path::new(&ctx.vp)
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_else(|| ctx.vp.clone())
                    );
                }
                Err(TrySendError::Disconnected(_)) => {}
            }
        }
        ctx.complete_stage("tagger");
    }

    /// run-ahead 额度：集成 Tagger 只领先 LLM 消费有限个，消费后归还；Python 对位 `_acquire_aux_slot`。
    fn acquire_aux_slot(&self, ctx: &TaskContext, sem: &Arc<CountingSemaphore>) -> bool {
        let deadline = Instant::now() + Duration::from_secs_f64(self.ai_secs);
        loop {
            if self.stop.is_cancelled() {
                return false;
            }
            if sem.try_acquire() {
                ctx.state.lock().unwrap_or_else(|e| e.into_inner()).aux_slot = true;
                return true;
            }
            if Instant::now() > deadline {
                error!(
                    "辅助限速额度等待超过 {:.0} 秒，强制停止管线。",
                    self.ai_secs
                );
                self.stop.cancel();
                return false;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    pub fn run(
        &self,
        tagger_queue: Option<Sender<Arc<TaskContext>>>,
        aux_sem: Option<Arc<CountingSemaphore>>,
    ) {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.run_inner(tagger_queue, aux_sem)
        }));
        if let Err(e) = result {
            error!(
                "生产者线程发生致命异常: {}",
                e.downcast_ref::<String>()
                    .cloned()
                    .unwrap_or_else(|| "panic".into())
            );
        }
        // finally：停止/异常路径兜底——frames 阶段未终态的上下文标记终态
        for ctx in &*self.contexts {
            ctx.complete_stage("frames");
        }
    }

    fn run_inner(
        &self,
        tagger_queue: Option<Sender<Arc<TaskContext>>>,
        aux_sem: Option<Arc<CountingSemaphore>>,
    ) {
        let n = self.contexts.len();
        let frame_workers = _FRAME_WORKERS.min(n);
        if frame_workers == 0 {
            return;
        }
        // worker-pull 模型对位 ThreadPoolExecutor(max_workers=frame_workers)；collect 在 worker 内就地执行，时序语义一致
        let work: Mutex<std::vec::IntoIter<Arc<TaskContext>>> =
            Mutex::new(self.contexts.as_ref().clone().into_iter());
        std::thread::scope(|s| {
            for _ in 0..frame_workers {
                let producer = &*self;
                let work = &work;
                let tqueue = tagger_queue.as_ref();
                let asem = aux_sem.as_ref();
                s.spawn(move || {
                    let vctx = VideoCtx {
                        tools: &producer.tools,
                        runner: producer.runner.as_ref(),
                    };
                    loop {
                        if producer.stop.is_cancelled() {
                            return;
                        }
                        let ctx = {
                            let mut w = work.lock().unwrap_or_else(|e| e.into_inner());
                            w.next()
                        };
                        let Some(ctx) = ctx else { return };
                        // Python f.cancel() 只取消未开始任务：取到任务后照跑，抽帧内部轮询 stop 自行退出
                        if !producer.acquire_cache_slot(&ctx) {
                            return;
                        }
                        producer.extract_ctx(&ctx, &vctx);
                        producer.collect(&ctx, tqueue, asem);
                    }
                });
            }
        });
    }
}

/// 任务队列条目（Python 对位 `Optional[TaskContext]` + None 哨兵）。
#[derive(Clone)]
pub enum Task {
    Ready(Arc<TaskContext>),
    /// 收尾哨兵：ai_workers 个，消费者收到即退出
    Sentinel,
}

// ── AI 任务处理器 ─────────────────────────────────────

/// llama 启动回调签名（runner 侧传入，门内首次调用时执行）。
pub type LlamaEnsureFn = Arc<dyn Fn(&dyn CancelFlag) -> bool + Send + Sync>;

/// 一次性缓存的就绪门：首次 check() 执行 ensure（阻塞至 llama 就绪/失败/取消），结果缓存。Python 对位 `ready_gate`。
#[derive(Clone)]
pub struct ReadyGate {
    ensure: LlamaEnsureFn,
    stop: Arc<dyn CancelFlag>,
    state: Arc<Mutex<(bool, bool)>>,
}

impl ReadyGate {
    pub fn new(ensure: LlamaEnsureFn, stop: Arc<dyn CancelFlag>) -> Self {
        Self {
            ensure,
            stop,
            state: Arc::new(Mutex::new((false, false))),
        }
    }

    /// Python 对位 `gate()`：首个调用者执行 ensure，其余线程等锁后读缓存。
    pub fn check(&self) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.0 {
            return st.1;
        }
        let ok = (self.ensure)(self.stop.as_ref());
        *st = (true, ok);
        ok
    }
}

/// AI 任务消费者：出队 → 调 AI → 重命名 → 更新统计。
pub struct AIWorker {
    pub client: Arc<dyn ChatTransport>,
    pub config: Config,
    pub stats: Arc<PipelineStats>,
    pub task_queue: Receiver<Task>,
    /// drain 时放回哨兵用（Python 对位 put_nowait(None)）
    task_tx: Sender<Task>,
    pub stop: Arc<dyn CancelFlag>,
    pub on_file_done: Option<OnFileDone>,
    /// 可选 NFO 目标命名函数（缓存模式防同 stem 冲突）
    pub nfo_namer: Option<NfoNamer>,
    /// llama 集成时 worker i → slot i，两轮同槽命中缓存
    pub slot_id: Option<i64>,
    /// on/enhanced/off 都下发给 analyze_frames（off 档也注入置顶条目）；
    /// 两轮耗时估算只看 enhanced+向量可用
    pub term_recall: Option<Arc<TermRecall>>,
    /// 增强档且向量可用（两轮）
    pub two_round: bool,
    /// llama 就绪门（None = 不检查）
    pub llama_gate: Option<ReadyGate>,
}

impl AIWorker {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        client: Arc<dyn ChatTransport>,
        config: Config,
        stats: Arc<PipelineStats>,
        task_queue: Receiver<Task>,
        task_tx: Sender<Task>,
        stop: Arc<dyn CancelFlag>,
        on_file_done: Option<OnFileDone>,
        nfo_namer: Option<NfoNamer>,
        slot_id: Option<i64>,
        term_recall: Option<Arc<TermRecall>>,
        llama_gate: Option<ReadyGate>,
    ) -> Self {
        // Python 对位：off 档也下发（仅注入 tagger 置顶条目）
        let two_round = term_recall.as_ref().is_some_and(|tr| tr.has_dense());
        Self {
            client,
            config,
            stats,
            task_queue,
            task_tx,
            stop,
            on_file_done,
            nfo_namer,
            slot_id,
            term_recall,
            two_round,
            llama_gate,
        }
    }

    fn move_failed_hint() -> &'static str {
        "，稍后将移至 _failed"
    }

    /// Python 签名（_emit_file_done 的对位契约），不改形
    #[allow(clippy::too_many_arguments)]
    fn emit_file_done(
        &self,
        vp: &str,
        new_path: &str,
        status: &str,
        info: &VideoMeta,
        title: &str,
        plot: &str,
        tags: &[String],
        thumb_lookup: Option<&HashMap<i64, Frame>>,
    ) {
        // 安全触发 on_file_done 回调，异常不影响管线（Python 对位 try/except → logger.debug）
        if let Some(cb) = &self.on_file_done {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                cb(vp, new_path, status, info, title, plot, tags, thumb_lookup);
            }));
            if let Err(e) = r {
                debug!(
                    "on_file_done 回调异常: {}",
                    e.downcast_ref::<String>()
                        .cloned()
                        .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string()))
                        .unwrap_or_else(|| "unknown panic".to_string())
                );
            }
        }
    }

    fn path_name(p: &str) -> String {
        Path::new(p)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| p.to_string())
    }

    /// Python 签名（_handle_success 的对位契约），不改形
    #[allow(clippy::too_many_arguments)]
    fn handle_success(
        &self,
        vp: &str,
        info: &mut VideoMeta,
        title: &str,
        plot: &str,
        tags: &[String],
        retries: i64,
        recalled: i64,
        recalled_keywords: &[String],
        thumb_lookup: Option<&HashMap<i64, Frame>>,
    ) -> String {
        let name = Self::path_name(vp);
        // Python 对位 build_new_stem(vp, info, ...)：ffprobe creation_time 参与日期提取
        let info_val = serde_json::to_value(&*info).unwrap_or_default();
        let final_stem = build_new_stem(vp, &info_val, title, &self.config);
        // 同一 VideoMeta 只序列化一次（NFO 入参复用同一份 Value）
        let (new_path, status) = rename_video(vp, &final_stem, None);

        if status == "ok" || status == "skipped" {
            // 缓存模式：唯一命名防同 stem 覆盖
            let nfo_name = self.nfo_namer.as_ref().map(|f| f(vp));
            write_nfo(
                &new_path,
                title,
                plot,
                tags,
                &info_val,
                &name,
                self.config.nfo_target_dir.as_deref(),
                nfo_name.as_deref(),
                status,
            );
        }

        let key = match status {
            "ok" => StatKey::Ok,
            "skipped" => StatKey::Skipped,
            _ => StatKey::Error,
        };
        self.stats.inc(key);
        if status == "error" {
            self.stats.add_error_file(vp);
        }
        self.stats.add_result(
            match status {
                "ok" => RecordStatus::Ok,
                "skipped" => RecordStatus::Skipped,
                _ => RecordStatus::Error,
            },
            name.clone(),
            Self::path_name(&new_path),
        );
        self.stats.record_success(Circuit::Ai);

        // 每文件完成回调（GUI 用于写 history / 精确归类 / 缩略图缓存刷新）
        self.emit_file_done(vp, &new_path, status, info, title, plot, tags, thumb_lookup);

        if status == "ok" {
            // 增强模式（recalled ≥ 0）追加召回数：词面+向量去重后的候选关键词数
            let rag_suffix = rag_suffix(recalled);
            if !recalled_keywords.is_empty() {
                debug!("{name} 召回关键词: {}", recalled_keywords.join("、"));
            }
            format!(
                "{name} -> {}{rag_suffix}{}",
                Self::path_name(&new_path),
                retry_hint(retries, true)
            )
        } else if status == "skipped" {
            format!("{name}（文件名未变化）")
        } else {
            format!("{name} — 重命名失败{}", Self::move_failed_hint())
        }
    }

    fn handle_failure(&self, vp: &str, retries: i64, err_msg: &str, error_kind: &str) -> String {
        let name = Self::path_name(vp);
        let ctx_error = is_context_error(err_msg);
        if ctx_error {
            self.stats.show_context_warning(&self.config);
        }
        self.stats.inc(StatKey::Error);
        self.stats.add_error_file(vp);
        // Python 对位 err_msg[:80]（字符数截断）
        let short: String = err_msg.chars().take(80).collect();
        self.stats.add_result_with_message(
            RecordStatus::Error,
            name.clone(),
            name.clone(),
            format!("AI 分析失败: {short}"),
        );
        let tripped = self
            .stats
            .record_failure(self.stop.as_ref(), "处理失败", Circuit::Ai);
        if tripped {
            if ctx_error {
                error!("原因: 模型上下文不足或配置错误。");
            } else {
                error!("原因: AI 服务可能已崩溃或无响应。");
            }
        }
        // 失败回调：status="error"，new_path=原路径，info/title/plot/tags 为空
        self.emit_file_done(vp, vp, "error", &VideoMeta::default(), "", "", &[], None);
        let mut msg = format!(
            "{name} — AI失败{}{}",
            retry_hint(retries, false),
            Self::move_failed_hint()
        );
        // 格式类错误（JSON 解析失败 / 空内容）给用户提示
        if error_kind == "format" || error_kind == "empty" {
            msg += &format!("（提示：{err_msg}）");
        }
        msg
    }

    fn handle_frame_error(&self, vp: &str) -> String {
        let name = Self::path_name(vp);
        self.stats.inc(StatKey::Error);
        self.stats.add_error_file(vp);
        self.stats.add_result_with_message(
            RecordStatus::Error,
            name.clone(),
            name.clone(),
            "抽帧失败".to_string(),
        );
        self.stats
            .record_failure(self.stop.as_ref(), "抽帧失败", Circuit::Frame);
        // 抽帧失败回调：status="frame_error"
        self.emit_file_done(
            vp,
            vp,
            "frame_error",
            &VideoMeta::default(),
            "",
            "",
            &[],
            None,
        );
        format!("{name} — 抽帧失败{}", Self::move_failed_hint())
    }

    fn handle_unexpected_error(&self, vp: &str, e: &str) -> String {
        let name = Self::path_name(vp);
        self.stats.inc(StatKey::Error);
        self.stats.add_error_file(vp);
        self.stats.add_result_with_message(
            RecordStatus::Error,
            name.clone(),
            name.clone(),
            e.to_string(),
        );
        self.stats
            .record_failure(self.stop.as_ref(), "处理异常", Circuit::Ai);
        self.emit_file_done(vp, vp, "error", &VideoMeta::default(), "", "", &[], None);
        format!("{name} — {e}{}", Self::move_failed_hint())
    }

    fn process_task(&self, ctx: Arc<TaskContext>) {
        // 停止时已出队的任务不处理，计入 cancelled（保证计数可核对）
        if self.stop.is_cancelled() {
            self.stats.inc_cancelled();
            ctx.release();
            return;
        }

        // Python 对位 try/finally：finally 中 ctx.release()，inc_done 在其后
        let frames = ctx.take_frames();
        let display_msg = if frames.is_none() {
            // 抽帧失败分发
            self.handle_frame_error(&ctx.vp)
        } else {
            self.stats.record_success(Circuit::Frame);
            let frames = frames.unwrap_or_default();
            // AI 调用 → 成功/失败分发（Python 对位 try/except 包裹）
            let extra_meta = ctx
                .extra_meta
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let literal_meta = ctx
                .literal_meta
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let mut info = ctx.info.lock().unwrap_or_else(|e| e.into_inner()).clone();
            // take 而非 clone：整表 base64 帧体积大；release() 置 None 即无副作用
            let thumb_lookup = ctx
                .thumb_lookup
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            // Python 对位：success/failure 与 analyze_frames 同处一个 try/except，异常只记该文件失败
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let result = analyze_frames(
                    self.client.clone(),
                    &self.config.model,
                    &frames,
                    &self.config,
                    self.stop.as_ref(),
                    &ctx.vp,
                    info.duration,
                    &info.container_title,
                    &extra_meta,
                    // Python 对位 literal_meta=ctx.literal_meta（None 时不参与字面查询）
                    literal_meta.as_deref(),
                    // Python 对位 tagger_hits=ctx.tagger_hits
                    &ctx.tagger_hits.lock().unwrap_or_else(|e| e.into_inner()),
                    self.slot_id,
                    self.term_recall.as_deref(),
                );
                if !result.title.is_empty() {
                    if !result.thumb_time.is_empty() {
                        info.thumb_time = result.thumb_time.clone();
                        // Python 对位 ctx.info["thumb_time"] = result.thumb_time
                        *ctx.info.lock().unwrap_or_else(|e| e.into_inner()) = info.clone();
                    }
                    self.handle_success(
                        &ctx.vp,
                        &mut info,
                        &result.title,
                        &result.plot,
                        &result.tags,
                        result.retries,
                        result.recalled,
                        &result.recalled_keywords,
                        thumb_lookup.as_ref(),
                    )
                } else {
                    self.handle_failure(
                        &ctx.vp,
                        result.retries,
                        &result.err_msg,
                        result.error_kind.as_str(),
                    )
                }
            }));
            match outcome {
                Ok(msg) => msg,
                Err(e) => self.handle_unexpected_error(
                    &ctx.vp,
                    &e.downcast_ref::<String>()
                        .cloned()
                        .unwrap_or_else(|| "panic".into()),
                ),
            }
        };
        ctx.release();
        let (current, total) = self.stats.inc_done();
        if !display_msg.is_empty() {
            info!("{SEP_INDENT}[{current}/{total}] {display_msg}");
        }
    }

    pub fn run(&self) {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run_inner()));
        if let Err(e) = result {
            error!(
                "消费者线程异常退出: {}",
                e.downcast_ref::<String>()
                    .cloned()
                    .unwrap_or_else(|| "panic".into())
            );
            self.stop.cancel();
        }
        // 提前停止后排空队列：未处理计入 cancelled 并释放；哨兵放回保住其它 worker 退出信号
        loop {
            match self.task_queue.try_recv() {
                Ok(Task::Sentinel) => {
                    let _ = self.task_tx.try_send(Task::Sentinel);
                    break;
                }
                Ok(Task::Ready(ctx)) => {
                    self.stats.inc_cancelled();
                    ctx.release();
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => break,
            }
        }
    }

    fn run_inner(&self) {
        while !self.stop.is_cancelled() {
            match self.task_queue.recv_timeout(Duration::from_millis(500)) {
                Ok(Task::Sentinel) => break,
                Ok(Task::Ready(ctx)) => {
                    // Python 对位 llama_gate：首个任务前确认就绪，失败记 fatal_error 并停止
                    if let Some(gate) = &self.llama_gate
                        && !gate.check()
                    {
                        let msg = "AI 服务未能就绪，已停止（本地推理服务启动失败或被停止）";
                        error!("{msg}");
                        self.stats.set_fatal_error_if_none(msg);
                        self.stats.inc_cancelled();
                        ctx.release();
                        self.stop.cancel();
                        break;
                    }
                    self.process_task(ctx);
                }
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => continue,
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
            }
        }
    }
}

/// 完成日志的召回后缀。Python 对位 `_rag_suffix(recalled)`。
pub fn rag_suffix(recalled: i64) -> String {
    if recalled < 0 {
        return String::new();
    }
    format!("（召回{recalled}个关键词）")
}

// ── 管线编排 ──────────────────────────────────────────

/// prefill：视频路径 → 复用已有结果的上下文（extra_meta/literal_meta）。
#[derive(Debug, Clone, Default)]
pub struct Prefill {
    pub extra_meta: String,
    pub literal_meta: Option<String>,
    /// A 组优先注入条目（分数序）。Python 对位 prefill `tagger_hits`。
    pub tagger_hits: Vec<TagItem>,
}

/// 批量重命名管线编排器：组装各组件并执行；prefill 为视频路径 → 复用已有结果的上下文。
pub struct BatchPipeline {
    pub config: Config,
    pub client: Arc<dyn ChatTransport>,
    pub stop: Arc<dyn CancelFlag>,
    pub on_file_done: Option<OnFileDone>,
    pub nfo_namer: Option<NfoNamer>,
    pub term_recall: Option<Arc<TermRecall>>,
    /// 辅助阶段（tagger/asr）
    pub aux_stages: HashSet<String>,
    /// 辅助 worker（与 aux_stages 对应）
    pub aux_workers: Vec<Arc<dyn AuxWorker>>,
    /// ffmpeg/ffprobe 工具（Python 经全局 ffmpeg_tools 惰性定位）
    pub tools: Arc<FFmpegTools>,
    pub runner: Arc<dyn SubprocessRunner>,
    /// 抽帧生产者收尾信号（aux worker 据此判断抽帧收尾）
    pub producer_done: Arc<AtomicBool>,
    /// 暴露 stats 给外部（GUI 完成后读取真实计数）
    pub stats: Option<Arc<PipelineStats>>,
    /// 完成后的汇总报告（Python 侧 print_summary 直接打印）
    pub summary: Option<SummaryStats>,
    /// 收集到的视频（构造期建立，Python 对位 `self._videos`）
    pub videos: Vec<String>,
    /// 任务上下文（构造期建立，调用方可在 run() 前对
    /// 「已有结果跳过推理」的上下文预完成对应辅助阶段）
    pub contexts: Vec<Arc<TaskContext>>,
    /// llama 就绪门（None = 不检查）
    pub llama_gate: Option<ReadyGate>,
}

impl BatchPipeline {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        paths: Vec<String>,
        config: Config,
        client: Arc<dyn ChatTransport>,
        stop: Arc<dyn CancelFlag>,
        on_file_done: Option<OnFileDone>,
        nfo_namer: Option<NfoNamer>,
        term_recall: Option<Arc<TermRecall>>,
        aux_stages: HashSet<String>,
        aux_workers: Vec<Arc<dyn AuxWorker>>,
        prefill: HashMap<String, Prefill>,
        tools: Arc<FFmpegTools>,
        runner: Arc<dyn SubprocessRunner>,
        llama_gate: Option<ReadyGate>,
    ) -> Self {
        // 收集视频并在构造期建立任务上下文
        let videos = crate::collector::VideoCollector::collect(&paths);
        let aux_list: Vec<String> = aux_stages.iter().cloned().collect();
        let contexts = videos
            .iter()
            .enumerate()
            .map(|(i, vp)| {
                let pf = prefill.get(vp);
                Arc::new(TaskContext::new(
                    vp.clone(),
                    i,
                    &aux_list,
                    pf.map(|p| p.extra_meta.clone()).unwrap_or_default(),
                    pf.and_then(|p| p.literal_meta.clone()),
                    pf.map(|p| p.tagger_hits.clone()).unwrap_or_default(),
                ))
            })
            .collect();
        Self {
            config,
            client,
            stop,
            on_file_done,
            nfo_namer,
            term_recall,
            aux_stages,
            aux_workers,
            tools,
            runner,
            producer_done: Arc::new(AtomicBool::new(false)),
            stats: None,
            summary: None,
            videos,
            contexts,
            llama_gate,
        }
    }

    pub fn run(&mut self) {
        // 入口防御：ai_workers=0 等非法配置会假死
        let mut config = self.config.clone();
        config.validate();
        self.config = config;
        let videos = self.videos.clone();
        let stats = self.discover_and_filter(videos.clone());
        // Python 对位：无视频 → stats 保持 None 并直接 return（无汇总、无 failed 移动）
        if stats.total() == 0 {
            self.stats = None;
            return;
        }
        self.stats = Some(stats.clone());
        // Python 对位 try/finally：正常/异常结束都必须收尾，异常在收尾后继续向上传播
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.run_workers(&stats, &videos)
        }));
        // Python：start_time 在线程启动后采集；中途异常为 crash 路径，此处取 0.0 兜底
        let start_time = r.unwrap_or_else(|e| {
            let elapsed = 0.0f64;
            self.cleanup(&stats, elapsed);
            std::panic::resume_unwind(e);
        });
        let elapsed = start_time.elapsed().as_secs_f64();
        self.cleanup(&stats, elapsed);
    }

    /// 发现与统计初始化（Python `_discover_and_filter`；视频列表由调用方收集后传入）。
    pub fn discover_and_filter(&self, videos: Vec<String>) -> Arc<PipelineStats> {
        let n = videos.len();
        let stats = Arc::new(PipelineStats::new(n));
        if n == 0 {
            info!("\n{SEP_INDENT}未找到待重命名的视频文件");
            return stats;
        }

        // 熔断阈值：下限防偶发失败误熔断，上限防大并发迟迟不熔断
        let threshold = 3i64.max((self.config.ai_workers + 1).min(AI_FAILURE_THRESHOLD as i64));
        stats.set_ai_failure_threshold(threshold as usize);

        // 失败窗口 = 连续失败所需轮数 × 每轮耗时，下限取熔断器基础窗口
        let workers = self.config.ai_workers.max(1);
        let cycles_needed = (threshold + workers - 1) / workers;
        let per_failure = max_ai_seconds_per_video(&self.config);
        stats.set_ai_window_sec(CIRCUIT_WINDOW_SEC.max(cycles_needed as f64 * per_failure));

        info!("{SEP_INDENT}正在自动重命名：{n}个视频");
        info!("{SEP_INDENT}正在提取关键帧发送AI分析，请耐心等待\n");
        stats
    }

    /// 返回 start_time（Python 对位：线程全部 start 之后采集，供汇总 elapsed 使用）。
    fn run_workers(&mut self, stats: &Arc<PipelineStats>, videos: &[String]) -> Instant {
        let videos_len = videos.len();
        let ai_max_per_video = ai_seconds_per_video(&self.config, self.two_round());
        let (ready_tx, ready_rx) =
            bounded::<Task>((self.config.ai_workers.max(1) as usize) * _TASK_QUEUE_FACTOR);
        // Tagger 待推理队列（tagger 阶段才建；发送端归生产者，接收端归 worker）
        let has_tagger = self.aux_stages.contains("tagger");
        let (tq_tx, tq_rx) = bounded::<Arc<TaskContext>>(_TAGGER_QUEUE_MAX);
        let tagger_queue = if has_tagger { Some(tq_tx) } else { None };
        // 辅助限速：2×LLM 有效并发（slots > 0 时有效并发 = min(ai_workers, slots)）
        let slots = self.config.llama_slots.max(0);
        let conc = if slots > 0 {
            (self.config.ai_workers.max(0) as usize).min(slots as usize)
        } else {
            self.config.ai_workers.max(0) as usize
        };
        let aux_sem = if has_tagger {
            Some(Arc::new(CountingSemaphore::new((conc * 2).max(2))))
        } else {
            None
        };
        let producer_done = self.producer_done.clone();
        producer_done.store(false, Ordering::SeqCst);

        let contexts: Arc<Vec<Arc<TaskContext>>> = Arc::new(self.contexts.clone());
        let producer = FrameProducer::new(
            contexts.clone(),
            self.config.clone(),
            self.stop.clone(),
            Some(ai_max_per_video),
            self.tools.clone(),
            self.runner.clone(),
        );

        // ── 钩子装配（Python：ctx.on_ready / release_hook / aux_release）──
        for ctx in &*contexts {
            // on_ready：阶段全终态 → 进入 LLM 就绪队列；停止/超限直接计取消
            let ready_tx2 = ready_tx.clone();
            let stats2 = stats.clone();
            let stop2 = self.stop.clone();
            let config2 = self.config.clone();
            let ctx2 = ctx.clone();
            *ctx.on_ready.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(move || {
                let ctx = ctx2.clone();
                let deadline =
                    Instant::now() + Duration::from_secs_f64(max_ai_seconds_per_video(&config2));
                while !stop2.is_cancelled() {
                    match ready_tx2
                        .send_timeout(Task::Ready(ctx.clone()), Duration::from_millis(500))
                    {
                        Ok(()) => {
                            ctx.mark_queued();
                            return;
                        }
                        Err(crossbeam_channel::SendTimeoutError::Timeout(_)) => {
                            if Instant::now() > deadline {
                                error!("LLM 就绪队列阻塞超时，强制停止管线。");
                                stop2.cancel();
                                break;
                            }
                        }
                        Err(crossbeam_channel::SendTimeoutError::Disconnected(_)) => break,
                    }
                }
                if stop2.is_cancelled() {
                    stats2.inc_cancelled();
                    ctx.release();
                }
            }));
            // release_hook：帧缓存额度归位（TaskContext.release 触发）
            let sem = producer.cache_sem();
            *ctx.release_hook.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(Arc::new(move || sem.release()));
            // aux_release：run-ahead 额度归位
            if let Some(sem) = &aux_sem {
                let sem = sem.clone();
                *ctx.aux_release.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(Arc::new(move || sem.release()));
            }
            if ctx.delivered() {
                ctx.mark_queued();
            }
        }

        // ── 辅助 worker 线程（Python daemon=True；崩溃兜底其所辖阶段）──
        let mut aux_threads = Vec::new();
        for (wi, worker) in self.aux_workers.iter().enumerate() {
            let view = AuxPipelineView {
                contexts: contexts.clone(),
                tagger_queue: if has_tagger {
                    Some(tq_rx.clone())
                } else {
                    None
                },
                producer_done: producer_done.clone(),
                stop: self.stop.clone(),
            };
            let worker = worker.clone();
            let stage_key = worker.stage_key();
            let name = format!("aux-{stage_key}-{wi}");
            let t = std::thread::Builder::new()
                .name(name)
                .spawn(move || {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        worker.run(&view);
                    }));
                    if let Err(e) = r {
                        // worker 崩溃立即兜底其阶段，避免管线挂到 join 超时
                        error!(
                            "辅助阶段 {stage_key} 异常退出: {}",
                            e.downcast_ref::<String>()
                                .cloned()
                                .unwrap_or_else(|| "panic".into())
                        );
                        for ctx in &*view.contexts {
                            ctx.fail_remaining(Some(stage_key));
                        }
                    }
                })
                .expect("spawn aux worker");
            aux_threads.push(t);
        }

        // ── 抽帧生产者线程 ──
        let producer_thread = {
            let producer_done = producer_done.clone();
            let tq = tagger_queue.clone();
            let sem = aux_sem.clone();
            std::thread::Builder::new()
                .name("producer".into())
                .spawn(move || {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        producer.run(tq, sem);
                    }));
                    if r.is_err() {
                        error!("生产者线程发生致命异常");
                    }
                    producer_done.store(true, Ordering::SeqCst); // aux worker 据此判断抽帧收尾
                })
                .expect("spawn producer")
        };

        // ── 队列收尾线程：全部上下文交付（或停止）后投递哨兵 ──
        let closer_thread = {
            let contexts = contexts.clone();
            let stop = self.stop.clone();
            let ready_tx = ready_tx.clone();
            let ai_workers = self.config.ai_workers.max(1) as usize;
            std::thread::Builder::new()
                .name("queue-closer".into())
                .spawn(move || {
                    loop {
                        if stop.is_cancelled() {
                            break;
                        }
                        if contexts.iter().all(|c| c.delivered() && c.queued()) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(200));
                    }
                    for _ in 0..ai_workers {
                        while !stop.is_cancelled() {
                            match ready_tx.send_timeout(Task::Sentinel, Duration::from_secs(1)) {
                                Ok(()) => break,
                                Err(crossbeam_channel::SendTimeoutError::Timeout(_)) => continue,
                                Err(crossbeam_channel::SendTimeoutError::Disconnected(_)) => break,
                            }
                        }
                        if stop.is_cancelled() {
                            break;
                        }
                    }
                })
                .expect("spawn queue-closer")
        };

        // ── AI 消费者线程 ──
        let slot_ids = worker_slot_ids(self.config.ai_workers, slots);
        if slots > 0 && slots < self.config.ai_workers {
            warn!(
                "[RAG] 槽位数({slots})少于 AI 并发({})，同槽视频将交替覆盖缓存，两轮同槽收益下降",
                self.config.ai_workers
            );
        }
        let mut worker_threads = Vec::new();
        for i in 0..self.config.ai_workers as usize {
            let client = self.client.clone();
            let stats_w = stats.clone();
            let rx = ready_rx.clone();
            let tx = ready_tx.clone();
            let stop = self.stop.clone();
            let on_file_done = self.on_file_done.clone();
            let nfo_namer = self.nfo_namer.clone();
            let slot_id = slot_ids.get(i).copied().flatten();
            let term_recall = self.term_recall.clone();
            let llama_gate = self.llama_gate.clone();
            let config = self.config.clone();
            let t = std::thread::Builder::new()
                .name(format!("ai-{i}"))
                .spawn(move || {
                    let worker = AIWorker::new(
                        client,
                        config,
                        stats_w,
                        rx,
                        tx,
                        stop,
                        on_file_done,
                        nfo_namer,
                        slot_id,
                        term_recall,
                        llama_gate,
                    );
                    worker.run();
                })
                .expect("spawn ai worker");
            worker_threads.push(t);
        }
        // Python 对位：线程全部 start 之后才采集 start_time
        let start_time = Instant::now();
        // 发送端 keepalive：本线程留一份保险，全部 drop 前队列语义与 Python 一致
        let _tx_keepalive = ready_tx;
        let _tq_keepalive = tagger_queue;

        let per_thread_timeout = _MIN_JOIN_TIMEOUT_SEC.max(
            (videos_len as f64 / self.config.ai_workers.max(1) as f64)
                * ai_max_per_video
                * _JOIN_SLACK_FACTOR,
        );
        // 所有线程共享一个总 deadline（closer 随交付/停止退出，不参与 hung 判定）
        let deadline = Instant::now() + Duration::from_secs_f64(per_thread_timeout);
        let mut join_threads: Vec<std::thread::JoinHandle<()>> = Vec::new();
        join_threads.extend(aux_threads);
        join_threads.push(producer_thread);
        join_threads.extend(worker_threads);
        let mut hung = false;
        for t in &join_threads {
            while Instant::now() < deadline {
                if t.is_finished() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            if !t.is_finished() {
                hung = true;
            }
        }
        if hung {
            error!("管线线程在 {per_thread_timeout:.0} 秒内未全部退出，强制停止。");
            self.stop.cancel();
            // Python 对位 join(timeout=5.0)：对每个未退出的线程独立等 5s
            for t in &join_threads {
                let grace = Instant::now() + Duration::from_secs(5);
                while !t.is_finished() && Instant::now() < grace {
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        }
        // Python 对位 closer_thread.join(timeout=2.0)
        {
            let grace = Instant::now() + Duration::from_secs(2);
            while !closer_thread.is_finished() && Instant::now() < grace {
                std::thread::sleep(Duration::from_millis(20));
            }
        }

        // 辅助阶段兜底：join 后仍未终态的阶段标记终态（防永久等待）
        for ctx in &*contexts {
            ctx.fail_remaining(None);
        }
        // 取消核对：从未交付的上下文统一计入 cancelled（含辅助阶段卡死兜底）
        for ctx in &*contexts {
            if !ctx.delivered() {
                stats.inc_cancelled();
                ctx.release();
            }
        }
        start_time
    }

    /// 两轮耗时估算：enhanced 且向量后端可用（不可用时增强档降级为单轮）
    fn two_round(&self) -> bool {
        self.term_recall
            .as_ref()
            .map(|t| t.mode == Mode::Enhanced && t.has_dense())
            .unwrap_or(false)
    }

    fn cleanup(&mut self, stats: &Arc<PipelineStats>, elapsed: f64) {
        move_to_failed(&stats.error_files());
        let summary = stats.to_summary(elapsed);
        print_summary(&summary);
        self.summary = Some(summary);
    }
}

/// 取消标志便捷构造（测试 seam：生产由 app 层注入 AtomicCancel）。
#[cfg(test)]
pub fn new_stop_flag() -> (Arc<AtomicCancel>, Arc<dyn CancelFlag>) {
    let a = Arc::new(AtomicCancel::new());
    let dyn_flag: Arc<dyn CancelFlag> = a.clone();
    (a, dyn_flag)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::AtomicUsize;

    // ── 测试桩 ──

    /// 脚本式 transport：按队列依次返回 content（ai.rs FakeClient 的精简对位）。
    struct StubTransport {
        contents: Mutex<std::collections::VecDeque<String>>,
        calls: AtomicUsize,
    }

    impl StubTransport {
        fn new(contents: &[&str]) -> Arc<Self> {
            Arc::new(Self {
                contents: Mutex::new(contents.iter().map(|s| s.to_string()).collect()),
                calls: AtomicUsize::new(0),
            })
        }
    }

    impl ChatTransport for StubTransport {
        fn chat_completions(
            &self,
            _body: serde_json::Value,
            _timeout: u64,
        ) -> Result<serde_json::Value, crate::ai::AiError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let content = self
                .contents
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop_front()
                .unwrap_or_default();
            Ok(json!({"choices": [{"message": {"content": content}}]}))
        }
    }

    /// 管线不触达子进程时的占位 runner。
    struct NoRunner;
    impl crate::subprocess::SubprocessRunner for NoRunner {
        fn run(
            &self,
            _cmd: &[String],
            _timeout: f64,
            _cancel: &dyn CancelFlag,
        ) -> Result<crate::subprocess::SubprocessOutput, String> {
            panic!("pipeline test should not spawn subprocesses")
        }
    }

    fn ok_content() -> String {
        r#"{"title": "标题", "plot": "剧情", "tags": ["t1"]}"#.to_string()
    }

    type CapturedCall = (String, String, String, String, Vec<String>);

    struct Captured {
        calls: Mutex<Vec<CapturedCall>>,
        thumb_lookups: Mutex<Vec<Option<HashMap<i64, Frame>>>>,
    }

    impl Captured {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                calls: Mutex::new(Vec::new()),
                thumb_lookups: Mutex::new(Vec::new()),
            })
        }
    }

    /// Python 对位 `_make_worker`。
    fn make_worker(
        client: Arc<dyn ChatTransport>,
        stop: Arc<dyn CancelFlag>,
    ) -> (AIWorker, Arc<PipelineStats>, Arc<Captured>) {
        let config = Config::default();
        let stats = Arc::new(PipelineStats::new(1));
        let (tx, rx) = bounded::<Task>(4);
        let captured = Captured::new();
        let cb = captured.clone();
        let on_file_done: OnFileDone = Arc::new(
            move |vp, new_path, status, _info, title, _plot, tags, thumb| {
                cb.calls.lock().unwrap().push((
                    vp.to_string(),
                    new_path.to_string(),
                    status.to_string(),
                    title.to_string(),
                    tags.to_vec(),
                ));
                cb.thumb_lookups.lock().unwrap().push(thumb.cloned());
            },
        );
        let worker = AIWorker::new(
            client,
            config,
            stats.clone(),
            rx,
            tx,
            stop,
            Some(on_file_done),
            None,
            None,
            None,
            None,
        );
        (worker, stats, captured)
    }

    /// Python 对位 `TaskContext("C:/v.mp4", 0)` + ctx.frames 赋值。
    fn ctx_with_frames(vp: &str, frames: Option<Vec<Frame>>) -> Arc<TaskContext> {
        let ctx = Arc::new(TaskContext::new(vp, 0, &[], "", None, Vec::new()));
        *ctx.frames.lock().unwrap() = frames;
        ctx
    }

    fn frame(b64: &str) -> Frame {
        Frame {
            ts: 0.0,
            b64: b64.into(),
            point_index: -1,
        }
    }

    // ═══ TestMaxAiSecondsPerVideo（Python tests/test_pipeline.py 直译）═══

    #[test]
    fn max_ai_seconds_formula() {
        // 单视频最坏耗时估算 = (超时 + 宽限) × (重试 + 1)
        let cfg = Config {
            ai_timeout: 60,
            retry_times: 2,
            ..Config::default()
        };
        assert_eq!(max_ai_seconds_per_video(&cfg), (60.0 + 10.0) * 3.0);
    }

    #[test]
    fn max_ai_seconds_zero_retries() {
        let cfg = Config {
            ai_timeout: 30,
            retry_times: 0,
            ..Config::default()
        };
        assert_eq!(max_ai_seconds_per_video(&cfg), 40.0);
    }

    // ═══ TaskContext 状态机 ═══

    #[test]
    fn task_context_delivers_once_when_all_stages_complete() {
        let ctx = Arc::new(TaskContext::new(
            "C:/v.mp4",
            0,
            &["tagger".to_string(), "asr".to_string()],
            "",
            None,
            Vec::new(),
        ));
        let deliveries = Arc::new(AtomicUsize::new(0));
        let d2 = deliveries.clone();
        let c2 = ctx.clone();
        *ctx.on_ready.lock().unwrap() = Some(Arc::new(move || {
            if c2.complete_stage("noop-check") {
                // on_ready 内不再触发新交付（已在锁内置位）
            }
            d2.fetch_add(1, Ordering::SeqCst);
        }));
        assert!(ctx.stage_pending("frames"));
        assert!(ctx.stage_pending("tagger"));
        assert!(!ctx.delivered());
        assert!(!ctx.complete_stage("frames"));
        assert!(!ctx.delivered());
        assert!(!ctx.complete_stage("tagger"));
        assert!(!ctx.delivered());
        assert!(ctx.complete_stage("asr"));
        assert!(ctx.delivered());
        assert_eq!(deliveries.load(Ordering::SeqCst), 1);
        // 重复 complete 同一阶段不再触发
        assert!(!ctx.complete_stage("asr"));
        assert_eq!(deliveries.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn task_context_prefill_delivered_without_on_ready() {
        // 构造期预完成（on_ready 未装配）→ delivered 置位且不触发回调
        let ctx = Arc::new(TaskContext::new(
            "C:/v.mp4",
            0,
            &["asr".to_string()],
            "",
            None,
            Vec::new(),
        ));
        ctx.complete_stage("asr");
        ctx.complete_stage("frames");
        assert!(ctx.delivered());
    }

    #[test]
    fn task_context_fail_remaining_scopes() {
        let ctx = TaskContext::new(
            "C:/v.mp4",
            0,
            &["tagger".to_string(), "asr".to_string()],
            "",
            None,
            Vec::new(),
        );
        ctx.fail_remaining(Some("tagger"));
        assert!(!ctx.stage_pending("tagger"));
        assert!(ctx.stage_pending("asr"));
        assert!(ctx.stage_pending("frames"));
        ctx.fail_remaining(None);
        assert!(!ctx.stage_pending("asr"));
        assert!(ctx.stage_pending("frames"));
    }

    #[test]
    fn task_context_release_idempotent_and_frees() {
        let ctx = Arc::new(TaskContext::new("C:/v.mp4", 0, &[], "", None, Vec::new()));
        let cache_fires = Arc::new(AtomicUsize::new(0));
        let aux_fires = Arc::new(AtomicUsize::new(0));
        let cf = cache_fires.clone();
        *ctx.release_hook.lock().unwrap() = Some(Arc::new(move || {
            cf.fetch_add(1, Ordering::SeqCst);
        }));
        let af = aux_fires.clone();
        *ctx.aux_release.lock().unwrap() = Some(Arc::new(move || {
            af.fetch_add(1, Ordering::SeqCst);
        }));
        // 置位额度标志（模拟 acquire 成功）
        ctx.state.lock().unwrap().cache_slot = true;
        ctx.state.lock().unwrap().aux_slot = true;
        *ctx.frames.lock().unwrap() = Some(vec![frame("b64")]);
        ctx.release();
        assert!(ctx.frames.lock().unwrap().is_none());
        assert_eq!(cache_fires.load(Ordering::SeqCst), 1);
        assert_eq!(aux_fires.load(Ordering::SeqCst), 1);
        // 幂等
        ctx.release();
        assert_eq!(cache_fires.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cache_limit_formula() {
        let cfg = Config {
            ai_workers: 4,
            ..Config::default()
        };
        assert_eq!(cache_limit(&cfg), 32);
        let cfg = Config {
            ai_workers: 16,
            ..Config::default()
        };
        assert_eq!(cache_limit(&cfg), 68);
    }

    #[test]
    fn semaphore_try_acquire_release() {
        let sem = CountingSemaphore::new(2);
        assert!(sem.try_acquire());
        assert!(sem.try_acquire());
        assert!(!sem.try_acquire());
        sem.release();
        assert!(sem.try_acquire());
    }

    // ═══ TestAIWorkerFrameError ═══

    #[test]
    fn frame_error_path() {
        let stop = new_stop_flag().1;
        let (worker, stats, captured) = make_worker(StubTransport::new(&[]), stop);
        let msg = worker.handle_frame_error("C:/v.mp4");
        assert!(msg.contains("抽帧失败"), "msg: {msg}");
        assert_eq!(stats.error(), 1);
        assert_eq!(
            stats.error_files(),
            vec![("C:/v.mp4".to_string(), "v.mp4".to_string())]
        );
        let calls = captured.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "C:/v.mp4");
        assert_eq!(calls[0].1, "C:/v.mp4");
        assert_eq!(calls[0].2, "frame_error");
        assert_eq!(stats.to_summary(0.0).processed_count, 0); // done 未增
    }

    // ═══ TestAIWorkerFailure ═══

    #[test]
    fn failure_common() {
        let stop = new_stop_flag().1;
        let (worker, stats, captured) = make_worker(StubTransport::new(&[]), stop);
        let msg = worker.handle_failure("C:/v.mp4", 1, "boom", "api");
        assert!(msg.contains("AI失败"), "msg: {msg}");
        assert_eq!(stats.error(), 1);
        let calls = captured.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].2, "error");
    }

    #[test]
    fn failure_format_hint() {
        let stop = new_stop_flag().1;
        let (worker, _stats, _c) = make_worker(StubTransport::new(&[]), stop);
        let msg = worker.handle_failure("C:/v.mp4", 0, "JSON 解析失败", "format");
        assert!(msg.contains("JSON 解析失败"), "msg: {msg}");
    }

    #[test]
    fn failure_no_hint_for_api_error() {
        let stop = new_stop_flag().1;
        let (worker, _stats, _c) = make_worker(StubTransport::new(&[]), stop);
        let msg = worker.handle_failure("C:/v.mp4", 0, "502", "server");
        assert!(!msg.contains("502"), "msg: {msg}");
    }

    #[test]
    fn context_error_marks_stats() {
        // 上下文错误（真实 is_context_error 关键词触发）→ show_context_warning 不抛错
        let stop = new_stop_flag().1;
        let (worker, stats, _c) = make_worker(StubTransport::new(&[]), stop);
        let msg = worker.handle_failure(
            "C:/v.mp4",
            0,
            "This model's maximum context length is 8192 tokens",
            "api",
        );
        assert!(msg.contains("AI失败"));
        assert_eq!(stats.error(), 1);
    }

    #[test]
    fn process_task_cancelled_when_stopped() {
        let (stop_flag, stop) = new_stop_flag();
        stop_flag.cancel();
        let (worker, stats, _c) = make_worker(StubTransport::new(&[]), stop);
        let ctx = ctx_with_frames("C:/v.mp4", Some(vec![frame("b64")]));
        worker.process_task(ctx);
        assert_eq!(stats.to_summary(0.0).cancelled, 1);
    }

    #[test]
    fn process_task_frame_error_dispatch() {
        let stop = new_stop_flag().1;
        let transport = StubTransport::new(&[]);
        let (worker, stats, _c) = make_worker(transport.clone(), stop);
        let ctx = ctx_with_frames("C:/v.mp4", None);
        worker.process_task(ctx);
        assert_eq!(transport.calls.load(Ordering::SeqCst), 0);
        assert_eq!(stats.error(), 1);
    }

    // ═══ TestAIWorkerSuccess ═══

    #[test]
    fn success_rename_ok() {
        let stop = new_stop_flag().1;
        let (worker, stats, captured) = make_worker(StubTransport::new(&[]), stop);
        let dir = tempfile::tempdir().unwrap();
        let vp = dir.path().join("v.mp4");
        std::fs::write(&vp, b"x").unwrap();
        let vp_str = vp.to_string_lossy().to_string();
        let mut info = VideoMeta {
            duration: 5.0,
            ..VideoMeta::default()
        };
        let msg = worker.handle_success(
            &vp_str,
            &mut info,
            "标题",
            "剧情",
            &["tag1".to_string()],
            2,
            -1,
            &[],
            None,
        );
        // 真实 build_new_stem（未 mock）：Python 测试 mock 了 stem 构造，此处锁真实行为
        assert!(msg.starts_with("v.mp4 -> "), "msg: {msg}");
        assert!(msg.contains("_标题.mp4"), "msg: {msg}");
        assert!(msg.contains(" (重试 2 次后成功)"), "msg: {msg}");
        assert_eq!(stats.ok(), 1);
        let calls = captured.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(
            calls[0].1.ends_with("_标题.mp4"),
            "new_path: {}",
            calls[0].1
        );
        assert_eq!(calls[0].2, "ok");
        assert_eq!(calls[0].3, "标题");
        assert_eq!(calls[0].4, vec!["tag1".to_string()]);
        // NFO 已写入视频目录（<stem>.nfo 跟随新名）
        let renamed = &calls[0].1;
        let nfo_path = Path::new(renamed).with_extension("nfo");
        assert!(nfo_path.is_file(), "nfo: {}", nfo_path.display());
    }

    #[test]
    fn success_writes_nfo_with_namer() {
        // NFO 恒生成：缓存模式（nfo_target_dir + nfo_namer）下 nfo_name 透传
        let dir = tempfile::tempdir().unwrap();
        let cache = tempfile::tempdir().unwrap();
        let (tx, rx) = bounded::<Task>(4);
        let stats = Arc::new(PipelineStats::new(1));
        let worker = AIWorker::new(
            StubTransport::new(&[]),
            Config {
                nfo_target_dir: Some(cache.path().to_string_lossy().to_string()),
                ..Config::default()
            },
            stats,
            rx,
            tx,
            new_stop_flag().1,
            None,
            Some(Arc::new(|_vp: &str| "stable-123.nfo".to_string())),
            None,
            None,
            None,
        );
        let vp = dir.path().join("v.mp4");
        std::fs::write(&vp, b"x").unwrap();
        let mut info = VideoMeta::default();
        // 真实 runner 的 namer 生成带 .nfo 的唯一名（write_nfo 对 nfo_name 原样使用）
        worker.handle_success(
            &vp.to_string_lossy(),
            &mut info,
            "标题",
            "剧情",
            &["t".to_string()],
            0,
            -1,
            &[],
            None,
        );
        assert!(cache.path().join("stable-123.nfo").is_file());

        // 无 nfo_target_dir 时同样写 NFO（target_dir=None → 视频所在目录）
        let (tx2, rx2) = bounded::<Task>(4);
        let worker2 = AIWorker::new(
            StubTransport::new(&[]),
            Config::default(),
            Arc::new(PipelineStats::new(1)),
            rx2,
            tx2,
            new_stop_flag().1,
            None,
            None,
            None,
            None,
            None,
        );
        let vp2 = dir.path().join("v2.mp4");
        std::fs::write(&vp2, b"x").unwrap();
        let mut info2 = VideoMeta::default();
        worker2.handle_success(
            &vp2.to_string_lossy(),
            &mut info2,
            "标题",
            "剧情",
            &["t".to_string()],
            0,
            -1,
            &[],
            None,
        );
        // worker 已占用同名 → worker2 避让为 _1；NFO 跟随避让后的新名（resolve_collision 语义顺带锁定）
        let renamed2 = std::fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .find(|n| n.ends_with("_标题_1.mp4"))
            .expect("避让后的重命名文件应存在");
        assert!(dir.path().join(&renamed2).with_extension("nfo").is_file());
    }

    #[test]
    fn success_rename_failed() {
        let stop = new_stop_flag().1;
        let (worker, stats, captured) = make_worker(StubTransport::new(&[]), stop);
        let mut info = VideoMeta::default();
        let msg = worker.handle_success(
            "C:/nonexistent_ghost/v.mp4",
            &mut info,
            "标题",
            "剧情",
            &[],
            0,
            -1,
            &[],
            None,
        );
        assert!(msg.contains("重命名失败"), "msg: {msg}");
        assert_eq!(stats.error(), 1);
        let calls = captured.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].2, "error");
    }

    // ═══ TestAIWorkerProcessSuccess ═══

    #[test]
    fn process_task_success() {
        let stop = new_stop_flag().1;
        let transport = StubTransport::new(&[&ok_content()]);
        let (worker, stats, _c) = make_worker(transport, stop);
        let dir = tempfile::tempdir().unwrap();
        let vp = dir.path().join("v.mp4");
        std::fs::write(&vp, b"x").unwrap();
        let ctx = ctx_with_frames(&vp.to_string_lossy(), Some(vec![frame("b64")]));
        worker.process_task(ctx);
        assert_eq!(stats.to_summary(0.0).processed_count, 1);
        assert_eq!(stats.ok(), 1);
        let renamed = std::fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .find(|n| n.ends_with("_标题.mp4"))
            .expect("重命名后的文件应存在");
        assert!(dir.path().join(&renamed).with_extension("nfo").is_file());
    }

    #[test]
    fn process_task_ai_empty_title() {
        let stop = new_stop_flag().1;
        let transport = StubTransport::new(&["{}"]);
        let (worker, stats, _c) = make_worker(transport, stop);
        let dir = tempfile::tempdir().unwrap();
        let vp = dir.path().join("v.mp4");
        std::fs::write(&vp, b"x").unwrap();
        let ctx = ctx_with_frames(&vp.to_string_lossy(), Some(vec![frame("b64")]));
        worker.process_task(ctx);
        assert_eq!(stats.error(), 1);
    }

    #[test]
    fn process_task_passes_ctx_meta_and_thumb() {
        // ctx 元数据经 process_task 传递；这里仅验证回调收到 thumb_lookup
        let stop = new_stop_flag().1;
        let transport = StubTransport::new(&[&ok_content()]);
        let (worker, _stats, captured) = make_worker(transport, stop);
        let dir = tempfile::tempdir().unwrap();
        let vp = dir.path().join("v.mp4");
        std::fs::write(&vp, b"x").unwrap();
        let ctx = ctx_with_frames(&vp.to_string_lossy(), Some(vec![frame("b64")]));
        *ctx.extra_meta.lock().unwrap() = "辅助上下文".into();
        *ctx.literal_meta.lock().unwrap() = Some("标签查询词".into());
        let mut lookup = HashMap::new();
        lookup.insert(0i64, frame("b64"));
        *ctx.thumb_lookup.lock().unwrap() = Some(lookup);
        worker.process_task(ctx);
        let tl = captured.thumb_lookups.lock().unwrap();
        assert_eq!(tl.len(), 1);
        assert!(tl[0].as_ref().is_some_and(|m| m.contains_key(&0)));
    }

    // ═══ TestBatchPipelineDiscover ═══

    fn make_pipeline(paths: Vec<String>, ai_workers: i64) -> BatchPipeline {
        let stop = new_stop_flag().1;
        BatchPipeline::new(
            paths,
            Config {
                ai_workers,
                ..Config::default()
            },
            StubTransport::new(&[]),
            stop,
            None,
            None,
            None,
            HashSet::new(),
            Vec::new(),
            HashMap::new(),
            Arc::new(FFmpegTools::default()),
            Arc::new(NoRunner),
            None,
        )
    }

    #[test]
    fn no_videos_returns_none() {
        let pipe = make_pipeline(Vec::new(), 4);
        let stats = pipe.discover_and_filter(Vec::new());
        assert_eq!(stats.total(), 0);
    }

    #[test]
    fn videos_init_stats_and_threshold() {
        // 有视频则初始化 stats 与熔断阈值：阈值 = max(3, min(ai_workers+1, 5)) = 5
        let pipe = make_pipeline(vec!["C:/a.mp4".into(), "C:/b.mp4".into()], 4);
        let stats = pipe.discover_and_filter(vec!["C:/a.mp4".into(), "C:/b.mp4".into()]);
        assert_eq!(stats.total(), 2);
        assert_eq!(stats.ai_failure_threshold(), 5);
        // 失败窗口下限 = 熔断器基础窗口
        assert!(stats.ai_window_sec() >= 120.0);
    }

    #[test]
    fn pipeline_builds_contexts_with_prefill_and_aux() {
        // 构造期建立上下文；BatchPipeline::new 走真实 VideoCollector，需真实文件
        let dir = tempfile::tempdir().unwrap();
        let va = dir.path().join("a.mp4");
        let vb = dir.path().join("b.mp4");
        std::fs::write(&va, b"x").unwrap();
        std::fs::write(&vb, b"x").unwrap();
        let mut prefill = HashMap::new();
        prefill.insert(
            va.to_string_lossy().to_string(),
            Prefill {
                extra_meta: "转录文本".into(),
                literal_meta: Some("角色名".into()),
                tagger_hits: Vec::new(),
            },
        );
        let mut stages = HashSet::new();
        stages.insert("tagger".to_string());
        stages.insert("asr".to_string());
        let pipe = BatchPipeline::new(
            vec![
                va.to_string_lossy().to_string(),
                vb.to_string_lossy().to_string(),
            ],
            Config::default(),
            StubTransport::new(&[]),
            new_stop_flag().1,
            None,
            None,
            None,
            stages,
            Vec::new(),
            prefill,
            Arc::new(FFmpegTools::default()),
            Arc::new(NoRunner),
            None,
        );
        assert_eq!(pipe.contexts.len(), 2);
        let a = &pipe.contexts[0];
        assert_eq!(a.index, 0);
        assert_eq!(*a.extra_meta.lock().unwrap(), "转录文本");
        assert_eq!(a.literal_meta.lock().unwrap().as_deref(), Some("角色名"));
        assert!(a.stage_pending("tagger") && a.stage_pending("asr") && a.stage_pending("frames"));
        let b = &pipe.contexts[1];
        assert_eq!(*b.extra_meta.lock().unwrap(), "");
        assert!(b.literal_meta.lock().unwrap().is_none());
    }

    // ═══ 补充：rag_suffix / worker_slot_ids（ai.rs 已有直译，此处锁 pipeline 出口）═══

    #[test]
    fn rag_suffix_cases() {
        assert_eq!(rag_suffix(-1), "");
        assert_eq!(rag_suffix(3), "（召回3个关键词）");
    }

    #[test]
    fn pipeline_stop_drains_and_counts_cancelled() {
        let stop_flag = Arc::new(AtomicCancel::new());
        let stop: Arc<dyn CancelFlag> = stop_flag.clone();
        let (tx, rx) = bounded::<Task>(8);
        let stats = Arc::new(PipelineStats::new(3));
        let worker = AIWorker::new(
            StubTransport::new(&[]),
            Config::default(),
            stats.clone(),
            rx.clone(),
            tx.clone(),
            stop,
            None,
            None,
            None,
            None,
            None,
        );
        tx.send(Task::Ready(ctx_with_frames("C:/a.mp4", None)))
            .unwrap();
        tx.send(Task::Ready(ctx_with_frames("C:/b.mp4", None)))
            .unwrap();
        tx.send(Task::Sentinel).unwrap();
        drop(tx);
        stop_flag.cancel();
        worker.run();
        assert_eq!(stats.to_summary(0.0).cancelled, 2);
        // 哨兵被放回，供其它 worker 退出
        assert!(matches!(rx.try_recv(), Ok(Task::Sentinel)));
    }

    #[test]
    fn run_end_to_end_with_stub_transport() {
        // 小型端到端：无 ffmpeg → 抽帧失败 → frame_error 分支
        let dir = tempfile::tempdir().unwrap();
        let vp1 = dir.path().join("a.mp4");
        let vp2 = dir.path().join("b.mp4");
        std::fs::write(&vp1, b"x").unwrap();
        std::fs::write(&vp2, b"x").unwrap();
        let mut pipe = make_pipeline(
            vec![
                vp1.to_string_lossy().to_string(),
                vp2.to_string_lossy().to_string(),
            ],
            2,
        );
        pipe.run();
        let summary = pipe.summary.expect("summary 已生成");
        assert_eq!(summary.error, 2);
        assert_eq!(summary.processed_count, 2);
    }
}
