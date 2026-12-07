//! 同内容不同版本视频比对核心：抽帧指纹 + 平移对齐 + 头尾多余量推断（Python `batch_rename/similarity.py` 对位）。

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use serde::Serialize;

// ═══ 常量（Python 模块级常量逐项对照，数值不得漂移） ═══════════════

/// 窗口位置（占时长比例）。Python 对位 `WINDOW_POS`。
pub const WINDOW_POS: [f64; 5] = [0.02, 0.25, 0.50, 0.75, 0.92];
/// 阶段 1 粗判窗下标。Python 对位 `PHASE1_WINDOW`。
pub const PHASE1_WINDOW: usize = 2;
/// Python 对位 `WINDOW_SEC`。
pub const WINDOW_SEC: f64 = 30.0;
/// 短视频时长阈值。Python 对位 `SHORT_VIDEO_SEC`。
pub const SHORT_VIDEO_SEC: f64 = 150.0;
/// 9x8 灰度帧字节数。Python 对位 `_FRAME_BYTES`（私有）。
const FRAME_BYTES: usize = 72;
/// 单窗解码超时。Python 对位 `_WINDOW_TIMEOUT`（私有）。
const WINDOW_TIMEOUT: f64 = 60.0;
/// 整段解码超时。Python 对位 `_FULL_TIMEOUT`（私有）。
const FULL_TIMEOUT: f64 = 300.0;

/// 宽高比预筛容差。Python 对位 `ASPECT_TOL`。
pub const ASPECT_TOL: f64 = 0.02;
/// 单帧汉明距离阈值（/64）。Python 对位 `DHASH_MAX_DIST`。
pub const DHASH_MAX_DIST: u32 = 10;
/// 匹配窗数下限。Python 对位 `MIN_MATCHED_WINDOWS`。
pub const MIN_MATCHED_WINDOWS: usize = 3;
/// 短视频单段匹配帧下限。Python 对位 `SHORT_MIN_MATCH`。
pub const SHORT_MIN_MATCH: usize = 30;
/// 阶段 1 预筛阈值。Python 对位 `PRE_FILTER_DIST`。
pub const PRE_FILTER_DIST: u32 = 20;

// ═══ 取消与子进程执行器注入 ═════════════════════════════════════════

/// 最小取消原语（Python `threading.Event` 对位；Send+Sync 供线程共享）。
pub trait CancelFlag: Send + Sync {
    fn is_cancelled(&self) -> bool;

    /// 触发取消（Python 对位 `Event.set()`；熔断器 record_failure 需要）。
    fn cancel(&self);
}

/// `AtomicBool` 包装的取消标志（`threading.Event` 的同步对位）。
#[derive(Debug, Default)]
pub struct AtomicCancel(AtomicBool);

impl AtomicCancel {
    pub fn new() -> Self {
        Self(AtomicBool::new(false))
    }

    /// Python 对位 `Event.set()`。
    pub fn cancel(&self) {
        self.0.store(true, AtomicOrdering::Release);
    }

    /// Python 对位 `Event.clear()`。
    pub fn reset(&self) {
        self.0.store(false, AtomicOrdering::Release);
    }
}

impl CancelFlag for AtomicCancel {
    fn is_cancelled(&self) -> bool {
        self.0.load(AtomicOrdering::Acquire)
    }

    fn cancel(&self) {
        AtomicCancel::cancel(self)
    }
}

/// `Arc<T>` 透传（共享取消标志经所有权传递时免手写解引用）。
impl<T: CancelFlag + ?Sized> CancelFlag for Arc<T> {
    fn is_cancelled(&self) -> bool {
        (**self).is_cancelled()
    }

    fn cancel(&self) {
        (**self).cancel()
    }
}

/// 指纹抽帧子进程失败（Python 对位 Popen/communicate 抛出的异常；取消/超时不是错误）。
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("指纹抽帧子进程失败: {0}")]
pub struct RunnerError(pub String);

/// 抽帧子进程执行器（Python 对位 `video.run_subprocess_with_cancel`；similarity 只拼 argv，进程执行交给实现方）。
pub trait FrameRunner {
    /// 执行一次 ffmpeg 抽帧：args 不含可执行文件路径（首元素固定 "-y"）；取消/超时返回 `Ok(vec![])`。
    fn run(
        &self,
        args: &[String],
        timeout_secs: f64,
        cancel: &dyn CancelFlag,
    ) -> Result<Vec<u8>, RunnerError>;
}

// ═══ 扫描模式 ════════════════════════════════════════════════════

/// 指纹帧 (t, hash)。Python 对位 `Tuple[float, int]`（哈希恒为 64 位 → u64）。
pub type FrameHash = (f64, u64);

/// 扫描模式参数（Python `ScanMode` frozen dataclass 对位）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScanMode {
    /// 时长预筛容差（秒）
    pub dur_tol: f64,
    /// 平移搜索半径（秒）
    pub delta_range: f64,
    /// 单窗时长（秒）
    pub window_sec: f64,
    /// 单窗匹配帧下限
    pub window_min_match: usize,
    /// 参与细对齐的窗口下标（[`WINDOW_POS`] 下标）
    pub windows: &'static [usize],
    /// 短视频时长阈值
    pub short_sec: f64,
    /// 分档容差开关
    pub tiered_dur_tol: bool,
}

impl ScanMode {
    /// 按时长返回预筛容差（Python `dur_tol_for` 逐行对位）。
    pub fn dur_tol_for(&self, duration: f64) -> f64 {
        if !self.tiered_dur_tol {
            return self.dur_tol;
        }
        if duration < 60.0 {
            0.0
        } else if duration <= 180.0 {
            1.0
        } else {
            2.0
        }
    }
}

/// 快速 / 常规 / 极慢（Python 模块级实例逐项对照）。
pub const FAST: ScanMode = ScanMode {
    dur_tol: 2.0,
    delta_range: 2.0,
    window_sec: 15.0,
    window_min_match: 6,
    windows: &[1, 2, 3],
    short_sec: 90.0,
    tiered_dur_tol: true,
};
pub const NORMAL: ScanMode = ScanMode {
    dur_tol: 15.0,
    delta_range: 15.0,
    window_sec: 30.0,
    window_min_match: 8,
    windows: &[0, 1, 2, 3, 4],
    short_sec: SHORT_VIDEO_SEC,
    tiered_dur_tol: false,
};
pub const EXTREME: ScanMode = ScanMode {
    dur_tol: 35.0,
    delta_range: 35.0,
    window_sec: 60.0,
    window_min_match: 8,
    windows: &[0, 1, 2, 3, 4],
    short_sec: SHORT_VIDEO_SEC,
    tiered_dur_tol: false,
};

/// Python 对位 `SCAN_MODES.get(key)`：未知 key 返回 None（app 层回落 sim.FAST，见 sources.py:128）。
pub fn scan_mode(key: &str) -> Option<&'static ScanMode> {
    match key {
        "fast" => Some(&FAST),
        "normal" => Some(&NORMAL),
        "extreme" => Some(&EXTREME),
        _ => None,
    }
}

// ═══ 指纹 ════════════════════════════════════════════════════════

// dhash_gray 实现在 phash 模块（与 preprocess 共用）
pub use crate::phash::dhash_gray;

/// Python 对位 `_is_flat`：max - min <= 4 视为平坦帧（丢弃）。
fn is_flat(b: &[u8]) -> bool {
    let mx = *b.iter().max().unwrap() as i32;
    let mn = *b.iter().min().unwrap() as i32;
    mx - mn <= 4
}

/// Python 对位 `_frames_from_raw(raw, t0)`：按 72 字节/帧切分，跳过平坦帧，时间戳 t0 + k。
fn frames_from_raw(raw: &[u8], t0: f64) -> Vec<FrameHash> {
    let mut out = Vec::new();
    for (k, b) in raw.as_chunks::<FRAME_BYTES>().0.iter().enumerate() {
        if is_flat(b) {
            continue;
        }
        out.push((t0 + k as f64, dhash_gray(b)));
    }
    out
}

/// 抽取指纹帧 [(t, hash)]（Python `fingerprint_windows` 对位）：短视频整段单次解码（键 0）；长片逐窗口开窗、每次迭代前检查取消。
pub fn fingerprint_windows(
    runner: &dyn FrameRunner,
    path: &str,
    duration: f64,
    idxs: &[usize],
    cancel: &dyn CancelFlag,
    mode: &ScanMode,
) -> Result<BTreeMap<usize, Vec<FrameHash>>, RunnerError> {
    // 可执行文件定位归 runner 实现承担，模块内不出现 ffmpeg 路径
    const VF: &str = "fps=1,scale=9:8,format=gray";
    const RAW_OUT: [&str; 5] = ["-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"];

    if duration <= mode.short_sec {
        // Python 对位 cmd = ["-i", path, "-vf", vf, *raw_out]
        let mut args: Vec<String> = vec![
            "-y".into(),
            "-i".into(),
            path.into(),
            "-vf".into(),
            VF.into(),
        ];
        args.extend(RAW_OUT.iter().map(|s| s.to_string()));
        let raw = runner.run(&args, FULL_TIMEOUT, cancel)?;
        let mut out = BTreeMap::new();
        out.insert(0usize, frames_from_raw(&raw, 0.0));
        return Ok(out);
    }

    let mut result: BTreeMap<usize, Vec<FrameHash>> = BTreeMap::new();
    for &i in idxs {
        // Python 对位 `if stop_event.is_set(): break`
        if cancel.is_cancelled() {
            break;
        }
        let pos = crate::utils::python_round(WINDOW_POS[i] * duration) as f64;
        // Python 对位 cmd = ["-ss", f"{pos:.3f}", "-i", path, "-t", f"{ws:.3f}", "-vf", vf, *raw_out]（argv 逐参数契约）
        let mut args: Vec<String> = vec![
            "-y".into(),
            "-ss".into(),
            format!("{pos:.3}"),
            "-i".into(),
            path.into(),
            "-t".into(),
            format!("{:.3}", mode.window_sec),
            "-vf".into(),
            VF.into(),
        ];
        args.extend(RAW_OUT.iter().map(|s| s.to_string()));
        let raw = runner.run(&args, WINDOW_TIMEOUT, cancel)?;
        result.insert(i, frames_from_raw(&raw, pos));
    }
    Ok(result)
}

// ═══ 对齐 ════════════════════════════════════════════════════════

/// Python 对位 `_match_count` 默认 `cap=10**9`。
const CAP_DEFAULT: usize = 1_000_000_000;

/// 按平移量 delta 统计匹配帧数（Python `_match_count` 逐行对位）：±0.5 秒窗内哈希距离 ≤ 阈值计 1 次；达 cap 提前终止。
#[cfg(test)]
fn match_count(bin_a: &[FrameHash], bin_b: &[FrameHash], delta: f64, cap: usize) -> usize {
    if bin_a.is_empty() || bin_b.is_empty() {
        return 0;
    }
    let tb: Vec<f64> = bin_b.iter().map(|f| f.0).collect();
    match_count_with_tb(bin_a, bin_b, &tb, delta, cap)
}

/// [`match_count`] 预计算变体：bin_b 时间戳数组只建一次（align 主循环反复调用）。
fn match_count_with_tb(
    bin_a: &[FrameHash],
    bin_b: &[FrameHash],
    tb: &[f64],
    delta: f64,
    cap: usize,
) -> usize {
    if bin_a.is_empty() || bin_b.is_empty() {
        return 0;
    }
    let mut count = 0usize;
    for &(t, h) in bin_a {
        // Python 对位 bisect_left/bisect_right：精确浮点比较，partition_point 谓词不得做近似容差
        let lo = tb.partition_point(|&v| v < t + delta - 0.5);
        let hi = tb.partition_point(|&v| v <= t + delta + 0.5);
        for &(_, h2) in &bin_b[lo..hi] {
            // Python 对位 (h ^ bin_b[j][1]).bit_count() <= DHASH_MAX_DIST
            if (h ^ h2).count_ones() <= DHASH_MAX_DIST {
                count += 1;
                break;
            }
        }
        if count >= cap {
            break;
        }
    }
    count
}

/// Python 对位 `_bin_by_time(frames, n)`：按时间等分 n 个 bin；t1 <= t0 时单 bin 包含全部帧。
fn bin_by_time(frames: &[FrameHash], n: usize) -> Vec<Vec<FrameHash>> {
    // Python 对位 frames[0] / frames[-1]：空序列 IndexError，调用方保证非空
    let t0 = frames[0].0;
    let t1 = frames[frames.len() - 1].0;
    if t1 <= t0 {
        return vec![frames.to_vec()];
    }
    let mut bins: Vec<Vec<FrameHash>> = vec![Vec::new(); n];
    let step = (t1 - t0) / n as f64;
    for &f in frames {
        // Python 对位 min(n - 1, int(...))：int() 向零截断，负值饱和到 0 同效
        let idx = (((f.0 - t0) / step) as usize).min(n - 1);
        bins[idx].push(f);
    }
    bins
}

/// 单段指纹按窗口位置切 bin（Python `_bin_by_windows` 对位；区间 `p - 0.5 <= t < p + window_sec` 左闭右开）。
fn bin_by_windows(
    frames: &[FrameHash],
    duration: f64,
    window_sec: f64,
    idxs: &[usize],
) -> Vec<Vec<FrameHash>> {
    let mut bins: Vec<Vec<FrameHash>> = Vec::new();
    for &i in idxs {
        let p = WINDOW_POS[i] * duration;
        bins.push(
            frames
                .iter()
                .filter(|f| f.0 >= p - 0.5 && f.0 < p + window_sec)
                .copied()
                .collect(),
        );
    }
    bins
}

/// 阶段 1 帧级粗筛距离（Python `pre_dist` 逐行对位）：短方中间 3 帧与长方 ±3 秒内帧比最小汉明距离。
pub fn pre_dist(fa: &[FrameHash], fb: &[FrameHash]) -> u32 {
    if fa.is_empty() || fb.is_empty() {
        return PRE_FILTER_DIST + 1;
    }
    // Python 对位 (fa, fb) if len(fa) <= len(fb) else (fb, fa)：len 相等取 fa
    let (src, other) = if fa.len() <= fb.len() {
        (fa, fb)
    } else {
        (fb, fa)
    };
    // Python 对位 max(0, len(src) // 2 - 1)
    let k = (src.len() / 2).saturating_sub(1);
    // Python 对位 src[k:k + 3]：末尾不足 3 帧则取到末尾
    let mids = &src[k..(k + 3).min(src.len())];
    let near: Vec<u64> = other
        .iter()
        .filter(|f| (f.0 - mids[0].0).abs() <= 3.0)
        .map(|f| f.1)
        .collect();
    if near.is_empty() {
        return 0;
    }
    let mut best = u32::MAX;
    for &(_, x) in mids {
        for &y in &near {
            let d = (x ^ y).count_ones();
            if d < best {
                best = d;
            }
        }
    }
    best
}

/// 对齐结果：平移量 δ、匹配窗统计与推断的头尾多余量（Python `AlignResult` 对位）。
#[derive(Debug, Clone, PartialEq)]
pub struct AlignResult {
    pub delta: f64,
    pub matched_bins: usize,
    pub n_bins: usize,
    pub total: usize,
    pub head_diff: f64,
    pub tail_diff: f64,
}

/// 平移试错对齐（Python `align` 逐行对位；quick/双多段/双单段/混合四分支，主循环严格大于——平局保留更小 delta）。
pub fn align(
    segs_a: &[Vec<FrameHash>],
    segs_b: &[Vec<FrameHash>],
    delta_dur: f64,
    duration_a: f64,
    duration_b: f64,
    quick: bool,
    mode: &ScanMode,
) -> Option<AlignResult> {
    let short = duration_a <= mode.short_sec;
    // Python 对位 [s for s in segs_a if s]：过滤空段
    let sa: Vec<&Vec<FrameHash>> = segs_a.iter().filter(|s| !s.is_empty()).collect();
    let sb: Vec<&Vec<FrameHash>> = segs_b.iter().filter(|s| !s.is_empty()).collect();
    if sa.is_empty() || sb.is_empty() {
        return None;
    }

    // 分支选择与 Python 逐分支对位（quick 与双多段产物同为 None，合并判定）
    // 借用化：现成分段直接引用；仅 bin_by_* 产物需局部 owned 中转
    type OwnedSegs = (Vec<Vec<FrameHash>>, Vec<Vec<FrameHash>>);
    let owned: Option<OwnedSegs> = if quick || (sa.len() > 1 && sb.len() > 1) {
        None
    } else if sa.len() == 1 && sb.len() == 1 {
        if short {
            None
        } else {
            Some((bin_by_time(sa[0], 5), bin_by_time(sb[0], 5)))
        }
    } else if sa.len() > 1 {
        // Python 对位 `duration_b or duration_a`：0.0/-0.0 为假回落 duration_a
        let dur_b = if duration_b != 0.0 {
            duration_b
        } else {
            duration_a
        };
        Some((
            Vec::new(),
            bin_by_windows(sb[0], dur_b, mode.window_sec, mode.windows),
        ))
    } else {
        Some((
            bin_by_windows(sa[0], duration_a, mode.window_sec, mode.windows),
            Vec::new(),
        ))
    };
    let bins_a: Vec<&[FrameHash]>;
    let bins_b: Vec<&[FrameHash]>;
    if quick {
        bins_a = vec![sa[0].as_slice()];
        bins_b = vec![sb[0].as_slice()];
    } else if sa.len() > 1 && sb.len() > 1 {
        bins_a = sa.iter().map(|s| s.as_slice()).collect();
        bins_b = sb.iter().map(|s| s.as_slice()).collect();
    } else if sa.len() == 1 && sb.len() == 1 {
        if short {
            bins_a = vec![sa[0].as_slice()];
            bins_b = vec![sb[0].as_slice()];
        } else {
            let (a, b) = owned.as_ref().unwrap();
            bins_a = a.iter().map(Vec::as_slice).collect();
            bins_b = b.iter().map(Vec::as_slice).collect();
        }
    } else if sa.len() > 1 {
        let (_, b) = owned.as_ref().unwrap();
        bins_a = sa.iter().map(|s| s.as_slice()).collect();
        bins_b = b.iter().map(Vec::as_slice).collect();
    } else {
        let (a, _) = owned.as_ref().unwrap();
        bins_a = a.iter().map(Vec::as_slice).collect();
        bins_b = sb.iter().map(|s| s.as_slice()).collect();
    }
    if bins_a.is_empty() || bins_b.is_empty() || bins_a.len() != bins_b.len() {
        return None;
    }
    let n_bins = bins_a.len();

    // 探针 δ：cap=2 快速门槛；Python 对位 int(delta_range) 截断
    let dr = mode.delta_range as i64;
    let probe_deltas: Vec<i64> = if mode.delta_range <= 5.0 {
        (-dr..=dr).collect()
    } else {
        // Python 对位 [0] + [d * s for d in range(5, int(dr) + 1, 5) for s in (1, -1)]
        let mut v = vec![0i64];
        for d in (5..=dr).step_by(5) {
            v.push(d);
            v.push(-d);
        }
        v
    };
    // 各 bin_b 的时间戳数组只建一次（主循环 31 delta × n_bins 次 match_count）
    let tbs_b: Vec<Vec<f64>> = bins_b
        .iter()
        .map(|b| b.iter().map(|f| f.0).collect())
        .collect();
    let gate_ok = probe_deltas
        .iter()
        .any(|&d| match_count_with_tb(bins_a[0], bins_b[0], &tbs_b[0], d as f64, 2) >= 2);
    if !gate_ok {
        return None;
    }

    // Python 对位 deltas = range(int(-dr), int(dr) + 1)：int(-2.5) == -2 向零截断，`as i64` 同效
    let dr_neg = (-mode.delta_range) as i64;
    let dr_pos = mode.delta_range as i64;
    let mut best_delta = 0.0f64;
    let mut best_total: i64 = -1;
    let mut best_bins: Vec<usize> = Vec::new();
    for d in dr_neg..=dr_pos {
        let per: Vec<usize> = bins_a
            .iter()
            .zip(bins_b.iter().zip(tbs_b.iter()))
            .map(|(a, (b, tb))| match_count_with_tb(a, b, tb, d as f64, CAP_DEFAULT))
            .collect();
        let total: i64 = per.iter().sum::<usize>() as i64;
        // Python 对位 `if total > best_total`：严格大于，平局保留更小的 delta
        if total > best_total {
            best_delta = d as f64;
            best_total = total;
            best_bins = per;
        }
    }
    if best_total <= 0 {
        return None;
    }

    let single = n_bins == 1;
    let thr: usize = if single && short {
        // Python 对位 min(SHORT_MIN_MATCH, max(1, avail // 2))
        let avail = bins_a[0].len().min(bins_b[0].len());
        SHORT_MIN_MATCH.min(1.max(avail / 2))
    } else {
        mode.window_min_match
    };
    let matched = best_bins.iter().filter(|&&c| c >= thr).count();
    // Python 对位 ok = (best_bins[0] >= thr) if (quick or single) else matched >= MIN_MATCHED_WINDOWS
    let ok = if quick || single {
        best_bins[0] >= thr
    } else {
        matched >= MIN_MATCHED_WINDOWS
    };
    if !ok {
        return None;
    }
    Some(AlignResult {
        delta: best_delta,
        matched_bins: matched,
        n_bins,
        total: best_total as usize,
        head_diff: best_delta,
        tail_diff: delta_dur - best_delta,
    })
}

// ═══ 聚组与多余量 ════════════════════════════════════════════════

/// 推断每成员头尾多余量（Python `infer_extras` 逐行对位）：members[0] 为根、LIFO DFS、最后减 base=min 归一化。
pub fn infer_extras(
    members: &[String],
    edges: &[(String, String, f64, f64)],
) -> Vec<(String, f64)> {
    let mut adj: HashMap<&str, Vec<(&str, f64, f64)>> = HashMap::new();
    for m in members {
        adj.entry(m.as_str()).or_default();
    }
    for (a, b, hd, td) in edges {
        // Python 对位 adj[a].append((b, hd, td)) / adj[b].append((a, -hd, -td))
        let ea = adj
            .get_mut(a.as_str())
            .unwrap_or_else(|| panic!("edge 端点 {a:?} 不在 members 中（Python KeyError 对位）"));
        ea.push((b.as_str(), *hd, *td));
        let eb = adj
            .get_mut(b.as_str())
            .unwrap_or_else(|| panic!("edge 端点 {b:?} 不在 members 中（Python KeyError 对位）"));
        eb.push((a.as_str(), -*hd, -*td));
    }

    let mut head: HashMap<&str, f64> = HashMap::new();
    let root = members[0].as_str();
    head.insert(root, 0.0);
    let mut queue: Vec<&str> = vec![root];
    while let Some(cur) = queue.pop() {
        // cur 入队前必已写入 head；先取出值再改 head，避免借用冲突
        let cur_head = head.get(cur).copied().unwrap_or(0.0);
        let neighbors = adj.get(cur).map(Vec::as_slice).unwrap_or(&[]);
        for &(nxt, hd, td) in neighbors {
            // Python 对位 `if nxt not in head`
            if !head.contains_key(nxt) {
                head.insert(nxt, cur_head + hd + td);
                queue.push(nxt);
            }
        }
    }

    // Python 对位 vals = {m: head.get(m, 0.0) for m in members}：键序=members 序
    let vals: Vec<(String, f64)> = members
        .iter()
        .map(|m| (m.clone(), head.get(m.as_str()).copied().unwrap_or(0.0)))
        .collect();
    // Python 对位 base = min(vals.values())：平局取先出现（严格小于才替换）
    let mut base = vals[0].1;
    for (_, v) in &vals[1..] {
        if *v < base {
            base = *v;
        }
    }
    vals.into_iter().map(|(m, v)| (m, v - base)).collect()
}

/// Python 对位 `_res_height`：int(res.split("x")[1])；非法 → 0。
fn res_height(res: &str) -> i64 {
    match res.split('x').nth(1) {
        Some(h) => h.trim().parse::<i64>().unwrap_or(0),
        None => 0,
    }
}

/// 宽高比（Python `aspect_ratio` 逐行对位）：解包失败、h 为假值或解析失败 → 0.0。
pub fn aspect_ratio(res: &str) -> f64 {
    let parse = |s: &str| s.trim().parse::<f64>().ok();
    let mut parts = res.split('x');
    let w = match parts.next() {
        Some(w) => w,
        None => return 0.0,
    };
    let h = match parts.next() {
        Some(h) => h,
        None => return 0.0,
    };
    if parts.next().is_some() {
        return 0.0; // 三段以上：Python 解包 ValueError
    }
    let hv = match parse(h) {
        // Python 对位 `if float(h)`：0.0/-0.0 为假；NaN 为真（照搬）
        Some(v) if v != 0.0 => v,
        _ => return 0.0,
    };
    match parse(w) {
        Some(wv) => wv / hv,
        None => 0.0,
    }
}

/// 编码优先级（Python `_CODEC_PRIORITY` dict 对位）：未知名 → 0。
fn codec_priority(codec: &str) -> i64 {
    match codec {
        "hevc" => 4,
        "av1" => 3,
        "vp9" => 2,
        "h264" => 1,
        _ => 0,
    }
}

/// 扫描元数据（Python 对位 metas dict 实际读取的三键：resolution / codec / size）。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ScanMeta {
    /// 形如 "1920x1080"；解析失败按 0 高度处理
    pub resolution: String,
    pub codec: String,
    pub size: i64,
}

impl ScanMeta {
    pub fn new(resolution: impl Into<String>, codec: impl Into<String>, size: i64) -> Self {
        Self {
            resolution: resolution.into(),
            codec: codec.into(),
            size,
        }
    }
}

/// 相似组内的对齐边（Python 输出 dict["edges"] 的四元组 `(a, b, head, tail)`）。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SimilarEdge {
    pub a: String,
    pub b: String,
    pub head_diff: f64,
    pub tail_diff: f64,
}

/// union-find 聚组结果单组（Python 对位 dict {"paths","keeps","extras","edges"}）。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SimilarGroup {
    /// 组内成员，发现序（Python dict 插入序可观察）
    pub paths: Vec<String>,
    /// 保留项：preferred（normcase 命中）的全部成员；无命中时质量最优一个
    pub keeps: Vec<String>,
    /// 每成员头尾多余量（`Vec<(String, f64)>` 保序 = Python dict 插入序）。
    pub extras: Vec<(String, f64)>,
    pub edges: Vec<SimilarEdge>,
}

/// Python 对位 `os.path.normcase(os.path.normpath(m))`（Windows 语义）。
fn norm_case_key(path: &str) -> String {
    crate::utils::normcase_normpath(path)
}

/// 质量键四元组（Python max 的 key）：(分辨率高度, -extras, 编码优先级, 文件大小) 字典序比较。
type QualityKey = (i64, f64, i64, i64);

fn quality_key(
    metas: &HashMap<String, ScanMeta>,
    m: &str,
    extras: &HashMap<&str, f64>,
) -> QualityKey {
    // Python 对位 metas[m]：KeyError → panic（程序不变量，app 层保证覆盖）
    let meta = metas
        .get(m)
        .unwrap_or_else(|| panic!("metas 缺少成员 {m:?}（Python KeyError 对位）"));
    (
        res_height(&meta.resolution),
        // Python 对位 -extras[m]：extras 覆盖全部 members，必有
        -extras.get(m).copied().unwrap_or(0.0),
        codec_priority(&meta.codec),
        meta.size,
    )
}

/// Python 元组字典序的严格大于（NaN 字段即「不大于」，平局保留先出现者）。
fn key_gt(candidate: QualityKey, best: QualityKey) -> bool {
    if candidate.0 != best.0 {
        return candidate.0 > best.0;
    }
    match candidate.1.partial_cmp(&best.1) {
        Some(Ordering::Greater) => return true,
        Some(Ordering::Less) | None => return false,
        Some(Ordering::Equal) => {}
    }
    if candidate.2 != best.2 {
        return candidate.2 > best.2;
    }
    candidate.3 > best.3
}

/// Python 对位 `edges_by: Dict[str, List[Tuple[str, str, AlignResult]]]`：按根分组的对齐边（借用自 accepted）。
type EdgesBy<'a> = Vec<(&'a str, Vec<(&'a str, &'a str, &'a AlignResult)>)>;

/// union-find 聚组（Python `cluster_groups` 逐行对位）：组与成员按发现序；preferred 命中全保留，否则质量最优一个（max 平局取首个）。
pub fn cluster_groups(
    metas: &HashMap<String, ScanMeta>,
    accepted: &[(String, String, AlignResult)],
    preferred: Option<&HashSet<String>>,
) -> Vec<SimilarGroup> {
    let mut parent: HashMap<&str, &str> = HashMap::new();

    // Python find()：路径减半，逐行对位
    fn find<'a>(parent: &mut HashMap<&'a str, &'a str>, x: &'a str) -> &'a str {
        // Python 对位 parent.setdefault(x, x)
        parent.entry(x).or_insert(x);
        let mut cur = x;
        loop {
            let p = parent[cur];
            if p == cur {
                return cur;
            }
            // Python 对位 parent[x] = parent[parent[x]]; x = parent[x]
            let gp = parent[p];
            parent.insert(cur, gp);
            cur = gp;
        }
    }

    for (a, b, _) in accepted {
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, b);
        if ra != rb {
            parent.insert(ra, rb);
        }
    }

    // 组与边按根首次出现序构建（Python groups/edges_by 的 setdefault 序）
    let mut groups: Vec<(&str, Vec<&str>)> = Vec::new();
    let mut edges_by: EdgesBy = Vec::new();
    for (a, b, r) in accepted {
        // Python 对位 `if find(a) != find(b): continue`（union 后恒假，防御性保留）
        if find(&mut parent, a) != find(&mut parent, b) {
            continue;
        }
        let root = find(&mut parent, a);
        if !groups.iter().any(|(rt, _)| *rt == root) {
            groups.push((root, Vec::new()));
        }
        let members = &mut groups.iter_mut().find(|(rt, _)| *rt == root).unwrap().1;
        // Python 对位 `for m in (a, b): if m not in groups[root]: append`（a == b 只记一次）
        if !members.contains(&a.as_str()) {
            members.push(a);
        }
        if !members.contains(&b.as_str()) {
            members.push(b);
        }
        if !edges_by.iter().any(|(rt, _)| *rt == root) {
            edges_by.push((root, Vec::new()));
        }
        edges_by
            .iter_mut()
            .find(|(rt, _)| *rt == root)
            .unwrap()
            .1
            .push((a, b, r));
    }

    // Python 对位 `pref = preferred or set()`
    let empty = HashSet::new();
    let pref = preferred.unwrap_or(&empty);

    let mut out = Vec::new();
    // groups 与 edges_by 同循环按根首次出现序创建，与 Python dict 同序迭代等价
    for ((_root, members), (_, root_edges)) in groups.into_iter().zip(edges_by) {
        // Python 对位 edges = [(a, b, r.head_diff, r.tail_diff) ...]
        let edge_tuples: Vec<(String, String, f64, f64)> = root_edges
            .iter()
            .map(|(a, b, r)| ((*a).to_string(), (*b).to_string(), r.head_diff, r.tail_diff))
            .collect();
        let member_strs: Vec<String> = members.iter().map(|m| m.to_string()).collect();
        let extras = infer_extras(&member_strs, &edge_tuples);
        let edges: Vec<SimilarEdge> = edge_tuples
            .iter()
            .map(|(a, b, h, t)| SimilarEdge {
                a: a.clone(),
                b: b.clone(),
                head_diff: *h,
                tail_diff: *t,
            })
            .collect();

        // Python 对位 keeps = [m for m in members if normcase(normpath(m)) in pref]
        let mut keeps: Vec<String> = members
            .iter()
            .filter(|m| pref.contains(&norm_case_key(m)))
            .map(|m| m.to_string())
            .collect();
        if keeps.is_empty() {
            // Python max(members, key=...) 平局取第一个；用「严格大于才替换」复刻
            let extras_map: HashMap<&str, f64> =
                extras.iter().map(|(m, v)| (m.as_str(), *v)).collect();
            let mut best = members[0];
            let mut best_key = quality_key(metas, best, &extras_map);
            for &m in &members[1..] {
                let k = quality_key(metas, m, &extras_map);
                if key_gt(k, best_key) {
                    best = m;
                    best_key = k;
                }
            }
            keeps.push(best.to_string());
        }
        out.push(SimilarGroup {
            paths: member_strs,
            keeps,
            extras,
            edges,
        });
    }
    out
}

// ═══ 测试（Python tests/test_similarity.py 全量直译 + Rust 侧补充） ══

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::sync::Arc;

    /// Python 测试辅助 `_f(t, h)`：时间戳转 float。
    fn f(t: f64, h: u64) -> FrameHash {
        (t, h)
    }

    /// Python 测试辅助 `_mix`：黄金比例散列，不同时刻哈希汉明距离 ≈32。
    fn mix(t: u64) -> u64 {
        t.wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    /// Python `FULL = (1 << 64) - 1`。
    const FULL: u64 = u64::MAX;

    /// Python 测试直译：tests/test_similarity.py::TestDhash
    mod test_dhash {
        use super::*;

        #[test]
        fn all_decreasing_sets_all_bits() {
            // 每行 9 像素递减 → 相邻列差全命中
            let row: Vec<u8> = (0..=8u8).rev().collect();
            let b: Vec<u8> = row.repeat(8);
            assert_eq!(dhash_gray(&b), FULL);
        }

        #[test]
        fn all_increasing_clears_all_bits() {
            let row: Vec<u8> = (0..9u8).collect();
            let b: Vec<u8> = row.repeat(8);
            assert_eq!(dhash_gray(&b), 0);
        }

        #[test]
        fn is_flat_cases() {
            assert!(is_flat(&[5u8; 72]));
            assert!(is_flat(&[5u8, 7].repeat(36))); // 差 2 ≤ 4
            assert!(!is_flat(&[0u8, 10].repeat(36)));
        }

        #[test]
        fn frames_from_raw_skips_flat_and_stamps_time() {
            let f1 = [0u8, 10].repeat(36); // 极差 10 > 4，非平坦
            let flat = vec![3u8; 72];
            let mut raw = f1.clone();
            raw.extend_from_slice(&flat);
            raw.extend_from_slice(&f1);
            let frames = frames_from_raw(&raw, 10.0);
            let times: Vec<f64> = frames.iter().map(|fr| fr.0).collect();
            assert_eq!(times, vec![10.0, 12.0]);
        }
    }

    /// Python 测试直译：tests/test_similarity.py::TestMatchCount
    mod test_match_count {
        use super::*;

        #[test]
        fn shift_match() {
            let a: Vec<FrameHash> = (0..10).map(|t| f(t as f64, mix(t))).collect();
            let b: Vec<FrameHash> = (0..10).map(|t| f(t as f64 + 3.0, mix(t))).collect();
            assert_eq!(match_count(&a, &b, 3.0, CAP_DEFAULT), 10);
            assert_eq!(match_count(&a, &b, 0.0, CAP_DEFAULT), 0);
        }

        #[test]
        fn hamming_threshold() {
            // 距离 2 / 距离 64
            assert_eq!(
                match_count(&[f(0.0, 0)], &[f(0.0, 0b0011)], 0.0, CAP_DEFAULT),
                1
            );
            assert_eq!(
                match_count(&[f(0.0, 0)], &[f(0.0, FULL)], 0.0, CAP_DEFAULT),
                0
            );
        }

        #[test]
        fn cap_limits_count() {
            let a: Vec<FrameHash> = (0..10).map(|t| f(t as f64, 1)).collect();
            let b: Vec<FrameHash> = (0..10).map(|t| f(t as f64, 1)).collect();
            assert_eq!(match_count(&a, &b, 0.0, 3), 3);
        }

        #[test]
        fn empty_bins() {
            assert_eq!(match_count(&[], &[f(0.0, 1)], 0.0, CAP_DEFAULT), 0);
        }
    }

    /// Python 测试直译：tests/test_similarity.py::TestBinning
    mod test_binning {
        use super::*;

        #[test]
        fn bin_by_time_splits_full_span() {
            let frames: Vec<FrameHash> = (0..10).map(|t| f(t as f64, t as u64)).collect();
            let bins = bin_by_time(&frames, 5);
            assert_eq!(bins.len(), 5);
            assert_eq!(bins.iter().map(|b| b.len()).sum::<usize>(), 10);
        }

        #[test]
        fn bin_by_time_zero_span_returns_single() {
            let frames = vec![f(0.0, 0); 3];
            assert_eq!(bin_by_time(&frames, 5), vec![frames.clone()]);
        }
    }

    /// Python 测试直译：tests/test_similarity.py::TestPreDist
    mod test_pre_dist {
        use super::*;

        #[test]
        fn min_mid_hamming() {
            let fa = vec![f(0.0, 0b0000), f(1.0, 0b1111), f(2.0, 0b0000)];
            let fb = vec![f(0.0, 0b1111), f(1.0, 0b0000), f(2.0, 0b1111)];
            assert_eq!(pre_dist(&fa, &fb), 0);
        }

        #[test]
        fn short_input() {
            assert_eq!(pre_dist(&[f(0.0, 0b0011)], &[f(0.0, 0b0000)]), 2);
        }

        #[test]
        fn span_mismatch_compares_near_time_frames() {
            // 整片 vs 60s 窗口：应取窗口中间帧与整片中时间相近帧比较，而非各自中间帧硬比
            let whole: Vec<FrameHash> = (0..263).map(|t| f(t as f64, mix(t))).collect();
            let win: Vec<FrameHash> = (0..60).map(|t| f((132 + t) as f64, mix(132 + t))).collect();
            assert!(pre_dist(&whole, &win) <= 10);
        }

        #[test]
        fn disjoint_spans_pass_gate() {
            let a: Vec<FrameHash> = (0..10).map(|t| f(t as f64, 0)).collect();
            let b: Vec<FrameHash> = (0..10).map(|t| f(100.0 + t as f64, FULL)).collect();
            assert_eq!(pre_dist(&a, &b), 0);
        }

        #[test]
        fn empty_input_rejected() {
            assert!(pre_dist(&[], &[f(0.0, 0)]) > PRE_FILTER_DIST);
        }
    }

    /// Python 测试直译：tests/test_similarity.py::TestResolution
    mod test_resolution {
        use super::*;

        #[test]
        fn aspect_ratio_cases() {
            let r = aspect_ratio("1920x1080");
            assert!((r - 16.0 / 9.0).abs() < 1e-7);
            assert_eq!(aspect_ratio("bogus"), 0.0);
            assert_eq!(aspect_ratio("100x0"), 0.0);
        }

        #[test]
        fn res_height_cases() {
            assert_eq!(super::res_height("1920x1080"), 1080);
            assert_eq!(super::res_height("bogus"), 0);
        }
    }

    /// Python 测试直译：tests/test_similarity.py::TestScanMode
    mod test_scan_mode {
        use super::*;

        #[test]
        fn flat_tol_when_not_tiered() {
            assert_eq!(NORMAL.dur_tol_for(30.0), 15.0);
            assert_eq!(EXTREME.dur_tol_for(30.0), 35.0);
        }

        #[test]
        fn tiered_tol_fast() {
            assert_eq!(FAST.dur_tol_for(30.0), 0.0);
            assert_eq!(FAST.dur_tol_for(120.0), 1.0);
            assert_eq!(FAST.dur_tol_for(300.0), 2.0);
        }

        /// Rust 侧补充语义锁定：常量逐项对照（数值不得漂移）。
        #[test]
        fn constants_match_python() {
            assert_eq!(WINDOW_POS, [0.02, 0.25, 0.50, 0.75, 0.92]);
            assert_eq!(PHASE1_WINDOW, 2);
            assert_eq!(WINDOW_SEC, 30.0);
            assert_eq!(SHORT_VIDEO_SEC, 150.0);
            assert_eq!(ASPECT_TOL, 0.02);
            assert_eq!(DHASH_MAX_DIST, 10);
            assert_eq!(MIN_MATCHED_WINDOWS, 3);
            assert_eq!(SHORT_MIN_MATCH, 30);
            assert_eq!(PRE_FILTER_DIST, 20);
            assert_eq!(FRAME_BYTES, 72);
            assert_eq!(WINDOW_TIMEOUT, 60.0);
            assert_eq!(FULL_TIMEOUT, 300.0);
            assert_eq!(CAP_DEFAULT, 1_000_000_000);
        }

        /// Rust 侧补充语义锁定：三模式实例逐字段对照（Python 字面量）。
        #[test]
        // SCAN_MODES 对位 Python 字面量逐项断言（bool 项触发 assertions_on_constants 属有意）
        #[allow(clippy::assertions_on_constants)]
        fn scan_mode_constants_match_python() {
            assert_eq!(FAST.dur_tol, 2.0);
            assert_eq!(FAST.delta_range, 2.0);
            assert_eq!(FAST.window_sec, 15.0);
            assert_eq!(FAST.window_min_match, 6);
            assert_eq!(FAST.windows, [1, 2, 3]);
            assert_eq!(FAST.short_sec, 90.0);
            assert!(FAST.tiered_dur_tol);

            assert_eq!(NORMAL.dur_tol, 15.0);
            assert_eq!(NORMAL.delta_range, 15.0);
            assert_eq!(NORMAL.window_sec, 30.0);
            assert_eq!(NORMAL.window_min_match, 8);
            assert_eq!(NORMAL.windows, [0, 1, 2, 3, 4]);
            assert_eq!(NORMAL.short_sec, SHORT_VIDEO_SEC);
            assert!(!NORMAL.tiered_dur_tol);

            assert_eq!(EXTREME.dur_tol, 35.0);
            assert_eq!(EXTREME.delta_range, 35.0);
            assert_eq!(EXTREME.window_sec, 60.0);
            assert_eq!(EXTREME.window_min_match, 8);
            assert_eq!(EXTREME.windows, [0, 1, 2, 3, 4]);
            assert_eq!(EXTREME.short_sec, SHORT_VIDEO_SEC);
            assert!(!EXTREME.tiered_dur_tol);
        }

        /// Rust 侧补充语义锁定：SCAN_MODES 查找（未知 key → None）。
        #[test]
        fn scan_mode_lookup() {
            assert_eq!(scan_mode("fast"), Some(&FAST));
            assert_eq!(scan_mode("normal"), Some(&NORMAL));
            assert_eq!(scan_mode("extreme"), Some(&EXTREME));
            // Python dict 精确匹配，不做大小写归一
            assert_eq!(scan_mode("Fast"), None);
            assert_eq!(scan_mode(""), None);
        }
    }

    /// Python 测试直译：tests/test_similarity.py::TestInferExtras
    mod test_infer_extras {
        use super::*;

        fn members(v: &[&str]) -> Vec<String> {
            v.iter().map(|s| s.to_string()).collect()
        }

        #[test]
        fn offset_normalized_to_min() {
            let ms = members(&["a", "b"]);
            let edges = vec![("a".to_string(), "b".to_string(), 2.0, 0.0)];
            let extras = infer_extras(&ms, &edges);
            let vals: Vec<f64> = extras.iter().map(|(_, v)| *v).collect();
            let mn = vals.iter().cloned().fold(f64::INFINITY, f64::min);
            let mx = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            assert!((mn - 0.0).abs() < 1e-7);
            assert!((mx - mn - 2.0).abs() < 1e-7);
        }

        /// Python 测试名沿用（chain_via_bfs）；实际 queue.pop() 为 LIFO DFS。
        #[test]
        fn chain_via_bfs() {
            let ms = members(&["a", "b", "c"]);
            let edges = vec![
                ("a".to_string(), "b".to_string(), 1.0, 0.0),
                ("b".to_string(), "c".to_string(), 3.0, 0.0),
            ];
            let extras = infer_extras(&ms, &edges);
            let vals: Vec<f64> = extras.iter().map(|(_, v)| *v).collect();
            let mn = vals.iter().cloned().fold(f64::INFINITY, f64::min);
            let mx = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            assert!((mx - mn - 4.0).abs() < 1e-7);
        }

        #[test]
        fn isolated_member_zero() {
            let ms = members(&["a", "b"]);
            let extras = infer_extras(&ms, &[]);
            assert_eq!(extras, vec![("a".to_string(), 0.0), ("b".to_string(), 0.0)]);
        }
    }

    /// Python 测试直译：tests/test_similarity.py::TestClusterGroups
    mod test_cluster_groups {
        use super::*;

        /// Python 测试辅助 `_meta(res="1920x1080", codec="h264", size=100)`。
        fn meta(res: &str, codec: &str, size: i64) -> ScanMeta {
            ScanMeta::new(res, codec, size)
        }

        fn meta_default() -> ScanMeta {
            meta("1920x1080", "h264", 100)
        }

        /// Python 对位 `sim.AlignResult(0, 5, 5, 25, 0, 0)`。
        fn r0() -> AlignResult {
            AlignResult {
                delta: 0.0,
                matched_bins: 5,
                n_bins: 5,
                total: 25,
                head_diff: 0.0,
                tail_diff: 0.0,
            }
        }

        #[test]
        fn union_of_edges() {
            let metas: HashMap<String, ScanMeta> = ["a", "b", "c"]
                .iter()
                .map(|k| (k.to_string(), meta_default()))
                .collect();
            let accepted = vec![
                ("a".to_string(), "b".to_string(), r0()),
                ("b".to_string(), "c".to_string(), r0()),
            ];
            let groups = cluster_groups(&metas, &accepted, None);
            assert_eq!(groups.len(), 1);
            let mut paths = groups[0].paths.clone();
            paths.sort();
            assert_eq!(paths, ["a", "b", "c"]);
        }

        #[test]
        fn disconnected_stay_separate() {
            let metas: HashMap<String, ScanMeta> = ["a", "b", "c", "d"]
                .iter()
                .map(|k| (k.to_string(), meta_default()))
                .collect();
            let accepted = vec![
                ("a".to_string(), "b".to_string(), r0()),
                ("c".to_string(), "d".to_string(), r0()),
            ];
            let groups = cluster_groups(&metas, &accepted, None);
            assert_eq!(groups.len(), 2);
        }

        #[test]
        fn keep_prefers_higher_resolution() {
            let metas: HashMap<String, ScanMeta> = [("a", "1280x720"), ("b", "1920x1080")]
                .iter()
                .map(|(k, r)| (k.to_string(), meta(r, "h264", 100)))
                .collect();
            let accepted = vec![("a".to_string(), "b".to_string(), r0())];
            let groups = cluster_groups(&metas, &accepted, None);
            assert_eq!(groups[0].keeps, ["b"]);
            // Python 对位 assertEqual(groups[0]["extras"], {...})（Vec 保序断言更强）
            assert_eq!(
                groups[0].extras,
                [("a".to_string(), 0.0), ("b".to_string(), 0.0)]
            );
        }

        #[test]
        fn keep_prefers_processed() {
            let metas: HashMap<String, ScanMeta> = [("a", "1920x1080"), ("b", "1280x720")]
                .iter()
                .map(|(k, r)| (k.to_string(), meta(r, "h264", 100)))
                .collect();
            let pref: HashSet<String> = ["b"].iter().map(|s| s.to_string()).collect();
            let accepted = vec![("a".to_string(), "b".to_string(), r0())];
            let groups = cluster_groups(&metas, &accepted, Some(&pref));
            assert_eq!(groups[0].keeps, ["b"]);
        }

        /// Rust 侧补充语义锁定：Python max 平局取第一个（members 序首者）。
        #[test]
        fn max_tie_keeps_first() {
            let metas: HashMap<String, ScanMeta> = ["a", "b"]
                .iter()
                .map(|k| (k.to_string(), meta_default()))
                .collect();
            let accepted = vec![("a".to_string(), "b".to_string(), r0())];
            let groups = cluster_groups(&metas, &accepted, None);
            assert_eq!(groups[0].keeps, ["a"]);
        }

        /// Rust 侧补充语义锁定：norm_case_key = os.path.normcase(normpath(m))（Windows 语义）。
        #[test]
        fn norm_case_key_cases() {
            assert_eq!(norm_case_key("C:\\A\\B\\C.MP4"), "c:\\a\\b\\c.mp4");
            assert_eq!(norm_case_key("C:/A/B/c.mp4"), "c:\\a\\b\\c.mp4");
            assert_eq!(norm_case_key("C:\\A\\\\B\\\\/c.mp4"), "c:\\a\\b\\c.mp4");
            assert_eq!(norm_case_key("C:\\a\\b\\"), "c:\\a\\b");
            assert_eq!(norm_case_key("C:\\"), "c:\\");
            assert_eq!(
                norm_case_key("\\\\SRV\\share\\Dir\\"),
                "\\\\srv\\share\\dir"
            );
        }
    }

    /// Python 测试直译：tests/test_similarity.py::TestAlign
    mod test_align {
        use super::*;

        #[test]
        fn quick_align_finds_shift() {
            let fa: Vec<FrameHash> = (0..20).map(|t| f(t as f64, 0b1111_0000)).collect();
            let fb: Vec<FrameHash> = (0..20).map(|t| f(t as f64 + 3.0, 0b1111_0000)).collect();
            let r = align(&[fa], &[fb], 3.0, 20.0, 23.0, true, &NORMAL).unwrap();
            assert_eq!(r.delta, 3.0);
            assert_eq!(r.n_bins, 1);
        }

        #[test]
        fn quick_align_unmatchable_returns_none() {
            let fa: Vec<FrameHash> = (0..20).map(|t| f(t as f64, 0)).collect();
            let fb: Vec<FrameHash> = (0..20).map(|t| f(t as f64, FULL)).collect();
            assert!(align(&[fa], &[fb], 0.0, 20.0, 20.0, true, &NORMAL).is_none());
        }

        #[test]
        fn full_align_multi_bin_shift() {
            let fa: Vec<FrameHash> = (0..200).map(|t| f(t as f64, t as u64)).collect();
            let fb: Vec<FrameHash> = (0..200).map(|t| f(t as f64 + 5.0, t as u64)).collect();
            let r = align(&[fa], &[fb], 5.0, 200.0, 205.0, false, &NORMAL).unwrap();
            assert_eq!(r.delta, 5.0);
        }

        #[test]
        fn empty_segments_return_none() {
            assert!(
                align(
                    &[vec![]],
                    &[vec![f(0.0, 1)]],
                    0.0,
                    10.0,
                    0.0,
                    false,
                    &NORMAL
                )
                .is_none()
            );
        }
    }

    // ── fingerprint_windows（mock runner） ────────────────────────
    //
    // Python 参考测试：tests/test_fingerprint_thumb.py::TestFingerprintWindows（monkeypatch run_subprocess_with_cancel）
    mod test_fingerprint_windows {
        use super::*;

        /// Python 对位 tests/test_fingerprint_thumb.py::_gray_raw：n 帧非平坦灰度 raw。
        fn gray_raw(n: usize) -> Vec<u8> {
            let mut out = Vec::with_capacity(n * FRAME_BYTES);
            for k in 0..n {
                let mut frame = Vec::with_capacity(FRAME_BYTES);
                frame.extend(vec![(k % 251 + 1) as u8; 9]);
                frame.extend(vec![(k % 249 + 2) as u8; 8]);
                frame.extend(vec![0x10u8; FRAME_BYTES - 17]);
                out.extend_from_slice(&frame);
            }
            out
        }

        /// 捕获每次调用的 (args, timeout)；可选在第 n 次调用置取消标志。
        struct CaptureRunner {
            raw: Vec<u8>,
            calls: RefCell<Vec<(Vec<String>, f64)>>,
            cancel_on_call: Option<usize>,
            stop: Arc<AtomicCancel>,
        }

        impl FrameRunner for CaptureRunner {
            fn run(
                &self,
                args: &[String],
                timeout_secs: f64,
                _cancel: &dyn CancelFlag,
            ) -> Result<Vec<u8>, RunnerError> {
                self.calls.borrow_mut().push((args.to_vec(), timeout_secs));
                if let Some(n) = self.cancel_on_call
                    && self.calls.borrow().len() == n
                {
                    self.stop.cancel();
                }
                Ok(self.raw.clone())
            }
        }

        const VF: &str = "fps=1,scale=9:8,format=gray";

        #[test]
        fn short_video_full_decode() {
            let runner = CaptureRunner {
                raw: gray_raw(30),
                calls: RefCell::new(Vec::new()),
                cancel_on_call: None,
                stop: Arc::new(AtomicCancel::new()),
            };
            let stop = Arc::new(AtomicCancel::new());
            let frames = fingerprint_windows(
                &runner,
                "v.ts",
                100.0,
                &[0, 1, 2, 3, 4],
                stop.as_ref(),
                &NORMAL,
            )
            .unwrap();
            let calls = runner.calls.borrow();
            assert_eq!(calls.len(), 1);
            // B 层契约：与 Python argv（去掉 argv[0]=ffmpeg 路径）逐参数 diff
            assert_eq!(
                calls[0].0,
                [
                    "-y", "-i", "v.ts", "-vf", VF, "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"
                ]
            );
            assert_eq!(calls[0].1, FULL_TIMEOUT);
            // Python 对位 assertEqual(list(frames.keys()), [0])
            assert_eq!(frames.keys().copied().collect::<Vec<_>>(), [0]);
            // Python 对位 assertEqual(frames[0][0], (0.0, ...))
            assert_eq!(frames.get(&0).unwrap()[0].0, 0.0);
        }

        #[test]
        fn long_video_windows() {
            let runner = CaptureRunner {
                raw: gray_raw(30),
                calls: RefCell::new(Vec::new()),
                cancel_on_call: None,
                stop: Arc::new(AtomicCancel::new()),
            };
            let stop = Arc::new(AtomicCancel::new());
            let frames = fingerprint_windows(
                &runner,
                "v.ts",
                2000.0,
                &[0, 1, 2, 3, 4],
                stop.as_ref(),
                &NORMAL,
            )
            .unwrap();
            let calls = runner.calls.borrow();
            assert_eq!(calls.len(), 5);
            // 位置字符串字面量 = Python f"{WINDOW_POS[i] * 2000.0:.3f}"
            let pos_strs = ["40.000", "500.000", "1000.000", "1500.000", "1840.000"];
            for (i, (args, timeout)) in calls.iter().enumerate() {
                let pos = WINDOW_POS[i] * 2000.0;
                assert_eq!(timeout, &WINDOW_TIMEOUT);
                assert_eq!(
                    *args,
                    [
                        "-y",
                        "-ss",
                        pos_strs[i],
                        "-i",
                        "v.ts",
                        "-t",
                        "30.000",
                        "-vf",
                        VF,
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "gray",
                        "pipe:1"
                    ]
                );
                // Python 对位 assertEqual(cmd[cmd.index("-ss") + 1], f"{pos:.3f}")
                assert_eq!(args[2], format!("{pos:.3}"));
                // Python 对位 assertLess(cmd.index("-ss"), cmd.index("-i"))——全量参数断言已覆盖顺序
                assert_eq!(frames.get(&i).unwrap()[0].0, pos);
            }
        }

        /// Python 对位 test_ts_long_video_same_windows_as_other_containers（取窗口 2 单抽）。
        #[test]
        fn ts_long_video_same_windows_as_other_containers() {
            let runner = CaptureRunner {
                raw: gray_raw(30),
                calls: RefCell::new(Vec::new()),
                cancel_on_call: None,
                stop: Arc::new(AtomicCancel::new()),
            };
            let stop = Arc::new(AtomicCancel::new());
            fingerprint_windows(&runner, "v.ts", 2000.0, &[2], stop.as_ref(), &NORMAL).unwrap();
            let calls = runner.calls.borrow();
            assert_eq!(calls.len(), 1);
            let pos = WINDOW_POS[2] * 2000.0;
            assert_eq!(calls[0].0[2], format!("{pos:.3}"));
        }

        /// Rust 侧补充语义锁定：循环前已取消 → 一次都不抽（Python `stop_event.is_set()` 对位）。
        #[test]
        fn cancel_before_loop_yields_empty() {
            let runner = CaptureRunner {
                raw: gray_raw(5),
                calls: RefCell::new(Vec::new()),
                cancel_on_call: None,
                stop: Arc::new(AtomicCancel::new()),
            };
            let stop = Arc::new(AtomicCancel::new());
            stop.cancel();
            let frames = fingerprint_windows(
                &runner,
                "v.ts",
                2000.0,
                &[0, 1, 2, 3, 4],
                stop.as_ref(),
                &NORMAL,
            )
            .unwrap();
            assert!(frames.is_empty());
            assert!(runner.calls.borrow().is_empty());
        }

        /// Rust 侧补充语义锁定：中途取消 → 已完成窗口保留，后续 break。
        #[test]
        fn cancel_mid_loop_keeps_finished_windows() {
            let stop = Arc::new(AtomicCancel::new());
            let runner = CaptureRunner {
                raw: gray_raw(5),
                calls: RefCell::new(Vec::new()),
                cancel_on_call: Some(1),
                stop: stop.clone(),
            };
            let frames = fingerprint_windows(
                &runner,
                "v.ts",
                2000.0,
                &[0, 1, 2, 3, 4],
                stop.as_ref(),
                &NORMAL,
            )
            .unwrap();
            assert_eq!(runner.calls.borrow().len(), 1);
            assert_eq!(frames.keys().copied().collect::<Vec<_>>(), [0]);
        }
    }
}
