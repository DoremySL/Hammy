//! 同内容不同版本视频比对核心：定点/分窗指纹 + 平移对齐 + 聚组。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use serde::Serialize;

use crate::dedup::file_keep_key;
use crate::env::WEAK_CONTAINER_EXTS;
pub use crate::phash::dhash_gray;

// ═══ 常量 ════════════════════════════════════════════════════════

pub const SAMPLE_POS: [f64; 5] = [0.15, 0.32, 0.50, 0.68, 0.85];
const FAST_FFMPEG_ARGS: [&str; 4] = ["-skip_loop_filter", "all", "-flags2", "fast"];
const FRAME_BYTES: usize = 72;
const WINDOW_TIMEOUT: f64 = 60.0;

pub const ASPECT_TOL: f64 = 0.02;
pub const DHASH_MAX_DIST: u32 = 10;
pub const MIN_MATCHED_WINDOWS: usize = 3;
pub const POINT_PHASE1_DIST: u32 = 14;
pub const POINT_MATCH_DIST: u32 = 12;
pub const POINT_TIGHT_DIST: u32 = 5;

// ═══ 取消与子进程执行器注入 ═════════════════════════════════════════

pub trait CancelFlag: Send + Sync {
    fn is_cancelled(&self) -> bool;
    fn cancel(&self);
}

#[derive(Debug, Default)]
pub struct AtomicCancel(AtomicBool);

impl AtomicCancel {
    pub fn new() -> Self {
        Self(AtomicBool::new(false))
    }

    pub fn cancel(&self) {
        self.0.store(true, AtomicOrdering::Release);
    }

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

impl<T: CancelFlag + ?Sized> CancelFlag for Arc<T> {
    fn is_cancelled(&self) -> bool {
        (**self).is_cancelled()
    }

    fn cancel(&self) {
        (**self).cancel()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("指纹抽帧子进程失败: {0}")]
pub struct RunnerError(pub String);

pub trait FrameRunner {
    fn run(
        &self,
        args: &[String],
        timeout_secs: f64,
        cancel: &dyn CancelFlag,
    ) -> Result<Vec<u8>, RunnerError>;
}

// ═══ 扫描模式 ════════════════════════════════════════════════════

pub type FrameHash = (f64, u64);

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScanMode {
    pub dur_tol: f64,
    pub delta_range: i64,
    pub window_sec: f64,
    pub window_min_match: usize,
    pub windows: &'static [usize],
    pub phase1_windows: &'static [usize],
    pub check_aspect: bool,
    pub tiered_dur_tol: bool,
}

impl ScanMode {
    pub fn dur_tol_for(&self, duration: f64) -> f64 {
        if !self.tiered_dur_tol {
            return self.dur_tol;
        }
        if duration < 60.0 {
            1.0
        } else if duration < 180.0 {
            1.5
        } else {
            self.dur_tol
        }
    }
}

pub const FAST: ScanMode = ScanMode {
    dur_tol: 2.5,
    delta_range: 0,
    window_sec: 0.0,
    window_min_match: 0,
    windows: &[0, 1, 2, 3, 4],
    phase1_windows: &[1, 2],
    check_aspect: true,
    tiered_dur_tol: true,
};
pub const NORMAL: ScanMode = ScanMode {
    dur_tol: 15.0,
    delta_range: 15,
    window_sec: 20.0,
    window_min_match: 5,
    windows: &[0, 1, 2, 3, 4],
    phase1_windows: &[2],
    check_aspect: true,
    tiered_dur_tol: false,
};
pub const EXTREME: ScanMode = ScanMode {
    dur_tol: 35.0,
    delta_range: 35,
    window_sec: 36.0,
    window_min_match: 5,
    windows: &[0, 1, 2, 3, 4],
    phase1_windows: &[2],
    check_aspect: false,
    tiered_dur_tol: false,
};

pub fn scan_mode(key: &str) -> Option<&'static ScanMode> {
    match key {
        "fast" => Some(&FAST),
        "normal" => Some(&NORMAL),
        "extreme" => Some(&EXTREME),
        _ => None,
    }
}

// ═══ 指纹 ════════════════════════════════════════════════════════

fn is_flat(b: &[u8]) -> bool {
    let mut s: [u8; FRAME_BYTES] = b.try_into().expect("frame slice is 72 bytes");
    s.sort_unstable();
    (s[54] as i32 - s[18] as i32) <= 4
}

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

pub fn window_span(duration: f64, idx: usize, mode: &ScanMode) -> (i64, f64) {
    let actual_sec = mode.window_sec.min(duration).min((duration * 0.4).max(4.0));
    let max_pos = (duration - actual_sec).max(0.0);
    let raw_pos = crate::utils::python_round(SAMPLE_POS[idx] * duration - actual_sec * 0.5);
    let cap_pos = crate::utils::python_round(max_pos);
    let pos = raw_pos.min(cap_pos).max(0);
    (pos, actual_sec)
}

/// 抽取指纹帧 [(t, hash)]：FAST 为单帧定点，其余模式为分窗 fps=1。
pub fn fingerprint_windows(
    runner: &dyn FrameRunner,
    path: &str,
    duration: f64,
    idxs: &[usize],
    cancel: &dyn CancelFlag,
    mode: &ScanMode,
) -> Result<BTreeMap<usize, Vec<FrameHash>>, RunnerError> {
    const RAW_OUT: [&str; 5] = ["-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"];

    let long_path = crate::utils::to_long_path(path)
        .to_string_lossy()
        .to_string();
    let point_mode = mode.window_sec <= 0.0;
    let mut result: BTreeMap<usize, Vec<FrameHash>> = BTreeMap::new();

    for &i in idxs {
        if cancel.is_cancelled() {
            break;
        }
        if point_mode {
            let pos = crate::utils::py_round2(SAMPLE_POS[i] * duration);
            let mut args: Vec<String> = vec!["-y".into()];
            args.extend(FAST_FFMPEG_ARGS.iter().map(|s| s.to_string()));
            args.extend([
                "-ss".into(),
                format!("{pos:.3}"),
                "-i".into(),
                long_path.clone(),
                "-frames:v".into(),
                "1".into(),
                "-vf".into(),
                "scale=9:8,format=gray".into(),
            ]);
            args.extend(RAW_OUT.iter().map(|s| s.to_string()));
            let raw = runner.run(&args, WINDOW_TIMEOUT, cancel)?;
            if raw.len() >= FRAME_BYTES && !is_flat(&raw[..FRAME_BYTES]) {
                result.insert(i, vec![(pos, dhash_gray(&raw[..FRAME_BYTES]))]);
            } else {
                result.insert(i, Vec::new());
            }
        } else {
            let (pos, sec) = window_span(duration, i, mode);
            let mut args: Vec<String> = vec!["-y".into()];
            args.extend(FAST_FFMPEG_ARGS.iter().map(|s| s.to_string()));
            args.extend([
                "-ss".into(),
                format!("{:.3}", pos as f64),
                "-i".into(),
                long_path.clone(),
                "-t".into(),
                format!("{sec:.3}"),
                "-vf".into(),
                "fps=1,scale=9:8,format=gray".into(),
            ]);
            args.extend(RAW_OUT.iter().map(|s| s.to_string()));
            let raw = runner.run(&args, WINDOW_TIMEOUT, cancel)?;
            result.insert(i, frames_from_raw(&raw, pos as f64));
        }
    }
    Ok(result)
}

// ═══ 匹配与对齐 ══════════════════════════════════════════════════

#[derive(Debug, Clone, PartialEq)]
pub struct AlignResult {
    pub delta: f64,
    pub matched_bins: usize,
    pub n_bins: usize,
    pub total: usize,
}

fn match_count_map(bin_a: &[FrameHash], b_map: &HashMap<i64, u64>, delta: i64) -> usize {
    if bin_a.is_empty() || b_map.is_empty() {
        return 0;
    }
    let mut count = 0usize;
    for &(t, h) in bin_a {
        if let Some(&hb) = b_map.get(&(crate::utils::python_round(t) + delta))
            && (h ^ hb).count_ones() <= DHASH_MAX_DIST
        {
            count += 1;
        }
    }
    count
}

/// 定点单帧指纹匹配。
pub fn match_points(
    fp_a: &BTreeMap<usize, Vec<FrameHash>>,
    fp_b: &BTreeMap<usize, Vec<FrameHash>>,
    idxs: &[usize],
    quick: bool,
) -> Option<AlignResult> {
    if quick {
        for &i in idxs {
            let (Some(fa), Some(fb)) = (
                fp_a.get(&i).filter(|v| !v.is_empty()),
                fp_b.get(&i).filter(|v| !v.is_empty()),
            ) else {
                continue;
            };
            if (fa[0].1 ^ fb[0].1).count_ones() <= POINT_PHASE1_DIST {
                return Some(AlignResult {
                    delta: 0.0,
                    matched_bins: 1,
                    n_bins: idxs.len(),
                    total: 1,
                });
            }
        }
        return None;
    }
    let mut dists = Vec::new();
    for &i in idxs {
        if let (Some(fa), Some(fb)) = (
            fp_a.get(&i).filter(|v| !v.is_empty()),
            fp_b.get(&i).filter(|v| !v.is_empty()),
        ) {
            dists.push((fa[0].1 ^ fb[0].1).count_ones());
        }
    }
    let hits = dists.iter().filter(|&&d| d <= POINT_MATCH_DIST).count();
    let tight = dists.iter().filter(|&&d| d <= POINT_TIGHT_DIST).count();
    if hits >= MIN_MATCHED_WINDOWS || tight >= 2 {
        return Some(AlignResult {
            delta: 0.0,
            matched_bins: hits,
            n_bins: dists.len(),
            total: hits,
        });
    }
    None
}

/// 分窗整数秒平移对齐。
pub fn align(
    segs_a: &[Vec<FrameHash>],
    segs_b: &[Vec<FrameHash>],
    _delta_dur: f64,
    duration_a: f64,
    duration_b: f64,
    quick: bool,
    mode: &ScanMode,
) -> Option<AlignResult> {
    if segs_a.is_empty()
        || segs_b.is_empty()
        || segs_a.len() != segs_b.len()
        || !segs_a.iter().any(|s| !s.is_empty())
        || !segs_b.iter().any(|s| !s.is_empty())
    {
        return None;
    }
    let n_bins = segs_a.len();
    if !(0..n_bins).any(|i| !segs_a[i].is_empty() && !segs_b[i].is_empty()) {
        return None;
    }

    let thr = if quick {
        let avail = segs_a[0].len().min(segs_b[0].len());
        mode.window_min_match.min(2.max(avail / 2))
    } else {
        let dur_min = if duration_b != 0.0 {
            duration_a.min(duration_b)
        } else {
            duration_a
        };
        mode.window_min_match
            .min(2.max(((dur_min * 0.4) as usize) / 3))
    };

    let maps_b: Vec<HashMap<i64, u64>> = segs_b
        .iter()
        .map(|b| {
            b.iter()
                .map(|&(t, h)| (crate::utils::python_round(t), h))
                .collect()
        })
        .collect();

    let mut best_delta = 0i64;
    let mut best_matched: i64 = -1;
    let mut best_total: i64 = -1;
    for d in -mode.delta_range..=mode.delta_range {
        let mut total: i64 = 0;
        let mut matched: i64 = 0;
        for (a, mb) in segs_a.iter().zip(maps_b.iter()) {
            let c = match_count_map(a, mb, d);
            total += c as i64;
            if c >= thr {
                matched += 1;
            }
        }
        if (matched, total) > (best_matched, best_total) {
            best_delta = d;
            best_matched = matched;
            best_total = total;
        }
    }
    if best_total <= 0 {
        return None;
    }
    let best_matched = best_matched as usize;
    let ok = if quick {
        best_matched >= 1
    } else {
        best_matched >= MIN_MATCHED_WINDOWS
    };
    if !ok {
        return None;
    }
    Some(AlignResult {
        delta: best_delta as f64,
        matched_bins: best_matched,
        n_bins,
        total: best_total as usize,
    })
}

/// 统一比对入口：按模式分派定点匹配或分窗对齐。
pub fn match_pair(
    fp_a: &BTreeMap<usize, Vec<FrameHash>>,
    fp_b: &BTreeMap<usize, Vec<FrameHash>>,
    duration_a: f64,
    duration_b: f64,
    mode: &ScanMode,
    quick: bool,
) -> Option<AlignResult> {
    let idxs = if quick {
        mode.phase1_windows
    } else {
        mode.windows
    };
    if mode.window_sec <= 0.0 {
        return match_points(fp_a, fp_b, idxs, quick);
    }
    let segs_a: Vec<Vec<FrameHash>> = idxs
        .iter()
        .map(|i| fp_a.get(i).cloned().unwrap_or_default())
        .collect();
    let segs_b: Vec<Vec<FrameHash>> = idxs
        .iter()
        .map(|i| fp_b.get(i).cloned().unwrap_or_default())
        .collect();
    align(
        &segs_a,
        &segs_b,
        duration_b - duration_a,
        duration_a,
        duration_b,
        quick,
        mode,
    )
}

// ═══ 聚组与保留 ══════════════════════════════════════════════════

const _CODEC_DEFAULT_FACTOR: f64 = 0.85;
const _RES_TIER_RATIO: f64 = 0.95;

fn res_area(res: &str) -> i64 {
    let mut parts = res.split('x');
    let (Some(w), Some(h), None) = (parts.next(), parts.next(), parts.next()) else {
        return 0;
    };
    match (w.trim().parse::<i64>(), h.trim().parse::<i64>()) {
        (Ok(wv), Ok(hv)) if wv > 0 && hv > 0 => wv * hv,
        _ => 0,
    }
}

pub fn aspect_ratio(res: &str) -> f64 {
    let mut parts = res.split('x');
    let (Some(w), Some(h), None) = (parts.next(), parts.next(), parts.next()) else {
        return 0.0;
    };
    let Some(hv) = h.trim().parse::<f64>().ok().filter(|&v| v != 0.0) else {
        return 0.0;
    };
    w.trim().parse::<f64>().map(|wv| wv / hv).unwrap_or(0.0)
}

fn codec_factor(codec: &str) -> f64 {
    match codec.to_ascii_lowercase().as_str() {
        "av1" => 1.5,
        "hevc" => 1.4,
        "vp9" => 1.25,
        "h264" => 1.0,
        _ => _CODEC_DEFAULT_FACTOR,
    }
}

fn effective_bitrate(meta: &ScanMeta) -> f64 {
    let factor = codec_factor(&meta.codec);
    let size = meta.size as f64;
    if meta.duration > 0.0 {
        (size / meta.duration) * factor
    } else {
        size * factor
    }
}

fn is_standard_container(path: &str) -> bool {
    let ext = Path::new(path)
        .extension()
        .map(|e| format!(".{}", e.to_string_lossy().to_ascii_lowercase()))
        .unwrap_or_default();
    !WEAK_CONTAINER_EXTS.contains(&ext.as_str())
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScanMeta {
    pub resolution: String,
    pub codec: String,
    pub size: i64,
    pub duration: f64,
    pub has_audio: bool,
}

impl ScanMeta {
    pub fn new(
        resolution: impl Into<String>,
        codec: impl Into<String>,
        size: i64,
        duration: f64,
        has_audio: bool,
    ) -> Self {
        Self {
            resolution: resolution.into(),
            codec: codec.into(),
            size,
            duration,
            has_audio,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SimilarGroup {
    pub paths: Vec<String>,
    pub keeps: Vec<String>,
}

fn pick_best_member(members: &[&str], metas: &HashMap<String, ScanMeta>) -> String {
    let audio_pool: Vec<&str> = members
        .iter()
        .copied()
        .filter(|m| metas[*m].has_audio)
        .collect();
    let mut pool: Vec<&str> = if audio_pool.is_empty() {
        members.to_vec()
    } else {
        audio_pool
    };
    let max_area = pool
        .iter()
        .map(|m| res_area(&metas[*m].resolution))
        .max()
        .unwrap_or(0);
    if max_area > 0 {
        let thresh = max_area as f64 * _RES_TIER_RATIO;
        pool.retain(|m| (res_area(&metas[*m].resolution) as f64) >= thresh);
    }

    let mut best = pool[0];
    let mut best_key = (
        u8::from(!is_standard_container(best)),
        -effective_bitrate(&metas[best]),
        file_keep_key(best),
    );
    for &m in &pool[1..] {
        let k = (
            u8::from(!is_standard_container(m)),
            -effective_bitrate(&metas[m]),
            file_keep_key(m),
        );
        let better = if k.0 != best_key.0 {
            k.0 < best_key.0
        } else if k.1 != best_key.1 {
            k.1 < best_key.1
        } else {
            k.2 < best_key.2
        };
        if better {
            best = m;
            best_key = k;
        }
    }
    best.to_string()
}

/// union-find 聚组：preferred 命中全保留，否则按质量与文件优先级选一个。
pub fn cluster_groups(
    metas: &HashMap<String, ScanMeta>,
    accepted: &[(String, String, AlignResult)],
    preferred: Option<&HashSet<String>>,
) -> Vec<SimilarGroup> {
    let mut parent: HashMap<&str, &str> = HashMap::new();

    fn find<'a>(parent: &mut HashMap<&'a str, &'a str>, x: &'a str) -> &'a str {
        parent.entry(x).or_insert(x);
        let mut cur = x;
        loop {
            let p = parent[cur];
            if p == cur {
                return cur;
            }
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

    let mut groups: Vec<(&str, Vec<&str>)> = Vec::new();
    for (a, b, _) in accepted {
        let root = find(&mut parent, a);
        if !groups.iter().any(|(rt, _)| *rt == root) {
            groups.push((root, Vec::new()));
        }
        let members = &mut groups.iter_mut().find(|(rt, _)| *rt == root).unwrap().1;
        if !members.contains(&a.as_str()) {
            members.push(a);
        }
        if !members.contains(&b.as_str()) {
            members.push(b);
        }
    }

    let empty = HashSet::new();
    let pref = preferred.unwrap_or(&empty);
    let mut out = Vec::new();
    for (_root, members) in groups {
        let mut keeps: Vec<String> = members
            .iter()
            .filter(|m| pref.contains(&crate::utils::normcase_normpath(m)))
            .map(|m| m.to_string())
            .collect();
        if keeps.is_empty() {
            keeps.push(pick_best_member(&members, metas));
        }
        out.push(SimilarGroup {
            paths: members.into_iter().map(str::to_string).collect(),
            keeps,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn f(t: f64, h: u64) -> FrameHash {
        (t, h)
    }

    fn mix(t: u64) -> u64 {
        t.wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    const FULL: u64 = u64::MAX;

    #[test]
    fn is_flat_iqr_and_frames_from_raw() {
        assert!(is_flat(&[5u8; 72]));
        assert!(is_flat(&[5u8, 7].repeat(36)));
        let mut dark_with_logo = vec![10u8; 64];
        dark_with_logo.extend(vec![250u8; 8]);
        assert!(is_flat(&dark_with_logo));

        let f1 = [0u8, 100].repeat(36);
        assert!(!is_flat(&f1));
        let mut raw = f1.clone();
        raw.extend_from_slice(&dark_with_logo);
        raw.extend_from_slice(&f1);
        let frames = frames_from_raw(&raw, 10.0);
        assert_eq!(frames.iter().map(|fr| fr.0).collect::<Vec<_>>(), vec![10.0, 12.0]);
    }

    #[test]
    fn match_count_map_cases() {
        let a: Vec<FrameHash> = (0..10).map(|t| f(t as f64, mix(t))).collect();
        let b_map: HashMap<i64, u64> = (0..10).map(|t| (t as i64 + 3, mix(t))).collect();
        assert_eq!(match_count_map(&a, &b_map, 3), 10);
        assert_eq!(match_count_map(&a, &b_map, 0), 0);
        assert_eq!(match_count_map(&[f(0.0, 0)], &[(0, 0b0011)].into_iter().collect(), 0), 1);
        assert_eq!(match_count_map(&[f(0.0, 0)], &[(0, FULL)].into_iter().collect(), 0), 0);
        assert_eq!(match_count_map(&[], &b_map, 0), 0);
    }

    #[test]
    fn match_points_cases() {
        let fa: BTreeMap<usize, Vec<FrameHash>> =
            [(1, vec![f(10.0, 0)]), (2, vec![f(20.0, 0)])].into_iter().collect();
        let fb: BTreeMap<usize, Vec<FrameHash>> =
            [(1, vec![f(10.0, FULL)]), (2, vec![f(20.0, 0x3FF)])].into_iter().collect();
        assert_eq!(match_points(&fa, &fb, &[1, 2], true).unwrap().matched_bins, 1);

        let fb_far: BTreeMap<usize, Vec<FrameHash>> =
            [(1, vec![f(10.0, FULL)]), (2, vec![f(20.0, FULL)])].into_iter().collect();
        assert!(match_points(&fa, &fb_far, &[1, 2], true).is_none());

        let fa5: BTreeMap<usize, Vec<FrameHash>> = (0..5).map(|i| (i, vec![f(i as f64 * 10.0, 0)])).collect();
        let fb3: BTreeMap<usize, Vec<FrameHash>> = [
            (0, vec![f(0.0, 0x3FF)]),
            (1, vec![f(10.0, 0x3FF)]),
            (2, vec![f(20.0, 0x3FF)]),
            (3, vec![f(30.0, FULL)]),
            (4, vec![f(40.0, FULL)]),
        ].into_iter().collect();
        assert_eq!(match_points(&fa5, &fb3, &[0, 1, 2, 3, 4], false).unwrap().matched_bins, 3);

        let fb2: BTreeMap<usize, Vec<FrameHash>> = [
            (0, vec![f(0.0, 0b111)]),
            (1, vec![f(10.0, 0b111)]),
            (2, vec![f(20.0, FULL)]),
            (3, vec![f(30.0, FULL)]),
            (4, vec![f(40.0, FULL)]),
        ].into_iter().collect();
        assert_eq!(match_points(&fa5, &fb2, &[0, 1, 2, 3, 4], false).unwrap().matched_bins, 2);

        let fb_miss: BTreeMap<usize, Vec<FrameHash>> = [
            (0, vec![f(0.0, 0)]),
            (1, vec![f(10.0, 0x3FF)]),
            (2, vec![f(20.0, FULL)]),
            (3, vec![f(30.0, FULL)]),
            (4, vec![f(40.0, FULL)]),
        ].into_iter().collect();
        assert!(match_points(&fa5, &fb_miss, &[0, 1, 2, 3, 4], false).is_none());
    }

    #[test]
    fn align_and_match_pair_cases() {
        let bases = [20u64, 60, 100, 140, 180];
        let wins_a: Vec<Vec<FrameHash>> = bases
            .iter()
            .map(|&b| (0..20).map(|t| f((b + t) as f64, mix(b + t))).collect())
            .collect();
        let wins_b: Vec<Vec<FrameHash>> = bases
            .iter()
            .map(|&b| (0..20).map(|t| f((b + t + 12) as f64, mix(b + t))).collect())
            .collect();
        let r = align(&wins_a, &wins_b, 12.0, 200.0, 212.0, false, &NORMAL).unwrap();
        assert_eq!((r.delta, r.matched_bins), (12.0, 5));

        let rq = align(&wins_a[..1], &wins_b[..1], 12.0, 200.0, 212.0, true, &NORMAL).unwrap();
        assert_eq!(rq.delta, 12.0);
        assert!(align(&[vec![]], &[vec![f(0.0, 1)]], 0.0, 100.0, 100.0, false, &NORMAL).is_none());

        let ma: BTreeMap<usize, Vec<FrameHash>> = wins_a.into_iter().enumerate().collect();
        let mb: BTreeMap<usize, Vec<FrameHash>> = wins_b.into_iter().enumerate().collect();
        assert_eq!(match_pair(&ma, &mb, 200.0, 212.0, &NORMAL, false).unwrap().delta, 12.0);
    }

    #[test]
    fn scan_mode_configs() {
        assert_eq!(FAST.dur_tol_for(30.0), 1.0);
        assert_eq!(FAST.dur_tol_for(120.0), 1.5);
        assert_eq!(FAST.dur_tol_for(180.0), 2.5);
        assert_eq!(NORMAL.dur_tol_for(30.0), 15.0);
        assert_eq!(EXTREME.dur_tol_for(30.0), 35.0);
        assert!(FAST.check_aspect);
        assert!(NORMAL.check_aspect);
        assert!(!EXTREME.check_aspect);
    }

    #[test]
    fn cluster_groups_keep_rules() {
        let r = AlignResult { delta: 0.0, matched_bins: 5, n_bins: 5, total: 25 };

        // 有音频优先 → 像素面积
        let metas: HashMap<String, ScanMeta> = [
            ("silent_4k.mp4", ScanMeta::new("3840x2160", "h264", 1000, 100.0, false)),
            ("land_1080.mp4", ScanMeta::new("1920x1080", "h264", 1000, 100.0, true)),
            ("port_720.mp4", ScanMeta::new("720x1280", "h264", 1000, 100.0, true)),
        ].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let g = cluster_groups(
            &metas,
            &[
                ("silent_4k.mp4".into(), "land_1080.mp4".into(), r.clone()),
                ("land_1080.mp4".into(), "port_720.mp4".into(), r.clone()),
            ],
            None,
        );
        assert_eq!(g[0].keeps, vec!["land_1080.mp4"]);

        // 5% 面积同档 → 标准封装优先
        let metas_c: HashMap<String, ScanMeta> = [
            ("a.ts", ScanMeta::new("1920x1080", "h264", 500, 100.0, true)),
            ("b.mp4", ScanMeta::new("1920x1040", "h264", 200, 100.0, true)),
        ].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let gc = cluster_groups(&metas_c, &[("a.ts".into(), "b.mp4".into(), r.clone())], None);
        assert_eq!(gc[0].keeps, vec!["b.mp4"]);

        // 等效码率优先（忽略时长差）
        let metas_b: HashMap<String, ScanMeta> = [
            ("hq_h264.mp4", ScanMeta::new("1920x1080", "h264", 2000, 120.0, true)),
            ("lq_hevc.mp4", ScanMeta::new("1920x1080", "hevc", 800, 100.0, true)),
        ].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let gb = cluster_groups(&metas_b, &[("hq_h264.mp4".into(), "lq_hevc.mp4".into(), r.clone())], None);
        assert_eq!(gb[0].keeps, vec!["hq_h264.mp4"]);

        // 同规格按 file_keep_key 兜底
        let metas_t: HashMap<String, ScanMeta> = [
            ("a/video (1).mp4", ScanMeta::new("1920x1080", "h264", 1000, 100.0, true)),
            ("z/video.mp4", ScanMeta::new("1920x1080", "h264", 1000, 100.0, true)),
        ].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let gt = cluster_groups(&metas_t, &[("a/video (1).mp4".into(), "z/video.mp4".into(), r)], None);
        assert_eq!(gt[0].keeps, vec!["z/video.mp4"]);
    }

    #[test]
    fn fingerprint_windows_point_and_window_cmds() {
        struct MockRunner {
            calls: RefCell<Vec<Vec<String>>>,
        }
        impl FrameRunner for MockRunner {
            fn run(&self, args: &[String], _t: f64, _c: &dyn CancelFlag) -> Result<Vec<u8>, RunnerError> {
                self.calls.borrow_mut().push(args.to_vec());
                Ok([0u8, 100].repeat(36 * 5))
            }
        }
        let mr = MockRunner { calls: RefCell::new(Vec::new()) };
        let cancel = AtomicCancel::new();
        let out_fast = fingerprint_windows(&mr, "v.mp4", 200.0, &[1, 2], &cancel, &FAST).unwrap();
        assert_eq!(mr.calls.borrow().len(), 2);
        assert!(mr.calls.borrow()[0].contains(&"-skip_loop_filter".to_string()));
        assert!(mr.calls.borrow()[0].contains(&"-frames:v".to_string()));
        assert_eq!(out_fast[&1].len(), 1);

        mr.calls.borrow_mut().clear();
        let out_norm = fingerprint_windows(&mr, "v.mp4", 60.0, &[2], &cancel, &NORMAL).unwrap();
        let cmd = &mr.calls.borrow()[0];
        assert!(cmd.contains(&"-ss".to_string()));
        assert!(cmd.contains(&"-t".to_string()));
        assert_eq!(out_norm[&2].len(), 5);
    }
}
