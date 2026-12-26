//! similar — 第二阶段去重编排：时长预筛 → 分阶段指纹 → 匹配聚组 → 终验 → 输出。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

use hammy_engine::similarity::{
    aspect_ratio, cluster_groups, fingerprint_windows, match_pair, scan_mode, AlignResult,
    AtomicCancel, CancelFlag, FrameHash, FrameRunner, RunnerError, ScanMeta, ScanMode, ASPECT_TOL,
    FAST,
};
use hammy_engine::subprocess::run_subprocess_with_cancel;
use hammy_engine::utils::{normcase_normpath, path_stat};

use crate::services::constants::PROBE_POOL_WORKERS;
use crate::services::discovery;
use crate::services::events::push_event;
use crate::services::sqlite_util::{with_db, with_db_tx, CACHE_SCHEMA};
use crate::services::workspace_paths::{cache_db_file, stable_id};

const LOCK_WAIT_TIMEOUT: Duration = Duration::from_secs(10);
const PROGRESS_INTERVAL: Duration = Duration::from_millis(80);

// ═══ FrameRunner 真实现 ══════════════════════════════════════════════

pub struct FfmpegFrameRunner {
    pub ffmpeg: String,
}

impl FrameRunner for FfmpegFrameRunner {
    fn run(
        &self,
        args: &[String],
        timeout_secs: f64,
        cancel: &dyn CancelFlag,
    ) -> Result<Vec<u8>, RunnerError> {
        let mut cmd: Vec<String> = Vec::with_capacity(args.len() + 1);
        cmd.push(self.ffmpeg.clone());
        cmd.extend(args.iter().cloned());
        let (_code, out, _) =
            run_subprocess_with_cancel(&cmd, timeout_secs, cancel).map_err(RunnerError)?;
        Ok(out.unwrap_or_default())
    }
}

// ═══ 进程级状态 ══════════════════════════════════════════════════════

struct SimilarState {
    running: bool,
    stop: Option<Arc<AtomicCancel>>,
}

fn state() -> &'static Mutex<SimilarState> {
    static STATE: OnceLock<Mutex<SimilarState>> = OnceLock::new();
    STATE.get_or_init(|| {
        Mutex::new(SimilarState {
            running: false,
            stop: None,
        })
    })
}

struct ScanGuard;

impl Drop for ScanGuard {
    fn drop(&mut self) {
        let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
        st.running = false;
        st.stop = None;
    }
}

/// 请求中止进行中的相似扫描。
pub fn stop_similar_scan() -> Value {
    let st = state().lock().unwrap_or_else(|e| e.into_inner());
    match st.stop.as_ref() {
        Some(stop) => {
            stop.cancel();
            json!({"ok": true, "stopped": true})
        }
        None => json!({"ok": true, "stopped": false}),
    }
}

// ═══ 进度推送 ════════════════════════════════════════════════════════

struct ProgressEmitter<'a> {
    stop: &'a Arc<AtomicCancel>,
    last_push: Mutex<Option<Instant>>,
}

impl<'a> ProgressEmitter<'a> {
    fn new(stop: &'a Arc<AtomicCancel>) -> Self {
        Self {
            stop,
            last_push: Mutex::new(None),
        }
    }

    fn emit(&self, stage: &str, cur: usize, total: usize, force: bool) {
        if self.stop.is_cancelled() {
            return;
        }
        let now = Instant::now();
        {
            let mut last = self.last_push.lock().unwrap_or_else(|e| e.into_inner());
            if !force
                && cur < total
                && last.is_some_and(|t| now.duration_since(t) < PROGRESS_INTERVAL)
            {
                return;
            }
            *last = Some(now);
        }
        push_event(
            "similarScanProgress",
            &[json!({"stage": stage, "cur": cur, "total": total})],
        );
    }
}

// ═══ 元数据 ══════════════════════════════════════════════════════════

#[derive(Debug, Clone)]
struct Meta {
    duration: f64,
    size: i64,
    resolution: String,
    codec: String,
    audio_codec: String,
    has_audio: bool,
}

impl Meta {
    fn from_probe(info: &Value) -> Option<Self> {
        let duration = info.get("duration").and_then(Value::as_f64)?;
        if duration == 0.0 {
            return None;
        }
        Some(Self {
            duration,
            size: info.get("size").and_then(Value::as_i64).unwrap_or(0),
            resolution: info
                .get("resolution")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            codec: info
                .get("codec")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            audio_codec: info
                .get("audio_codec")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            has_audio: info
                .get("has_audio")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        })
    }

    fn scan_meta(&self) -> ScanMeta {
        ScanMeta::new(
            &self.resolution,
            &self.codec,
            self.size,
            self.duration,
            self.has_audio,
        )
    }
}

// ═══ 主入口 ══════════════════════════════════════════════════════════

/// 第二阶段去重。
pub fn find_similar_versions(
    mode: &str,
    runner: Arc<dyn FrameRunner + Send + Sync>,
) -> Result<Value, String> {
    let mode_cfg: &ScanMode = scan_mode(mode).unwrap_or(&FAST);
    let stop = Arc::new(AtomicCancel::new());
    let deadline = Instant::now() + LOCK_WAIT_TIMEOUT;

    loop {
        let cancelled_holder = {
            let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
            if !st.running {
                st.running = true;
                st.stop = Some(Arc::clone(&stop));
                None
            } else {
                Some(st.stop.as_ref().is_some_and(|ev| ev.is_cancelled()))
            }
        };
        match cancelled_holder {
            None => break,
            Some(false) => return Ok(json!({"busy": true, "error": "已有相似扫描正在进行"})),
            Some(true) => {
                if Instant::now() >= deadline {
                    return Ok(json!({"busy": true, "error": "上一次扫描仍在收尾中，请稍候"}));
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }

    let _guard = ScanGuard;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        scan_inner(mode, mode_cfg, runner, &stop)
    }));

    match result {
        Ok(r) => r,
        Err(_) => Err("相似扫描内部错误（panic）".to_string()),
    }
}

fn flush_similar_cache(
    db: &std::path::Path,
    new_fps: &HashMap<String, Value>,
    cache_keys: &HashSet<String>,
    allow_prune: bool,
) -> Result<(), String> {
    if new_fps.is_empty() && !(allow_prune && db.exists() && !cache_keys.is_empty()) {
        return Ok(());
    }
    with_db_tx(db, CACHE_SCHEMA, true, |tx| {
        if allow_prune && !cache_keys.is_empty() {
            let stale: Vec<String> = {
                let mut stmt = tx.prepare("SELECT path_key FROM similar_cache")?;
                let res = stmt
                    .query_map([], |r| r.get::<_, String>(0))?
                    .collect::<rusqlite::Result<Vec<_>>>()?
                    .into_iter()
                    .filter(|k| !cache_keys.contains(k))
                    .collect();
                res
            };
            if !stale.is_empty() {
                let mut del = tx.prepare("DELETE FROM similar_cache WHERE path_key = ?1")?;
                for k in &stale {
                    del.execute([k])?;
                }
            }
        }
        if !new_fps.is_empty() {
            let mut ins = tx.prepare(
                "INSERT OR REPLACE INTO similar_cache (path_key, mode, mtime, size, windows_json)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )?;
            for (k, v) in new_fps {
                let mode_s = v.get("mode").and_then(Value::as_str).unwrap_or("");
                let mtime = v.get("mtime").and_then(Value::as_i64).unwrap_or(0);
                let size = v.get("size").and_then(Value::as_i64).unwrap_or(0);
                let win_json = serde_json::to_string(v.get("windows").unwrap_or(&json!({})))
                    .unwrap_or_else(|_| "{}".to_string());
                ins.execute(rusqlite::params![k, mode_s, mtime, size, win_json])?;
            }
        }
        Ok(())
    })
    .map_err(|e| format!("指纹缓存写入失败: {e}"))
}

fn scan_inner(
    mode_name: &str,
    mode_cfg: &ScanMode,
    runner: Arc<dyn FrameRunner + Send + Sync>,
    stop: &Arc<AtomicCancel>,
) -> Result<Value, String> {
    let progress = ProgressEmitter::new(stop);
    let paths = discovery::collect_all();
    let cache_keys: HashSet<String> = paths.iter().map(|p| normcase_normpath(p)).collect();
    let done = discovery::processed_paths();
    let total_paths = paths.len();

    if total_paths > 0 {
        progress.emit("probe", 0, total_paths, true);
    }
    let probe_done = AtomicUsize::new(0);
    let infos = parallel_map(&paths, PROBE_POOL_WORKERS, |p| {
        if stop.is_cancelled() {
            return Ok(json!({}));
        }
        let info = discovery::probe_video_cancellable(p, stop.as_ref());
        let cur = probe_done.fetch_add(1, Ordering::Relaxed) + 1;
        progress.emit("probe", cur, total_paths, false);
        Ok(info)
    })?;
    if stop.is_cancelled() {
        return Ok(json!({"groups": []}));
    }
    discovery::prune_probe_cache(&paths).map_err(|e| e.to_string())?;

    let mut order: Vec<String> = Vec::new();
    let mut metas: HashMap<String, Meta> = HashMap::new();
    for (p, info) in paths.iter().zip(infos.iter()) {
        if let Some(m) = Meta::from_probe(info) {
            order.push(p.clone());
            metas.insert(p.clone(), m);
        }
    }
    order.sort_by(|a, b| {
        metas[a]
            .duration
            .partial_cmp(&metas[b].duration)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let aspect: HashMap<String, f64> = order
        .iter()
        .map(|p| (p.clone(), aspect_ratio(&metas[p].resolution)))
        .collect();

    let pairs = similar_pairs(&order, &metas, &aspect, mode_cfg);
    if pairs.is_empty() {
        return Ok(json!({"groups": []}));
    }

    let cand: Vec<String> = {
        let s: BTreeSet<&String> = pairs.iter().flat_map(|(a, b)| [a, b]).collect();
        s.into_iter().cloned().collect()
    };
    let cand_keys: Vec<String> = cand.iter().map(|p| normcase_normpath(p)).collect();
    let mut disk_cache: HashMap<String, Value> = HashMap::new();
    let db = cache_db_file();
    if db.exists() && !cand_keys.is_empty() {
        let _ = with_db(&db, CACHE_SCHEMA, true, |conn| {
            let mut stmt = conn.prepare(
                "SELECT mtime, size, windows_json FROM similar_cache WHERE mode = ?1 AND path_key = ?2",
            )?;
            for k in &cand_keys {
                let mut rows = stmt.query(rusqlite::params![mode_name, k])?;
                if let Some(r) = rows.next()? {
                    let mtime: i64 = r.get(0)?;
                    let size: i64 = r.get(1)?;
                    let windows_json: String = r.get(2)?;
                    if let Ok(windows) = serde_json::from_str::<Value>(&windows_json) {
                        disk_cache.insert(
                            k.clone(),
                            json!({
                                "mtime": mtime,
                                "size": size,
                                "windows": windows,
                            }),
                        );
                    }
                }
            }
            Ok(())
        });
    }

    let gfp = FpCache {
        cache: disk_cache,
        live: Mutex::new(LiveState {
            session: HashMap::new(),
            new_fps: HashMap::new(),
        }),
        runner,
        stop,
        mode_cfg,
        mode_name,
    };

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8);

    let out = (|| -> Result<Value, String> {
        // 阶段 1：并行抽粗筛窗/点
        let total_p1 = cand.len();
        progress.emit("phase1", 0, total_p1, true);
        let p1_done = AtomicUsize::new(0);
        let fps1: HashMap<String, BTreeMap<usize, Vec<FrameHash>>> =
            parallel_map(&cand, workers, |p| {
                let res = gfp.get_fp(p, metas[p].duration, mode_cfg.phase1_windows)?;
                let cur = p1_done.fetch_add(1, Ordering::Relaxed) + 1;
                progress.emit("phase1", cur, total_p1, false);
                Ok(res)
            })?
            .into_iter()
            .zip(cand.iter())
            .map(|(v, p)| (p.clone(), v))
            .collect();

        if stop.is_cancelled() {
            return Ok(json!({"groups": []}));
        }

        let mut surv: HashSet<String> = HashSet::new();
        for (a, b) in &pairs {
            let da = metas[a].duration;
            let db_dur = metas[b].duration;
            if match_pair(&fps1[a], &fps1[b], da, db_dur, mode_cfg, true).is_some() {
                surv.insert(a.clone());
                surv.insert(b.clone());
            }
        }

        // 阶段 2：存活者并行补全窗/点细比对
        let mut fpsf: HashMap<String, BTreeMap<usize, Vec<FrameHash>>> = HashMap::new();
        let mut accepted: Vec<(String, String, AlignResult)> = Vec::new();
        let mut full_edges: HashMap<(String, String), AlignResult> = HashMap::new();
        if !surv.is_empty() {
            let sorted_surv: Vec<String> = {
                let s: BTreeSet<&String> = surv.iter().collect();
                s.into_iter().cloned().collect()
            };
            let total_p2 = sorted_surv.len();
            progress.emit("phase2", 0, total_p2, true);
            let p2_done = AtomicUsize::new(0);
            fpsf = parallel_map(&sorted_surv, workers, |p| {
                let res = gfp.get_fp(p, metas[p].duration, mode_cfg.windows)?;
                let cur = p2_done.fetch_add(1, Ordering::Relaxed) + 1;
                progress.emit("phase2", cur, total_p2, false);
                Ok(res)
            })?
            .into_iter()
            .zip(sorted_surv.iter())
            .map(|(v, p)| (p.clone(), v))
            .collect();

            if stop.is_cancelled() {
                return Ok(json!({"groups": []}));
            }

            for (a, b) in &pairs {
                if !surv.contains(a) || !surv.contains(b) {
                    continue;
                }
                let da = metas[a].duration;
                let db_dur = metas[b].duration;
                let Some(r2) = match_pair(&fpsf[a], &fpsf[b], da, db_dur, mode_cfg, false) else {
                    continue;
                };
                accepted.push((a.clone(), b.clone(), r2.clone()));
                full_edges.insert(edge_key(a, b), r2);
            }
        }

        if accepted.is_empty() {
            return Ok(json!({"groups": []}));
        }
        progress.emit("finalize", 0, 0, true);
        Ok(json!({
            "groups": finalize(&metas, &cand, &accepted, &fps1, &fpsf, mode_cfg, &full_edges, &done)
        }))
    })();

    let new_fps = gfp
        .live
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .new_fps
        .clone();
    let flush_res = flush_similar_cache(&db, &new_fps, &cache_keys, !stop.is_cancelled());
    if out.is_ok() {
        flush_res?;
    }
    out
}

// ═══ 指纹缓存 ════════════════════════════════════════════════════════

struct FpCache<'a> {
    cache: HashMap<String, Value>,
    live: Mutex<LiveState>,
    runner: Arc<dyn FrameRunner + Send + Sync>,
    stop: &'a Arc<AtomicCancel>,
    mode_cfg: &'a ScanMode,
    mode_name: &'a str,
}

struct LiveState {
    session: HashMap<String, BTreeMap<usize, Vec<FrameHash>>>,
    new_fps: HashMap<String, Value>,
}

impl FpCache<'_> {
    fn get_fp(
        &self,
        p: &str,
        duration: f64,
        idxs: &[usize],
    ) -> Result<BTreeMap<usize, Vec<FrameHash>>, String> {
        let key = normcase_normpath(p);
        let (mtime, size, stat_ok) = match path_stat(p) {
            Ok(m) => (
                m.modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0),
                m.len() as i64,
                true,
            ),
            Err(_) => (0, 0, false),
        };
        let ent = if stat_ok { self.cache.get(&key) } else { None };
        let ent_ok = ent
            .map(|e| {
                !e.is_null()
                    && e.get("mtime").and_then(Value::as_i64) == Some(mtime)
                    && e.get("size").and_then(Value::as_i64) == Some(size)
            })
            .unwrap_or(false);
        let mut have: BTreeMap<usize, Vec<FrameHash>> = self
            .live
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .session
            .get(&key)
            .cloned()
            .unwrap_or_default();
        if ent_ok {
            if let Some(windows) = ent
                .and_then(|e| e.get("windows"))
                .and_then(Value::as_object)
            {
                for (k, v) in windows {
                    if let Ok(i) = k.parse::<usize>() {
                        have.entry(i).or_insert_with(|| windows_from_json(v));
                    }
                }
            }
        }
        let need: Vec<usize> = idxs.to_vec();
        let miss: Vec<usize> = need
            .iter()
            .filter(|i| !have.contains_key(i))
            .copied()
            .collect();
        if !miss.is_empty() && !self.stop.is_cancelled() {
            let frames = fingerprint_windows(
                self.runner.as_ref(),
                p,
                duration,
                &miss,
                self.stop.as_ref(),
                self.mode_cfg,
            )
            .map_err(|e| e.to_string())?;
            if self.stop.is_cancelled() {
                return Ok(BTreeMap::new());
            }
            let mut live = self.live.lock().unwrap_or_else(|e| e.into_inner());
            live.session
                .entry(key.clone())
                .or_default()
                .extend(frames.iter().map(|(i, v)| (*i, v.clone())));
            for (i, v) in &frames {
                have.insert(*i, v.clone());
            }
            if stat_ok {
                let windows: Map<String, Value> = have
                    .iter()
                    .map(|(i, v)| (i.to_string(), windows_to_json(v)))
                    .collect();
                live.new_fps.insert(
                    key,
                    json!({
                        "mode": self.mode_name,
                        "mtime": mtime,
                        "size": size,
                        "windows": Value::Object(windows),
                    }),
                );
            }
        }
        Ok(need
            .iter()
            .map(|i| (*i, have.get(i).cloned().unwrap_or_default()))
            .collect())
    }
}

// ═══ 预筛 ════════════════════════════════════════════════════════════

fn similar_pairs(
    order: &[String],
    metas: &HashMap<String, Meta>,
    aspect: &HashMap<String, f64>,
    mode_cfg: &ScanMode,
) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for i in 0..order.len() {
        let tol = mode_cfg.dur_tol_for(metas[&order[i]].duration);
        for j in (i + 1)..order.len() {
            if metas[&order[j]].duration - metas[&order[i]].duration > tol {
                break;
            }
            if mode_cfg.check_aspect
                && (aspect[&order[i]] - aspect[&order[j]]).abs() > ASPECT_TOL
            {
                continue;
            }
            pairs.push((order[i].clone(), order[j].clone()));
        }
    }
    pairs
}

// ═══ 终验与聚组输出 ══════════════════════════════════════════════════

#[allow(clippy::too_many_arguments)]
fn finalize(
    metas: &HashMap<String, Meta>,
    cand: &[String],
    accepted: &[(String, String, AlignResult)],
    fps1: &HashMap<String, BTreeMap<usize, Vec<FrameHash>>>,
    fpsf: &HashMap<String, BTreeMap<usize, Vec<FrameHash>>>,
    mode_cfg: &ScanMode,
    full_edges: &HashMap<(String, String), AlignResult>,
    preferred: &HashSet<String>,
) -> Vec<Value> {
    let all_fp: HashMap<String, BTreeMap<usize, Vec<FrameHash>>> = cand
        .iter()
        .filter_map(|p| {
            let m = fpsf
                .get(p)
                .filter(|m| !m.is_empty())
                .or_else(|| fps1.get(p).filter(|m| !m.is_empty()))?;
            Some((p.clone(), m.clone()))
        })
        .collect();
    let scan_metas: HashMap<String, ScanMeta> = metas
        .iter()
        .map(|(k, v)| (k.clone(), v.scan_meta()))
        .collect();

    let mut groups_out: Vec<Value> = Vec::new();
    let emit = |groups: &mut Vec<Value>, paths: &[String], keeps: &[String]| {
        if paths.len() < 2 {
            return;
        }
        let items: Vec<Value> = paths
            .iter()
            .map(|p| {
                let m = &metas[p];
                json!({
                    "id": stable_id(p),
                    "path": p,
                    "name": file_name_of(p),
                    "dir": dir_of(p),
                    "size": m.size,
                    "size_str": crate::fmt_size(m.size.max(0) as u64),
                    "resolution": m.resolution,
                    "codec": m.codec,
                    "duration": m.duration,
                    "audio_codec": m.audio_codec,
                    "has_audio": m.has_audio,
                })
            })
            .collect();
        groups.push(json!({
            "items": items,
            "keeps": keeps,
        }));
    };

    for g in cluster_groups(&scan_metas, accepted, Some(preferred)) {
        let members = g.paths;
        let keeps = g.keeps;
        let mut ok_set: HashSet<&String> = keeps.iter().collect();
        for m in &members {
            if ok_set.contains(m) {
                continue;
            }
            if member_aligns(m, &keeps, &all_fp, full_edges, metas, mode_cfg) {
                ok_set.insert(m);
            }
        }
        if ok_set.len() < members.len() {
            let sub_edges: Vec<(String, String, AlignResult)> = accepted
                .iter()
                .filter(|(a, b, _)| ok_set.contains(a) && ok_set.contains(b))
                .cloned()
                .collect();
            for g2 in cluster_groups(&scan_metas, &sub_edges, Some(preferred)) {
                emit(&mut groups_out, &g2.paths, &g2.keeps);
            }
            continue;
        }
        emit(&mut groups_out, &members, &keeps);
    }
    groups_out
}

fn member_aligns(
    m: &str,
    keeps: &[String],
    all_fp: &HashMap<String, BTreeMap<usize, Vec<FrameHash>>>,
    full_edges: &HashMap<(String, String), AlignResult>,
    metas: &HashMap<String, Meta>,
    mode_cfg: &ScanMode,
) -> bool {
    let Some(fm) = all_fp.get(m).filter(|v| v.values().any(|f| !f.is_empty())) else {
        return false;
    };
    for k in keeps {
        if k == m {
            continue;
        }
        let r = match full_edges.get(&edge_key(m, k)) {
            Some(r) => Some(r.clone()),
            None => {
                let Some(fk) = all_fp.get(k).filter(|v| v.values().any(|f| !f.is_empty())) else {
                    continue;
                };
                match_pair(fm, fk, metas[m].duration, metas[k].duration, mode_cfg, false)
            }
        };
        if r.is_some() {
            return true;
        }
    }
    false
}

fn edge_key(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

// ═══ 小工具 ══════════════════════════════════════════════════════════

fn windows_to_json(w: &[FrameHash]) -> Value {
    Value::Array(w.iter().map(|(t, h)| json!([t, h])).collect())
}

fn windows_from_json(v: &Value) -> Vec<FrameHash> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|f| {
                    let arr = f.as_array()?;
                    Some((arr.first()?.as_f64()?, arr.get(1)?.as_u64()?))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn file_name_of(p: &str) -> String {
    std::path::Path::new(p)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| p.to_string())
}

fn dir_of(p: &str) -> String {
    std::path::Path::new(p)
        .parent()
        .map(|d| d.to_string_lossy().to_string())
        .unwrap_or_default()
}

fn parallel_map<T, F>(items: &[String], workers: usize, f: F) -> Result<Vec<T>, String>
where
    F: Fn(&str) -> Result<T, String> + Send + Sync,
    T: Send,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let workers = workers.max(1).min(items.len());
    let chunk = items.len().div_ceil(workers);
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for slice in items.chunks(chunk) {
            let f_ref = &f;
            handles.push(s.spawn(move || {
                let mut out = Vec::with_capacity(slice.len());
                for p in slice {
                    out.push(f_ref(p)?);
                }
                Ok::<Vec<T>, String>(out)
            }));
        }
        let mut result = Vec::with_capacity(items.len());
        for h in handles {
            result.extend(h.join().map_err(|_| "工作线程异常退出".to_string())??);
        }
        Ok(result)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hammy_engine::similarity::{EXTREME, NORMAL};

    #[test]
    fn edge_key_unordered() {
        assert_eq!(edge_key("a", "b"), edge_key("b", "a"));
    }

    #[test]
    fn parallel_map_uneven_chunk_sizes() {
        let items: Vec<String> = (0..9).map(|i| i.to_string()).collect();
        let out = parallel_map(&items, PROBE_POOL_WORKERS, |p| {
            Ok(p.parse::<usize>().unwrap() * 2)
        })
        .unwrap();
        assert_eq!(out, (0..9).map(|i| i * 2).collect::<Vec<_>>());
        assert!(parallel_map::<usize, _>(&[], 8, |_| Ok(0)).unwrap().is_empty());
    }

    #[test]
    fn windows_json_roundtrip() {
        let w: Vec<FrameHash> = vec![(0.5, 12345), (1.0, u64::MAX)];
        let v = windows_to_json(&w);
        assert_eq!(windows_from_json(&v), w);
        assert_eq!(windows_from_json(&json!([[0.5, 1], ["x"], [1.0]])), vec![(0.5, 1)]);
        assert_eq!(windows_from_json(&json!({})), Vec::new());
    }

    #[test]
    fn similar_pairs_respects_check_aspect() {
        let order = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let metas: HashMap<String, Meta> = [
            ("a", 100.0, "1920x1080"),
            ("b", 101.0, "1080x1920"),
            ("c", 130.0, "1920x1080"),
        ]
        .into_iter()
        .map(|(k, d, r)| {
            (
                k.to_string(),
                Meta {
                    duration: d,
                    size: 100,
                    resolution: r.to_string(),
                    codec: "h264".into(),
                    audio_codec: String::new(),
                    has_audio: true,
                },
            )
        })
        .collect();
        let aspect: HashMap<String, f64> = order
            .iter()
            .map(|p| (p.clone(), aspect_ratio(&metas[p].resolution)))
            .collect();
        assert!(similar_pairs(&order, &metas, &aspect, &FAST).is_empty());
        assert!(similar_pairs(&order, &metas, &aspect, &NORMAL).is_empty());
        let ep = similar_pairs(&order, &metas, &aspect, &EXTREME);
        assert!(ep.contains(&("a".into(), "b".into())));
        assert!(ep.contains(&("a".into(), "c".into())));
    }

    #[test]
    fn finalize_omits_singleton_keeps() {
        let metas: HashMap<String, Meta> = ["a", "b", "c", "d"]
            .into_iter()
            .map(|k| {
                (
                    k.to_string(),
                    Meta {
                        duration: 200.0,
                        size: 100,
                        resolution: "1920x1080".into(),
                        codec: "h264".into(),
                        audio_codec: "aac".into(),
                        has_audio: true,
                    },
                )
            })
            .collect();
        let mk = |h: u64| -> BTreeMap<usize, Vec<FrameHash>> {
            (0..5).map(|i| (i, vec![(i as f64, h)])).collect()
        };
        let fps1: HashMap<String, BTreeMap<usize, Vec<FrameHash>>> = [
            ("a".into(), mk(0x0)),
            ("b".into(), BTreeMap::new()),
            ("c".into(), mk(0x1FFF)),
            ("d".into(), mk(0x1FFF)),
        ]
        .into_iter()
        .collect();
        let r = AlignResult { delta: 0.0, matched_bins: 5, n_bins: 5, total: 5 };
        let accepted = vec![
            ("a".into(), "b".into(), r.clone()),
            ("b".into(), "c".into(), r.clone()),
            ("c".into(), "d".into(), r),
        ];
        let pref: HashSet<String> = ["a", "c"].into_iter().map(normcase_normpath).collect();
        let groups = finalize(
            &metas,
            &["a".into(), "b".into(), "c".into(), "d".into()],
            &accepted,
            &fps1,
            &HashMap::new(),
            &FAST,
            &HashMap::new(),
            &pref,
        );
        assert_eq!(groups.len(), 1);
        assert!(groups[0].get("extras").is_none());
        let names: HashSet<&str> = groups[0]["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["c", "d"].into_iter().collect());
    }

    #[test]
    fn meta_from_probe_filters_zero_duration() {
        assert!(Meta::from_probe(&json!({"duration": 0})).is_none());
        assert!(Meta::from_probe(&json!({"duration": 12.5, "size": 100,
            "resolution": "640x360", "codec": "h264", "audio_codec": "aac",
            "has_audio": true}))
        .is_some());
    }
}
