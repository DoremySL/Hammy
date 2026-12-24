//! similar — 第二阶段去重编排：时长预筛 → 分阶段指纹 → 对齐聚组 → 终验 → 重聚输出
//!（Python `sources.py` 的 find_similar_versions 段对位）。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::{json, Map, Value};

use hammy_engine::similarity::{
    align, aspect_ratio, cluster_groups, fingerprint_windows, pre_dist, scan_mode, AlignResult,
    AtomicCancel, CancelFlag, FrameHash, FrameRunner, RunnerError, ScanMeta, ScanMode, ASPECT_TOL,
    FAST, PHASE1_WINDOW, PRE_FILTER_DIST,
};
use hammy_engine::subprocess::run_subprocess_with_cancel;
use hammy_engine::utils::{normcase_normpath, path_stat};

use crate::services::constants::PROBE_POOL_WORKERS;
use crate::services::discovery;
use crate::services::sqlite_util::{with_db, with_db_tx, CACHE_SCHEMA};
use crate::services::workspace_paths::{cache_db_file, stable_id};

// ═══ FrameRunner 真实现 ══════════════════════════════════════════════

/// 生产用抽帧执行器：argv 前拼 ffmpeg 路径后走引擎子进程原语（Python 对位 `video.run_subprocess_with_cancel`）。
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
        // Python 对位 `stdout or b""`：取消/超时 → 空输出 → 空 bin
        Ok(out.unwrap_or_default())
    }
}

// ═══ 进程级状态（Python `_similar_lock`/`_similar_stop` 对位） ════════

struct SimilarState {
    /// 非阻塞获取的运行锁（busy 判定）
    lock: Mutex<()>,
    /// 当前相似扫描的取消标志；None = 无扫描
    stop: Mutex<Option<Arc<AtomicCancel>>>,
}

fn state() -> &'static SimilarState {
    static STATE: OnceLock<SimilarState> = OnceLock::new();
    STATE.get_or_init(|| SimilarState {
        lock: Mutex::new(()),
        stop: Mutex::new(None),
    })
}

/// 请求中止进行中的相似扫描（不取锁，扫描中被调用才能生效）。
pub fn stop_similar_scan() -> Value {
    let slot = state().stop.lock().unwrap_or_else(|e| e.into_inner());
    match slot.as_ref() {
        Some(stop) => {
            stop.cancel();
            json!({"ok": true, "stopped": true})
        }
        None => json!({"ok": true, "stopped": false}),
    }
}

// ═══ 元数据 ══════════════════════════════════════════════════════════

/// 探针结果的本地元数据视图（Python `metas` dict 的值形态）。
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
        ScanMeta::new(&self.resolution, &self.codec, self.size, self.duration)
    }
}

// ═══ 主入口 ══════════════════════════════════════════════════════════

/// 第二阶段去重（Python `find_similar_versions(mode="fast")` 对位）。
pub fn find_similar_versions(
    mode: &str,
    runner: Arc<dyn FrameRunner + Send + Sync>,
) -> Result<Value, String> {
    // Python: SCAN_MODES.get(mode) or sim.FAST
    let mode_cfg: &ScanMode = scan_mode(mode).unwrap_or(&FAST);

    // 非阻塞取运行锁（Python `_similar_lock.acquire(blocking=False)`）
    let Ok(_guard) = state().lock.try_lock().map_err(|_| ()) else {
        return Ok(json!({"busy": true, "error": "已有相似扫描正在进行"}));
    };

    let stop = Arc::new(AtomicCancel::new());
    *state().stop.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&stop));

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        scan_inner(mode, mode_cfg, runner, &stop)
    }));
    // finally：清取消槽（Python `_similar_stop = None`）
    *state().stop.lock().unwrap_or_else(|e| e.into_inner()) = None;

    match result {
        Ok(r) => r,
        Err(_) => Err("相似扫描内部错误（panic）".to_string()),
    }
}

fn scan_inner(
    mode_name: &str,
    mode_cfg: &ScanMode,
    runner: Arc<dyn FrameRunner + Send + Sync>,
    stop: &Arc<AtomicCancel>,
) -> Result<Value, String> {
    let paths = discovery::collect_all();
    let done = discovery::processed_paths();

    // 并行探针（保持输入序）
    let infos = parallel_map(&paths, PROBE_POOL_WORKERS, |p| {
        if stop.is_cancelled() {
            return Ok(json!({}));
        }
        Ok(discovery::probe_video(p))
    })?;
    if stop.is_cancelled() {
        return Ok(json!({"groups": []}));
    }
    // Python: discovery.prune_probe_cache(paths) 无 try 包裹（落盘失败上抛）
    discovery::prune_probe_cache(&paths).map_err(|e| e.to_string())?;

    let mut order: Vec<String> = Vec::new();
    let mut metas: HashMap<String, Meta> = HashMap::new();
    for (p, info) in paths.iter().zip(infos.iter()) {
        if let Some(m) = Meta::from_probe(info) {
            order.push(p.clone());
            metas.insert(p.clone(), m);
        }
    }
    // Python `sorted(metas, key=lambda p: metas[p]["duration"])`：稳定升序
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
                "SELECT mode, mtime, size, windows_json FROM similar_cache WHERE path_key = ?1",
            )?;
            for k in &cand_keys {
                let mut rows = stmt.query([k])?;
                if let Some(r) = rows.next()? {
                    let mode: String = r.get(0)?;
                    let mtime: i64 = r.get(1)?;
                    let size: i64 = r.get(2)?;
                    let windows_json: String = r.get(3)?;
                    if let Ok(windows) = serde_json::from_str::<Value>(&windows_json) {
                        disk_cache.insert(
                            k.clone(),
                            json!({
                                "mode": mode,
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
    let single: HashSet<&String> = cand
        .iter()
        .filter(|p| metas[*p].duration <= mode_cfg.short_sec)
        .collect();

    // ── 阶段 1：并行抽中间窗粗判；短视频整段一次抽取、直接定案 ──
    let fps1: HashMap<String, BTreeMap<usize, Vec<FrameHash>>> = parallel_map(
        &cand,
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8),
        |p| gfp.get_fp(p, metas[p].duration, &[PHASE1_WINDOW]),
    )?
    .into_iter()
    .zip(cand.iter())
    .map(|(v, p)| (p.clone(), v))
    .collect();

    if stop.is_cancelled() {
        return Ok(json!({"groups": []}));
    }

    let seg1 = |fd: &BTreeMap<usize, Vec<FrameHash>>| -> Vec<FrameHash> {
        // Python `fd.get(PHASE1_WINDOW) or fd.get(0) or []`：空列表也回落
        fd.get(&PHASE1_WINDOW)
            .filter(|v| !v.is_empty())
            .or_else(|| fd.get(&0).filter(|v| !v.is_empty()))
            .cloned()
            .unwrap_or_default()
    };

    let mut accepted: Vec<(String, String, AlignResult)> = Vec::new();
    let mut surv: HashSet<String> = HashSet::new();
    for (a, b) in &pairs {
        let da = metas[a].duration;
        let db = metas[b].duration;
        let fa = seg1(&fps1[a]);
        let fb = seg1(&fps1[b]);
        if fa.is_empty() || fb.is_empty() {
            continue;
        }
        // 帧级预筛：窗中间帧最小汉明超阈值直接剔除
        if pre_dist(&fa, &fb) > PRE_FILTER_DIST {
            continue;
        }
        let Some(r) = align(&[fa], &[fb], db - da, da, db, true, mode_cfg) else {
            continue;
        };
        if single.contains(a) || single.contains(b) {
            accepted.push((a.clone(), b.clone(), r));
            continue;
        }
        surv.insert(a.clone());
        surv.insert(b.clone());
    }

    // ── 阶段 2：存活者并行补全窗细对齐 ──
    let mut fpsf: HashMap<String, BTreeMap<usize, Vec<FrameHash>>> = HashMap::new();
    let mut full_edges: HashMap<(String, String), AlignResult> = HashMap::new();
    if !surv.is_empty() {
        let sorted_surv: Vec<String> = {
            let s: BTreeSet<&String> = surv.iter().collect();
            s.into_iter().cloned().collect()
        };
        fpsf = parallel_map(
            &sorted_surv,
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8),
            |p| gfp.get_fp(p, metas[p].duration, mode_cfg.windows),
        )?
        .into_iter()
        .zip(sorted_surv.iter())
        .map(|(v, p)| (p.clone(), v))
        .collect();
        let windows_by_path: HashMap<&str, Vec<Vec<FrameHash>>> = fpsf
            .iter()
            .map(|(p, m)| (p.as_str(), m.values().cloned().collect()))
            .collect();

        if stop.is_cancelled() {
            return Ok(json!({"groups": []}));
        }

        for (a, b) in &pairs {
            if !surv.contains(a) || !surv.contains(b) {
                continue;
            }
            let da = metas[a].duration;
            let db = metas[b].duration;
            let fa = &windows_by_path[a.as_str()];
            let fb = &windows_by_path[b.as_str()];
            let Some(r2) = align(fa, fb, db - da, da, db, false, mode_cfg) else {
                continue;
            };
            accepted.push((a.clone(), b.clone(), r2.clone()));
            full_edges.insert(edge_key(a, b), r2);
        }
    }

    // ── 指纹缓存写回 ──
    let cache_keys: HashSet<String> = paths.iter().map(|p| normcase_normpath(p)).collect();
    let new_fps = gfp
        .live
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .new_fps
        .clone();
    if db.exists() || !new_fps.is_empty() {
        with_db_tx(&db, CACHE_SCHEMA, true, |tx| {
            if !cache_keys.is_empty() {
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
                for (k, v) in &new_fps {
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
        .map_err(|e| format!("指纹缓存写入失败: {e}"))?;
    }

    if accepted.is_empty() {
        return Ok(json!({"groups": []}));
    }
    Ok(json!({
        "groups": finalize(&metas, &cand, &accepted, &fps1, &fpsf, mode_cfg, &full_edges, &done)
    }))
}

// ═══ 指纹缓存（Python `get_fp` 对位） ════════════════════════════════

struct FpCache<'a> {
    cache: HashMap<String, Value>,
    /// 会话已抽窗口 + 待写回（get_fp 分段加锁：慢速抽帧在锁外，互斥区只覆盖 map 读写）
    live: Mutex<LiveState>,
    runner: Arc<dyn FrameRunner + Send + Sync>,
    stop: &'a Arc<AtomicCancel>,
    mode_cfg: &'a ScanMode,
    /// 原始 mode 字符串（Python 以它作为缓存条目的 mode 键值）
    mode_name: &'a str,
}

/// get_fp 互斥区承载的可变状态。
struct LiveState {
    session: HashMap<String, BTreeMap<usize, Vec<FrameHash>>>,
    new_fps: HashMap<String, Value>,
}

impl FpCache<'_> {
    /// 取指纹：磁盘缓存命中 + 会话已抽合并，缺失窗口补抽并记入待写回（抽帧在互斥区外，真并行）。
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
                    && e.get("mode").and_then(Value::as_str) == Some(self.mode_key())
                    && e.get("mtime").and_then(Value::as_i64) == Some(mtime)
                    && e.get("size").and_then(Value::as_i64) == Some(size)
            })
            .unwrap_or(false);
        // Python `have = dict(session.get(key, {}))`（短临界区：仅拷贝本键）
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
                        // Python `have.setdefault(int(k), …)`：会话已有该窗时保留会话值
                        have.entry(i).or_insert_with(|| windows_from_json(v));
                    }
                }
            }
        }
        // Python `need = [0] if duration <= short else idxs`
        let need: Vec<usize> = if duration <= self.mode_cfg.short_sec {
            vec![0]
        } else {
            idxs.to_vec()
        };
        // Python `miss = [i for i in need if not have.get(i)]`：缺失或空窗
        let miss: Vec<usize> = need
            .iter()
            .filter(|i| have.get(i).map(|v| v.is_empty()).unwrap_or(true))
            .copied()
            .collect();
        if !miss.is_empty() && !self.stop.is_cancelled() {
            // 慢速抽帧在互斥区外（parallel_map 的关键并行段）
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
            // 短临界区：会话合并 + 待写回登记（键互不相交，无写冲突）
            let mut live = self.live.lock().unwrap_or_else(|e| e.into_inner());
            live.session
                .entry(key.clone())
                .or_default()
                .extend(frames.iter().map(|(i, v)| (*i, v.clone())));
            for (i, v) in &frames {
                have.insert(*i, v.clone());
            }
            // 从 have（会话已抽+磁盘已有+本次新抽）全量合并，避免阶段 2 补抽覆盖丢弃阶段 1 窗口
            if stat_ok {
                let windows: Map<String, Value> = have
                    .iter()
                    .map(|(i, v)| (i.to_string(), windows_to_json(v)))
                    .collect();
                live.new_fps.insert(
                    key.clone(),
                    json!({
                        "mode": self.mode_key(),
                        "mtime": mtime,
                        "size": size,
                        "windows": Value::Object(windows),
                    }),
                );
            }
        }
        // Python `{i: have.get(i, []) for i in need}`
        let out: BTreeMap<usize, Vec<FrameHash>> = need
            .iter()
            .map(|i| (*i, have.get(i).cloned().unwrap_or_default()))
            .collect();
        Ok(out)
    }

    /// 缓存/回写的 mode 键（Python 以原始 mode 字符串存储）
    fn mode_key(&self) -> &str {
        self.mode_name
    }
}

// ═══ 预筛 ════════════════════════════════════════════════════════════

/// 预筛出待比对对：时长差在容差内且宽高比接近（Python `_similar_pairs` 对位）。
fn similar_pairs(
    order: &[String],
    metas: &HashMap<String, Meta>,
    aspect: &HashMap<String, f64>,
    mode_cfg: &ScanMode,
) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for i in 0..order.len() {
        // 容差按对中较短时长取（order 升序保证 break 剪枝成立）
        let tol = mode_cfg.dur_tol_for(metas[&order[i]].duration);
        for j in (i + 1)..order.len() {
            if metas[&order[j]].duration - metas[&order[i]].duration > tol {
                break;
            }
            if (aspect[&order[i]] - aspect[&order[j]]).abs() > ASPECT_TOL {
                continue;
            }
            pairs.push((order[i].clone(), order[j].clone()));
        }
    }
    pairs
}

// ═══ 终验与聚组输出（Python `_similar_finalize`/`_member_aligns` 对位） ═══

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
    let all_fp: HashMap<String, Vec<Vec<FrameHash>>> = cand
        .iter()
        .filter_map(|p| {
            // Python `fpsf.get(p) or fps1.get(p)`：空 map 也回落
            let m = fpsf
                .get(p)
                .filter(|m| !m.is_empty())
                .or_else(|| fps1.get(p).filter(|m| !m.is_empty()))?;
            Some((p.clone(), m.values().cloned().collect()))
        })
        .collect();
    let scan_metas: HashMap<String, ScanMeta> = metas
        .iter()
        .map(|(k, v)| (k.clone(), v.scan_meta()))
        .collect();

    let mut groups_out: Vec<Value> = Vec::new();
    let emit = |groups: &mut Vec<Value>,
                paths: &[String],
                keeps: &[String],
                extras: Vec<(String, f64)>| {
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
                    "duration": m.duration as i64,
                    "audio_codec": m.audio_codec,
                    "has_audio": m.has_audio,
                })
            })
            .collect();
        // Python extras 原样透传 JSON 对象（插入序可观察）
        let extras_obj: Map<String, Value> =
            extras.into_iter().map(|(k, v)| (k, json!(v))).collect();
        groups.push(json!({
            "items": items,
            "keeps": keeps,
            "extras": Value::Object(extras_obj),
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
            let sub_groups = cluster_groups(&scan_metas, &sub_edges, Some(preferred));
            if !sub_groups.is_empty() {
                let mut covered: HashSet<String> = HashSet::new();
                for g2 in sub_groups {
                    covered.extend(g2.paths.iter().cloned());
                    emit(&mut groups_out, &g2.paths, &g2.keeps, g2.extras.clone());
                }
                for k in &keeps {
                    if !covered.contains(k) {
                        emit(
                            &mut groups_out,
                            std::slice::from_ref(k),
                            std::slice::from_ref(k),
                            vec![(k.clone(), 0.0)],
                        );
                    }
                }
                continue;
            }
        }
        emit(&mut groups_out, &members, &keeps, g.extras.clone());
    }
    groups_out
}

/// 成员 m 与任一保留项实际对齐即视为组内有效（accepted 边直接复用结果）。
fn member_aligns(
    m: &str,
    keeps: &[String],
    all_fp: &HashMap<String, Vec<Vec<FrameHash>>>,
    full_edges: &HashMap<(String, String), AlignResult>,
    metas: &HashMap<String, Meta>,
    mode_cfg: &ScanMode,
) -> bool {
    let Some(fm_windows) = all_fp.get(m).filter(|v| !v.is_empty()) else {
        return false;
    };
    for k in keeps {
        if k == m {
            continue;
        }
        let r = match full_edges.get(&edge_key(m, k)) {
            Some(r) => Some(r.clone()),
            None => {
                let Some(fk_windows) = all_fp.get(k).filter(|v| !v.is_empty()) else {
                    continue;
                };
                align(
                    fm_windows,
                    fk_windows,
                    metas[k].duration - metas[m].duration,
                    metas[m].duration,
                    metas[k].duration,
                    false,
                    mode_cfg,
                )
            }
        };
        if r.is_some() {
            return true;
        }
    }
    false
}

/// 无序边键（Python frozenset((a, b)) 对位：归一化两端顺序）。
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

/// 分块并行 map：连续块分给 workers 线程，按块序拼接（保输入序，Python ThreadPoolExecutor.map 对位）。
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
        // 用 chunks 而非手写下标切分（n 不整除时尾块起点越过 len 会 panic）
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

    #[test]
    fn edge_key_unordered() {
        assert_eq!(edge_key("a", "b"), edge_key("b", "a"));
        assert_eq!(edge_key("a", "b"), ("a".to_string(), "b".to_string()));
    }

    /// 回归：n 不整除时尾块切分不得越界。
    #[test]
    fn parallel_map_uneven_chunk_sizes() {
        let items: Vec<String> = (0..9).map(|i| i.to_string()).collect();
        let out = parallel_map(&items, PROBE_POOL_WORKERS, |p| {
            Ok(p.parse::<usize>().unwrap() * 2)
        })
        .unwrap();
        assert_eq!(out, (0..9).map(|i| i * 2).collect::<Vec<_>>());

        // 其余不整除/整除/单元素档位
        for n in [1usize, 2, 8, 9, 13, 16, 17, 20, 21, 25] {
            let items: Vec<String> = (0..n).map(|i| i.to_string()).collect();
            let out = parallel_map(&items, 8, |p| Ok(p.parse::<usize>().unwrap())).unwrap();
            assert_eq!(out, (0..n).collect::<Vec<_>>());
        }

        let out: Vec<usize> =
            parallel_map::<usize, _>(&[], 8, |p| Ok(p.parse::<usize>().unwrap())).unwrap();
        assert!(out.is_empty());

        // 首个 Err 上抛（保序拼接下取块序第一个错误）
        let items = vec!["1".to_string(), "x".to_string(), "3".to_string()];
        assert!(
            parallel_map(&items, 8, |p| p.parse::<usize>().map_err(|e| e.to_string())).is_err()
        );
    }

    #[test]
    fn windows_json_roundtrip() {
        let w: Vec<FrameHash> = vec![(0.5, 12345), (1.0, u64::MAX)];
        let v = windows_to_json(&w);
        assert_eq!(v, json!([[0.5, 12345], [1.0, 18446744073709551615u64]]));
        assert_eq!(windows_from_json(&v), w);
        // 畸形条目剔除（防御非本端来源）
        assert_eq!(
            windows_from_json(&json!([[0.5, 1], ["x"], [1.0]])),
            vec![(0.5, 1)]
        );
        assert_eq!(windows_from_json(&json!({})), Vec::new());
    }

    #[test]
    fn similar_pairs_tolerance_and_prune() {
        // order 升序 [100, 101, 130]；FAST 分档容差（100s < 180 → tol=1.0）
        let order = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let metas: HashMap<String, Meta> = [
            ("a", 100.0, "1920x1080", "h264"),
            ("b", 101.0, "1280x720", "h265"),
            ("c", 130.0, "1920x1080", "h264"),
        ]
        .into_iter()
        .map(|(k, d, r, c)| {
            (
                k.to_string(),
                Meta {
                    duration: d,
                    size: 0,
                    resolution: r.to_string(),
                    codec: c.to_string(),
                    audio_codec: String::new(),
                    has_audio: false,
                },
            )
        })
        .collect();
        let aspect: HashMap<String, f64> = order
            .iter()
            .map(|p| (p.clone(), aspect_ratio(&metas[p].resolution)))
            .collect();
        let pairs = similar_pairs(&order, &metas, &aspect, &FAST);
        // a-b 入对（时长差/同比）；a-c break 剪枝
        assert_eq!(pairs, vec![("a".to_string(), "b".to_string())]);
    }

    #[test]
    fn similar_pairs_aspect_filter() {
        let order = vec!["a".to_string(), "b".to_string()];
        let metas: HashMap<String, Meta> = [
            ("a", 10.0, "1920x1080", "h264"),
            ("b", 10.5, "1080x1920", "h264"), // 竖屏
        ]
        .into_iter()
        .map(|(k, d, r, c)| {
            (
                k.to_string(),
                Meta {
                    duration: d,
                    size: 0,
                    resolution: r.to_string(),
                    codec: c.to_string(),
                    audio_codec: String::new(),
                    has_audio: false,
                },
            )
        })
        .collect();
        let aspect: HashMap<String, f64> = order
            .iter()
            .map(|p| (p.clone(), aspect_ratio(&metas[p].resolution)))
            .collect();
        let pairs = similar_pairs(&order, &metas, &aspect, &FAST);
        assert!(pairs.is_empty());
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
