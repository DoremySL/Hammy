//! media_ops — 视频导出与手动重命名（Python `api_mixins/media.py` 对位）。

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use hammy_engine::dependencies::FFmpegTools;
use hammy_engine::naming::{
    apply_manual_transform, match_subtitle_files, rename_video, resolve_collision, CollisionStatus,
};
use hammy_engine::similarity::AtomicCancel;
use hammy_engine::subprocess::RealSubprocessRunner;
use hammy_engine::utils::{normcase_normpath, path_exists, path_stat, to_long_path};
use hammy_engine::video::{probe_meta, VideoCtx, VideoMeta};

use crate::services::constants::PROBE_POOL_WORKERS;
use crate::services::discovery;
use crate::services::env::{ffmpeg_exe, ffprobe_exe};
use crate::services::py_compat::truthy;
use crate::services::tagger::{load_processed_tagger_map, rename_tagger_vid};
use crate::services::workspace_paths::{stable_id, thumb_dir, transcribe_srt_dir};
use crate::services::workspace_store::{
    append_history_entry, delete_history_tag as store_delete_history_tag, get_history_by_id,
    get_history_export_info, get_history_nfo, remove_adhoc, update_adhoc_path,
};

/// Python `os.path.dirname` 对位（取目录部分；无父目录返回 ""）。
fn dirname_of(p: &str) -> String {
    Path::new(p)
        .parent()
        .map(|d| d.to_string_lossy().to_string())
        .unwrap_or_default()
}

fn name_of(p: &str) -> String {
    Path::new(p)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| p.to_string())
}

pub fn delete_history_tag(vid: &str, tag: &str) -> Value {
    match store_delete_history_tag(vid, tag) {
        Ok(true) => json!({"ok": true}),
        Ok(false) => json!({"ok": false, "error": "未找到对应记录或标签"}),
        Err(e) => json!({"ok": false, "error": format!("删除标签失败: {e}")}),
    }
}

fn is_file_long(p: impl AsRef<Path>) -> bool {
    path_stat(p).is_ok_and(|m| m.is_file())
}

/// 移动文件；跨卷（EXDEV / WinError 17）时回退 copy + remove。
fn move_file_safe(src: &Path, dst: &Path) -> Result<(), String> {
    let src_l = to_long_path(src);
    let dst_l = to_long_path(dst);
    match std::fs::rename(&src_l, &dst_l) {
        Ok(()) => Ok(()),
        Err(e) if e.raw_os_error() == Some(17) => {
            if let Err(ce) = std::fs::copy(&src_l, &dst_l) {
                let _ = std::fs::remove_file(&dst_l);
                return Err(ce.to_string());
            }
            std::fs::remove_file(&src_l).map_err(|re| re.to_string())
        }
        Err(e) => Err(e.to_string()),
    }
}

fn write_poster_file(video_path: &str, vid: &str, target: &Path) -> Result<bool, String> {
    let Some(data) = discovery::generate_poster(video_path, vid) else {
        return Ok(false);
    };
    let tmp = target.with_extension("jpg.tmp");
    let tmp_l = to_long_path(&tmp);
    let write_res = std::fs::write(&tmp_l, &data)
        .and_then(|_| std::fs::rename(&tmp_l, to_long_path(target)));
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_l);
        return Err(e.to_string());
    }
    Ok(true)
}

pub fn generate_posters(vids: &[String]) -> Value {
    let mut ok_count = 0usize;
    let mut errors: Vec<String> = Vec::new();
    for vid in vids {
        let entry = get_history_by_id(vid);
        let p = entry
            .as_ref()
            .and_then(|e| e.get("new_path"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if p.is_empty() || !is_file_long(&p) {
            errors.push(format!(
                "{}: 视频不存在",
                if p.is_empty() {
                    vid.clone()
                } else {
                    name_of(&p)
                }
            ));
            continue;
        }
        let source = Path::new(&p);
        let target = source.with_file_name(format!(
            "{}-poster.jpg",
            source
                .file_stem()
                .map(|s| s.to_string_lossy())
                .unwrap_or_default()
        ));
        match write_poster_file(&p, vid, &target) {
            Ok(true) => ok_count += 1,
            Ok(false) => errors.push(format!("{}: 抽帧失败", name_of(&p))),
            Err(e) => errors.push(format!("{vid}: {e}")),
        }
    }
    json!({
        "ok": true,
        "ok_count": ok_count,
        "failed_count": errors.len(),
        "errors": errors,
    })
}

/// 将视频移动到目标文件夹（Python `export_to_folder` 对位）。
pub fn export_to_folder(
    items: &[Value],
    dest: &str,
    with_nfo: bool,
    with_tagger: bool,
    with_poster: bool,
    with_sub: bool,
) -> Value {
    let dest_dir = PathBuf::from(dest);
    if let Err(e) = std::fs::create_dir_all(to_long_path(&dest_dir)) {
        return json!({"ok": false, "error": format!("无法创建目标目录: {e}")});
    }

    let tagger_map = if with_nfo && with_tagger {
        let vids: Vec<String> = items
            .iter()
            .filter_map(|it| it.get("id").and_then(Value::as_str))
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        load_processed_tagger_map(&vids)
    } else {
        HashMap::new()
    };

    let mut moved = 0usize;
    let mut nfo_count = 0usize;
    let mut sub_count = 0usize;
    let mut poster_count = 0usize;
    let mut errors: Vec<String> = Vec::new();
    let mut exported_paths: Vec<String> = Vec::new();

    for item in items {
        let vid = item.get("id").and_then(Value::as_str).unwrap_or("");
        let fp = item.get("path").and_then(Value::as_str).unwrap_or("");
        let p = PathBuf::from(fp);
        if !is_file_long(&p) {
            errors.push(format!("{}: 文件不存在", name_of(fp)));
            continue;
        }
        let result = (|| -> Result<(), String> {
            let src_long = to_long_path(&p);
            let (target, status) = resolve_collision(
                &dest_dir,
                &p.file_stem()
                    .map(|s| s.to_string_lossy())
                    .unwrap_or_default(),
                &p.extension()
                    .map(|e| format!(".{}", e.to_string_lossy()))
                    .unwrap_or_default(),
                &src_long,
                100,
            );
            let target = match status {
                CollisionStatus::Error => {
                    errors.push(format!("{}: 目标目录存在同名冲突", name_of(fp)));
                    return Ok(());
                }
                CollisionStatus::Skipped => return Ok(()),
                CollisionStatus::Ok => target,
            };
            let Some(target) = target else {
                errors.push(format!("{}: 目标目录存在同名冲突", name_of(fp)));
                return Ok(());
            };
            move_file_safe(&p, &target)?;
            moved += 1;
            exported_paths.push(fp.to_string());

            if with_nfo {
                let mut nfo_exported = false;
                let t_items = if with_tagger && !vid.is_empty() {
                    tagger_map.get(vid).map(Vec::as_slice)
                } else {
                    None
                };
                let sibling = p.with_extension("nfo");
                let nfo_target = target.with_extension("nfo");
                if is_file_long(&sibling) {
                    let res: Result<(), String> = if let Some(t_items) = t_items {
                        match std::fs::read_to_string(to_long_path(&sibling)) {
                            Ok(orig_xml) => {
                                let merged = hammy_engine::nfo::add_nfo_tags(&orig_xml, t_items);
                                if merged != orig_xml {
                                    hammy_engine::nfo::write_nfo_xml(
                                        &nfo_target.to_string_lossy(),
                                        &merged,
                                    )
                                    .and_then(|_| {
                                        std::fs::remove_file(to_long_path(&sibling))
                                            .map_err(|e| e.to_string())
                                    })
                                } else {
                                    move_file_safe(&sibling, &nfo_target)
                                }
                            }
                            Err(e) => Err(e.to_string()),
                        }
                    } else {
                        move_file_safe(&sibling, &nfo_target)
                    };
                    match res {
                        Ok(()) => nfo_exported = true,
                        Err(e) => {
                            errors.push(format!("{}: {e}", name_of(&sibling.to_string_lossy())))
                        }
                    }
                }
                if !nfo_exported && !vid.is_empty() {
                    let mut xml = get_history_nfo(vid);
                    if !xml.is_empty() {
                        if let Some(t_items) = t_items {
                            xml = hammy_engine::nfo::add_nfo_tags(&xml, t_items);
                        }
                        match hammy_engine::nfo::write_nfo_xml(&nfo_target.to_string_lossy(), &xml)
                        {
                            Ok(()) => nfo_exported = true,
                            Err(e) => errors.push(format!(
                                "{}: {e}",
                                name_of(&nfo_target.to_string_lossy())
                            )),
                        }
                    }
                }
                if nfo_exported {
                    nfo_count += 1;
                }
            }

            if with_sub {
                for suf in [".srt", ".zh.srt"] {
                    let stem = p.with_extension("");
                    let sub = PathBuf::from(format!("{}{}", stem.to_string_lossy(), suf));
                    if is_file_long(&sub) {
                        let target_stem = target.with_extension("");
                        let sub_target =
                            PathBuf::from(format!("{}{}", target_stem.to_string_lossy(), suf));
                        match move_file_safe(&sub, &sub_target) {
                            Ok(()) => sub_count += 1,
                            Err(e) => {
                                errors.push(format!("{}: {e}", name_of(&sub.to_string_lossy())))
                            }
                        }
                    }
                }
            }

            if with_poster {
                let stem = p.with_extension("");
                let poster = PathBuf::from(format!("{}-poster.jpg", stem.to_string_lossy()));
                let target_stem = target.with_extension("");
                let poster_target =
                    PathBuf::from(format!("{}-poster.jpg", target_stem.to_string_lossy()));
                if is_file_long(&poster) {
                    match move_file_safe(&poster, &poster_target) {
                        Ok(()) => poster_count += 1,
                        Err(e) => {
                            errors.push(format!("{}: {e}", name_of(&poster.to_string_lossy())))
                        }
                    }
                } else if !vid.is_empty()
                    && write_poster_file(&target.to_string_lossy(), vid, &poster_target)?
                {
                    poster_count += 1;
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            errors.push(format!("{}: {e}", name_of(fp)));
        }
    }

    for fp in &exported_paths {
        if let Err(e) = remove_adhoc(fp) {
            eprintln!("[media] remove_adhoc 失败 ({fp}): {e}");
        }
    }

    let scan = discovery::scan_all();
    json!({
        "ok": true,
        "moved": moved,
        "nfo_count": nfo_count,
        "sub_count": sub_count,
        "poster_count": poster_count,
        "errors": errors,
        "scan": scan,
    })
}

pub fn mark_processed(items: &[Value]) -> Value {
    if items.is_empty() {
        return json!({"ok": false, "error": "没有选中文件"});
    }
    let mut targets: Vec<(String, String)> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    for item in items {
        let fp = item.get("path").and_then(Value::as_str).unwrap_or("");
        let vid = item
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| stable_id(fp));
        if fp.is_empty() || !is_file_long(fp) {
            errors.push(format!(
                "{}: 文件不存在",
                if fp.is_empty() {
                    vid.clone()
                } else {
                    name_of(fp)
                }
            ));
            continue;
        }
        if get_history_by_id(&vid).is_some() {
            continue;
        }
        targets.push((vid, fp.to_string()));
    }
    let count = targets.len();
    if !targets.is_empty() {
        let tools = FFmpegTools {
            ffmpeg: ffmpeg_exe(),
            ffprobe: ffprobe_exe(),
        };
        let n_workers = PROBE_POOL_WORKERS.min(targets.len()).max(1);
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let results: std::sync::Mutex<Vec<Option<VideoMeta>>> =
            std::sync::Mutex::new(vec![None; targets.len()]);
        std::thread::scope(|s| {
            for _ in 0..n_workers {
                let tools_ref = &tools;
                s.spawn(|| loop {
                    let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((_, fp)) = targets.get(i) else {
                        break;
                    };
                    let meta = probe_nfo_info_with(fp, tools_ref);
                    results.lock().unwrap_or_else(|e| e.into_inner())[i] = Some(meta);
                });
            }
        });
        let mut probed = results.into_inner().unwrap_or_else(|e| e.into_inner());
        for (i, (vid, fp)) in targets.into_iter().enumerate() {
            let meta = probed[i].take();
            record_manual_processed(&vid, &fp, &fp, meta.as_ref());
        }
    }
    json!({
        "ok": true,
        "count": count,
        "errors": errors,
        "scan": discovery::scan_all(),
    })
}

/// 手动批量重命名视频（Python `manual_rename` 全量对位；dry_run 生成预览，批次内撞名预留 `_N`）。
#[allow(clippy::too_many_arguments)]
pub fn manual_rename(
    items: &Value,
    mode: &str,
    text: &str,
    text2: &str,
    dry_run: bool,
    use_regex: bool,
    match_all: bool,
    case_mode: &str,
    match_subs: bool,
    mark_processed: bool,
) -> Value {
    let Some(items) = items.as_array() else {
        return json!({"ok": false, "error": "没有选中文件"});
    };
    if items.is_empty() {
        return json!({"ok": false, "error": "没有选中文件"});
    }
    if mode == "remove" && text.trim().is_empty() {
        return json!({"ok": false, "error": "请输入要删除的文本"});
    }
    if use_regex && (mode == "remove" || mode == "replace") && !text.trim().is_empty() {
        // Python: re.compile(text) 校验
        if let Err(e) = hammy_engine::naming::check_python_regex(text) {
            return json!({"ok": false, "error": format!("正则表达式错误: {e}")});
        }
        if let Err(e) = fancy_regex::Regex::new(text) {
            return json!({"ok": false, "error": format!("正则表达式错误: {e}")});
        }
    }

    let mut previews: Vec<Value> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let mut renamed = 0usize;
    let mut skipped = 0usize;
    let mut sub_renamed = 0usize;
    // 编号模板计数器：仅结果发生变化的文件按选中顺序消耗序号
    let mut counter = 0i64;
    // 批次内预留的目标文件名（按目录分组，小写归一）
    let mut planned: HashMap<String, HashSet<String>> = HashMap::new();
    // 匹配字幕：仅当开启且所有视频同目录
    let mut sub_map: HashMap<usize, Vec<(String, String)>> = HashMap::new();
    if match_subs {
        let dirs: HashSet<String> = items
            .iter()
            .map(|it| {
                normcase_normpath(&dirname_of(
                    it.get("path").and_then(Value::as_str).unwrap_or(""),
                ))
            })
            .collect();
        if dirs.len() == 1 && !dirs.contains(&normcase_normpath("")) {
            let d = Path::new(items[0].get("path").and_then(Value::as_str).unwrap_or(""))
                .parent()
                .map(|p| p.to_path_buf())
                .unwrap_or_default();
            // Python: d.glob("*.ass")
            let mut sub_paths: Vec<String> = Vec::new();
            if let Ok(rd) = std::fs::read_dir(&d) {
                for e in rd.flatten() {
                    let p = e.path();
                    // Python 对位 d.glob("*.ass")：Windows 下大小写不敏感
                    if p.extension()
                        .map(|x| x.eq_ignore_ascii_case("ass"))
                        .unwrap_or(false)
                        && p.is_file()
                    {
                        sub_paths.push(p.to_string_lossy().to_string());
                    }
                }
            }
            sub_paths.sort();
            let video_paths: Vec<String> = items
                .iter()
                .map(|it| {
                    it.get("path")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string()
                })
                .collect();
            for (vi, sl) in match_subtitle_files(&video_paths, &sub_paths) {
                sub_map.insert(vi, sl);
            }
        }
    }

    for (idx, item) in items.iter().enumerate() {
        let fp = item.get("path").and_then(Value::as_str).unwrap_or("");
        let vid = item.get("id").and_then(Value::as_str).unwrap_or("");
        let p = Path::new(fp);
        if !is_file_long(p) {
            errors.push(format!("{}: 文件不存在", name_of(fp)));
            continue;
        }
        // replace 且替换串含 ${...}：先不带编号判断是否变化，变化才消耗序号
        let transform: Result<String, String> = if mode == "replace" && text2.contains("${") {
            let stem_s = p
                .file_stem()
                .map(|s| s.to_string_lossy())
                .unwrap_or_default();
            match apply_manual_transform(
                &stem_s, mode, text, text2, use_regex, None, match_all, case_mode,
            ) {
                Ok(ref stem) if stem != &stem_s => {
                    counter += 1;
                    apply_manual_transform(
                        &stem_s,
                        mode,
                        text,
                        text2,
                        use_regex,
                        Some(counter),
                        match_all,
                        case_mode,
                    )
                }
                other => other,
            }
        } else {
            apply_manual_transform(
                &p.file_stem()
                    .map(|s| s.to_string_lossy())
                    .unwrap_or_default(),
                mode,
                text,
                text2,
                use_regex,
                None,
                match_all,
                case_mode,
            )
        };
        let stem = p
            .file_stem()
            .map(|s| s.to_string_lossy())
            .unwrap_or_default();
        let suffix = p
            .extension()
            .map(|e| format!(".{}", e.to_string_lossy()))
            .unwrap_or_default();
        let new_stem = match transform {
            Err(err) => {
                // dry_run 时错误也返回预览行（原名 + note 原因）
                if dry_run {
                    previews.push(json!({
                        "id": vid, "path": fp, "name": name_of(fp),
                        "new_name": name_of(fp), "changed": false, "note": err,
                    }));
                } else {
                    errors.push(format!("{}: {err}", name_of(fp)));
                }
                continue;
            }
            Ok(s) => s,
        };
        if new_stem == stem {
            skipped += 1;
            previews.push(json!({
                "id": vid, "path": fp, "name": name_of(fp),
                "new_name": name_of(fp), "changed": false, "note": "",
            }));
            // 视频未变化时字幕只展示配对关系
            for (sp, _lang) in sub_map.get(&idx).cloned().unwrap_or_default() {
                previews.push(json!({
                    "id": "", "path": sp, "name": name_of(&sp),
                    "new_name": name_of(&sp), "changed": false,
                    "note": "", "kind": "sub",
                }));
            }
            continue;
        }
        if dry_run {
            let (target, status) = resolve_collision(
                p.parent().unwrap_or(Path::new("")),
                &new_stem,
                &suffix,
                &to_long_path(p),
                100,
            );
            let Some(target) = target else {
                previews.push(json!({
                    "id": vid, "path": fp, "name": name_of(fp),
                    "new_name": name_of(fp), "changed": false,
                    "note": "同名冲突过多",
                }));
                continue;
            };
            if status == CollisionStatus::Skipped {
                previews.push(json!({
                    "id": vid, "path": fp, "name": name_of(fp),
                    "new_name": name_of(fp), "changed": false,
                    "note": "仅大小写变化无法重命名",
                }));
                continue;
            }
            // 批次内撞名：递增 _N 后缀直到与磁盘和本批次都不冲突
            let reserved = planned
                .entry(normcase_normpath(
                    &p.parent().unwrap_or(Path::new("")).to_string_lossy(),
                ))
                .or_default();
            let mut final_target = target;
            let target_name = final_target
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if reserved.contains(&target_name) {
                let mut bumped: Option<PathBuf> = None;
                for bump_i in 1..=100 {
                    let cand = p
                        .parent()
                        .unwrap_or(Path::new(""))
                        .join(format!("{new_stem}_{bump_i}{suffix}"));
                    let cand_name = cand
                        .file_name()
                        .map(|n| n.to_string_lossy().to_lowercase())
                        .unwrap_or_default();
                    if !reserved.contains(&cand_name) && !path_exists(&cand) {
                        bumped = Some(cand);
                        break;
                    }
                }
                let Some(b) = bumped else {
                    previews.push(json!({
                        "id": vid, "path": fp, "name": name_of(fp),
                        "new_name": name_of(fp), "changed": false,
                        "note": "同名冲突过多",
                    }));
                    continue;
                };
                final_target = b;
            }
            let final_name = final_target
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            reserved.insert(final_name.to_lowercase());
            let note = if final_name == format!("{new_stem}{suffix}") {
                String::new()
            } else {
                format!("同名，将重命名为 {final_name}")
            };
            previews.push(json!({
                "id": vid, "path": fp, "name": name_of(fp),
                "new_name": final_name, "changed": true, "note": note,
            }));
            // 配对字幕条目（新名 = 视频新名 + 语言标记 + .ass）
            for (sp, lang) in sub_map.get(&idx).cloned().unwrap_or_default() {
                let sub_path = PathBuf::from(&sp);
                let sub_name = if lang.is_empty() {
                    format!(
                        "{final_name_stem}.ass",
                        final_name_stem = Path::new(&final_name)
                            .file_stem()
                            .map(|s| s.to_string_lossy())
                            .unwrap_or_default()
                    )
                } else {
                    format!(
                        "{}.{lang}.ass",
                        Path::new(&final_name)
                            .file_stem()
                            .map(|s| s.to_string_lossy())
                            .unwrap_or_default()
                    )
                };
                if sub_path
                    .file_name()
                    .map(|n| n.to_string_lossy().eq_ignore_ascii_case(&sub_name))
                    .unwrap_or(false)
                {
                    continue;
                }
                let note =
                    if path_exists(sub_path.parent().unwrap_or(Path::new("")).join(&sub_name)) {
                        "目标已存在，将跳过"
                    } else {
                        ""
                    };
                previews.push(json!({
                    "id": "", "path": sp, "name": name_of(&sp),
                    "new_name": sub_name, "changed": true,
                    "note": note, "kind": "sub",
                }));
            }
            continue;
        }
        let mut errs: Vec<String> = Vec::new();
        let (new_path, rstatus) = rename_video(fp, &new_stem, Some(&mut errs));
        if rstatus == "skipped" {
            skipped += 1;
            continue;
        }
        if rstatus != "ok" {
            errors.push(format!(
                "{}: {}",
                name_of(fp),
                errs.last()
                    .cloned()
                    .unwrap_or_else(|| "重命名失败".to_string())
            ));
            continue;
        }
        renamed += 1;
        sync_after_manual_rename(vid, fp, &new_path, mark_processed);
        for (sp, lang) in sub_map.get(&idx).cloned().unwrap_or_default() {
            let sub_path = PathBuf::from(&sp);
            let new_stem_full = Path::new(&new_path)
                .file_stem()
                .map(|s| s.to_string_lossy())
                .unwrap_or_default();
            let sub_name = if lang.is_empty() {
                format!("{new_stem_full}.ass")
            } else {
                format!("{new_stem_full}.{lang}.ass")
            };
            if sub_path
                .file_name()
                .map(|n| n.to_string_lossy().eq_ignore_ascii_case(&sub_name))
                .unwrap_or(false)
            {
                continue;
            }
            if path_exists(sub_path.parent().unwrap_or(Path::new("")).join(&sub_name)) {
                errors.push(format!(
                    "{}: 目标 {sub_name} 已存在，字幕未改名",
                    name_of(&sp)
                ));
                continue;
            }
            match std::fs::rename(
                to_long_path(&sub_path),
                to_long_path(sub_path.parent().unwrap_or(Path::new("")).join(&sub_name)),
            ) {
                Ok(()) => sub_renamed += 1,
                Err(e) => {
                    errors.push(format!("{}: {e}", name_of(&sp)));
                    continue;
                }
            }
        }
    }

    let sub_total: usize = sub_map.values().map(|sl| sl.len()).sum();
    if dry_run {
        return json!({"ok": true, "items": previews, "errors": errors, "sub_total": sub_total});
    }
    let scan = discovery::scan_all();
    json!({
        "ok": renamed > 0,
        "renamed": renamed,
        "skipped": skipped,
        "sub_renamed": sub_renamed,
        "sub_total": sub_total,
        "errors": errors,
        "scan": scan,
    })
}

fn probe_nfo_info_with(video_path: &str, tools: &FFmpegTools) -> VideoMeta {
    if tools.ffprobe.is_empty() {
        return VideoMeta::default();
    }
    let ctx = VideoCtx {
        tools,
        runner: &RealSubprocessRunner,
    };
    probe_meta(video_path, &AtomicCancel::new(), &ctx)
}

fn probe_nfo_info(video_path: &str) -> VideoMeta {
    let tools = FFmpegTools {
        ffmpeg: ffmpeg_exe(),
        ffprobe: ffprobe_exe(),
    };
    probe_nfo_info_with(video_path, &tools)
}

fn record_manual_processed(
    vid: &str,
    old_path: &str,
    new_path: &str,
    probed: Option<&VideoMeta>,
) {
    let owned_meta;
    let meta = match probed {
        Some(m) => m,
        None => {
            owned_meta = probe_nfo_info(new_path);
            &owned_meta
        }
    };
    let (res, codec) = match &meta.video {
        Some(v) => {
            let r = match (v.width, v.height) {
                (Some(w), Some(h)) if w > 0 && h > 0 => format!("{w}x{h}"),
                _ => String::new(),
            };
            (r, v.codec.clone().unwrap_or_default())
        }
        None => (String::new(), String::new()),
    };
    let size = if meta.size > 0 {
        meta.size
    } else {
        path_stat(new_path).map(|m| m.len() as i64).unwrap_or(0)
    };
    let title = Path::new(new_path)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let orig_name = name_of(old_path);
    let info_val = serde_json::to_value(meta).unwrap_or_default();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let entry = json!({
        "id": if vid.is_empty() { stable_id(old_path) } else { vid.to_string() },
        "original_path": old_path,
        "new_path": new_path,
        "original_name": orig_name,
        "new_name": name_of(new_path),
        "status": "ok",
        "title": title,
        "plot": "",
        "tags": [],
        "info": {
            "duration": meta.duration,
            "size": size,
            "resolution": res,
            "codec": codec,
        },
        "processed_at": now,
        "nfo_xml": hammy_engine::nfo::build_nfo_xml(&title, "", &[], &info_val, &orig_name, "ok"),
    });
    let _ = append_history_entry(&entry);
}

/// 手动重命名后的数据同步；Python `_sync_after_manual_rename` 对位。
fn sync_after_manual_rename(vid: &str, old_path: &str, new_path: &str, mark_processed: bool) {
    let _ = update_adhoc_path(old_path, new_path);
    let hist = if vid.is_empty() {
        None
    } else {
        get_history_by_id(vid)
    };
    let old_vid = hist
        .as_ref()
        .and_then(|h| h.get("id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            if vid.is_empty() {
                stable_id(old_path)
            } else {
                vid.to_string()
            }
        });
    if let Some(hist) = hist {
        let mut hist = hist.clone();
        hist["new_path"] = json!(new_path);
        hist["new_name"] = json!(name_of(new_path));
        let _ = append_history_entry(&hist);
        return;
    } else if mark_processed {
        record_manual_processed(&old_vid, old_path, new_path, None);
        return;
    }
    let new_vid = stable_id(new_path);
    if old_vid == new_vid {
        return;
    }
    let tp = thumb_dir().join(format!("{old_vid}.jpg"));
    if tp.exists() {
        if let Err(e) = std::fs::rename(&tp, thumb_dir().join(format!("{new_vid}.jpg"))) {
            eprintln!("[media] 迁移缩略图失败 ({old_vid}): {e}");
        }
    }
    let srt = transcribe_srt_dir().join(format!("{old_vid}.srt"));
    if srt.exists() {
        if let Err(e) = std::fs::rename(&srt, transcribe_srt_dir().join(format!("{new_vid}.srt"))) {
            eprintln!("[media] 迁移 SRT 失败 ({old_vid}): {e}");
        }
    }
    crate::services::transcribe::rename_transcript_vid(&old_vid, &new_vid);
    rename_tagger_vid(&old_vid, &new_vid);
}

// ═══ NFO 导出 ══════════════════════════════════════════════════

pub(crate) fn with_suffix(p: &str, suffix: &str) -> PathBuf {
    let path = Path::new(p);
    match path.extension() {
        Some(_) => {
            let stem = path.with_extension("").to_string_lossy().to_string();
            PathBuf::from(format!("{stem}{suffix}"))
        }
        None => PathBuf::from(format!("{}{suffix}", path.to_string_lossy())),
    }
}

fn export_nfo_one(vid: &str, tagger_items: Option<&[(String, (String, String))]>) -> Value {
    let Some((orig_path, new_path, mut xml)) = get_history_export_info(vid) else {
        return json!({"ok": false, "message": "未找到已处理记录"});
    };
    let target_video = if !new_path.is_empty() {
        new_path
    } else {
        orig_path
    };
    if target_video.is_empty() || !path_exists(&target_video) {
        return json!({"ok": false, "message": format!("视频文件不存在: {target_video}")});
    }
    if xml.is_empty() {
        return json!({"ok": false, "message": "数据库中无 NFO 数据"});
    }
    if let Some(items) = tagger_items {
        xml = hammy_engine::nfo::add_nfo_tags(&xml, items);
    }

    let target = with_suffix(&target_video, ".nfo");
    match hammy_engine::nfo::write_nfo_xml(&target.to_string_lossy(), &xml) {
        Ok(()) => json!({
            "ok": true,
            "message": format!("已导出到: {}", name_of(&target.to_string_lossy())),
            "target_path": target.to_string_lossy(),
        }),
        Err(e) => json!({"ok": false, "message": format!("写入失败: {e}")}),
    }
}

/// 将数据库中的 NFO 导出到视频目录 <新名>.nfo。
pub fn export_nfo(vid: &str, with_tagger: bool) -> Value {
    let items = if with_tagger {
        load_processed_tagger_map(&[vid.to_string()]).remove(vid)
    } else {
        None
    };
    export_nfo_one(vid, items.as_deref())
}

/// 批量导出 NFO。
pub fn export_nfo_batch(vids: &[String], with_tagger: bool) -> Value {
    let items_map = if with_tagger && !vids.is_empty() {
        load_processed_tagger_map(vids)
    } else {
        HashMap::new()
    };
    let mut ok = 0;
    let mut failed = 0;
    let mut errors: Vec<String> = Vec::new();
    for vid in vids {
        let r = export_nfo_one(vid, items_map.get(vid).map(Vec::as_slice));
        if truthy(r.get("ok")) {
            ok += 1;
        } else {
            failed += 1;
            errors.push(
                r.get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("未知错误")
                    .to_string(),
            );
        }
    }
    json!({
        "ok": failed == 0,
        "ok_count": ok,
        "failed_count": failed,
        "errors": errors.into_iter().take(10).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "media_ops_{name}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn fake_video(p: &Path, content: &[u8]) {
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(p, content).unwrap();
    }

    #[test]
    fn export_to_folder_moves_and_cleans_adhoc() {
        let _g = crate::services::test_util::test_lock();
        let ws_root = ws("exp");
        crate::services::workspace_paths::set_workspace_root_for_tests(ws_root.clone());
        crate::services::workspace_store::reset_for_tests();
        let src_dir = ws_root.join("src");
        let dest_dir = ws_root.join("dest");
        std::fs::create_dir_all(&src_dir).unwrap();
        fake_video(&src_dir.join("a.mp4"), b"v");
        crate::services::workspace_store::add_adhoc_files(&[src_dir
            .join("a.mp4")
            .to_string_lossy()
            .to_string()])
        .unwrap();

        let items = json!([{"id": "", "path": src_dir.join("a.mp4").to_string_lossy()}]);
        let r = export_to_folder(
            items.as_array().unwrap(),
            &dest_dir.to_string_lossy(),
            false,
            false,
            false,
            false,
        );
        assert_eq!(r["moved"], json!(1));
        assert!(dest_dir.join("a.mp4").exists());
        assert!(!src_dir.join("a.mp4").exists());
        let manifest = crate::services::workspace_store::load_manifest();
        assert!(manifest["adhoc_files"].as_array().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&ws_root);
    }

    #[test]
    fn export_collision_skips_and_errors() {
        let _g = crate::services::test_util::test_lock();
        let ws_root = ws("expcol");
        let src_dir = ws_root.join("src");
        let dest_dir = ws_root.join("dest");
        std::fs::create_dir_all(&src_dir).unwrap();
        fake_video(&src_dir.join("a.mp4"), b"v");
        fake_video(&dest_dir.join("a.mp4"), b"x");
        let items = json!([{"id": "", "path": src_dir.join("a.mp4").to_string_lossy()}]);
        let r = export_to_folder(
            items.as_array().unwrap(),
            &dest_dir.to_string_lossy(),
            false,
            false,
            false,
            false,
        );
        // resolve_collision 会避让成 a_1.mp4（Python 同）
        assert_eq!(r["moved"], json!(1));
        assert!(dest_dir.join("a_1.mp4").exists());
        let _ = std::fs::remove_dir_all(&ws_root);
    }

    #[test]
    fn manual_rename_dry_run_and_apply() {
        let _g = crate::services::test_util::test_lock();
        let ws_root = ws("mr");
        let d = ws_root.join("v");
        std::fs::create_dir_all(&d).unwrap();
        fake_video(&d.join("old_a.mp4"), b"1");
        fake_video(&d.join("old_b.mp4"), b"2");
        let items = json!([
            {"id": "x1", "path": d.join("old_a.mp4").to_string_lossy()},
            {"id": "x2", "path": d.join("old_b.mp4").to_string_lossy()},
        ]);
        let r = manual_rename(&items, "prefix", "新-", "", true, false, true, "", false, false);
        assert_eq!(r["ok"], json!(true));
        let arr = r["items"].as_array().unwrap();
        assert_eq!(arr[0]["new_name"], json!("新-old_a.mp4"));
        assert_eq!(arr[0]["changed"], json!(true));
        assert!(d.join("old_a.mp4").exists());
        let r = manual_rename(&items, "prefix", "新-", "", false, false, true, "", false, false);
        assert_eq!(r["renamed"], json!(2));
        assert!(d.join("新-old_a.mp4").exists());
        assert!(!d.join("old_a.mp4").exists());
        let _ = std::fs::remove_dir_all(&ws_root);
    }

    #[test]
    fn manual_rename_counter_only_counts_changed() {
        let _g = crate::services::test_util::test_lock();
        let ws_root = ws("mrc");
        let d = ws_root.join("v");
        std::fs::create_dir_all(&d).unwrap();
        fake_video(&d.join("other.mp4"), b"1");
        fake_video(&d.join("ep_E9.mp4"), b"2");
        fake_video(&d.join("ep_E8.mp4"), b"3");
        let items = json!([
            {"id": "a", "path": d.join("other.mp4").to_string_lossy()},
            {"id": "b", "path": d.join("ep_E9.mp4").to_string_lossy()},
            {"id": "c", "path": d.join("ep_E8.mp4").to_string_lossy()},
        ]);
        let r = manual_rename(
            &items, "replace", "E\\d+", "E${n}", false, true, true, "", false, false,
        );
        assert_eq!(r["renamed"], json!(2));
        assert!(r["errors"].as_array().unwrap().is_empty());
        assert!(d.join("other.mp4").exists());
        assert!(d.join("ep_E01.mp4").exists());
        assert!(d.join("ep_E02.mp4").exists());
        let _ = std::fs::remove_dir_all(&ws_root);
    }

    #[test]
    fn manual_rename_rejects_empty_remove_text() {
        let items = json!([{"id": "a", "path": "x.mp4"}]);
        let r = manual_rename(&items, "remove", "  ", "", false, false, true, "", false, false);
        assert_eq!(r["error"], json!("请输入要删除的文本"));
        let r = manual_rename(&items, "remove", "([", "", false, true, true, "", false, false);
        assert!(r["error"].as_str().unwrap().starts_with("正则表达式错误:"));
    }

    #[test]
    fn sync_after_manual_rename_migrates_caches() {
        let _g = crate::services::test_util::test_lock();
        let ws_root = ws("sync");
        crate::services::workspace_paths::set_workspace_root_for_tests(ws_root.clone());
        crate::services::workspace_store::reset_for_tests();
        let src_dir = ws_root.join("v");
        std::fs::create_dir_all(&src_dir).unwrap();
        let old = src_dir.join("old.mp4");
        let new = src_dir.join("new.mp4");
        fake_video(&old, b"v");
        fake_video(&new, b"v");
        let old_vid = stable_id(&old.to_string_lossy());
        let new_vid = stable_id(&new.to_string_lossy());
        // 预置：thumb / srt / 转录索引 / tagger 标签 + adhoc
        std::fs::create_dir_all(thumb_dir()).unwrap();
        std::fs::write(thumb_dir().join(format!("{old_vid}.jpg")), b"t").unwrap();
        let srt_dir = transcribe_srt_dir();
        std::fs::create_dir_all(&srt_dir).unwrap();
        std::fs::write(srt_dir.join(format!("{old_vid}.srt")), b"s").unwrap();
        crate::services::transcribe::save_transcript_records(&[(
            old_vid.clone(),
            "ja".to_string(),
            String::new(),
        )])
        .unwrap();
        let mut tag_res = serde_json::Map::new();
        tag_res.insert(old_vid.clone(), json!({"character_tags": []}));
        crate::services::tagger::save_tag_results(&tag_res).unwrap();
        crate::services::workspace_store::add_adhoc_files(&[old.to_string_lossy().to_string()])
            .unwrap();

        sync_after_manual_rename("", &old.to_string_lossy(), &new.to_string_lossy(), false);

        assert!(!thumb_dir().join(format!("{old_vid}.jpg")).exists());
        assert!(thumb_dir().join(format!("{new_vid}.jpg")).exists());
        assert!(!srt_dir.join(format!("{old_vid}.srt")).exists());
        assert!(srt_dir.join(format!("{new_vid}.srt")).exists());
        let tr = crate::services::transcribe::load_transcript_map(None);
        assert!(!tr.contains_key(&old_vid));
        assert_eq!(tr.get(&new_vid).map(|x| x.0.as_str()), Some("ja"));
        assert!(crate::services::tagger::load_tagger_entry(&old_vid).is_none());
        assert!(crate::services::tagger::load_tagger_entry(&new_vid).is_some());
        let manifest = crate::services::workspace_store::load_manifest();
        assert_eq!(manifest["adhoc_files"][0], json!(new.to_string_lossy()));
        let _ = std::fs::remove_dir_all(&ws_root);
    }

    fn seed_term(keyword: &str, related: &str) {
        let _ = crate::services::prompts::add_term(&json!({
            "keyword": keyword,
            "description": "",
            "related": related,
            "group": "Hammy-tagger",
        }));
    }

    #[test]
    fn delete_history_tag_updates_db_and_nfo() {
        let _g = crate::services::test_util::test_lock();
        let ws_root = ws("deltag");
        crate::services::workspace_paths::set_workspace_root_for_tests(ws_root.clone());
        crate::services::workspace_store::reset_for_tests();
        let xml = hammy_engine::nfo::build_nfo_xml(
            "T",
            "P",
            &["Tag1".into(), "Tag2".into()],
            &json!({"duration": 90.0}),
            "orig.mp4",
            "ok",
        );
        append_history_entry(&json!({
            "id": "v1",
            "original_path": "/v/orig.mp4",
            "new_path": "/v/new.mp4",
            "status": "ok",
            "title": "T",
            "plot": "P",
            "tags": ["Tag1", "Tag2"],
            "nfo_xml": xml,
        }))
        .unwrap();

        assert_eq!(delete_history_tag("v1", "Tag1"), json!({"ok": true}));
        let entry = get_history_by_id("v1").unwrap();
        assert_eq!(entry["tags"], json!(["Tag2"]));
        let nfo = get_history_nfo("v1");
        assert!(!nfo.contains("<tag>Tag1</tag>"));
        assert!(nfo.contains("<tag>Tag2</tag>"));
        assert_eq!(delete_history_tag("v1", "Tag1")["ok"], json!(false));
        let _ = std::fs::remove_dir_all(&ws_root);
    }

    #[test]
    fn manual_rename_and_mark_processed_export_nfo_and_restore() {
        let _g = crate::services::test_util::test_lock();
        let ws_root = ws("markproc");
        crate::services::workspace_paths::set_workspace_root_for_tests(ws_root.clone());
        crate::services::workspace_store::reset_for_tests();
        seed_term("原神", "genshin_impact");
        seed_term("雷电将军", "raiden_shogun");

        let d = ws_root.join("v");
        std::fs::create_dir_all(&d).unwrap();
        let orig = d.join("raw.mp4");
        let direct = d.join("direct.mp4");
        fake_video(&orig, b"123");
        fake_video(&direct, b"456");

        let orig_vid = stable_id(&orig.to_string_lossy());
        let direct_vid = stable_id(&direct.to_string_lossy());
        let mut tag_res = serde_json::Map::new();
        tag_res.insert(
            orig_vid.clone(),
            json!({
                "ip_tags": [{"name": "genshin_impact", "score": 0.9}],
                "character_tags": [{"name": "raiden_shogun", "score": 0.9}],
            }),
        );
        tag_res.insert(
            direct_vid.clone(),
            json!({"ip_tags": [{"name": "genshin_impact", "score": 0.9}]}),
        );
        crate::services::tagger::save_tag_results(&tag_res).unwrap();

        let mr = manual_rename(
            &json!([{"id": orig_vid, "path": orig.to_string_lossy()}]),
            "replace",
            "raw",
            "ep01",
            false,
            false,
            true,
            "",
            false,
            true,
        );
        assert_eq!(mr["renamed"], json!(1));
        let renamed_p = d.join("ep01.mp4");
        assert!(renamed_p.is_file());
        let h1 = get_history_by_id(&orig_vid).unwrap();
        assert_eq!(h1["title"], json!("ep01"));
        assert_eq!(h1["new_path"], json!(renamed_p.to_string_lossy()));

        let exp = crate::runner::export_nfo(&orig_vid, true);
        assert_eq!(exp["ok"], json!(true));
        let nfo1 = std::fs::read_to_string(d.join("ep01.nfo")).unwrap();
        assert!(nfo1.contains("<title>ep01</title>"));
        assert!(nfo1.contains("<originaltitle>raw.mp4</originaltitle>"));
        assert!(nfo1.contains("<tag>原神</tag>"));
        assert!(nfo1.contains("<tag>雷电将军</tag>"));

        let mp = mark_processed(
            json!([{"id": direct_vid, "path": direct.to_string_lossy()}])
                .as_array()
                .unwrap(),
        );
        assert_eq!(mp["count"], json!(1));
        let exp2 = crate::runner::export_nfo(&direct_vid, true);
        assert_eq!(exp2["ok"], json!(true));
        let nfo2 = std::fs::read_to_string(d.join("direct.nfo")).unwrap();
        assert!(nfo2.contains("<tag>原神</tag>"));

        let rst1 = crate::services::workspace_service::restore_video(&orig_vid).unwrap();
        assert_eq!(rst1["ok"], json!(true));
        assert!(orig.is_file());
        assert!(!d.join("ep01.nfo").exists());

        let rst2 = crate::services::workspace_service::restore_video(&direct_vid).unwrap();
        assert_eq!(rst2["ok"], json!(true));
        assert!(direct.is_file());
        assert!(get_history_by_id(&direct_vid).is_none());
        let _ = std::fs::remove_dir_all(&ws_root);
    }

    #[test]
    fn export_to_folder_merges_tagger_and_moves_sub() {
        let _g = crate::services::test_util::test_lock();
        let ws_root = ws("exp_tagger");
        crate::services::workspace_paths::set_workspace_root_for_tests(ws_root.clone());
        crate::services::workspace_store::reset_for_tests();
        seed_term("原神", "genshin_impact");
        seed_term("蔚蓝档案", "blue_archive");

        let src_dir = ws_root.join("src");
        let dest_dir = ws_root.join("dest");
        std::fs::create_dir_all(&src_dir).unwrap();
        let v1 = src_dir.join("a.mp4");
        fake_video(&v1, b"v");
        std::fs::write(src_dir.join("a.srt"), b"1").unwrap();
        let nfo_xml = hammy_engine::nfo::build_nfo_xml(
            "A",
            "PA",
            &["原神".into()],
            &json!({}),
            "a0.mp4",
            "ok",
        );
        std::fs::write(src_dir.join("a.nfo"), &nfo_xml).unwrap();
        append_history_entry(&json!({
            "id": "va",
            "original_path": src_dir.join("a0.mp4").to_string_lossy(),
            "new_path": v1.to_string_lossy(),
            "status": "ok",
            "title": "A",
            "plot": "PA",
            "tags": ["原神"],
            "nfo_xml": nfo_xml,
        }))
        .unwrap();
        let mut tag_res = serde_json::Map::new();
        tag_res.insert(
            "va".to_string(),
            json!({"ip_tags": [{"name": "genshin_impact", "score": 0.9}, {"name": "blue_archive", "score": 0.8}]}),
        );
        crate::services::tagger::save_tag_results(&tag_res).unwrap();

        let items = json!([{"id": "va", "path": v1.to_string_lossy()}]);
        let r = export_to_folder(
            items.as_array().unwrap(),
            &dest_dir.to_string_lossy(),
            true,
            true,
            false,
            true,
        );
        assert_eq!(r["moved"], json!(1));
        assert_eq!(r["nfo_count"], json!(1));
        assert_eq!(r["sub_count"], json!(1));
        assert!(!src_dir.join("a.nfo").exists());
        assert!(dest_dir.join("a.srt").is_file());
        let out_nfo = std::fs::read_to_string(dest_dir.join("a.nfo")).unwrap();
        assert!(out_nfo.contains("<tag>原神</tag>"));
        assert!(out_nfo.contains("<tag>蔚蓝档案</tag>"));
        let _ = std::fs::remove_dir_all(&ws_root);
    }
}
