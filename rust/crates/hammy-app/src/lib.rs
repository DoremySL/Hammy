//! Hammy Tauri 应用层：`api_call` 统一分发、事件桥、扩展管理（hammy-engine/infra 之上的编排层）。

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager, State};

use hammy_engine::similarity::CancelFlag;

#[cfg(test)]
mod benches;
pub mod crash_log;
pub mod log_bridge;
pub mod runner;
pub mod services;
pub mod shell;
pub mod shell_integrations;

/// 应用共享状态（runner 常驻实例）。
pub struct AppState {
    pub runner: Arc<runner::PipelineRunner>,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            runner: Arc::new(runner::PipelineRunner::new()),
        }
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

/// 命令定义子模块（#[tauri::command] 须在非根模块，避免宏名冲突 E0255）。
pub mod commands {
    use super::*;

    /// 主 API 分发器（扩展二级表先匹配；blocking 线程执行）。
    #[tauri::command]
    pub async fn api_call(
        app: AppHandle,
        method: String,
        args: Vec<Value>,
    ) -> Result<Value, String> {
        tauri::async_runtime::spawn_blocking(move || {
            let state = app.state::<AppState>();
            dispatch(&app, &method, &args, &state)
        })
        .await
        .map_err(|e| format!("任务执行失败: {e}"))?
    }
}

pub use commands::api_call;

fn dispatch(
    app: &AppHandle,
    method: &str,
    args: &[Value],
    state: &State<'_, AppState>,
) -> Result<Value, String> {
    if let Some(r) = shell_integrations::dispatch_ext(app, method, args) {
        return r;
    }
    match method {
        // Python app.py loaded 后 flush 的对位：补发积压推送
        "ui_ready" => {
            mark_ui_ready(app);
            Ok(json!({"ok": true}))
        }
        "get_config" => {
            services::config_store::load_config().map_err(|e| format!("读取配置失败: {e}"))
        }
        "save_config" => {
            // Python: config_store.save_config(data)
            let data = args.first().cloned().unwrap_or(Value::Null);
            services::config_store::save_config(&data).map_err(|e| format!("保存配置失败: {e}"))
        }
        "check_startup" => {
            // Python gui_app/env.py check_all_startup_deps 对位
            Ok(services::env::check_all_startup_deps())
        }
        "scan" => Ok(services::discovery::scan_all()),
        "add_sources" => add_sources(args),
        "remove_source" => {
            // Python: remove_source(path, is_adhoc)
            let path = arg_str(args, 0, "path")?;
            let is_adhoc = args
                .get(1)
                .and_then(Value::as_bool)
                .ok_or("is_adhoc 必须是布尔值")?;
            let r = if is_adhoc {
                services::workspace_store::remove_adhoc(&path)
            } else {
                services::workspace_store::remove_root(&path)
            };
            r.map_err(|e| format!("移除源失败: {e}"))?;
            Ok(services::discovery::scan_all())
        }
        "clear_sources" => {
            services::workspace_store::clear_sources().map_err(|e| format!("清空源失败: {e}"))?;
            Ok(services::discovery::scan_all())
        }
        "process" => process_cmd(app, args, state),
        "stop" => {
            // Python ProcessingMixin.stop：无任务报错
            if state.runner.is_running() {
                state.runner.stop();
                Ok(json!({"ok": true}))
            } else {
                Ok(json!({"ok": false, "error": "无运行中的任务"}))
            }
        }
        "check_connection" => Ok(runner::check_ai_connection()),
        "export_nfo" => {
            let vid = arg_str(args, 0, "vid")?;
            Ok(runner::export_nfo(&vid))
        }
        "export_nfo_batch" => {
            let vids = arg_str_list(args, 0, "vids")?;
            Ok(runner::export_nfo_batch(&vids))
        }
        // ── 提示词预设 / 词条检索（ConfigPresetMixin 对位） ──
        "list_presets" => Ok(services::prompts::list_presets(None)),
        "get_active_preset" => Ok(services::prompts::get_active(false)),
        "get_prompts_page" => Ok(services::prompts::get_prompts_page()),
        "get_preset" => {
            let pid = arg_str(args, 0, "pid")?;
            Ok(services::prompts::get_preset(&pid).unwrap_or(json!({"error": "预设不存在"})))
        }
        "save_preset" => {
            let preset = args.first().cloned().ok_or("缺少 preset 参数")?;
            services::prompts::save_preset(&preset).map_err(|e| format!("保存预设失败: {e}"))
        }
        "delete_preset" => {
            let pid = arg_str(args, 0, "pid")?;
            services::prompts::delete_preset(&pid).map_err(|e| format!("删除预设失败: {e}"))
        }
        "set_active_preset" => {
            let pid = arg_str(args, 0, "pid")?;
            services::prompts::set_active(&pid).map_err(|e| format!("切换预设失败: {e}"))
        }
        "set_prompt_use_example" => {
            set_prompt_use_example(args.first().and_then(Value::as_bool).unwrap_or(false))
        }
        "set_prompt_thumb_optimize" => {
            set_prompt_thumb_optimize(args.first().and_then(Value::as_bool).unwrap_or(false))
        }
        "get_term_library" => Ok(services::prompts::load_term_library()),
        "set_term_mode" => {
            let mode = args.first().cloned().unwrap_or(Value::Null);
            services::prompts::set_term_library_mode(&mode)
                .map_err(|e| format!("保存词条检索失败: {e}"))
        }
        "set_term_disabled_groups" => {
            let disabled = args.first().cloned().unwrap_or(json!([]));
            services::prompts::set_term_library_disabled_groups(&disabled)
                .map_err(|e| format!("保存词条检索失败: {e}"))
        }
        "add_term" => {
            let item = args.first().cloned().ok_or("缺少 item 参数")?;
            services::prompts::add_term(&item).map_err(|e| format!("添加词条失败: {e}"))
        }
        "update_term" => {
            let term_id = args.first().cloned().ok_or("缺少 term_id 参数")?;
            let item = args.get(1).cloned().ok_or("缺少 item 参数")?;
            services::prompts::update_term(&term_id, &item)
                .map_err(|e| format!("更新词条失败: {e}"))
        }
        "delete_terms" => {
            let term_ids = args.first().cloned().unwrap_or(json!([]));
            services::prompts::delete_terms(&term_ids).map_err(|e| format!("删除词条失败: {e}"))
        }
        "import_terms_batch" => {
            let items = args.first().cloned().unwrap_or(json!([]));
            services::prompts::import_terms(&items).map_err(|e| format!("导入词条失败: {e}"))
        }
        "get_tagger_term" => {
            let en_name = arg_str(args, 0, "en_name")?;
            Ok(json!({
                "ok": true,
                "item": services::prompts::get_tagger_term(&en_name),
            }))
        }
        // ── workspace 维护（SystemMixin 对位） ──
        "get_workspace_stats" => Ok(services::workspace_service::workspace_stats()),
        "prune_history" => {
            let r = services::workspace_service::prune_missing_history()
                .map_err(|e| format!("清理失败: {e}"))?;
            Ok(merge_ok(r))
        }
        "clear_workspace" => {
            let flag = |i: usize, d: bool| args.get(i).and_then(Value::as_bool).unwrap_or(d);
            let r = services::workspace_service::clear_workspace_cache(
                flag(0, true),
                flag(1, true),
                flag(2, false),
                flag(3, false),
                flag(4, false),
            )
            .map_err(|e| format!("清理失败: {e}"))?;
            Ok(merge_ok(r))
        }
        // ── 去重 / 格式修复（SourcesMixin 对位） ──
        "find_duplicates" => {
            let done = services::discovery::processed_paths();
            let groups = hammy_engine::dedup::find_duplicates(
                &services::discovery::processable_videos(),
                Some(&done),
            );
            let mut out: Vec<Value> = Vec::new();
            let mut total_remove = 0usize;
            for g in groups {
                let keep_items: Vec<Value> = g.keeps.iter().map(|k| entry_item(k)).collect();
                let remove_items: Vec<Value> = g.remove.iter().map(|r| entry_item(r)).collect();
                total_remove += remove_items.len();
                out.push(json!({
                    "keeps": keep_items,
                    "remove": remove_items,
                    "size": g.size,
                    "size_str": fmt_size(g.size),
                }));
            }
            Ok(json!({"groups": out, "total_remove": total_remove}))
        }
        "confirm_dedup" => {
            // Python 对位：非 list 或空 → {"error": "没有需要移除的文件"}
            let remove_paths: Vec<String> = args
                .first()
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            if remove_paths.is_empty() {
                return Ok(json!({"error": "没有需要移除的文件"}));
            }
            let (moved, errors) = hammy_engine::dedup::move_to_duplicates(&remove_paths);
            let mut hist_removed = 0usize;
            for p in &moved {
                if services::workspace_service::remove_history_for_path(p).unwrap_or(false) {
                    hist_removed += 1;
                }
            }
            let mut result = services::discovery::scan_all();
            result["dedup_moved"] = json!(moved.len());
            result["dedup_failed"] = json!(errors.len());
            result["dedup_history_removed"] = json!(hist_removed);
            Ok(result)
        }
        "scan_fixable" => {
            let manifest = services::workspace_store::load_manifest();
            let roots: Vec<String> = manifest
                .get("roots")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .filter(|r| std::path::Path::new(r).is_dir())
                        .map(|r| r.to_string())
                        .collect()
                })
                .unwrap_or_default();
            let fixer = format_fixer();
            fixer.reset_cancel();
            // Python 对位 except Exception → {"error": f"扫描失败: {e}"}
            let tools = match ffmpeg_tools() {
                Ok(t) => t,
                Err(e) => return Ok(json!({"error": format!("扫描失败: {e}")})),
            };
            // Python 对位：无后缀补全与流式转存共用单一 items 列表
            let mut items: Vec<Value> = Vec::new();
            let extensionless = serde_json::to_value(fixer.scan_extensionless(&tools, &roots))
                .unwrap_or(Value::Null);
            if let Some(list) = extensionless.as_array() {
                for e in list {
                    let mut it = e.clone();
                    let size = e.get("size").and_then(Value::as_u64).unwrap_or(0);
                    it["size_str"] = json!(fmt_size(size));
                    let ok = e.get("ok").and_then(Value::as_bool).unwrap_or(false);
                    let ext = e.get("ext").and_then(Value::as_str).unwrap_or("");
                    it["convert"] =
                        json!(ok && hammy_engine::format_fix::CONVERT_EXTS.contains(&ext));
                    items.push(it);
                }
            }
            if let Some(stream) = services::discovery::scan_all()
                .get("stream")
                .and_then(Value::as_array)
            {
                for e in stream {
                    let size = e.get("size").and_then(Value::as_u64).unwrap_or(0);
                    items.push(json!({
                        "path": e.get("path"),
                        "name": e.get("name"),
                        "dir": e.get("dir"),
                        "size": size,
                        "size_str": fmt_size(size),
                        "ok": true,
                        "convert": true,
                    }));
                }
            }
            Ok(json!({
                "roots": roots.len(),
                "items": items,
            }))
        }
        "apply_renames" => {
            // Python 对位：非 list 或空 → {"error": "没有需要补全后缀的文件"}
            let paths: Vec<String> = args
                .first()
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            if paths.is_empty() {
                return Ok(json!({"error": "没有需要补全后缀的文件"}));
            }
            let tools = ffmpeg_tools()?;
            let fixer = format_fixer();
            let mut renamed: Vec<Value> = Vec::new();
            let mut skipped: Vec<Value> = Vec::new();
            for p in &paths {
                if p.is_empty() {
                    continue;
                }
                let name = file_name_of(p);
                let r = fixer.detect_video(&tools, p);
                if !r.ok {
                    skipped.push(json!({
                        "path": p, "name": name,
                        "reason": if r.reason.is_empty() { "无法识别".to_string() } else { r.reason },
                    }));
                    continue;
                }
                let ext = r.ext.clone().unwrap_or_default();
                let (dest, err) = fixer.add_extension(p, &ext);
                match dest {
                    None => skipped.push(json!({"path": p, "name": name, "reason": err})),
                    Some(dest) => renamed.push(json!({
                        "from": p, "to": dest, "ext": ext,
                        "size_str": fmt_size(r.size),
                    })),
                }
            }
            let mut result = services::discovery::scan_all();
            result["fix_renamed"] = json!(renamed);
            result["fix_skipped"] = json!(skipped);
            Ok(result)
        }
        "convert_ts" => {
            // Python 对位：非字符串/空 → {"ok": false, "reason": "参数错误"}
            let path = match args.first().and_then(Value::as_str) {
                Some(p) if !p.is_empty() => p.to_string(),
                _ => return Ok(json!({"ok": false, "reason": "参数错误"})),
            };
            let done = services::discovery::processed_paths();
            let norm = hammy_engine::utils::normcase_normpath(&path);
            if done.contains(&norm) {
                return Ok(json!({"ok": false, "skipped": true, "reason": "已处理，跳过"}));
            }
            let tools = ffmpeg_tools()?;
            let r = format_fixer().convert_container(&tools, &path);
            Ok(serde_json::to_value(r).unwrap_or(Value::Null))
        }
        "cancel_format_fix" => {
            format_fixer().request_cancel();
            Ok(json!({"ok": true}))
        }
        // ── llama.cpp 本地推理（experimental.py llama 段对位） ──
        "get_llama_status" => Ok(services::llama_cpp::get_llama_status()),
        "get_llama_stable" => Ok(services::llama_cpp::get_stable_release_assets()),
        "get_llama_releases" => {
            let force = args.first().and_then(Value::as_bool).unwrap_or(false);
            Ok(services::llama_cpp::get_llama_releases(force))
        }
        "install_llama" => {
            let build_sel = arg_str(args, 0, "build_sel")?;
            let proxy = args
                .get(1)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            // Python 对位：channel ∈ stable/pre
            let channel = args
                .get(2)
                .and_then(Value::as_str)
                .unwrap_or("stable")
                .to_string();
            Ok(services::llama_cpp::install_llama(
                &build_sel, &proxy, &channel,
            ))
        }
        "remove_llama" => Ok(services::llama_cpp::remove_llama()),
        "scan_llama_models" => Ok(services::llama_cpp::scan_llama_models()),
        "launch_llama" => {
            let model_path = args
                .first()
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let params = args.get(1).cloned().unwrap_or(json!({}));
            Ok(services::llama_cpp::launch_llama(&model_path, &params))
        }
        "stop_llama" => Ok(services::llama_cpp::stop_llama()),
        "open_llama_webui" => Ok(services::llama_cpp::open_llama_webui()),
        "set_llama_config" => {
            let cfg = args.first().cloned().ok_or("缺少 cfg 参数")?;
            Ok(services::llama_cpp::set_llama_config(&cfg))
        }
        "set_llama_enabled" => {
            let enabled = args.first().and_then(Value::as_bool).unwrap_or(false);
            Ok(services::llama_cpp::set_llama_enabled(enabled))
        }
        "ensure_llama_running" => Ok(services::llama_cpp::ensure_llama_running()),
        "auto_run_llama" => Ok(services::llama_cpp::auto_run_llama()),
        // ── 语音转录（experimental.py transcribe 段对位，transcribe.cpp） ──
        "get_transcribe_status" => Ok(services::transcribe::get_transcribe_status()),
        "set_transcribe_config" => {
            let values = args
                .first()
                .filter(|v| v.is_object())
                .cloned()
                .ok_or_else(|| "参数 values 必须是对象".to_string())?;
            Ok(services::transcribe::set_transcribe_config(&values))
        }
        "set_transcribe_enabled" => {
            let enabled = args
                .first()
                .and_then(Value::as_bool)
                .ok_or_else(|| "参数 enabled 必须是布尔值".to_string())?;
            Ok(services::transcribe::set_transcribe_enabled(enabled))
        }
        "install_transcribe" => {
            // Python 默认：model="sensevoice", inject_model="sensevoice"
            let model = args.first().and_then(Value::as_str).unwrap_or("sensevoice");
            let inject_model = args.get(1).and_then(Value::as_str).unwrap_or("sensevoice");
            Ok(services::transcribe::install_transcribe(
                model,
                inject_model,
            ))
        }
        "download_transcribe_model" => {
            let model_key = arg_str(args, 0, "model_key")?;
            Ok(services::transcribe::download_transcribe_model(&model_key))
        }
        "remove_transcribe" => Ok(services::transcribe::remove_transcribe_with_lock()),
        "detect_speech" => {
            let items = parse_pair_items(args)?;
            Ok(services::transcribe::detect_speech(&items))
        }
        "get_transcribe_transcript" => {
            let vid = arg_str(args, 0, "video_id")?;
            Ok(services::transcribe::get_transcribe_transcript(&vid))
        }
        "clear_transcribe_transcripts" => Ok(services::transcribe::clear_transcribe_transcripts()),
        "get_transcribe_transcribed_ids" => {
            Ok(services::transcribe::get_transcribe_transcribed_ids())
        }
        "export_srt" => {
            let items = parse_pair_items(args)?;
            Ok(services::transcribe::export_srt(&items))
        }
        "export_srt_translated" => {
            let items = parse_pair_items(args)?;
            Ok(services::transcribe::export_srt_translated(&items))
        }
        // ── 模型搜索/下载（models.py 对位） ──
        "model_search" => {
            let source = args.first().and_then(Value::as_str).unwrap_or("hf");
            let keyword = args.get(1).and_then(Value::as_str).unwrap_or("");
            let sort = args
                .get(2)
                .and_then(Value::as_str)
                .unwrap_or("trendingScore");
            let limit = args.get(3).and_then(Value::as_i64).unwrap_or(20);
            let cursor = args.get(4).and_then(Value::as_str).unwrap_or("");
            Ok(services::models_api::model_search(
                source, keyword, sort, limit, cursor,
            ))
        }
        "model_open_repo" => {
            let source = arg_str(args, 0, "source")?;
            let repo_id = arg_str(args, 1, "repo_id")?;
            let r = services::models_api::model_open_repo(&source, &repo_id);
            // Python 对位：webbrowser.open 在 API 内执行（services 禁 FFI，经 shell_integrations）
            if r.get("ok").and_then(Value::as_bool) == Some(true) {
                if let Some(url) = r.get("url").and_then(Value::as_str) {
                    if let Err(e) = shell_integrations::open_url_default_browser(url) {
                        return Ok(json!({"ok": false, "error": format!("打开浏览器失败: {e}")}));
                    }
                }
            }
            Ok(r)
        }
        "model_repo_files" => {
            let source = arg_str(args, 0, "source")?;
            let repo_id = arg_str(args, 1, "repo_id")?;
            let revision = args
                .get(2)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            Ok(services::models_api::model_repo_files(
                &source, &repo_id, &revision,
            ))
        }
        "model_download" => {
            // Python 签名允许缺省：缺参文案由 models_api 返回
            let source = args.first().and_then(Value::as_str).unwrap_or("hf");
            let repo_id = args.get(1).and_then(Value::as_str).unwrap_or("");
            let files = args
                .get(2)
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            Ok(services::models_api::model_download(
                source, repo_id, &files,
            ))
        }
        "model_cancel_download" => Ok(services::models_api::cancel_model_download()),
        // ── Hammy Tagger（experimental.py tagger 段对位） ──
        "get_tagger_status" => Ok(services::tagger::get_tagger_status()),
        "set_tagger_config" => {
            let values = args.first().cloned().unwrap_or(json!({}));
            Ok(services::tagger::set_tagger_config(&values))
        }
        "set_tagger_enabled" => {
            let enabled = args.first().and_then(Value::as_bool).unwrap_or(false);
            Ok(services::tagger::set_tagger_enabled(enabled))
        }
        "get_tagger_mirrors" => Ok(services::tagger::get_tagger_mirrors()),
        "install_tagger" => {
            let backend = args.first().and_then(Value::as_str).unwrap_or("trt");
            Ok(services::tagger::install_tagger(backend))
        }
        "remove_tagger" => Ok(services::tagger::remove_tagger_cmd()),
        "detect_ip_tags" => {
            let items = parse_pair_items(args)?;
            Ok(services::tagger::detect_ip_tags(&items))
        }
        "get_tagger_tags" => {
            let vid = arg_str(args, 0, "video_id")?;
            Ok(services::tagger::get_tagger_tags(&vid))
        }
        "clear_tagger_tags" => Ok(services::tagger::clear_tagger_tags()),
        "get_tagger_all_tags" => Ok(services::tagger::get_tagger_all_tags()),
        "delete_tagger_tag" => {
            let vid = arg_str(args, 0, "video_id")?;
            let group = arg_str(args, 1, "group")?;
            let name = arg_str(args, 2, "name")?;
            Ok(services::tagger::delete_tagger_tag(&vid, &group, &name))
        }
        "get_tagger_tagged_ids" => Ok(services::tagger::get_tagger_tagged_ids()),
        "get_tagger_category_ids" => Ok(services::tagger::get_tagger_category_ids()),
        // ── RAG 向量检索（experimental.py rag_vec 段对位） ──
        "get_rag_vec_status" => {
            let exp = args.first().cloned().filter(|v| !v.is_null());
            Ok(services::ort_embedding::get_rag_vec_status(exp.as_ref()))
        }
        "get_rag_vec_mirrors" => Ok(services::ort_embedding::get_rag_vec_mirrors()),
        "install_rag_vec" => {
            let device = args.first().and_then(Value::as_str).unwrap_or("gpu");
            Ok(services::ort_embedding::install_rag_vec(device))
        }
        "remove_rag_vec" => Ok(services::ort_embedding::remove_rag_vec()),
        "stop_rag_vec" => Ok(services::ort_embedding::stop_rag_vec()),
        // ── 聚合状态（experimental.py get_experimental_status） ──
        "get_experimental_status" => {
            let cfg =
                services::config_store::load_config().map_err(|e| format!("读取配置失败: {e}"))?;
            let uv = serde_json::to_value(
                hammy_infra::uv_env::UvEnv::new(&services::env::app_root()).get_uv_status(),
            )
            .unwrap_or(Value::Null);
            let tagger_st = services::tagger::get_tagger_status();
            let transcribe_st = services::transcribe::get_transcribe_status();
            let ragvec = services::ort_embedding::get_rag_vec_status(cfg.get("experimental"));
            Ok(json!({
                "cfg": cfg,
                "uv": uv,
                "llama": services::llama_cpp::get_llama_status(),
                "tagger": tagger_st,
                "transcribe": transcribe_st,
                "ragvec": ragvec,
            }))
        }
        // ── 还原 / 导出 / 手动重命名（media.py 对位） ──
        "restore" => {
            let vid = arg_str(args, 0, "vid")?;
            services::workspace_service::restore_video(&vid).map_err(|e| e.to_string())
        }
        "restore_batch" => {
            let vids = arg_str_list(args, 0, "vids")?;
            services::workspace_service::restore_videos(&vids).map_err(|e| e.to_string())
        }
        "export_to_folder" => {
            // Python: items/dest 必填，缺失 → TypeError → reject
            let items = args
                .first()
                .and_then(Value::as_array)
                .ok_or("参数 items 必须是列表")?;
            let dest = arg_str(args, 1, "dest")?;
            let with_nfo = args.get(2).and_then(Value::as_bool).unwrap_or(false);
            Ok(services::media_ops::export_to_folder(
                items, &dest, with_nfo,
            ))
        }
        "manual_rename" => {
            let items = args.first().cloned().unwrap_or(json!([]));
            let mode = arg_str(args, 1, "mode")?;
            // Python: text 为必填位置参数，缺失 → TypeError → reject
            let text = arg_str(args, 2, "text")?;
            let text2 = args
                .get(3)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let dry_run = args.get(4).and_then(Value::as_bool).unwrap_or(true);
            let use_regex = args.get(5).and_then(Value::as_bool).unwrap_or(false);
            let match_all = args.get(6).and_then(Value::as_bool).unwrap_or(true);
            let case_mode = args
                .get(7)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let match_subs = args.get(8).and_then(Value::as_bool).unwrap_or(false);
            Ok(services::media_ops::manual_rename(
                &items, &mode, &text, &text2, dry_run, use_regex, match_all, &case_mode, match_subs,
            ))
        }
        // ── GPU/安装停止 + UV 管理（experimental.py 对位；gates 共享门） ──
        "stop_gpu_task" => {
            if !services::gates::gpu_task_running() {
                return Ok(json!({"ok": false, "error": "当前没有运行中的任务"}));
            }
            if services::gates::gpu_stop().is_cancelled() {
                return Ok(json!({"ok": true, "message": "已在停止中"}));
            }
            services::gates::gpu_stop().cancel();
            services::llama_cpp::push_log("正在停止当前任务（进行中的步骤完成后生效）…", "info");
            Ok(json!({"ok": true}))
        }
        "stop_install" => {
            if !services::gates::install_running() {
                return Ok(json!({"ok": false, "error": "当前没有正在进行的安装"}));
            }
            if services::gates::install_stop().is_cancelled() {
                return Ok(json!({"ok": true, "message": "已在停止中"}));
            }
            services::gates::install_stop().cancel();
            // Python: models_downloader.set_cancel()（模块级取消事件）
            services::gates::download_controls().set_cancel();
            services::llama_cpp::push_log("正在停止安装…", "info");
            Ok(json!({"ok": true}))
        }
        "get_uv_status" => {
            let env = hammy_infra::uv_env::UvEnv::new(&services::env::app_root());
            Ok(serde_json::to_value(env.get_uv_status()).unwrap_or(Value::Null))
        }
        "clean_uv_cache" => {
            let Some(_g) = services::gates::try_install_lock() else {
                return Ok(
                    json!({"ok": false, "error": "已有模块正在安装，请等待完成后再清理缓存"}),
                );
            };
            let env = hammy_infra::uv_env::UvEnv::new(&services::env::app_root());
            let log = |m: &str| services::llama_cpp::push_log(m, "info");
            Ok(serde_json::to_value(env.clean_uv_cache(Some(&log))).unwrap_or(Value::Null))
        }
        "uninstall_uv" => {
            let Some(_g) = services::gates::try_install_lock() else {
                return Ok(
                    json!({"ok": false, "error": "已有模块正在安装，请等待完成后再卸载 UV"}),
                );
            };
            let env = hammy_infra::uv_env::UvEnv::new(&services::env::app_root());
            let log = |m: &str| services::llama_cpp::push_log(m, "info");
            Ok(serde_json::to_value(env.uninstall_uv(Some(&log))).unwrap_or(Value::Null))
        }
        // 第二阶段去重（sources.py find_similar_versions 编排；指纹抽帧走真 ffmpeg）
        "find_similar_versions" => {
            let mode = args
                .first()
                .and_then(Value::as_str)
                .unwrap_or("fast")
                .to_string();
            let tools = ffmpeg_tools()?;
            let frame_runner: Arc<dyn hammy_engine::similarity::FrameRunner + Send + Sync> =
                Arc::new(services::similar::FfmpegFrameRunner {
                    ffmpeg: tools.ffmpeg,
                });
            services::similar::find_similar_versions(&mode, frame_runner)
        }
        "stop_similar_scan" => Ok(services::similar::stop_similar_scan()),
        // ── 媒体（MediaMixin 对位） ──
        "get_probe" => {
            let path = arg_str(args, 0, "path")?;
            let vid = arg_str(args, 1, "vid")?;
            let info = services::discovery::probe_video(&path);
            Ok(json!({"id": vid, "path": path, "info": info}))
        }
        "get_thumb" => {
            let path = arg_str(args, 0, "path")?;
            let vid = arg_str(args, 1, "vid")?;
            Ok(services::discovery::generate_thumbnail(&path, &vid)
                .map(Value::String)
                .unwrap_or(Value::Null))
        }
        "generate_posters" => {
            let vids = arg_str_list(args, 0, "vids")?;
            let mut ok_count = 0usize;
            let mut errors: Vec<String> = Vec::new();
            for vid in &vids {
                let entry = services::workspace_store::get_history_by_id(vid);
                let p = entry
                    .as_ref()
                    .and_then(|e| e.get("new_path"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if p.is_empty() || !std::path::Path::new(&p).is_file() {
                    errors.push(format!(
                        "{}: 视频不存在",
                        if p.is_empty() {
                            vid.clone()
                        } else {
                            file_name_of(&p)
                        }
                    ));
                    continue;
                }
                match services::discovery::generate_poster(&p, vid) {
                    None => errors.push(format!("{}: 抽帧失败", file_name_of(&p))),
                    Some(data) => {
                        let source = std::path::Path::new(&p);
                        let target = source.with_file_name(format!(
                            "{}-poster.jpg",
                            source
                                .file_stem()
                                .map(|s| s.to_string_lossy())
                                .unwrap_or_default()
                        ));
                        // Python: tmp = target.with_suffix(".jpg.tmp")
                        let tmp = target.with_extension("jpg.tmp");
                        match std::fs::write(&tmp, &data)
                            .and_then(|_| std::fs::rename(&tmp, &target))
                        {
                            Ok(()) => ok_count += 1,
                            // Python 对位 errors.append(f"{vid}: {e}")
                            Err(e) => errors.push(format!("{vid}: {e}")),
                        }
                    }
                }
            }
            Ok(json!({
                "ok": true,
                "ok_count": ok_count,
                "failed_count": errors.len(),
                "errors": errors,
            }))
        }
        "move_failed_out" => {
            let paths = arg_str_list(args, 0, "paths")?;
            let mut moved = 0usize;
            let mut errors: Vec<String> = Vec::new();
            let mut old_dirs: Vec<String> = Vec::new();
            for fp in &paths {
                let p = std::path::Path::new(fp);
                if !p.is_file() {
                    errors.push(format!("{}: 文件不存在", file_name_of(fp)));
                    continue;
                }
                let parent_name = p
                    .parent()
                    .and_then(|d| d.file_name())
                    .map(|n| n.to_string_lossy().to_lowercase())
                    .unwrap_or_default();
                if parent_name != "_failed" && parent_name != hammy_engine::dedup::DUPLICATES_DIR {
                    errors.push(format!("{}: 不在排除目录中", file_name_of(fp)));
                    continue;
                }
                let Some(dest_dir) = p.parent().and_then(|d| d.parent()) else {
                    errors.push(format!("{}: 不在排除目录中", file_name_of(fp)));
                    continue;
                };
                let src_long = hammy_engine::utils::to_long_path(p);
                let (dest, status) = hammy_engine::naming::resolve_collision(
                    dest_dir,
                    &p.file_stem()
                        .map(|s| s.to_string_lossy())
                        .unwrap_or_default(),
                    &p.extension()
                        .map(|e| format!(".{}", e.to_string_lossy()))
                        .unwrap_or_default(),
                    &src_long,
                    100,
                );
                match status {
                    hammy_engine::naming::CollisionStatus::Error => {
                        errors.push(format!("{}: 上级目录存在同名冲突", file_name_of(fp)));
                        continue;
                    }
                    hammy_engine::naming::CollisionStatus::Skipped => continue,
                    hammy_engine::naming::CollisionStatus::Ok => {}
                }
                match dest {
                    Some(dest) => {
                        match std::fs::rename(&src_long, hammy_engine::utils::to_long_path(&dest)) {
                            Ok(()) => {
                                moved += 1;
                                if let Some(d) = p.parent() {
                                    old_dirs.push(d.to_string_lossy().to_string());
                                }
                            }
                            Err(e) => errors.push(format!("{}: {e}", file_name_of(fp))),
                        }
                    }
                    None => errors.push(format!("{}: 上级目录存在同名冲突", file_name_of(fp))),
                }
            }
            services::discovery::prune_excluded_dirs(&old_dirs);
            let scan = services::discovery::scan_all();
            Ok(json!({"ok": true, "moved": moved, "errors": errors, "scan": scan}))
        }
        // 深色标题栏（Python set_titlebar_dark 对位；core.js 主题切换时调用）
        "set_titlebar_dark" => {
            let dark = args.first().and_then(Value::as_bool).unwrap_or(false);
            Ok(set_titlebar_dark(app, dark))
        }
        // Bing 搜索（Python open_bing_search 对位）
        "open_bing_search" => {
            let query = arg_str(args, 0, "query")?;
            // urllib.parse.quote 对位：非保留字符按 UTF-8 百分号编码
            let mut encoded = String::new();
            for b in query.bytes() {
                match b {
                    b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                        encoded.push(b as char)
                    }
                    _ => encoded.push_str(&format!("%{b:02X}")),
                }
            }
            let url = format!("https://bing.com/search?q={encoded}");
            if let Err(e) = shell_integrations::open_url_default_browser(&url) {
                return Ok(json!({"ok": false, "error": format!("打开浏览器失败: {e}")}));
            }
            Ok(json!({"ok": true}))
        }
        // 未知方法显式报错（禁静默假成功）
        other => Err(format!("未实现的 API 方法: {other}")),
    }
}

// ═══ 命令辅助 ════════════════════════════════════════════════════════

/// Python `_fmt_size` 对位（GB 2 位 / MB 1 位 / KB 0 位）。
pub(crate) fn fmt_size(size: u64) -> String {
    if size >= 1024 * 1024 * 1024 {
        format!("{:.2} GB", size as f64 / 1024.0 / 1024.0 / 1024.0)
    } else if size >= 1024 * 1024 {
        format!("{:.1} MB", size as f64 / 1024.0 / 1024.0)
    } else if size >= 1024 {
        format!("{:.0} KB", size as f64 / 1024.0)
    } else {
        format!("{size} B")
    }
}

/// Python `{path, name, dir}` 条目（find_duplicates 的 keeps/remove 项）。
fn entry_item(p: &str) -> Value {
    let path = std::path::Path::new(p);
    json!({
        "path": p,
        "name": path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
        "dir": path.parent().map(|d| d.to_string_lossy()).unwrap_or_default(),
    })
}

fn file_name_of(p: &str) -> String {
    std::path::Path::new(p)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| p.to_string())
}

/// FormatFixer 全局单例（Python 模块级全局对位）。
fn format_fixer() -> &'static hammy_engine::format_fix::FormatFixer {
    static FIXER: std::sync::OnceLock<hammy_engine::format_fix::FormatFixer> =
        std::sync::OnceLock::new();
    FIXER.get_or_init(hammy_engine::format_fix::FormatFixer::new)
}

/// ffmpeg 工具定位（Python 全局 ffmpeg_tools 对位）。
fn ffmpeg_tools() -> Result<hammy_engine::dependencies::FFmpegTools, String> {
    hammy_engine::dependencies::ensure_ffmpeg(&services::env::app_root()).map_err(|e| e.to_string())
}

/// 参数取字符串（等价 Python TypeError 上抛路径）。
fn arg_str(args: &[Value], idx: usize, name: &str) -> Result<String, String> {
    args.get(idx)
        .and_then(Value::as_str)
        .map(|s| s.to_string())
        .ok_or_else(|| format!("参数 {name} 必须是字符串"))
}

/// 参数取字符串数组（等价 Python TypeError 上抛路径）。
fn arg_str_list(args: &[Value], idx: usize, name: &str) -> Result<Vec<String>, String> {
    args.get(idx)
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .ok_or_else(|| format!("参数 {name} 必须是列表"))
}

/// [[video_id, video_path], ...] 参数解析（Python item[0]/item[1] 取值对位）。
fn parse_pair_items(args: &[Value]) -> Result<Vec<(String, String)>, String> {
    let Some(arr) = args.first().and_then(Value::as_array) else {
        return Err("参数 items 必须是列表".to_string());
    };
    Ok(arr
        .iter()
        .filter_map(|it| {
            let pair = it.as_array()?;
            Some((
                pair.first()?.as_str()?.to_string(),
                pair.get(1)?.as_str()?.to_string(),
            ))
        })
        .collect())
}

/// Python `{"ok": True, **result}` 对位。
fn merge_ok(r: Value) -> Value {
    let Some(dst) = r.as_object() else {
        return r;
    };
    // ok 键插在最前（Python 字面量序）
    let mut out = serde_json::Map::new();
    out.insert("ok".to_string(), json!(true));
    for (k, v) in dst {
        if k != "ok" {
            out.insert(k.clone(), v.clone());
        }
    }
    Value::Object(out)
}

/// 开关提示词示例（Python `set_prompt_use_example` 对位；建键须走 insert）。
fn set_prompt_use_example(enabled: bool) -> Result<Value, String> {
    services::config_store::update_config(|cfg| {
        cfg.insert("prompt_use_example".to_string(), json!(enabled));
        services::workspace_store::Mutate::Modified
    })
    .map_err(|e| format!("更新配置失败: {e}"))?;
    Ok(json!({"ok": true, "use_example": enabled}))
}

/// 开关缩略图优化（Python `set_prompt_thumb_optimize` 对位）。
fn set_prompt_thumb_optimize(enabled: bool) -> Result<Value, String> {
    services::config_store::update_config(|cfg| {
        if !cfg.get("video").is_some_and(Value::is_object) {
            cfg.insert("video".to_string(), json!({}));
        }
        // 索引赋值缺失键自动插入（= Python dict.update）
        cfg["video"]["frame_time_tags"] = json!(if enabled { 2 } else { 0 });
        services::workspace_store::Mutate::Modified
    })
    .map_err(|e| format!("更新配置失败: {e}"))?;
    Ok(json!({"ok": true, "thumb_optimize": enabled}))
}

/// 多源添加（Python `add_sources` 对位）。
fn add_sources(args: &[Value]) -> Result<Value, String> {
    let Some(paths_val) = args.first() else {
        return Ok(json!({"error": "paths 必须是列表"}));
    };
    let Some(paths) = paths_val.as_array() else {
        return Ok(json!({"error": "paths 必须是列表"}));
    };
    let mut valid: Vec<String> = Vec::new();
    for p in paths {
        let Some(p) = p.as_str() else { continue };
        if p.is_empty() {
            continue;
        }
        let path = std::path::Path::new(p);
        let r = if path.is_dir() {
            services::workspace_store::add_root(p)
        } else if path.is_file() {
            services::workspace_store::add_adhoc_files(std::slice::from_ref(&p.to_string()))
        } else {
            continue;
        };
        // Python 对位 except Exception → {"error": f"添加源失败: {e}"}（不扫描）
        if let Err(e) = r {
            return Ok(json!({"error": format!("添加源失败: {e}")}));
        }
        valid.push(p.to_string());
    }
    let import_counts = services::nfo_import::import_from_sources(&valid).ok();
    let mut result = services::discovery::scan_all();
    if let Some(counts) = import_counts {
        result["nfo_import"] = counts;
    }
    Ok(result)
}

/// 启动批处理（Python `ProcessingMixin.process` 对位）。
fn process_cmd(
    app: &AppHandle,
    args: &[Value],
    state: &State<'_, AppState>,
) -> Result<Value, String> {
    let paths = arg_str_list(args, 0, "paths")?;
    // Python _process_lock 语义由 runner.start_lock 提供

    // [N/M] 进度行解析（Python `^\s*\[(\d+)/(\d+)\]` 对位）
    let progress_re = |line: &str| -> Option<(i64, i64)> {
        let t = line.trim_start();
        let rest = t.strip_prefix('[')?;
        let (a, rest) = rest.split_once('/')?;
        let (b, _) = rest.split_once(']')?;
        if a.is_empty()
            || b.is_empty()
            || !a.bytes().all(|c| c.is_ascii_digit())
            || !b.bytes().all(|c| c.is_ascii_digit())
        {
            return None;
        }
        Some((a.parse::<i64>().ok()?, b.parse::<i64>().ok()?))
    };

    let app_log = app.clone();
    let app_progress = app.clone();
    let app_file_done = app.clone();
    let app_done = app.clone();
    let runner = Arc::clone(&state.runner);
    let callbacks = runner::RunCallbacks {
        on_log: Some(Arc::new(move |level, line| {
            push_ui(&app_log, "appendLog", &[json!(line), json!(level)]);
            if let Some((cur, tot)) = progress_re(line) {
                push_ui(&app_log, "setProgress", &[json!(cur), json!(tot)]);
            }
        })),
        on_progress: Some(Arc::new(move |cur, tot| {
            push_ui(&app_progress, "setProgress", &[json!(cur), json!(tot)]);
        })),
        on_file_done: Some({
            Arc::new(move |entry: &Value| {
                push_ui(&app_file_done, "onFileDone", std::slice::from_ref(entry));
            })
        }),
        on_done: Some(Arc::new(move |summary: Value| {
            let result = services::discovery::scan_all();
            push_ui(&app_done, "onProcessDone", &[summary, result]);
        })),
    };
    // Python 对位：集成开启时先算启动预案，首任务前经 ReadyGate ensure
    let plan = if services::llama_integration::is_active() {
        services::llama_cpp::llama_launch_plan()
    } else {
        None
    };
    let llama = plan.map(|plan| {
        let override_json = plan.get("override").cloned();
        runner::LlamaIntegration {
            ensure: Arc::new(move |stop: &dyn CancelFlag| {
                services::llama_cpp::llama_start_and_wait(&plan, stop)
            }),
            override_json,
        }
    });
    let r = runner.run(paths, callbacks, llama);
    Ok(r)
}

/// 原生标题栏明暗同步（DWM 属性 20，Win10 < 1809 回退属性 19）。
fn set_titlebar_dark(app: &AppHandle, dark: bool) -> Value {
    let Some(win) = app.get_webview_window("main") else {
        return json!({"ok": false, "error": "window native form unavailable"});
    };
    match set_window_dark_titlebar(&win, dark) {
        Ok(()) => json!({"ok": true}),
        Err(e) => json!({"ok": false, "error": e}),
    }
}

#[cfg(windows)]
fn set_window_dark_titlebar(win: &tauri::WebviewWindow, dark: bool) -> Result<(), String> {
    use windows_sys::Win32::Graphics::Dwm::DwmSetWindowAttribute;
    // tauri HWND 与 windows-sys 裸指针同构
    let hwnd = win.hwnd().map_err(|e| e.to_string())?.0;
    let value: i32 = if dark { 1 } else { 0 };
    let hr = unsafe {
        DwmSetWindowAttribute(
            hwnd,
            20,
            std::ptr::from_ref(&value).cast(),
            std::mem::size_of::<i32>() as u32,
        )
    };
    if hr != 0 {
        // 属性 20 在 Win10 < 1809 不存在，回退到旧的 19
        unsafe {
            DwmSetWindowAttribute(
                hwnd,
                19,
                std::ptr::from_ref(&value).cast(),
                std::mem::size_of::<i32>() as u32,
            )
        };
    }
    Ok(())
}

#[cfg(not(windows))]
fn set_window_dark_titlebar(_win: &tauri::WebviewWindow, _dark: bool) -> Result<(), String> {
    Ok(())
}

/// JS 推送队列上限（Python `constants.py PUSH_QUEUE_MAX`）。
const PUSH_QUEUE_MAX: usize = 200;
/// 连续推送失败达到该阈值后暂停（Python `js_push.py` 同值）。
const PUSH_FAIL_PAUSE_THRESHOLD: usize = 50;
const PUSH_FAIL_PAUSE: Duration = Duration::from_secs(5);

struct UiPushState {
    /// 前端已注册 `ui` 监听（bridge.js invoke `ui_ready`）。
    ready: bool,
    queue: VecDeque<Value>,
    failures: usize,
    paused_until: Option<Instant>,
}

static UI_PUSH: OnceLock<Mutex<UiPushState>> = OnceLock::new();

fn ui_push_state() -> &'static Mutex<UiPushState> {
    UI_PUSH.get_or_init(|| {
        Mutex::new(UiPushState {
            ready: false,
            queue: VecDeque::new(),
            failures: 0,
            paused_until: None,
        })
    })
}

fn emit_ui(app: &AppHandle, payload: &Value, method: &str) -> bool {
    if let Err(e) = app.emit("ui", payload.clone()) {
        // Python js_push flush 失败写 stderr（不进 GUI 日志）的对位
        log_bridge::stderr_line(&format!("[js_push] push_ui {method} 失败: {e}"));
        return false;
    }
    true
}

/// 入队并按上限裁剪（丢弃最旧）。
fn queue_push(st: &mut UiPushState, payload: Value) {
    st.queue.push_back(payload);
    while st.queue.len() > PUSH_QUEUE_MAX {
        st.queue.pop_front();
    }
}

/// 发送并按连续失败计数决定是否暂停；暂停期内消息保留在队列。
fn deliver_ui(st: &mut UiPushState, app: &AppHandle, payload: Value) {
    let method = payload
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if emit_ui(app, &payload, &method) {
        st.failures = 0;
        return;
    }
    st.failures += 1;
    if st.failures >= PUSH_FAIL_PAUSE_THRESHOLD {
        log_bridge::stderr_line(&format!(
            "[js_push] 连续失败 {} 条，WebView 可能已断开，暂停推送 {}s",
            st.failures,
            PUSH_FAIL_PAUSE.as_secs()
        ));
        st.failures = 0;
        let until = Instant::now() + PUSH_FAIL_PAUSE;
        st.paused_until = Some(until);
        // 暂停到期后主动补发，避免批处理末尾消息滞留
        let app = app.clone();
        std::thread::spawn(move || {
            std::thread::sleep(PUSH_FAIL_PAUSE);
            let mut st = ui_push_state().lock().unwrap_or_else(|e| e.into_inner());
            if st.paused_until == Some(until) {
                st.paused_until = None;
                flush_ui_queue(&mut st, &app);
            }
        });
    }
}

/// 补发队列；命中暂停阈值时中止，剩余消息留在队列。
fn flush_ui_queue(st: &mut UiPushState, app: &AppHandle) {
    while let Some(payload) = st.queue.pop_front() {
        deliver_ui(st, app, payload);
        if st.paused_until.is_some() {
            break;
        }
    }
}

/// 事件桥：Rust → 前端 `window.__ui.<method>`（Python js_push 对位；`ui_ready` 前入队补发）。
pub fn push_ui(app: &AppHandle, method: &str, args: &[Value]) {
    let payload = json!({"method": method, "args": args});
    let mut st = ui_push_state().lock().unwrap_or_else(|e| e.into_inner());
    if !st.ready {
        queue_push(&mut st, payload);
        return;
    }
    if let Some(until) = st.paused_until {
        if Instant::now() < until {
            queue_push(&mut st, payload);
            return;
        }
        st.paused_until = None;
        flush_ui_queue(&mut st, app);
        if st.paused_until.is_some() {
            queue_push(&mut st, payload);
            return;
        }
    }
    deliver_ui(&mut st, app, payload);
}

/// 前端 `ui` 监听就绪：补发积压队列。
pub fn mark_ui_ready(app: &AppHandle) {
    let mut st = ui_push_state().lock().unwrap_or_else(|e| e.into_inner());
    st.ready = true;
    flush_ui_queue(&mut st, app);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::test_util::test_lock;
    use crate::services::workspace_paths::set_workspace_root_for_tests;
    use crate::services::workspace_store::reset_for_tests;

    struct TempWs(std::path::PathBuf);

    impl Drop for TempWs {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn temp_ws(tag: &str) -> TempWs {
        let dir = std::env::temp_dir().join(format!(
            "hammy_lib_test_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        TempWs(dir)
    }

    /// 回归：config.json 无 prompt_use_example 键时索引赋值 panic。
    #[test]
    fn set_prompt_use_example_creates_missing_key() {
        let _g = test_lock();
        let ws = temp_ws("use_example");
        set_workspace_root_for_tests(ws.0.clone());
        reset_for_tests();
        let r = set_prompt_use_example(true).unwrap();
        assert_eq!(r, json!({"ok": true, "use_example": true}));
        let cfg = services::config_store::load_config().unwrap();
        assert_eq!(cfg.get("prompt_use_example"), Some(&json!(true)));
        let r = set_prompt_use_example(false).unwrap();
        assert_eq!(r, json!({"ok": true, "use_example": false}));
        let cfg = services::config_store::load_config().unwrap();
        assert_eq!(cfg.get("prompt_use_example"), Some(&json!(false)));
    }

    /// 回归：config.json 缺 video 段时 Map 索引赋值 panic。
    #[test]
    fn set_prompt_thumb_optimize_creates_missing_video_section() {
        let _g = test_lock();
        let ws = temp_ws("thumb_opt");
        set_workspace_root_for_tests(ws.0.clone());
        reset_for_tests();

        let r = set_prompt_thumb_optimize(true).unwrap();
        assert_eq!(r, json!({"ok": true, "thumb_optimize": true}));
        let cfg = services::config_store::load_config().unwrap();
        assert_eq!(cfg["video"]["frame_time_tags"], json!(2));

        let r = set_prompt_thumb_optimize(false).unwrap();
        assert_eq!(r, json!({"ok": true, "thumb_optimize": false}));
        let cfg = services::config_store::load_config().unwrap();
        assert_eq!(cfg["video"]["frame_time_tags"], json!(0));
    }
}
