"""扩展功能 API：llama.cpp / 语音转写 / Hammy-tagger / 向量检索（薄适配层）。"""
from __future__ import annotations

import shutil
from typing import Any, Dict, List

from .. import llama_integration, tagger_service, transcribe_service
from ..config_store import (
    load_tagger_config, load_transcribe_config,
    update_llama_config, update_tagger_config, update_transcribe_config,
)
from ..js_push import js_pusher
from ..task_locks import (
    gpu_stop_event, gpu_task_lock,
    install_lock, install_slot, install_stop_event,
)
from ..workspace_paths import LLAMA_CONFIG_FILE
from batch_rename.utils import safe_float, safe_int


def _push_log(msg: str, level: str = "info") -> None:
    js_pusher.push("appendLog", msg, level)


class ExperimentalMixin:
    """扩展功能相关 API。"""

    # ── GPU 任务 / 安装停止 ──

    def stop_gpu_task(self) -> Dict[str, Any]:
        if not gpu_task_lock.locked():
            return {"ok": False, "error": "当前没有运行中的任务"}
        if gpu_stop_event.is_set():
            return {"ok": True, "message": "已在停止中"}
        gpu_stop_event.set()
        _push_log("正在停止当前任务（进行中的步骤完成后生效）…")
        return {"ok": True}

    def stop_install(self) -> Dict[str, Any]:
        if not install_lock.locked():
            return {"ok": False, "error": "当前没有正在进行的安装"}
        if install_stop_event.is_set():
            return {"ok": True, "message": "已在停止中"}
        install_stop_event.set()
        from .. import models_downloader
        models_downloader.set_cancel()
        _push_log("正在停止安装…")
        return {"ok": True}

    # ── UV 包管理工具 ──

    def clean_uv_cache(self) -> Dict[str, Any]:
        from ..installer import clean_uv_cache as _clean
        with install_slot(clear_stop=False) as ok:
            if not ok:
                return {"ok": False, "error": "已有模块正在安装，请等待完成后再清理缓存"}
            return _clean(log_fn=_push_log)

    def uninstall_uv(self) -> Dict[str, Any]:
        from ..installer import uninstall_uv as _uninstall
        with install_slot(clear_stop=False) as ok:
            if not ok:
                return {"ok": False, "error": "已有模块正在安装，请等待完成后再卸载 UV"}
            return _uninstall(log_fn=_push_log)

    def _auto_clean_uv_cache(self) -> None:
        from ..installer import clean_uv_cache
        clean_uv_cache(log_fn=_push_log)

    # ── 扩展功能页聚合状态 ──

    def get_experimental_status(self) -> Dict[str, Any]:
        from ..installer import get_uv_status
        cfg = self.get_config()
        return {
            "cfg": cfg,
            "uv": get_uv_status(),
            "llama": self.get_llama_status(),
            "tagger": self.get_tagger_status(),
            "transcribe": self.get_transcribe_status(),
            "ragvec": self._rag_vec_status(cfg.get("experimental") or {}),
        }

    def _rag_vec_status(self, exp: Dict[str, Any]) -> Dict[str, Any]:
        from ..ort_embedding import get_status
        status = get_status()
        status["enabled"] = bool(exp.get("rag_vec_enabled", False))
        status["cfg"] = {
            "threshold": safe_float(exp.get("rag_vec_threshold"), 0.45),
            "top_n": safe_int(exp.get("rag_vec_top_n"), 20),
        }
        return status

    def get_rag_vec_mirrors(self) -> Dict[str, Any]:
        from ..installer import detect_gpu_cached, ver_tuple
        gpu = detect_gpu_cached()
        has_gpu = bool(gpu.get("has_nvidia"))
        rec = "gpu" if has_gpu and ver_tuple(gpu.get("cuda_max", "")) >= (13, 2) else "cpu"
        if has_gpu and rec == "cpu":
            gpu_desc = (f"检测到驱动支持 CUDA {gpu.get('cuda_max') or '?'}，"
                        "GPU 版需 ≥580：请升级驱动，或选择 CPU 版")
        elif has_gpu:
            gpu_desc = "N 卡加速，约 1.27GB"
        else:
            gpu_desc = "未检测到 NVIDIA 显卡"
        return {
            "gpu": gpu,
            "devices": [
                {"id": "gpu", "name": "GPU（fp32 模型）", "desc": gpu_desc, "recommended": rec == "gpu"},
                {"id": "cpu", "name": "CPU（int8 模型）", "desc": "约 345MB", "recommended": rec == "cpu"},
            ],
        }

    def install_rag_vec(self, device: str = "gpu") -> Dict[str, Any]:
        from ..ort_embedding import install_dependencies
        with install_slot() as ok:
            if not ok:
                return {"ok": False, "error": "已有模块正在安装，请等待完成后再试"}
            r = install_dependencies(device=device, log_fn=_push_log,
                                     stop_event=install_stop_event)
            if r.get("ok"):
                self._auto_clean_uv_cache()
            return r

    def remove_rag_vec(self) -> Dict[str, Any]:
        from ..ort_embedding import remove_ort_embedding as _remove
        with install_slot(clear_stop=False) as ok:
            if not ok:
                return {"ok": False, "error": "已有模块正在安装，请等待完成后再卸载"}
            return _remove()

    def stop_rag_vec(self) -> Dict[str, Any]:
        from ..ort_embedding import get_status, stop_worker
        stop_worker()
        return {"ok": True, "message": "已停止嵌入后台进程",
                "worker_running": get_status().get("worker_running")}

    # ── Hammy Tagger ──

    def get_tagger_status(self) -> Dict[str, Any]:
        from ..tagger import get_status
        cfg = load_tagger_config()
        status = get_status()
        status["enabled"] = cfg.get("enabled", False)
        status["config"] = cfg
        return status

    def set_tagger_config(self, values: Dict[str, Any]) -> Dict[str, Any]:
        update_tagger_config(lambda c: c.update(values or {}))
        return {"ok": True}

    def set_tagger_enabled(self, enabled: bool) -> Dict[str, Any]:
        from ..tagger import TAGGER_DIR
        if not TAGGER_DIR.is_dir():
            return {"ok": True, "enabled": enabled}
        update_tagger_config(lambda c: c.update(enabled=enabled))
        return {"ok": True, "enabled": enabled}

    def get_tagger_mirrors(self) -> Dict[str, Any]:
        from ..tagger import get_mirrors_info
        return get_mirrors_info()

    def install_tagger(self, backend: str = "trt") -> Dict[str, Any]:
        from ..tagger import install_dependencies
        with install_slot() as ok:
            if not ok:
                return {"ok": False, "error": "已有模块正在安装，请等待完成后再试"}
            r = install_dependencies(backend=backend, log_fn=_push_log,
                                     stop_event=install_stop_event)
            if r.get("ok"):
                self._auto_clean_uv_cache()
                try:
                    from ..tagger import import_preset_terms
                    r["import"] = import_preset_terms(log_fn=_push_log)
                except Exception as e:
                    _push_log(f"预设标签导入失败（不影响标签生成，可卸载重装重试）: {e}", "err")
                    r["import"] = {"imported": 0, "skipped": 0, "error": str(e)}
            return r

    def remove_tagger(self) -> Dict[str, Any]:
        from ..tagger import remove_tagger as _remove
        with install_slot(clear_stop=False) as ok:
            if not ok:
                return {"ok": False, "error": "已有模块正在安装，请等待完成后再卸载"}
            return _remove()

    def detect_ip_tags(self, items: List) -> Dict[str, Any]:
        return tagger_service.detect_ip_tags(items)

    def get_tagger_tags(self, video_id: str) -> Dict[str, Any]:
        return tagger_service.get_tagger_tags(video_id)

    def clear_tagger_tags(self) -> Dict[str, Any]:
        from ..tagger import clear_tagger_tags
        clear_tagger_tags()
        return {"ok": True, "message": "已清除所有IP标签数据"}

    def delete_tagger_tag(self, video_id: str, group: str, name: str) -> Dict[str, Any]:
        if group not in ("character_tags", "ip_tags", "general_tags"):
            return {"ok": False, "error": f"无效的标签组: {group}"}
        from ..tagger import delete_tagger_tag
        return {"ok": True, "char_ip": delete_tagger_tag(video_id, group, name)}

    def get_tagger_tagged_ids(self) -> List[str]:
        from ..tagger import get_tagged_vids
        return get_tagged_vids()

    def get_tagger_all_tags(self) -> Dict[str, List[str]]:
        return tagger_service.get_tagger_all_tags()

    def get_tagger_category_ids(self) -> Dict[str, str]:
        from ..tagger import get_category_map
        return get_category_map()

    # ── 语音转写 ──

    def get_transcribe_status(self) -> Dict[str, Any]:
        from ..transcribe_cpp import get_status
        cfg = load_transcribe_config()
        status = get_status()
        status["enabled"] = cfg.get("enabled", False)
        status["config"] = cfg
        return status

    def set_transcribe_config(self, values: Dict[str, Any]) -> Dict[str, Any]:
        update_transcribe_config(lambda c: c.update(values or {}))
        return {"ok": True}

    def set_transcribe_enabled(self, enabled: bool) -> Dict[str, Any]:
        from ..transcribe_cpp import TRANSCRIBE_DIR
        if not TRANSCRIBE_DIR.is_dir():
            return {"ok": True, "enabled": enabled}
        update_transcribe_config(lambda c: c.update(enabled=enabled))
        return {"ok": True, "enabled": enabled}

    def install_transcribe(self, model: str = "sensevoice",
                           inject_model: str = "sensevoice") -> Dict[str, Any]:
        from ..transcribe_cpp import install_dependencies
        with install_slot() as ok:
            if not ok:
                return {"ok": False, "error": "已有模块正在安装，请等待完成后再试"}
            r = install_dependencies(model=model, inject_model=inject_model,
                                     log_fn=_push_log, stop_event=install_stop_event)
            if r.get("ok"):
                self._auto_clean_uv_cache()
            return r

    def download_transcribe_model(self, model_key: str = "") -> Dict[str, Any]:
        from ..transcribe_cpp import download_model
        if not model_key:
            return {"ok": False, "error": "未指定模型"}
        with install_slot(clear_stop=False) as ok:
            if not ok:
                return {"ok": False, "busy": True, "error": "已有模块正在安装，请等待完成后再试"}

            def _progress(ev: Dict[str, Any]):
                js_pusher.push("transcribeModelProgress", ev)

            try:
                result = download_model(model_key, log_fn=_push_log, progress_cb=_progress)
            except Exception as e:
                result = {"ok": False, "error": f"下载过程异常: {e}"}
            js_pusher.push("transcribeModelDone", result)
        return result

    def remove_transcribe(self) -> Dict[str, Any]:
        from ..transcribe_cpp import remove_transcribe as _remove
        with install_slot(clear_stop=False) as ok:
            if not ok:
                return {"ok": False, "error": "已有模块正在安装，请等待完成后再卸载"}
            return _remove()

    def detect_speech(self, items: List) -> Dict[str, Any]:
        return transcribe_service.detect_speech(items)

    def get_transcribe_transcript(self, video_id: str) -> Dict[str, Any]:
        return transcribe_service.get_transcript(video_id)

    def clear_transcribe_transcripts(self) -> Dict[str, Any]:
        return transcribe_service.clear_transcripts()

    def get_transcribe_transcribed_ids(self) -> List[str]:
        from ..transcribe_cpp import list_transcribed_vids
        return list_transcribed_vids()

    def export_srt(self, items: List) -> Dict[str, Any]:
        return transcribe_service.export_srt(items)

    def export_srt_translated(self, items: List) -> Dict[str, Any]:
        return transcribe_service.export_srt_translated(items)

    # ── llama.cpp 本地推理 ──

    def get_llama_status(self) -> Dict[str, Any]:
        return llama_integration.get_llama_status()

    def get_llama_stable(self) -> Dict[str, Any]:
        from ..llama_cpp import get_stable_release_assets
        return get_stable_release_assets()

    def get_llama_releases(self, force: bool = False) -> Dict[str, Any]:
        from ..llama_cpp import get_latest_release_assets
        try:
            return get_latest_release_assets(force=force)
        except Exception as e:
            return {"ok": False, "error": f"获取 llama.cpp 发布信息失败: {e}"}

    def install_llama(self, build_sel: str = "", proxy: str = "",
                      channel: str = "stable") -> Dict[str, Any]:
        from ..llama_cpp import install as _install
        if not build_sel:
            return {"ok": False, "error": "未指定构建"}
        with install_slot() as ok:
            if not ok:
                return {"ok": False, "error": "已有模块正在安装，请等待完成后再试"}
            try:
                return _install(build_sel, log_fn=_push_log, proxy=proxy,
                                stop_event=install_stop_event, channel=channel)
            except Exception as e:
                return {"ok": False, "error": f"安装过程异常: {e}"}

    def remove_llama(self) -> Dict[str, Any]:
        from ..llama_cpp import remove as _remove
        with install_slot(clear_stop=False) as ok:
            if not ok:
                return {"ok": False, "error": "已有模块正在安装，请等待完成后再卸载"}
            r = _remove(log_fn=_push_log)
            if r.get("ok"):
                shutil.rmtree(LLAMA_CONFIG_FILE.parent, ignore_errors=True)
            return r

    def scan_llama_models(self) -> Dict[str, Any]:
        from ..llama_cpp import ensure_model_configs, get_models_dir, scan_models
        models = scan_models(force=True)
        ensure_model_configs(models)
        return {"ok": True, "models": models, "models_dir": str(get_models_dir())}

    def launch_llama(self, model_path: str = "", params: Dict[str, Any] = None) -> Dict[str, Any]:
        return llama_integration.launch_and_record(model_path or "", dict(params or {}))

    def ensure_llama_running(self) -> Dict[str, Any]:
        return llama_integration.ensure_llama_running()

    def stop_llama(self) -> Dict[str, Any]:
        from ..llama_cpp import stop as _stop
        return _stop(log_fn=_push_log, grace=2.0)

    def open_llama_webui(self) -> Dict[str, Any]:
        return llama_integration.open_llama_webui()

    def set_llama_config(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        return llama_integration.set_llama_config(cfg)

    def set_llama_enabled(self, enabled: bool) -> Dict[str, Any]:
        from ..llama_cpp import LLAMA_DIR, stop as _stop
        if not LLAMA_DIR.is_dir():
            return {"ok": True, "enabled": enabled}
        if not enabled:
            r = _stop(log_fn=_push_log, grace=2.0)
            if not r.get("ok"):
                return {"ok": False, "error": f"停止本地推理服务失败: {r.get('error', '未知错误')}"}
        update_llama_config(lambda c: c.update(enabled=enabled))
        return {"ok": True, "enabled": enabled}
