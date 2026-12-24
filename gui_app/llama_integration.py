"""本地推理集成与编排：OpenAI 覆盖参数、自启/按需拉起、配置保存与状态聚合。"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .config_store import load_llama_config, load_llama_model_configs, update_llama_config
from .env import open_browser_url
from .js_push import js_pusher
from batch_rename.utils import safe_int

DEFAULT_MODEL = "model"
DEFAULT_API_KEY = "not-needed"


def _push_log(msg: str, level: str = "info") -> None:
    js_pusher.push("appendLog", msg, level)


def _push_llama_log(msg: str) -> None:
    js_pusher.push("appendLlamaLog", msg)


def is_active() -> bool:
    """集成是否生效：llama 模块启用 + 集成开关开启 + llama.cpp 已安装。"""
    from .config_store import load_llama_config as _load_cfg
    llama = _load_cfg()
    if not llama.get("enabled", False) or not llama.get("integrate", False):
        return False
    from .llama_cpp import EXE_NAME, LLAMA_DIR
    return (LLAMA_DIR / EXE_NAME).is_file()


def build_override(host: str, port: int, parallel: int) -> Dict[str, Any]:
    """构建本地 llama-server 的 OpenAI 兼容覆盖参数。"""
    from .llama_cpp import local_host
    return {
        "model": DEFAULT_MODEL,
        "api_key": DEFAULT_API_KEY,
        "base_url": f"http://{local_host(host)}:{port}/v1",
        "ai_workers": max(1, int(parallel)),
    }


def ai_override() -> Optional[Dict[str, Any]]:
    """集成激活时返回覆盖值；未激活返回 None。"""
    if not is_active():
        return None
    from .config_store import (
        load_llama_config as _load_cfg,
        load_llama_model_configs as _load_mcfgs,
    )
    from .llama_models import DEFAULTS, model_cfg_for
    llama = _load_cfg()
    target = str(llama.get("last_model") or "")
    model_cfg = model_cfg_for(target, _load_mcfgs())[1]
    host = str(model_cfg.get("host") or DEFAULTS["host"])
    port = int(model_cfg.get("port") or DEFAULTS["port"])
    try:
        workers = max(1, int(model_cfg.get("parallel") or DEFAULTS["parallel"]))
    except (TypeError, ValueError):
        workers = DEFAULTS["parallel"]
    return build_override(host, port, workers)


def llama_settle(stop_event: threading.Event) -> bool:
    """轮询 llama 状态至就绪；失败/停止返回 False。"""
    from .llama_cpp import get_status
    while not stop_event.is_set():
        st = get_status()
        if st.get("running") and not st.get("starting"):
            return True
        if st.get("launch_failed"):
            return False
        if not (st.get("running") or st.get("starting")):
            return False
        time.sleep(0.5)
    return False


def record_last_model(path: str) -> None:
    """记录本次成功运行的模型路径。"""
    path = str(path or "").strip()
    if not path:
        return

    def _mutate(c):
        c["last_model"] = path
        return c

    update_llama_config(_mutate)


def launch_and_record(target: str, params: Dict[str, Any],
                      fail_prefix: str = "") -> Dict[str, Any]:
    from .llama_cpp import launch as _launch
    r = _launch(target, params, log_fn=_push_log, server_log_fn=_push_llama_log)
    if r.get("ok"):
        record_last_model(r.get("model") or target or "")
    elif fail_prefix:
        _push_log(f"{fail_prefix}：{r.get('error', '未知错误')}")
    return r


def _autostart_target() -> str:
    llama_cfg = load_llama_config()
    for key in ("last_model", "model"):
        target = str(llama_cfg.get(key) or "")
        if target and Path(target).is_file():
            return target
    return ""


def _autostart_params(target: str) -> Dict[str, Any]:
    from .llama_models import model_cfg_for
    mcfg = model_cfg_for(target, load_llama_model_configs())[1]
    return {k: v for k, v in mcfg.items() if v is not None}


def get_llama_status() -> Dict[str, Any]:
    """获取 llama.cpp 安装/运行状态与模型配置。"""
    from .llama_cpp import DEFAULTS, ensure_model_configs, get_status, model_cfg_for
    st = get_status()
    ensure_model_configs(st.get("models") or [])
    llama_cfg = load_llama_config()
    target = str(llama_cfg.get("last_model") or llama_cfg.get("model") or "")
    mcfg = model_cfg_for(target, load_llama_model_configs())[1]
    st["config"] = {
        **DEFAULTS,
        **llama_cfg,
        **({"parallel": mcfg["parallel"]} if mcfg.get("parallel") is not None else {}),
        "integrate": bool(llama_cfg.get("integrate", False)),
    }
    st["model_configs"] = load_llama_model_configs()
    st["defaults"] = DEFAULTS
    st["enabled"] = bool(llama_cfg.get("enabled", False))
    return st


def auto_run_llama() -> Dict[str, Any]:
    """程序启动时按开关自动启动上次使用的模型。"""
    from .llama_cpp import get_status
    llama_cfg = load_llama_config()
    if not llama_cfg.get("enabled", False):
        return {"ok": False, "skipped": "module_disabled"}
    if not llama_cfg.get("auto_run", False):
        return {"ok": False, "skipped": "auto_run_off"}
    st = get_status()
    if not st.get("ready"):
        return {"ok": False, "skipped": "not_installed"}
    if st.get("running"):
        return {"ok": False, "skipped": "already_running"}

    target = _autostart_target()
    _push_log("检测到自动运行已开启，正在启动本地推理服务…")
    r = launch_and_record(target, _autostart_params(target), fail_prefix="自动运行启动失败")
    if r.get("ok"):
        _push_log("自动运行启动成功。")
    return r


def ensure_llama_running() -> Dict[str, Any]:
    """字幕翻译前置保障：服务未运行时自动拉起。"""
    from .llama_cpp import get_status
    if not load_llama_config().get("enabled", False):
        return {"ok": False, "error": "llama.cpp 总开关已关闭，无法自动启动服务"}
    st = get_status()
    if st.get("starting"):
        return {"ok": True, "ready": False, "starting": True}
    if st.get("running"):
        return {"ok": True, "ready": True}
    if not st.get("ready"):
        return {"ok": False, "error": "llama.cpp 未安装，请先在扩展功能页安装"}

    target = _autostart_target()
    _push_log("本地推理服务未运行，正在自动启动…")
    return launch_and_record(target, _autostart_params(target),
                             fail_prefix="本地推理服务自动启动失败")


def llama_launch_plan() -> Optional[Dict[str, Any]]:
    """预解析集成启动目标、参数与覆盖值。"""
    from .llama_cpp import DEFAULTS, get_status
    if not load_llama_config().get("enabled", False):
        return None
    st = get_status()
    if not st.get("ready"):
        return None
    target = _autostart_target()
    params = _autostart_params(target)
    if st.get("running") and st.get("port"):
        params["port"] = st["port"]
    port = safe_int(params.get("port"), DEFAULTS["port"])
    parallel = max(1, safe_int(params.get("parallel"), DEFAULTS["parallel"]))
    host = str(params.get("host") or DEFAULTS["host"])
    return {"target": target, "params": params,
            "already_running": bool(st.get("running")),
            "override": build_override(host, port, parallel)}


def llama_start_and_wait(plan: Dict[str, Any], stop_event: threading.Event) -> bool:
    """按预解析计划启动 llama-server 并阻塞至就绪。"""
    if not plan.get("already_running"):
        target = plan.get("target") or ""
        launch_and_record(target, plan.get("params") or {},
                          fail_prefix="本地推理服务自动启动失败")
    return llama_settle(stop_event)


def open_llama_webui() -> Dict[str, Any]:
    """用默认浏览器打开 llama-server webui。"""
    from .llama_cpp import DEFAULTS, get_status, local_host, model_cfg_for
    st = get_status()
    if not st.get("running"):
        return {"ok": False, "error": "本地推理服务未运行，请先启动服务"}
    _, mcfg = model_cfg_for(st.get("model") or "", load_llama_model_configs())
    host = local_host(mcfg.get("host") or DEFAULTS["host"])
    return open_browser_url(f"http://{host}:{st['port']}/")


def set_llama_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """保存 llama.cpp 全局与 per-model 配置。"""
    from .llama_models import (
        DEFAULTS, GLOBAL_ONLY_KEYS, apply_model_configs, purge_stale_after_dir_change,
    )
    cfg = dict(cfg or {})
    old_dir = new_dir = None

    def _mutate(c):
        nonlocal old_dir, new_dir
        old_dir = str(c.get("models_dir") or "")
        for k, v in cfg.items():
            if v is not None and k in GLOBAL_ONLY_KEYS:
                c[k] = bool(v) if k == "integrate" else v
        new_dir = str(c.get("models_dir") or "")
        return c

    update_llama_config(_mutate)
    if old_dir is not None and old_dir != new_dir:
        purge_stale_after_dir_change(old_dir, new_dir)
    apply_model_configs(cfg)
    final = load_llama_config()
    cfg_full = {**DEFAULTS, **final, "integrate": bool(final.get("integrate", False))}
    return {"ok": True, "config": cfg_full}
