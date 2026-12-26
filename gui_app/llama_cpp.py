"""llama.cpp 服务生命周期管理（启动/停止/让出显存）与模块门面。"""
from __future__ import annotations

import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from .env import APP_ROOT, make_logger
from .js_push import js_pusher
from .llama_install import (
    InstallCancelled,
    STABLE_BUILD_TAG,
    STABLE_VERSION,
    get_latest_release_assets,
    get_stable_release_assets,
    install,
    remove,
)
from .llama_models import (
    DEFAULTS,
    GLOBAL_ONLY_KEYS,
    MODELS_DIR,
    find_draft_model,
    model_layers,
    pick_mmproj,
    apply_model_configs,
    ensure_model_configs,
    get_models_dir,
    model_cfg_for,
    model_config_updates,
    purge_stale_after_dir_change,
    scan_mmprojs,
    scan_models,
)
from batch_rename.env import SUBPROCESS_KWARGS
from batch_rename.subprocess_registry import register_subprocess, unregister_subprocess
from batch_rename.utils import safe_int

# ── 路径与常量 ──
LLAMA_DIR = APP_ROOT / "llama.cpp"
EXE_NAME = "llama-server.exe"
_HEALTH_TIMEOUT_SEC = 90.0
_OUT_TAIL_MAX = 30

# ── 运行时状态 ──
_llama_proc: Optional[subprocess.Popen] = None
_llama_state: Dict[str, Any] = {
    "running": False, "pid": None, "port": None, "model": None,
    "starting": False,
    "launch_failed": None,
    "port_conflict": None,
}
_state_lock = threading.Lock()
_launch_lock = threading.Lock()
_stderr_log = make_logger("llama")


def _notify_state_change() -> None:
    """启动/停止状态变化后通知前端刷新顶部胶囊。"""
    js_pusher.push("llamaStateChanged")


def running_pid() -> Optional[int]:
    """返回当前存活的 llama-server PID；未运行返回 None。"""
    with _state_lock:
        if _llama_proc is not None and _llama_proc.poll() is None:
            return _llama_proc.pid
        return None


def get_status() -> Dict[str, Any]:
    """返回 llama.cpp 安装/运行状态。"""
    dir_exists = LLAMA_DIR.is_dir()
    ready = (LLAMA_DIR / EXE_NAME).is_file()
    vf = LLAMA_DIR / ".version"
    version = vf.read_text(encoding="utf-8").strip() if ready and vf.is_file() else ""
    with _state_lock:
        running = bool(_llama_state["running"]) and _llama_proc is not None and _llama_proc.poll() is None
        state = dict(_llama_state)
        state["running"] = running
    return {
        "dir_exists": dir_exists,
        "ready": ready,
        "version": version,
        "models_dir": str(get_models_dir()),
        "default_models_dir": str(MODELS_DIR),
        "models": scan_models(),
        "running": running,
        "starting": bool(state.get("starting")),
        "launch_failed": state.get("launch_failed"),
        "port_conflict": state.get("port_conflict"),
        "pid": state.get("pid"),
        "port": state.get("port"),
        "model": state.get("model"),
    }


def _port_in_use(host: str, port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex((host, port)) == 0
    except (OSError, OverflowError, ValueError):
        return False


def local_host(host: str) -> str:
    """监听地址归一为本机可探测地址（0.0.0.0/:: → 127.0.0.1）。"""
    return "127.0.0.1" if host in ("0.0.0.0", "::", "") else host


def _build_args(model_path: Path, p: Dict[str, Any], layers: int = 0,
                nextn: int = 0) -> List[str]:
    def num(key, default):
        return safe_int(p.get(key, default), default)

    ngl_raw = p.get("ngl")
    ngl_raw = DEFAULTS["ngl"] if ngl_raw == "" else str(ngl_raw).strip().lower()
    if ngl_raw == "all":
        ngl_arg = "all"
    else:
        ngl = safe_int(ngl_raw, 0)
        ngl_arg = "all" if layers > 0 and ngl >= layers else str(ngl)

    args: List[str] = [
        "-m", str(model_path),
        "--host", str(p.get("host", DEFAULTS["host"])),
        "--port", str(num("port", DEFAULTS["port"])),
        "-t", str(num("threads", DEFAULTS["threads"])),
        "-tb", str(num("threads_batch", DEFAULTS["threads_batch"])),
        "-ngl", ngl_arg,
        "-c", str(num("ctx", DEFAULTS["ctx"])),
        "-b", str(num("batch", DEFAULTS["batch"])),
        "-ub", str(num("ubatch", DEFAULTS["ubatch"])),
        "-n", str(num("npredict", DEFAULTS["npredict"])),
        "-np", str(num("parallel", DEFAULTS["parallel"])),
        "--timeout", str(num("timeout", DEFAULTS["timeout"])),
    ]
    kv_preset = str(p.get("kv_preset", DEFAULTS["kv_preset"]) or "").strip()
    if kv_preset == "kv_unified":
        args.append("--kv-unified")
    elif kv_preset == "disable_reuse":
        args += ["--kv-unified", "--cache-ram", "0", "--ctx-checkpoints", "0"]
    elif kv_preset == "no_kv_unified":
        args.append("--no-kv-unified")
    n_cpu_moe = num("n_cpu_moe", 0)
    if n_cpu_moe > 0:
        args += ["--n-cpu-moe", str(n_cpu_moe)]
    moe_cache = num("moe_cache_mib", 0)
    if moe_cache > 0:
        args += ["--moe-cache-mib", str(moe_cache)]
    lm = str(p.get("load_mode", DEFAULTS["load_mode"]) or "").strip().lower()
    if lm in ("mmap", "mmap+mlock", "none", "mlock", "dio"):
        args += ["--load-mode", lm]
    imin = str(p.get("image_min_tokens", DEFAULTS["image_min_tokens"]) or "").strip()
    if imin.isdigit():
        args += ["--image-min-tokens", imin]
    imax = str(p.get("image_max_tokens", DEFAULTS["image_max_tokens"]) or "").strip()
    if imax.isdigit():
        args += ["--image-max-tokens", imax]
    mode = str(p.get("reasoning_mode", DEFAULTS["reasoning_mode"]) or "off").strip().lower()
    if mode == "auto":
        args += ["--reasoning", "auto"]
    elif mode == "on":
        args += ["--reasoning", "on"]
    elif mode in ("minimal", "low", "medium", "high", "xhigh", "max"):
        args += ["--reasoning-effort", mode]
    else:
        args += ["--reasoning", "off", "--reasoning-budget", "0"]
    kv = str(p.get("kv_quant", DEFAULTS["kv_quant"]) or "").strip().lower()
    if kv:
        args += ["--cache-type-k", kv, "--cache-type-v", kv]
    mmproj = p.get("mmproj", "") or ""
    if mmproj:
        args += ["--mmproj", str(mmproj)]
        if p.get("no_mmproj_offload", DEFAULTS["no_mmproj_offload"]):
            args.append("--no-mmproj-offload")
    spec = str(p.get("spec_draft_n", DEFAULTS["spec_draft_n"]) or "").strip()
    if spec in ("1", "2", "3", "4", "5"):
        draft = find_draft_model(model_path)
        if nextn > 0 or draft:
            args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", spec]
            if draft:
                args += ["--model-draft", str(draft)]
    extra = p.get("extra_args")
    if isinstance(extra, list):
        for group in extra:
            if isinstance(group, list):
                args += [str(x).strip() for x in group if str(x).strip()]
    alias = str(p.get("alias", "") or "").strip()
    if alias:
        args += ["-a", alias]
    return args


def _reader_thread(proc: subprocess.Popen, log_fn,
                   out_tail: List[str],
                   tail_lock: threading.Lock) -> None:
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            if not s:
                continue
            with tail_lock:
                out_tail.append(s)
                del out_tail[:-_OUT_TAIL_MAX]
            log_fn(s)
    except Exception:
        pass
    finally:
        global _llama_proc
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        changed = False
        with _state_lock:
            if _llama_proc is proc:
                _llama_proc = None
                _llama_state["running"] = False
                _llama_state["starting"] = False
                changed = True
        if changed:
            _notify_state_change()
        try:
            unregister_subprocess(proc)
        except Exception:
            pass


def _tail_snippet(out_tail: List[str], tail_lock: threading.Lock) -> str:
    with tail_lock:
        tail = out_tail[-3:]
    return "；".join(ln[:150] for ln in tail)


def _terminate_process(proc: subprocess.Popen, wait: float = 5.0) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=wait)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            raise TimeoutError("进程在强制终止后仍未退出")


def _wait_for_health(host: str, port: int, timeout: float, log_fn, proc: subprocess.Popen) -> bool:
    url = f"http://{host}:{port}/health"
    req = urllib.request.Request(url, headers={"User-Agent": "video-rename-gui"})
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            log_fn("进程在启动过程中异常退出。")
            return False
        try:
            with urllib.request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def launch(model_path: str, params: Dict[str, Any], log_fn=None,
           server_log_fn=None) -> Dict[str, Any]:
    """启动 llama-server；model_path 空时自动选模型。"""
    log_fn = log_fn or _stderr_log
    server_log_fn = server_log_fn or log_fn

    exe = LLAMA_DIR / EXE_NAME
    if not exe.is_file():
        return {"ok": False, "error": "llama-server.exe 未找到，请先安装 llama.cpp"}

    global _llama_proc
    with _launch_lock:
        if _llama_proc is not None and _llama_proc.poll() is None:
            with _state_lock:
                orphaned = not _llama_state["running"] and not _llama_state["starting"]
            if not orphaned:
                return {"ok": False, "error": f"llama-server 已在运行（PID {_llama_proc.pid}），请先停止再启动"}
            log_fn("发现上次启动失败残留的进程，正在回收…")
            try:
                _terminate_process(_llama_proc, wait=3.0)
            except Exception:
                return {"ok": False, "error": f"残留进程（PID {_llama_proc.pid}）停止失败，请重试"}
            try:
                unregister_subprocess(_llama_proc)
            except Exception:
                pass
            _llama_proc = None

        chosen = model_path or ""
        if not chosen:
            models = scan_models(force=True)
            if len(models) == 0:
                return {"ok": False, "error": "models/ 中未找到 .gguf 模型，请先在本地推理界面下载或手动放入模型文件"}
            if len(models) == 1:
                chosen = models[0]["path"]
            else:
                return {"ok": False, "error": "检测到多个模型，请先在参数面板选择具体模型"}
        mp = Path(chosen)
        if not mp.is_file():
            return {"ok": False, "error": f"模型文件不存在: {chosen}"}

        merged = dict(DEFAULTS)
        merged.update({k: v for k, v in (params or {}).items() if v is not None})

        info = next((m for m in scan_models() if Path(m["path"]) == mp), {})
        if info.get("path"):
            mp = Path(info["path"])

        if not merged.get("mmproj") and merged.get("mmproj_auto", DEFAULTS["mmproj_auto"]):
            auto = pick_mmproj(mp, scan_mmprojs(mp))
            if auto:
                merged["mmproj"] = auto

        layers = info.get("layers", 0) or model_layers(mp)
        ctx_train = safe_int(info.get("ctx"), 0)
        if ctx_train > 0:
            merged["ctx"] = min(safe_int(merged.get("ctx"), DEFAULTS["ctx"]), ctx_train)
        args = _build_args(mp, merged, layers, info.get("nextn", 0))
        cmd = [str(exe)] + args

        chk_port = safe_int(merged.get("port"), 8080)
        if not 0 < chk_port < 65536:
            return {"ok": False, "error": f"端口 {chk_port} 无效，请填写 1-65535 之间的端口"}
        if _port_in_use(local_host(str(merged.get("host", DEFAULTS["host"]))), chk_port):
            with _state_lock:
                _llama_state["port_conflict"] = chk_port
            _notify_state_change()
            return {"ok": False,
                    "error": f"端口 {chk_port} 已被占用，请更换端口或停止占用它的进程"}
        with _state_lock:
            _llama_state["port_conflict"] = None

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                cwd=str(LLAMA_DIR), **SUBPROCESS_KWARGS,
            )
        except Exception as e:
            with _state_lock:
                _llama_state["starting"] = False
                _llama_state["launch_failed"] = f"启动失败: {e}"
            _notify_state_change()
            return {"ok": False, "error": f"启动失败: {e}"}

        _llama_proc = proc
        register_subprocess(proc)
        with _state_lock:
            _llama_state["running"] = True
            _llama_state["starting"] = True
            _llama_state["launch_failed"] = None
            _llama_state["pid"] = proc.pid
            _llama_state["port"] = chk_port
            _llama_state["model"] = str(mp)
        _notify_state_change()

    log_fn(f"正在加载模型: {mp.name}…")
    out_tail: List[str] = []
    out_tail_lock = threading.Lock()
    threading.Thread(target=_reader_thread,
                     args=(proc, server_log_fn, out_tail, out_tail_lock),
                     daemon=True).start()

    host = merged.get("host", DEFAULTS["host"])
    port = chk_port
    if not _wait_for_health(local_host(host), port, timeout=_HEALTH_TIMEOUT_SEC, log_fn=log_fn, proc=proc):
        alive = proc.poll() is None
        if alive:
            log_fn("健康检查超时，正在停止未就绪的 llama-server…")
            fail_head = (f"服务启动后未在 {int(_HEALTH_TIMEOUT_SEC)} 秒内就绪"
                         "（模型加载可能过慢或显存不足）")
            try:
                _terminate_process(proc)
            except Exception as e:
                if proc.poll() is None:
                    fail_msg = f"{fail_head}，自动停止失败（PID {proc.pid}）：{e}"
                    with _state_lock:
                        if _llama_proc is proc:
                            _llama_state["running"] = False
                            _llama_state["starting"] = False
                            _llama_state["launch_failed"] = fail_msg
                    _notify_state_change()
                    return {"ok": False, "error": fail_msg}
            try:
                unregister_subprocess(proc)
            except Exception:
                pass
            fail_msg = f"{fail_head}，已自动停止该进程"
            tail = _tail_snippet(out_tail, out_tail_lock)
            if tail:
                fail_msg += f"，最后输出：{tail}"
            with _state_lock:
                if _llama_proc is proc:
                    _llama_state["running"] = False
                    _llama_state["starting"] = False
                    _llama_state["launch_failed"] = fail_msg
                    _llama_proc = None
            _notify_state_change()
            return {"ok": False, "error": fail_msg}
        manual_stop = False
        fail_msg = "llama-server 进程已退出"
        tail = _tail_snippet(out_tail, out_tail_lock)
        fail_msg += f"，最后输出：{tail}" if tail else "，请查看日志"
        with _state_lock:
            if _llama_proc is proc:
                _llama_state["running"] = False
                _llama_state["starting"] = False
                _llama_state["launch_failed"] = fail_msg
            else:
                manual_stop = True
        _notify_state_change()
        if manual_stop:
            return {"ok": False, "cancelled": True, "error": "启动已手动停止"}
        return {"ok": False, "error": fail_msg}
    log_fn("模型加载完成，服务已就绪。")
    with _state_lock:
        if _llama_proc is not proc:
            return {"ok": False, "cancelled": True, "error": "启动已手动停止"}
        _llama_state["starting"] = False
    _notify_state_change()
    return {"ok": True, "pid": proc.pid, "port": port, "model": str(mp)}


def _reset_run_state() -> None:
    global _llama_proc
    with _state_lock:
        _llama_state["running"] = False
        _llama_state["starting"] = False
        _llama_state["launch_failed"] = None
        _llama_state["port_conflict"] = None
        _llama_proc = None


def stop(log_fn=None, grace: float = 5.0) -> Dict[str, Any]:
    """停止运行中的 llama-server（grace 秒内未退出则强杀）。"""
    log_fn = log_fn or _stderr_log
    with _state_lock:
        proc = _llama_proc
    if proc is None or proc.poll() is not None:
        _reset_run_state()
        _notify_state_change()
        return {"ok": True, "message": "没有运行中的服务"}
    try:
        _terminate_process(proc, wait=grace)
    except Exception as e:
        if proc.poll() is None:
            return {"ok": False, "error": f"停止失败: {e}"}
    try:
        unregister_subprocess(proc)
    except Exception:
        pass
    _reset_run_state()
    _notify_state_change()
    log_fn("本地推理服务已停止。")
    return {"ok": True, "message": "已停止本地推理服务"}


def pause_for_task(log_fn=None) -> Dict[str, Any]:
    """让出显存：其他高显存任务开始前停止 llama-server。"""
    log_fn = log_fn or _stderr_log
    with _state_lock:
        proc = _llama_proc
        running = proc is not None and proc.poll() is None
    if not running:
        return {"ok": True, "was_running": False}
    log_fn("检测到本地推理服务在运行，为高显存任务让出显存，正在停止…")
    r = stop(log_fn=log_fn)
    if not r.get("ok"):
        return {"ok": False, "was_running": True, "error": r.get("error")}
    return {"ok": True, "was_running": True}
