"""扩展模块共享安装设施：UV + 镜像 + GPU 检测 + 子进程工具。"""
from __future__ import annotations

import collections
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .env import APP_ROOT, PYTHON_EXE, make_logger
from batch_rename.env import SUBPROCESS_KWARGS

from batch_rename.subprocess_registry import register_subprocess, unregister_subprocess

# ── UV 包管理工具路径 ──
UV_RUNTIME_DIR = APP_ROOT / "UV-Tool"      # UV 二进制 + 包缓存
UV_CACHE_DIR = UV_RUNTIME_DIR / "cache"    # UV 下载缓存

# ── 通用 PyPI 镜像 ──
PYPI_MIRRORS = {
    "aliyun": {"name": "阿里云", "url": "https://mirrors.aliyun.com/pypi/simple"},
    "nju": {"name": "南京大学", "url": "https://mirrors.nju.edu.cn/pypi/web/simple"},
    "sjtu": {"name": "上海交通大学", "url": "https://mirror.sjtu.edu.cn/pypi/web/simple"},
    "official": {"name": "PyPI 官方", "url": "https://pypi.org/simple"},
}
DEFAULT_PYPI_MIRROR = "aliyun"

# ── NVIDIA 包索引（CUDA 依赖专用，国内速度快）──
NVIDIA_PYPI_URL = "https://pypi.nvidia.cn"

# ── GPU 档位表 ──
_CUDA_TIERS = {
    "cu132": {"name": "CUDA 13.2", "cuda": "13.2", "desc": "驱动 580 及以上"},
    "cu126": {"name": "CUDA 12.6", "cuda": "12.6", "desc": "驱动 560 ~ 579"},
}


# ── TensorRT 站点（Hammy-tagger）──
TRT_SITES = {
    "aliyun": {"name": "阿里云",
               "pypi": PYPI_MIRRORS["aliyun"]["url"], "nvidia": NVIDIA_PYPI_URL},
    "nju": {"name": "南京大学",
            "pypi": PYPI_MIRRORS["nju"]["url"], "nvidia": NVIDIA_PYPI_URL},
    "sjtu": {"name": "上海交通大学",
             "pypi": PYPI_MIRRORS["sjtu"]["url"], "nvidia": NVIDIA_PYPI_URL},
    "official": {"name": "NVIDIA 官方",
                 "pypi": "https://pypi.org/simple", "nvidia": "https://pypi.nvidia.com"},
}
DEFAULT_TRT_SITE = "aliyun"


def resolve_trt_site(site: str = "") -> Dict[str, Any]:
    """把站点解析为 PyPI 索引与 NVIDIA 索引地址。"""
    site_key = site if site in TRT_SITES else DEFAULT_TRT_SITE
    st = TRT_SITES[site_key]
    return {"site": site_key, "site_name": st["name"],
            "pypi_url": st["pypi"], "nvidia_url": st["nvidia"]}

# ── 超时 ──
UV_TIMEOUT_SEC = 120.0
IDLE_LOG_SEC = 30.0  # 下载无输出时的提示间隔

# run_venv_script 返回值约定
RC_TIMEOUT = -1
RC_CANCEL = -2


# 输出日志到回调（前端推送）或 stderr
log = make_logger("installer")


# ── CUDA 版本挑选 ──

def ver_tuple(v: str) -> Tuple[int, ...]:
    """把 '12.4' 解析为 (12, 4)。"""
    try:
        return tuple(int(x) for x in str(v).split("."))
    except (ValueError, TypeError):
        return (0,)


def pick_cuda_version(cuda_max: str, candidates: List[Tuple[str, str]]) -> Optional[str]:
    """在候选 [(id, CUDA 版本)] 中挑出 <= cuda_max 的最高档。"""
    if not cuda_max:
        return None
    cm = ver_tuple(cuda_max)
    for key, req in candidates:
        if req and ver_tuple(req) <= cm:
            return key
    return None


# GPU 档位候选（按所需 CUDA 版本降序）
_CUDA_CANDIDATES: List[Tuple[str, str]] = sorted(
    ((k, v["cuda"]) for k, v in _CUDA_TIERS.items()),
    key=lambda kv: ver_tuple(kv[1]), reverse=True,
)


# ── 镜像 / GPU 检测 ──
def detect_gpu() -> Dict[str, Any]:
    """检测 NVIDIA GPU：型号 / 驱动版本 / 驱动支持的 CUDA 上限 + 推荐档位 + 显存。"""
    result = {
        "has_nvidia": False,
        "gpu_name": "",
        "driver_version": "",
        "cuda_max": "",        # 驱动支持的最高 CUDA 版本
        "vram_mb": 0,
        "recommended": "cpu",
    }
    try:
        p = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            **SUBPROCESS_KWARGS,
        )
        out, _ = p.communicate(timeout=5)
        if p.returncode == 0 and out.strip():
            line = out.strip().splitlines()[0]
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 2:
                result["has_nvidia"] = True
                result["gpu_name"] = parts[0]
                result["driver_version"] = parts[1]
                if len(parts) >= 3:
                    m = re.search(r"(\d+)", parts[2])
                    if m:
                        result["vram_mb"] = int(m.group(1))
                result["cuda_max"] = _query_cuda_version()
                result["recommended"] = _recommend_cuda(result["cuda_max"])
    except Exception:
        pass
    return result


def _query_cuda_version() -> str:
    """从 nvidia-smi 表头解析驱动支持的最高 CUDA 版本。"""
    try:
        p = subprocess.Popen(
            ["nvidia-smi"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            **SUBPROCESS_KWARGS,
        )
        out, _ = p.communicate(timeout=5)
        if p.returncode == 0:
        # 表头：新版 CUDA UMD Version / 英文 CUDA Version / 中文 CUDA 版本
            patterns = [
                r"CUDA\s+UMD\s+Version\s*:?\s*([\d.]+)",
                r"CUDA\s+Version\s*:?\s*([\d.]+)",
                r"CUDA\s*版本\s*:?\s*([\d.]+)",
            ]
            for _pat in patterns:
                m = re.search(_pat, out)
                if m:
                    return m.group(1)
    except Exception:
        pass
    return ""


def _recommend_cuda(cuda_max: str) -> str:
    return pick_cuda_version(cuda_max, _CUDA_CANDIDATES) or "cpu"


# ── TensorRT 显卡判定（Hammy-tagger）──

# 无 Tensor Core 的消费卡
_NO_TENSOR_CORE_PAT = re.compile(r"GTX\s*(9\d0|10\d0|16\d0)|MX\s*\d{3}", re.I)
# 低于 TRT 最低架构（sm_75）的显卡
_PRE_TURING_PAT = re.compile(r"GTX\s*(9\d0|10\d0)|GT\s*\d{3}|MX\s*\d{3}|Quadro\s+[PKM]\s?\d|NVS\s*\d", re.I)


def gpu_has_tensor_core(gpu_name: str) -> bool:
    """按型号判断是否有 Tensor Core（GTX 16xx / 10xx / MX 系列没有）。"""
    return not bool(_NO_TENSOR_CORE_PAT.search(gpu_name or ""))


def trt_gpu_issue(gpu: Dict[str, Any]) -> Optional[str]:
    """TensorRT 可用性预检：返回不可用原因，None = 可用。"""
    if not gpu.get("has_nvidia"):
        return "未检测到 NVIDIA 显卡。Hammy-tagger 使用 TensorRT 推理，需要 GTX 16xx / RTX 20xx 及以上的 NVIDIA GPU"
    name = gpu.get("gpu_name") or ""
    if _PRE_TURING_PAT.search(name):
        return f"显卡（{name}）低于 TensorRT 支持的最低架构（sm_75），需要 GTX 16xx / RTX 20xx 及以上"
    cuda_max = gpu.get("cuda_max") or ""
    if cuda_max and ver_tuple(cuda_max) < (13, 0):
        return f"驱动支持的 CUDA 版本过低（{cuda_max}），TensorRT 需要 CUDA 13 及以上驱动，请先升级显卡驱动"
    return None


def mirror_host(url: str) -> str:
    """镜像显示用网址（scheme+host，去长路径）。"""
    m = re.match(r"(https?://[^/]+)", (url or "").strip())
    return m.group(1) if m else (url or "")


def get_mirror_groups(groups: List[str]) -> Dict[str, Any]:
    """返回指定镜像分组（供前端渲染选择弹窗）。"""
    result: Dict[str, Any] = {}
    if "pypi" in groups:
        result["pypi"] = [{"id": k, "name": v["name"], "url": v["url"],
                           "desc": mirror_host(v["url"])} for k, v in PYPI_MIRRORS.items()]
        result["default_pypi"] = DEFAULT_PYPI_MIRROR
    return result


# ── 子进程工具 ──

def _subprocess_env() -> Dict[str, str]:
    """返回注入了 UV_CACHE_DIR 的环境变量。"""
    env = dict(os.environ)
    env["UV_CACHE_DIR"] = str(UV_CACHE_DIR)
    return env


def _terminate_proc(p: subprocess.Popen, wait_sec: float = 3.0) -> None:
    """terminate → 短等 → kill 的统一收尾（Windows 下 taskkill 连子树一起杀，防孤儿）。"""
    if sys.platform == "win32":
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)],
                           capture_output=True, timeout=10, **SUBPROCESS_KWARGS)
            return
        except Exception:
            pass
    try:
        p.terminate()
        p.wait(timeout=wait_sec)
    except subprocess.TimeoutExpired:
        try:
            p.kill()
        except Exception:
            pass
    except Exception:
        pass


def start_cancel_watcher(cancel_event: threading.Event,
                         closer: Callable[[], None]) -> Callable[[], None]:
    """启动取消监视线程并返回停止回调（finally 中调用）。"""
    quit_ev = threading.Event()

    def _watch() -> None:
        while not quit_ev.wait(0.1):
            if cancel_event.is_set():
                try:
                    closer()
                except Exception:
                    pass
                return

    threading.Thread(target=_watch, name="dl-cancel-watcher", daemon=True).start()
    return quit_ev.set


def run_subprocess(cmd: list, timeout: float) -> Tuple[int, str, str]:
    """运行子进程并返回 (returncode, stdout, stderr)。超时/异常返回 -1。"""
    p = None
    try:
        p = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            env=_subprocess_env(), **SUBPROCESS_KWARGS,
        )
        register_subprocess(p)
        stdout, stderr = p.communicate(timeout=timeout)
        return p.returncode, stdout or "", stderr or ""
    except subprocess.TimeoutExpired:
        if p is not None:
            _terminate_proc(p)
        return -1, "", "超时"
    except Exception as e:
        return -1, "", str(e)
    finally:
        if p is not None:
            unregister_subprocess(p)


def run_subprocess_streaming(
    cmd: list,
    timeout: float,
    log_fn: Optional[Callable[[str], None]] = None,
    stop_event: Optional[threading.Event] = None,
    idle_hint: Optional[str] = None,
) -> Tuple[int, str]:
    """运行子进程，实时逐行推送输出（stderr 并入）到 log_fn。返回 (returncode, 全部stdout)。

    idle_hint：长时间无输出时周期性提示（用于大文件下载）。"""
    try:
        p = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            env=_subprocess_env(), **SUBPROCESS_KWARGS,
        )
    except Exception as e:
        log(f"启动失败: {e}", log_fn)
        return -1, ""

    register_subprocess(p)
    q: "queue.Queue[Optional[str]]" = queue.Queue()

    def _reader():
        assert p.stdout is not None
        try:
            for line in p.stdout:
                q.put(line)
        except Exception:
            pass
        q.put(None)

    threading.Thread(target=_reader, name="proc-stream-reader", daemon=True).start()

    lines: List[str] = []
    deadline = time.time() + timeout
    last_out = time.time()
    next_hint = last_out + IDLE_LOG_SEC
    rc: Optional[int] = None
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                _terminate_proc(p, wait_sec=1.0)
                rc = RC_CANCEL
                break
            if time.time() > deadline:
                _terminate_proc(p)
                log("操作超时", log_fn)
                rc = RC_TIMEOUT
                break
            try:
                line = q.get(timeout=0.25)
            except queue.Empty:
                now = time.time()
                if idle_hint and log_fn and now >= next_hint:
                    log(f"  {idle_hint}（已等待 {int(now - last_out)} 秒）", log_fn)
                    next_hint = now + IDLE_LOG_SEC
                continue
            if line is None:
                break
            lines.append(line)
            last_out = time.time()
            next_hint = last_out + IDLE_LOG_SEC
            if log_fn and line.strip():
                log_fn(line.rstrip())
        if rc is None:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                _terminate_proc(p)
            rc = p.returncode if p.returncode is not None else -1
        return rc, "".join(lines)
    finally:
        unregister_subprocess(p)


def venv_python_path(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def run_venv_script(
    venv_dir: Path,
    script,  # str=内联源码（-c 执行）；Path=脚本文件（按路径执行）
    params: Dict[str, Any],
    *,
    timeout: float,
    stop_event: Optional[threading.Event] = None,
    on_line: Optional[Callable[[str], None]] = None,
) -> Tuple[int, str, str]:
    """在模块 venv 内执行脚本（内联源码或文件），返回 (returncode, stdout最后一行, stderr尾部)。"""
    py = venv_python_path(venv_dir)
    if not py.is_file():
        return -1, "", f"模块环境不存在: {py}"

    fd, params_path = tempfile.mkstemp(suffix=".json", prefix="modjob_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(params, f, ensure_ascii=False)
    except Exception as e:
        try:
            os.unlink(params_path)
        except OSError:
            pass
        return -1, "", f"参数文件写入失败: {e}"

    try:
        script_arg = [str(script)] if isinstance(script, Path) else ["-c", script]
        p = subprocess.Popen(
            [str(py), *script_arg, params_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            **SUBPROCESS_KWARGS,
        )
    except Exception as e:
        _unlink_quiet(params_path)
        return -1, "", f"启动失败: {e}"

    register_subprocess(p)
    out_q: "queue.Queue[Optional[str]]" = queue.Queue()
    err_buf: "collections.deque[str]" = collections.deque(maxlen=200)

    def _drain_stdout():
        assert p.stdout is not None
        try:
            for line in p.stdout:
                out_q.put(line)
        except Exception:
            pass
        out_q.put(None)

    def _drain_stderr():
        assert p.stderr is not None
        try:
            for line in p.stderr:
                err_buf.append(line.rstrip())
        except Exception:
            pass

    threading.Thread(target=_drain_stdout, name="venv-out-reader", daemon=True).start()
    threading.Thread(target=_drain_stderr, name="venv-err-reader", daemon=True).start()

    last_line = ""
    deadline = time.time() + timeout
    rc: Optional[int] = None
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                _terminate_proc(p, wait_sec=1.0)
                rc = RC_CANCEL
                break
            if time.time() > deadline:
                _terminate_proc(p)
                rc = RC_TIMEOUT
                break
            try:
                line = out_q.get(timeout=0.25)
            except queue.Empty:
                continue
            if line is None:
                break
            last_line = line.rstrip("\n")
            if on_line is not None:
                try:
                    on_line(last_line)
                except Exception:
                    pass
        if rc is None:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                _terminate_proc(p)
            rc = p.returncode if p.returncode is not None else -1
        return rc, last_line, "\n".join(list(err_buf)[-20:])
    finally:
        unregister_subprocess(p)
        _unlink_quiet(params_path)


def _unlink_quiet(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


# ── 安装进度推送 ──

def _push_install_progress(pct: float) -> None:
    """推送安装进度百分比到前端进度条；无 GUI 时静默。"""
    try:
        from .js_push import js_pusher
        js_pusher.push("installProgress", round(max(0.0, min(100.0, pct)), 1))
    except Exception:
        pass


class InstallSteps:
    """按步骤等分段推送安装进度。"""

    def __init__(self, total: int):
        self.total = max(1, total)

    def push(self, step: int, frac: float = 0.0) -> None:
        step = max(1, min(self.total, step))
        frac = max(0.0, min(1.0, frac))
        _push_install_progress(((step - 1) + frac) / self.total * 100)


# ── UV 管理 ──

_uv_which_result: Optional[str] = None  # which("uv") 结果缓存（PATH 扫描较重）
_uv_which_cached = False


def invalidate_uv_which() -> None:
    """uv 卸载后失效 PATH 查找缓存。"""
    global _uv_which_cached
    _uv_which_cached = False


def find_uv() -> Optional[str]:
    """查找 UV 可执行文件：UV-Tool/ → 系统 PATH。"""
    ext = ".exe" if sys.platform == "win32" else ""
    uv_shared = UV_RUNTIME_DIR / f"uv{ext}"
    if uv_shared.exists():
        return str(uv_shared)
    global _uv_which_result, _uv_which_cached
    if not _uv_which_cached:
        _uv_which_result = shutil.which("uv")
        _uv_which_cached = True
    return _uv_which_result


def ensure_uv(pypi_url: str, log_fn: Optional[Callable[[str], None]] = None,
              stop_event: Optional[threading.Event] = None) -> Optional[str]:
    """确保 UV 可用，不存在则安装到 UV-Tool 目录。"""
    uv = find_uv()
    if uv:
        return uv
    log("UV 未找到，正在下载…", log_fn)
    ext = ".exe" if sys.platform == "win32" else ""
    UV_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    tmp_target = UV_RUNTIME_DIR / "_uv_tmp"
    rc, out = run_subprocess_streaming(
        [PYTHON_EXE, "-m", "pip", "install", "uv", "-i", pypi_url,
         "--target", str(tmp_target), "--no-cache-dir", "--quiet"],
        UV_TIMEOUT_SEC, log_fn, stop_event,
    )
    if stop_event is not None and stop_event.is_set():
        shutil.rmtree(tmp_target, ignore_errors=True)
        return None
    if rc != 0:
        log(f"pip 安装 UV 失败: {out[:200]}", log_fn)
        shutil.rmtree(tmp_target, ignore_errors=True)
        return None
    src = tmp_target / "Scripts" / f"uv{ext}"
    if not src.exists():
        src = tmp_target / "bin" / f"uv{ext}"
    if not src.exists():
        src = tmp_target / f"uv{ext}"
    if src.exists():
        dest = UV_RUNTIME_DIR / f"uv{ext}"
        shutil.copy2(src, dest)
        shutil.rmtree(tmp_target, ignore_errors=True)
        return str(dest)
    shutil.rmtree(tmp_target, ignore_errors=True)
    log("UV 安装后未找到可执行文件", log_fn)
    return None


# ── 缓存管理 ──

def clean_uv_cache(log_fn: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    if not UV_CACHE_DIR.is_dir():
        return {"ok": True, "message": "缓存目录不存在，无需清理"}
    uv = find_uv()
    cleaned = False
    if uv:
        rc, _, _ = run_subprocess([uv, "cache", "clean"], UV_TIMEOUT_SEC)
        cleaned = (rc == 0)
    if not cleaned:
        shutil.rmtree(UV_CACHE_DIR, ignore_errors=True)
        UV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    log("已清理 UV 包缓存", log_fn)
    return {"ok": True, "message": "已清理 UV 包缓存"}


def uninstall_uv(log_fn: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """卸载 UV：删除整个 UV-Tool/（含缓存）。"""
    if not UV_RUNTIME_DIR.exists():
        return {"ok": True, "message": "UV-Tool 不存在，无需卸载"}
    try:
        shutil.rmtree(UV_RUNTIME_DIR)
        invalidate_uv_which()
        log("已卸载 UV（UV-Tool 已删除）", log_fn)
        return {"ok": True, "message": "已卸载 UV 并清理缓存"}
    except Exception as e:
        return {"ok": False, "error": f"卸载失败: {e}"}


def get_uv_status() -> Dict[str, Any]:
    """获取 UV 包管理工具状态（是否安装、是否位于 UV-Tool 目录）。"""
    uv = find_uv()
    in_runtime = False
    if uv:
        try:
            in_runtime = Path(uv).resolve().is_relative_to(UV_RUNTIME_DIR.resolve())
        except ValueError:
            in_runtime = False
    return {
        "installed": uv is not None,
        "in_runtime": in_runtime,
        "uv_path": uv or "",
        "runtime_dir": str(UV_RUNTIME_DIR),
    }
