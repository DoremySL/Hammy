"""扩展模块共享安装设施：UV 获取（wheel 源测速）+ GPU 检测 + 子进程工具。"""
from __future__ import annotations

import collections
import hashlib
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
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

from .config_store import load_config
from .env import APP_ROOT, make_logger
from .js_push import js_pusher
from batch_rename.env import SUBPROCESS_KWARGS

from batch_rename.subprocess_registry import register_subprocess, unregister_subprocess

# ── UV 包管理工具路径 ──
UV_RUNTIME_DIR = APP_ROOT / "UV-Tool"      # UV 二进制 + 包缓存
UV_CACHE_DIR = UV_RUNTIME_DIR / "cache"    # UV 下载缓存

# ── wheel 下载源 ──
class _WheelSource(NamedTuple):
    name: str
    page_base: str     # 索引页根
    index_url: str     # 供 uv pip 的索引地址


_PYPI_SOURCES = [
    _WheelSource("aliyun", "https://mirrors.aliyun.com/pypi/simple",
                 "https://mirrors.aliyun.com/pypi/simple"),
    _WheelSource("nju", "https://mirrors.nju.edu.cn/pypi/web/simple",
                 "https://mirrors.nju.edu.cn/pypi/web/simple"),
    _WheelSource("sjtu", "https://mirror.sjtu.edu.cn/pypi/web/simple",
                 "https://mirror.sjtu.edu.cn/pypi/web/simple"),
    _WheelSource("tuna", "https://pypi.tuna.tsinghua.edu.cn/simple",
                 "https://pypi.tuna.tsinghua.edu.cn/simple"),
    _WheelSource("official", "https://pypi.org/simple", "https://pypi.org/simple"),
]

_NVIDIA_SOURCES = [
    _WheelSource("nvidia-cn", "https://pypi.nvidia.cn", "https://pypi.nvidia.cn"),
    _WheelSource("nvidia-com", "https://pypi.nvidia.com", "https://pypi.nvidia.com"),
]

# ── GPU 档位表 ──
_CUDA_TIERS = {
    "cu132": {"name": "CUDA 13.2", "cuda": "13.2", "desc": "驱动 580 及以上"},
    "cu126": {"name": "CUDA 12.6", "cuda": "12.6", "desc": "驱动 560 ~ 579"},
}

# ── 超时 ──
UV_TIMEOUT_SEC = 120.0
IDLE_LOG_SEC = 30.0  # 下载无输出时的提示间隔

# run_venv_script 返回值约定
RC_TIMEOUT = -1
RC_CANCEL = -2


# 输出日志到回调（前端推送）或 stderr
log = make_logger("installer")


def debug_log() -> Callable[[str], None]:
    """debug_log 开启时日志同时推送前端。"""
    if not load_config().get("debug_log"):
        return log

    def _push(msg: str) -> None:
        log(msg)
        js_pusher.push("appendLog", msg, "debug")
    return _push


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
_GPU_CACHE: Optional[Dict[str, Any]] = None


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


def detect_gpu_cached() -> Dict[str, Any]:
    """GPU 检测结果进程内缓存。"""
    global _GPU_CACHE
    if _GPU_CACHE is None:
        _GPU_CACHE = detect_gpu()
    return dict(_GPU_CACHE)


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


def _unlink_quiet(path: str | Path) -> None:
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
    """按步骤权重推送安装进度（默认等分）。"""

    def __init__(self, total: int, weights: Optional[List[float]] = None):
        self.total = max(1, total)
        weights = list(weights) if weights else [1.0] * self.total
        total_w = sum(weights) or 1.0
        self._ends: List[float] = []
        acc = 0.0
        for w in weights[:self.total]:
            acc += w
            self._ends.append(acc / total_w)

    def push(self, step: int, frac: float = 0.0) -> None:
        step = max(1, min(self.total, step))
        frac = max(0.0, min(1.0, frac))
        start = self._ends[step - 2] if step > 1 else 0.0
        _push_install_progress((start + (self._ends[step - 1] - start) * frac) * 100)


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


# ── wheel 源测速 race ──

_HTTP_UA = "video-rename-gui"
_HTTP_TIMEOUT_SEC = 30.0      # 单次连接/读超时
_INDEX_TIMEOUT_SEC = 5.0      # 索引页单次连接/读超时
_INDEX_SOFT_SEC = 5.0         # 之后有一个候选就不再等
_INDEX_MAX_SEC = 60.0         # 索引页等待上限
_RACE_WINDOW_SEC = 3.0        # 测速观测窗
_RACE_PROBE_BYTES = 1 << 20   # 每源探测量
_NVIDIA_PROBE_PKG = "nvidia-cudnn-cu13"  # NVIDIA 源测速用包

# (源, wheel 直链, sha256)
_Candidate = Tuple[_WheelSource, str, str]

_A_TAG_RE = re.compile(r'<a\s([^>]*)>([^<]+)</a>')
_HREF_RE = re.compile(r'href="([^"]+)"')


def _wheel_version(name: str) -> Tuple[int, ...]:
    """wheel 文件名版本段 → 数值元组。"""
    seg = name.split("-")
    ver = seg[1] if len(seg) > 2 else ""
    parts = []
    for p in ver.split("."):
        m = re.match(r"(\d+)", p)
        parts.append(int(m.group(1)) if m else 0)
    return tuple(parts)


def _is_pre_release(name: str) -> bool:
    """wheel 版本段含 a/b/rc/dev 时视为预发布，不参与最新版选择。"""
    seg = name.split("-")
    ver = seg[1] if len(seg) > 2 else ""
    return any(m in ver for m in ("a", "b", "rc", "dev"))


def _pick_win_wheel_from_page(html: str, page_url: str) -> Optional[Tuple[str, str]]:
    """索引页中最新 win_amd64 wheel 的 (直链, sha256)。"""
    best: Optional[Tuple[Tuple[int, ...], str, str]] = None
    for attrs, name in _A_TAG_RE.findall(html):
        href = _HREF_RE.search(attrs)
        name = name.strip()
        if (href is None or "data-yanked" in attrs
                or not (name.endswith(".whl") and "win_amd64" in name) or _is_pre_release(name)):
            continue
        ver = _wheel_version(name)
        if best is not None and ver <= best[0]:
            continue
        link, _, frag = urllib.parse.urljoin(page_url, href.group(1)).partition("#")
        best = (ver, link, frag.removeprefix("sha256="))
    return best[1:] if best else None


def _fetch_wheel_url(src: _WheelSource, package: str,
                     closed: threading.Event) -> Optional[Tuple[str, str]]:
    """单源取最新 win_amd64 wheel 直链；源不可用或已被放弃返回 None。"""
    page = f"{src.page_base}/{package}/"
    try:
        req = urllib.request.Request(page, headers={"User-Agent": _HTTP_UA})
        with urllib.request.urlopen(req, timeout=_INDEX_TIMEOUT_SEC) as resp:
            chunks = []
            while not closed.is_set():
                chunk = resp.read(64 * 1024)
                if not chunk:
                    break
                chunks.append(chunk)
    except Exception:
        return None
    if closed.is_set():
        return None
    return _pick_win_wheel_from_page(b"".join(chunks).decode("utf-8", "replace"), page)


def _fetch_wheel_urls(sources: List[_WheelSource], package: str,
                      stop_event: Optional[threading.Event],
                      log_fn: Optional[Callable[[str], None]]) -> List[_Candidate]:
    """并行拉取各源索引页；凑够 2 个、过 5 秒已有 1 个或 60 秒到期即收。"""
    cands: List[_Candidate] = []
    cands_lock = threading.Lock()
    closed = threading.Event()
    start = time.monotonic()

    def _job(src: _WheelSource) -> None:
        got = _fetch_wheel_url(src, package, closed)
        if not got or closed.is_set():
            return
        with cands_lock:
            if not closed.is_set():
                cands.append((src, *got))

    threads = [threading.Thread(target=_job, args=(s,), daemon=True) for s in sources]
    for t in threads:
        t.start()
    hinted = False
    while any(t.is_alive() for t in threads):
        if stop_event is not None and stop_event.is_set():
            break
        elapsed = time.monotonic() - start
        if len(cands) >= 2 or elapsed >= _INDEX_MAX_SEC or (cands and elapsed >= _INDEX_SOFT_SEC):
            break
        if not hinted and elapsed >= _INDEX_SOFT_SEC:
            hinted = True
            log("网络较慢，仍在等待可用下载源…", log_fn)
        time.sleep(0.05)
    closed.set()
    return cands


def _race_speed(st: Dict[str, Any], start: float, end: float) -> float:
    """单源速度（字节/秒）：测完按自身耗时，未测完按窗口结束计时。"""
    return st["n"] / ((st["done_at"] or end) - start)


def _rank_race(race: Dict[str, Dict[str, Any]], start: float, end: float) -> List[str]:
    """纯函数：按速度降序排名（平局保持候选序）；失败/无数据的源不参与。"""
    names = [n for n, st in race.items() if not st["err"] and st["n"] > 0]
    return sorted(names, key=lambda n: -_race_speed(race[n], start, end))


def _race_probe(cands: List[_Candidate], stop_event: Optional[threading.Event],
                dbg: Callable[[str], None]) -> List[_Candidate]:
    """并发探测各候选 wheel 前 1 MB 的速度，返回按速度降序的候选。"""
    state: Dict[str, Dict[str, Any]] = {s.name: {"n": 0, "err": "", "done_at": None}
                                        for s, _, _ in cands}
    lock = threading.Lock()
    abort = threading.Event()  # 全体退出（取消或收尾）

    def _set(name: str, **kw: Any) -> None:
        with lock:
            state[name].update(kw)

    def _aborted() -> bool:
        return (stop_event is not None and stop_event.is_set()) or abort.is_set()

    def _worker(src: _WheelSource, url: str) -> None:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _HTTP_UA})
            with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_SEC) as resp:
                buf = bytearray()
                n = 0
                while True:
                    if _aborted():
                        return
                    chunk = resp.read(64 * 1024)
                    if not chunk:
                        _set(src.name, err="响应提前结束")
                        return
                    buf += chunk
                    n += len(chunk)
                    if len(buf) >= 4 and bytes(buf[:4]) != b"PK\x03\x04":
                        _set(src.name, err="响应非 wheel（zip 魔数不符）")
                        return
                    _set(src.name, n=n)
                    if n >= _RACE_PROBE_BYTES:
                        _set(src.name, done_at=time.monotonic())
                        return
        except Exception as e:
            if not _aborted():
                _set(src.name, err=str(e) or "连接失败")

    start = time.monotonic()
    threads = [threading.Thread(target=_worker, args=(s, u), daemon=True, name=f"race-{s.name}")
               for s, u, _ in cands]
    for t in threads:
        t.start()
    deadline = start + _RACE_WINDOW_SEC
    while time.monotonic() < deadline:
        if _aborted():
            abort.set()
            return []
        with lock:
            if all(st["done_at"] is not None or st["err"] for st in state.values()):
                break
        time.sleep(0.05)
    abort.set()  # 未测完的弃管，让出带宽
    end = time.monotonic()
    with lock:
        snap = {k: dict(v) for k, v in state.items()}
    ranked_names = _rank_race(snap, start, end)
    parts = [f"{name} {_race_speed(snap[name], start, end) / (1 << 20):.1f}MB/s"
             for name in ranked_names]
    parts += [f"{name} 失败({st['err']})" for name, st in snap.items() if st["err"]]
    dbg("测速: " + ", ".join(parts))
    by_name = {s.name: (s, url, sha) for s, url, sha in cands}
    return [by_name[name] for name in ranked_names]


def _download_wheel_to(url: str, sha256: str, dest: Path, src_name: str,
                       stop_event: Optional[threading.Event],
                       log_fn: Optional[Callable[[str], None]]) -> Optional[str]:
    """下载 wheel 到 dest 并校验 sha256；成功返回 None，失败返回错误信息（每 5s 报进度）。"""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _HTTP_UA})
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_SEC) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            digest = hashlib.sha256()
            last_log = time.monotonic()
            n = 0
            with open(dest, "wb") as fh:
                while True:
                    if stop_event is not None and stop_event.is_set():
                        return "已取消"
                    chunk = resp.read(64 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    fh.write(chunk)
                    n += len(chunk)
                    if time.monotonic() - last_log >= 5:
                        last_log = time.monotonic()
                        log(f"  下载中 {n >> 20}/{total >> 20} MB（{src_name}）", log_fn)
            if digest.hexdigest() != sha256:
                return f"sha256 不匹配（实收 {n} 字节）"
            return None
    except Exception as e:
        return str(e) or "连接失败"


def _race_wheel(sources: List[_WheelSource], package: str,
                stop_event: Optional[threading.Event],
                log_fn: Optional[Callable[[str], None]],
                finish_to: Optional[Path] = None) -> Optional[str]:
    """各源并发测速选最快；finish_to 给定时用胜者源下载完整 wheel。返回胜出索引 URL。"""
    dbg = debug_log()
    for attempt in range(2):
        if stop_event is not None and stop_event.is_set():
            return None
        cands = _fetch_wheel_urls(sources, package, stop_event, log_fn)
        if not cands:
            if stop_event is None or not stop_event.is_set():
                log(f"所有源均未提供 {package} wheel 直链", log_fn)
            return None
        ranked = _race_probe(cands, stop_event, dbg)
        if stop_event is not None and stop_event.is_set():
            return None
        if not ranked:
            if attempt == 0:
                log("换源重试…", log_fn)
            continue
        for src, url, sha256 in ranked:
            dbg(f"选用 {src.name}")
            if finish_to is None:
                return src.index_url
            err = _download_wheel_to(url, sha256, finish_to, src.name, stop_event, log_fn)
            if err is None:
                return src.index_url
            if stop_event is not None and stop_event.is_set():
                return None
            log(f"下载失败: {err}", log_fn)
        if attempt == 0:
            log("换源重试…", log_fn)
    return None


def ensure_uv_and_mirror(log_fn: Optional[Callable[[str], None]] = None,
                         stop_event: Optional[threading.Event] = None,
                         ) -> Tuple[Optional[str], Optional[str]]:
    """测速选最快 wheel 源；uv 未装时用胜者源下载安装。返回 (uv 路径, 胜出索引 URL)。"""
    uv = find_uv()
    if uv:
        return uv, _race_wheel(_PYPI_SOURCES, "uv", stop_event, log_fn)
    log("UV 未找到，正在下载…", log_fn)
    dest = UV_RUNTIME_DIR / "uv.exe"
    tmp = UV_RUNTIME_DIR / "_uv_tmp.whl"
    try:
        try:
            UV_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
            index = _race_wheel(_PYPI_SOURCES, "uv", stop_event, log_fn, finish_to=tmp)
            if index is None:
                return None, None
            exe = _unpack_uv_exe(tmp)
            if exe is None:
                log("UV 安装后未找到可执行文件", log_fn)
                return None, None
            dest.write_bytes(exe)
            log("UV 安装完成", log_fn)
            return str(dest), index
        finally:
            _unlink_quiet(tmp)
    except OSError as e:
        log(f"UV 安装失败: {e}", log_fn)
        return None, None


def pick_nvidia_mirror(log_fn: Optional[Callable[[str], None]] = None,
                       stop_event: Optional[threading.Event] = None) -> Optional[str]:
    """测速选最快 NVIDIA 源（CUDA 库安装用）。"""
    return _race_wheel(_NVIDIA_SOURCES, _NVIDIA_PROBE_PKG, stop_event, log_fn)


def _unpack_uv_exe(whl: Path) -> Optional[bytes]:
    """wheel(zip) 中提取 uv 可执行文件。"""
    try:
        with zipfile.ZipFile(whl) as zf:
            for n in zf.namelist():
                if n.rsplit("/", 1)[-1].lower() == "uv.exe":
                    return zf.read(n) or None
    except Exception:
        return None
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
