"""llama.cpp 安装/启动器：拉起 llama-server 并注册子进程表，退出自动终止。"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .env import APP_ROOT
from .installer import (
    InstallSteps, debug_log, detect_gpu_cached, pick_cuda_version,
    start_cancel_watcher, ver_tuple as _ver_tuple,
)
from .js_push import js_pusher
from batch_rename.env import SUBPROCESS_KWARGS
from batch_rename.subprocess_registry import register_subprocess, unregister_subprocess
from batch_rename.utils import force_rmtree, safe_int

# ── 路径 ──
LLAMA_DIR = APP_ROOT / "llama.cpp"
# 模型目录与 llama.cpp 同级，卸载不删
MODELS_DIR = LLAMA_DIR.parent / "models"
EXE_NAME = "llama-server.exe"


def _abs_dir(d: str) -> str:
    """目录配置归一为绝对路径；空值 = 默认 models/（与 llama.cpp 同级）。"""
    d = str(d or "").strip()
    if not d:
        return str(MODELS_DIR)
    p = Path(d)
    return str(p if p.is_absolute() else APP_ROOT / p)


def get_models_dir() -> Path:
    """返回模型文件夹路径。"""
    try:
        from .config_store import load_llama_config
        return Path(_abs_dir(load_llama_config().get("models_dir", "")))
    except Exception:
        return MODELS_DIR


# 稳定版构建信息（升级时同步更新）
STABLE_VERSION = "v1.2.0"
STABLE_BUILD_TAG = "b13368"
_STABLE_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{STABLE_BUILD_TAG}/"
# 稳定版直链清单（失效时回退 API）
_STABLE_BUILDS = [
    {"type": "cuda", "ver": "13.5",
     "precompiled_url": _STABLE_BASE + f"llama-{STABLE_BUILD_TAG}-bin-win-cuda-13.5-x64.zip",
     "precompiled_size": 229711961,
     "cudart_url": _STABLE_BASE + "cudart-llama-bin-win-cuda-13.5-x64.zip",
     "cudart_size": 426314199},
    {"type": "cuda", "ver": "12.4",
     "precompiled_url": _STABLE_BASE + f"llama-{STABLE_BUILD_TAG}-bin-win-cuda-12.4-x64.zip",
     "precompiled_size": 389543210,
     "cudart_url": _STABLE_BASE + "cudart-llama-bin-win-cuda-12.4-x64.zip",
     "cudart_size": 391443627},
    {"type": "vulkan", "ver": "",
     "precompiled_url": _STABLE_BASE + f"llama-{STABLE_BUILD_TAG}-bin-win-vulkan-x64.zip",
     "precompiled_size": 30696248, "cudart_url": "", "cudart_size": 0},
    {"type": "cpu", "ver": "",
     "precompiled_url": _STABLE_BASE + f"llama-{STABLE_BUILD_TAG}-bin-win-cpu-x64.zip",
     "precompiled_size": 27446602, "cudart_url": "", "cudart_size": 0},
]
GITHUB_TAG_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/"
# 预发布版取列表首个
GITHUB_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5"
# 自动模式加速站（直连失败后测速选源）
_AUTO_PROXIES = ("https://ghproxy.felicity.land", "https://cfgh.ikgy.top",
                 "https://ghgo.de5.net", "https://gh.monlor.com", "https://ghproxy.monkeyray.net")
_PROXY_PROBE_BYTES = 8 << 20
_PROXY_PROBE_WINDOW = 3.0
_PROXY_PROBE_TIMEOUT = 5.0

# ── 默认启动参数 ──
DEFAULTS: Dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 8080,
    "threads": -1,
    "threads_batch": -1,
    "ngl": "all",
    "ctx": 32768,
    "batch": 4096,
    "ubatch": 512,
    "npredict": -1,
    "parallel": 4,
    "timeout": 1200,
    "kv_quant": "",
    "kv_preset": "kv_unified",
    "reasoning_mode": "off",
    "load_mode": "none",
    "image_min_tokens": "",
    "image_max_tokens": "",
    "extra_args": "",
    "alias": "",
    "mmproj": "",
    "mmproj_auto": True,
    "no_mmproj_offload": False,
    # MTP 投机解码草稿令牌数上限（"" = 不启用）
    "spec_draft_n": "",
    # MoE 模型专用：把前 N 个专家层权重留在 CPU（0 = 全部上 GPU）
    "n_cpu_moe": 0,
    # MoE 专家显存缓存 MiB（0 = 关闭；缓存被反复命中的 CPU 专家权重）
    "moe_cache_mib": 0,
}

# ── 运行时状态 ──
_cache_lock = threading.Condition()
_release_fetching = False
_cached_release: Optional[Dict[str, Any]] = None
_cache_gen = 0

_llama_proc: Optional[subprocess.Popen] = None
_llama_state: Dict[str, Any] = {
    "running": False, "pid": None, "port": None, "model": None,
    "starting": False,
    "launch_failed": None,
    "port_conflict": None,
}
_state_lock = threading.Lock()

_launch_lock = threading.Lock()


def _stderr_log(m: str) -> None:
    sys.stderr.write(f"[llama] {m}\n")


def _notify_state_change():
    """启动/停止状态变化后通知前端刷新顶部胶囊（集成模式下显示 4 态）。"""
    try:
        js_pusher.push("llamaStateChanged")
    except Exception:
        pass


# ── Release 抓取与解析 ──

_FETCH_RETRIES = 3
_FETCH_BASE_DELAY = 1.0


def _fetch_json(url: str, timeout: float = 20.0,
                cancel_event: Optional[threading.Event] = None,
                retries: int = _FETCH_RETRIES) -> Any:
    """抓取并解析 JSON；网络抖动时退避重试。"""
    for attempt in range(1, retries + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise InstallCancelled()
        try:
            # 声明 gzip（GitHub JSON 压缩后约 1/10 体积）
            req = urllib.request.Request(url, headers={
                "User-Agent": "video-rename-gui",
                "Accept-Encoding": "gzip",
            })
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                stop_watch = None
                if cancel_event is not None:
                    stop_watch = start_cancel_watcher(cancel_event, resp.close)
                try:
                    raw = resp.read()
                    # urllib 不自动解压，magic 兜底
                    if (resp.headers.get("Content-Encoding", "").lower() == "gzip"
                            or raw[:2] == b"\x1f\x8b"):
                        raw = gzip.decompress(raw)
                    return json.loads(raw.decode("utf-8"))
                finally:
                    if stop_watch is not None:
                        stop_watch()
        except InstallCancelled:
            raise
        except urllib.error.HTTPError as e:
            if (e.code < 500 and e.code != 429) or attempt >= retries:
                raise
        except Exception:
            if cancel_event is not None and cancel_event.is_set():
                raise InstallCancelled()
            if attempt >= retries:
                raise
        if attempt < retries:
            if cancel_event is not None and cancel_event.is_set():
                raise InstallCancelled()
            time.sleep(_FETCH_BASE_DELAY * attempt)


def _norm_proxy(proxy: str) -> str:
    """规范化加速代理站地址：去首尾空白/尾部斜杠；缺协议时补 https://。"""
    p = (proxy or "").strip().rstrip("/")
    if p and not re.match(r"^https?://", p):
        p = "https://" + p
    return p


def _proxy_url(proxy: str, url: str) -> str:
    """把 GitHub 下载地址前缀为加速代理站地址（gh-proxy 类代理：代理站 + 完整原地址）。"""
    p = _norm_proxy(proxy)
    if not p or not url.startswith("http"):
        return url
    return f"{p}/{url}"


def _rank_proxies(target_url: str, stop_event: Optional[threading.Event] = None,
                  dbg: Optional[Callable[[str], None]] = None) -> List[str]:
    """并发测速内置加速站，返回可用站（快→慢）。"""
    proxies = list(_AUTO_PROXIES)
    if stop_event is not None and stop_event.is_set():
        raise InstallCancelled()
    state = {p: {"n": 0, "first_at": None, "done_at": None, "err": ""} for p in proxies}
    lock = threading.Lock()
    abort = threading.Event()

    def _set(proxy: str, **kw: Any) -> None:
        with lock:
            state[proxy].update(kw)

    def _worker(proxy: str) -> None:
        head = bytearray()
        n = 0
        first_at: Optional[float] = None
        try:
            req = urllib.request.Request(
                _proxy_url(proxy, target_url),
                headers={
                    "User-Agent": "video-rename-gui",
                    "Range": f"bytes=0-{_PROXY_PROBE_BYTES - 1}",
                })
            with urllib.request.urlopen(req, timeout=_PROXY_PROBE_TIMEOUT) as resp:
                stop_watch = start_cancel_watcher(abort, resp.close)
                try:
                    while n < _PROXY_PROBE_BYTES and not abort.is_set():
                        chunk = resp.read(64 * 1024)
                        if not chunk:
                            break
                        if len(head) < 4:
                            head.extend(chunk[:4 - len(head)])
                        n += len(chunk)
                        if first_at is None:
                            first_at = time.monotonic()
                            _set(proxy, first_at=first_at)
                        _set(proxy, n=n)
                finally:
                    stop_watch()
        except Exception as e:
            if not abort.is_set():
                _set(proxy, err=str(e)[:100] or "连接失败")
            return
        if n > 0 and bytes(head) != b"PK\x03\x04":
            _set(proxy, err="响应非 zip")
        elif n >= _PROXY_PROBE_BYTES:
            _set(proxy, done_at=time.monotonic())
        elif abort.is_set():
            return
        else:
            _set(proxy, err="响应提前结束")

    start = time.monotonic()
    threads = [threading.Thread(target=_worker, args=(p,), daemon=True,
                                name="llama-proxy-probe") for p in proxies]
    for t in threads:
        t.start()
    deadline = start + _PROXY_PROBE_WINDOW
    cancelled = False
    while time.monotonic() < deadline:
        if stop_event is not None and stop_event.is_set():
            cancelled = True
            break
        with lock:
            if all(st["done_at"] is not None or st["err"] for st in state.values()):
                break
        time.sleep(0.05)
    abort.set()
    end = time.monotonic()
    if cancelled:
        raise InstallCancelled()
    with lock:
        snap = {p: dict(st) for p, st in state.items()}
    ok = [(p, st) for p, st in snap.items() if not st["err"] and st["n"] > 0]

    def _speed(st: Dict[str, Any]) -> float:
        if st["done_at"] is not None:
            return st["n"] / max(st["done_at"] - (st["first_at"] or start), 1e-6)
        return st["n"] / max(end - start, 1e-6)

    ok.sort(key=lambda item: -_speed(item[1]))
    ranked = [p for p, _ in ok]
    if dbg is not None:
        parts = [f"{p} {_speed(st) / (1 << 20):.2f}MB/s" for p, st in ok]
        ranked_set = set(ranked)
        parts += [f"{p} 失败({st['err'] or '超时'})"
                  for p, st in snap.items() if p not in ranked_set]
        if parts:
            dbg("加速源测速: " + ", ".join(parts))
    return ranked


# ── 预编译二进制资源正则（CUDA 版含独立 cudart；Vulkan/CPU 版单个压缩包）──
_PRE_RES = [
    ("cuda", re.compile(r"llama-.*-bin-win-cuda-(\d+\.\d+)-x64\.zip$")),
    ("vulkan", re.compile(r"llama-.*-bin-win-vulkan-x64\.zip$")),
    ("cpu", re.compile(r"llama-.*-bin-win-cpu-x64\.zip$")),
]
_CUDART_RE = re.compile(r"cudart-llama-bin-win-cuda-(\d+\.\d+)-x64\.zip$")

# release 缓存有效期（秒）：避免一直使用过期版本列表
_CACHE_TTL = 10 * 60
_cached_release_at = 0.0

# 启动健康检查超时（秒）
_HEALTH_TIMEOUT_SEC = 90.0


def _build_key(b: Dict[str, Any]) -> str:
    """构建唯一标识，用作前端选项值。cuda 带版本号，其余用类型名。"""
    if b.get("type") == "cuda":
        return f"cuda-{b.get('ver', '')}"
    return b.get("type", "unknown")


def _parse_build_sel(sel: str, builds: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """把前端传回的 build_sel 解析为构建字典（如 "cuda-12.8"）；manual/空返回 None。"""
    if not sel or sel == "manual":
        return None
    return next((b for b in builds if _build_key(b) == sel), None)


def _stable_builds() -> List[Dict[str, Any]]:
    """稳定版静态构建清单（补 key）。"""
    return [{**b, "key": _build_key(b)} for b in _STABLE_BUILDS]


def _make_channel(cid: str, name: str, tag: str, builds: List[Dict[str, Any]],
                  gpu: Dict[str, Any]) -> Dict[str, Any]:
    """按 GPU 推荐构建并组装渠道字典。"""
    recommended_key = pick_cuda_version(
        gpu.get("cuda_max", ""),
        [(b["key"], b["ver"]) for b in builds if b["type"] == "cuda"],
    )
    if recommended_key is None:
        recommended_key = next((b["key"] for b in builds if b["type"] == "cpu"), None)
    return {"id": cid, "name": name, "tag": tag,
            "builds": builds, "recommended_key": recommended_key}


def get_stable_release_assets() -> Dict[str, Any]:
    """返回稳定版静态构建渠道。"""
    gpu = detect_gpu_cached()
    channel = _make_channel("stable", "稳定版",
                            f"{STABLE_VERSION} · {STABLE_BUILD_TAG}", _stable_builds(), gpu)
    return {"ok": True, "channels": [channel], "gpu": gpu}


def _fetch_stable_build_from_api(build_key: str,
                                 stop_event: Optional[threading.Event] = None,
                                 proxy: str = "") -> Optional[Dict[str, Any]]:
    """从 GitHub API 取稳定版同 key 构建（直链失效回退）。"""
    url = GITHUB_TAG_API + STABLE_BUILD_TAG
    if proxy:
        url = _proxy_url(proxy, url)
    parsed = _parse_release_assets(
        _fetch_json(url, timeout=8.0, cancel_event=stop_event, retries=1))
    if not parsed:
        return None
    return next((b for b in parsed[1] if b["key"] == build_key), None)


def _parse_release_assets(data: Any) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
    """解析单个 release 的 win 构建资产；无可用构建返回 None。"""
    if not isinstance(data, dict):
        return None
    assets = data.get("assets", []) or []
    pairs: Dict[str, Dict[str, Any]] = {}

    def _new_pair(t: str, ver: str) -> Dict[str, Any]:
        return {"type": t, "ver": ver, "precompiled_url": "", "cudart_url": "",
                "precompiled_size": 0, "cudart_size": 0}

    for a in assets:
        name = a.get("name", "")
        url = a.get("browser_download_url", "")
        size = int(a.get("size") or 0)  # 供下载后完整性校验
        for t, rgx in _PRE_RES:
            m = rgx.search(name)
            if m:
                ver = m.group(1) if m.groups() else ""
                key = f"{t}-{ver}" if ver else t
                pairs.setdefault(key, _new_pair(t, ver))
                pairs[key]["precompiled_url"] = url
                pairs[key]["precompiled_size"] = size
                break
        m = _CUDART_RE.search(name)
        if m:
            ver = m.group(1)
            key = f"cuda-{ver}"
            pairs.setdefault(key, _new_pair("cuda", ver))
            pairs[key]["cudart_url"] = url
            pairs[key]["cudart_size"] = size

    order = {"cuda": 0, "vulkan": 1, "cpu": 2}
    builds = []
    for info in pairs.values():
        if not info["precompiled_url"]:
            continue
        b = {"type": info["type"], "ver": info["ver"],
             "precompiled_url": info["precompiled_url"], "cudart_url": info.get("cudart_url", ""),
             "precompiled_size": info.get("precompiled_size", 0),
             "cudart_size": info.get("cudart_size", 0)}
        b["key"] = _build_key(b)
        builds.append(b)

    if not builds:
        return None

    def _sort_key(b: Dict[str, Any]) -> Tuple[int, int, int]:
        """排序键：类型优先（CUDA 前），CUDA 版本高者优先。"""
        vt = _ver_tuple(b["ver"]) if b.get("ver") else (0,)
        return (order.get(b["type"], 9),
                -vt[0] if vt else 0,
                -vt[1] if len(vt) > 1 else 0)

    builds.sort(key=_sort_key)
    return (str(data.get("tag_name", "")), builds)


def get_latest_release_assets(force: bool = False,
                              stop_event: Optional[threading.Event] = None) -> Dict[str, Any]:
    """拉取最新预发布版构建资源。"""
    global _cached_release, _cached_release_at, _release_fetching, _cache_gen
    with _cache_lock:
        if not force and _cached_release is not None and (time.time() - _cached_release_at) < _CACHE_TTL:
            return _cached_release

        gen = _cache_gen
        while _release_fetching:
            if stop_event is not None and stop_event.is_set():
                raise InstallCancelled()
            _cache_lock.wait(0.25)
            if _cache_gen != gen:
                return _cached_release
            if not force and _cached_release is not None and (time.time() - _cached_release_at) < _CACHE_TTL:
                return _cached_release
        _release_fetching = True

    try:
        releases = _fetch_json(GITHUB_API, cancel_event=stop_event)
        if not isinstance(releases, list):
            raise RuntimeError("GitHub 返回格式异常，未获取到 release 列表")
        pre = next((f for f in (_parse_release_assets(rel) for rel in releases
                                if isinstance(rel, dict)) if f is not None), None)
        if pre is None:
            raise RuntimeError("最近 release 中没有可用 win 构建资产")

        gpu = detect_gpu_cached()
        result: Dict[str, Any] = {
            "ok": True,
            "channels": [_make_channel("pre", "预发布版", pre[0], pre[1], gpu)],
            "gpu": gpu,
        }
        with _cache_lock:
            _cached_release = result
            _cached_release_at = time.time()  # 抓取完成时刻起算 TTL
            _cache_gen += 1
        return result
    finally:
        with _cache_lock:
            _release_fetching = False
            _cache_lock.notify_all()


# ── 状态 / 模型扫描 ──

def _is_mmproj_name(name: str) -> bool:
    return "mmproj" in name.lower()


def _is_mtp_name(name: str) -> bool:
    """mtp 开头的 gguf 是投机解码草稿模型，不作为主模型列出。"""
    return name.lower().startswith("mtp")


def _find_draft_model(model_path: Path) -> Optional[Path]:
    """投机解码草稿模型：主模型目录子树或上一级目录内 mtp 开头的 .gguf，多个时取体积最小。"""
    try:
        files = {p for p in model_path.parent.rglob("mtp*.gguf") if p.is_file()}
        files.update(p for p in model_path.parent.parent.glob("mtp*.gguf") if p.is_file())
        candidates = [(p.stat().st_size, str(p), p) for p in files]
        return min(candidates)[2] if candidates else None
    except OSError:
        return None


def scan_mmprojs(model_path: Path) -> List[str]:
    """列出模型目录（含子目录）及上一级目录下的 mmproj 投影文件。"""
    d = Path(model_path).parent
    if not d.is_dir():
        return []
    found = {str(p) for p in d.rglob("*.gguf") if _is_mmproj_name(p.name)}
    found.update(str(p) for p in d.parent.glob("*.gguf") if _is_mmproj_name(p.name))
    return sorted(found)


def _pick_mmproj(model_path: Path, mmprojs: List[str]) -> str:
    if not mmprojs:
        return ""
    if len(mmprojs) == 1:
        return mmprojs[0]
    m_tokens = set(re.split(r"[^a-zA-Z0-9]+", Path(model_path).stem.lower()))
    def _score(p: str) -> int:
        p_tokens = set(re.split(r"[^a-zA-Z0-9]+", Path(p).stem.lower()))
        return len(m_tokens & p_tokens)
    return max(sorted(mmprojs), key=_score)


_GGUF_INT_TYPES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 10: "Q", 11: "q"}


def _read_gguf_meta(path: Path, max_bytes: int = 16 << 20) -> Dict[str, Any]:
    """读取 GGUF 文件头部的 KV 元数据（大词表模型头部可达数 MB，避免截断漏读）。"""
    try:
        with open(path, "rb") as f:
            head = f.read(max_bytes)
    except OSError:
        return {}
    if len(head) < 28 or head[:4] != b"GGUF":
        return {}
    # GGUF 规范为小端；版本号 1/2/3 之外的文件按无效处理
    try:
        ver, = struct.unpack_from("<I", head, 4)
    except struct.error:
        return {}
    if ver not in (1, 2, 3):
        return {}
    out: Dict[str, Any] = {}

    def _val(t: int, pos: int):
        """按 GGUF 类型读取一个值（含数组元素），返回 (value, 新位置)。"""
        if t in _GGUF_INT_TYPES:
            fmt = "<" + _GGUF_INT_TYPES[t]
            v, = struct.unpack_from(fmt, head, pos)
            return v, pos + struct.calcsize(fmt)
        if t == 6:  # float32
            v, = struct.unpack_from("<f", head, pos)
            return v, pos + 4
        if t == 7:  # bool
            return bool(head[pos]), pos + 1
        if t == 8:  # string
            n, = struct.unpack_from("<Q", head, pos)
            pos += 8
            return head[pos:pos + n].decode("utf-8", "replace"), pos + n
        if t == 9:  # array
            at, cnt = struct.unpack_from("<IQ", head, pos)
            pos += 12
            arr = []
            for _ in range(cnt):
                v, pos = _val(at, pos)
                arr.append(v)
            return arr, pos
        if t == 12:  # float64
            v, = struct.unpack_from("<d", head, pos)
            return v, pos + 8
        raise ValueError(f"未知 GGUF 类型: {t}")

    try:
        _, kv_count = struct.unpack_from("<QQ", head, 8)
        pos = 24
        for _ in range(kv_count):
            n, = struct.unpack_from("<Q", head, pos)
            pos += 8
            key = head[pos:pos + n].decode("utf-8", "replace")
            pos += n
            t, = struct.unpack_from("<I", head, pos)
            pos += 4
            out[key], pos = _val(t, pos)
    except (struct.error, IndexError, OverflowError, ValueError):
        return out
    return out


_scan_cache_lock = threading.Lock()

_fp_cache: Dict[str, Tuple[str, float]] = {}
_FP_TTL_SEC = 60.0
_last_scan: Dict[str, Tuple[str, List[Dict[str, Any]]]] = {}


def _dir_fingerprint(base: Path, force: bool = False) -> str:
    """模型目录指纹：所有 *.gguf 的（相对路径, 大小, mtime_ns）。"""
    key = str(base)
    now = time.monotonic()
    if not force:
        hit = _fp_cache.get(key)
        if hit and now - hit[1] < _FP_TTL_SEC:
            return hit[0]
    entries = []
    for p in base.rglob("*.gguf"):
        try:
            st = p.stat()
            entries.append((str(p.relative_to(base)), st.st_size, st.st_mtime_ns))
        except OSError:
            entries.append((str(p.relative_to(base)), -1, -1))
    digest = hashlib.sha1()
    for e in sorted(entries):
        digest.update(repr(e).encode("utf-8", "surrogatepass"))
    fp = digest.hexdigest()
    _fp_cache[key] = (fp, now)
    return fp


def _load_scan_cache() -> Dict[str, Any]:
    """读模型扫描缓存（mtime 缓存），缺失/损坏按无缓存处理；结构 {"dirs": {dir: {fingerprint, models}}}。"""
    try:
        from .workspace_paths import LLAMA_SCAN_CACHE_FILE
        from .workspace_store import read_json_cached
        return read_json_cached(LLAMA_SCAN_CACHE_FILE)
    except Exception:
        return {}


def _save_scan_cache(models_dir: str, fingerprint: str,
                     models: List[Dict[str, Any]]) -> None:
    """写模型扫描缓存（按目录分键，互不覆盖）；写失败静默（下次全量扫描兜底）。"""
    try:
        from .workspace_paths import LLAMA_SCAN_CACHE_FILE
        from .workspace_store import write_json
        data = _load_scan_cache()
        dirs = data.setdefault("dirs", {})
        dirs[models_dir] = {"fingerprint": fingerprint, "models": models}
        write_json(LLAMA_SCAN_CACHE_FILE, data)
    except Exception:
        pass


def _scan_full(base: Path) -> List[Dict[str, Any]]:
    """全量扫描：过滤主模型，合片统计大小，逐个读 GGUF 头并聚合 mmproj。"""
    all_gguf = sorted(base.rglob("*.gguf"))
    models = [p for p in all_gguf
              if not _is_mmproj_name(p.name) and not _is_mtp_name(p.name)
              and _is_first_shard(p.name)]

    mmprojs_all = sorted(str(p) for p in all_gguf if _is_mmproj_name(p.name))
    shards: Dict[Tuple[str, str], List[Path]] = {}
    for p in all_gguf:
        prefix = _shard_prefix(p.name)
        if prefix:
            shards.setdefault((str(p.parent), prefix), []).append(p)

    out = []
    draft_cache: Dict[Path, Optional[Path]] = {}
    for p in models:
        pdir = p.parent
        prefix = _shard_prefix(p.name)
        if prefix:
            files = shards[(str(pdir), prefix)]
            name = prefix + ".gguf"
        else:
            files, name = [p], p.name
        size_mb = 0.0
        for f in files:
            try:
                size_mb += f.stat().st_size / (1024 * 1024)
            except OSError:
                pass
        info = _extract_model_info(_read_gguf_meta(p))
        if pdir in draft_cache:
            draft = draft_cache[pdir]
        else:
            draft = _find_draft_model(p)
            draft_cache[pdir] = draft
        near = {pdir, pdir.parent}
        mmprojs = [m for m in mmprojs_all
                   if Path(m).parent in near or _path_in_dir(m, str(pdir))]
        out.append({
            "name": name, "path": str(p), "size_mb": round(size_mb, 1),
            "mmprojs": mmprojs,
            "pick_mmproj": _pick_mmproj(p, mmprojs),
            "mtp_draft": str(draft) if draft else "",
            "moe": info["moe"],
            "expert_count": info["experts"],
            "ctx": info["ctx"],
            "layers": info["layers"],
            "nextn": info["nextn"],
        })
    return out


def scan_models(models_dir: Optional[Path] = None,
                force: bool = False) -> List[Dict[str, Any]]:
    """扫描模型文件夹下的 .gguf 模型（排除 mmproj 与分片模型的非首片）。"""
    base = models_dir or get_models_dir()
    if not base.is_dir():
        return []
    with _scan_cache_lock:
        fp = _dir_fingerprint(base, force=force)
        hit = _last_scan.get(str(base))
        if hit and hit[0] == fp:
            return hit[1]
        cached = _load_scan_cache().get("dirs", {}).get(str(base))
        if cached and cached.get("fingerprint") == fp:
            models = cached.get("models") or []
            _last_scan[str(base)] = (fp, models)
            return models
        out = _scan_full(base)
        _save_scan_cache(str(base), fp, out)
        _last_scan[str(base)] = (fp, out)
        return out


# ── per-model 参数记忆 ──
_GLOBAL_ONLY_KEYS = frozenset({
    "model", "auto_run", "show_logs", "models_dir", "last_model",
    "integrate", "enabled",
})


def model_config_updates(params: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """从提交的完整参数中拆分 per-model 更新（剔除全局键）。"""
    model = str(params.get("model") or "")
    if not model:
        return "", {}
    updates: Dict[str, Any] = {}
    for k, v in params.items():
        if k in _GLOBAL_ONLY_KEYS:
            continue
        if k == "n_cpu_moe" or k == "moe_cache_mib":
            try:
                n = int(v or 0)
            except (ValueError, TypeError):
                n = 0
            updates[k] = n if n > 0 else None
        else:
            updates[k] = v
    return model, updates


def apply_model_configs(params: Dict[str, Any]) -> bool:
    """把提交参数合并进指定模型的 per-model 配置。"""
    from .config_store import update_llama_model_configs
    model, updates = model_config_updates(params)
    if not model or not updates:
        return False

    def _mutate(mcfgs):
        key, _ = _model_cfg_for(model, mcfgs)
        if key != model:
            mcfgs.pop(key, None)
        entry = mcfgs.setdefault(model, {})
        for k, v in updates.items():
            if v is None:
                entry.pop(k, None)
            else:
                entry[k] = v
        return mcfgs

    update_llama_model_configs(_mutate)
    return True


def ensure_model_configs(models: List[Dict[str, Any]]) -> Dict[str, Any]:
    """为扫描到的新模型初始化 per-model 配置。"""
    from .config_store import (load_llama_config, load_llama_model_configs,
                               update_llama_model_configs)
    by_path = {str(m["path"]): m for m in models if m.get("path")}
    if not by_path:
        return {}
    mcfgs = load_llama_model_configs()
    missing = [p for p in by_path
               if p not in mcfgs and not any(_same_path(p, k) for k in mcfgs)]
    if missing:
        llama = load_llama_config() or {}

        def _mutate(inner):
            for p in missing:
                entry = {k: v for k, v in llama.items()
                         if k not in _GLOBAL_ONLY_KEYS}
                mctx = safe_int(by_path[p].get("ctx"), 0)
                entry["ctx"] = min(DEFAULTS["ctx"], mctx) if mctx > 0 else DEFAULTS["ctx"]
                entry.pop("n_cpu_moe", None)
                entry.pop("moe_cache_mib", None)
                inner[p] = entry
            return inner

        update_llama_model_configs(_mutate)
        mcfgs = load_llama_model_configs()
    return mcfgs


def _path_in_dir(p: str, d: str) -> bool:
    """p（绝对路径）是否位于目录 d 下（分隔符双向归一，杜绝前缀误判）。"""
    if not d:
        return False
    p = str(p).replace("\\", "/")
    d = str(d).replace("\\", "/").rstrip("/")
    return p == d or p.startswith(d + "/")


def _same_path(a: str, b: str) -> bool:
    """Windows 路径相等（大小写/分隔符不敏感）。"""
    try:
        return Path(a) == Path(b)
    except (TypeError, ValueError):
        return False


def _model_cfg_for(path: str, cfgs: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """按路径取 per-model 配置，返回 (实际键, 配置)；大小写/分隔符不同也能命中。"""
    if not isinstance(cfgs, dict):
        return path, {}
    cfg = cfgs.get(path)
    if isinstance(cfg, dict):
        return path, cfg
    for key, val in cfgs.items():
        if isinstance(val, dict) and _same_path(key, path):
            return key, val
    return path, {}


def purge_stale_after_dir_change(old_dir: str, new_dir: str) -> bool:
    """模型目录变更后的高层清理：独立文件失效条目 + last_model。返回是否发生清理。"""
    from .config_store import (load_llama_config, load_llama_model_configs,
                               update_llama_config, update_llama_model_configs)
    if str(old_dir or "") == str(new_dir or ""):
        return False
    nd = _abs_dir(new_dir)
    mcfgs = load_llama_model_configs()
    stale = [p for p in mcfgs if not _path_in_dir(p, nd)]
    lm = str(load_llama_config().get("last_model") or "")
    lm_stale = bool(lm) and not _path_in_dir(lm, nd)
    if not stale and not lm_stale:
        return False

    if stale:
        def _mutate(inner):
            for p in stale:
                inner.pop(p, None)
            return inner

        update_llama_model_configs(_mutate)
    if lm_stale:
        def _mutate_cfg(c):
            c.pop("last_model", None)
            return c

        update_llama_config(_mutate_cfg)
    return True


def get_status() -> Dict[str, Any]:
    """返回 llama.cpp 安装/运行状态。"""
    dir_exists = LLAMA_DIR.is_dir()
    ready = (LLAMA_DIR / EXE_NAME).is_file()
    with _state_lock:
        running = bool(_llama_state["running"]) and _llama_proc is not None and _llama_proc.poll() is None
        state = dict(_llama_state)
        state["running"] = running
    return {
        "dir_exists": dir_exists,
        "ready": ready,
        "models_dir": str(get_models_dir()),
        "default_models_dir": str(MODELS_DIR),
        "models": scan_models(),
        "running": running,
        "starting": bool(state.get("starting")),      # 正在启动（Popen 后、健康检查未通过）
        "launch_failed": state.get("launch_failed"),  # 最近一次启动失败原因；None = 无
        "port_conflict": state.get("port_conflict"),  # 最近一次预检命中的端口；None = 无冲突
        "pid": state.get("pid"),
        "port": state.get("port"),
        "model": state.get("model"),
    }


# ── 安装 / 卸载 ──


class InstallCancelled(Exception):
    """安装被用户取消：外层据此返回「安装已取消」并清理未完成的下载文件。"""


def _log_network_fallback(log_fn) -> None:
    """下载失败后的手动安装指引日志。"""
    log_fn("网络原因导致失败时，请稍后再试；也可手动下载解压安装：")
    log_fn("打开 https://github.com/ggml-org/llama.cpp/releases 下载对应 zip"
           "（cuda 预编译包，内含 llama-server.exe）")
    log_fn(f"解压后放入 {LLAMA_DIR} 文件夹，重新打开设置刷新状态即可。")


def _normalize_layout(target: Path) -> bool:
    """确保 llama-server.exe 位于 target 根目录；若被包了一层子目录则上提。"""
    if (target / EXE_NAME).is_file():
        return True
    nested = None
    for p in target.rglob(EXE_NAME):
        nested = p.parent
        break
    if nested and nested != target:
        for item in list(nested.iterdir()):
            dest = target / item.name
            if dest.exists():
                if dest.is_dir():
                    shutil.rmtree(dest, ignore_errors=True)
                else:
                    dest.unlink()
            shutil.move(str(item), str(target / item.name))
        for d in sorted([x for x in nested.rglob("*") if x.is_dir()], key=lambda x: -len(str(x))):
            try:
                d.rmdir()
            except OSError:
                pass
        try:
            nested.rmdir()
        except OSError:
            pass
    return (target / EXE_NAME).is_file()


_SHARD_RE = re.compile(r"^(.+)-(\d+)-of-\d+\.gguf$", re.I)


def _shard_prefix(name: str) -> str:
    """分片文件名 → 模型前缀；非分片返回空串。"""
    m = _SHARD_RE.match(name)
    return m.group(1) if m else ""


def _is_first_shard(name: str) -> bool:
    """分片模型（形如 model-00001-of-00003.gguf）仅第 1 片含元数据，扫描时跳过其余片。"""
    m = _SHARD_RE.match(name)
    return m is None or int(m.group(2)) == 1


def _extract_model_info(meta: Dict[str, Any]) -> Dict[str, Any]:
    """从 GGUF 元数据提取 ctx/层数/专家数/NextN 层数（键名带架构前缀，读不到返回 0）。"""
    arch = meta.get("general.architecture")
    if isinstance(arch, list):
        arch = arch[0] if arch else ""
    prefix = (str(arch) + ".") if arch else ""

    def g(*keys):
        for k in keys:
            if k in meta:
                v = meta[k]
                if isinstance(v, list):
                    continue
                try:
                    return int(v)
                except (ValueError, TypeError):
                    return 0
        return 0

    ctx = g(prefix + "context_length", "llama.context_length")
    layers = g(prefix + "block_count", "llama.block_count")
    experts = g(prefix + "expert_count", "llama.expert_count")
    nextn = g(prefix + "nextn_predict_layers", "llama.nextn_predict_layers")
    return {"ctx": ctx, "layers": layers, "experts": experts,
            "nextn": nextn, "moe": experts > 1}


def install(build_sel: str, log_fn=None, proxy: str = "",
            stop_event: Optional[threading.Event] = None,
            channel: str = "stable") -> Dict[str, Any]:
    """安装 llama.cpp：支持 manual / cuda-<ver> / vulkan / cpu；channel ∈ stable/pre。

    proxy 为空时自动选源，否则固定使用该代理。"""
    log_fn = log_fn or _stderr_log
    proxy = _norm_proxy(proxy)

    def _check_cancel() -> None:
        if stop_event is not None and stop_event.is_set():
            raise InstallCancelled()

    def _auto_enable() -> None:
        from .config_store import update_llama_config
        update_llama_config(lambda c: c.update(enabled=True, integrate=True))

    if not build_sel:
        return {"ok": False, "error": "未指定构建（manual / cuda-<ver>）"}

    if build_sel == "manual":
        LLAMA_DIR.mkdir(parents=True, exist_ok=True)
        models_dir = get_models_dir()
        models_dir.mkdir(parents=True, exist_ok=True)
        log_fn("已创建 llama.cpp 文件夹（手动安装模式）。")
        log_fn(f"请将对应的编译版本解压进：{LLAMA_DIR}（需包含 llama-server.exe 及其依赖文件）")
        log_fn(f"模型文件 (.gguf) 请放入：{models_dir}")
        _auto_enable()
        return {
            "ok": True,
            "manual": True,
            "message": "已创建 llama.cpp 文件夹（手动安装）。请将对应的编译版本解压放入该目录、把 .gguf 模型放入模型文件夹后刷新状态即可。",
            "dir": str(LLAMA_DIR),
            "models_dir": str(models_dir),
        }

    # 仍在运行时拒绝覆盖（避免占用中的 exe 触发 PermissionError）
    with _state_lock:
        busy = _llama_proc is not None and _llama_proc.poll() is None
        pid = _llama_proc.pid if _llama_proc is not None else None
    if busy:
        return {"ok": False, "error": f"llama-server 正在运行（PID {pid}），请先停止服务再安装/更新"}
    if channel not in ("stable", "pre"):
        return {"ok": False, "error": f"未找到版本渠道: {channel}"}

    steps = InstallSteps(2, weights=[90, 10])
    dl_step, extract_step = 1, 2
    if channel == "stable":
        ch = {"tag": f"{STABLE_VERSION} · {STABLE_BUILD_TAG}", "builds": _stable_builds()}
    else:
        try:
            _check_cancel()
            release = get_latest_release_assets(stop_event=stop_event)
        except InstallCancelled:
            return {"ok": False, "cancelled": True, "error": "安装已取消"}
        except Exception as e:
            _log_network_fallback(log_fn)
            return {"ok": False, "error": f"获取 release 失败: {e}"}
        if not release.get("ok"):
            return {"ok": False, "error": release.get("error", "获取 release 失败")}
        ch = next((c for c in release.get("channels", []) if c.get("id") == channel), None)
        if ch is None:
            return {"ok": False, "error": f"未找到版本渠道: {channel}"}
    build = _parse_build_sel(build_sel, ch["builds"])
    if build is None:
        return {"ok": False, "error": f"未找到构建: {build_sel}"}
    try:
        _check_cancel()
    except InstallCancelled:
        return {"ok": False, "cancelled": True, "error": "安装已取消"}
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)

    key = build["key"]
    pre_zip = LLAMA_DIR / f"_pre_{key}.zip"
    cu_zip = LLAMA_DIR / f"_cudart_{key}.zip"
    try:
        tag = build["type"] + ((" " + build["ver"]) if build["ver"] else "")
        log_fn(f"开始安装 llama.cpp（{ch['tag']} · {tag}）…")
        _check_cancel()
        if proxy:
            log_fn(f"下载将使用加速代理：{proxy}")

        items = [{"url": build["precompiled_url"],
                  "filename": pre_zip.name,
                  "size": int(build.get("precompiled_size") or 0),
                  "label": "预编译"}]
        if build.get("cudart_url"):
            items.append({"url": build["cudart_url"],
                          "filename": cu_zip.name,
                          "size": int(build.get("cudart_size") or 0),
                          "label": "cudart"})
        total_bytes = sum(e["size"] for e in items)
        dl_lock = threading.Lock()
        dl_state = {"done_base": 0, "total": total_bytes, "log_pct": -1}

        def _dl_progress(ev: Dict[str, Any]):
            if ev.get("type") != "progress" or not ev.get("total") or ev.get("pct") is None:
                return
            # 全局进度：已完成包 + 本轮已下载字节
            with dl_lock:
                total = dl_state["total"]
                if total:
                    done = dl_state["done_base"] + int(ev.get("done") or 0)
                    done = max(0, min(done, total))
                    pct, total = done / total, total
                else:
                    done, total, pct = int(ev.get("done") or 0), ev["total"], ev["pct"]
                cur = int(pct * 100)
                should_log = cur > dl_state["log_pct"]
                if should_log:
                    dl_state["log_pct"] = cur
            if should_log:
                log_fn(f"  下载中 {cur}%"
                       f"（{done // (1024 * 1024)}"
                       f"/{total // (1024 * 1024)} MB）")
            steps.push(dl_step, pct)

        steps.push(dl_step)
        from . import models_downloader
        dbg = debug_log()

        def _download_log(msg: str) -> None:
            (dbg if ("失败" in msg or "重试" in msg) else log_fn)(msg)

        r: Dict[str, Any] = {}
        pending = items

        def _try_source(src: str) -> bool:
            """用指定下载源补齐 pending 包。"""
            nonlocal r, pending
            r = models_downloader.download_urls_parallel(
                [{**e, "url": _proxy_url(src, e["url"])} for e in pending],
                str(LLAMA_DIR), log_fn=_download_log, progress_cb=_dl_progress,
                cancel_event=stop_event, fail_fast=not proxy)
            if r.get("cancelled"):
                raise InstallCancelled()
            if r.get("ok"):
                return True
            failed = {f["file"] for f in r.get("failed") or []}
            if not failed:
                pending = []
                return False
            done = [e for e in pending if e["label"] not in failed]
            pending = [e for e in pending if e["label"] in failed]
            if done:
                with dl_lock:
                    dl_state["done_base"] += sum(int(e["size"] or 0) for e in done)
            return False

        ranked_proxies: Optional[List[str]] = None

        def _run_sources() -> bool:
            nonlocal ranked_proxies
            if proxy:
                _try_source(proxy)
                return bool(r.get("ok"))
            if _try_source(""):
                return True
            if not pending:
                return False
            if ranked_proxies is None:
                ranked_proxies = _rank_proxies(pending[0]["url"], stop_event, dbg)
            if ranked_proxies:
                dbg(f"GitHub 直连下载失败，改用加速源 {ranked_proxies[0]}…")
            else:
                dbg("加速源测速均失败，跳过加速源")
            for i, src in enumerate(ranked_proxies):
                if _try_source(src):
                    return True
                if not pending:
                    return False
                if i + 1 < len(ranked_proxies):
                    dbg(f"加速源 {src}下载失败，改用加速源 {ranked_proxies[i + 1]}…")
            return bool(r.get("ok"))

        if not _run_sources() and channel == "stable" and pending:
            log_fn("稳定版内置地址下载失败，正在查询构建列表确认资产地址…")
            try:
                fb = _fetch_stable_build_from_api(build["key"], stop_event, proxy)
            except InstallCancelled:
                raise
            except Exception as e:
                log_fn(f"获取稳定版构建列表失败: {e}")
                fb = None
            if fb is not None:
                fallback = {
                    "预编译": (fb.get("precompiled_url") or "", int(fb.get("precompiled_size") or 0)),
                    "cudart": (fb.get("cudart_url") or "", int(fb.get("cudart_size") or 0)),
                }
                if all(fallback[e["label"]][0] for e in pending):
                    changed = [e for e in pending
                               if fallback[e["label"]] != (e["url"], e["size"])]
                    if changed:
                        log_fn(f"稳定版内置地址失效，改用构建列表中的 {STABLE_BUILD_TAG} 资产重试…")
                        for e in changed:
                            (LLAMA_DIR / e["filename"]).unlink(missing_ok=True)
                        for e in pending:
                            e["url"], e["size"] = fallback[e["label"]]
                        with dl_lock:
                            dl_state["total"] = dl_state["done_base"] + sum(e["size"] for e in pending)
                            dl_state["log_pct"] = -1
                        ranked_proxies = None  # 新地址重新测速
                        _run_sources()
        if not r.get("ok"):
            errs = "；".join(dict.fromkeys(str(f["error"]) for f in r.get("failed") or []))
            _log_network_fallback(log_fn)
            if proxy:
                # 代理只作用于下载：超时/失败时大概率是代理站本身失效
                log_fn(f"提示：当前加速代理站 {proxy} 可能已失效或暂时不稳定。")
                log_fn("可用浏览器/搜索引擎搜索「GitHub 加速代理」查找最新可用地址，")
                log_fn("回到安装弹窗的「加速代理地址」中换一个再试；也可改用「优先 GitHub 直连」或「手动安装」。")
            else:
                log_fn("GitHub 直连与内置加速源均下载失败：请稍后再试，或在安装弹窗手动填写加速代理地址。")
            return {"ok": False, "error": f"下载失败: {errs or r.get('error') or '未知错误'}"}

        _check_cancel()
        steps.push(extract_step)
        with zipfile.ZipFile(pre_zip) as z:
            z.extractall(LLAMA_DIR)
        if build.get("cudart_url"):
            _check_cancel()
            with zipfile.ZipFile(cu_zip) as z:
                z.extractall(LLAMA_DIR)
        else:
            log_fn("该版本无独立 cudart 包，跳过")

        if not _normalize_layout(LLAMA_DIR):
            return {"ok": False, "error": "解压后未找到 llama-server.exe，目录结构可能异常"}
        models_dir = get_models_dir()
        models_dir.mkdir(parents=True, exist_ok=True)
        log_fn(f"[完成] 安装完成：llama.cpp（{tag}）已就绪，请进入本地推理页面下载模型或将模型放入 {models_dir}")
        _auto_enable()
        return {"ok": True,
                "message": f"llama.cpp（{tag}）安装完成",
                "dir": str(LLAMA_DIR),
                "models_dir": str(models_dir)}
    except InstallCancelled:
        log_fn("安装已取消。")
        return {"ok": False, "cancelled": True, "error": "安装已取消"}
    except Exception as e:
        return {"ok": False, "error": f"安装失败: {e}"}
    finally:
        pre_zip.unlink(missing_ok=True)
        cu_zip.unlink(missing_ok=True)


def remove(log_fn=None) -> Dict[str, Any]:
    """卸载：先停止运行中的服务，再删除 llama.cpp 目录；删除失败如实返回。"""
    log_fn = log_fn or _stderr_log
    try:
        stop(log_fn=log_fn)
    except Exception as e:
        log_fn(f"停止服务时出错，继续删除: {e}")

    if LLAMA_DIR.is_dir():
        last_err: Optional[Exception] = None
        for _attempt in range(3):
            try:
                force_rmtree(LLAMA_DIR)
                last_err = None
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(0.5)
        if last_err is not None:
            leftover = [str(p) for p in LLAMA_DIR.rglob("*") if p.is_file()]
            detail = f"（{len(leftover)} 个文件可能被占用: {leftover[0]}{'…' if len(leftover) > 1 else ''}）" if leftover else ""
            return {"ok": False, "error": f"删除失败: {last_err}{detail}"}
    if LLAMA_DIR.is_dir():
        return {"ok": False, "error": "目录仍然存在，可能文件被占用，无法卸载"}
    log_fn("已卸载 llama.cpp。")
    try:
        from .config_store import update_llama_config
        update_llama_config(lambda c: c.update(enabled=False, integrate=False))
    except Exception as e:
        log_fn(f"关闭 llama 开关时出错: {e}")
    return {"ok": True, "message": "已卸载 llama.cpp"}


# ── 启动 / 停止 ──

def _model_layers(model_path: Path) -> int:
    """从 GGUF 头部读模型层数；读取失败返回 0。"""
    try:
        return int(_extract_model_info(_read_gguf_meta(model_path))["layers"])
    except Exception:
        return 0


def _port_in_use(host: str, port: int) -> bool:
    """端口占用预检：connect 成功 = 已有监听者；地址无法解析等异常情况视为无法判定。"""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex((host, port)) == 0
    except (OSError, OverflowError, ValueError):
        return False


def _local_host(host: str) -> str:
    """监听地址归一为本机可探测地址（0.0.0.0/:: → 127.0.0.1）。"""
    return "127.0.0.1" if host in ("0.0.0.0", "::", "") else host


def _build_args(model_path: Path, p: Dict[str, Any], layers: int = 0,
                nextn: int = 0) -> List[str]:
    def num(key, default):
        return safe_int(p.get(key, default), default)

    # 满层传 all：llama.cpp 卸载单位含输出层，传具体层数会留下块 0
    ngl_raw = p.get("ngl")
    ngl_raw = DEFAULTS["ngl"] if ngl_raw in (None, "") else str(ngl_raw).strip().lower()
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
    # 缓存预设：统一 KV / 连续批处理提速 / 关闭统一 KV
    kv_preset = str(p.get("kv_preset", DEFAULTS["kv_preset"]) or "").strip()
    if kv_preset == "kv_unified":
        args.append("--kv-unified")
    elif kv_preset == "disable_reuse":
        args += ["--kv-unified", "--cache-ram", "0", "--ctx-checkpoints", "0"]
    elif kv_preset == "no_kv_unified":
        args.append("--no-kv-unified")
    # MoE 模型：把前 N 个专家层权重留在 CPU（0 = 不启用）
    n_cpu_moe = num("n_cpu_moe", 0)
    if n_cpu_moe > 0:
        args += ["--n-cpu-moe", str(n_cpu_moe)]
    # MoE 专家显存缓存（配合专家留 CPU）：0 = 不传参
    moe_cache = num("moe_cache_mib", 0)
    if moe_cache > 0:
        args += ["--moe-cache-mib", str(moe_cache)]
    # 加载模式；空 = 自动（不传参）；非法值忽略
    lm = str(p.get("load_mode", DEFAULTS["load_mode"]) or "").strip().lower()
    if lm in ("mmap", "mmap+mlock", "none", "mlock", "dio"):
        args += ["--load-mode", lm]
    # 视觉 token 预算：空 = 自动（不传参）；仅接受纯数字
    imin = str(p.get("image_min_tokens", DEFAULTS["image_min_tokens"]) or "").strip()
    if imin.isdigit():
        args += ["--image-min-tokens", imin]
    imax = str(p.get("image_max_tokens", DEFAULTS["image_max_tokens"]) or "").strip()
    if imax.isdigit():
        args += ["--image-max-tokens", imax]
    # 推理控制：off（默认）/ auto / on / --reasoning-effort 档位
    mode = str(p.get("reasoning_mode", DEFAULTS["reasoning_mode"]) or "off").strip().lower()
    if mode == "auto":
        args += ["--reasoning", "auto"]
    elif mode == "on":
        args += ["--reasoning", "on"]
    elif mode in ("minimal", "low", "medium", "high", "xhigh", "max"):
        args += ["--reasoning-effort", mode]
    else:
        args += ["--reasoning", "off", "--reasoning-budget", "0"]
    # KV 缓存量化；空 = 不传参
    kv = str(p.get("kv_quant", DEFAULTS["kv_quant"]) or "").strip().lower()
    if kv:
        args += ["--cache-type-k", kv, "--cache-type-v", kv]
    # mmproj：显式指定时传参，auto 检测在 launch 中处理
    mmproj = p.get("mmproj", "") or ""
    if mmproj:
        args += ["--mmproj", str(mmproj)]
        if p.get("no_mmproj_offload", DEFAULTS["no_mmproj_offload"]):
            args.append("--no-mmproj-offload")
    # MTP 投机解码：模型含内嵌 NextN 层或有 mtp 草稿模型时才启用
    spec = str(p.get("spec_draft_n", DEFAULTS["spec_draft_n"]) or "").strip()
    if spec in ("1", "2", "3", "4", "5"):
        draft = _find_draft_model(model_path)
        if nextn > 0 or draft:
            args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", spec]
            if draft:
                args += ["--model-draft", str(draft)]
    extra = p.get("extra_args", "") or ""
    # argv 列表（可嵌套）；非列表按空格拆分（手改配置）
    if isinstance(extra, (list, tuple)):
        for e in extra:
            if isinstance(e, (list, tuple)):
                args += [str(x).strip() for x in e if str(x).strip()]
            else:
                e = str(e).strip()
                if e:
                    args.append(e)
    elif str(extra).strip():
        args += str(extra).split()
    # 别名 -a：空 = 不传
    alias = str(p.get("alias", "") or "").strip()
    if alias:
        args += ["-a", alias]
    return args


# llama-server 输出尾部缓冲（供启动失败提示引用）
_OUT_TAIL_MAX = 30


def _reader_thread(proc: subprocess.Popen, log_fn,
                   out_tail: Optional[List[str]] = None,
                   tail_lock: Optional[threading.Lock] = None) -> None:
    tail_lock = tail_lock or threading.Lock()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            if not s:
                continue
            if out_tail is not None:
                with tail_lock:
                    out_tail.append(s)
                    del out_tail[:-_OUT_TAIL_MAX]
            log_fn(s)
    except Exception:
        pass
    finally:
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        with _state_lock:
            if _llama_proc is proc:
                _llama_state["running"] = False
                _llama_state["starting"] = False
                _notify_state_change()
        try:
            unregister_subprocess(proc)
        except Exception:
            pass


def _tail_snippet(out_tail: List[str], tail_lock: Optional[threading.Lock] = None) -> str:
    """启动失败提示引用的 llama-server 输出尾部摘要。"""
    with (tail_lock or threading.Lock()):
        tail = out_tail[-3:]
    return "；".join(ln[:150] for ln in tail)


def _terminate_process(proc: subprocess.Popen, wait: float = 5.0) -> None:
    """终止子进程：先温和 terminate，wait 内未退出则强制 kill。"""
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
    """轮询 /health，确认 llama-server 真正就绪；进程退出立即返回 False。"""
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
    """启动 llama-server；model_path 空时自动选模型。log_fn 收生命周期提示，server_log_fn 收原始输出。"""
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
            # 上次启动失败的卡死残留：回收后正常启动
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

        # 统一使用扫描条目的规范路径，避免配置查找/记录因大小写或分隔符 miss
        info = next((m for m in scan_models() if Path(m["path"]) == mp), {})
        if info.get("path") and Path(info["path"]).is_file():
            mp = Path(info["path"])

        # mmproj：前端「多模态」选择框显式指定即加载；未指定时按 mmproj_auto 自动检测
        if not merged.get("mmproj") and merged.get("mmproj_auto", DEFAULTS["mmproj_auto"]):
            auto = _pick_mmproj(mp, scan_mmprojs(mp))
            if auto:
                merged["mmproj"] = auto

        # ngl 满层改写 all / ctx 截断需要层数：优先 scan 缓存，未命中再读 GGUF 头
        layers = info.get("layers", 0) or _model_layers(mp)
        # ctx 不超过模型训练上下文
        ctx_train = safe_int(info.get("ctx"), 0)
        if ctx_train > 0:
            merged["ctx"] = min(safe_int(merged.get("ctx"), DEFAULTS["ctx"]), ctx_train)
        args = _build_args(mp, merged, layers, info.get("nextn", 0))
        cmd = [str(exe)] + args

        # 端口占用预检，避免健康检查白等
        chk_port = safe_int(merged.get("port"), 8080)
        if not 0 < chk_port < 65536:
            return {"ok": False, "error": f"端口 {chk_port} 无效，请填写 1-65535 之间的端口"}
        if _port_in_use(_local_host(str(merged.get("host", DEFAULTS["host"]))), chk_port):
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
                cwd=str(LLAMA_DIR), creationflags=SUBPROCESS_KWARGS.get("creationflags", 0),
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
            _llama_state["starting"] = True   # 进程已拉起，健康检查通过前保持「正在启动」
            _llama_state["launch_failed"] = None
            _llama_state["pid"] = proc.pid
            _llama_state["port"] = chk_port
            _llama_state["model"] = str(mp)
        _notify_state_change()

    log_fn(f"正在加载模型: {mp.name}…")
    out_tail: List[str] = []  # 失败提示引用的输出尾部
    out_tail_lock = threading.Lock()
    threading.Thread(target=_reader_thread,
                     args=(proc, server_log_fn, out_tail, out_tail_lock),
                     daemon=True).start()

    host = merged.get("host", DEFAULTS["host"])
    port = chk_port
    if not _wait_for_health(_local_host(host), port, timeout=_HEALTH_TIMEOUT_SEC, log_fn=log_fn, proc=proc):
        alive = proc.poll() is None
        if alive:
            # 超时且进程存活：回收清状态防残留
            log_fn("健康检查超时，正在停止未就绪的 llama-server…")
            fail_head = (f"服务启动后未在 {int(_HEALTH_TIMEOUT_SEC)} 秒内就绪"
                         "（模型加载可能过慢或显存不足）")
            try:
                _terminate_process(proc)
            except Exception as e:
                if proc.poll() is None:
                    # 强杀后仍存活：保留句柄报启动失败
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
                # 仅当自己仍是当前进程时才清状态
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
            # 启动窗口内退出，兜底补记失败原因
            if _llama_proc is proc:
                _llama_state["running"] = False
                _llama_state["starting"] = False
                _llama_state["launch_failed"] = fail_msg
            else:
                manual_stop = True   # stop() 已接管：用户在启动过程中主动停止
        _notify_state_change()
        if manual_stop:
            return {"ok": False, "cancelled": True, "error": "启动已手动停止"}
        return {"ok": False, "error": fail_msg}
    log_fn("模型加载完成，服务已就绪。")
    with _state_lock:
        _llama_state["starting"] = False   # 健康检查通过 → 「运行中」
    _notify_state_change()
    return {"ok": True, "pid": proc.pid, "port": port, "model": str(mp)}


def _reset_run_state() -> None:
    """清空运行状态与进程句柄（stop 收尾共用）。"""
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
    proc = _llama_proc
    if proc is None or proc.poll() is not None:
        _reset_run_state()
        _notify_state_change()
        return {"ok": True, "message": "没有运行中的服务"}
    try:
        _terminate_process(proc, wait=grace)
    except Exception as e:
        if proc.poll() is None:
            # 强杀后仍存活：保留句柄，可再次停止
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
    """让出显存：其他高显存任务（Hammy Tagger / 语音转写）开始前停止 llama-server。"""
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
