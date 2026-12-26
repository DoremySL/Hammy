"""llama.cpp Release 查询、代理测速与安装/卸载。"""
from __future__ import annotations

import gzip
import json
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .env import make_logger
from .installer import (
    InstallSteps, debug_log, detect_gpu_cached, pick_cuda_version,
    start_cancel_watcher, ver_tuple as _ver_tuple,
)
from .llama_models import get_models_dir
from batch_rename.utils import force_rmtree

# 稳定版构建信息（升级时同步更新）
STABLE_VERSION = "v1.2.0"
STABLE_BUILD_TAG = "b13700"
_STABLE_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{STABLE_BUILD_TAG}/"
_STABLE_BUILDS = [
    {"type": "cuda", "ver": "13.5",
     "precompiled_url": _STABLE_BASE + f"llama-{STABLE_BUILD_TAG}-bin-win-cuda-13.5-x64.zip",
     "precompiled_size": 229815294,
     "cudart_url": _STABLE_BASE + "cudart-llama-bin-win-cuda-13.5-x64.zip",
     "cudart_size": 426314199},
    {"type": "cuda", "ver": "12.4",
     "precompiled_url": _STABLE_BASE + f"llama-{STABLE_BUILD_TAG}-bin-win-cuda-12.4-x64.zip",
     "precompiled_size": 392401784,
     "cudart_url": _STABLE_BASE + "cudart-llama-bin-win-cuda-12.4-x64.zip",
     "cudart_size": 391443627},
    {"type": "vulkan", "ver": "",
     "precompiled_url": _STABLE_BASE + f"llama-{STABLE_BUILD_TAG}-bin-win-vulkan-x64.zip",
     "precompiled_size": 31190404, "cudart_url": "", "cudart_size": 0},
    {"type": "cpu", "ver": "",
     "precompiled_url": _STABLE_BASE + f"llama-{STABLE_BUILD_TAG}-bin-win-cpu-x64.zip",
     "precompiled_size": 27790321, "cudart_url": "", "cudart_size": 0},
]
GITHUB_TAG_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/"
GITHUB_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5"

_AUTO_PROXIES = (
    "https://ghproxy.felicity.land", "https://cfgh.ikgy.top",
    "https://ghgo.de5.net", "https://gh.monlor.com", "https://ghproxy.monkeyray.net",
)
_PROXY_PROBE_BYTES = 8 << 20
_PROXY_PROBE_WINDOW = 3.0
_PROXY_PROBE_GRACE = 0.5
_PROXY_PROBE_TIMEOUT = 5.0

_PRE_RES = [
    ("cuda", re.compile(r"llama-.*-bin-win-cuda-(\d+\.\d+)-x64\.zip$")),
    ("vulkan", re.compile(r"llama-.*-bin-win-vulkan-x64\.zip$")),
    ("cpu", re.compile(r"llama-.*-bin-win-cpu-x64\.zip$")),
]
_CUDART_RE = re.compile(r"cudart-llama-bin-win-cuda-(\d+\.\d+)-x64\.zip$")

_FETCH_RETRIES = 3
_FETCH_BASE_DELAY = 1.0
_CACHE_TTL = 10 * 60

_cache_lock = threading.Condition()
_release_fetching = False
_cached_release: Optional[Dict[str, Any]] = None
_cached_release_at = 0.0
_cache_gen = 0

_stderr_log = make_logger("llama")


class InstallCancelled(Exception):
    """安装被用户取消。"""


def _fetch_json(url: str, timeout: float = 20.0,
                cancel_event: Optional[threading.Event] = None,
                retries: int = _FETCH_RETRIES) -> Any:
    """抓取并解析 JSON；网络抖动时退避重试。"""
    for attempt in range(1, retries + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise InstallCancelled()
        try:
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
    p = (proxy or "").strip().rstrip("/")
    if p and not re.match(r"^https?://", p):
        p = "https://" + p
    return p


def _proxy_url(proxy: str, url: str) -> str:
    p = _norm_proxy(proxy)
    if not p or not url.startswith("http"):
        return url
    return f"{p}/{url}"


def _source_name(src: str) -> str:
    return src or "GitHub 直连"


def _rank_sources(target_url: str, stop_event: Optional[threading.Event] = None,
                  dbg: Optional[Callable[[str], None]] = None) -> List[str]:
    """并发测速直连与内置加速源，返回可用源（快→慢）。"""
    sources = ["", *_AUTO_PROXIES]
    if stop_event is not None and stop_event.is_set():
        raise InstallCancelled()
    state = {p: {"n": 0, "done_at": None, "err": ""} for p in sources}
    lock = threading.Lock()
    abort = threading.Event()

    def _set(proxy: str, **kw: Any) -> None:
        with lock:
            state[proxy].update(kw)

    def _worker(proxy: str) -> None:
        head = bytearray()
        n = 0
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
                                name="llama-source-probe") for p in sources]
    for t in threads:
        t.start()
    deadline = start + _PROXY_PROBE_WINDOW
    grace_applied = False
    cancelled = False
    while time.monotonic() < deadline:
        if stop_event is not None and stop_event.is_set():
            cancelled = True
            break
        with lock:
            if all(st["done_at"] is not None or st["err"] for st in state.values()):
                break
            if not grace_applied and any(st["done_at"] is not None for st in state.values()):
                deadline = min(deadline, time.monotonic() + _PROXY_PROBE_GRACE)
                grace_applied = True
        time.sleep(0.05)
    abort.set()
    end = time.monotonic()
    if cancelled:
        raise InstallCancelled()
    with lock:
        snap = {p: dict(st) for p, st in state.items()}
    ok = [(p, st) for p, st in snap.items() if not st["err"] and st["n"] > 0]

    def _speed(st: Dict[str, Any]) -> float:
        elapsed = (st["done_at"] if st["done_at"] is not None else end) - start
        return st["n"] / max(elapsed, 1e-6)

    ok.sort(key=lambda item: -_speed(item[1]))
    ranked = [p for p, _ in ok]
    if dbg is not None:
        parts = [f"{_source_name(p)} {_speed(st) / (1 << 20):.2f}MB/s" for p, st in ok]
        ranked_set = set(ranked)
        parts += [f"{_source_name(p)} 失败({st['err'] or '超时'})"
                  for p, st in snap.items() if p not in ranked_set]
        if parts:
            dbg("下载源测速: " + ", ".join(parts))
    return ranked


def _build_key(b: Dict[str, Any]) -> str:
    if b.get("type") == "cuda":
        return f"cuda-{b.get('ver', '')}"
    return b.get("type", "unknown")


def _parse_build_sel(sel: str, builds: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not sel or sel == "manual":
        return None
    return next((b for b in builds if _build_key(b) == sel), None)


def _stable_builds() -> List[Dict[str, Any]]:
    return [{**b, "key": _build_key(b)} for b in _STABLE_BUILDS]


def _make_channel(cid: str, name: str, tag: str, builds: List[Dict[str, Any]],
                  gpu: Dict[str, Any]) -> Dict[str, Any]:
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
        size = int(a.get("size") or 0)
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
            _cached_release_at = time.time()
            _cache_gen += 1
        return result
    finally:
        with _cache_lock:
            _release_fetching = False
            _cache_lock.notify_all()


def _log_network_fallback(log_fn, llama_dir: Path, build_tag: str = "") -> None:
    hint = f"{build_tag} 预编译包" if build_tag else "Windows 预编译包"
    log_fn("网络原因导致失败时，请稍后再试；也可手动下载解压安装：")
    log_fn(f"打开 https://github.com/ggml-org/llama.cpp/releases 下载对应 zip"
           f"（{hint}，内含 llama-server.exe）")
    log_fn(f"解压后放入 {llama_dir} 文件夹，重新打开设置刷新状态即可。")


def _clean_invalid_zip(path: Path) -> None:
    """删除非 zip 魔数的半成品文件。"""
    if not path.is_file():
        return
    try:
        with open(path, "rb") as fh:
            head = fh.read(4)
    except OSError:
        return
    if head != b"PK\x03\x04":
        path.unlink(missing_ok=True)


def _normalize_layout(target: Path, exe_name: str) -> bool:
    """确保 llama-server.exe 位于 target 根目录；若被包了一层子目录则上提。"""
    if (target / exe_name).is_file():
        return True
    nested = next((p.parent for p in target.rglob(exe_name)), None)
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
        cur = nested
        while cur != target and cur != cur.parent:
            try:
                cur.rmdir()
            except OSError:
                break
            cur = cur.parent
    return (target / exe_name).is_file()


def install(build_sel: str, log_fn=None, proxy: str = "",
            stop_event: Optional[threading.Event] = None,
            channel: str = "stable") -> Dict[str, Any]:
    """安装 llama.cpp：支持 manual / cuda-<ver> / vulkan / cpu；channel ∈ stable/pre。"""
    from . import llama_cpp
    llama_dir = llama_cpp.LLAMA_DIR
    exe_name = llama_cpp.EXE_NAME
    log_fn = log_fn or _stderr_log
    proxy = _norm_proxy(proxy)

    def _check_cancel() -> None:
        if stop_event is not None and stop_event.is_set():
            raise InstallCancelled()

    def _auto_enable() -> None:
        from .config_store import update_llama_config
        update_llama_config(lambda c: c.update(enabled=True, integrate=True))

    if not build_sel:
        return {"ok": False, "error": "未指定构建（manual / cuda-<ver> / vulkan / cpu）"}

    if build_sel == "manual":
        llama_dir.mkdir(parents=True, exist_ok=True)
        (llama_dir / ".version").unlink(missing_ok=True)
        models_dir = get_models_dir()
        models_dir.mkdir(parents=True, exist_ok=True)
        log_fn("已创建 llama.cpp 文件夹（手动安装模式）。")
        log_fn(f"请将对应的编译版本解压进：{llama_dir}（需包含 llama-server.exe 及其依赖文件）")
        log_fn(f"模型文件 (.gguf) 请放入：{models_dir}")
        _auto_enable()
        return {
            "ok": True,
            "manual": True,
            "message": "已创建 llama.cpp 文件夹（手动安装）。请将对应的编译版本解压放入该目录、把 .gguf 模型放入模型文件夹后刷新状态即可。",
            "dir": str(llama_dir),
            "models_dir": str(models_dir),
        }

    pid = llama_cpp.running_pid()
    if pid is not None:
        return {"ok": False, "error": f"llama-server 正在运行（PID {pid}），请先停止服务再安装/更新"}
    if channel not in ("stable", "pre"):
        return {"ok": False, "error": f"未找到版本渠道: {channel}"}

    steps = InstallSteps(2, weights=[90, 10])
    dl_step, extract_step = 1, 2
    if channel == "stable":
        ch = {"tag": f"{STABLE_VERSION} · {STABLE_BUILD_TAG}",
              "version": STABLE_BUILD_TAG,
              "builds": _stable_builds()}
    else:
        try:
            _check_cancel()
            release = get_latest_release_assets(stop_event=stop_event)
        except InstallCancelled:
            return {"ok": False, "cancelled": True, "error": "安装已取消"}
        except Exception as e:
            _log_network_fallback(log_fn, llama_dir)
            return {"ok": False, "error": f"获取 release 失败: {e}"}
        ch = release["channels"][0]
    build_ver = str(ch.get("version") or ch.get("tag") or "").strip()
    build = _parse_build_sel(build_sel, ch["builds"])
    if build is None:
        return {"ok": False, "error": f"未找到构建: {build_sel}"}
    try:
        _check_cancel()
    except InstallCancelled:
        return {"ok": False, "cancelled": True, "error": "安装已取消"}
    llama_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = llama_dir.parent / ".llama_staging"
    if staging_dir.exists():
        force_rmtree(staging_dir)
    dl_dir = staging_dir / "_dl"
    out_dir = staging_dir / "out"
    key = build["key"]
    pre_zip = dl_dir / f"_pre_{key}.zip"
    cu_zip = dl_dir / f"_cudart_{key}.zip"
    try:
        dl_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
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
        from . import models_downloader
        disk_err = models_downloader._disk_error(str(staging_dir), total_bytes * 3)
        if disk_err:
            return {"ok": False, "error": disk_err}
        dl_lock = threading.Lock()
        dl_state = {"done_base": 0, "total": total_bytes, "log_pct": -1}

        def _dl_progress(ev: Dict[str, Any]):
            if ev.get("type") != "progress" or not ev.get("total") or ev.get("pct") is None:
                return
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
        dbg = debug_log()

        def _download_log(msg: str) -> None:
            (dbg if ("失败" in msg or "重试" in msg) else log_fn)(msg)

        r: Dict[str, Any] = {}
        pending = items

        def _try_source(src: str) -> bool:
            nonlocal r, pending
            for e in pending:
                _clean_invalid_zip(dl_dir / e["filename"])
            r = models_downloader.download_urls(
                [{**e, "url": _proxy_url(src, e["url"])} for e in pending],
                str(dl_dir), log_fn=_download_log, progress_cb=_dl_progress,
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

        ranked_sources: Optional[List[str]] = None

        def _run_sources() -> bool:
            nonlocal r, ranked_sources
            if proxy:
                _try_source(proxy)
                return bool(r.get("ok"))
            if not pending:
                return False
            if ranked_sources is None:
                log_fn("正在测速选择下载源…")
                ranked_sources = _rank_sources(pending[0]["url"], stop_event, dbg)
            if not ranked_sources:
                dbg("下载源测速均失败")
                r = {"ok": False, "error": "所有下载源测速均失败"}
                return False
            dbg(f"选用最快下载源：{_source_name(ranked_sources[0])}")
            for i, src in enumerate(ranked_sources):
                if _try_source(src):
                    return True
                if not pending:
                    return False
                if i + 1 < len(ranked_sources):
                    dbg(f"{_source_name(src)} 下载失败，改用 {_source_name(ranked_sources[i + 1])}…")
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
                            p = dl_dir / e["filename"]
                            p.unlink(missing_ok=True)
                            models_downloader._delete_chunk_temp(str(p))
                        for e in pending:
                            e["url"], e["size"] = fallback[e["label"]]
                        with dl_lock:
                            dl_state["total"] = dl_state["done_base"] + sum(e["size"] for e in pending)
                            dl_state["log_pct"] = -1
                        ranked_sources = None
                        _run_sources()
        if not r.get("ok"):
            errs = "；".join(dict.fromkeys(str(f["error"]) for f in r.get("failed") or []))
            _log_network_fallback(log_fn, llama_dir, tag)
            if proxy:
                log_fn(f"提示：当前加速代理站 {proxy} 可能已失效或暂时不稳定。")
                log_fn("可用浏览器/搜索引擎搜索「GitHub 加速代理」查找最新可用地址，")
                log_fn("回到安装弹窗的「加速代理地址」中换一个再试；也可改用「自动选择下载源」或「手动安装」。")
            else:
                log_fn("GitHub 直连与内置加速源均下载失败：请稍后再试，或在安装弹窗手动填写加速代理地址。")
            return {"ok": False, "error": f"下载失败: {errs or r.get('error') or '未知错误'}"}

        _check_cancel()
        steps.push(extract_step)
        with zipfile.ZipFile(pre_zip) as z:
            z.extractall(out_dir)
        if build.get("cudart_url"):
            _check_cancel()
            with zipfile.ZipFile(cu_zip) as z:
                z.extractall(out_dir)
        else:
            log_fn("该版本无独立 cudart 包，跳过")

        if not _normalize_layout(out_dir, exe_name):
            return {"ok": False, "error": "解压后未找到 llama-server.exe，目录结构可能异常"}
        if build_ver:
            (out_dir / ".version").write_text(build_ver, encoding="utf-8")
        backup_dir = llama_dir.parent / ".llama_old"
        if backup_dir.exists():
            force_rmtree(backup_dir)
        had_old = llama_dir.exists()
        if had_old:
            llama_dir.rename(backup_dir)
        try:
            out_dir.rename(llama_dir)
        except Exception:
            if had_old and backup_dir.exists():
                backup_dir.rename(llama_dir)
            raise
        if had_old and backup_dir.exists():
            try:
                force_rmtree(backup_dir)
            except Exception:
                pass
        models_dir = get_models_dir()
        models_dir.mkdir(parents=True, exist_ok=True)
        log_fn(f"[完成] 安装完成：llama.cpp（{tag}）已就绪，请进入本地推理页面下载模型或将模型放入 {models_dir}")
        _auto_enable()
        return {"ok": True,
                "message": f"llama.cpp（{tag}）安装完成",
                "dir": str(llama_dir),
                "models_dir": str(models_dir)}
    except InstallCancelled:
        log_fn("安装已取消。")
        return {"ok": False, "cancelled": True, "error": "安装已取消"}
    except Exception as e:
        return {"ok": False, "error": f"安装失败: {e}"}
    finally:
        if staging_dir.exists():
            force_rmtree(staging_dir)


def remove(log_fn=None) -> Dict[str, Any]:
    """卸载：先停止运行中的服务，再删除 llama.cpp 目录。"""
    from . import llama_cpp
    llama_dir = llama_cpp.LLAMA_DIR
    log_fn = log_fn or _stderr_log
    try:
        llama_cpp.stop(log_fn=log_fn)
    except Exception as e:
        log_fn(f"停止服务时出错，继续删除: {e}")

    if llama_dir.is_dir():
        last_err: Optional[Exception] = None
        for _ in range(3):
            try:
                force_rmtree(llama_dir)
                last_err = None
                break
            except Exception as e:
                last_err = e
                time.sleep(0.5)
        if last_err is not None:
            leftover = [str(p) for p in llama_dir.rglob("*") if p.is_file()]
            detail = f"（{len(leftover)} 个文件可能被占用: {leftover[0]}{'…' if len(leftover) > 1 else ''}）" if leftover else ""
            return {"ok": False, "error": f"删除失败: {last_err}{detail}"}
    log_fn("已卸载 llama.cpp。")
    try:
        from .config_store import update_llama_config
        update_llama_config(lambda c: c.update(enabled=False, integrate=False))
    except Exception as e:
        log_fn(f"关闭 llama 开关时出错: {e}")
    return {"ok": True, "message": "已卸载 llama.cpp"}
