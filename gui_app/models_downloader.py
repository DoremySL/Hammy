"""模型搜索与下载：HF-Mirror / ModelScope 双源 + 通用直连下载。"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from batch_rename.utils import fmt_size
from .installer import start_cancel_watcher

# ── 全局配置 ──
HF_ENDPOINT = "https://hf-mirror.com"
MS_ENDPOINT = "https://modelscope.cn"
DEFAULT_TIMEOUT = 30          # 网络/单请求超时(秒)
FAIL_FAST_CONNECT_TIMEOUT = 10  # 换源模式的建连超时(秒)
DEFAULT_RETRIES = 3
DOWNLOAD_CHUNK = 1024 * 256
# 慢速连接看门狗：窗口内均速低于阈值则断开重连（末次尝试放行）
MIN_SPEED = 64 * 1024                  # 字节/秒
SPEED_WINDOW = 10                      # 秒
PROGRESS_INTERVAL = 0.2                # 进度上报间隔(秒)
SPEED_AVG_WINDOW = 2.5                 # 滑动均速窗口(秒)
REL_SPEED_RATIO = 0.15                 # 相对均速下限比例
REL_SPEED_CAP = 512 * 1024             # 相对看门狗绝对封顶(字节/秒)
USER_AGENT = "video-rename-gui"

# 单文件分片下载（多连接并行，仅大文件启用）
CHUNK_MIN_SIZE = 200 * 1024 * 1024
CHUNK_WORKERS = 6
CHUNK_SEG_SIZE = 16 * 1024 * 1024
CHUNK_MAX_SEGS = 512
CHUNK_MIN_SPLIT = 4 * 1024 * 1024
CHUNK_TIMEOUT = 30
_META_FLUSH_INTERVAL = 2.0
_CONTENT_RANGE_RE = re.compile(r"^\s*bytes\s+(\d+)-(\d+)/(\d+|\*)\s*$", re.IGNORECASE)


class HttpError(Exception):
    """HTTP 请求/解析失败（重试后仍失败）。"""


class _NonRetriableError(HttpError):
    """不可重试 HTTP/校验错误，直接失败不降级单流。"""


class DownloadCancelled(Exception):
    """下载被用户取消。"""


class ChunkedFallback(Exception):
    """分片下载不可用（服务端忽略 Range），回退单流。"""


class _SegmentIncomplete(Exception):
    """连接未正常完成段下载（提前关闭/速度过低），触发重试。"""


# ── 并发保护：同一时刻只允许一个下载任务 ──
_dl_lock = threading.Lock()
_dl_cancel = threading.Event()
_dl_active = False
_tree_cache: Dict[str, List[Dict[str, Any]]] = {}  # 仓库文件树会话内缓存


def get_cancel_event() -> threading.Event:
    return _dl_cancel


def begin_download() -> bool:
    """尝试占坑：True = 成功开始下载；False = 已有任务进行中。"""
    global _dl_active
    with _dl_lock:
        if _dl_active:
            return False
        _dl_active = True
        _dl_cancel.clear()
        return True


def end_download() -> None:
    global _dl_active
    with _dl_lock:
        _dl_active = False


def set_cancel() -> None:
    _dl_cancel.set()


# ── 工具函数 ──
def split_repo_id(repo_id: str) -> Tuple[str, str]:
    """仓库 ID -> (author, repo_name)。"""
    if "/" in repo_id:
        author, _, name = repo_id.partition("/")
        return author, name
    return "", repo_id


def _safe_relpath(path: str) -> bool:
    """路径成分检查：拒绝空段 / . / .. / 盘符 / 反斜杠，防止越出目标目录。"""
    return all(p and p not in (".", "..") and ":" not in p and "\\" not in p
               for p in path.split("/"))


def _backoff(cancel_event: Optional[threading.Event], seconds: float) -> None:
    """退避等待，期间响应取消。"""
    if cancel_event is not None:
        if cancel_event.wait(seconds):
            raise DownloadCancelled()
    else:
        time.sleep(seconds)


# ── HTTP 请求层 ──
def _headers(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    h = {"User-Agent": USER_AGENT}
    if extra:
        h.update(extra)
    return h


def _is_retriable_status(code: int) -> bool:
    return not (400 <= code < 500 and code not in (408, 429))


def _retriable(e: Exception) -> bool:
    """仅 4xx（除 408/429）不重试，其余一律重试。"""
    if isinstance(e, _NonRetriableError):
        return False
    if isinstance(e, urllib.error.HTTPError):
        return _is_retriable_status(e.code)
    if isinstance(e, httpx.HTTPStatusError):
        return _is_retriable_status(e.response.status_code)
    return True


def _retry_request(req: urllib.request.Request,
                   timeout: int,
                   cancel_event: Optional[threading.Event],
                   out_headers: Optional[Dict[str, str]] = None):
    """带重试退避的 urlopen，返回响应对象（调用方负责 with 关闭）。"""
    last_err = None
    for attempt in range(1, DEFAULT_RETRIES + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelled()
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
            if out_headers is not None:
                out_headers.update(dict(resp.headers))
            return resp
        except Exception as e:  # noqa
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelled()
            if not _retriable(e):
                raise HttpError(f"请求失败: {req.full_url}\n原因: {e}")
            last_err = e
            if attempt < DEFAULT_RETRIES:
                _backoff(cancel_event, 1.0 * attempt)
    raise HttpError(f"请求失败({DEFAULT_RETRIES}次尝试后): {req.full_url}\n原因: {last_err}")


def get_json(url: str, params: Optional[Dict[str, Any]] = None,
             timeout: int = DEFAULT_TIMEOUT,
             cancel_event: Optional[threading.Event] = None,
             out_headers: Optional[Dict[str, str]] = None) -> Any:
    """GET 请求并解析 JSON。"""
    if params:
        url = f"{url}?{urllib.parse.urlencode(params, doseq=True)}"
    req = urllib.request.Request(url, headers=_headers())
    with _retry_request(req, timeout, cancel_event, out_headers) as r:
        return json.loads(r.read().decode("utf-8"))


def put_json(url: str, body: Dict[str, Any],
             timeout: int = DEFAULT_TIMEOUT,
             cancel_event: Optional[threading.Event] = None) -> Any:
    """PUT 请求（JSON body）并解析 JSON。"""
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="PUT",
                                 headers=_headers({"Content-Type": "application/json"}))
    with _retry_request(req, timeout, cancel_event) as r:
        return json.loads(r.read().decode("utf-8"))


# ── 源适配层 ──
class HFSource:
    """hf-mirror.com（HuggingFace API 兼容）。"""
    id = "hf"
    endpoint = HF_ENDPOINT
    default_revision = "main"

    def search(self, keyword: str, sort: str = "trendingScore", limit: int = 20,
               cursor: str = "") -> Tuple[List[Dict[str, Any]], Optional[str]]:
        params = {
            "search": keyword,
            "sort": sort,
            "direction": -1,
            "limit": limit,
            # 接口仅在 sort=lastModified 时返回 lastModified，需显式展开
            "expand[]": ["lastModified", "downloads", "likes", "pipeline_tag", "gated"],
        }
        if cursor:
            params["cursor"] = cursor
        headers: Dict[str, str] = {}
        data = get_json(f"{self.endpoint}/api/models", params=params, out_headers=headers)
        if not isinstance(data, list):
            raise HttpError("搜索结果格式异常, 非数组")
        return data, self._next_cursor(headers)

    @staticmethod
    def _next_cursor(headers: Dict[str, str]) -> Optional[str]:
        """从 Link 响应头解析 rel="next" 翻页游标。"""
        m = re.search(r'<([^>]+)>;\s*rel="next"', headers.get("Link", ""))
        if not m:
            return None
        q = urllib.parse.parse_qs(urllib.parse.urlparse(m.group(1)).query)
        return q.get("cursor", [None])[0]

    def list_files(self, repo_id: str, revision: str,
                   cancel_event: Optional[threading.Event]) -> List[Dict[str, Any]]:
        """递归获取仓库全部文件，归一化为 [{path, size, type}]。"""
        url = (f"{self.endpoint}/api/models/{urllib.parse.quote(repo_id)}"
               f"/tree/{urllib.parse.quote(revision)}")
        data = get_json(url, params={"recursive": "true"}, cancel_event=cancel_event)
        if not isinstance(data, list):
            raise HttpError("文件列表格式异常")
        return [{"path": f.get("path") or "",
                 "size": int((f.get("lfs") or {}).get("size") or f.get("size") or 0),
                 "type": f.get("type") or "file"}
                for f in data if f.get("path")]

    def file_url(self, repo_id: str, filename: str, revision: str) -> str:
        """文件下载地址。实际文件经 302 跳转到 LFS 存储 / 直链。"""
        fname = urllib.parse.quote(filename.lstrip("/"), safe="/")
        return (f"{self.endpoint}/{urllib.parse.quote(repo_id)}/resolve/"
                f"{urllib.parse.quote(revision)}/{fname}")

    def repo_page_url(self, repo_id: str) -> str:
        return f"{self.endpoint}/{urllib.parse.quote(repo_id)}"


class MSSource:
    """modelscope.cn 魔搭（国内源，LFS 经阿里 CDN，支持 Range）。"""
    id = "ms"
    endpoint = MS_ENDPOINT
    default_revision = "master"
    _SORT_MAP = {"trendingScore": "Default", "downloads": "DownloadsCount",
                 "likes": "StarsCount"}

    def search(self, keyword: str, sort: str = "trendingScore", limit: int = 20,
               cursor: str = "") -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """搜索模型（PUT dolphin 接口）；无游标翻页，cursor 约定为页码字符串。"""
        page = int(cursor) if str(cursor).strip().isdigit() else 1
        body = {
            "PageSize": limit,
            "PageNumber": page,
            "Name": keyword or "",
            "SortBy": self._SORT_MAP.get(sort, "Default"),
            "Target": "",
            "SingleCriterion": [],
        }
        data = put_json(f"{self.endpoint}/api/v1/dolphin/models", body)
        if not isinstance(data, dict) or data.get("Code") != 200:
            msg = data.get("Message") if isinstance(data, dict) else str(data)
            raise HttpError(f"搜索失败: {msg or '响应格式异常'}")
        model = (data.get("Data") or {}).get("Model") or {}
        total = int(model.get("TotalCount") or 0)
        entries = []
        for it in model.get("Models") or []:
            org = (it.get("Path") or "").strip()
            name = (it.get("Name") or "").strip()
            if not org or not name:
                continue
            entries.append({
                "id": f"{org}/{name}",
                "downloads": int(it.get("Downloads") or 0),
                "likes": int(it.get("Stars") or 0),
                "lastModified": _ms_ts_to_iso(it.get("LastUpdatedTime")),
            })
        has_next = page * limit < total
        return entries, (str(page + 1) if has_next else None)

    def list_files(self, repo_id: str, revision: str,
                   cancel_event: Optional[threading.Event]) -> List[Dict[str, Any]]:
        url = (f"{self.endpoint}/api/v1/models/{urllib.parse.quote(repo_id)}/repo/files")
        data = get_json(url, params={"Revision": revision, "Recursive": "true"},
                        cancel_event=cancel_event)
        if not isinstance(data, dict) or data.get("Code") != 200:
            raise HttpError("文件列表格式异常")
        files = (data.get("Data") or {}).get("Files") or []
        return [{"path": f.get("Path") or "",
                 "size": int(f.get("Size") or 0),
                 "type": "directory" if f.get("Type") == "tree" else "file"}
                for f in files if f.get("Path")]

    def file_url(self, repo_id: str, filename: str, revision: str) -> str:
        fname = urllib.parse.quote(filename.lstrip("/"), safe="/")
        return (f"{self.endpoint}/models/{urllib.parse.quote(repo_id)}/resolve/"
                f"{urllib.parse.quote(revision)}/{fname}")

    def repo_page_url(self, repo_id: str) -> str:
        return f"{self.endpoint}/models/{urllib.parse.quote(repo_id)}"


def _ms_ts_to_iso(ts: Any) -> Optional[str]:
    """魔搭 Unix 秒 -> ISO 字符串（与 HF lastModified 同构）。"""
    try:
        t = int(ts)
    except (TypeError, ValueError):
        return None
    if t <= 0:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(t))


_SOURCES = {"hf": HFSource(), "ms": MSSource()}


def get_source(source: str):
    s = _SOURCES.get((source or "").strip().lower())
    if s is None:
        raise HttpError(f"未知模型源: {source or '(空)'}")
    return s


def api_search_models(source: str, keyword: str = "", sort: str = "trendingScore",
                      limit: int = 20, cursor: str = "") -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """搜索模型仓库。返回 (结果列表, 下一页游标)，游标语义随源（hf token / ms 页码）。"""
    return get_source(source).search(keyword, sort=sort, limit=limit, cursor=cursor)


def api_list_files(source: str, repo_id: str, revision: str = "",
                   cancel_event: Optional[threading.Event] = None) -> List[Dict[str, Any]]:
    """递归获取仓库全部文件（归一化 [{path, size, type}]，会话内缓存）。"""
    s = get_source(source)
    rev = revision or s.default_revision
    key = f"{s.id}:{repo_id}@{rev}"
    cached = _tree_cache.get(key)
    if cached is not None:
        return cached
    files = s.list_files(repo_id, rev, cancel_event)
    _tree_cache[key] = files
    return files


def is_safe_relpath(rel: str) -> bool:
    return _safe_relpath(rel)


def repo_page_url(source: str, repo_id: str) -> str:
    return get_source(source).repo_page_url(repo_id)


# ── 文件分类 ──
def classify_files(files: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """按文件名分类 mmproj / gguf / other（mmproj 判定与 scan_mmprojs 一致）。"""
    out: Dict[str, List[Dict[str, Any]]] = {"gguf": [], "mmproj": [], "other": []}
    for f in files:
        if f.get("type") == "directory":
            continue
        name = f.get("path") or ""
        if not name:
            continue
        entry = {"name": name, "size": int(f.get("size") or 0)}
        if "mmproj" in Path(name).name.lower():
            out["mmproj"].append(entry)
        elif name.lower().endswith(".gguf"):
            out["gguf"].append(entry)
        else:
            out["other"].append(entry)
    for v in out.values():
        v.sort(key=lambda e: e["name"])
    return out


# ── 下载层 ──
def _delete_quiet(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _chunk_temp_paths(dest_path: str) -> Tuple[str, str]:
    tmp_path = f"{dest_path}.downloading"
    return tmp_path, f"{tmp_path}.meta"


def _delete_chunk_temp(dest_path: str) -> None:
    tmp_path, meta_path = _chunk_temp_paths(dest_path)
    _delete_quiet(tmp_path)
    _delete_quiet(meta_path)
    _delete_quiet(f"{meta_path}.tmp")


def _open_with_cancel(req: urllib.request.Request, timeout: int,
                      cancel_event: Optional[threading.Event],
                      stop_event: Optional[threading.Event] = None,
                      connect_timeout: int = 0):
    """后台线程 urlopen，连接期间可响应取消；返回响应（stop_event 置位时为 None），失败抛原始异常。

    connect_timeout 给定时整个建连阶段（含跳转与响应头）限时，超时抛 TimeoutError。"""
    box: dict = {}
    waiting = True
    lock = threading.Lock()

    def _do():
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except Exception as e:  # noqa
            box["err"] = e
            return
        with lock:
            if waiting:
                box["resp"] = resp
                return
        resp.close()  # 调用方已放弃

    def abandon() -> bool:
        """不再等待；返回响应是否已经到手。"""
        nonlocal waiting
        with lock:
            waiting = False
            return "resp" in box

    t = threading.Thread(target=_do, daemon=True)
    t.start()
    deadline = time.monotonic() + connect_timeout if connect_timeout else None
    while t.is_alive():
        if cancel_event is not None and cancel_event.is_set():
            abandon()
            raise DownloadCancelled()
        if stop_event is not None and stop_event.is_set():
            abandon()
            return None
        if deadline and time.monotonic() >= deadline and not abandon():
            raise TimeoutError(f"建连超时（{connect_timeout}s）")
        t.join(timeout=0.2)
    if "err" in box:
        raise box["err"]
    return box["resp"]


def _download_once(url: str, dest_path: str, filename: str,
                   log_fn: Callable[[str], None],
                   progress_cb: Optional[Callable[[Dict[str, Any]], None]],
                   cancel_event: Optional[threading.Event],
                   expected_size: int, timeout: int,
                   slow_kick: bool = True, connect_timeout: int = 0) -> None:
    """单次下载尝试：Range 续传(206)/从头(200)/已完整(416)，慢速断开重连，完成后校验大小。"""
    resumed = os.path.getsize(dest_path) if os.path.exists(dest_path) else 0
    headers = _headers()
    if resumed > 0:
        headers["Range"] = f"bytes={resumed}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = _open_with_cancel(req, timeout, cancel_event, connect_timeout=connect_timeout)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # Range 超出：本地已 >= 服务器大小
            if not expected_size or resumed == expected_size:
                log_fn(f"  已是完整文件，跳过: {filename}（{fmt_size(resumed)}）")
                return
            _delete_quiet(dest_path)
            raise HttpError(f"本地文件大小异常: {filename}")
        raise
    with resp:
        status = resp.status
        if status == 206:
            total = resumed + int(resp.headers.get("Content-Length", "0") or 0)
            mode = "ab"
        else:  # 200 或服务器忽略 Range
            resumed = 0
            total = int(resp.headers.get("Content-Length", "0") or 0)
            mode = "wb"
        if not total:
            total = expected_size  # 响应头缺失时用文件树大小兜底
        log_fn(f"  {'继续' if mode == 'ab' else '开始'}下载: {filename}"
               f"（共 {fmt_size(total) if total else '?'}）")
        downloaded = resumed
        last_emit = 0.0
        last_report = 0
        stop_watch = None
        if cancel_event is not None:
            stop_watch = start_cancel_watcher(cancel_event, resp.close)
        try:
            with open(dest_path, mode) as fp:
                speed_t0: Optional[float] = None  # 首块数据到达后才开始计时
                speed_n0 = downloaded
                while True:
                    chunk = resp.read(DOWNLOAD_CHUNK)
                    if not chunk:
                        if downloaded < total:
                            raise _SegmentIncomplete("连接提前关闭")
                        break
                    fp.write(chunk)
                    downloaded += len(chunk)
                    if cancel_event and cancel_event.is_set():
                        raise DownloadCancelled()
                    now = time.monotonic()
                    if speed_t0 is None:
                        speed_t0 = now
                    elif now - speed_t0 >= SPEED_WINDOW:
                        speed = (downloaded - speed_n0) / (now - speed_t0)
                        if (speed < MIN_SPEED and slow_kick
                                and (not total or downloaded < total)):
                            raise _SegmentIncomplete(f"速度过低 {fmt_size(int(speed))}/s")
                        speed_t0 = now
                        speed_n0 = downloaded
                    if progress_cb:
                        if total:
                            if downloaded >= total or now - last_emit >= PROGRESS_INTERVAL:
                                last_emit = now
                                progress_cb({"type": "progress", "file": filename,
                                             "done": downloaded, "total": total,
                                             "pct": downloaded / total})
                        elif downloaded - last_report >= 2 * 1024 * 1024:
                            last_report = downloaded
                            progress_cb({"type": "progress", "file": filename,
                                         "done": downloaded, "total": None, "pct": None})
        finally:
            if stop_watch is not None:
                stop_watch()
    final = os.path.getsize(dest_path) if os.path.exists(dest_path) else 0
    expect = expected_size or total
    if expect and final != expect:
        _delete_quiet(dest_path)
        raise HttpError(f"校验失败: {filename}（本地 {final}，预期 {expect}）")
    if progress_cb:
        progress_cb({"type": "file_done", "file": filename, "size": final})
    log_fn(f"  下载完成: {filename}（{fmt_size(final)}）")


def _download_file(url: str, dest_path: str, filename: str, log_fn: Callable[[str], None],
                   progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
                   cancel_event: Optional[threading.Event] = None,
                   expected_size: int = 0,
                   timeout: int = DEFAULT_TIMEOUT,
                   fail_fast: bool = False) -> None:
    """下载单个文件：已完整跳过，不完整续传，失败/慢速重试（保留断点），取消清理半成品。

    fail_fast：只试一次且低速即失败，交给调用方换源重试；建连超时另用 FAIL_FAST_CONNECT_TIMEOUT。"""
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    _delete_chunk_temp(dest_path)
    if cancel_event and cancel_event.is_set():
        raise DownloadCancelled()
    exist_size = os.path.getsize(dest_path) if os.path.exists(dest_path) else 0
    if expected_size and exist_size == expected_size:
        log_fn(f"  已是完整文件，跳过: {filename}（{fmt_size(exist_size)}）")
        if progress_cb:
            progress_cb({"type": "file_skip", "file": filename, "size": exist_size})
        return
    if expected_size and exist_size > expected_size:
        _delete_quiet(dest_path)
        log_fn(f"  本地文件大小异常，重新下载: {filename}")

    attempts = 1 if fail_fast else DEFAULT_RETRIES
    last_err = None
    for attempt in range(1, attempts + 1):
        if cancel_event and cancel_event.is_set():
            raise DownloadCancelled()
        try:
            _download_once(url, dest_path, filename, log_fn, progress_cb,
                           cancel_event, expected_size, timeout,
                           slow_kick=fail_fast or attempt < DEFAULT_RETRIES,
                           connect_timeout=FAIL_FAST_CONNECT_TIMEOUT if fail_fast else 0)
            return
        except DownloadCancelled:
            _delete_quiet(dest_path)
            raise
        except Exception as e:  # noqa
            if cancel_event and cancel_event.is_set():
                _delete_quiet(dest_path)
                raise DownloadCancelled()
            if not _retriable(e):
                raise HttpError(f"下载失败: {filename}\n原因: {e}")
            last_err = e
        if attempt < attempts:
            log_fn(f"  下载中断（{last_err}），{attempt}s 后重试"
                   f"（{attempt}/{attempts - 1}）…")
            _backoff(cancel_event, attempt)
    raise HttpError(f"下载失败({attempts}次尝试后): {filename}\n原因: {last_err}")


def _parse_content_range(header: str) -> Optional[Tuple[int, int, Optional[int]]]:
    m = _CONTENT_RANGE_RE.match(header or "")
    if not m:
        return None
    start, end = int(m.group(1)), int(m.group(2))
    if start > end:
        return None
    total = None if m.group(3) == "*" else int(m.group(3))
    return start, end, total


def _make_chunk_client(timeout: int, connect_timeout: int = 0) -> httpx.Client:
    to = httpx.Timeout(timeout, connect=connect_timeout) if connect_timeout > 0 else httpx.Timeout(timeout)
    return httpx.Client(
        follow_redirects=True,
        headers=_headers(),
        limits=httpx.Limits(
            max_connections=CHUNK_WORKERS + 2,
            max_keepalive_connections=CHUNK_WORKERS + 2,
        ),
        timeout=to,
    )


def _send_with_cancel(client: httpx.Client, req: httpx.Request,
                      cancel_event: Optional[threading.Event],
                      abort: Optional[threading.Event] = None) -> Optional[httpx.Response]:
    box: dict = {}
    waiting = True
    lock = threading.Lock()

    def _do() -> None:
        try:
            resp = client.send(req, stream=True)
        except Exception as e:  # noqa
            box["err"] = e
            return
        with lock:
            if waiting:
                box["resp"] = resp
                return
        try:
            resp.close()
        except Exception:
            pass

    def _abandon() -> None:
        nonlocal waiting
        with lock:
            waiting = False

    t = threading.Thread(target=_do, daemon=True)
    t.start()
    while t.is_alive():
        if cancel_event is not None and cancel_event.is_set():
            _abandon()
            raise DownloadCancelled()
        if abort is not None and abort.is_set():
            _abandon()
            return None
        t.join(timeout=0.2)
    if "err" in box:
        raise box["err"]
    return box["resp"]


def _probe_chunk_source(client: httpx.Client, url: str, expected_size: int,
                        cancel_event: Optional[threading.Event],
                        filename: str, retries: int = DEFAULT_RETRIES) -> Tuple[str, str]:
    """首段 Range 探测：验证 206、缓存重定向后直链与 ETag。"""
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        if cancel_event and cancel_event.is_set():
            raise DownloadCancelled()
        req = client.build_request("GET", url, headers={"Range": "bytes=0-0"})
        try:
            resp = _send_with_cancel(client, req, cancel_event)
            if resp is None:
                raise DownloadCancelled()
            try:
                status = resp.status_code
                if status == 200:
                    raise ChunkedFallback()
                if status == 416:
                    raise _NonRetriableError(
                        f"分片探测失败: {filename}（416，文件树大小与服务器不符）")
                if not _is_retriable_status(status):
                    raise _NonRetriableError(f"下载失败: {filename}（HTTP {status}）")
                if status != 206:
                    if status in (408, 429) or status >= 500:
                        raise HttpError(f"HTTP {status}")
                    raise ChunkedFallback()
                cr = _parse_content_range(resp.headers.get("content-range", ""))
                if cr is not None and cr[2] is not None and cr[2] != expected_size:
                    raise _NonRetriableError(
                        f"分片探测失败: {filename}（远端大小 {cr[2]}，预期 {expected_size}）")
                if cr is None or cr[0] != 0:
                    raise ChunkedFallback()
                resp.read()
                direct_url = str(resp.url)
                etag = resp.headers.get("etag") or resp.headers.get("last-modified") or ""
                return direct_url, etag
            finally:
                resp.close()
        except (DownloadCancelled, ChunkedFallback, _NonRetriableError):
            raise
        except Exception as e:  # noqa
            if cancel_event and cancel_event.is_set():
                raise DownloadCancelled()
            if not _retriable(e):
                raise _NonRetriableError(f"下载失败: {filename}\n原因: {e}") from e
            last_err = e
        if attempt < retries:
            _backoff(cancel_event, attempt)
    raise HttpError(f"分片探测失败: {filename}（{last_err}）")


class _Segment:
    __slots__ = ("start", "end", "done", "committed", "retries", "state", "speed")

    def __init__(self, start: int, end: int, done: int = 0) -> None:
        self.start = start
        self.end = end
        self.done = done
        self.committed = done
        self.retries = 0
        self.state = "done" if done >= end - start else "pending"
        self.speed = 0.0


class _SegmentScheduler:
    """段队列、动态窃取切分与写入区间锁。"""

    def __init__(self, segs: List[_Segment], split_min: int) -> None:
        self._lock = threading.Lock()
        self._segs = segs
        self._split_min = split_min

    def acquire(self) -> Optional[_Segment]:
        with self._lock:
            pending = [s for s in self._segs if s.state == "pending"]
            if pending:
                seg = min(pending, key=lambda s: s.start)
                seg.state = "active"
                seg.speed = 0.0
                return seg
            best: Optional[_Segment] = None
            best_rem = 0
            for s in self._segs:
                if s.state != "active":
                    continue
                rem = s.end - (s.start + s.done)
                if rem > best_rem:
                    best_rem = rem
                    best = s
            if best is not None and best_rem >= self._split_min * 2:
                mid = best.start + best.done + best_rem // 2
                old_end = best.end
                best.end = mid
                new_seg = _Segment(mid, old_end, 0)
                new_seg.state = "active"
                self._segs.append(new_seg)
                return new_seg
            return None

    def current_end(self, seg: _Segment) -> int:
        with self._lock:
            return seg.end

    def request_offset(self, seg: _Segment) -> Tuple[int, int]:
        with self._lock:
            return seg.start + seg.done, seg.end

    def claim_write(self, seg: _Segment, n: int, speed: float) -> Tuple[int, int]:
        with self._lock:
            pos = seg.start + seg.done
            avail = max(0, seg.end - pos)
            take = min(n, avail)
            seg.done += take
            if speed > 0:
                seg.speed = speed
            return pos, take

    def commit_write(self, seg: _Segment, n: int) -> None:
        with self._lock:
            seg.committed += n

    def rollback_claim(self, seg: _Segment, n: int) -> None:
        with self._lock:
            seg.done = max(seg.committed, seg.done - n)

    def other_avg_speed(self, seg: _Segment) -> float:
        with self._lock:
            speeds = [s.speed for s in self._segs
                      if s is not seg and s.state == "active" and s.speed > 0]
            return sum(speeds) / len(speeds) if speeds else 0.0

    def is_seg_done(self, seg: _Segment) -> bool:
        with self._lock:
            return seg.start + seg.done >= seg.end

    def finish(self, seg: _Segment) -> None:
        with self._lock:
            seg.state = "done"
            seg.speed = 0.0

    def requeue(self, seg: _Segment, max_retries: int) -> Tuple[bool, int]:
        with self._lock:
            seg.speed = 0.0
            if seg.start + seg.done >= seg.end:
                seg.state = "done"
                return True, seg.retries
            seg.retries += 1
            if seg.retries >= max_retries:
                return False, seg.retries
            seg.state = "pending"
            return True, seg.retries

    def snapshot(self) -> List[List[int]]:
        with self._lock:
            return [[s.start, s.end, s.committed]
                    for s in sorted(self._segs, key=lambda x: x.start)]

    def total_done(self) -> int:
        with self._lock:
            return sum(s.committed for s in self._segs)

    def all_done(self) -> bool:
        with self._lock:
            return all(s.committed == s.end - s.start for s in self._segs)

    def prefix_done_end(self) -> int:
        with self._lock:
            prefix = 0
            for s in sorted(self._segs, key=lambda x: x.start):
                if s.start != prefix:
                    break
                prefix += s.committed
                if s.committed < s.end - s.start:
                    break
            return prefix


def _init_chunk_segments(size: int) -> List[_Segment]:
    segs = min((size + CHUNK_SEG_SIZE - 1) // CHUNK_SEG_SIZE, CHUNK_MAX_SEGS)
    seg_len = (size + segs - 1) // segs
    out = []
    for i in range(segs):
        s = i * seg_len
        e = min(s + seg_len, size)
        if e > s:
            out.append(_Segment(s, e, 0))
    return out


def _load_chunk_meta(meta_path: str, tmp_path: str, expected_size: int,
                     etag: str) -> Optional[List[_Segment]]:
    if not (os.path.exists(meta_path) and os.path.exists(tmp_path)):
        return None
    try:
        if os.path.getsize(tmp_path) != expected_size:
            return None
        with open(meta_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if data.get("size") != expected_size:
        return None
    if etag and data.get("etag") and data.get("etag") != etag:
        return None
    raw_segs = data.get("segments")
    if not isinstance(raw_segs, list) or not raw_segs:
        return None
    segs: List[_Segment] = []
    cursor = 0
    for item in raw_segs:
        if not isinstance(item, list) or len(item) != 3:
            return None
        s, e, d = item
        if not all(isinstance(v, int) for v in (s, e, d)):
            return None
        if s != cursor or e <= s or d < 0 or d > e - s:
            return None
        segs.append(_Segment(s, e, d))
        cursor = e
    return segs if cursor == expected_size else None


def _save_chunk_meta(meta_path: str, expected_size: int, etag: str,
                     segs: List[List[int]]) -> None:
    tmp = f"{meta_path}.tmp"
    payload = {"size": expected_size, "etag": etag, "segments": segs}
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, meta_path)
    except OSError:
        _delete_quiet(tmp)


class _ProgressTracker:
    """线程安全进度节流与滑动窗口速度累加器。"""

    def __init__(self, total: int, initial: int = 0) -> None:
        self._lock = threading.Lock()
        self._last_emit: Optional[float] = None
        self._samples: deque[Tuple[float, int]] = deque()
        self.total = total
        self.done = initial

    def add(self, n: int) -> Optional[Tuple[int, Optional[float]]]:
        now = time.monotonic()
        with self._lock:
            self.done = min(self.total, self.done + n)
            self._samples.append((now, self.done))
            cutoff = now - SPEED_AVG_WINDOW
            while len(self._samples) > 2 and self._samples[0][0] < cutoff:
                self._samples.popleft()
            if (self._last_emit is not None
                    and self.done < self.total
                    and now - self._last_emit < PROGRESS_INTERVAL):
                return None
            self._last_emit = now
            speed: Optional[float] = None
            if len(self._samples) >= 2:
                t0, n0 = self._samples[0]
                dt = now - t0
                if dt > 0:
                    speed = max(0.0, (self.done - n0) / dt)
            return self.done, speed


def _download_file_chunked(url: str, dest_path: str, filename: str,
                           log_fn: Callable[[str], None],
                           progress_cb: Optional[Callable[[Dict[str, Any]], None]],
                           cancel_event: Optional[threading.Event],
                           expected_size: int = 0,
                           timeout: int = CHUNK_TIMEOUT,
                           fail_fast: bool = False) -> None:
    """单文件多连接分片下载：连接复用、首段探测、偏移直写、动态切分与单段重试。"""
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    tmp_path, meta_path = _chunk_temp_paths(dest_path)
    split_min = min(CHUNK_MIN_SPLIT, max(1, CHUNK_SEG_SIZE // 2))
    n_workers = min(CHUNK_WORKERS, max(1, (expected_size + split_min - 1) // split_min))
    seg_retries = 2 if fail_fast else DEFAULT_RETRIES

    abort = threading.Event()
    url_lock = threading.Lock()
    meta_lock = threading.Lock()
    last_meta_flush = [0.0]
    first_err: List[BaseException] = []
    err_lock = threading.Lock()

    def record_fatal(exc: BaseException) -> None:
        with err_lock:
            if not first_err:
                first_err.append(exc)
        abort.set()

    def flush_meta(scheduler: _SegmentScheduler, etag_ref: List[str], force: bool = False) -> None:
        now = time.monotonic()
        with meta_lock:
            if not force and now - last_meta_flush[0] < _META_FLUSH_INTERVAL:
                return
            last_meta_flush[0] = now
            _save_chunk_meta(meta_path, expected_size, etag_ref[0], scheduler.snapshot())

    scheduler: Optional[_SegmentScheduler] = None
    etag_ref = [""]
    try:
        with _make_chunk_client(timeout, FAIL_FAST_CONNECT_TIMEOUT if fail_fast else 0) as client:
            direct_url, etag = _probe_chunk_source(
                client, url, expected_size, cancel_event, filename,
                retries=1 if fail_fast else DEFAULT_RETRIES)
            etag_ref[0] = etag
            url_ref = [direct_url]
            refreshed = [False]

            segs = _load_chunk_meta(meta_path, tmp_path, expected_size, etag)
            if segs is None:
                with open(tmp_path, "wb") as fh:
                    fh.truncate(expected_size)
                segs = _init_chunk_segments(expected_size)
                _save_chunk_meta(meta_path, expected_size, etag,
                                 [[s.start, s.end, s.committed] for s in segs])

            scheduler = _SegmentScheduler(segs, split_min)
            tracker = _ProgressTracker(expected_size, scheduler.total_done())
            log_fn(f"  分片下载: {filename}（{fmt_size(expected_size)}，"
                   f"{len(segs)} 段/{n_workers} 连接）")

            def refresh_url(failed_url: str) -> str:
                with url_lock:
                    if url_ref[0] != failed_url:
                        return url_ref[0]
                    if refreshed[0]:
                        raise _NonRetriableError(f"下载失败: {filename}（直链刷新后仍被拒绝）")
                    refreshed[0] = True
                    new_url, new_etag = _probe_chunk_source(
                        client, url, expected_size, cancel_event, filename)
                    if etag_ref[0] and new_etag and new_etag != etag_ref[0]:
                        raise _NonRetriableError(f"分片校验失败: {filename}（远端文件已变更）")
                    if not etag_ref[0]:
                        etag_ref[0] = new_etag
                    url_ref[0] = new_url
                    return new_url

            def worker() -> None:
                while not abort.is_set():
                    if cancel_event and cancel_event.is_set():
                        record_fatal(DownloadCancelled())
                        return
                    seg = scheduler.acquire()
                    if seg is None:
                        return
                    req_url = url_ref[0]
                    req_start, req_end = scheduler.request_offset(seg)
                    if req_start >= req_end:
                        scheduler.finish(seg)
                        continue
                    try:
                        req = client.build_request(
                            "GET", req_url,
                            headers={"Range": f"bytes={req_start}-{req_end - 1}"},
                        )
                        resp = _send_with_cancel(client, req, cancel_event, abort)
                        if resp is None:
                            return
                        stop_watch = None
                        try:
                            status = resp.status_code
                            if status == 200:
                                raise ChunkedFallback()
                            if status in (401, 403) and req_url != url:
                                refresh_url(req_url)
                                with scheduler._lock:
                                    seg.state = "pending"
                                continue
                            if status == 416:
                                raise _NonRetriableError(
                                    f"分片下载失败: {filename}（416，文件树大小与服务器不符）")
                            if not _is_retriable_status(status):
                                raise _NonRetriableError(
                                    f"下载失败: {filename}（HTTP {status}）")
                            if status != 206:
                                raise HttpError(f"HTTP {status}")
                            cr = _parse_content_range(resp.headers.get("content-range", ""))
                            if cr is not None and cr[2] is not None and cr[2] != expected_size:
                                raise _NonRetriableError(
                                    f"分片校验失败: {filename}（远端大小 {cr[2]}，预期 {expected_size}）")
                            if cr is None or cr[0] != req_start:
                                raise ChunkedFallback()

                            stop_watch = start_cancel_watcher(cancel_event, resp.close, abort)
                            speed_t0: Optional[float] = None
                            speed_n0 = 0
                            seg_bytes_read = 0
                            seg_speed = 0.0
                            with open(tmp_path, "r+b") as fp:
                                for chunk in resp.iter_bytes(DOWNLOAD_CHUNK):
                                    if abort.is_set():
                                        return
                                    if cancel_event and cancel_event.is_set():
                                        raise DownloadCancelled()
                                    if not chunk:
                                        continue
                                    pos, take = scheduler.claim_write(seg, len(chunk), seg_speed)
                                    if take == 0:
                                        break
                                    try:
                                        fp.seek(pos)
                                        fp.write(chunk[:take])
                                    except OSError:
                                        scheduler.rollback_claim(seg, take)
                                        raise
                                    scheduler.commit_write(seg, take)
                                    seg_bytes_read += take
                                    snap = tracker.add(take)
                                    if snap is not None and progress_cb:
                                        done_val, spd_val = snap
                                        ev: Dict[str, Any] = {
                                            "type": "progress", "file": filename,
                                            "done": done_val, "total": expected_size,
                                            "pct": done_val / expected_size,
                                        }
                                        if spd_val is not None:
                                            ev["speed"] = spd_val
                                        progress_cb(ev)
                                    flush_meta(scheduler, etag_ref)
                                    if scheduler.is_seg_done(seg):
                                        break
                                    now = time.monotonic()
                                    if speed_t0 is None:
                                        speed_t0 = now
                                    elif now - speed_t0 >= SPEED_WINDOW:
                                        seg_speed = (seg_bytes_read - speed_n0) / (now - speed_t0)
                                        speed_t0 = now
                                        speed_n0 = seg_bytes_read
                                        if fail_fast or seg.retries + 1 < seg_retries:
                                            avg_other = scheduler.other_avg_speed(seg)
                                            rel_limit = min(REL_SPEED_CAP, avg_other * REL_SPEED_RATIO)
                                            if (seg_speed < MIN_SPEED
                                                    or (avg_other > 0 and seg_speed < rel_limit)):
                                                raise _SegmentIncomplete(
                                                    f"速度过低 {fmt_size(int(seg_speed))}/s")
                            if not scheduler.is_seg_done(seg):
                                raise _SegmentIncomplete("连接提前关闭")
                            scheduler.finish(seg)
                            flush_meta(scheduler, etag_ref, force=True)
                        finally:
                            if stop_watch is not None:
                                stop_watch()
                            resp.close()
                    except (DownloadCancelled, ChunkedFallback, _NonRetriableError) as e:
                        record_fatal(e)
                        return
                    except Exception as e:  # noqa
                        if cancel_event and cancel_event.is_set():
                            record_fatal(DownloadCancelled())
                            return
                        if abort.is_set():
                            return
                        if not _retriable(e):
                            record_fatal(_NonRetriableError(f"下载失败: {filename}\n原因: {e}"))
                            return
                        ok_retry, retries = scheduler.requeue(seg, seg_retries)
                        flush_meta(scheduler, etag_ref, force=True)
                        if not ok_retry:
                            record_fatal(HttpError(
                                f"分片下载失败: {filename}（段 {seg.start}-{seg.end}: {e}）"))
                            return
                        _backoff(cancel_event, retries)

            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                futs = [ex.submit(worker) for _ in range(n_workers)]
                for fu in futs:
                    fu.result()

            if first_err:
                raise first_err[0]
            if not scheduler.all_done() or os.path.getsize(tmp_path) != expected_size:
                raise HttpError(f"分片校验失败: {filename}")
            os.replace(tmp_path, dest_path)
            _delete_quiet(meta_path)
            _delete_quiet(f"{meta_path}.tmp")
            if progress_cb:
                progress_cb({"type": "file_done", "file": filename, "size": expected_size})
            log_fn(f"  分片下载完成: {filename}（{fmt_size(expected_size)}）")
            return
    except (DownloadCancelled, ChunkedFallback):
        _delete_chunk_temp(dest_path)
        raise
    except _NonRetriableError:
        _delete_chunk_temp(dest_path)
        raise
    except Exception as e:
        if scheduler is not None:
            flush_meta(scheduler, etag_ref, force=True)
        if fail_fast:
            raise
        last_err = e

    log_fn(f"  分片多次失败（{last_err}），降级单流: {filename}")
    if scheduler is not None and os.path.exists(tmp_path):
        prefix = scheduler.prefix_done_end()
        if prefix > 0:
            try:
                with open(tmp_path, "r+b") as fh:
                    fh.truncate(prefix)
                os.replace(tmp_path, dest_path)
            except OSError:
                pass
    _delete_chunk_temp(dest_path)
    _download_file(url, dest_path, filename, log_fn, progress_cb, cancel_event,
                   expected_size=expected_size, timeout=timeout)


def _fetch_sizes(source: str, repo_id: str, revision: str,
                 cancel_event: Optional[threading.Event]) -> Dict[str, int]:
    """拉取文件树建立 path→size 映射（已完整跳过与完成后校验用），失败降级为空。"""
    try:
        files = api_list_files(source, repo_id, revision=revision, cancel_event=cancel_event)
        return {f["path"]: f["size"] for f in files
                if f.get("type") != "directory" and f.get("path")}
    except DownloadCancelled:
        raise
    except Exception:
        return {}


def _disk_error(dest_dir: str, need: int) -> Optional[str]:
    """磁盘空间预检：空间不足返回错误文案，否则 None。"""
    if need <= 0:
        return None
    try:
        free = shutil.disk_usage(dest_dir).free
    except OSError:
        return None
    if free and free < need * 1.05:
        return f"磁盘空间不足：约需 {fmt_size(need)}，剩余 {fmt_size(free)}"
    return None


def _download_entries(entries: List[Dict[str, Any]], cleanup_dir: str,
                      log_fn: Callable[[str], None],
                      progress_cb: Optional[Callable[[Dict[str, Any]], None]],
                      cancel_event: Optional[threading.Event],
                      cleanup_on_cancel: bool,
                      fail_fast: bool = False) -> Dict[str, Any]:
    """逐条目下载，entries = [{url, dest, display, size}]。"""
    partial_files: set = set()

    def _on_cancel() -> None:
        if cleanup_dir and cleanup_on_cancel:
            shutil.rmtree(cleanup_dir, ignore_errors=True)
            log_fn("已取消，未完成的下载文件已清理")
            return
        removed = 0
        for f in list(partial_files):
            try:
                os.remove(f)
                removed += 1
            except OSError:
                pass
        log_fn("已取消，未完成的文件已清理" if removed
               else "已取消，无未完成的文件")

    ok, failed, cancelled = 0, [], False
    count = len(entries)
    batch_total = sum(max(0, e["size"]) for e in entries)
    batch_done = 0
    speed_t0, speed_n0 = 0.0, 0

    def _batch_ev(ev: Dict[str, Any], done: int) -> Dict[str, Any]:
        return {**ev, "batch_done": done, "batch_total": batch_total,
                "batch_pct": done / batch_total if batch_total else 0.0}

    for idx, ent in enumerate(entries, 1):
        if cancel_event and cancel_event.is_set():
            cancelled = True
            _on_cancel()
            break
        url, dest, display, exp = ent["url"], ent["dest"], ent["display"], ent["size"]
        base = batch_done
        cb_lock = threading.Lock()
        speed_t0, speed_n0 = 0.0, 0
        last_done = 0

        def file_cb(ev: Dict[str, Any], idx: int = idx, display: str = display,
                    base: int = base, exp: int = exp) -> None:
            nonlocal speed_t0, speed_n0, last_done
            if not progress_cb:
                return
            typ = ev.get("type")
            with cb_lock:
                cur = (int(ev.get("done") or 0) if typ == "progress"
                       else int(ev.get("size") or exp))
                if typ == "progress":
                    cur = max(last_done, cur)
                    last_done = cur
                out = _batch_ev({**ev, "file": display, "idx": idx, "count": count},
                                base + cur)
                if typ == "progress" and "speed" not in out:
                    now = time.monotonic()
                    dt = now - speed_t0
                    if speed_t0 and dt > 0:
                        out["speed"] = max(0.0, (cur - speed_n0) / dt)
                    speed_t0, speed_n0 = now, cur
                progress_cb(out)

        if progress_cb:
            progress_cb(_batch_ev({"type": "file_start", "file": display, "idx": idx,
                                   "count": count}, base))
        partial_files.add(dest)
        try:
            if exp >= CHUNK_MIN_SIZE and not os.path.exists(dest):
                try:
                    _download_file_chunked(url, dest, display, log_fn, file_cb,
                                           cancel_event, expected_size=exp,
                                           fail_fast=fail_fast)
                except ChunkedFallback:
                    log_fn(f"  分片不可用，回退单流: {display}")
                    _download_file(url, dest, display, log_fn, file_cb, cancel_event,
                                   expected_size=exp, fail_fast=fail_fast)
            else:
                _download_file(url, dest, display, log_fn, file_cb, cancel_event,
                               expected_size=exp, fail_fast=fail_fast)
            ok += 1
            batch_done += exp
            partial_files.discard(dest)
        except DownloadCancelled:
            cancelled = True
            _on_cancel()
            break
        except Exception as e:
            err_msg = str(e)[:200]
            failed.append({"file": display, "error": err_msg})
            log_fn(f"  失败: {display} — {err_msg}")
            partial_files.discard(dest)
            if fail_fast:
                for rem in entries[idx:]:
                    failed.append({"file": rem["display"], "error": err_msg})
                break

    log_fn(f"完成：成功 {ok} / 失败 {len(failed)}" + (" / 已取消" if cancelled else "")
           + f"  |  保存于 {os.path.abspath(cleanup_dir)}")
    return {"ok": not failed and not cancelled, "downloaded": ok,
            "failed": failed, "cancelled": cancelled, "dir": os.path.abspath(cleanup_dir)}


def download_files(source: str, repo_id: str, filenames: List[str], dest_root: str,
                   log_fn: Optional[Callable[[str], None]] = None,
                   progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
                   cancel_event: Optional[threading.Event] = None,
                   revision: str = "",
                   cleanup_on_cancel: bool = False) -> Dict[str, Any]:
    """从指定源按勾选文件下载，按 作者/仓库名 两级目录组织。"""
    log_fn = log_fn or (lambda s: None)
    s = get_source(source)
    rev = revision or s.default_revision
    if not _safe_relpath(repo_id):
        return {"ok": False, "error": f"仓库名不合法: {repo_id}"}
    author, repo_name = split_repo_id(repo_id)
    repo_dir = os.path.join(dest_root, author, repo_name)
    os.makedirs(repo_dir, exist_ok=True)
    log_fn(f"开始下载 {repo_id}（{s.id}）→ {os.path.abspath(repo_dir)}"
           f"（共 {len(filenames)} 个文件）")

    try:
        size_by_path = _fetch_sizes(s.id, repo_id, rev, cancel_event)
    except DownloadCancelled:
        log_fn("已取消下载")
        return {"ok": False, "downloaded": 0, "failed": [],
                "cancelled": True, "dir": os.path.abspath(repo_dir)}
    if not size_by_path:
        log_fn("提示：未能获取文件大小信息，本次下载将跳过完整性校验")
    err = _disk_error(repo_dir, sum(size_by_path.get(f, 0) for f in filenames))
    if err:
        return {"ok": False, "error": err}

    entries, pre_failed = [], []
    for filename in filenames:
        if not _safe_relpath(filename):
            pre_failed.append({"file": filename, "error": "路径不合法"})
            continue
        entries.append({
            "url": s.file_url(repo_id, filename, rev),
            "dest": os.path.join(repo_dir, *filename.split("/")),
            "display": filename,
            "size": size_by_path.get(filename, 0),
        })
    r = _download_entries(entries, repo_dir, log_fn, progress_cb,
                          cancel_event, cleanup_on_cancel)
    if pre_failed:
        r["failed"] = pre_failed + r["failed"]
        r["ok"] = False
    return r


def download_urls(items: List[Dict[str, Any]], dest_root: str,
                  log_fn: Optional[Callable[[str], None]] = None,
                  progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
                  cancel_event: Optional[threading.Event] = None,
                  fail_fast: bool = False) -> Dict[str, Any]:
    """直连 URL 顺序下载（大文件分片），共用一份总进度。"""
    log_fn = log_fn or (lambda s: None)
    os.makedirs(dest_root, exist_ok=True)
    entries, pre_failed = [], []
    for it in items:
        fn = str(it.get("filename") or "")
        if not fn or not _safe_relpath(fn):
            pre_failed.append({"file": fn or "?", "error": "文件名不合法"})
            continue
        entries.append({
            "url": it["url"],
            "dest": os.path.join(dest_root, *fn.split("/")),
            "display": str(it.get("label") or fn),
            "size": int(it.get("size") or 0),
        })
    err = _disk_error(dest_root, sum(e["size"] for e in entries))
    if err:
        return {"ok": False, "error": err, "downloaded": 0, "failed": pre_failed,
                "cancelled": False, "dir": os.path.abspath(dest_root)}

    wrapped_cb = None
    if progress_cb is not None:
        def wrapped_cb(ev: Dict[str, Any]) -> None:
            typ = ev.get("type")
            if typ not in ("progress", "file_done", "file_skip"):
                return
            bt = ev.get("batch_total") or 0
            if bt:
                done = int(ev.get("batch_done") or 0)
                out: Dict[str, Any] = {
                    "type": "progress",
                    "file": ev.get("file", ""),
                    "done": done,
                    "total": bt,
                    "pct": ev.get("batch_pct", done / bt),
                }
            else:
                done = int(ev.get("done" if typ == "progress" else "size") or 0)
                out = {
                    "type": "progress",
                    "file": ev.get("file", ""),
                    "done": done,
                    "total": ev.get("total"),
                    "pct": ev.get("pct"),
                }
            if "speed" in ev:
                out["speed"] = ev["speed"]
            progress_cb(out)

    log_fn(f"正在下载 {len(entries)} 个文件")
    r = _download_entries(entries, dest_root, log_fn, wrapped_cb,
                          cancel_event, cleanup_on_cancel=False,
                          fail_fast=fail_fast)
    if pre_failed:
        r["failed"] = pre_failed + r["failed"]
        r["ok"] = False
    return r
