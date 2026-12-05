# -*- coding: utf-8 -*-
"""cdp_client.py — hammy e2e 的最小 CDP 客户端。

依赖 websocket-client（pip install websocket-client，走代理）。提供：
- launch_hammy(exe, port)      : 带 --remote-debugging-port 启动 hammy.exe
- wait_cdp_page(port, timeout) : 等待 /json/list 出现 page 目标
- CdpClient                    : WebSocket 客户端
    - eval_js(js, await_promise=False, timeout=30) -> JSON value
    - wait_ready(timeout)      : 等 pywebview 桥就绪（api Proxy 可调）
    - console_errors / events  : Runtime/Log 域错误事件收集
- kill_tree(pid)               : taskkill /T /F 收尾
- cleanup_webviews()           : 兜底清剩 msedgewebview2（仅命令行含 hammy 的）
"""
import json
import os
import subprocess
import threading
import time
import urllib.request

import websocket

sys_exe_dir = os.path.dirname(os.path.abspath(__file__))


class CDPError(Exception):
    pass


def launch_hammy(exe_path, port, env_extra=None):
    """启动 hammy.exe（CDP 端口经 WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS 注入）。

    返回 Popen（cwd = exe 所在目录，与正常便携运行一致）。
    """
    env = dict(os.environ)
    env["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = "--remote-debugging-port=%d" % port
    if env_extra:
        env.update(env_extra)
    return subprocess.Popen([exe_path], env=env, cwd=os.path.dirname(exe_path))


def http_get_json(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def list_targets(port):
    try:
        return http_get_json("http://127.0.0.1:%d/json/list" % port, timeout=2)
    except Exception:
        return []


def wait_cdp_page(port, timeout=25.0):
    """轮询 /json/list，返回第一个 page 目标的 webSocketDebuggerUrl。"""
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            tabs = http_get_json("http://127.0.0.1:%d/json/list" % port, timeout=2)
            pages = [t for t in tabs if t.get("type") == "page"]
            if pages:
                # 优先标题为 Hammy 的目标（避免扩展/开发者工具目标）
                for t in pages:
                    if "hammy" in (t.get("title") or "").lower():
                        return t["webSocketDebuggerUrl"]
                return pages[0]["webSocketDebuggerUrl"]
        except Exception as e:  # noqa: BLE001 — 轮询期任意网络异常都重试
            last_err = e
        time.sleep(0.4)
    raise CDPError("CDP page 目标等待超时（%ss）: %s" % (timeout, last_err))


class CdpClient(object):
    """同步语义、后台收包线程的最小 CDP 客户端。"""

    def __init__(self, ws_url, recv_timeout=120.0):
        self.ws = websocket.create_connection(
            ws_url, timeout=recv_timeout, max_size=None, enable_multithread=True
        )
        self._lock = threading.Lock()
        self._id = 0
        self._results = {}
        self._dones = {}
        self.events = []          # 全量 CDP 事件 [{method, params}]
        self.console_errors = []  # error 级 console/异常/Log 条目
        self.console_all = []     # 全部 console 条目（调试用）
        self._closed = False
        self._handlers = []
        self._reader = threading.Thread(target=self._recv_loop, daemon=True)
        self._reader.start()

    # ── 收包 ──
    def _recv_loop(self):
        try:
            while not self._closed:
                raw = self.ws.recv()
                if raw is None or raw == "":
                    break
                msg = json.loads(raw)
                if "id" in msg:
                    with self._lock:
                        self._results[msg["id"]] = msg
                        ev = self._dones.pop(msg["id"], None)
                    if ev:
                        ev.set()
                else:
                    method = msg.get("method", "")
                    params = msg.get("params", {})
                    with self._lock:
                        self.events.append({"method": method, "params": params})
                    self._classify(method, params)
                    for h in list(self._handlers):
                        try:
                            h(method, params)
                        except Exception:
                            pass
        except Exception:
            if not self._closed:
                with self._lock:
                    for ev in self._dones.values():
                        ev.set()

    def _classify(self, method, params):
        try:
            if method == "Runtime.consoleAPICalled":
                ctype = params.get("type", "")
                text = " ".join(
                    str(o.get("value", o.get("description", o.get("type"))))
                    for o in params.get("args", [])
                )
                self.console_all.append({"kind": "console", "level": ctype, "text": text})
                if ctype == "error":
                    self.console_errors.append({"kind": "console", "text": text})
            elif method == "Runtime.exceptionThrown":
                d = params.get("exceptionDetails", {})
                exc = d.get("exception", {}) or {}
                text = (exc.get("description") or d.get("text") or "")
                if exc.get("value") is not None:
                    text += " | reason=%r" % (exc.get("value"),)
                preview = exc.get("preview") or {}
                if preview.get("properties"):
                    text += " | " + "; ".join(
                        "%s=%s" % (p.get("name"), str(p.get("value"))[:200])
                        for p in preview["properties"][:6]
                    )
                self.console_all.append({
                    "kind": "exception", "level": "error", "text": text,
                    "detail": {k: exc.get(k) for k in
                               ("type", "subtype", "value", "description") if exc.get(k) is not None},
                })
                self.console_errors.append({"kind": "exception", "text": text})
            elif method == "Log.entryAdded":
                e = params.get("entry", {})
                if e.get("level") == "error":
                    text = "%s %s" % (e.get("source", ""), e.get("text", ""))
                    self.console_all.append({"kind": "log", "level": "error", "text": text})
                    self.console_errors.append({"kind": "log", "text": text})
        except Exception:
            pass

    def on_event(self, handler):
        self._handlers.append(handler)

    # ── 命令 ──
    def send(self, method, params=None, timeout=60.0):
        with self._lock:
            self._id += 1
            mid = self._id
            done = threading.Event()
            self._dones[mid] = done
        payload = json.dumps({"id": mid, "method": method, "params": params or {}})
        try:
            self.ws.send(payload)
        except Exception as e:
            raise CDPError("WS send 失败 (%s): %s" % (method, e))
        if not done.wait(timeout):
            with self._lock:
                self._dones.pop(mid, None)
            raise CDPError("CDP 命令超时（%.0fs）: %s" % (timeout, method))
        with self._lock:
            msg = self._results.pop(mid, None)
        if msg is None:
            raise CDPError("CDP 命令无响应: %s" % method)
        if "error" in msg:
            raise CDPError("CDP 命令错误 %s: %s" % (method, msg["error"]))
        return msg.get("result", {})

    def eval_js(self, js, await_promise=False, timeout=60.0):
        """Runtime.evaluate；returnByValue 恒开。JS 异常抛 CDPError。"""
        params = {
            "expression": js,
            "returnByValue": True,
            "awaitPromise": bool(await_promise),
            "timeout": int(timeout * 1000),
        }
        r = self.send("Runtime.evaluate", params, timeout=timeout + 10)
        d = r.get("exceptionDetails")
        if d:
            text = d.get("exception", {}).get("description") or d.get("text") or str(d)
            raise CDPError("JS 异常: %s" % text)
        res = r.get("result", {})
        if res.get("subtype") == "error":
            raise CDPError("JS 求值错误: %s" % res.get("description"))
        return res.get("value")

    # ── 便捷 ──
    def enable_diagnostics(self):
        """开 Runtime/Log 域，收集 console/异常/日志错误。"""
        try:
            self.send("Runtime.enable", timeout=10)
        except CDPError:
            pass
        try:
            self.send("Log.enable", timeout=10)
        except CDPError:
            pass

    def wait_ready(self, timeout=45.0, poll=0.5):
        """等待 pywebview 桥就绪：api Proxy 已注入且 scan 可调。"""
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            try:
                ok = self.eval_js(
                    "!!(window.pywebview && window.pywebview.api "
                    "&& typeof window.pywebview.api.scan === 'function')",
                    timeout=5,
                )
                if ok:
                    return True
                last = "api proxy 未就绪"
            except CDPError as e:
                last = str(e)
            time.sleep(poll)
        raise CDPError("pywebview 桥等待超时（%ss）：%s" % (timeout, last))

    def wait_main_content(self, timeout=30.0):
        """等前端真的渲染：<main> 根节点有元素子节点。"""
        deadline = time.time() + timeout
        while time.time() < deadline:
            n = self.eval_js(
                "(function(){var m=document.querySelector('main');"
                "return m ? m.querySelectorAll('*').length : -1;})()",
                timeout=5,
            )
            if isinstance(n, int) and n > 0:
                return n
            time.sleep(0.5)
        raise CDPError("前端 <main> 根节点渲染等待超时")

    def close(self):
        self._closed = True
        try:
            self.ws.close()
        except Exception:
            pass


def connect_to_hammy(port, timeout=25.0):
    url = wait_cdp_page(port, timeout)
    c = CdpClient(url)
    c.enable_diagnostics()
    return c


# ── 进程收尾 ──

def kill_tree(pid):
    """taskkill /T /F 按 PID 树杀（hammy.exe 及其 webview 子进程）。"""
    try:
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(pid)],
            capture_output=True, timeout=20,
        )
    except Exception:
        pass


def cleanup_webviews(extra_kill_pids=()):
    """兜底清扫：只杀命令行含 hammy 的 msedgewebview2 / hammy.exe 残留。

    PowerShell Get-CimInstance 过滤，避开系统 SearchHost 等无关 webview。
    """
    ps = (
        "Get-CimInstance Win32_Process | Where-Object { "
        "($_.Name -eq 'msedgewebview2.exe' -or $_.Name -eq 'hammy.exe') "
        "-and $_.CommandLine -like '*hammy*' } | Select-Object -ExpandProperty ProcessId"
    )
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True, text=True, timeout=30,
        )
        pids = [ln.strip() for ln in r.stdout.splitlines() if ln.strip().isdigit()]
    except Exception:
        pids = []
    for pid in pids:
        kill_tree(int(pid))
    for pid in extra_kill_pids:
        kill_tree(int(pid))
    return pids
