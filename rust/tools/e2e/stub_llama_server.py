# -*- coding: utf-8 -*-
"""stub_llama_server.py — 可编程桩 llama-server（OpenAI 兼容子集）。

用法：
    python stub_llama_server.py --mode ok --port 8123
        [--chat ok|500|hang] [--title T --plot P --tags a,b,c]
        [--request-log PATH] [--host 127.0.0.1]

- /health                : ok→200 / health-flap→503 / hang→挂起不响应 / exit→不适用
- GET  /v1/models        : OpenAI 形状列表（连接检测用）
- POST /v1/chat/completions : ok→固定 AI JSON / 500→服务端错误 / hang→挂起
- exit 模式：启动即退出进程（退出码 1），模拟 llama-server 秒退
- --request-log：把每个请求行追加到文件（e2e 断言「桩确实被调用」用）

AI 响应体：choices[0].message.content 为 JSON 字符串
{"title": "...", "plot": "...", "tags": [...]}（engine ai.rs 三重容错可解析）。
"""
import argparse
import json
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

AI_DEFAULT_TITLE = "E2E测试标题六"
AI_DEFAULT_PLOT = "E2E 桩服务器生成的剧情简介：测试视频画面由 ffmpeg testsrc 合成。"
AI_DEFAULT_TAGS = ["e2e", "stub", "测试"]

OPT = {
    "mode": "ok",
    "chat": None,       # None → 跟随 mode
    "title": AI_DEFAULT_TITLE,
    "plot": AI_DEFAULT_PLOT,
    "tags": AI_DEFAULT_TAGS,
    "request_log": None,
}


def log_line(msg):
    sys.stdout.write("[stub %s] %s\n" % (OPT["mode"], msg))
    sys.stdout.flush()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # 静默默认 stderr 日志
        pass

    # ── 基础设施 ──
    def _record(self, line):
        if OPT["request_log"]:
            try:
                with open(OPT["request_log"], "a", encoding="utf-8") as f:
                    f.write("%s %s\n" % (time.strftime("%H:%M:%S"), line))
            except Exception:
                pass

    def _read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n > 0 else b""

    def _reply(self, code, obj=None, raw=None, ctype="application/json"):
        if raw is None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(raw)
        except Exception:
            pass
        try:
            self.close_connection = True
        except Exception:
            pass

    def _hang(self):
        # 挂起：不读不答，拖到对端超时
        try:
            time.sleep(600)
        finally:
            try:
                self.connection.close()
            except Exception:
                pass

    # ── 路由 ──
    def do_GET(self):
        self._record("GET %s" % self.path)
        path = self.path.split("?")[0]
        if path == "/health":
            if OPT["mode"] == "hang":
                return self._hang()
            if OPT["mode"] == "health-flap":
                return self._reply(503, {"error": {"message": "stub flapping"}})
            return self._reply(200, {"status": "ok"})
        if path == "/v1/models":
            return self._reply(200, {
                "object": "list",
                "data": [{"id": OPT.get("model", "stub-model"),
                          "object": "model", "owned_by": "e2e-stub"}],
            })
        return self._reply(404, {"error": {"message": "not found: %s" % path}})

    def do_POST(self):
        body = self._read_body()
        self._record("POST %s (%d bytes)" % (self.path, len(body)))
        path = self.path.split("?")[0]
        if path != "/v1/chat/completions":
            return self._reply(404, {"error": {"message": "not found: %s" % path}})
        chat = OPT["chat"] or ("500" if OPT["mode"] == "health-flap" else "ok")
        if chat == "hang" or OPT["mode"] == "hang":
            return self._hang()
        if chat == "500":
            return self._reply(500, {"error": {"message": "stub 500 as requested"}})
        content = json.dumps({
            "title": OPT["title"],
            "plot": OPT["plot"],
            "tags": list(OPT["tags"]),
        }, ensure_ascii=False)
        return self._reply(200, {
            "id": "chatcmpl-stub",
            "object": "chat.completion",
            "model": OPT.get("model", "stub-model"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="ok",
                    choices=["ok", "exit", "hang", "health-flap"])
    ap.add_argument("--chat", default=None, choices=["ok", "500", "hang"])
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--title", default=AI_DEFAULT_TITLE)
    ap.add_argument("--plot", default=AI_DEFAULT_PLOT)
    ap.add_argument("--tags", default=",".join(AI_DEFAULT_TAGS))
    ap.add_argument("--model", default="stub-model")
    ap.add_argument("--request-log", default=None)
    args = ap.parse_args()

    OPT.update(mode=args.mode, chat=args.chat, title=args.title,
               plot=args.plot, tags=[t for t in args.tags.split(",") if t],
               request_log=args.request_log, model=args.model)

    if args.mode == "exit":
        log_line("exit mode：立即退出（模拟 llama-server 秒退）")
        sys.stdout.flush()
        time.sleep(0.05)
        os._exit(1)

    try:
        srv = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as e:
        log_line("bind %s:%d 失败: %s" % (args.host, args.port, e))
        sys.exit(2)
    log_line("listening http://%s:%d (mode=%s chat=%s)"
             % (args.host, args.port, args.mode, OPT["chat"] or "ok"))
    srv.serve_forever()


if __name__ == "__main__":
    main()
