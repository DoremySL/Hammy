"""批处理管线启动/停止与 AI 连接检测。"""
from __future__ import annotations

import threading
from typing import Any, Dict, List

from .. import config_store, discovery, runner
from ..js_push import js_pusher


# ── AI 连接检测（模块级辅助函数） ──


def _check_ai_connection_impl() -> Dict[str, Any]:
    """实际检测函数：尝试 list models + 轻量推理。"""
    try:
        from batch_rename.dependencies import AIClientBindings, DependencyError
        cfg = config_store.load_config()
        ai = cfg.get("ai", {})

        # 本地推理集成：激活时检测指向本地服务
        from ..llama_integration import ai_override
        ov = ai_override()
        if ov:
            ai = {**ai, **ov}

        b = AIClientBindings()
        try:
            b.load()
        except DependencyError:
            return {"ok": False, "message": "openai 库未安装"}

        base_url = ai["base_url"]
        client = b.OpenAI(api_key=ai["api_key"], base_url=base_url)
        try:
            client.models.list(timeout=8)
            return {"ok": True, "message": "AI 服务已连接", "kind": "ok", "base_url": base_url}
        except Exception as e:
            sc = getattr(e, "status_code", None)
            if sc not in (404, 405, 501):
                r = _classify_conn_err(e, base_url)
                r["base_url"] = base_url
                return r
            try:
                client.chat.completions.create(
                    model=ai["model"],
                    messages=[{"role": "user", "content": "1"}],
                    max_tokens=1, timeout=15,
                )
                return {"ok": True, "message": "AI 服务已连接（轻量推理通过）", "kind": "ok", "base_url": base_url}
            except Exception as e2:
                r = _classify_conn_err(e2, base_url)
                r["base_url"] = base_url
                return r
        finally:
            client.close()
    except Exception as e:
        return {"ok": False, "message": f"检测异常: {e}", "kind": "other", "base_url": ""}


def _classify_conn_err(e: Exception, base_url: str) -> Dict[str, Any]:
    """分类连接错误，给出友好提示。"""
    sc = getattr(e, "status_code", None)
    if sc is not None:
        if sc in (401, 403):
            return {"ok": False, "message": f"认证失败 ({sc})，请检查 api_key", "kind": "auth"}
        if sc == 404:
            return {"ok": False, "message": f"端点不存在 ({sc})，请检查 base_url", "kind": "url"}
        if 500 <= sc < 600:
            return {"ok": False, "message": f"服务器错误 ({sc})", "kind": "server"}
        return {"ok": False, "message": f"API 错误 ({sc})", "kind": "api"}
    cls_name = type(e).__name__
    if cls_name == "APIConnectionError":
        return {"ok": False, "message": f"无法连接服务器: {base_url}", "kind": "conn"}
    if cls_name == "APITimeoutError":
        return {"ok": False, "message": "连接超时", "kind": "timeout"}
    return {"ok": False, "message": str(e)[:120], "kind": "other"}


# ── Mixin ──


class ProcessingMixin:
    """批处理管线控制 + AI 连接检测。"""

    # pywebview 桥接每次调用新开线程，检查+创建须整体临界，防双击起双管线
    _process_lock = threading.Lock()
    # 连接检测串行化，防重复点击堆积
    _check_conn_lock = threading.Lock()

    # ── 处理 ──

    def process(self, paths: List[str]) -> Dict[str, Any]:
        """启动批量处理。"""
        with self._process_lock:
            if self._runner and self._runner.is_running:
                return {"ok": False, "error": "已有自动重命名任务在运行"}
            self._runner = runner.PipelineRunner()

            def _on_log(level: str, line: str):
                js_pusher.push("appendLog", line, level)

            def _on_progress(cur: int, tot: int):
                js_pusher.push("setProgress", cur, tot)

            def _on_file_done(entry: Dict[str, Any]):
                js_pusher.push("onFileDone", entry)

            def _on_done(summary: Dict[str, Any]):
                # 完成后重新扫描，推送更新后的列表
                try:
                    result = discovery.scan_all()
                    js_pusher.push("onProcessDone", summary, result)
                except Exception as e:
                    js_pusher.push("onProcessDone", summary, {"error": str(e)})

            # llama 集成：启动计划一次解析，就绪门在 AI 阶段前
            from ..llama_integration import is_active as llama_integration_active
            plan = self.llama_launch_plan() if llama_integration_active() else None

            return self._runner.run(
                paths=paths,
                on_log=_on_log,
                on_progress=_on_progress,
                on_file_done=_on_file_done,
                on_done=_on_done,
                llama_ensure=(lambda stop: self.llama_start_and_wait(plan, stop))
                             if plan else None,
                llama_override=plan["override"] if plan else None,
            )

    def stop(self) -> Dict[str, Any]:
        if self._runner and self._runner.is_running:
            self._runner.stop()
            return {"ok": True}
        return {"ok": False, "error": "无运行中的任务"}

    # ── AI 连接检测 ──

    def check_connection(self) -> Dict[str, Any]:
        with self._check_conn_lock:
            return _check_ai_connection_impl()
