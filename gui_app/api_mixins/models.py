"""模型搜索与下载 API（HF-Mirror / ModelScope 双源）。"""
from __future__ import annotations

from typing import Any, Dict, List

from ..js_push import js_pusher


def _norm_source(source: str) -> str:
    s = (source or "").strip().lower()
    if s not in ("hf", "ms"):
        raise ValueError(f"不支持的模型源: {source}")
    return s


class ModelDownloadMixin:
    """模型搜索与下载相关 API。source: 'hf'（hf-mirror.com）| 'ms'（modelscope.cn）。"""

    def model_search(self, source: str = "hf", keyword: str = "",
                     sort: str = "trendingScore", limit: int = 20,
                     cursor: str = "") -> Dict[str, Any]:
        """搜索模型仓库。cursor: 上一页的 next_cursor，空串为第一页。"""
        from .. import models_downloader
        try:
            src = _norm_source(source)
            results, next_cursor = models_downloader.api_search_models(
                src, keyword, sort=sort, limit=limit, cursor=cursor)
            return {"ok": True, "source": src, "results": results,
                    "next_cursor": next_cursor or "",
                    "has_more": bool(next_cursor) and bool(results)}
        except Exception as e:
            return {"ok": False, "error": f"搜索失败: {e}"}

    def model_open_repo(self, source: str = "hf", repo_id: str = "") -> Dict[str, Any]:
        """用默认浏览器打开仓库页面（查看模型介绍）。"""
        import webbrowser
        from .. import models_downloader
        if not models_downloader.is_safe_relpath(repo_id):
            return {"ok": False, "error": "仓库名不合法"}
        try:
            url = models_downloader.repo_page_url(_norm_source(source), repo_id)
        except Exception as e:
            return {"ok": False, "error": str(e)}
        try:
            if not webbrowser.open(url):
                return {"ok": False, "error": "打开浏览器失败"}
            return {"ok": True, "url": url}
        except Exception as e:
            return {"ok": False, "error": f"打开浏览器失败: {e}"}

    def model_repo_files(self, source: str = "hf", repo_id: str = "") -> Dict[str, Any]:
        """获取仓库文件列表并按 gguf / mmproj 分类。"""
        from .. import models_downloader
        from ..llama_cpp import get_models_dir
        try:
            src = _norm_source(source)
            files = models_downloader.api_list_files(src, repo_id)
            classified = models_downloader.classify_files(files)
            return {"ok": True, "source": src, "repo_id": repo_id,
                    "gguf": classified["gguf"], "mmproj": classified["mmproj"],
                    "models_dir": str(get_models_dir())}
        except Exception as e:
            return {"ok": False, "error": f"获取文件列表失败: {e}"}

    def model_download(self, source: str = "hf", repo_id: str = "",
                       files: List[str] = None) -> Dict[str, Any]:
        """下载勾选的模型文件到模型文件夹（作者/仓库名两级目录）。"""
        from .. import models_downloader
        from ..llama_cpp import get_models_dir
        from .experimental import _install_slot

        files = files or []
        if not repo_id:
            return {"ok": False, "error": "未指定仓库"}
        if not files:
            return {"ok": False, "error": "未选择任何文件"}
        with _install_slot(clear_stop=False) as ok:
            if not ok:
                return {"ok": False, "busy": True, "error": "已有模块正在安装，请等待完成后再试"}
            if not models_downloader.begin_download():
                return {"ok": False, "busy": True, "error": "已有下载任务进行中，请稍后再试"}

            def _log(msg: str):
                js_pusher.push("appendLog", msg, "info")

            def _progress(ev: Dict[str, Any]):
                js_pusher.push("hfDownloadProgress", ev)

            result: Dict[str, Any] = {}
            try:
                result = models_downloader.download_files(
                    _norm_source(source), repo_id, files, str(get_models_dir()),
                    log_fn=_log, progress_cb=_progress,
                    cancel_event=models_downloader.get_cancel_event())
            except Exception as e:
                result = {"ok": False, "error": f"下载过程异常: {e}"}
            finally:
                js_pusher.push("hfDownloadDone", result)
                models_downloader.end_download()
            return result

    def model_cancel_download(self) -> Dict[str, Any]:
        """请求取消当前下载（立即返回，下载线程在下一个分块处中断）。"""
        from .. import models_downloader
        models_downloader.set_cancel()
        return {"ok": True}
