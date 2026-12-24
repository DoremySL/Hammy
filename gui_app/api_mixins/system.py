"""文件/文件夹选择对话框、资源管理器联动与 workspace 维护。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from batch_rename.env import SUBPROCESS_KWARGS
from ..workspace_service import clear_workspace_cache, prune_missing_history, workspace_stats
from ..env import APP_ROOT, VIDEO_FILTER_WINFORMS, open_browser_url


def dialog_type(kind: str):
    """pywebview 6.x 文件对话框枚举；kind ∈ open/folder/save。"""
    import webview
    dlg = webview.FileDialog
    return {"open": dlg.OPEN, "folder": dlg.FOLDER, "save": dlg.SAVE}[kind]


class SystemMixin:
    """系统工具与 workspace 维护相关 API。"""

    # ── 对话框目录记忆 ──

    def _initial_dir(self) -> str:
        """返回有效的对话框初始目录。"""
        if self._last_dir:
            try:
                if Path(self._last_dir).is_dir():
                    return self._last_dir
            except OSError:
                pass
        return str(APP_ROOT)

    def _remember_dir(self, paths: List[str], is_folder: bool = False) -> None:
        """记住所选路径所在目录，作为下次对话框的初始位置。"""
        if not paths:
            return
        try:
            p = Path(paths[0])
            target = p if (is_folder and p.is_dir()) else p.parent
            if target.is_dir():
                self._last_dir = str(target)
        except OSError:
            pass

    # ── 文件选择对话框 ──

    def _invoke_dialog(self, dialog_type, **dialog_kwargs) -> list:
        """在 UI 线程调用 pywebview 文件对话框，返回归一化路径列表；取消返回 []，异常向上抛。"""
        from ..mainthread import run_on_ui_thread

        def _do():
            return self._window.create_file_dialog(
                dialog_type, directory=self._initial_dir(), **dialog_kwargs)

        result = run_on_ui_thread(_do)
        if not result:
            return []
        if isinstance(result, str):
            return [result]
        return list(result)

    def _pick_dialog(self, dialog_type, is_folder: bool = False, **dialog_kwargs) -> list:
        """通用文件/文件夹选择对话框。"""
        result = self._invoke_dialog(dialog_type, allow_multiple=True, **dialog_kwargs)
        if result:
            self._remember_dir(result, is_folder=is_folder)
        return result

    def pick_files(self) -> List[str]:
        """打开文件选择对话框。"""
        return self._pick_dialog(
            dialog_type("open"),
            file_types=(VIDEO_FILTER_WINFORMS,),
        )

    def pick_folders(self) -> List[str]:
        """打开文件夹选择对话框。"""
        return self._pick_dialog(dialog_type("folder"), is_folder=True)

    # ── 系统工具 ──

    def open_in_explorer(self, path: str) -> Dict[str, Any]:
        """在资源管理器中打开文件位置并选中。"""
        import subprocess
        try:
            # 引号只包路径，整串引号会使 explorer 解析不出 /select
            subprocess.Popen(f'explorer /select,"{path}"', **SUBPROCESS_KWARGS)
            return {"ok": True}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def open_bing_search(self, query: str) -> Dict[str, Any]:
        """系统浏览器打开 Bing 搜索（详情页标签右键菜单用）。"""
        from urllib.parse import quote
        r = open_browser_url(f"https://bing.com/search?q={quote(query)}")
        return {"ok": True} if r.get("ok") else r

    # ── 原生标题栏配色（随应用主题）──

    def set_titlebar_dark(self, dark: bool) -> Dict[str, Any]:
        """同步原生标题栏明暗，与应用内部主题一致。"""
        try:
            import ctypes
            from ctypes import wintypes
            window = self._window
            form = getattr(window, "native", None) if window else None
            if form is None:
                return {"ok": False, "error": "window native form unavailable"}
            hwnd = int(form.Handle.ToInt64())
            value = 1 if dark else 0
            DwmSetWindowAttribute = ctypes.windll.dwmapi.DwmSetWindowAttribute
            DwmSetWindowAttribute.argtypes = [
                wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
            ]
            DwmSetWindowAttribute.restype = ctypes.c_long
            DwmSetWindowAttribute(hwnd, 20, ctypes.byref(ctypes.c_int(value)), 4)
            return {"ok": True}
        except Exception as e:
            # 配色失败不阻断主题切换
            return {"ok": False, "error": str(e)}

    # ── workspace 维护 ──

    def get_workspace_stats(self) -> Dict[str, Any]:
        """返回 workspace 统计（缓存清理页打开时才计算）。"""
        return workspace_stats()

    def prune_history(self) -> Dict[str, Any]:
        """清理 history 中磁盘上已不存在的记录，同时清除对应的缩略图/NFO 缓存。"""
        result = prune_missing_history()
        return {"ok": True, **result}

    def clear_workspace(self, clear_history: bool = True,
                        clear_thumbs: bool = True,
                        clear_manifest: bool = False,
                        clear_probe: bool = False,
                        clear_similar: bool = False) -> Dict[str, Any]:
        """清除全部缓存（history + thumbnails），可选清源清单/探针缓存/去重缓存。"""
        return clear_workspace_cache(
            clear_history=clear_history,
            clear_thumbs=clear_thumbs,
            clear_manifest=clear_manifest,
            clear_probe=clear_probe,
            clear_similar=clear_similar,
        )
