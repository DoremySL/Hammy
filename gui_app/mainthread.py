"""把阻塞 UI 调用（文件对话框）封送到 WinForms 主线程。"""
from __future__ import annotations

from typing import Callable, TypeVar

T = TypeVar("T")


def run_on_ui_thread(fn: Callable[[], T]) -> T:
    """在 WinForms 主线程上同步执行 fn，返回其结果；异常向上抛。"""
    from System import Action
    from System.Windows.Forms import Application

    forms = Application.OpenForms
    if forms is None or forms.Count == 0:
        raise RuntimeError("WinForms 主窗体不可用")

    box: dict = {}

    def _run():
        try:
            box["v"] = fn()
        except Exception as e:
            box["e"] = e

    forms[0].Invoke(Action(_run))
    if "e" in box:
        raise box["e"]
    return box.get("v")
