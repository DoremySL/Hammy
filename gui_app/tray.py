"""最小化隐藏到系统托盘（pystray）。"""
from __future__ import annotations

import sys
import threading

import pystray

_WINDOW_TITLE = "Hammy"

_icon = None
_u32 = None


def _user32():
    global _u32
    if _u32 is None:
        import ctypes
        u32 = ctypes.WinDLL("user32")
        u32.FindWindowW.restype = ctypes.c_void_p
        u32.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
        u32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
        u32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
        _u32 = u32
    return _u32


def _find_hwnd() -> int | None:
    try:
        return _user32().FindWindowW(None, _WINDOW_TITLE) or None
    except Exception:
        return None


def _load_icon_image():
    """加载托盘图标 ui/hammy.ico。"""
    from PIL import Image
    from .env import APP_ROOT
    return Image.open(APP_ROOT / "ui" / "hammy.ico").convert("RGBA")


def start_tray(window) -> bool:
    """启动系统托盘。"""
    global _icon
    if _icon is not None:
        return True
    img = _load_icon_image()
    u32 = _user32()

    def _show_window():
        try:
            window.show()
        except Exception:
            pass
        hwnd = _find_hwnd()
        if hwnd:
            u32.ShowWindow(hwnd, 9)  # SW_RESTORE
            u32.SetForegroundWindow(hwnd)

    def _hide_window():
        try:
            window.hide()
        except Exception:
            pass
        hwnd = _find_hwnd()
        if hwnd:
            u32.ShowWindow(hwnd, 0)  # SW_HIDE

    def _on_minimize(*_a):
        _hide_window()

    def _on_show(_icon=None, _item=None):
        _show_window()

    def _on_quit(_icon=None, _item=None):
        stop_tray()
        try:
            window.destroy()
        except Exception as e:
            sys.stderr.write(f"[tray] destroy 失败: {e}\n")

    menu = pystray.Menu(
        pystray.MenuItem("显示", _on_show, default=True),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("退出", _on_quit),
    )
    _icon = pystray.Icon(_WINDOW_TITLE, img, _WINDOW_TITLE, menu)
    window.events.minimized += _on_minimize
    window.events.closed += lambda *_a: stop_tray()
    threading.Thread(target=_icon.run, name="tray-icon", daemon=True).start()
    return True


def stop_tray():
    """移除托盘图标（幂等）。"""
    global _icon
    icon, _icon = _icon, None
    if icon is not None:
        try:
            icon.stop()
        except Exception:
            pass
