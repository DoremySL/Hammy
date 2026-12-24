"""GUI 共享任务互斥锁与取消事件（GPU 任务与模块安装共用）。"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator

gpu_task_lock = threading.Lock()
install_lock = threading.Lock()
gpu_stop_event = threading.Event()
install_stop_event = threading.Event()


@contextmanager
def install_slot(clear_stop: bool = True) -> Iterator[bool]:
    """安装互斥槽：yield False 表示已有任务占用。"""
    if not install_lock.acquire(blocking=False):
        yield False
        return
    if clear_stop:
        install_stop_event.clear()
    try:
        yield True
    finally:
        if clear_stop:
            install_stop_event.clear()
        install_lock.release()


@contextmanager
def gpu_task_slot() -> Iterator[bool]:
    """GPU 任务互斥槽：yield False 表示已有任务占用；退出自动清理取消事件。"""
    if not gpu_task_lock.acquire(blocking=False):
        yield False
        return
    gpu_stop_event.clear()
    try:
        yield True
    finally:
        gpu_stop_event.clear()
        gpu_task_lock.release()
