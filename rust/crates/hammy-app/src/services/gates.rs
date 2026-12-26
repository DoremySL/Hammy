//! gates — 扩展模块共享的进程级门（Python experimental.py 模块级全局对位）。

use std::sync::{Arc, Mutex, OnceLock};

use hammy_engine::similarity::AtomicCancel;
use hammy_infra::downloader::DownloadManager;

struct Gates {
    install_lock: Mutex<()>,
    install_stop: Arc<AtomicCancel>,
    gpu_task_lock: Mutex<()>,
    gpu_stop: Arc<AtomicCancel>,
}

fn gates() -> &'static Gates {
    static GATES: OnceLock<Gates> = OnceLock::new();
    GATES.get_or_init(|| Gates {
        install_lock: Mutex::new(()),
        install_stop: Arc::new(AtomicCancel::new()),
        gpu_task_lock: Mutex::new(()),
        gpu_stop: Arc::new(AtomicCancel::new()),
    })
}

/// 安装任务 RAII 守卫：持锁并在 Drop 时自动重置 install_stop。
pub struct InstallGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl Drop for InstallGuard {
    fn drop(&mut self) {
        install_stop().reset();
    }
}

/// GPU 任务 RAII 守卫：持锁并在 Drop 时自动重置 gpu_stop。
pub struct GpuTaskGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl Drop for GpuTaskGuard {
    fn drop(&mut self) {
        gpu_stop().reset();
    }
}

fn try_lock_recover(lock: &'static Mutex<()>) -> Option<std::sync::MutexGuard<'static, ()>> {
    match lock.try_lock() {
        Ok(g) => Some(g),
        Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// 非阻塞获取安装锁（`acquire(blocking=False)`）；None = 已被占用。
pub fn try_install_lock() -> Option<std::sync::MutexGuard<'static, ()>> {
    try_lock_recover(&gates().install_lock)
}

/// 非阻塞获取安装锁并重置取消标志；Drop 时自动重置取消标志。
pub fn acquire_install_guard() -> Option<InstallGuard> {
    let g = try_lock_recover(&gates().install_lock)?;
    install_stop().reset();
    Some(InstallGuard(g))
}

/// 安装锁是否被占用（Python `_install_lock.locked()`）。
pub fn install_running() -> bool {
    try_lock_recover(&gates().install_lock).is_none()
}

pub fn install_stop() -> &'static Arc<AtomicCancel> {
    &gates().install_stop
}

/// 非阻塞获取 GPU 任务锁；None = 已被占用。
pub fn try_gpu_task_lock() -> Option<std::sync::MutexGuard<'static, ()>> {
    try_lock_recover(&gates().gpu_task_lock)
}

/// 非阻塞获取 GPU 任务锁并重置取消标志；Drop 时自动重置取消标志。
pub fn acquire_gpu_guard() -> Option<GpuTaskGuard> {
    let g = try_lock_recover(&gates().gpu_task_lock)?;
    gpu_stop().reset();
    Some(GpuTaskGuard(g))
}

/// GPU 任务锁是否被占用（Python `_gpu_task_lock.locked()`）。
pub fn gpu_task_running() -> bool {
    try_lock_recover(&gates().gpu_task_lock).is_none()
}

pub fn gpu_stop() -> &'static Arc<AtomicCancel> {
    &gates().gpu_stop
}

/// 下载取消控制单例（Python `models_downloader` 模块级 `_dl_cancel` 对位）。
pub fn download_controls() -> &'static DownloadManager {
    static CONTROLS: OnceLock<DownloadManager> = OnceLock::new();
    CONTROLS.get_or_init(DownloadManager::new)
}
