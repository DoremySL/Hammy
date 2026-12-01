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

/// 非阻塞获取安装锁（`acquire(blocking=False)`）；None = 已被占用。
pub fn try_install_lock() -> Option<std::sync::MutexGuard<'static, ()>> {
    gates().install_lock.try_lock().ok()
}

/// 安装锁是否被占用（Python `_install_lock.locked()`）。
pub fn install_running() -> bool {
    gates().install_lock.try_lock().is_err()
}

pub fn install_stop() -> &'static Arc<AtomicCancel> {
    &gates().install_stop
}

/// 非阻塞获取 GPU 任务锁；None = 已被占用。
pub fn try_gpu_task_lock() -> Option<std::sync::MutexGuard<'static, ()>> {
    gates().gpu_task_lock.try_lock().ok()
}

/// GPU 任务锁是否被占用（Python `_gpu_task_lock.locked()`）。
pub fn gpu_task_running() -> bool {
    gates().gpu_task_lock.try_lock().is_err()
}

pub fn gpu_stop() -> &'static Arc<AtomicCancel> {
    &gates().gpu_stop
}

/// 下载取消控制单例（Python `models_downloader` 模块级 `_dl_cancel` 对位）。
pub fn download_controls() -> &'static DownloadManager {
    static CONTROLS: OnceLock<DownloadManager> = OnceLock::new();
    CONTROLS.get_or_init(DownloadManager::new)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hammy_engine::similarity::CancelFlag;

    #[test]
    fn install_lock_try_and_running() {
        let g = try_install_lock();
        assert!(g.is_some());
        assert!(install_running());
        assert!(try_install_lock().is_none());
        drop(g);
        assert!(!install_running());
    }

    #[test]
    fn gpu_lock_and_stop_flags() {
        let g = try_gpu_task_lock();
        assert!(g.is_some());
        assert!(gpu_task_running());
        drop(g);
        assert!(!gpu_stop().is_cancelled());
        gpu_stop().cancel();
        assert!(gpu_stop().is_cancelled());
        gpu_stop().reset();
        assert!(!gpu_stop().is_cancelled());
    }

    #[test]
    fn download_controls_singleton() {
        let a = download_controls();
        let b = download_controls();
        assert!(std::ptr::eq(a, b));
        // set_cancel 后 get_cancel_event 反映取消（Python set_cancel 语义）
        a.set_cancel();
        assert!(a.get_cancel_event().is_cancelled());
        a.get_cancel_event().reset();
        assert!(!a.get_cancel_event().is_cancelled());
    }
}
