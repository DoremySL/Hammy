//! Windows Job Object：程序以任意方式退出时由内核自动终止全部子进程（Python `batch_rename/job_object.py` 对位）。

use std::sync::Mutex;
use std::sync::OnceLock;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JobObjectExtendedLimitInformation, SetInformationJobObject,
};
use windows_sys::Win32::System::Threading::{
    OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SET_QUOTA, PROCESS_TERMINATE,
};

const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;

/// HANDLE 包装：内核句柄为整数语义、无线程亲和性，仅在本模块单例锁内存取。
#[derive(Clone, Copy)]
struct JobHandle(HANDLE);
// SAFETY：HANDLE 是不透明的内核句柄整数值，本模块对它的全部访问都在 Mutex 锁内。
unsafe impl Send for JobHandle {}
unsafe impl Sync for JobHandle {}

struct JobState {
    handle: Option<JobHandle>,
    init_failed: bool,
}

fn job_state() -> &'static Mutex<JobState> {
    static S: OnceLock<Mutex<JobState>> = OnceLock::new();
    S.get_or_init(|| {
        Mutex::new(JobState {
            handle: None,
            init_failed: false,
        })
    })
}

/// 创建作业对象（进程内只需一次，线程安全双检锁）。失败返回 false（粘性）。
pub fn init_job_object() -> bool {
    {
        let s = job_state().lock().unwrap_or_else(|e| e.into_inner());
        if s.handle.is_some() || s.init_failed {
            return s.handle.is_some();
        }
    }
    let mut s = job_state().lock().unwrap_or_else(|e| e.into_inner());
    if s.handle.is_some() || s.init_failed {
        return s.handle.is_some();
    }
    // SAFETY：CreateJobObjectW 两个参数均可为 NULL；返回的 HANDLE 由本模块独占管理。
    let h = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    if h.is_null() {
        eprintln!(
            "[job_object] 初始化失败: {}",
            std::io::Error::last_os_error()
        );
        s.init_failed = true;
        return false;
    }
    let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    // SAFETY：h 为本模块创建的有效 HANDLE；info 类别与大小匹配。
    let ok = unsafe {
        SetInformationJobObject(
            h,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const core::ffi::c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    };
    if ok == 0 {
        // SAFETY：h 由 CreateJobObjectW 返回，尚未托管，需立即关闭防泄漏
        unsafe { CloseHandle(h) };
        eprintln!(
            "[job_object] 初始化失败: {}",
            std::io::Error::last_os_error()
        );
        s.init_failed = true;
        return false;
    }
    s.handle = Some(JobHandle(h));
    true
}

/// 把已创建的进程加入作业对象。失败时记录 stderr 并返回 false。
pub fn assign_process(pid: u32) -> bool {
    let handle = {
        let s = job_state().lock().unwrap_or_else(|e| e.into_inner());
        match s.handle {
            Some(JobHandle(h)) => h,
            None => return false,
        }
    };
    const ACCESS: u32 = PROCESS_SET_QUOTA | PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION;
    // SAFETY：pid 来自已 spawn 的子进程；只请求文档要求的访问位，返回句柄赋值后立即 CloseHandle。
    let h = unsafe { OpenProcess(ACCESS, 0, pid) };
    if h.is_null() {
        eprintln!(
            "[job_object] 绑定进程失败 (pid={pid}): {}",
            std::io::Error::last_os_error()
        );
        return false;
    }
    // SAFETY：hJob 为本模块托管的作业对象，hProcess 为刚打开的有效进程句柄。
    let ok = unsafe { AssignProcessToJobObject(handle, h) };
    if ok == 0 {
        eprintln!(
            "[job_object] 绑定进程失败 (pid={pid}): {}",
            std::io::Error::last_os_error()
        );
    }
    // SAFETY：h 由 OpenProcess 返回，本作用域独占
    unsafe { CloseHandle(h) };
    ok != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Command, Stdio};

    #[test]
    fn init_idempotent_and_assign_via_registry() {
        assert!(init_job_object());
        assert!(init_job_object());
        let mut cmd = Command::new("cmd");
        cmd.args(["/c", "echo ok"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let child = cmd.spawn().unwrap();
        let child = std::sync::Arc::new(std::sync::Mutex::new(child));
        let key = crate::subprocess::register_subprocess(&child);
        let stop = crate::similarity::AtomicCancel::new();
        loop {
            let done = child.lock().unwrap().try_wait().unwrap();
            if done.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        crate::subprocess::unregister_subprocess(key);
        let _ = stop;
    }
}
