//! 子进程基础设施：注册表 + 可取消运行（Python `batch_rename/subprocess_registry.py` 与 `video.run_subprocess_with_cancel` 对位）。

use std::collections::HashMap;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::env::CREATE_NO_WINDOW;
pub use crate::similarity::AtomicCancel;
pub use crate::similarity::CancelFlag;

/// 注册表条目键：Arc 指针地址（身份标识，Python 对位把 Popen 对象放 set）
pub type RegistryKey = usize;

/// `run_subprocess_with_cancel` 的返回类型：(退出码, stdout, stderr)。
/// 取消/超时为 `(None, None, None)`；非零退出码不视为运行失败，由调用方判定。
pub type SubprocessOutput = (Option<i32>, Option<Vec<u8>>, Option<Vec<u8>>);

fn registry() -> &'static Mutex<HashMap<RegistryKey, Arc<Mutex<Child>>>> {
    static REG: OnceLock<Mutex<HashMap<RegistryKey, Arc<Mutex<Child>>>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

/// 句柄入库并挂入 Job Object（kill-on-close 兜底）；spawn 成功后立即调用。
pub fn register_subprocess(child: &Arc<Mutex<Child>>) -> RegistryKey {
    let key = Arc::as_ptr(child) as RegistryKey;
    registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, child.clone());
    // Python 对位：挂入 Windows Job Object（kill-on-close 兜底），失败静默降级
    let pid = child.lock().unwrap_or_else(|e| e.into_inner()).id();
    if crate::job_object::init_job_object() {
        let _ = crate::job_object::assign_process(pid);
    }
    key
}

pub fn unregister_subprocess(key: RegistryKey) {
    registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
}

/// 终止所有活跃子进程。只清除已终止的条目，避免抹掉并发新注册的进程。
pub fn terminate_all_subprocesses(timeout: f64) {
    let procs: Vec<Arc<Mutex<Child>>> = {
        let reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        reg.values().cloned().collect()
    };
    for p in &procs {
        let mut c = p.lock().unwrap_or_else(|e| e.into_inner());
        if c.try_wait().map(|s| s.is_none()).unwrap_or(false) {
            // Windows：terminate==kill
            if let Err(e) = c.kill() {
                eprintln!("[subprocess_registry] kill 失败: {e}");
            }
        }
    }
    let deadline = Instant::now() + Duration::from_secs_f64(timeout.max(0.0));
    for p in &procs {
        loop {
            let done = {
                let mut c = p.lock().unwrap_or_else(|e| e.into_inner());
                match c.try_wait() {
                    Ok(Some(_)) | Err(_) => true,
                    Ok(None) => false,
                }
            };
            if done || Instant::now() > deadline {
                if !done {
                    let mut c = p.lock().unwrap_or_else(|e| e.into_inner());
                    if let Err(e) = c.kill() {
                        eprintln!("[subprocess_registry] kill 失败: {e}");
                    }
                }
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
    }
    let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    for p in &procs {
        let key = Arc::as_ptr(p) as RegistryKey;
        reg.remove(&key);
    }
}

/// 运行子进程，支持 cancel 提前取消：取消/超时返回 `(None, None)`；spawn 失败 → Err（Python FileNotFoundError 上传播）。
pub fn run_subprocess_with_cancel(
    cmd: &[String],
    timeout: f64,
    cancel: &dyn CancelFlag,
) -> Result<SubprocessOutput, String> {
    let (prog, args) = cmd.split_first().ok_or("empty command")?;
    let mut command = Command::new(prog);
    command
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = command.spawn().map_err(|e| e.to_string())?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let out_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stdout_pipe {
            let _ = std::io::Read::read_to_end(&mut p, &mut buf);
        }
        buf
    });
    let err_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stderr_pipe {
            let _ = std::io::Read::read_to_end(&mut p, &mut buf);
        }
        buf
    });
    let child = Arc::new(Mutex::new(child));
    let key = register_subprocess(&child);

    let deadline = Instant::now() + Duration::from_secs_f64(timeout);
    let mut poll = Duration::from_millis(10);
    loop {
        if cancel.is_cancelled() || Instant::now() > deadline {
            {
                let mut c = child.lock().unwrap_or_else(|e| e.into_inner());
                let _ = c.kill(); // Python terminate 对位（Windows 一步强杀）
            }
            // Python communicate(timeout=2) 对位
            let grace = Instant::now() + Duration::from_secs(2);
            loop {
                let exited = {
                    let mut c = child.lock().unwrap_or_else(|e| e.into_inner());
                    match c.try_wait() {
                        Ok(Some(_)) | Err(_) => true,
                        Ok(None) => false,
                    }
                };
                if exited || Instant::now() > grace {
                    if !exited {
                        let mut c = child.lock().unwrap_or_else(|e| e.into_inner());
                        let _ = c.kill();
                    }
                    break;
                }
                thread::sleep(Duration::from_millis(50));
            }
            unregister_subprocess(key);
            // 读线程不 join（Python communicate 的内部线程同样泄漏到管道 EOF）
            return Ok((None, None, None));
        }
        let status = {
            let mut c = child.lock().unwrap_or_else(|e| e.into_inner());
            match c.try_wait() {
                Ok(Some(status)) => Some(status),
                _ => None,
            }
        };
        if let Some(status) = status {
            unregister_subprocess(key);
            let out = out_handle.join().unwrap_or_default();
            let err = err_handle.join().unwrap_or_default();
            return Ok((status.code(), Some(out), Some(err)));
        }
        // Python 对位固定 0.1s 轮询；此处 10ms 起步指数退避封顶 50ms，避免每进程平均多等 ~50ms
        thread::sleep(poll);
        poll = (poll * 2).min(Duration::from_millis(50));
    }
}

/// 子进程运行 seam：video.rs 全部子进程调用经此注入（测试 mock 对位 Python `mock.patch.object(video_mod, "run_subprocess_with_cancel")`）。
pub trait SubprocessRunner: Send + Sync {
    fn run(
        &self,
        cmd: &[String],
        timeout: f64,
        cancel: &dyn CancelFlag,
    ) -> Result<SubprocessOutput, String>;
}

/// 真实实现：调 [`run_subprocess_with_cancel`]。
pub struct RealSubprocessRunner;

impl SubprocessRunner for RealSubprocessRunner {
    fn run(
        &self,
        cmd: &[String],
        timeout: f64,
        cancel: &dyn CancelFlag,
    ) -> Result<SubprocessOutput, String> {
        run_subprocess_with_cancel(cmd, timeout, cancel)
    }
}
