//! GPU 检测与 CUDA 档位推荐（Python gui_app/installer.py 检测部分对位）。

use std::process::{Command, Stdio};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

#[cfg(windows)]
use hammy_engine::env::CREATE_NO_WINDOW;
use regex::Regex;
use serde::Serialize;

// ═══ 结果结构 ═══════════════════════════════════════════════════

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct GpuInfo {
    pub has_nvidia: bool,
    pub gpu_name: String,
    pub driver_version: String,
    pub cuda_max: String,
}

// ═══ nvidia-smi seam ════════════════════════════════════════════

/// 一次 nvidia-smi 调用的输出（stdout 按 utf-8/replace 解码）。
#[derive(Debug, Clone)]
pub struct SmiOutput {
    pub code: i32,
    pub stdout: String,
}

/// nvidia-smi 子进程 seam（测试注入假输出，对位 Python mock Popen）。
pub trait NvidiaSmiRunner: Send + Sync {
    /// `args` 为空 = 裸 `nvidia-smi`（查表头）；`Err` = Python `except Exception` 分支。
    fn run(&self, args: &[&str], timeout_secs: f64) -> Result<SmiOutput, String>;
}

/// 真实实现：调 PATH 上的 nvidia-smi。
pub struct RealNvidiaSmiRunner;

impl NvidiaSmiRunner for RealNvidiaSmiRunner {
    fn run(&self, args: &[&str], timeout_secs: f64) -> Result<SmiOutput, String> {
        use std::io::Read;
        use std::thread;

        let mut cmd = Command::new("nvidia-smi");
        cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // Python 对位 SUBPROCESS_KWARGS["creationflags"] = CREATE_NO_WINDOW
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn().map_err(|e| e.to_string())?;
        let deadline = Instant::now() + Duration::from_secs_f64(timeout_secs);
        // stdout/stderr 读取线程（对位 communicate：先读后等，避免管道写满死锁）
        let stdout_pipe = child
            .stdout
            .take()
            .ok_or_else(|| "nvidia-smi: no stdout pipe".to_string())?;
        let stderr_pipe = child.stderr.take();
        let out_thread = thread::spawn(move || {
            let mut buf = Vec::new();
            let mut r = stdout_pipe;
            let _ = r.read_to_end(&mut buf);
            buf
        });
        let err_thread = thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut r) = stderr_pipe {
                let _ = r.read_to_end(&mut buf);
            }
            buf
        });
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    let out = out_thread.join().unwrap_or_default();
                    let _ = err_thread.join();
                    return Ok(SmiOutput {
                        code: status.code().unwrap_or(-1),
                        stdout: String::from_utf8_lossy(&out).into_owned(),
                    });
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        // Python TimeoutExpired 不杀进程（泄漏）；Rust 杀掉（结果等价）
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err("timeout".to_string());
                    }
                    thread::sleep(Duration::from_millis(25));
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(e.to_string());
                }
            }
        }
    }
}

// ═══ 检测主体 ═══════════════════════════════════════════════════

/// Python 对位 `detect_gpu`。
pub fn detect_gpu() -> GpuInfo {
    detect_gpu_with(&RealNvidiaSmiRunner)
}

static GPU_CACHE: LazyLock<Mutex<Option<GpuInfo>>> = LazyLock::new(|| Mutex::new(None));

/// Python 对位 `detect_gpu_cached`：进程生命周期缓存 GPU 检测结果。
pub fn detect_gpu_cached() -> GpuInfo {
    let mut cache = GPU_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    cache
        .get_or_insert_with(|| detect_gpu_with(&RealNvidiaSmiRunner))
        .clone()
}

/// [`detect_gpu`] 的测试 seam 版（对位 Python mock Popen）。
pub fn detect_gpu_with(runner: &dyn NvidiaSmiRunner) -> GpuInfo {
    let mut result = GpuInfo::default();
    let out = match runner.run(
        &[
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ],
        5.0,
    ) {
        Ok(o) => o,
        Err(_) => return result, // Python: except Exception → 默认 result
    };
    if out.code != 0 || out.stdout.trim().is_empty() {
        return result;
    }
    // Python: out.strip().splitlines()[0]
    let line = out
        .stdout
        .trim()
        .lines()
        .next()
        .unwrap_or_default()
        .to_string();
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.len() < 2 {
        return result;
    }
    result.has_nvidia = true;
    result.gpu_name = parts[0].to_string();
    result.driver_version = parts[1].to_string();
    result.cuda_max = query_cuda_version_with(runner);
    result
}

/// nvidia-smi 表头正则（中英两套 + 新版 UMD 变体，顺序即优先级；大小写敏感同 Python）。
static RE_CUDA_HEADERS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        // 新版 CUDA UMD Version: 13.3
        r"CUDA\s+UMD\s+Version\s*:?\s*([\d.]+)",
        // 英文 CUDA Version:
        r"CUDA\s+Version\s*:?\s*([\d.]+)",
        // 中文 CUDA 版本:
        r"CUDA\s*版本\s*:?\s*([\d.]+)",
    ]
    .iter()
    .map(|p| Regex::new(p).expect("static regex"))
    .collect()
});

/// Python 对位 `_query_cuda_version`（取不到回空串）。
pub fn query_cuda_version_with(runner: &dyn NvidiaSmiRunner) -> String {
    let Ok(out) = runner.run(&[], 5.0) else {
        return String::new();
    };
    if out.code != 0 {
        return String::new();
    }
    for re in RE_CUDA_HEADERS.iter() {
        if let Some(m) = re.captures(&out.stdout) {
            return m[1].to_string();
        }
    }
    String::new()
}

/// `'12.4'` → `[12, 4]`，任一段非整数 → `[0]`。
pub fn ver_tuple(v: &str) -> Vec<i64> {
    let parts: Option<Vec<i64>> = v.split('.').map(|x| x.trim().parse::<i64>().ok()).collect();
    parts.unwrap_or_else(|| vec![0])
}

/// 按 CUDA 驱动上限从候选列表挑出首个兼容项。
pub fn pick_cuda_version(cuda_max: &str, candidates: &[(&str, &str)]) -> Option<String> {
    if cuda_max.is_empty() {
        return None;
    }
    let cm = ver_tuple(cuda_max);
    for &(key, req) in candidates {
        if !req.is_empty() && ver_tuple(req) <= cm {
            return Some(key.to_string());
        }
    }
    None
}

// ═══ Tensor Core 判定 ═══════════════════════════════════════════

// 无 Tensor Core 的消费卡（Python `_NO_TENSOR_CORE_PAT`，re.I）
static RE_NO_TENSOR_CORE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)GTX\s*(9\d0|10\d0|16\d0)|MX\s*\d{3}").expect("static regex"));

/// Python 对位 `gpu_has_tensor_core`（GTX 9xx/10xx/16xx、MX 系列没有）。
pub fn gpu_has_tensor_core(gpu_name: &str) -> bool {
    !RE_NO_TENSOR_CORE.is_match(gpu_name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // ── 假 runner（对位 Python mock.patch subprocess.Popen）──

    struct FakeRunner {
        calls: AtomicUsize,
        query_out: Result<SmiOutput, String>, // --query-gpu=... 调用
        plain_out: Result<SmiOutput, String>, // 裸 nvidia-smi 调用
    }

    impl FakeRunner {
        fn ok(query: &str, plain: &str) -> Self {
            Self {
                calls: AtomicUsize::new(0),
                query_out: Ok(SmiOutput {
                    code: 0,
                    stdout: query.to_string(),
                }),
                plain_out: Ok(SmiOutput {
                    code: 0,
                    stdout: plain.to_string(),
                }),
            }
        }
    }

    impl NvidiaSmiRunner for FakeRunner {
        fn run(&self, args: &[&str], _timeout_secs: f64) -> Result<SmiOutput, String> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if args.is_empty() {
                self.plain_out.clone()
            } else {
                self.query_out.clone()
            }
        }
    }

    fn err() -> Result<SmiOutput, String> {
        Err("FileNotFoundError 对位".to_string())
    }

    // ── detect_gpu 主流程 ──

    #[test]
    fn detect_gpu_full_flow_and_multiline() {
        let fake = FakeRunner::ok(
            "NVIDIA GeForce RTX 4070, 580.88, 12288 MiB\nGPU B, 580.88, 24576 MiB\n",
            "\nCUDA UMD Version: 13.3\n+-------------+\n",
        );
        let g = detect_gpu_with(&fake);
        assert_eq!(fake.calls.load(Ordering::Relaxed), 2);
        assert!(g.has_nvidia);
        assert_eq!((g.gpu_name.as_str(), g.driver_version.as_str(), g.cuda_max.as_str()),
                   ("NVIDIA GeForce RTX 4070", "580.88", "13.3"));

        let two_parts = FakeRunner::ok("RTX 4070, 580.88", "CUDA Version: 13.3");
        let g2 = detect_gpu_with(&two_parts);
        assert!(g2.has_nvidia && g2.cuda_max == "13.3");
    }

    #[test]
    fn detect_gpu_fallbacks() {
        for (code, stdout) in [(1, "x, y, z MiB"), (0, "   \n  "), (0, "no driver info")] {
            let mut fake = FakeRunner::ok(stdout, "CUDA Version: 13.3");
            fake.query_out = Ok(SmiOutput { code, stdout: stdout.into() });
            assert_eq!(detect_gpu_with(&fake), GpuInfo::default());
        }
        let err_runner = FakeRunner { calls: AtomicUsize::new(0), query_out: err(), plain_out: err() };
        assert_eq!(detect_gpu_with(&err_runner), GpuInfo::default());
        assert_eq!(err_runner.calls.load(Ordering::Relaxed), 1);
    }

    // ── _query_cuda_version ──

    #[test]
    fn query_cuda_version_cases() {
        let r = |plain: &str| query_cuda_version_with(&FakeRunner::ok("q", plain));
        assert_eq!(r("\nCUDA UMD Version: 13.3\n"), "13.3");
        assert_eq!(r("\nCUDA Version: 12.6\n"), "12.6");
        assert_eq!(r("\nCUDA版本: 12.0\n"), "12.0"); // 中文：\s* 允许无空格
        assert_eq!(r("\nCUDA 版本: 12.0\n"), "12.0");
        assert_eq!(r("no version here"), "");
        // Python re 默认大小写敏感
        assert_eq!(r("cuda version: 12.0"), "");
    }

    #[test]
    fn query_cuda_version_nonzero_exit_and_error() {
        let mut fake = FakeRunner::ok("q", "CUDA Version: 13.3");
        fake.plain_out = Ok(SmiOutput {
            code: 9,
            stdout: "CUDA Version: 13.3".to_string(),
        });
        assert_eq!(query_cuda_version_with(&fake), "");
        let bad = FakeRunner {
            calls: AtomicUsize::new(0),
            query_out: err(),
            plain_out: err(),
        };
        assert_eq!(query_cuda_version_with(&bad), "");
    }

    // ── ver_tuple / pick_cuda_version / recommend_cuda ──

    #[test]
    fn ver_tuple_cases() {
        assert_eq!(ver_tuple("12.4"), vec![12, 4]);
        assert_eq!(ver_tuple("13"), vec![13]);
        assert_eq!(ver_tuple("12.4.1"), vec![12, 4, 1]);
        assert_eq!(ver_tuple("x"), vec![0]); // Python ValueError → (0,)
        assert_eq!(ver_tuple(""), vec![0]);
        assert_eq!(ver_tuple("12.x"), vec![0]);
        assert_eq!(ver_tuple(" 12 . 4 "), vec![12, 4]);
    }

    #[test]
    fn pick_cuda_version_cases() {
        let cands = &[("cu132", "13.2"), ("cu126", "12.6")];
        let pick = |cm: &str| pick_cuda_version(cm, cands);
        assert_eq!(pick(""), None);
        assert_eq!(pick("13.3").as_deref(), Some("cu132"));
        assert_eq!(pick("13.2").as_deref(), Some("cu132"));
        assert_eq!(pick("13.2.1").as_deref(), Some("cu132"));
        assert_eq!(pick("13.1").as_deref(), Some("cu126"));
        assert_eq!(pick("12.6").as_deref(), Some("cu126"));
        assert_eq!(pick("12.5").as_deref(), None);
        assert_eq!(pick("13").as_deref(), Some("cu126"));
        assert_eq!(pick("10.0").as_deref(), None);
    }

    // ── Tensor Core 判定 ──

    #[test]
    fn gpu_has_tensor_core_cases() {
        // 无 Tensor Core：GTX 9xx/10xx/16xx、MX 系列
        assert!(!gpu_has_tensor_core("NVIDIA GeForce GTX 1660"));
        assert!(!gpu_has_tensor_core("GeForce GTX1650")); // \s* 允许无空格
        assert!(!gpu_has_tensor_core("NVIDIA GeForce GTX 1060 6GB"));
        assert!(!gpu_has_tensor_core("NVIDIA GeForce GTX 960"));
        assert!(!gpu_has_tensor_core("NVIDIA GeForce GTX 1080 Ti"));
        assert!(!gpu_has_tensor_core("NVIDIA GeForce MX450"));
        assert!(gpu_has_tensor_core("NVIDIA GeForce RTX 3060"));
        assert!(gpu_has_tensor_core("NVIDIA GeForce RTX 2060"));
        assert!(gpu_has_tensor_core("NVIDIA TITAN V"));
        assert!(gpu_has_tensor_core("NVIDIA GeForce GTX 750 Ti"));
        assert!(gpu_has_tensor_core("")); // 空串（Python `or ""` 对位）
    }
}
