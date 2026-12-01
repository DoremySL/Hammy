//! GPU 检测与 CUDA 档位推荐（Python gui_app/installer.py 检测部分对位）。

use std::process::{Command, Stdio};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(windows)]
use hammy_engine::env::CREATE_NO_WINDOW;
use regex::Regex;
use serde::Serialize;

// ═══ 结果结构 ═══════════════════════════════════════════════════

/// `detect_gpu` 返回结构（字段序 = Python dict 构造序）。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuInfo {
    pub has_nvidia: bool,
    pub gpu_name: String,
    pub driver_version: String,
    /// 驱动支持的最高 CUDA 版本（nvidia-smi 表头）
    pub cuda_max: String,
    pub vram_mb: i64,
    /// 推荐档位："cpu" / "cu132" / "cu126"
    pub recommended: String,
}

impl Default for GpuInfo {
    /// Python `detect_gpu` 开头的 result 字面量。
    fn default() -> Self {
        Self {
            has_nvidia: false,
            gpu_name: String::new(),
            driver_version: String::new(),
            cuda_max: String::new(),
            vram_mb: 0,
            recommended: "cpu".to_string(),
        }
    }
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
                        // Python TimeoutExpired 不杀进程（泄漏）；Rust 杀掉（防御性偏差，结果等价）
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err("timeout".to_string());
                    }
                    thread::sleep(Duration::from_millis(25));
                }
                Err(e) => return Err(e.to_string()),
            }
        }
    }
}

// ═══ 检测主体 ═══════════════════════════════════════════════════

static RE_VRAM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(\d+)").expect("static regex"));

/// Python 对位 `detect_gpu`。
pub fn detect_gpu() -> GpuInfo {
    detect_gpu_with(&RealNvidiaSmiRunner)
}

/// [`detect_gpu`] 的测试 seam 版（对位 Python mock Popen）。
pub fn detect_gpu_with(runner: &dyn NvidiaSmiRunner) -> GpuInfo {
    let mut result = GpuInfo::default();
    // Python: nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    let out = match runner.run(
        &[
            "--query-gpu=name,driver_version,memory.total",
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
    if parts.len() >= 3 {
        // Python: re.search(r"(\d+)") → int；溢出回 0（显存值实际不出现）
        if let Some(m) = RE_VRAM.captures(parts[2]) {
            result.vram_mb = m[1].parse().unwrap_or(0);
        }
    }
    result.cuda_max = query_cuda_version_with(runner);
    result.recommended = recommend_cuda(&result.cuda_max);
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

/// GPU 档位表（Python `_CUDA_TIERS`）：cu132 驱动≥580 / cu126 560-579。
pub const CUDA_TIERS: &[(&str, &str, &str)] = &[
    ("cu132", "CUDA 13.2", "驱动 580 及以上"),
    ("cu126", "CUDA 12.6", "驱动 560 ~ 579"),
];

/// Python `_CUDA_CANDIDATES` 对位（已按 CUDA 版本降序）。
pub const CUDA_CANDIDATES: &[(&str, &str)] = &[("cu132", "13.2"), ("cu126", "12.6")];

/// Python 对位 `ver_tuple`：'12.4' → [12, 4]，任一段非整数 → [0]。
pub fn ver_tuple(v: &str) -> Vec<i64> {
    let parts: Option<Vec<i64>> = v.split('.').map(|x| x.trim().parse::<i64>().ok()).collect();
    parts.unwrap_or_else(|| vec![0])
}

/// Python 对位 `pick_cuda_version`（元组字典序比较，前缀短者小：[12] < [12, 6]）。
pub fn pick_cuda_version(cuda_max: &str, candidates: &[(&str, &str)]) -> Option<String> {
    if cuda_max.is_empty() {
        return None; // Python: if not cuda_max
    }
    let cm = ver_tuple(cuda_max);
    for &(key, req) in candidates {
        if !req.is_empty() && ver_tuple(req) <= cm {
            return Some(key.to_string());
        }
    }
    None
}

/// Python 对位 `_recommend_cuda`：`pick_cuda_version(...) or "cpu"`。
pub fn recommend_cuda(cuda_max: &str) -> String {
    pick_cuda_version(cuda_max, CUDA_CANDIDATES).unwrap_or_else(|| "cpu".to_string())
}

// ═══ TTL 缓存 ═══════════════════════════════════════════════════

/// Python `detect_gpu_cached(ttl=60.0)` 的默认 TTL。
pub const DETECT_TTL_SEC: f64 = 60.0;

/// TTL 缓存（Python `_GPU_CACHE` 对位；测试可用局部实例）。
#[derive(Debug, Default)]
pub struct GpuTtlCache {
    data: Option<GpuInfo>,
    t: f64,
}

impl GpuTtlCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Python `detect_gpu_cached` 主体（`now - t > ttl` 严格大于才重测）。
    pub fn get_or_detect(&mut self, runner: &dyn NvidiaSmiRunner, ttl: f64) -> GpuInfo {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        if self.data.is_none() || now - self.t > ttl {
            self.data = Some(detect_gpu_with(runner));
            self.t = now;
        }
        self.data.clone().expect("just populated")
    }
}

static GPU_CACHE: LazyLock<Mutex<GpuTtlCache>> = LazyLock::new(|| Mutex::new(GpuTtlCache::new()));

/// Python 对位 `detect_gpu_cached(ttl=60.0)`：带 TTL 缓存的 detect_gpu。
pub fn detect_gpu_cached(ttl: f64) -> GpuInfo {
    detect_gpu_cached_with(&RealNvidiaSmiRunner, ttl)
}

/// [`detect_gpu_cached`] 的测试 seam 版。
pub fn detect_gpu_cached_with(runner: &dyn NvidiaSmiRunner, ttl: f64) -> GpuInfo {
    GPU_CACHE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_detect(runner, ttl)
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
    fn detect_gpu_full_flow_and_field_order() {
        let fake = FakeRunner::ok(
            "NVIDIA GeForce RTX 4070, 580.88, 12288 MiB\n",
            "\nCUDA UMD Version: 13.3\n+-------------+\n",
        );
        let g = detect_gpu_with(&fake);
        assert_eq!(fake.calls.load(Ordering::Relaxed), 2); // 查询一次 + 表头一次
        assert!(g.has_nvidia);
        assert_eq!(g.gpu_name, "NVIDIA GeForce RTX 4070");
        assert_eq!(g.driver_version, "580.88");
        assert_eq!(g.vram_mb, 12288);
        assert_eq!(g.cuda_max, "13.3");
        assert_eq!(g.recommended, "cu132");
        // 字段序 = Python dict 构造序
        let json = serde_json::to_string(&g).unwrap();
        assert_eq!(
            json,
            "{\"has_nvidia\":true,\"gpu_name\":\"NVIDIA GeForce RTX 4070\",\
             \"driver_version\":\"580.88\",\"cuda_max\":\"13.3\",\"vram_mb\":12288,\
             \"recommended\":\"cu132\"}"
        );
    }

    #[test]
    fn detect_gpu_multiline_uses_first_line() {
        let fake = FakeRunner::ok(
            "GPU A, 566.36, 8192 MiB\nGPU B, 566.36, 24576 MiB\n",
            "CUDA Version: 12.6",
        );
        let g = detect_gpu_with(&fake);
        assert_eq!(g.gpu_name, "GPU A");
        assert_eq!(g.vram_mb, 8192);
        assert_eq!(g.recommended, "cu126");
    }

    #[test]
    fn detect_gpu_chinese_header() {
        let fake = FakeRunner::ok(
            "NVIDIA GeForce RTX 3060, 566.36, 12288 MiB",
            "\nCUDA 版本: 12.6\n",
        );
        let g = detect_gpu_with(&fake);
        assert_eq!(g.cuda_max, "12.6");
        assert_eq!(g.recommended, "cu126");
    }

    #[test]
    fn detect_gpu_umd_pattern_wins() {
        let fake = FakeRunner::ok(
            "RTX 4090, 580.88, 24576 MiB",
            "CUDA UMD Version: 13.3\nCUDA Version: 12.0\n",
        );
        let g = detect_gpu_with(&fake);
        assert_eq!(g.cuda_max, "13.3");
        assert_eq!(g.recommended, "cu132");
    }

    #[test]
    fn detect_gpu_nonzero_exit_default() {
        let mut fake = FakeRunner::ok("x, y, z MiB", "CUDA Version: 13.3");
        fake.query_out = Ok(SmiOutput {
            code: 1,
            stdout: "x, y, z MiB".to_string(),
        });
        let g = detect_gpu_with(&fake);
        assert_eq!(g, GpuInfo::default());
    }

    #[test]
    fn detect_gpu_whitespace_only_output_default() {
        let mut fake = FakeRunner::ok("   \n  ", "CUDA Version: 13.3");
        fake.query_out = Ok(SmiOutput {
            code: 0,
            stdout: "   \n  ".to_string(),
        });
        let g = detect_gpu_with(&fake);
        assert_eq!(g, GpuInfo::default());
    }

    #[test]
    fn detect_gpu_no_comma_default() {
        let mut fake = FakeRunner::ok("no driver info", "CUDA Version: 13.3");
        fake.query_out = Ok(SmiOutput {
            code: 0,
            stdout: "no driver info".to_string(),
        });
        let g = detect_gpu_with(&fake);
        assert_eq!(g, GpuInfo::default());
    }

    #[test]
    fn detect_gpu_two_parts_still_queries_cuda() {
        let mut fake = FakeRunner::ok("RTX 4070, 580.88", "CUDA Version: 13.3");
        fake.query_out = Ok(SmiOutput {
            code: 0,
            stdout: "RTX 4070, 580.88".to_string(),
        });
        let g = detect_gpu_with(&fake);
        assert!(g.has_nvidia);
        assert_eq!(g.vram_mb, 0);
        assert_eq!(g.cuda_max, "13.3");
        assert_eq!(g.recommended, "cu132");
    }

    #[test]
    fn detect_gpu_vram_without_digits_zero() {
        let mut fake = FakeRunner::ok("RTX 4070, 580.88, unknown MiB", "CUDA Version: 13.3");
        fake.query_out = Ok(SmiOutput {
            code: 0,
            stdout: "RTX 4070, 580.88, unknown MiB".to_string(),
        });
        let g = detect_gpu_with(&fake);
        assert_eq!(g.vram_mb, 0);
        assert!(g.has_nvidia);
    }

    #[test]
    fn detect_gpu_runner_error_default() {
        let fake = FakeRunner {
            calls: AtomicUsize::new(0),
            query_out: err(),
            plain_out: err(),
        };
        let g = detect_gpu_with(&fake);
        assert_eq!(g, GpuInfo::default());
        assert_eq!(fake.calls.load(Ordering::Relaxed), 1); // 首次调用即失败，不再查表头
    }

    #[test]
    fn detect_gpu_plain_table_nonzero_exit_no_cuda() {
        let fake = FakeRunner {
            calls: AtomicUsize::new(0),
            query_out: Ok(SmiOutput {
                code: 0,
                stdout: "RTX 4070, 580.88, 12288 MiB".to_string(),
            }),
            plain_out: Ok(SmiOutput {
                code: 3,
                stdout: String::new(),
            }),
        };
        let g = detect_gpu_with(&fake);
        assert!(g.has_nvidia);
        assert_eq!(g.cuda_max, "");
        assert_eq!(g.recommended, "cpu");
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
        let pick = |cm: &str| pick_cuda_version(cm, CUDA_CANDIDATES);
        assert_eq!(pick(""), None); // Python: if not cuda_max
        assert_eq!(pick("13.3").as_deref(), Some("cu132"));
        assert_eq!(pick("13.2").as_deref(), Some("cu132"));
        assert_eq!(pick("13.2.1").as_deref(), Some("cu132")); // [13,2] <= [13,2,1]
        assert_eq!(pick("13.1").as_deref(), Some("cu126"));
        assert_eq!(pick("12.6").as_deref(), Some("cu126"));
        assert_eq!(pick("12.5").as_deref(), None);
        assert_eq!(pick("13").as_deref(), Some("cu126")); // [13] < [13,2] → 落到 12.6
        assert_eq!(pick("10.0").as_deref(), None);
    }

    #[test]
    fn recommend_cuda_cases() {
        assert_eq!(recommend_cuda(""), "cpu");
        assert_eq!(recommend_cuda("13.3"), "cu132");
        assert_eq!(recommend_cuda("12.6"), "cu126");
        assert_eq!(recommend_cuda("11.0"), "cpu");
    }

    #[test]
    fn cuda_tiers_table_locked() {
        // 档位表逐项对位 installer._CUDA_TIERS / _CUDA_CANDIDATES
        assert_eq!(
            CUDA_TIERS,
            &[
                ("cu132", "CUDA 13.2", "驱动 580 及以上"),
                ("cu126", "CUDA 12.6", "驱动 560 ~ 579"),
            ]
        );
        assert_eq!(CUDA_CANDIDATES, &[("cu132", "13.2"), ("cu126", "12.6")]);
    }

    // ── TTL 缓存 ──

    #[test]
    fn ttl_cache_reuse_and_expiry() {
        // 局部实例避免并行测试干扰（Python 侧为模块级全局）
        let fake = FakeRunner::ok("RTX 4070, 580.88, 12288 MiB", "CUDA Version: 13.3");
        let mut cache = GpuTtlCache::new();
        let a = cache.get_or_detect(&fake, 60.0);
        let b = cache.get_or_detect(&fake, 60.0);
        assert_eq!(a, b);
        assert_eq!(fake.calls.load(Ordering::Relaxed), 2); // 一次 detect = 查询列 + 表头
        cache.get_or_detect(&fake, 0.0);
        cache.get_or_detect(&fake, 0.0);
        assert_eq!(fake.calls.load(Ordering::Relaxed), 6);
        let fake2 = FakeRunner::ok("OTHER, 1.0, 1 MiB", "CUDA Version: 1.0");
        let c = cache.get_or_detect(&fake2, 60.0);
        assert_eq!(c, a);
        assert_eq!(fake2.calls.load(Ordering::Relaxed), 0);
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
