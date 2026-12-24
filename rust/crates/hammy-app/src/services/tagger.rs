//! tagger — Hammy Tagger 辅助分类标签（Python `gui_app/tagger.py` 全量对位；
//! 后段为 experimental.py tagger 命令编排对位；安装/GPU 锁与取消走 services::gates）。

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{Read, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use fancy_regex::Regex;
use serde_json::{json, Map, Value};

use hammy_engine::config::Config;
use hammy_engine::dependencies::FFmpegTools;
use hammy_engine::similarity::CancelFlag;
use hammy_engine::subprocess::{register_subprocess, unregister_subprocess, RealSubprocessRunner};
use hammy_engine::utils::{force_rmtree, safe_float, safe_int, safe_int_opt, to_long_path};
use hammy_engine::video::{probe_and_extract_point_keyframes, VideoCtx};
use hammy_infra::downloader::{DownloadError, DownloadManager, Downloader, LogFn};
use hammy_infra::gpu::{self, detect_gpu_cached, gpu_has_tensor_core, GpuInfo};
use hammy_infra::uv_env::{run_subprocess_streaming, venv_python_path, UvEnv};

use crate::services::config_store::{load_tagger_config, update_tagger_config};
use crate::services::env::{app_root, ffmpeg_exe, ffprobe_exe};
use crate::services::events::{event_push, push_event, EventPush};
use crate::services::installer::{ensure_module_venv, install_progress, InstallSteps};
use crate::services::py_compat::{
    as_dyn_log, install_cancelled, tail_chars, trunc200, truthy, value_to_str,
};
use crate::services::sqlite_util::{with_db, with_db_tx, TAGGER_SCHEMA};
use crate::services::workspace_paths::{tagger_config_file, tagger_db_file, workspace_db_file};
use crate::services::workspace_store::Mutate;

// ═══ 路径常量 → 函数（Python :38-40 模块常量对位） ══════════════

/// Python 对位 `TAGGER_DIR = APP_ROOT / "Tagger"`。
pub fn tagger_dir() -> PathBuf {
    app_root().join("Tagger")
}

/// Python 对位 `VENV_DIR = TAGGER_DIR / "venv"`。
pub fn venv_dir() -> PathBuf {
    tagger_dir().join("venv")
}

/// Python 对位 `MODEL_DIR = TAGGER_DIR / "models"`（模型根目录，魔搭 作者/仓库 布局）。
pub fn model_dir() -> PathBuf {
    tagger_dir().join("models")
}

// ═══ 常量表（Python :42-66 逐值对位） ═══════════════════════════

/// Python 对位 `REPO_ID`（v5 单引擎动态五档仓库）。
pub const REPO_ID: &str = "DoremySL/Hammy-tagger-onnx";

/// Python 对位 `TAG_THRESHOLD`。
pub const TAG_THRESHOLD: f64 = 0.75;

pub const TAGGER_MAX_SIDE: i64 = 672;

/// Python 对位 `PRESET_TERMS_FILE`（模型仓库预设标签包，安装时导入词条检索）。
pub const PRESET_TERMS_FILE: &str = "preset_terms.json";

/// 库分组：A=角色/IP（preset char/ip 段，置顶注入）。Python 对位 `GROUP_CHAR_IP`。
pub const GROUP_CHAR_IP: &str = "Hammy-tagger";

/// Python 对位 `_SEC_KEYS`。
pub const SEC_KEYS: [&str; 3] = ["character_tags", "ip_tags", "general_tags"];

/// Python 对位 `SHARED_FILES`（共享文件长期保留；数组序 = 元组序）。
pub const SHARED_FILES: &[&str] = &[
    "config.json",
    "char_ip_map.json",
    "preset_terms.json",
    "hammy_tagger.py",
    "hammy_server.py",
];

/// Python 对位 `TRT_FILES`（仅 TRT 安装需要）。
pub const TRT_FILES: &[&str] = &["build_trt.py"];

/// Python 对位 `PROBE_FILE`（WebGPU fp16 支持探针脚本）。
pub const PROBE_FILE: &str = "webgpu_probe.py";

/// Python 对位 `_CRITICAL_SHARED`（就绪判定的必需共享文件）。
pub const CRITICAL_SHARED: &[&str] = &[
    "config.json",
    "char_ip_map.json",
    "hammy_tagger.py",
    "hammy_server.py",
];

/// Python 对位 `_WEBGPU_PACKAGES`（锁定测试版本）。
pub const WEBGPU_PACKAGES: &[&str] = &[
    "numpy",
    "pillow",
    "onnxruntime==1.32.0",
    "onnxruntime-ep-webgpu==0.6.0",
];

/// Python 对位 `_CPU_PACKAGES`（锁定测试版本）。
pub const CPU_PACKAGES: &[&str] = &["numpy", "pillow", "onnxruntime==1.32.0"];

/// Python 对位 `_INSTALL_TIMEOUT_SEC`（依赖安装子进程超时）。
pub const INSTALL_TIMEOUT_SEC: f64 = 2400.0;

/// Python 对位 `_BUILD_TIMEOUT_SEC`（TRT 引擎构建超时）。
pub const BUILD_TIMEOUT_SEC: f64 = 1800.0;

/// Python 对位 `_PROBE_TIMEOUT_SEC`（WebGPU 探针超时）。
pub const PROBE_TIMEOUT_SEC: f64 = 60.0;

/// Python 对位 `_INFERENCE_BASE_SEC`。
pub const INFERENCE_BASE_SEC: f64 = 240.0;

/// Python 对位 `_INFERENCE_PER_VIDEO_SEC`。
pub const INFERENCE_PER_VIDEO_SEC: f64 = 120.0;

/// Python 对位 `_CLOSE_GRACE_SEC`：close() 优雅等待上限（stdin EOF 秒退；卡死封顶强杀）。
const CLOSE_GRACE_SEC: f64 = 30.0;

// ═══ 路径派生（Python :72-86） ═════════════════════════════════

/// Python 对位 `_repo_dir`：模型仓库本地目录（作者/仓库 布局）。
pub fn repo_dir() -> PathBuf {
    model_dir().join(REPO_ID)
}

/// Python 对位 `_engines_dir`。
pub fn engines_dir() -> PathBuf {
    repo_dir().join("engines")
}

/// Python 对位 `_engine_path`（单引擎路径直检）。
pub fn engine_path() -> PathBuf {
    engines_dir().join("tagger.trt")
}

/// Python 对位 `_onnx_path`。
pub fn onnx_path(precision: &str) -> PathBuf {
    repo_dir()
        .join(format!("{precision}-onnx"))
        .join("tagger.onnx")
}

/// Python 对位 `_server_script`：随模型仓库分发的流式分析服务。
fn server_script() -> PathBuf {
    repo_dir().join("hammy_server.py")
}

// ═══ TensorRT 显卡判定（Python installer.py :187-207，归属本模块） ══

// 低于 TRT 最低架构（sm_75）的显卡（Python `_PRE_TURING_PAT`，re.I）
static RE_PRE_TURING: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)GTX\s*(9\d0|10\d0)|GT\s*\d{3}|MX\s*\d{3}|Quadro\s+[PKM]\s?\d|NVS\s*\d")
        .expect("static regex")
});

/// Python 对位 `trt_gpu_issue`：TensorRT 可用性预检（返回不可用原因，None = 可用）。
pub fn trt_gpu_issue(gpu: &GpuInfo) -> Option<String> {
    if !gpu.has_nvidia {
        return Some(
            "未检测到 NVIDIA 显卡。Hammy-tagger 使用 TensorRT 推理，需要 GTX 16xx / RTX 20xx 及以上的 NVIDIA GPU"
                .to_string(),
        );
    }
    let name = gpu.gpu_name.as_str();
    if RE_PRE_TURING.is_match(name).unwrap_or(false) {
        return Some(format!(
            "显卡（{name}）低于 TensorRT 支持的最低架构（sm_75），需要 GTX 16xx / RTX 20xx 及以上"
        ));
    }
    let cuda_max = gpu.cuda_max.as_str();
    // Python: if cuda_max and ver_tuple(cuda_max) < (13, 0)（前缀短者小：[13] < [13, 0]）
    if !cuda_max.is_empty() && gpu::ver_tuple(cuda_max) < vec![13, 0] {
        return Some(format!(
            "驱动支持的 CUDA 版本过低（{cuda_max}），TensorRT 需要 CUDA 13 及以上驱动，请先升级显卡驱动"
        ));
    }
    None
}

// ═══ 状态查询（Python :89-149） ════════════════════════════════

/// Python 对位 `get_mirrors_info`：tagger 安装弹窗数据（键序 gpu → gpu_issue → recommended_backend）。
pub fn get_mirrors_info() -> Value {
    let gpu = detect_gpu_cached();
    let issue = trt_gpu_issue(&gpu);
    let recommended = if issue.is_none() { "trt" } else { "webgpu" };
    json!({
        "gpu": serde_json::to_value(&gpu).unwrap_or(Value::Null),
        "gpu_issue": issue,
        "recommended_backend": recommended,
    })
}

/// Python 对位 `_resolve_precision`（无 Tensor Core 的卡用 fp32）。
pub fn resolve_precision(gpu: &GpuInfo) -> String {
    if gpu_has_tensor_core(&gpu.gpu_name) {
        "fp16".to_string()
    } else {
        "fp32".to_string()
    }
}

/// Python 对位 `_onnx_precision`：读取配置中记录的 ONNX 精度（默认 fp32）。
pub fn onnx_precision(cfg: &Value) -> String {
    match cfg.get("precision").and_then(Value::as_str) {
        Some(p @ ("fp16" | "fp32")) => p.to_string(),
        _ => "fp32".to_string(),
    }
}

/// 词条库单条映射值；Python 对位 `load_term_library_map` 值 dict `{zh, desc, group}`。
#[derive(Debug, Clone, PartialEq)]
pub struct TermLibEntry {
    pub zh: String,
    pub desc: String,
    pub group: String,
}

/// 词条库映射缓存签名。
type LibCacheSig = (String, std::time::SystemTime, u64, u64);

struct LibCache {
    sig: Option<LibCacheSig>,
    map: Option<HashMap<String, TermLibEntry>>,
}

static LIB_CACHE: LazyLock<Mutex<LibCache>> = LazyLock::new(|| {
    Mutex::new(LibCache {
        sig: None,
        map: None,
    })
});

/// Python 对位 `str(v or "")`（falsy → ""、true → "True"、数字 → str 形式）。
pub fn py_or_str(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => String::new(),
        Some(Value::Bool(true)) => "True".to_string(),
        Some(Value::Number(n)) => {
            if n.as_f64().is_some_and(|f| f == 0.0) {
                String::new()
            } else {
                n.to_string()
            }
        }
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) if a.is_empty() => String::new(),
        Some(Value::Object(o)) if o.is_empty() => String::new(),
        Some(other) => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// 词条库英文标签名 → {zh, desc, group}（库文件签名+版本号缓存）；None = 库缺失/无条目，重复取首见。
pub fn load_term_library_map() -> Option<HashMap<String, TermLibEntry>> {
    let path = workspace_db_file();
    let Ok(md) = std::fs::metadata(&path) else {
        let mut cache = LIB_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        cache.sig = None;
        cache.map = None;
        return None;
    };
    let Ok(mtime) = md.modified() else {
        let mut cache = LIB_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        cache.sig = None;
        cache.map = None;
        return None;
    };
    let sig: LibCacheSig = (
        path.to_string_lossy().into_owned(),
        mtime,
        md.len(),
        crate::services::prompts::term_library_version(),
    );
    {
        let cache = LIB_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if cache.sig.as_ref() == Some(&sig) {
            return cache.map.clone();
        }
    }
    let mut mapping: Option<HashMap<String, TermLibEntry>> = None;
    if let Some(rows) = crate::services::prompts::load_tagger_term_rows() {
        let mut lib: HashMap<String, TermLibEntry> = HashMap::new();
        let mut dup: Vec<String> = Vec::new();
        for (zh, desc, en, grp) in rows {
            if en.is_empty() || zh.is_empty() {
                continue;
            }
            let key = en.to_lowercase();
            if lib.contains_key(&key) {
                dup.push(en);
                continue;
            }
            lib.insert(key, TermLibEntry { zh, desc, group: grp });
        }
        if !lib.is_empty() {
            mapping = Some(lib);
        }
        if !dup.is_empty() {
            dup.sort();
            dup.dedup();
            push_log(
                &format!(
                    "[词条检索] 词条库存在重复英文名（取首见为准，请清理）: {}",
                    dup.join(", ")
                ),
                "info",
            );
        }
    }
    let mut cache = LIB_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    cache.sig = Some(sig);
    cache.map = mapping.clone();
    mapping
}

/// 安装尾部导入预设标签包到词条检索库（幂等）；Python 对位 `import_preset_terms`。
pub fn import_preset_terms(log_fn: Option<&dyn Fn(&str)>) -> Result<Value, String> {
    let log = |m: &str| match log_fn {
        Some(f) => f(m),
        None => push_log(m, "info"),
    };
    let src = repo_dir().join(PRESET_TERMS_FILE);
    if !src.is_file() {
        log("[词条检索] 预设标签包缺失，跳过导入");
        return Ok(json!({"imported": 0, "skipped": 0, "missing": true}));
    }
    let data = crate::services::workspace_store::read_json(&src, Value::Null);
    let entries = match &data {
        Value::Array(_) => Some(data.clone()),
        Value::Object(_) => match data.get("items") {
            Some(v) if v.is_array() => Some(v.clone()),
            _ => None,
        },
        _ => None,
    };
    let Some(entries) = entries.filter(|e| !e.as_array().map(Vec::is_empty).unwrap_or(true)) else {
        log("[词条检索] 预设标签包格式无效，跳过导入");
        return Ok(json!({"imported": 0, "skipped": 0}));
    };
    let r = crate::services::prompts::import_terms(&entries).map_err(|e| e.to_string())?;
    let imported = r["imported"].as_u64().unwrap_or(0);
    let skipped = r["skipped"].as_u64().unwrap_or(0);
    log(&format!(
        "[词条检索] 预设标签导入完成: 新增 {imported} 条，跳过 {skipped} 条（已存在）"
    ));
    Ok(json!({
        "imported": imported,
        "skipped": skipped,
        "mode": r["mode"],
    }))
}

/// Python 对位 `get_status`：安装状态（键序 dir_exists → backend → precision → ready）。
pub fn get_status() -> Value {
    let vd = venv_dir();
    let venv_ok = vd.is_dir() && venv_python_path(&vd).exists();
    let cfg = load_tagger_config();
    let backend = cfg
        .get("backend")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("trt")
        .to_string();
    // Python: load_tagger_config().get("precision") or ""
    let mut precision = cfg
        .get("precision")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if backend != "trt" {
        precision = onnx_precision(&cfg);
    }
    let repo = repo_dir();
    let model_ok = if backend == "webgpu" || backend == "ort" {
        onnx_path(&precision).is_file()
    } else {
        engine_path().is_file()
    };
    let ready = venv_ok && CRITICAL_SHARED.iter().all(|n| repo.join(n).is_file()) && model_ok;
    json!({
        "dir_exists": tagger_dir().is_dir(),
        "backend": backend,
        "precision": precision,
        "ready": ready,
    })
}

// ═══ 依赖安装（Python install_dependencies :152 对位） ══════════

/// Python 对位 `_probe_webgpu`：下载并运行 WebGPU fp16 探针；返回 fp16/fp32，None = 下载失败或已取消。
fn probe_webgpu(
    venv_py: &str,
    downloader: &Downloader,
    log_fn: Option<&LogFn>,
    stop: Option<&dyn CancelFlag>,
    cache_dir: &Path,
) -> Option<String> {
    let log = |msg: &str| {
        if let Some(f) = log_fn {
            f(msg);
        }
    };
    log("探测 WebGPU fp16 支持…");
    let files = vec![PROBE_FILE.to_string()];
    let dl = match downloader.download_files(
        "ms",
        REPO_ID,
        &files,
        &model_dir(),
        log_fn.cloned(),
        None,
        stop,
        "",
        false,
    ) {
        Ok(r) => r,
        Err(DownloadError::Cancelled) => return None,
        Err(e) => {
            log(&format!("WebGPU 探针下载失败: {e}"));
            return None;
        }
    };
    if dl.cancelled {
        return None;
    }
    if !dl.ok {
        let err = dl.error.clone().unwrap_or_else(|| {
            dl.failed
                .first()
                .map(|f| trunc200(&f.error))
                .unwrap_or_default()
        });
        log(&format!("WebGPU 探针下载失败: {err}"));
        return None;
    }
    let cmd = vec![
        venv_py.to_string(),
        repo_dir().join(PROBE_FILE).to_string_lossy().to_string(),
    ];
    let dyn_log = log_fn.map(|a| a.as_ref() as &dyn Fn(&str));
    let (rc, _) = run_subprocess_streaming(&cmd, PROBE_TIMEOUT_SEC, dyn_log, stop, cache_dir, None);
    if install_cancelled(stop) {
        return None;
    }
    let precision = if rc == 0 { "fp16" } else { "fp32" };
    log(&format!(
        "检测结果：{}，使用 {} 模型",
        if rc == 0 {
            "fp16 可用"
        } else {
            "fp16 不可用"
        },
        precision.to_uppercase()
    ));
    Some(precision.to_string())
}

/// Python 对位 `install_dependencies`：按后端安装（TRT 五步；WebGPU/CPU 三步）。
#[allow(clippy::too_many_arguments)]
pub fn install_dependencies(
    backend: &str,
    uv: &UvEnv,
    downloader: &Downloader,
    dl_mgr: &DownloadManager,
    log_fn: Option<LogFn>,
    stop: Option<&dyn CancelFlag>,
    events: Option<EventPush>,
) -> Value {
    let log = |msg: &str| {
        if let Some(f) = &log_fn {
            f(msg);
        }
    };
    let is_trt = backend == "trt";
    let is_webgpu = backend == "webgpu";
    let total_steps = if is_trt { 5 } else { 3 };
    let steps = InstallSteps::new(total_steps, None, events);
    let dyn_log = as_dyn_log(&log_fn);
    let dbg = crate::services::installer::dbg_logger();

    // Python: TAGGER_DIR.mkdir(parents=True)（OSError 向上抛；此处降级为错误返回）
    if let Err(e) = std::fs::create_dir_all(to_long_path(tagger_dir())) {
        return json!({"ok": false, "error": format!("创建目录失败: {e}")});
    }

    // ── 步骤 1：显卡预检（TRT）或直接准备环境（WebGPU/CPU）──
    let mut step = 1usize;
    steps.push(step, 0.0);
    let mut precision: String;
    if !is_trt {
        log(&format!(
            "━━ 步骤 {step}/{total_steps}：检测 UV 并创建虚拟环境 ━━"
        ));
        precision = "fp32".to_string();
    } else {
        log(&format!("━━ 步骤 {step}/{total_steps}：检测显卡与驱动 ━━"));
        let gpu = detect_gpu_cached();
        if let Some(issue) = trt_gpu_issue(&gpu) {
            return json!({"ok": false, "error": issue});
        }
        precision = resolve_precision(&gpu);
        log(&format!(
            "GPU: {}（驱动 {}） → 引擎精度 {}",
            gpu.gpu_name,
            gpu.driver_version,
            precision.to_uppercase()
        ));
        step += 1;
        steps.push(step, 0.0);
        log(&format!(
            "━━ 步骤 {step}/{total_steps}：检测 UV 并创建虚拟环境 ━━"
        ));
    }

    let (uv_path, pypi_url) = uv.ensure_uv_and_mirror(dyn_log, dbg.as_deref(), stop);
    if install_cancelled(stop) {
        log("安装已取消");
        return json!({"ok": false, "cancelled": true, "error": "安装已取消"});
    }
    let Some(uv_path) = uv_path else {
        return json!({"ok": false, "error": "UV 安装失败"});
    };
    if pypi_url.is_none() {
        return json!({"ok": false, "error": "所有下载源均不可用，请检查网络"});
    }
    let pypi_url = pypi_url.unwrap_or_default();
    let uv_str = uv_path.to_string_lossy().to_string();
    let vd = venv_dir();
    if let Err(e) = ensure_module_venv(
        &uv_str,
        &uv.cache_dir,
        &vd,
        venv_python_path(&vd).exists(),
        dyn_log,
        stop,
        &log,
    ) {
        return e;
    }
    log("虚拟环境就绪");
    let venv_py = venv_python_path(&vd).to_string_lossy().to_string();

    // ── 步骤 2：推理依赖 ──
    step += 1;
    steps.push(step, 0.0);
    if is_trt {
        log(&format!("━━ 步骤 {step}/{total_steps}：安装推理依赖 ━━"));
        let cmd = vec![
            uv_str.clone(),
            "pip".to_string(),
            "install".to_string(),
            "--python".to_string(),
            venv_py.clone(),
            "numpy".to_string(),
            "pillow".to_string(),
            "cuda-bindings".to_string(),
            "nvidia-cuda-runtime".to_string(),
            "nvidia-cuda-nvrtc".to_string(),
            "--index-url".to_string(),
            pypi_url.to_string(),
        ];
        let (rc, out) = run_subprocess_streaming(
            &cmd,
            INSTALL_TIMEOUT_SEC,
            dyn_log,
            stop,
            &uv.cache_dir,
            None,
        );
        if install_cancelled(stop) {
            log("安装已取消");
            return json!({"ok": false, "cancelled": true, "error": "安装已取消"});
        }
        if rc != 0 {
            return json!({
                "ok": false,
                "error": format!("安装推理依赖失败: {}", tail_chars(&out, 500)),
            });
        }
        log("→ 测速选择 NVIDIA 源…");
        let nvidia_url = match uv.pick_nvidia_mirror(dyn_log, dbg.as_deref(), stop) {
            Some(u) => u,
            None => {
                if install_cancelled(stop) {
                    log("安装已取消");
                    return json!({"ok": false, "cancelled": true, "error": "安装已取消"});
                }
                return json!({"ok": false, "error": "NVIDIA 源不可用，请检查网络"});
            }
        };
        if install_cancelled(stop) {
            log("安装已取消");
            return json!({"ok": false, "cancelled": true, "error": "安装已取消"});
        }
        log("→ tensorrt（NVIDIA 索引 + PyPI 主索引，约 2GB）…");
        let cmd = vec![
            uv_str,
            "pip".to_string(),
            "install".to_string(),
            "--python".to_string(),
            venv_py.clone(),
            "tensorrt>=11,<12".to_string(),
            "--extra-index-url".to_string(),
            nvidia_url,
        ];
        let (rc, out) = run_subprocess_streaming(
            &cmd,
            INSTALL_TIMEOUT_SEC,
            dyn_log,
            stop,
            &uv.cache_dir,
            Some("tensorrt-cu13-libs（约 1.8GiB）下载中，请耐心等待"),
        );
        if install_cancelled(stop) {
            log("安装已取消");
            return json!({"ok": false, "cancelled": true, "error": "安装已取消"});
        }
        if rc != 0 {
            return json!({
                "ok": false,
                "error": format!("安装 tensorrt 失败: {}", tail_chars(&out, 500)),
            });
        }
    } else {
        let label = if is_webgpu { "WebGPU" } else { "CPU" };
        let packages = if is_webgpu {
            WEBGPU_PACKAGES
        } else {
            CPU_PACKAGES
        };
        log(&format!(
            "━━ 步骤 {step}/{total_steps}：安装 {label} 推理依赖 ━━"
        ));
        let mut cmd = vec![
            uv_str,
            "pip".to_string(),
            "install".to_string(),
            "--python".to_string(),
            venv_py.clone(),
        ];
        cmd.extend(packages.iter().map(|s| s.to_string()));
        cmd.push("--index-url".to_string());
        cmd.push(pypi_url.to_string());
        let (rc, out) = run_subprocess_streaming(
            &cmd,
            INSTALL_TIMEOUT_SEC,
            dyn_log,
            stop,
            &uv.cache_dir,
            None,
        );
        if install_cancelled(stop) {
            log("安装已取消");
            return json!({"ok": false, "cancelled": true, "error": "安装已取消"});
        }
        if rc != 0 {
            return json!({
                "ok": false,
                "error": format!("安装 {label} 推理依赖失败: {}", tail_chars(&out, 500)),
            });
        }
    }

    // ── 步骤 3：模型下载（ms 源；tag_zh.json 失败不阻断） ──
    step += 1;
    let model_step = step;
    let progress_cb = install_progress(
        steps.clone(),
        log_fn.clone(),
        model_step,
        Arc::new(Mutex::new(-1_i64)),
    );
    if !dl_mgr.begin_download() {
        return json!({"ok": false, "busy": true, "error": "已有下载任务进行中，请稍后再试"});
    }
    if is_webgpu {
        let probed = probe_webgpu(&venv_py, downloader, log_fn.as_ref(), stop, &uv.cache_dir);
        if install_cancelled(stop) {
            log("安装已取消");
            dl_mgr.end_download();
            return json!({"ok": false, "cancelled": true, "error": "安装已取消"});
        }
        match probed {
            Some(p) => precision = p,
            None => {
                dl_mgr.end_download();
                return json!({"ok": false, "error": "WebGPU 探针失败，请尝试重新安装"});
            }
        }
    }
    steps.push(model_step, 0.0);
    let dl_result = {
        let mut files: Vec<String> = vec![format!("{precision}-onnx/tagger.onnx")];
        files.extend(SHARED_FILES.iter().map(|s| s.to_string()));
        if is_trt {
            files.extend(TRT_FILES.iter().map(|s| s.to_string()));
        }
        log(&format!(
            "━━ 步骤 {model_step}/{total_steps}：下载 Hammy tagger 模型与脚本（{}，共 {} 个文件）━━",
            precision.to_uppercase(),
            files.len()
        ));
        match downloader.download_files(
            "ms",
            REPO_ID,
            &files,
            &model_dir(),
            log_fn.clone(),
            Some(progress_cb),
            stop,
            "",
            true, // cleanup_on_cancel：Python 侧安装流程固定传 True
        ) {
            Ok(r) => {
                if r.cancelled {
                    json!({"ok": false, "cancelled": true, "error": "模型下载已取消"})
                } else if !r.ok {
                    {
                        // Python: err = dl.get("error") or str((dl.get("failed") or [{}])[0].get("error", ""))[:200]
                        let err = r.error.clone().unwrap_or_else(|| {
                            r.failed
                                .first()
                                .map(|f| trunc200(&f.error))
                                .unwrap_or_default()
                        });
                        json!({"ok": false, "error": format!("模型下载失败: {err}，请尝试重新安装")})
                    }
                } else {
                    json!({"ok": true, "error": null})
                }
            }
            Err(DownloadError::Cancelled) => {
                json!({"ok": false, "cancelled": true, "error": "模型下载已取消"})
            }
            Err(e) => json!({"ok": false, "error": format!("模型下载失败: {e}")}),
        }
    };
    // Python finally: models_downloader.end_download()
    dl_mgr.end_download();
    if dl_result.get("ok").and_then(Value::as_bool) != Some(true) {
        return dl_result;
    }

    if is_trt {
        // ── 步骤 4：构建 TRT 引擎（build_trt.py 构建成功后自动删除 ONNX）──
        step += 1;
        steps.push(step, 0.0);
        log(&format!(
            "━━ 步骤 {step}/{total_steps}：构建 TensorRT 引擎 ━━"
        ));
        // Python: from .llama_cpp import pause_for_task; pause_for_task(log_fn=log_fn)
        crate::services::llama_cpp::pause_for_task(log_fn.clone()); // 让出显存
        let cmd = vec![
            venv_py,
            repo_dir()
                .join("build_trt.py")
                .to_string_lossy()
                .to_string(),
            "--precision".to_string(),
            precision.clone(),
        ];
        let (rc, out) =
            run_subprocess_streaming(&cmd, BUILD_TIMEOUT_SEC, dyn_log, stop, &uv.cache_dir, None);
        if install_cancelled(stop) {
            return json!({"ok": false, "cancelled": true, "error": "安装已取消"});
        }
        if rc != 0 {
            return json!({
                "ok": false,
                "error": format!("引擎构建失败: {}", tail_chars(&out, 300)),
            });
        }
        // Python 对位：单引擎直检（`if not _engine_path().is_file()`）
        if !engine_path().is_file() {
            return json!({
                "ok": false,
                "error": "引擎构建失败: tagger.trt 未生成",
            });
        }
    }

    // Python: update_tagger_config(lambda c: c.update(backend=backend, precision=precision))
    if let Err(e) = update_tagger_config(|c| {
        c.insert("backend".to_string(), json!(backend));
        c.insert("precision".to_string(), json!(precision));
        Mutate::Modified
    }) {
        return json!({"ok": false, "error": format!("写入配置失败: {e}")});
    }
    log("━━ 全部完成 ━━");
    json!({"ok": true, "error": null})
}

// ═══ 模型补下 / 删除（Python ensure_model_files :289 / remove_tagger :319） ══

/// Python 对位 `ensure_model_files`：后端模型/仓库文件缺失一律报重装；返回错误信息或 None。
pub fn ensure_model_files() -> Option<String> {
    let cfg = load_tagger_config();
    let backend = cfg
        .get("backend")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("trt")
        .to_string();
    let (model, label): (PathBuf, String) = if backend == "webgpu" || backend == "ort" {
        let precision = onnx_precision(&cfg);
        (
            onnx_path(&precision),
            format!("{precision}-onnx/tagger.onnx"),
        )
    } else {
        (engine_path(), "tagger.trt".to_string())
    };
    let mut missing: Vec<String> = if model.is_file() {
        Vec::new()
    } else {
        vec![label]
    };
    missing.extend(
        CRITICAL_SHARED
            .iter()
            .filter(|n| !repo_dir().join(n).is_file())
            .map(|s| s.to_string()),
    );
    if missing.is_empty() {
        return None;
    }
    Some(format!(
        "文件缺失（{}），请卸载后重新安装 Hammy-tagger",
        missing.join("、")
    ))
}

/// Python 对位 `remove_tagger`：删除 Tagger 文件夹与模块数据文件夹（_workspace/tagger/）。
pub fn remove_tagger() -> Value {
    let dir = tagger_dir();
    let existed = dir.exists();
    if existed {
        if let Err(e) = force_rmtree(&dir) {
            return json!({"ok": false, "error": format!("删除失败: {e}")});
        }
    }
    if let Some(parent) = tagger_config_file().parent() {
        crate::services::sqlite_util::remove_db_files(&parent.join("tagger.db"));
        let _ = force_rmtree(parent);
    }
    json!({
        "ok": true,
        "message": if existed {
            "已删除 Tagger 文件夹"
        } else {
            "目录不存在，无需删除"
        },
    })
}

// ═══ 抽帧与推理（Python :337-357） ═════════════════════════════

/// 手动 Tagger 抽帧配置：复用设置页点位数，长边固定 672。
pub fn video_sampling_config() -> Config {
    let video = crate::services::config_store::load_config()
        .unwrap_or(Value::Null)
        .get("video")
        .cloned()
        .unwrap_or(Value::Null);
    let empty = Map::new();
    let obj = video.as_object().unwrap_or(&empty);
    let get = |k: &str| obj.get(k).unwrap_or(&Value::Null);
    let mut cfg = Config {
        sampling_points: safe_int(get("sampling_points"), 11).max(1),
        frames_per_point: 1,
        frame_max_side: TAGGER_MAX_SIDE,
        ..Config::default()
    };
    cfg.validate();
    cfg
}

/// 每点位取首个存活帧。Python 对位 `per_point_frames`（公开，无 -1 特例）。
pub fn per_point_frames(frames: &[hammy_engine::types::Frame]) -> Vec<&hammy_engine::types::Frame> {
    let mut picked = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for f in frames {
        if seen.insert(f.point_index) {
            picked.push(f);
        }
    }
    picked
}

/// Python 对位 `extract_frames_for_tagger`（每点取首个存活帧；stop 已置位返回空）。
pub fn extract_frames_for_tagger(
    video_path: &str,
    stop: &dyn CancelFlag,
    config: Option<&Config>,
    ctx: &VideoCtx<'_>,
) -> Result<Vec<String>, String> {
    if stop.is_cancelled() {
        return Ok(Vec::new());
    }
    // Python: probe_and_extract_point_keyframes(video_path, config or video_sampling_config(), stop)
    let cfg = match config {
        Some(c) => c.clone(),
        None => video_sampling_config(),
    };
    let (_, frames) = probe_and_extract_point_keyframes(video_path, &cfg, stop, ctx)?;
    Ok(per_point_frames(&frames)
        .into_iter()
        .map(|f| f.b64.clone())
        .collect())
}

/// Python 对位 `_inference_timeout`：240 + 120 × max(1, video_count) 秒。
pub fn inference_timeout(video_count: i64) -> f64 {
    INFERENCE_BASE_SEC + INFERENCE_PER_VIDEO_SEC * video_count.max(1) as f64
}

// ═══ 交互式分析子进程（Python AnalyzeStream :360 对位） ═════════

/// `on_log` 回调（Python `Callable[[str], None]` 对位；读线程持有，须 Send+Sync）。
pub type AnalyzeLogFn = Arc<dyn Fn(&str) + Send + Sync>;

/// stdout 协议行解析动作（Python `_read_stdout` 行处理的直测 seam）。
#[derive(Debug, Clone, PartialEq)]
enum ServerLine {
    Ignore,
    Ready,
    Log(String),
    Result(Value),
    Error(String),
}

/// stdout 行协议解析。
fn parse_server_line(line: &str) -> ServerLine {
    let line = line.trim();
    if line.is_empty() {
        return ServerLine::Ignore;
    }
    let Ok(parsed) = serde_json::from_str::<Value>(line) else {
        return ServerLine::Ignore;
    };
    let Value::Object(m) = parsed else {
        return ServerLine::Ignore;
    };
    if truthy(m.get("ready")) {
        return ServerLine::Ready;
    }
    if truthy(m.get("log")) {
        return ServerLine::Log(m.get("log").map(value_to_str).unwrap_or_default());
    }
    if m.contains_key("video_result") && m.get("video_result").is_some_and(Value::is_object) {
        return ServerLine::Result(m.get("video_result").cloned().unwrap_or(Value::Null));
    }
    if truthy(m.get("error")) {
        return ServerLine::Error(m.get("error").map(value_to_str).unwrap_or_default());
    }
    ServerLine::Ignore
}

/// 管道逐行泵（按字节扫 `\n`；无效 UTF-8 按 replace；EOF 后余量作末行）。
fn pump_lines<R: Read>(r: R, mut on_line: impl FnMut(String)) {
    let mut r = r;
    let mut buf = [0u8; 4096];
    let mut carry: Vec<u8> = Vec::new();
    loop {
        match r.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                carry.extend_from_slice(&buf[..n]);
                while let Some(pos) = carry.iter().position(|&b| b == b'\n') {
                    let line: Vec<u8> = carry.drain(..=pos).collect();
                    on_line(String::from_utf8_lossy(&line[..line.len() - 1]).into_owned());
                }
            }
        }
    }
    if !carry.is_empty() {
        on_line(String::from_utf8_lossy(&carry).into_owned());
    }
}

/// 参数临时文件（Python mkstemp 对位）；实现收敛至 [`crate::services::py_compat::write_params_tempfile`]。
fn write_params_tempfile(params: &Value) -> Result<PathBuf, String> {
    crate::services::py_compat::write_params_tempfile("modjob", params)
}

/// 进程是否仍在运行（Python `p.poll() is None`）。
fn child_alive(child: &Arc<Mutex<Child>>) -> bool {
    child
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .try_wait()
        .map(|s| s.is_none())
        .unwrap_or(false)
}

/// 限时 join：超时后丢弃句柄，读取线程仍在后台等待 EOF。
fn join_timeout(h: std::thread::JoinHandle<()>, timeout: Duration) {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = h.join();
        let _ = tx.send(());
    });
    let _ = rx.recv_timeout(timeout);
}

/// 子进程终止收尾；Python `_terminate_proc` 对位（Windows 上 taskkill /T /F 连进程树一起杀）。
fn terminate_child(child: &Arc<Mutex<Child>>, wait_sec: f64) {
    // Windows 优先 taskkill /T /F：连子进程树一起杀，防引擎孙进程孤儿化（spawn 失败回退原路径）
    #[cfg(windows)]
    {
        let pid = child.lock().unwrap_or_else(|e| e.into_inner()).id();
        let mut tk = std::process::Command::new("taskkill");
        tk.args(["/T", "/F", "/PID", &pid.to_string()]);
        use std::os::windows::process::CommandExt;
        tk.creation_flags(hammy_engine::env::CREATE_NO_WINDOW);
        tk.stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        if tk.status().is_ok() {
            return;
        }
    }
    let deadline = Instant::now() + Duration::from_secs_f64(wait_sec.max(0.0));
    loop {
        let done = {
            let mut c = child.lock().unwrap_or_else(|e| e.into_inner());
            let _ = c.kill();
            matches!(c.try_wait(), Ok(Some(_)) | Err(_))
        };
        if done || Instant::now() > deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Python 对位 `AnalyzeStream`：交互式分析子进程（hammy_server.py，stdin/stdout JSON 行协议；参数经临时 JSON 文件传入）；[`AnalyzeStream::spawn_with`] 为测试 seam。
pub struct AnalyzeStream<'a> {
    child: Arc<Mutex<Child>>,
    /// Python `p.stdin` 对位（child 中 take 出；drop = close → 服务器收 EOF 收尾）。
    stdin: Option<ChildStdin>,
    params_path: PathBuf,
    /// 推理截止时刻（Python `time.time() + _inference_timeout(n)` 对位，
    /// Instant 单调钟等价）。
    deadline: Instant,
    result_rx: mpsc::Receiver<Option<Value>>,
    ready: Arc<(Mutex<bool>, Condvar)>,
    err_tail: Arc<Mutex<VecDeque<String>>>,
    out_thread: Option<JoinHandle<()>>,
    err_thread: Option<JoinHandle<()>>,
    registry_key: usize,
    stop: Option<&'a dyn CancelFlag>,
    /// 子进程异常/停止/超时后置位（Python `self.broken`；仅主线程方法改写）。
    pub broken: bool,
    /// 进程级错误（Python `self._error`；读线程与主线程都会写 → 共享锁）。
    error: Arc<Mutex<String>>,
}

impl<'a> AnalyzeStream<'a> {
    /// Python 对位 `AnalyzeStream.__init__`：venv/脚本预检 → 临时参数文件 → spawn → 注册 → 读线程（失败返回 Python RuntimeError 文案）。
    pub fn new(
        params: &Value,
        video_count: i64,
        stop: Option<&'a dyn CancelFlag>,
        on_log: Option<AnalyzeLogFn>,
    ) -> Result<Self, String> {
        let py = venv_python_path(&venv_dir());
        if !py.is_file() {
            return Err(format!("模块环境不存在: {}", py.display()));
        }
        let script = server_script();
        if !script.is_file() {
            return Err(format!("分析服务脚本不存在: {}", script.display()));
        }
        Self::spawn_with(&py, &script, params, video_count, stop, on_log)
    }

    /// [`AnalyzeStream::new`] 的测试 seam：程序与脚本路径注入。
    fn spawn_with(
        program: &Path,
        script: &Path,
        params: &Value,
        video_count: i64,
        stop: Option<&'a dyn CancelFlag>,
        on_log: Option<AnalyzeLogFn>,
    ) -> Result<Self, String> {
        // Python: fd, self._params_path = tempfile.mkstemp(...)（写入失败 → 删半成品 + RuntimeError）
        let params_path = write_params_tempfile(params)?;

        let mut cmd = Command::new(program);
        hammy_infra::uv_env::apply_python_utf8_env(&mut cmd);
        cmd.arg(script)
            .arg(&params_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // Python 对位 SUBPROCESS_KWARGS["creationflags"] = CREATE_NO_WINDOW
            cmd.creation_flags(hammy_engine::env::CREATE_NO_WINDOW);
        }
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let _ = std::fs::remove_file(&params_path);
                return Err(format!("启动失败: {e}"));
            }
        };
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let child = Arc::new(Mutex::new(child));
        // Python: register_subprocess(self.p)
        let registry_key = register_subprocess(&child);

        // Python: self._deadline = time.time() + _inference_timeout(video_count)
        let deadline = Instant::now() + Duration::from_secs_f64(inference_timeout(video_count));
        let (tx, rx) = mpsc::channel::<Option<Value>>();
        let ready: Arc<(Mutex<bool>, Condvar)> = Arc::new((Mutex::new(false), Condvar::new()));
        let err_tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
        let error: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));

        // stdout 读线程：逐行解析协议；EOF 后投递 None 哨兵
        let out_thread = {
            let tx = tx;
            let ready = Arc::clone(&ready);
            let error = Arc::clone(&error);
            std::thread::Builder::new()
                .name("tagger-out-reader".to_string())
                .spawn(move || {
                    if let Some(r) = stdout {
                        pump_lines(r, |line| match parse_server_line(&line) {
                            ServerLine::Ignore => {}
                            ServerLine::Ready => {
                                let (lk, cv) = &*ready;
                                *lk.lock().unwrap_or_else(|e| e.into_inner()) = true;
                                cv.notify_all();
                            }
                            ServerLine::Log(msg) => {
                                if let Some(f) = &on_log {
                                    let _ = catch_unwind(AssertUnwindSafe(|| f(&msg)));
                                }
                            }
                            ServerLine::Result(vr) => {
                                let _ = tx.send(Some(vr));
                            }
                            ServerLine::Error(msg) => {
                                *error.lock().unwrap_or_else(|e| e.into_inner()) = msg;
                            }
                        });
                    }
                    {
                        let (lk, cv) = &*ready;
                        *lk.lock().unwrap_or_else(|e| e.into_inner()) = true;
                        cv.notify_all();
                    }
                    let _ = tx.send(None);
                })
                .ok()
        };

        // stderr 读线程：尾部 200 行环形缓冲（Python deque(maxlen=200) 对位）
        let err_thread = {
            let err_tail = Arc::clone(&err_tail);
            std::thread::Builder::new()
                .name("tagger-err-reader".to_string())
                .spawn(move || {
                    if let Some(r) = stderr {
                        pump_lines(r, |line| {
                            let mut buf = err_tail.lock().unwrap_or_else(|e| e.into_inner());
                            // Python: line.rstrip()
                            buf.push_back(line.trim_end().to_string());
                            if buf.len() > 200 {
                                buf.pop_front();
                            }
                        });
                    }
                })
                .ok()
        };

        Ok(AnalyzeStream {
            child,
            stdin,
            params_path,
            deadline,
            result_rx: rx,
            ready,
            err_tail,
            out_thread,
            err_thread,
            registry_key,
            stop,
            broken: false,
            error,
        })
    }

    /// Python 对位 `send`：发送一个视频请求（子进程已退出或推理超时返回 false）。
    pub fn send(&mut self, item: &Value) -> bool {
        if self.broken || !child_alive(&self.child) {
            return false;
        }
        if Instant::now() > self.deadline {
            // 超时后不再发送，防管道阻塞无限等
            self.broken = true;
            *self.error.lock().unwrap_or_else(|e| e.into_inner()) = "推理超时".to_string();
            return false;
        }
        let Some(stdin) = self.stdin.as_mut() else {
            self.broken = true;
            return false;
        };
        // Python: json.dumps(item, ensure_ascii=False) + "\n"
        match serde_json::to_string(item) {
            Ok(s) => {
                let payload = s + "\n";
                // Python except (BrokenPipeError, OSError, ValueError): broken = True
                match stdin
                    .write_all(payload.as_bytes())
                    .and_then(|()| stdin.flush())
                {
                    Ok(()) => true,
                    Err(_) => {
                        self.broken = true;
                        false
                    }
                }
            }
            Err(_) => {
                self.broken = true; // Python ValueError（序列化失败）对位
                false
            }
        }
    }

    /// Python 对位 `next_result`：阻塞等待下一个 video_result（停止/超时/子进程退出返回 None）。
    pub fn next_result(&mut self) -> Option<Value> {
        loop {
            if let Some(s) = self.stop {
                if s.is_cancelled() {
                    self.broken = true;
                    return None;
                }
            }
            if Instant::now() > self.deadline {
                self.broken = true;
                *self.error.lock().unwrap_or_else(|e| e.into_inner()) = "推理超时".to_string();
                // Python: _terminate_proc(self.p)（默认 wait_sec=3.0）
                terminate_child(&self.child, 3.0);
                return None;
            }
            match self.result_rx.recv_timeout(Duration::from_millis(250)) {
                Ok(Some(vr)) => return Some(vr),
                Ok(None) => {
                    // stdout EOF
                    self.broken = true;
                    return None;
                }
                // Python: 只信 EOF 哨兵，避免 poll 竞态丢尾部结果
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    self.broken = true;
                    return None;
                }
            }
        }
    }

    /// 等待分析子进程加载与预热就绪；停止/失败/超时返回 false。
    pub fn wait_ready(&mut self, timeout_sec: f64) -> bool {
        let end = self
            .deadline
            .min(Instant::now() + Duration::from_secs_f64(timeout_sec.max(0.0)));
        let (lk, cv) = &*self.ready;
        loop {
            let guard = lk.lock().unwrap_or_else(|e| e.into_inner());
            if *guard {
                break;
            }
            let (guard, _) = cv
                .wait_timeout(guard, Duration::from_millis(100))
                .unwrap_or_else(|e| e.into_inner());
            if *guard {
                break;
            }
            drop(guard);
            if self.stop.is_some_and(|s| s.is_cancelled()) {
                self.broken = true;
                return false;
            }
            if Instant::now() > end {
                self.broken = true;
                *self.error.lock().unwrap_or_else(|e| e.into_inner()) = "引擎启动超时".to_string();
                terminate_child(&self.child, 3.0);
                return false;
            }
        }
        let has_err = !self.error.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        if !child_alive(&self.child) || has_err {
            self.broken = true;
            return false;
        }
        true
    }

    /// 非阻塞版 next_result（无就绪结果返回 None 且不置位 broken）。
    pub fn try_next_result(&mut self) -> Option<Value> {
        if self.broken {
            return None;
        }
        match self.result_rx.try_recv() {
            Ok(Some(vr)) => Some(vr),
            Ok(None) => {
                self.broken = true;
                None
            }
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.broken = true;
                None
            }
        }
    }

    /// Python 对位 `close`：关闭子进程并回收。返回 `{"ok": bool, "error": str|null}`。
    pub fn close(mut self) -> Value {
        let stopped = self.stop.is_some_and(|s| s.is_cancelled());
        if stopped || self.broken {
            // Python: _terminate_proc(self.p, wait_sec=1.0)
            terminate_child(&self.child, 1.0);
        } else {
            // Python: self.p.stdin.close() → 服务器收 EOF 自行收尾退出
            self.stdin = None;
        }
        // Python: wait_sec = 2.0（停止）或 max(10, min(deadline-now, _CLOSE_GRACE_SEC))（优雅等待封顶 30s）
        let wait_sec = if stopped {
            2.0
        } else {
            let left = self
                .deadline
                .checked_duration_since(Instant::now())
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0);
            left.clamp(10.0, CLOSE_GRACE_SEC)
        };
        // Python: self.p.wait(timeout=wait_sec) → TimeoutExpired → _terminate_proc
        let wait_until = Instant::now() + Duration::from_secs_f64(wait_sec.max(0.0));
        loop {
            let done = self
                .child
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_wait()
                .ok()
                .flatten();
            if done.is_some() || Instant::now() >= wait_until {
                if done.is_none() {
                    terminate_child(&self.child, 0.0);
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        // Python: self._out_thread.join(timeout=join_sec)（join_sec 停止 2s、否则 10s）
        let join_secs = if stopped { 2 } else { 10 };
        if let Some(h) = self.out_thread.take() {
            join_timeout(h, Duration::from_secs(join_secs));
        }
        if let Some(h) = self.err_thread.take() {
            join_timeout(h, Duration::from_secs(join_secs));
        }
        // Python: unregister_subprocess(self.p) + os.unlink(self._params_path)
        unregister_subprocess(self.registry_key);
        let _ = std::fs::remove_file(&self.params_path);

        // Python: rc = self.p.returncode if self.p.returncode is not None else -1
        let rc = self
            .child
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .try_wait()
            .ok()
            .flatten()
            .and_then(|s| s.code())
            .unwrap_or(-1);
        if stopped {
            return json!({"ok": false, "error": "已停止"});
        }
        if rc != 0 {
            let error = self.error.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if !error.is_empty() {
                return json!({"ok": false, "error": error});
            }
            // Python: tail = "\n".join(list(self._err_tail)[-20:])
            let tail = {
                let q = self.err_tail.lock().unwrap_or_else(|e| e.into_inner());
                let start = q.len().saturating_sub(20);
                q.iter().skip(start).cloned().collect::<Vec<_>>().join("\n")
            };
            let msg = if tail.is_empty() {
                "子进程异常退出".to_string()
            } else {
                tail_chars(&tail, 500)
            };
            return json!({"ok": false, "error": format!("推理失败: {msg}")});
        }
        json!({"ok": true, "error": null})
    }
}

/// Python 对位 `start_analyze_stream`：启动交互式分析子进程（未就绪/启动失败返回 None）。
pub fn start_analyze_stream<'a>(
    video_count: i64,
    tag_threshold: f64,
    ip_threshold: f64,
    stop: Option<&'a dyn CancelFlag>,
    on_log: Option<AnalyzeLogFn>,
) -> Option<AnalyzeStream<'a>> {
    let status = get_status();
    if status.get("ready").and_then(Value::as_bool) != Some(true) {
        return None;
    }
    let cfg = load_tagger_config();
    let backend = cfg
        .get("backend")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("trt")
        .to_string();
    let precision = if backend == "trt" {
        cfg.get("precision")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("fp16")
            .to_string()
    } else {
        onnx_precision(&cfg)
    };
    let params = json!({
        "backend": backend,
        "precision": precision,
        "char_threshold": tag_threshold,
        "ip_threshold": ip_threshold,
        "general_threshold": tag_threshold,
    });
    match AnalyzeStream::new(&params, video_count, stop, on_log.clone()) {
        Ok(s) => Some(s),
        Err(e) => {
            eprintln!("[tagger] 启动分析引擎失败: {e}");
            if let Some(cb) = on_log {
                cb(&format!("启动分析引擎失败: {e}"));
            }
            None
        }
    }
}

// ═══ 命令编排层（Python `api_mixins/experimental.py` tagger 段对位） ════

/// Python `_push_log` 共用 appendLog 通道（llama_cpp::push_log）。
fn push_log(msg: &str, level: &str) {
    crate::services::llama_cpp::push_log(msg, level);
}

fn tagger_log() -> LogFn {
    Arc::new(|m: &str| push_log(m, "info"))
}

/// 加载单个视频的 tagger 结果；不存在返回 None。
pub fn load_tagger_entry(vid: &str) -> Option<Value> {
    let db = tagger_db_file();
    if !db.exists() {
        return None;
    }
    with_db(&db, TAGGER_SCHEMA, false, |conn| {
        let mut vstmt = conn.prepare("SELECT category FROM tagger_videos WHERE vid = ?1")?;
        let mut vrows = vstmt.query([vid])?;
        let Some(vr) = vrows.next()? else {
            return Ok(None);
        };
        let cat: String = vr.get(0)?;
        let mut entry = json!({
            "character_tags": [],
            "ip_tags": [],
            "general_tags": [],
        });
        if !cat.is_empty() {
            entry["category"] = json!(cat);
        }
        let mut tstmt = conn.prepare(
            "SELECT group_name, name, score FROM tagger_tags WHERE vid = ?1 ORDER BY pos ASC",
        )?;
        let mut trows = tstmt.query([vid])?;
        while let Some(r) = trows.next()? {
            let group: String = r.get(0)?;
            let name: String = r.get(1)?;
            let score: f64 = r.get(2)?;
            if let Some(arr) = entry.get_mut(&group).and_then(Value::as_array_mut) {
                arr.push(json!({"name": name, "score": score}));
            }
        }
        Ok(Some(entry))
    })
    .ok()
    .flatten()
}

/// 批量加载 tagger 结果（vids=None 时全量，保持插入序）。
pub fn load_tagger_map(vids: Option<&[String]>) -> Map<String, Value> {
    let db = tagger_db_file();
    if !db.exists() {
        return Map::new();
    }
    if let Some(keys) = vids {
        if keys.is_empty() {
            return Map::new();
        }
    }
    with_db(&db, TAGGER_SCHEMA, false, |conn| {
        let mut out = Map::new();
        match vids {
            Some(keys) => {
                let mut vstmt = conn.prepare("SELECT category FROM tagger_videos WHERE vid = ?1")?;
                let mut tstmt = conn.prepare(
                    "SELECT group_name, name, score FROM tagger_tags WHERE vid = ?1 ORDER BY pos ASC",
                )?;
                for vid in keys {
                    let mut vrows = vstmt.query([vid])?;
                    let Some(vr) = vrows.next()? else {
                        continue;
                    };
                    let cat: String = vr.get(0)?;
                    let mut entry = json!({
                        "character_tags": [],
                        "ip_tags": [],
                        "general_tags": [],
                    });
                    if !cat.is_empty() {
                        entry["category"] = json!(cat);
                    }
                    let mut trows = tstmt.query([vid])?;
                    while let Some(r) = trows.next()? {
                        let group: String = r.get(0)?;
                        let name: String = r.get(1)?;
                        let score: f64 = r.get(2)?;
                        if let Some(arr) = entry.get_mut(&group).and_then(Value::as_array_mut) {
                            arr.push(json!({"name": name, "score": score}));
                        }
                    }
                    out.insert(vid.clone(), entry);
                }
            }
            None => {
                let mut vstmt =
                    conn.prepare("SELECT vid, category FROM tagger_videos ORDER BY rowid ASC")?;
                let mut vrows = vstmt.query([])?;
                while let Some(r) = vrows.next()? {
                    let vid: String = r.get(0)?;
                    let cat: String = r.get(1)?;
                    let mut entry = json!({
                        "character_tags": [],
                        "ip_tags": [],
                        "general_tags": [],
                    });
                    if !cat.is_empty() {
                        entry["category"] = json!(cat);
                    }
                    out.insert(vid, entry);
                }
                let mut tstmt = conn.prepare(
                    "SELECT vid, group_name, name, score FROM tagger_tags ORDER BY vid, pos ASC",
                )?;
                let mut trows = tstmt.query([])?;
                while let Some(r) = trows.next()? {
                    let vid: String = r.get(0)?;
                    let group: String = r.get(1)?;
                    let name: String = r.get(2)?;
                    let score: f64 = r.get(3)?;
                    if let Some(arr) = out
                        .get_mut(&vid)
                        .and_then(|e| e.get_mut(&group))
                        .and_then(Value::as_array_mut)
                    {
                        arr.push(json!({"name": name, "score": score}));
                    }
                }
            }
        }
        Ok(out)
    })
    .unwrap_or_default()
}

/// 单个 tags entry → (A 组置顶条目, C 组 General 条目)，按分数降序并跳过停用分组。
pub fn tagger_injection(
    entry: &Value,
    lib: Option<&HashMap<String, TermLibEntry>>,
    gen_n: usize,
    disabled_groups: &HashSet<String>,
) -> (
    Vec<hammy_engine::term_recall::TagItem>,
    Vec<hammy_engine::term_recall::TagItem>,
) {
    use hammy_engine::term_recall::TagItem;
    let Some(lib) = lib else {
        return (Vec::new(), Vec::new());
    };
    let mut hits: Vec<(f64, TagItem)> = Vec::new();
    let mut general_hits: Vec<(f64, TagItem)> = Vec::new();
    for key in SEC_KEYS.iter() {
        for t in entry
            .get(*key)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let name = py_or_str(t.get("name"));
            let Some(v) = lib.get(&name.to_lowercase()) else {
                continue;
            };
            if disabled_groups.contains(&v.group) {
                continue;
            }
            let raw_score = match t.get("score") {
                Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
                _ => 0.0,
            };
            let score = -raw_score;
            let item = TagItem {
                keyword: v.zh.clone(),
                description: v.desc.clone(),
                related: name,
                group: v.group.clone(),
            };
            if v.group == GROUP_CHAR_IP {
                hits.push((score, item));
            } else {
                general_hits.push((score, item));
            }
        }
    }
    hits.sort_by(|a, b| a.0.total_cmp(&b.0));
    general_hits.sort_by(|a, b| a.0.total_cmp(&b.0));
    general_hits.truncate(gen_n);
    (
        hits.into_iter().map(|(_, it)| it).collect(),
        general_hits.into_iter().map(|(_, it)| it).collect(),
    )
}

/// 提取已处理视图展示的辅助标签（IP/角色）：返回 `[(展示名, (英文名, 中文名))]`。
pub fn processed_tagger_items(
    entry: &Value,
    lib: Option<&HashMap<String, TermLibEntry>>,
) -> Vec<(String, (String, String))> {
    let mut items = Vec::new();
    for group in ["ip_tags", "character_tags"] {
        let Some(arr) = entry.get(group).and_then(Value::as_array) else {
            continue;
        };
        for t in arr {
            let name = t
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            if name.is_empty() {
                continue;
            }
            let zh = match lib {
                Some(m) => {
                    let Some(hit) = m.get(&name.to_lowercase()) else {
                        continue;
                    };
                    hit.zh.trim().to_string()
                }
                None => String::new(),
            };
            let label = if zh.is_empty() {
                name.to_string()
            } else {
                zh.clone()
            };
            items.push((label, (name.to_string(), zh)));
        }
    }
    items
}

/// 批量加载已处理视频的辅助标签条目。
pub fn load_processed_tagger_map(
    vids: &[String],
) -> HashMap<String, Vec<(String, (String, String))>> {
    let tagger_map = load_tagger_map(Some(vids));
    if tagger_map.is_empty() {
        return HashMap::new();
    }
    let lib = load_term_library_map();
    tagger_map
        .into_iter()
        .filter_map(|(vid, entry)| {
            let items = processed_tagger_items(&entry, lib.as_ref());
            if items.is_empty() {
                None
            } else {
                Some((vid, items))
            }
        })
        .collect()
}

/// 将辅助分类标签结果合并保存到 tagger.db（失败条目不落盘）。
pub fn save_tag_results(results: &Map<String, Value>) -> std::io::Result<()> {
    let valid: Vec<(&String, &Value)> = results
        .iter()
        .filter(|(_, data)| !truthy(data.get("error")))
        .collect();
    if valid.is_empty() {
        return Ok(());
    }
    with_db_tx(&tagger_db_file(), TAGGER_SCHEMA, false, |tx| {
        let mut vstmt =
            tx.prepare("INSERT OR REPLACE INTO tagger_videos (vid, category) VALUES (?1, ?2)")?;
        let mut tstmt = tx.prepare(
            "INSERT OR REPLACE INTO tagger_tags (vid, group_name, name, score, pos)
             VALUES (?1, ?2, ?3, ?4, ?5)",
        )?;
        for (vid, data) in &valid {
            let cat = py_or_str(data.get("category"));
            vstmt.execute(rusqlite::params![vid, cat])?;
            for gkey in SEC_KEYS.iter() {
                for (pos, t) in data
                    .get(*gkey)
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .enumerate()
                {
                    let name = py_or_str(t.get("name"));
                    if name.is_empty() {
                        continue;
                    }
                    let score = t.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                    tstmt.execute(rusqlite::params![vid, gkey, name, score, pos as i64])?;
                }
            }
        }
        Ok(())
    })
}

/// 获取 Hammy-tagger 安装状态与模块配置（Python `get_tagger_status`）。
pub fn get_tagger_status() -> Value {
    let cfg = load_tagger_config();
    let mut status = get_status();
    // Python: status["enabled"] = cfg.get("enabled", False)
    status["enabled"] = cfg.get("enabled").cloned().unwrap_or_else(|| json!(false));
    status["config"] = cfg;
    status
}

/// 提交 tagger 模块配置（Python `set_tagger_config`：values 原地并入模块文件）。
pub fn set_tagger_config(values: &Value) -> Value {
    let patch = values.as_object().cloned().unwrap_or_default();
    let _ = update_tagger_config(|c| {
        for (k, v) in &patch {
            c.insert(k.clone(), v.clone());
        }
        Mutate::Modified
    });
    json!({"ok": true})
}

/// 启用/禁用 Hammy-tagger 功能（Python `set_tagger_enabled`：未安装时仅回显）。
pub fn set_tagger_enabled(enabled: bool) -> Value {
    if !tagger_dir().is_dir() {
        return json!({"ok": true, "enabled": enabled});
    }
    let _ = update_tagger_config(|c| {
        c.insert("enabled".to_string(), json!(enabled));
        Mutate::Modified
    });
    json!({"ok": true, "enabled": enabled})
}

/// 获取 Hammy-tagger 安装选项（GPU 检测；Python `get_tagger_mirrors`）。
pub fn get_tagger_mirrors() -> Value {
    get_mirrors_info()
}

/// 安装 Hammy-tagger 依赖（按后端安装；成功后自动清缓存。Python `install_tagger`）。
pub fn install_tagger(backend: &str) -> Value {
    let Some(_g) = crate::services::gates::try_install_lock() else {
        return json!({"ok": false, "error": "已有模块正在安装，请等待完成后再试"});
    };
    crate::services::gates::install_stop().reset();
    let stop_ref: &dyn CancelFlag = crate::services::gates::install_stop();
    let uv = UvEnv::new(&app_root());
    let mut r = install_dependencies(
        backend,
        &uv,
        &Downloader::new(),
        crate::services::gates::download_controls(),
        Some(tagger_log()),
        Some(stop_ref),
        event_push(),
    );
    if r.get("ok").and_then(Value::as_bool) == Some(true) {
        // Python `_auto_clean_uv_cache`：安装成功后自动清空 UV 包缓存
        let _ = uv.clean_uv_cache(Some(&|m: &str| push_log(m, "info")));
        // Python experimental.py 对位：安装尾部导入预设标签包（r["import"]）
        let imp = match import_preset_terms(None) {
            Ok(imp) => imp,
            Err(e) => {
                let msg = format!("预设标签导入失败（不影响标签生成，可卸载重装重试）: {e}");
                push_log(&msg, "err");
                json!({"imported": 0, "skipped": 0, "error": e})
            }
        };
        r.as_object_mut().unwrap().insert("import".to_string(), imp);
    }
    crate::services::gates::install_stop().reset();
    r
}

/// 删除 Tagger 文件夹与模块数据（Python `remove_tagger` 命令形态，互斥经 gates；模块本体同名函数无锁）。
pub fn remove_tagger_cmd() -> Value {
    let Some(_g) = crate::services::gates::try_install_lock() else {
        return json!({"ok": false, "error": "已有模块正在安装，请等待完成后再卸载"});
    };
    remove_tagger()
}

/// 对选中视频执行辅助分类标签识别（Python `detect_ip_tags` 全编排：GPU 锁 + 文件预检 + 推理/抽帧并行流水线 + 结果落盘）。
pub fn detect_ip_tags(items: &[(String, String)]) -> Value {
    let status = get_status();
    if status.get("ready").and_then(Value::as_bool) != Some(true) {
        return json!({
            "ok": false, "results": {},
            "error": "Hammy-tagger 未安装或未就绪，请先在扩展功能页安装依赖"
        });
    }
    let pcfg = load_tagger_config();
    let frame_cfg = video_sampling_config();
    // Python: threshold = min(1, max(0.1, safe_float(pcfg.get("threshold"), TAG_THRESHOLD)))（max/min 链对 NaN 回落 0.1，clamp 不等价）
    #[allow(clippy::manual_clamp)] // clamp 的 NaN 透传与 Python max/min 链语义不同
    let threshold = safe_float(pcfg.get("threshold").unwrap_or(&Value::Null), TAG_THRESHOLD)
        .max(0.1)
        .min(1.0);

    // ffmpeg 可用性预检（Python: if not ffmpeg_tools.ffmpeg: locate() → 失败报错）
    let mut tools = FFmpegTools::default();
    if let Err(e) = tools.locate(&app_root()) {
        return json!({"ok": false, "results": {}, "error": format!("ffmpeg 不可用: {e}")});
    }

    let Some(_gpu_lock) = crate::services::gates::try_gpu_task_lock() else {
        return json!({"ok": false, "results": {}, "error": "已有 GPU 任务在运行，请等待完成后再试"});
    };
    crate::services::gates::gpu_stop().reset();

    let total = items.len();
    let mut results = Map::new();
    let stop: &dyn CancelFlag = crate::services::gates::gpu_stop();

    push_log(&format!("正在分析 {total} 个视频的IP信息…"), "info");
    let t0 = Instant::now();

    // 仓库文件预检：缺失即报错（安装时保证齐全）
    if let Some(files_err) = ensure_model_files() {
        push_log(&format!("IP分析失败：{files_err}"), "err");
        return json!({
            "ok": false, "results": {}, "ok_count": 0, "total": total,
            "error": files_err
        });
    }

    // 让出显存
    crate::services::llama_cpp::pause_for_task(Some(tagger_log()));

    // 启动推理子进程（与抽帧并行）
    let Some(mut stream) = start_analyze_stream(
        total as i64,
        threshold,
        threshold,
        Some(stop),
        Some(tagger_log()),
    ) else {
        return tagger_engine_unavailable(items, "分析引擎启动失败");
    };
    if !stream.wait_ready(120.0) {
        let close_res = stream.close();
        if stop.is_cancelled() {
            push_log("  分析已停止", "warn");
            return json!({"ok": false, "results": {}, "ok_count": 0, "total": total, "error": "已停止"});
        }
        let err_txt = close_res
            .get("error")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("分析引擎启动失败");
        return tagger_engine_unavailable(items, err_txt);
    }

    // ── 抽帧流水线（线程池 + 有界背压 + send-ahead）──
    let frame_workers = total.clamp(1, 6);
    let max_pending = frame_workers * 4;
    let pipe_depth = 4; // 已 send 未收结果上限

    let items: Arc<Vec<(String, String)>> = Arc::new(items.to_vec());
    let (job_tx, job_rx) = mpsc::channel::<usize>();
    let job_rx: Arc<Mutex<mpsc::Receiver<usize>>> = Arc::new(Mutex::new(job_rx));
    let (res_tx, res_rx) = mpsc::channel::<(usize, Result<Vec<String>, String>)>();
    let workers_closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    for _ in 0..frame_workers {
        let job_rx = Arc::clone(&job_rx);
        let res_tx = res_tx.clone();
        let closed = Arc::clone(&workers_closed);
        let items = Arc::clone(&items);
        let frame_cfg2 = frame_cfg.clone();
        std::thread::Builder::new()
            .name("tagger-frame".to_string())
            .spawn(move || loop {
                let job = {
                    let rx = job_rx.lock().unwrap_or_else(|e| e.into_inner());
                    rx.try_recv().ok()
                };
                let Some(idx) = job else {
                    if closed.load(std::sync::atomic::Ordering::Relaxed) {
                        break; // 关闭标志 + 队列空 → 退出（shutdown 对位）
                    }
                    std::thread::sleep(Duration::from_millis(20));
                    continue;
                };
                // 停止：按 Python 语义 extract_frames_for_tagger 入口直接返回空帧
                if stop.is_cancelled() {
                    let _ = res_tx.send((idx, Ok(Vec::new())));
                    continue;
                }
                let Some((_, vpath)) = items.get(idx) else {
                    let _ = res_tx.send((idx, Err("索引越界".to_string())));
                    continue;
                };
                // 每任务本地构建 VideoCtx（ffmpeg 路径走 env 解析缓存，开销可忽略）
                let tools = FFmpegTools {
                    ffmpeg: ffmpeg_exe(),
                    ffprobe: ffprobe_exe(),
                };
                let ctx = VideoCtx {
                    tools: &tools,
                    runner: &RealSubprocessRunner,
                };
                let frames = extract_frames_for_tagger(vpath, stop, Some(&frame_cfg2), &ctx);
                let _ = res_tx.send((idx, frames));
            })
            .ok();
    }
    // 主线程不再发送结果（worker 各持 clone；全部退出后 recv 返回 Err）
    drop(res_tx);

    let mut pipeline = Pipeline {
        stream: &mut stream,
        sent: HashMap::new(),
        results: &mut results,
        done: 0,
        total,
    };

    let mut pipeline_ok = true;
    let mut next_job = 0usize;
    let mut in_flight = 0usize;
    // 提交循环（Python: for i, vpath in enumerate(video_paths) + max_pending 背压）
    while next_job < total {
        if stop.is_cancelled() {
            break;
        }
        if in_flight >= max_pending {
            // 有界背压：先处理最快完成的一个 + 已就绪的其余（wait(FIRST_COMPLETED) 批量语义）
            match res_rx.recv() {
                Ok((i, r)) => {
                    in_flight -= 1;
                    pipeline_ok = pipeline.deliver(i, r, &items, pipe_depth, stop);
                }
                Err(_) => {
                    pipeline_ok = false;
                    break;
                }
            }
            while pipeline_ok {
                match res_rx.try_recv() {
                    Ok((i, r)) => {
                        in_flight -= 1;
                        pipeline_ok = pipeline.deliver(i, r, &items, pipe_depth, stop);
                    }
                    Err(_) => break,
                }
            }
            if !pipeline_ok {
                break;
            }
        }
        let _ = job_tx.send(next_job);
        in_flight += 1;
        next_job += 1;
    }
    // 排空剩余抽帧任务
    while in_flight > 0 && pipeline_ok {
        match res_rx.recv() {
            Ok((i, r)) => {
                in_flight -= 1;
                pipeline_ok = pipeline.deliver(i, r, &items, pipe_depth, stop);
            }
            Err(_) => {
                pipeline_ok = false;
                break;
            }
        }
    }
    // 收尾排空：收取已 send 的结果
    while !pipeline.sent.is_empty() && pipeline_ok {
        match pipeline.stream.next_result() {
            Some(vr) => pipeline.record_result(vr),
            None => break, // Python: pipeline_ok = False 后 while 退出，此后不再读
        }
    }
    // Python: ex.shutdown(wait=False, cancel_futures=True)（清空未开工队列，不 join 残留线程）
    loop {
        let drained = {
            let rx = job_rx.lock().unwrap_or_else(|e| e.into_inner());
            rx.try_recv().is_ok()
        };
        if !drained {
            break;
        }
    }
    workers_closed.store(true, std::sync::atomic::Ordering::Relaxed);
    drop(job_tx);

    // 解构丢弃 Pipeline 结束借用；close 需 stream 所有权、落盘需本地 results
    let Pipeline { .. } = pipeline;

    // 收尾：关闭引擎并补记未出结果的视频
    let close_result = stream.close();
    let stopped = stop.is_cancelled();
    if stopped {
        push_log("  分析已停止", "warn");
    } else if close_result.get("ok").and_then(Value::as_bool) != Some(true) {
        let err_txt = close_result
            .get("error")
            .map(value_to_str)
            .unwrap_or_else(|| "推理中断".to_string());
        for (vid, _) in items.iter() {
            if !results.contains_key(vid) {
                results.insert(
                    vid.clone(),
                    json!({"character_tags": [], "ip_tags": [], "error": err_txt}),
                );
            }
        }
        push_log(
            &format!(
                "  推理中断: {}",
                err_txt.chars().take(200).collect::<String>()
            ),
            "err",
        );
    }

    // 保存结果（取消/失败时保留已完成部分）
    if let Err(e) = save_tag_results(&results) {
        push_log(&format!("  标签结果落盘失败: {e}"), "err");
    }

    let ok_count = results.values().filter(|r| !truthy(r.get("error"))).count();
    if stopped {
        push_log(
            &format!("IP分析已停止（完成 {ok_count}/{total}，结果已保存）"),
            "warn",
        );
        return json!({
            "ok": false, "results": results, "ok_count": ok_count,
            "total": total, "error": "已停止"
        });
    }
    if close_result.get("ok").and_then(Value::as_bool) != Some(true) {
        let err_txt = close_result
            .get("error")
            .map(value_to_str)
            .unwrap_or_else(|| "推理失败".to_string());
        push_log(
            &format!(
                "IP分析中止：{}",
                err_txt.chars().take(200).collect::<String>()
            ),
            "err",
        );
        return json!({
            "ok": false, "results": results, "ok_count": ok_count,
            "total": total, "error": err_txt
        });
    }
    push_log(
        &format!(
            "IP分析完成：成功 {ok_count}/{total}（耗时 {:.1}s）",
            t0.elapsed().as_secs_f64()
        ),
        "info",
    );
    json!({"ok": true, "results": results, "ok_count": ok_count, "total": total, "error": null})
}

/// 推理结果收集状态（Python `_record_result` 闭包 nonlocal 的 struct 化）。
struct Pipeline<'a, 's> {
    stream: &'s mut AnalyzeStream<'a>,
    /// 已 send 未收：idx → (video_id, 显示名)（Python `sent` dict 对位）。
    sent: HashMap<usize, (String, String)>,
    results: &'s mut Map<String, Value>,
    done: usize,
    total: usize,
}

impl Pipeline<'_, '_> {
    /// Python 对位 `_record_result`（done 先自增；未知 index 不记录；错误条目记 error 形态）。
    fn record_result(&mut self, vr: Value) {
        self.done += 1;
        // Python: vi = int(vr.get("index", -1))——失败按 -1 处理
        let vi = safe_int_opt(vr.get("index")).unwrap_or(-1);
        // Python: vid, name = sent.pop(vi, (None, f"视频{vi + 1}"))
        let Some((vid, name)) = sent_remove(&mut self.sent, vi) else {
            return;
        };
        if truthy(vr.get("error")) {
            let err = vr.get("error").map(value_to_str).unwrap_or_default();
            self.results.insert(
                vid,
                json!({"character_tags": [], "ip_tags": [], "error": err}),
            );
            push_log(
                &format!("  [{}/{}] {name} — 分析失败: {err}", self.done, self.total),
                "err",
            );
        } else {
            let mut entry = json!({
                "character_tags": vr.get("character_tags").cloned().unwrap_or(json!([])),
                "ip_tags": vr.get("ip_tags").cloned().unwrap_or(json!([])),
                "general_tags": vr.get("general_tags").cloned().unwrap_or(json!([])),
                "error": null,
            });
            if truthy(vr.get("category")) {
                // Python: entry["category"] = str(vr["category"])
                entry["category"] =
                    Value::String(vr.get("category").map(value_to_str).unwrap_or_default());
            }
            // Python: cat = entry.get("category") or "?"
            let cat = entry
                .get("category")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("?");
            let tag_names = |v: Option<&Value>| -> String {
                let names: Vec<&str> = v
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|t| t.get("name").and_then(Value::as_str))
                            .collect()
                    })
                    .unwrap_or_default();
                // Python: ", ".join(...) or "无"
                if names.is_empty() {
                    "无".to_string()
                } else {
                    names.join(", ")
                }
            };
            let chars = tag_names(entry.get("character_tags"));
            let ips = tag_names(entry.get("ip_tags"));
            push_log(
                &format!(
                    "  [{}/{}] {name} — {} | 角色: {chars} | IP: {ips}",
                    self.done,
                    self.total,
                    cat.to_uppercase()
                ),
                "info",
            );
            self.results.insert(vid, entry);
        }
        // Python: js_pusher.push("setProgress", done, total)
        push_event(
            "setProgress",
            &[json!(self.done as i64), json!(self.total as i64)],
        );
    }

    /// Python 对位 `_drain_ready`：机会性排空——收走已就绪结果。
    fn drain_ready(&mut self) {
        while let Some(vr) = self.stream.try_next_result() {
            self.record_result(vr);
        }
    }

    /// Python 对位 `_deliver_frame`（有帧送推理，无帧记失败；停止/管道满/引擎终止返回 false）。
    fn deliver(
        &mut self,
        idx: usize,
        frame_res: Result<Vec<String>, String>,
        items: &[(String, String)],
        pipe_depth: usize,
        stop: &dyn CancelFlag,
    ) -> bool {
        if stop.is_cancelled() {
            return false;
        }
        let Some((vid, vpath)) = items.get(idx) else {
            return false;
        };
        let name = std::path::Path::new(vpath)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| vpath.clone());
        // 先机会性排空
        self.drain_ready();
        // Python: if stream.broken——同模块内直读字段
        if self.stream.broken {
            return false;
        }
        let frames = match frame_res {
            Ok(f) => f,
            Err(e) => {
                self.done += 1;
                let msg = format!("抽帧异常: {}", e.chars().take(100).collect::<String>());
                self.results.insert(
                    vid.clone(),
                    json!({"character_tags": [], "ip_tags": [], "error": msg}),
                );
                push_log(
                    &format!("  [{}/{}] {name} — {msg}", self.done, self.total),
                    "err",
                );
                push_event(
                    "setProgress",
                    &[json!(self.done as i64), json!(self.total as i64)],
                );
                return true;
            }
        };
        if frames.is_empty() {
            self.done += 1;
            self.results.insert(
                vid.clone(),
                json!({"character_tags": [], "ip_tags": [], "error": "抽帧失败"}),
            );
            push_log(
                &format!("  [{}/{}] {name} — 抽帧失败", self.done, self.total),
                "err",
            );
            push_event(
                "setProgress",
                &[json!(self.done as i64), json!(self.total as i64)],
            );
            return true;
        }
        // 管道满 → 阻塞收取一条腾位
        while self.sent.len() >= pipe_depth {
            match self.stream.next_result() {
                Some(vr) => self.record_result(vr),
                None => return false,
            }
        }
        // Python: stream.send({"index": i, "name": name, "frames": frames})
        let item = json!({"index": idx as i64, "name": name, "frames": frames, "pretrimmed": true});
        if !self.stream.send(&item) {
            self.done += 1;
            self.results.insert(
                vid.clone(),
                json!({"character_tags": [], "ip_tags": [], "error": "推理中断"}),
            );
            push_log(
                &format!(
                    "  [{}/{}] {name} — 推理中断（引擎已退出）",
                    self.done, self.total
                ),
                "err",
            );
            push_event(
                "setProgress",
                &[json!(self.done as i64), json!(self.total as i64)],
            );
            return false;
        }
        self.sent.insert(idx, (vid.clone(), name));
        true
    }
}

/// Python `sent.pop(vi, (None, ...))` 对位：负数 index（-1）不命中。
fn sent_remove(sent: &mut HashMap<usize, (String, String)>, vi: i64) -> Option<(String, String)> {
    if vi < 0 {
        return None;
    }
    sent.remove(&(vi as usize))
}

/// 引擎启动失败：不逐个抽帧。
fn tagger_engine_unavailable(items: &[(String, String)], error: &str) -> Value {
    let total = items.len();
    let mut results = Map::new();
    for (vid, _) in items {
        results.insert(
            vid.clone(),
            json!({"character_tags": [], "ip_tags": [], "error": error}),
        );
    }
    push_log(&format!("IP分析失败：{}", trunc200(error)), "err");
    json!({"ok": false, "results": results, "ok_count": 0, "total": total, "error": error})
}

/// General 标签展示/使用个数（存储为全量，截取在消费侧）；Python 对位 `_general_count`。
fn general_count() -> usize {
    safe_int(
        load_tagger_config()
            .get("general_count")
            .unwrap_or(&Value::Null),
        15,
    )
    .max(0) as usize
}

/// 获取指定视频的可展示 tagger 标签（仅映射命中，附中文=库 keyword）。
pub fn get_tagger_tags(video_id: &str) -> Value {
    let Some(entry) = load_tagger_entry(video_id) else {
        return json!({"ok": false, "character_tags": [], "ip_tags": [], "general_tags": []});
    };
    let lib = load_term_library_map();
    let gen_n = general_count();
    let mut data = Map::new();
    data.insert("ok".to_string(), Value::Bool(true));
    if let Some(obj) = entry.as_object() {
        for (k, v) in obj {
            data.insert(k.clone(), v.clone());
        }
    }
    for group in ["character_tags", "ip_tags", "general_tags"] {
        let arr = data
            .get(group)
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut out: Vec<Value> = match &lib {
            None => arr,
            Some(lib) => arr
                .into_iter()
                .filter_map(|mut t| {
                    let v = lib.get(&py_or_str(t.get("name")).to_lowercase())?;
                    t["zh"] = json!(v.zh);
                    t["desc"] = json!(v.desc);
                    Some(t)
                })
                .collect(),
        };
        if group == "general_tags" {
            out.truncate(gen_n);
        }
        data.insert(group.to_string(), Value::Array(out));
    }
    Value::Object(data)
}

/// 删除指定视频的一条 tagger 标签（返回 char_ip=角色/IP 段是否仍非空）。
pub fn delete_tagger_tag(video_id: &str, group: &str, name: &str) -> Value {
    if group != "character_tags" && group != "ip_tags" && group != "general_tags" {
        return json!({"ok": false, "error": format!("无效的标签组: {group}")});
    }
    let db = tagger_db_file();
    if !db.exists() {
        return json!({"ok": true, "char_ip": false});
    }
    match with_db_tx(&db, TAGGER_SCHEMA, false, |tx| {
        tx.execute(
            "DELETE FROM tagger_tags WHERE vid = ?1 AND group_name = ?2 AND name = ?3",
            rusqlite::params![video_id, group, name],
        )?;
        let char_ip = tx
            .query_row(
                "SELECT 1 FROM tagger_tags
                 WHERE vid = ?1 AND group_name IN ('character_tags', 'ip_tags') LIMIT 1",
                [video_id],
                |r| r.get::<_, i64>(0),
            )
            .is_ok();
        Ok(char_ip)
    }) {
        Ok(char_ip) => json!({"ok": true, "char_ip": char_ip}),
        Err(e) => json!({"ok": false, "error": format!("保存标签失败: {e}")}),
    }
}

/// 视频 ID → 可展示标签名列表（英文名+中文名）。
pub fn get_tagger_all_tags() -> Value {
    let lib = load_term_library_map();
    let gen_n = general_count();
    let store = load_tagger_map(None);
    let mut out = Map::new();
    for (vid, data) in store {
        let mut names: Vec<String> = Vec::new();
        for group in ["character_tags", "ip_tags", "general_tags"] {
            let Some(arr) = data.get(group).and_then(Value::as_array) else {
                continue;
            };
            let mut taken = 0usize;
            for t in arr {
                let n = py_or_str(t.get("name"));
                if n.is_empty() {
                    continue;
                }
                let entry = lib.as_ref().and_then(|m| m.get(&n.to_lowercase()));
                if lib.is_some() && entry.is_none() {
                    continue;
                }
                if group == "general_tags" {
                    if taken >= gen_n {
                        break;
                    }
                    taken += 1;
                }
                if !names.contains(&n) {
                    names.push(n.clone());
                }
                if let Some(v) = entry {
                    if !v.zh.is_empty() && !names.contains(&v.zh) {
                        names.push(v.zh.clone());
                    }
                }
            }
        }
        if !names.is_empty() {
            out.insert(vid, json!(names));
        }
    }
    Value::Object(out)
}

/// 清除所有已保存的 tagger 标签。
pub fn clear_tagger_tags() -> Value {
    let db = tagger_db_file();
    if db.exists() {
        if let Err(e) = with_db_tx(&db, TAGGER_SCHEMA, false, |tx| {
            tx.execute("DELETE FROM tagger_videos", [])?;
            Ok(())
        }) {
            return json!({"ok": false, "error": format!("清除标签失败: {e}")});
        }
    }
    json!({"ok": true, "message": "已清除所有IP标签数据"})
}

/// 返回已有 IP 标签数据的视频 ID 列表。
pub fn get_tagger_tagged_ids() -> Value {
    let db = tagger_db_file();
    if !db.exists() {
        return json!([]);
    }
    let vids = with_db(&db, TAGGER_SCHEMA, false, |conn| {
        let mut stmt = conn.prepare(
            "SELECT DISTINCT vid FROM tagger_tags
             WHERE group_name IN ('character_tags', 'ip_tags')",
        )?;
        let res = stmt
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(res)
    })
    .unwrap_or_default();
    json!(vids)
}

/// 返回视频 ID → 分类。
pub fn get_tagger_category_ids() -> Value {
    let db = tagger_db_file();
    if !db.exists() {
        return json!({});
    }
    let pairs = with_db(&db, TAGGER_SCHEMA, false, |conn| {
        let mut stmt = conn.prepare("SELECT vid, category FROM tagger_videos WHERE category != ''")?;
        let res = stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(res)
    })
    .unwrap_or_default();
    let mut out = Map::new();
    for (vid, cat) in pairs {
        out.insert(vid, Value::String(cat));
    }
    Value::Object(out)
}

/// 重命名 tagger 数据库中的视频 ID。
pub fn rename_tagger_vid(old_vid: &str, new_vid: &str) {
    let db = tagger_db_file();
    if !db.exists() {
        return;
    }
    let _ = with_db_tx(&db, TAGGER_SCHEMA, false, |tx| {
        let exists = tx
            .query_row(
                "SELECT 1 FROM tagger_videos WHERE vid = ?1",
                [old_vid],
                |r| r.get::<_, i64>(0),
            )
            .is_ok();
        if !exists {
            return Ok(());
        }
        tx.execute("DELETE FROM tagger_videos WHERE vid = ?1", [new_vid])?;
        tx.execute(
            "UPDATE tagger_videos SET vid = ?1 WHERE vid = ?2",
            rusqlite::params![new_vid, old_vid],
        )?;
        Ok(())
    });
}

// ═══ 测试 ═══════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::test_util::test_lock;
    use crate::services::workspace_paths::set_workspace_root_for_tests;
    use crate::services::workspace_store::reset_for_tests;
    use hammy_engine::similarity::AtomicCancel;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hammy_tagger_{name}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn set_roots(ws: PathBuf, app: PathBuf) {
        set_workspace_root_for_tests(ws);
        reset_for_tests();
        crate::services::env::set_app_root_for_tests(app);
        reset_for_tests();
    }

    fn find_python() -> Option<String> {
        let path_var = std::env::var("PATH").unwrap_or_default();
        crate::services::env::find_in_path("python", &path_var)
    }

    fn gpu(has_nvidia: bool, name: &str, cuda_max: &str) -> GpuInfo {
        GpuInfo {
            has_nvidia,
            gpu_name: name.to_string(),
            cuda_max: cuda_max.to_string(),
            ..GpuInfo::default()
        }
    }

    // ── 常量表 ──

    /// 常量表逐值锁定（与 Python :42-66 对照）。
    #[test]
    fn constants_table_locked() {
        assert_eq!(REPO_ID, "DoremySL/Hammy-tagger-onnx");
        assert_eq!(TAG_THRESHOLD, 0.75);
        assert_eq!(PRESET_TERMS_FILE, "preset_terms.json");
        assert_eq!(GROUP_CHAR_IP, "Hammy-tagger");
        assert_eq!(SEC_KEYS, ["character_tags", "ip_tags", "general_tags"]);
        assert_eq!(
            SHARED_FILES,
            &[
                "config.json",
                "char_ip_map.json",
                "preset_terms.json",
                "hammy_tagger.py",
                "hammy_server.py",
            ]
        );
        assert_eq!(TRT_FILES, &["build_trt.py"]);
        assert_eq!(PROBE_FILE, "webgpu_probe.py");
        assert_eq!(
            WEBGPU_PACKAGES,
            &[
                "numpy",
                "pillow",
                "onnxruntime==1.32.0",
                "onnxruntime-ep-webgpu==0.6.0"
            ]
        );
        assert_eq!(CPU_PACKAGES, &["numpy", "pillow", "onnxruntime==1.32.0"]);
        assert_eq!(
            CRITICAL_SHARED,
            &[
                "config.json",
                "char_ip_map.json",
                "hammy_tagger.py",
                "hammy_server.py"
            ]
        );
        assert_eq!(INSTALL_TIMEOUT_SEC, 2400.0);
        assert_eq!(BUILD_TIMEOUT_SEC, 1800.0);
        assert_eq!(PROBE_TIMEOUT_SEC, 60.0);
        assert_eq!(INFERENCE_BASE_SEC, 240.0);
        assert_eq!(INFERENCE_PER_VIDEO_SEC, 120.0);
    }

    /// 路径派生（作者/仓库 布局）。
    #[test]
    fn path_layout() {
        let _g = test_lock();
        let app = temp("layout_app");
        set_roots(temp("layout_ws"), app.clone());
        assert_eq!(tagger_dir(), app.join("Tagger"));
        assert_eq!(venv_dir(), app.join("Tagger").join("venv"));
        assert_eq!(model_dir(), app.join("Tagger").join("models"));
        assert_eq!(
            repo_dir(),
            app.join("Tagger")
                .join("models")
                .join("DoremySL")
                .join("Hammy-tagger-onnx")
        );
        assert_eq!(engines_dir(), repo_dir().join("engines"));
        assert_eq!(engine_path(), engines_dir().join("tagger.trt"));
        assert_eq!(
            onnx_path("fp32"),
            repo_dir().join("fp32-onnx").join("tagger.onnx")
        );
        assert_eq!(server_script(), repo_dir().join("hammy_server.py"));
    }

    // ── TRT 显卡判定 ──

    /// trt_gpu_issue 分支：无 NVIDIA / pre-Turing 各型号 / CUDA 过低 / 边界值（GTX 1660 不拦）。
    #[test]
    fn trt_gpu_issue_branches() {
        // 无 NVIDIA
        assert_eq!(
            trt_gpu_issue(&gpu(false, "", "")),
            Some(
                "未检测到 NVIDIA 显卡。Hammy-tagger 使用 TensorRT 推理，需要 GTX 16xx / RTX 20xx 及以上的 NVIDIA GPU"
                    .to_string()
            )
        );
        // pre-Turing：正则各分支
        assert_eq!(
            trt_gpu_issue(&gpu(true, "NVIDIA GeForce GTX 1060", "13.3")),
            Some(
                "显卡（NVIDIA GeForce GTX 1060）低于 TensorRT 支持的最低架构（sm_75），需要 GTX 16xx / RTX 20xx 及以上"
                    .to_string()
            )
        );
        assert!(trt_gpu_issue(&gpu(true, "GTX 960", "13.3")).is_some());
        assert!(trt_gpu_issue(&gpu(true, "GT 730", "13.3")).is_some());
        assert!(trt_gpu_issue(&gpu(true, "NVIDIA GeForce MX450", "13.3")).is_some());
        assert!(trt_gpu_issue(&gpu(true, "Quadro P1000", "13.3")).is_some());
        assert!(trt_gpu_issue(&gpu(true, "NVS 810", "13.3")).is_some());
        // CUDA 版本过低
        assert_eq!(
            trt_gpu_issue(&gpu(true, "NVIDIA GeForce RTX 4070", "12.4")),
            Some(
                "驱动支持的 CUDA 版本过低（12.4），TensorRT 需要 CUDA 13 及以上驱动，请先升级显卡驱动"
                    .to_string()
            )
        );
        // Python 元组前缀比较：(13,) < (13, 0) → 过低
        assert!(trt_gpu_issue(&gpu(true, "NVIDIA GeForce RTX 4070", "13")).is_some());
        // 通过：13.0 / 13.3 / 空 cuda_max（跳过检查）/ GTX 1660（Turing）
        assert_eq!(
            trt_gpu_issue(&gpu(true, "NVIDIA GeForce RTX 4070", "13.0")),
            None
        );
        assert_eq!(
            trt_gpu_issue(&gpu(true, "NVIDIA GeForce RTX 4070", "13.3")),
            None
        );
        assert_eq!(
            trt_gpu_issue(&gpu(true, "NVIDIA GeForce RTX 4070", "")),
            None
        );
        assert_eq!(
            trt_gpu_issue(&gpu(true, "NVIDIA GeForce GTX 1660", "13.3")),
            None
        );
    }

    /// resolve_precision 分支：按 Tensor Core 判定（有 Tensor Core 用 fp16）。
    #[test]
    fn resolve_precision_branches() {
        let rtx = gpu(true, "NVIDIA GeForce RTX 4070", "13.3");
        let gtx = gpu(true, "NVIDIA GeForce GTX 1660", "13.3");
        assert_eq!(resolve_precision(&rtx), "fp16");
        assert_eq!(resolve_precision(&gtx), "fp32");
        assert_eq!(
            resolve_precision(&gpu(true, "NVIDIA GeForce RTX 3060", "")),
            "fp16"
        );
        assert_eq!(
            resolve_precision(&gpu(true, "NVIDIA GeForce GTX 1080", "")),
            "fp32"
        );
    }

    /// onnx_precision：只接受 fp16/fp32，其余/缺失回退 fp32。
    #[test]
    fn onnx_precision_branches() {
        assert_eq!(onnx_precision(&json!({"precision": "fp16"})), "fp16");
        assert_eq!(onnx_precision(&json!({"precision": "fp32"})), "fp32");
        assert_eq!(onnx_precision(&json!({"precision": ""})), "fp32");
        assert_eq!(onnx_precision(&json!({"precision": "int8"})), "fp32");
        assert_eq!(onnx_precision(&json!({})), "fp32");
        assert_eq!(onnx_precision(&json!({"precision": 16})), "fp32");
    }

    // ── 超时公式 ──

    /// _inference_timeout：240 + 120 × max(1, n)。
    #[test]
    fn inference_timeout_formula() {
        assert_eq!(inference_timeout(0), 360.0);
        assert_eq!(inference_timeout(1), 360.0);
        assert_eq!(inference_timeout(3), 600.0);
        assert_eq!(inference_timeout(-5), 360.0);
    }

    // ── load_term_library_map ──

    /// Python 测试直译 TestTaggerInjection：注入拆分（A 组置顶/G 组查询词/库外丢弃）。
    #[test]
    fn tagger_injection_split() {
        let lib = HashMap::from([
            (
                "hakurei_reimu".to_string(),
                TermLibEntry {
                    zh: "灵梦".into(),
                    desc: "红白".into(),
                    group: GROUP_CHAR_IP.into(),
                },
            ),
            (
                "touhou".to_string(),
                TermLibEntry {
                    zh: "东方".into(),
                    desc: String::new(),
                    group: GROUP_CHAR_IP.into(),
                },
            ),
            (
                "school_uniform".to_string(),
                TermLibEntry {
                    zh: "制服".into(),
                    desc: String::new(),
                    group: "Hammy-tagger-G".into(),
                },
            ),
            (
                "unknown_tag".to_string(),
                TermLibEntry {
                    zh: "库外有词条但输出未含".into(),
                    desc: String::new(),
                    group: "Hammy-tagger-G".into(),
                },
            ),
        ]);
        let entry = json!({
            "character_tags": [{"name": "hakurei_reimu", "score": 0.9}],
            "ip_tags": [{"name": "touhou", "score": 0.8}],
            "general_tags": [
                {"name": "school_uniform", "score": 0.7},
                {"name": "not_in_lib", "score": 0.6},
            ],
        });
        let empty_dg = HashSet::new();
        let (hits, gen_hits) = tagger_injection(&entry, Some(&lib), 15, &empty_dg);
        let hit_kws: Vec<&str> = hits.iter().map(|h| h.keyword.as_str()).collect();
        let gen_kws: Vec<&str> = gen_hits.iter().map(|h| h.keyword.as_str()).collect();
        assert_eq!(hit_kws, ["灵梦", "东方"]);
        assert_eq!(gen_kws, ["制服"]);

        let (hits, gen_hits) = tagger_injection(&entry, Some(&lib), 0, &empty_dg);
        assert!(gen_hits.is_empty());
        assert_eq!(hits.len(), 2);

        let dg_char = HashSet::from([GROUP_CHAR_IP.to_string()]);
        let (hits, gen_hits) = tagger_injection(&entry, Some(&lib), 15, &dg_char);
        assert!(hits.is_empty());
        assert_eq!(gen_hits.len(), 1);

        let dg_gen = HashSet::from(["Hammy-tagger-G".to_string()]);
        let (hits, gen_hits) = tagger_injection(&entry, Some(&lib), 15, &dg_gen);
        assert_eq!(hits.len(), 2);
        assert!(gen_hits.is_empty());

        let (hits, gen_hits) = tagger_injection(&entry, None, 15, &empty_dg);
        assert!(hits.is_empty());
        assert!(gen_hits.is_empty());
    }

    /// load_term_library_map：读取 + 版本失效 + 组过滤 + 重复首见。
    #[test]
    fn load_term_library_map_read_cache_and_dedup() {
        let _g = test_lock();
        let app = temp("lib_app");
        set_roots(temp("lib_ws"), app.clone());
        assert!(load_term_library_map().is_none());
        crate::services::prompts::save_term_library(
            &json!([
                {"keyword": "一个女孩", "description": "", "related": "1girl", "group": "Hammy-tagger"},
                {"keyword": "东方Project", "description": "", "related": "touhou", "group": "Hammy-tagger"},
                {"keyword": "制服", "description": "", "related": "", "group": "画质"},
                {"keyword": "重复二", "description": "", "related": "1girl", "group": "Hammy-tagger"}
            ]),
            &json!("on"),
            None,
        )
        .unwrap();
        let m1 = load_term_library_map().unwrap();
        assert_eq!(m1.get("1girl").map(|e| e.zh.as_str()), Some("一个女孩"));
        assert_eq!(m1.get("touhou").map(|e| e.zh.as_str()), Some("东方Project"));
        assert_eq!(m1.len(), 2);

        // 版本号递增后自动刷新
        crate::services::prompts::save_term_library(
            &json!([
                {"keyword": "新内容", "description": "", "related": "changed", "group": "Hammy-tagger"}
            ]),
            &json!("on"),
            None,
        )
        .unwrap();
        let m2 = load_term_library_map().unwrap();
        assert!(m2.contains_key("changed"));
        assert!(!m2.contains_key("1girl"));
    }

    // ── get_status ──

    /// get_status 键序（dir_exists → backend → precision → ready）与伪造布局下的取值。
    #[test]
    fn get_status_key_order_and_layout() {
        let _g = test_lock();
        let app = temp("status_app");
        set_roots(temp("status_ws"), app.clone());
        // 全空：未安装形态
        let st = get_status();
        let keys: Vec<&str> = st.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(keys, ["dir_exists", "backend", "precision", "ready"]);
        assert_eq!(st["dir_exists"], false);
        assert_eq!(st["backend"], "trt");
        assert_eq!(st["precision"], "");
        assert_eq!(st["ready"], false);
        // 伪造布局：venv + 关键共享文件 + 引擎 + 配置精度
        std::fs::create_dir_all(venv_dir().join("Scripts")).unwrap();
        std::fs::write(venv_python_path(&venv_dir()), b"py").unwrap();
        std::fs::create_dir_all(repo_dir()).unwrap();
        for n in CRITICAL_SHARED {
            std::fs::write(repo_dir().join(n), b"x").unwrap();
        }
        std::fs::create_dir_all(engines_dir()).unwrap();
        std::fs::write(engine_path(), b"x").unwrap();
        update_tagger_config(|c| {
            c.insert("precision".to_string(), json!("fp32"));
            Mutate::Modified
        })
        .unwrap();
        reset_for_tests();
        let st = get_status();
        assert_eq!(st["dir_exists"], true);
        assert_eq!(st["backend"], "trt");
        assert_eq!(st["precision"], "fp32");
        assert_eq!(st["ready"], true);
        // 引擎缺失 → ready 翻假
        std::fs::remove_file(engines_dir().join("tagger.trt")).unwrap();
        assert_eq!(get_status()["ready"], false);
        // 关键共享文件缺失 → ready 翻假
        std::fs::write(engines_dir().join("tagger.trt"), b"x").unwrap();
        std::fs::remove_file(repo_dir().join("config.json")).unwrap();
        assert_eq!(get_status()["ready"], false);
        // WebGPU / CPU：按配置精度检查 ONNX 就绪
        std::fs::write(repo_dir().join("config.json"), b"x").unwrap();
        std::fs::create_dir_all(repo_dir().join("fp32-onnx")).unwrap();
        std::fs::write(onnx_path("fp32"), b"x").unwrap();
        std::fs::remove_file(engine_path()).unwrap();
        for backend in ["webgpu", "ort"] {
            update_tagger_config(|c| {
                c.insert("backend".to_string(), json!(backend));
                Mutate::Modified
            })
            .unwrap();
            reset_for_tests();
            let st = get_status();
            assert_eq!(st["backend"], backend);
            assert_eq!(st["precision"], "fp32");
            assert_eq!(st["ready"], true, "backend={backend}");
        }
        // WebGPU fp16：改用配置里的 fp16-onnx
        std::fs::create_dir_all(repo_dir().join("fp16-onnx")).unwrap();
        std::fs::write(onnx_path("fp16"), b"x").unwrap();
        update_tagger_config(|c| {
            c.insert("backend".to_string(), json!("webgpu"));
            c.insert("precision".to_string(), json!("fp16"));
            Mutate::Modified
        })
        .unwrap();
        reset_for_tests();
        let st = get_status();
        assert_eq!(st["precision"], "fp16");
        assert_eq!(st["ready"], true);
        std::fs::remove_file(onnx_path("fp16")).unwrap();
        assert_eq!(get_status()["ready"], false);
        // 非法/缺失精度回退 fp32
        update_tagger_config(|c| {
            c.insert("precision".to_string(), json!("bad"));
            Mutate::Modified
        })
        .unwrap();
        reset_for_tests();
        let st = get_status();
        assert_eq!(st["precision"], "fp32");
        assert_eq!(st["ready"], true);
        std::fs::remove_file(onnx_path("fp32")).unwrap();
        assert_eq!(get_status()["ready"], false);
    }

    /// ensure_model_files：按配置精度检查 ONNX 文件，缺失/非法精度回退 fp32。
    #[test]
    fn ensure_model_files_uses_configured_onnx_precision() {
        let _g = test_lock();
        let app = temp("emf_app");
        set_roots(temp("emf_ws"), app.clone());
        std::fs::create_dir_all(repo_dir()).unwrap();
        for n in CRITICAL_SHARED {
            std::fs::write(repo_dir().join(n), b"x").unwrap();
        }
        std::fs::create_dir_all(repo_dir().join("fp16-onnx")).unwrap();
        std::fs::write(onnx_path("fp16"), b"x").unwrap();
        update_tagger_config(|c| {
            c.insert("backend".to_string(), json!("webgpu"));
            c.insert("precision".to_string(), json!("fp16"));
            Mutate::Modified
        })
        .unwrap();
        reset_for_tests();
        assert_eq!(ensure_model_files(), None);
        // 缺精度回退 fp32
        update_tagger_config(|c| {
            c.insert("precision".to_string(), json!(""));
            Mutate::Modified
        })
        .unwrap();
        reset_for_tests();
        let err = ensure_model_files().unwrap();
        assert!(err.contains("fp32-onnx/tagger.onnx"), "{err}");
        // 补齐 fp32-onnx 后就绪
        std::fs::create_dir_all(repo_dir().join("fp32-onnx")).unwrap();
        std::fs::write(onnx_path("fp32"), b"x").unwrap();
        assert_eq!(ensure_model_files(), None);
    }

    // ── 抽帧参数构造 ──

    #[test]
    fn video_sampling_config_defaults() {
        let c = video_sampling_config();
        assert_eq!(c.sampling_points, 11);
        assert_eq!(c.frames_per_point, 1);
        assert_eq!(c.frame_max_side, TAGGER_MAX_SIDE);
    }

    /// per_point_frames：每点位取首个存活帧（-1 亦视为一个点位）。
    #[test]
    fn per_point_frames_first_per_point() {
        let f = |ts: f64, pi: i64| hammy_engine::types::Frame {
            ts,
            b64: format!("b{ts}"),
            point_index: pi,
        };
        let frames = vec![
            f(0.0, 0),
            f(1.0, 0),
            f(2.0, 1),
            f(3.0, -1),
            f(4.0, -1),
            f(5.0, 1),
        ];
        let picked = per_point_frames(&frames);
        let got: Vec<(f64, i64)> = picked.iter().map(|x| (x.ts, x.point_index)).collect();
        assert_eq!(got, vec![(0.0, 0), (2.0, 1), (3.0, -1)]);
    }

    // ── 行协议解析 ──

    /// parse_server_line 分支：log/video_result/error、非 JSON 与非 dict 忽略、elif 链序。
    #[test]
    fn server_line_protocol_parsing() {
        // 空行 / 非 JSON / 非 dict
        assert_eq!(parse_server_line("   "), ServerLine::Ignore);
        assert_eq!(parse_server_line("not json"), ServerLine::Ignore);
        assert_eq!(parse_server_line("[1, 2]"), ServerLine::Ignore);
        assert_eq!(parse_server_line("\"str\""), ServerLine::Ignore);
        // log 行
        assert_eq!(
            parse_server_line(r#"{"log": "加载模型"}"#),
            ServerLine::Log("加载模型".to_string())
        );
        // video_result 行
        let vr = parse_server_line(
            r#"{"video_result": {"index": 1, "character_tags": [{"name": "c"}], "ip_tags": []}}"#,
        );
        match vr {
            ServerLine::Result(v) => {
                assert_eq!(v["index"], 1);
                assert_eq!(v["character_tags"][0]["name"], "c");
            }
            other => panic!("期望 Result，得到 {other:?}"),
        }
        // error 行
        assert_eq!(
            parse_server_line(r#"{"error": "显存不足"}"#),
            ServerLine::Error("显存不足".to_string())
        );
        // elif 链序：log 优先
        assert_eq!(
            parse_server_line(r#"{"log": "x", "video_result": {"index": 0}}"#),
            ServerLine::Log("x".to_string())
        );
        // 空串 log 为假 → video_result 分支
        match parse_server_line(r#"{"log": "", "video_result": {"index": 2}}"#) {
            ServerLine::Result(v) => assert_eq!(v["index"], 2),
            other => panic!("期望 Result，得到 {other:?}"),
        }
        // video_result 非 dict → 落 error 检查（无 error → Ignore）
        assert_eq!(
            parse_server_line(r#"{"video_result": "not dict"}"#),
            ServerLine::Ignore
        );
        // error 非真值（空串/false）→ Ignore
        assert_eq!(parse_server_line(r#"{"error": ""}"#), ServerLine::Ignore);
        assert_eq!(parse_server_line(r#"{"error": false}"#), ServerLine::Ignore);
        // error 优先级低于 video_result
        match parse_server_line(r#"{"error": "e", "video_result": {"index": 3}}"#) {
            ServerLine::Result(v) => assert_eq!(v["index"], 3),
            other => panic!("期望 Result，得到 {other:?}"),
        }
        // 无关键 → Ignore
        assert_eq!(parse_server_line(r#"{"other": 1}"#), ServerLine::Ignore);
        // 全不命中但含尾部空白/回车
        assert_eq!(
            parse_server_line("  {\"log\": \"带空白\"}\r\n"),
            ServerLine::Log("带空白".to_string())
        );
    }

    // ── record_result ──

    /// record_result 分支：done 先自增/错误条目/category/未知 index 不记录。
    #[test]
    fn record_result_branches() {
        let mut dead = make_dead_stream();
        let mut p = Pipeline {
            stream: &mut dead,
            sent: HashMap::new(),
            results: &mut Map::new(),
            done: 0,
            total: 3,
        };
        p.sent.insert(0, ("vid0".to_string(), "a.mp4".to_string()));
        // 错误结果
        p.record_result(json!({"index": 0, "error": "显存不足"}));
        assert_eq!(p.done, 1);
        assert_eq!(p.results["vid0"]["error"], "显存不足");
        assert_eq!(p.results["vid0"]["character_tags"], json!([]));
        assert!(p.sent.is_empty());
        // 未知 index：done 递增但不记录（Python vid None → return）
        p.record_result(json!({"index": 9, "character_tags": [{"name": "x"}]}));
        assert_eq!(p.done, 2);
        assert_eq!(p.results.len(), 1);
        // 缺 index → -1 → 同上
        p.record_result(json!({"character_tags": []}));
        assert_eq!(p.done, 3);
        // 成功结果 + category + 名称表
        p.sent.insert(1, ("vid1".to_string(), "b.mp4".to_string()));
        p.record_result(json!({
            "index": 1,
            "character_tags": [{"name": "hatsune miku"}, {"name": "1girl"}],
            "ip_tags": [],
            "category": "2d"
        }));
        assert_eq!(p.done, 4);
        assert_eq!(p.results["vid1"]["category"], "2d");
        assert_eq!(
            p.results["vid1"]["character_tags"][0]["name"],
            "hatsune miku"
        );
        assert_eq!(p.results["vid1"]["ip_tags"], json!([]));
        assert_eq!(p.results["vid1"]["error"], Value::Null);
        // 无 category → 无该键
        p.sent.insert(2, ("vid2".to_string(), "c.mp4".to_string()));
        p.record_result(json!({"index": 2, "character_tags": [], "ip_tags": []}));
        assert!(p.results["vid2"].get("category").is_none());
    }

    /// 构造一个永不产出结果的流（record_result 不触达 stream）。
    fn make_dead_stream() -> AnalyzeStream<'static> {
        static NEVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        struct NeverCancel;
        impl CancelFlag for NeverCancel {
            fn is_cancelled(&self) -> bool {
                NEVER.load(std::sync::atomic::Ordering::Relaxed)
            }
            fn cancel(&self) {}
        }
        let (_tx, rx) = mpsc::channel::<Option<Value>>();
        let child = Arc::new(Mutex::new({
            // 仅需合法 Child 句柄（cmd.exe /c echo 立即退出）
            let mut cmd = Command::new("cmd");
            cmd.args(["/c", "echo", "dead-stream-probe"]);
            cmd.spawn().expect("dead stream probe spawn")
        }));
        AnalyzeStream {
            child,
            stdin: None,
            params_path: PathBuf::new(),
            deadline: Instant::now() + Duration::from_secs(3600),
            result_rx: rx,
            ready: Arc::new((Mutex::new(true), Condvar::new())),
            err_tail: Arc::new(Mutex::new(VecDeque::new())),
            out_thread: None,
            err_thread: None,
            registry_key: 0,
            stop: Some(&NeverCancel),
            broken: true,
            error: Arc::new(Mutex::new(String::new())),
        }
    }

    // ── AnalyzeStream 端到端（mock 服务器子进程） ──

    /// 会说 hammy_server.py 行协议的 mock 服务器：逐请求回 log + video_result；
    /// frames==["boom"] → error 行 + exit(3)。服务器常驻循环（关 stdin 收尾）。
    const MOCK_SERVER: &str = concat!(
        "import sys, json\n",
        "params_file = sys.argv[1]\n",
        "with open(params_file, encoding='utf-8') as f:\n",
        "    params = json.load(f)\n",
        "sys.stderr.write('启动日志 line1\\nline2\\n'); sys.stderr.flush()\n",
        "print(json.dumps({'log': 'server ready ' + params['precision']}), flush=True)\n",
        "print(json.dumps({'ready': True}), flush=True)\n",
        "for line in sys.stdin:\n",
        "    line = line.strip()\n",
        "    if not line:\n",
        "        continue\n",
        "    req = json.loads(line)\n",
        "    if req.get('frames') == ['boom']:\n",
        "        print(json.dumps({'error': '推理炸了'}), flush=True)\n",
        "        sys.exit(3)\n",
        "    print(json.dumps({'video_result': {'index': req['index'], 'character_tags': [{'name': 'c1'}], 'ip_tags': []}}), flush=True)\n",
    );

    /// 直接崩溃（无 error 行）的服务器：stderr 有输出，exit(7)。
    const MOCK_CRASH_SERVER: &str = concat!(
        "import sys\n",
        "sys.stderr.write('启动日志 line1\\nline2\\n'); sys.stderr.flush()\n",
        "sys.exit(7)\n",
    );

    fn write_mock_script(name: &str, body: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "hammy_tagger_{name}_{}_{}.py",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, body).unwrap();
        path
    }

    /// 端到端：spawn_with + send → next_result（顺序）→ EOF 哨兵 → close ok。
    #[test]
    fn analyze_stream_end_to_end_mock() {
        let _g = test_lock();
        let Some(py) = find_python() else {
            eprintln!("系统无 python，跳过");
            return;
        };
        set_roots(temp("as_ws"), temp("as_app"));
        let script = write_mock_script("mock_server", MOCK_SERVER);
        let stop = AtomicCancel::new();
        let logs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let logs2 = Arc::clone(&logs);
        let on_log: AnalyzeLogFn = Arc::new(move |m: &str| {
            logs2
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(m.to_string())
        });
        let params = json!({"backend": "trt", "precision": "fp16", "char_threshold": 0.75, "ip_threshold": 0.75});
        let mut stream = AnalyzeStream::spawn_with(
            Path::new(&py),
            &script,
            &params,
            2,
            Some(&stop),
            Some(on_log),
        )
        .expect("mock server spawn");
        let params_path = stream.params_path.clone();
        assert!(params_path.is_file());
        assert!(stream.wait_ready(10.0));

        // send 两个请求
        assert!(stream.send(&json!({"index": 0, "name": "a.mp4", "frames": ["f0"]})));
        assert!(stream.send(&json!({"index": 1, "name": "b.mp4", "frames": ["f1"]})));
        // 依次收结果（服务器顺序处理）
        let r0 = stream.next_result().expect("result 0");
        assert_eq!(r0["index"], 0);
        assert_eq!(r0["character_tags"][0]["name"], "c1");
        let r1 = stream.next_result().expect("result 1");
        assert_eq!(r1["index"], 1);
        // 服务器常驻（等待更多请求）——try_next_result 无就绪结果且不置 broken
        assert!(stream.try_next_result().is_none());
        assert!(!stream.broken);
        // close：关 stdin → 服务器收 EOF 自行退出 → rc 0 → ok
        let r = stream.close();
        assert_eq!(r.to_string(), r#"{"ok":true,"error":null}"#);
        // log 行经 on_log（服务器回显 precision 参数）
        let logs = logs.lock().unwrap();
        assert!(
            logs.iter().any(|m| m == "server ready fp16"),
            "logs: {logs:?}"
        );
        // 参数临时文件随 close 清理
        assert!(!params_path.exists());
        let _ = std::fs::remove_file(&script);
    }

    /// 错误路径：error 行优先于 stderr 尾部（exit 3）；无 error 行崩溃 → stderr 尾部（exit 7）；stop 置位 → 已停止。
    #[test]
    fn analyze_stream_error_and_stop_paths() {
        let _g = test_lock();
        let Some(py) = find_python() else {
            eprintln!("系统无 python，跳过");
            return;
        };
        set_roots(temp("ae_ws"), temp("ae_app"));
        let stop = AtomicCancel::new();

        // error 行：close 返回该 error（优先于 stderr 尾部）
        let script = write_mock_script("mock_err_server", MOCK_SERVER);
        let params = json!({"backend": "trt", "precision": "fp16"});
        let mut stream =
            AnalyzeStream::spawn_with(Path::new(&py), &script, &params, 1, Some(&stop), None)
                .expect("mock err server spawn");
        assert!(stream.send(&json!({"index": 0, "name": "a.mp4", "frames": ["boom"]})));
        assert!(stream.next_result().is_none()); // EOF（服务器 error 后 exit）
        let r = stream.close();
        assert_eq!(r.to_string(), r#"{"ok":false,"error":"推理炸了"}"#);
        let _ = std::fs::remove_file(&script);

        // 无 error 行崩溃 → stderr 尾部（最后 20 行、500 字符内）
        let script = write_mock_script("mock_crash_server", MOCK_CRASH_SERVER);
        let params = json!({});
        let stream =
            AnalyzeStream::spawn_with(Path::new(&py), &script, &params, 1, Some(&stop), None)
                .expect("mock crash server spawn");
        let r = stream.close();
        // stderr 尾部两行 join("\n") 后按 JSON 序列化（换行转义 \n 两字符）
        assert_eq!(
            r.to_string(),
            "{\"ok\":false,\"error\":\"推理失败: 启动日志 line1\\nline2\"}"
        );
        let _ = std::fs::remove_file(&script);

        // stop 置位：next_result None + close「已停止」（服务器被终止）
        let script = write_mock_script("mock_stop_server", MOCK_SERVER);
        let stop = AtomicCancel::new();
        let params = json!({});
        let mut stream =
            AnalyzeStream::spawn_with(Path::new(&py), &script, &params, 1, Some(&stop), None)
                .expect("mock stop server spawn");
        assert!(stream.send(&json!({"index": 0, "name": "a.mp4", "frames": ["f0"]})));
        stop.cancel();
        assert!(stream.next_result().is_none());
        assert!(stream.broken);
        let r = stream.close();
        assert_eq!(r.to_string(), r#"{"ok":false,"error":"已停止"}"#);
        let _ = std::fs::remove_file(&script);
    }

    /// 未就绪 / 启动失败 → start_analyze_stream 返回 None（Python except → None）。
    #[test]
    fn start_analyze_stream_not_ready() {
        let _g = test_lock();
        set_roots(temp("sn_ws"), temp("sn_app"));
        let stop = AtomicCancel::new();
        assert!(start_analyze_stream(1, TAG_THRESHOLD, TAG_THRESHOLD, Some(&stop), None).is_none());
    }

    // ── 编排层：标签存储 ──

    /// 标签存储 roundtrip：save / tagged_ids / category_ids / get_tagger_tags / clear。
    #[test]
    fn tags_store_roundtrip() {
        let _g = test_lock();
        set_roots(temp("tg_ws"), temp("tg_app"));
        // 空库形态
        assert_eq!(
            get_tagger_tags("vid1").to_string(),
            r#"{"ok":false,"character_tags":[],"ip_tags":[],"general_tags":[]}"#
        );
        assert_eq!(get_tagger_tagged_ids().to_string(), "[]");
        assert_eq!(get_tagger_category_ids().to_string(), "{}");
        // 保存（错误条目不落盘）
        let results = json!({
            "vid1": {"character_tags": [{"name": "1girl"}], "ip_tags": [{"name": "Touhou"}], "category": "2d", "error": null},
            "vid2": {"character_tags": [], "ip_tags": [], "error": "抽帧失败"},
            "vid3": {"character_tags": [], "ip_tags": [], "error": null}
        });
        save_tag_results(results.as_object().unwrap()).unwrap();
        reset_for_tests();
        // tagged ids：有 character/ip 标签的才计入（vid3 空标签不计）
        assert_eq!(get_tagger_tagged_ids().to_string(), r#"["vid1"]"#);
        // category ids
        assert_eq!(get_tagger_category_ids().to_string(), r#"{"vid1":"2d"}"#);
        // get_tagger_tags：ok + 原始键序 + zh（库映射命中）；未映射条目被过滤
        crate::services::prompts::save_term_library(
            &json!([
                {"keyword": "一个女孩", "description": "", "related": "1girl", "group": "Hammy-tagger"},
                {"keyword": "东方Project", "description": "", "related": "Touhou", "group": "Hammy-tagger"}
            ]),
            &json!("on"),
            None,
        )
        .unwrap();
        let r = get_tagger_tags("vid1");
        let keys: Vec<&str> = r.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            [
                "ok",
                "character_tags",
                "ip_tags",
                "general_tags",
                "category"
            ]
        );
        assert_eq!(r["ok"], true);
        assert_eq!(r["character_tags"][0]["name"], "1girl");
        assert_eq!(r["character_tags"][0]["zh"], "一个女孩");
        assert_eq!(r["ip_tags"][0]["zh"], "东方Project");
        assert_eq!(r["category"], "2d");
        // get_tagger_all_tags：英文名+中文名（vid2/vid3 无标签不出现）
        let all = get_tagger_all_tags();
        assert_eq!(
            all.to_string(),
            r#"{"vid1":["1girl","一个女孩","Touhou","东方Project"]}"#
        );
        // 库不含该英文名 → 条目整条过滤（无 zh、无该条）
        let results2 = json!({
            "vid4": {"character_tags": [{"name": "unknown_en"}], "ip_tags": [], "category": "real", "error": null}
        });
        save_tag_results(results2.as_object().unwrap()).unwrap();
        reset_for_tests();
        let r = get_tagger_tags("vid4");
        assert_eq!(r["character_tags"].as_array().unwrap().len(), 0);
        assert_eq!(
            get_tagger_all_tags().to_string(),
            r#"{"vid1":["1girl","一个女孩","Touhou","东方Project"]}"#
        );
        // 库为空 → 不过滤、无 zh
        crate::services::prompts::save_term_library(&json!([]), &json!("on"), None).unwrap();
        let r = get_tagger_tags("vid1");
        assert_eq!(r["character_tags"][0]["name"], "1girl");
        assert_eq!(r["character_tags"][0].get("zh"), None);
        assert_eq!(
            get_tagger_all_tags().to_string(),
            r#"{"vid1":["1girl","Touhou"],"vid4":["unknown_en"]}"#
        );
        // clear
        let r = clear_tagger_tags();
        assert_eq!(
            r.to_string(),
            r#"{"ok":true,"message":"已清除所有IP标签数据"}"#
        );
        reset_for_tests();
        assert_eq!(get_tagger_tags("vid1")["ok"], false);
        assert_eq!(get_tagger_tagged_ids().to_string(), "[]");
    }

    /// get_tagger_status / set_tagger_enabled（未安装仅回显；安装后写配置）。
    #[test]
    fn tagger_status_and_enable() {
        let _g = test_lock();
        set_roots(temp("st_ws"), temp("st_app"));
        // enabled/config 追加在 get_status 三键之后
        let st = get_tagger_status();
        let keys: Vec<&str> = st.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            [
                "dir_exists",
                "backend",
                "precision",
                "ready",
                "enabled",
                "config"
            ]
        );
        assert_eq!(st["enabled"], false);
        // 未安装目录：set_tagger_enabled 仅回显，不写配置
        let r = set_tagger_enabled(true);
        assert_eq!(r.to_string(), r#"{"ok":true,"enabled":true}"#);
        assert_eq!(load_tagger_config()["enabled"], false);
        // 建目录后再开
        std::fs::create_dir_all(tagger_dir()).unwrap();
        let r = set_tagger_enabled(true);
        assert_eq!(r["ok"], true);
        assert_eq!(r["enabled"], true);
        reset_for_tests();
        assert_eq!(load_tagger_config()["enabled"], true);
        assert_eq!(get_tagger_status()["enabled"], true);
        // 关闭
        let r = set_tagger_enabled(false);
        assert_eq!(r["enabled"], false);
        reset_for_tests();
        assert_eq!(get_tagger_status()["enabled"], false);
    }

    // ── remove / install 门 ──

    /// remove_tagger：删目录 + 模块数据（配置与标签一并）；二次调用报目录不存在。
    #[test]
    fn remove_tagger_paths() {
        let _g = test_lock();
        let app = temp("rmt_app");
        let ws = temp("rmt_ws");
        set_roots(ws, app);
        std::fs::create_dir_all(venv_dir()).unwrap();
        std::fs::write(tagger_dir().join("keep.txt"), b"x").unwrap();
        let cfg = tagger_config_file();
        std::fs::create_dir_all(cfg.parent().unwrap()).unwrap();
        std::fs::write(&cfg, b"{}").unwrap();
        let mut res = serde_json::Map::new();
        res.insert("v1".to_string(), json!({"character_tags": []}));
        save_tag_results(&res).unwrap();

        let r = remove_tagger();
        assert_eq!(r["ok"], true);
        assert_eq!(r["message"], "已删除 Tagger 文件夹");
        assert!(!tagger_dir().exists());
        // 模块数据文件夹（含 tags.json）一并删除
        assert!(!cfg.parent().unwrap().exists());

        let r = remove_tagger();
        assert_eq!(r["ok"], true);
        assert_eq!(r["message"], "目录不存在，无需删除");
    }

    /// install_tagger / remove_tagger_cmd 的安装锁门（Python acquire(blocking=False)）。
    #[test]
    fn install_and_remove_lock_gate() {
        let _g = test_lock();
        set_roots(temp("lk_ws"), temp("lk_app"));
        let _held = crate::services::gates::try_install_lock();
        let r = install_tagger("trt");
        assert_eq!(
            r.to_string(),
            r#"{"ok":false,"error":"已有模块正在安装，请等待完成后再试"}"#
        );
        let r = remove_tagger_cmd();
        assert_eq!(
            r.to_string(),
            r#"{"ok":false,"error":"已有模块正在安装，请等待完成后再卸载"}"#
        );
    }

    /// install_dependencies 入口（预置取消）：断言收敛到 ok=false（机器相关）。
    #[test]
    fn install_dependencies_cancel_or_gpu_gate() {
        let _g = test_lock();
        let app = temp("ins_app");
        set_roots(temp("ins_ws"), app.clone());
        // 预置假 uv.exe：ensure_uv 立即命中返回，不触网（ort_embedding 同款手法）
        std::fs::create_dir_all(app.join("UV-Tool")).unwrap();
        std::fs::write(app.join("UV-Tool").join("uv.exe"), b"fake uv").unwrap();
        let uv = UvEnv::new(&app);
        let dl = Downloader::default();
        let mgr = DownloadManager::new();
        let stop = AtomicCancel::new();
        stop.cancel();
        let r = install_dependencies("trt", &uv, &dl, &mgr, None, Some(&stop), None);
        assert_eq!(r["ok"], false, "r: {r}");
        assert!(r["error"].is_string(), "r: {r}");
    }

    /// get_mirrors_info 形态：顶层键序锁定（站点选择已自动化移除）。
    #[test]
    fn get_mirrors_info_shape() {
        let info = get_mirrors_info();
        let keys: Vec<&str> = info
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, ["gpu", "gpu_issue", "recommended_backend"]);
        // gpu 字段序（GpuInfo serde = Python dict 构造序）
        let gkeys: Vec<&str> = info["gpu"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            gkeys,
            [
                "has_nvidia",
                "gpu_name",
                "driver_version",
                "cuda_max",
                "recommended"
            ]
        );
    }
}
