//! 启动期依赖检测与环境解析（Python gui_app/env.py 对位；Python 桌面栈专属项不移植）。

use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};

use serde_json::{json, Value};

use hammy_engine::dependencies::find_tool;
use hammy_engine::env::{VIDEO_EXTS_AMBIGUOUS, VIDEO_EXTS_CERTAIN};

use crate::services::py_compat::truthy;
use crate::services::workspace_paths::config_file;
use crate::services::workspace_store::read_json_cached;

// ── 应用根目录 ──

static APP_ROOT_OVERRIDE: RwLock<Option<PathBuf>> = RwLock::new(None);
static DEFAULT_APP_ROOT: OnceLock<PathBuf> = OnceLock::new();

/// 应用根目录（Python `env.APP_ROOT` 对位；Rust 取 exe 所在目录）。
pub fn app_root() -> PathBuf {
    let guard = APP_ROOT_OVERRIDE.read().unwrap_or_else(|e| e.into_inner());
    if let Some(root) = guard.as_ref() {
        return root.clone();
    }
    drop(guard);
    DEFAULT_APP_ROOT
        .get_or_init(|| {
            std::env::current_exe()
                .ok()
                .and_then(|exe| exe.parent().map(Path::to_path_buf))
                .unwrap_or_else(|| PathBuf::from("."))
        })
        .clone()
}

/// 测试专用：覆盖应用根目录，并同步清空解析缓存。
#[doc(hidden)]
pub fn set_app_root_for_tests(root: PathBuf) {
    *APP_ROOT_OVERRIDE.write().unwrap_or_else(|e| e.into_inner()) = Some(root);
    reset_caches_for_tests();
}

/// 测试专用：清空 ffmpeg/python 路径的解析缓存。
#[doc(hidden)]
pub fn reset_caches_for_tests() {
    *FFMPEG_EXE.write().unwrap_or_else(|e| e.into_inner()) = None;
    *FFPROBE_EXE.write().unwrap_or_else(|e| e.into_inner()) = None;
    *PYTHON_EXE.write().unwrap_or_else(|e| e.into_inner()) = None;
    *PYTHON_PROBE.write().unwrap_or_else(|e| e.into_inner()) = None;
}

// ── 运行期落盘目录本地化（【Rust 侧扩展】：桌面零系统盘写入）──

/// 运行期三类目录在应用目录下的落点：`(临时, WebView2 用户数据, uv 托管 Python)`。
pub fn runtime_dir_paths(app_root: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let ws = app_root.join("_workspace");
    (ws.join("temp"), ws.join("webview"), app_root.join("python"))
}

/// 运行期系统盘写入重定向到应用目录（main 最早处调用，先于一切子进程与 WebView2 创建）。
pub fn localize_runtime_dirs(app_root: &Path) {
    let (tmp, webview, uv_python) = runtime_dir_paths(app_root);
    let _ = std::fs::create_dir_all(&tmp);
    let _ = std::fs::create_dir_all(&webview);
    let _ = std::fs::create_dir_all(&uv_python);
    std::env::set_var("TMP", &tmp);
    std::env::set_var("TEMP", &tmp);
    std::env::set_var("WEBVIEW2_USER_DATA_FOLDER", &webview);
    std::env::set_var("UV_PYTHON_INSTALL_DIR", &uv_python);
    // Python 对位 os.environ.setdefault
    if std::env::var_os("CUDA_CACHE_PATH").is_none() {
        let cuda_cache = tmp.join("cuda");
        let _ = std::fs::create_dir_all(&cuda_cache);
        std::env::set_var("CUDA_CACHE_PATH", &cuda_cache);
    }
    // 镜像 setdefault：仅无系统 Python 时 uv 才触发下载
    if std::env::var_os("UV_PYTHON_INSTALL_MIRROR").is_none() {
        std::env::set_var("UV_PYTHON_INSTALL_MIRROR", UV_PYTHON_INSTALL_MIRROR_URL);
    }
}

/// uv 托管解释器的版本规格（无系统 Python 时 venv 的 `--python` 取值；3.12 扩展依赖全兼容）。
pub const MANAGED_PYTHON_SPEC: &str = "3.12";

/// uv 托管解释器下载镜像（uv 内置注册表提供版本/哈希，仅替换下载前缀）。
pub const UV_PYTHON_INSTALL_MIRROR_URL: &str =
    "https://registry.npmmirror.com/-/binary/python-build-standalone";

/// venv `--python` 取值 + 是否托管 + 原因文案（系统 Python 可用 → 真实路径，否则托管 3.12）。
pub fn venv_python_arg_detail() -> (String, bool, Option<&'static str>) {
    // 开关优先：开启后连探测都跳过，绝不触碰系统 Python
    if force_managed_python() {
        return venv_python_arg_decide(true, false, "", false);
    }
    let available = python_available();
    let candidate = if available {
        resolve_python()
    } else {
        String::new()
    };
    let usable = available && python_usable(&candidate);
    venv_python_arg_decide(false, available, &candidate, usable)
}

/// 纯决策（测试 seam）：forced → 托管；无 Python → 托管；探测失败 → 托管。
#[doc(hidden)]
pub fn venv_python_arg_decide(
    forced: bool,
    available: bool,
    candidate: &str,
    usable: bool,
) -> (String, bool, Option<&'static str>) {
    if forced {
        return (
            MANAGED_PYTHON_SPEC.to_string(),
            true,
            Some("已启用「仅使用 uv 托管 Python」，将下载/复用 3.12 解释器…"),
        );
    }
    if !available {
        return (
            MANAGED_PYTHON_SPEC.to_string(),
            true,
            Some("未检测到系统 Python，将由 uv 下载托管解释器（3.12，npmmirror 镜像）…"),
        );
    }
    if usable {
        (candidate.to_string(), false, None)
    } else {
        (
            MANAGED_PYTHON_SPEC.to_string(),
            true,
            Some("系统 Python 不可用，改由 uv 下载托管解释器（3.12，npmmirror 镜像）…"),
        )
    }
}

/// 纯逻辑（测试 seam）：available → 真实解释器（[`resolve_python`]）；否则托管规格。
#[doc(hidden)]
pub fn venv_python_arg_for(python_available: bool) -> (String, bool) {
    if python_available {
        (resolve_python(), false)
    } else {
        (MANAGED_PYTHON_SPEC.to_string(), true)
    }
}

// ── ffmpeg / ffprobe ──

/// 解析缓存：`(解析时的 app_root, 值)`；换根目录自动失效（等价 import 期一次）。
type ResolveCache = RwLock<Option<(PathBuf, String)>>;

static FFMPEG_EXE: ResolveCache = RwLock::new(None);
static FFPROBE_EXE: ResolveCache = RwLock::new(None);
static PYTHON_EXE: ResolveCache = RwLock::new(None);

/// Python 可用性探测缓存：解释器路径 → `-c "import sys"` 是否成功。
static PYTHON_PROBE: RwLock<Option<(String, bool)>> = RwLock::new(None);

/// 缓存读取/回填：命中同根目录的缓存直接返回，否则解析并回填。
fn cached_resolve(slot: &ResolveCache, resolve: impl FnOnce(&Path) -> String) -> String {
    let root = app_root();
    let guard = slot.read().unwrap_or_else(|e| e.into_inner());
    if let Some((cached_root, value)) = guard.as_ref() {
        if *cached_root == root {
            return value.clone();
        }
    }
    drop(guard);
    let value = resolve(&root);
    *slot.write().unwrap_or_else(|e| e.into_inner()) = Some((root, value.clone()));
    value
}

/// ffmpeg.exe 解析结果（Python `env.FFMPEG_EXE` 对位；未找到为空串）。
pub fn ffmpeg_exe() -> String {
    cached_resolve(&FFMPEG_EXE, |root| find_tool("ffmpeg", root))
}

/// ffprobe.exe 解析结果（Python `env.FFPROBE_EXE` 对位）。同 [`ffmpeg_exe`]。
pub fn ffprobe_exe() -> String {
    cached_resolve(&FFPROBE_EXE, |root| find_tool("ffprobe", root))
}

// ── Python 解释器 ──

/// `shutil.which` 对位：PATH 逐 `;` 目录按 PATHEXT 探测（纯函数）。
pub fn find_in_path(name: &str, path_var: &str) -> Option<String> {
    // .exe 优先（保持历史返回路径大小写），再补 PATHEXT 的 bat/cmd 等
    let mut exts: Vec<String> = vec![".exe".to_string()];
    let pathext = std::env::var("PATHEXT").unwrap_or_default();
    let candidates: Vec<String> = if pathext.trim().is_empty() {
        vec![
            ".COM".to_string(),
            ".EXE".to_string(),
            ".BAT".to_string(),
            ".CMD".to_string(),
        ]
    } else {
        pathext
            .split(';')
            .filter(|e| !e.trim().is_empty())
            .map(|e| {
                let e = e.trim();
                if e.starts_with('.') {
                    e.to_string()
                } else {
                    format!(".{e}")
                }
            })
            .collect()
    };
    for ext in candidates {
        if !exts.iter().any(|x| x.eq_ignore_ascii_case(&ext)) {
            exts.push(ext);
        }
    }
    for dir in path_var.split(';') {
        let dir = dir.trim_matches('"');
        if dir.is_empty() {
            continue;
        }
        for ext in &exts {
            let candidate = Path::new(dir).join(format!("{name}{ext}"));
            if candidate.is_file() {
                return Some(candidate.to_string_lossy().into_owned());
            }
        }
    }
    None
}

/// 便携 Python 解析结果（Python `env.PYTHON_EXE` 对位）。
pub fn python_exe() -> String {
    cached_resolve(&PYTHON_EXE, resolve_portable_python_exe)
}

/// `PYTHON_EXE` 的未缓存解析（末级回退当前进程 exe，保证总有值）。
fn resolve_portable_python_exe(root: &Path) -> String {
    let portable = root.join("python").join("python.exe");
    if portable.is_file() {
        return portable.to_string_lossy().into_owned();
    }
    let path_var = std::env::var("PATH").unwrap_or_default();
    for name in ["python", "python3"] {
        if let Some(found) = find_in_path(name, &path_var) {
            return found;
        }
    }
    std::env::current_exe()
        .map(|exe| exe.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// 便携 pythonw.exe（Python `env.PYTHONW_EXE` 对位）：存在返回完整路径，
/// 否则空串。
pub fn pythonw_exe() -> String {
    let p = app_root().join("python").join("pythonw.exe");
    if p.is_file() {
        p.to_string_lossy().into_owned()
    } else {
        String::new()
    }
}

/// 解析可用的 Python 解释器（Python `env._resolve_python` 对位；保证总有值）。
pub fn resolve_python() -> String {
    let root = app_root();
    let path_var = std::env::var("PATH").unwrap_or_default();
    let current = std::env::current_exe().unwrap_or_default();
    resolve_python_from(&root, &path_var, &current)
}

/// `resolve_python` 纯逻辑（测试 seam）：回退序与 Python `_resolve_python` 逐位对位。
#[doc(hidden)]
pub fn resolve_python_from(root: &Path, path_var: &str, current: &Path) -> String {
    // Python: if os.path.isfile(PYTHON_EXE): return PYTHON_EXE
    let portable = root.join("python").join("python.exe");
    if portable.is_file() {
        return portable.to_string_lossy().into_owned();
    }
    // Python: if os.path.isfile(PYTHONW_EXE): return PYTHONW_EXE
    let pyw = root.join("python").join("pythonw.exe");
    if pyw.is_file() {
        return pyw.to_string_lossy().into_owned();
    }
    // Python: for name in ("python", "python3"): shutil.which(name)
    for name in ["python", "python3"] {
        if let Some(found) = find_in_path(name, path_var) {
            return found;
        }
    }
    // Python: return sys.executable（保证总有值）
    current.to_string_lossy().into_owned()
}

/// Python 是否可用：便携 Python 存在，或 PATH 能找到 python/python3。
pub fn python_available() -> bool {
    let root = app_root();
    if root.join("python").join("python.exe").is_file()
        || root.join("python").join("pythonw.exe").is_file()
    {
        return true;
    }
    let path_var = std::env::var("PATH").unwrap_or_default();
    ["python", "python3"]
        .iter()
        .any(|n| find_in_path(n, &path_var).is_some())
}

/// config.json 顶层开关 `force_managed_python`（缺省 false）：
/// 开启后忽略系统 Python，venv 一律用 uv 托管的 3.12。
fn force_managed_python() -> bool {
    truthy(read_json_cached(&config_file()).get("force_managed_python"))
}

/// 探测解释器是否真能运行（`<python> -c "import sys"`，5s 超时；结果按路径缓存）。
pub fn python_usable(path: &str) -> bool {
    {
        let cache = PYTHON_PROBE.read().unwrap_or_else(|e| e.into_inner());
        if let Some((cached, ok)) = cache.as_ref() {
            if cached == path {
                return *ok;
            }
        }
    }
    let p = Path::new(path);
    // 绝不执行应用自身（resolve_python 末级兜底，会再开 GUI 实例）
    if path.trim().is_empty() || std::env::current_exe().ok().as_deref() == Some(p) {
        return false;
    }
    let cmd = vec![path.to_string(), "-c".to_string(), "import sys".to_string()];
    let cache_dir = app_root().join("UV-Tool").join("cache");
    let (rc, _, _) = hammy_infra::uv_env::run_subprocess(&cmd, 5.0, &cache_dir);
    let ok = rc == 0;
    *PYTHON_PROBE.write().unwrap_or_else(|e| e.into_inner()) = Some((path.to_string(), ok));
    ok
}

// ── 视频扩展名过滤器 ──

/// 全部视频扩展名（Python `env.VIDEO_EXTS` 对位；取引擎层单一真值）。
pub fn video_exts() -> Vec<&'static str> {
    VIDEO_EXTS_CERTAIN
        .iter()
        .chain(VIDEO_EXTS_AMBIGUOUS.iter())
        .copied()
        .collect()
}

/// 文件对话框通配过滤器：扩展名排序后 `*{ext}` 以 `;` 连接。
pub fn video_filter_glob() -> String {
    let mut exts = video_exts();
    exts.sort_unstable();
    exts.iter()
        .map(|e| format!("*{e}"))
        .collect::<Vec<_>>()
        .join(";")
}

/// WinForms OpenFileDialog.Filter 形态（Python `env.VIDEO_FILTER_WINFORMS` 对位）。
pub fn video_filter_winforms() -> String {
    format!("视频文件 ({})", video_filter_glob())
}

/// 原生对话框过滤器：「描述\0模式\0所有文件\0*.*\0\0」形态（内嵌 NUL）。
pub fn video_filter_native() -> String {
    format!("视频文件\0{}\0所有文件\0*.*\0\0", video_filter_glob())
}

// ── 启动期依赖检测 ──

/// 启动期依赖检测（Python `env.check_dependencies` 对位；输出键序同 Python dict）。
pub fn check_dependencies() -> Value {
    let ffmpeg = ffmpeg_exe();
    let ffprobe = ffprobe_exe();
    let ffmpeg_ok = Path::new(&ffmpeg).is_file();
    let ffprobe_ok = Path::new(&ffprobe).is_file();

    let mut missing = Vec::new();
    if !ffmpeg_ok {
        // 文案与 Python 一字不差
        missing.push(json!(
            "ffmpeg.exe 未找到（目录内 ffmpeg\\ 或系统 PATH 均无）"
        ));
    }
    if !ffprobe_ok {
        missing.push(json!(
            "ffprobe.exe 未找到（目录内 ffmpeg\\ 或系统 PATH 均无）"
        ));
    }

    json!({
        "ok": missing.is_empty(),
        "missing": missing,
        "python": python_available(),
        "ffmpeg": ffmpeg_ok,
        "ffprobe": ffprobe_ok,
        "ffmpeg_path": ffmpeg,
        "ffprobe_path": ffprobe,
        "python_path": resolve_python(),
    })
}

/// 启动期全量依赖检测（Python `env.check_all_startup_deps` 对位；WebView2/.NET 探测不移植）。
pub fn check_all_startup_deps() -> Value {
    check_dependencies()
}

#[cfg(test)]
mod localize_tests {
    use super::*;

    #[test]
    fn runtime_dir_paths_layout() {
        let base = std::env::temp_dir().join(format!(
            "hammy_localize_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let (tmp, webview, uv_python) = runtime_dir_paths(&base);
        assert_eq!(tmp, base.join("_workspace").join("temp"));
        assert_eq!(webview, base.join("_workspace").join("webview"));
        assert_eq!(uv_python, base.join("python"));
        let _ = std::fs::remove_dir_all(&base);
    }
}
