//! `services/env` 集成测试：gui_app/env.py 移植的 parity 验证。
//!
//! 全局状态纪律：env 模块的 app_root override 与 OnceLock 解析缓存是进程级
//! 全局，本文件涉及全局态的测试一律先取 `TEST_LOCK` 串行执行，再用
//! `set_app_root_for_tests` 指向各自临时目录（同步重置缓存）；PATH 探测逻辑
//! 走纯函数 `find_in_path` 直喂构造的 PATH 串，不改进程环境变量。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use hammy_app::services::env as hammy_env;

/// 串行锁：env 全局态（app_root override + OnceLock 缓存）进程内唯一。
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> MutexGuard<'static, ()> {
    // 中毒锁放行：某测试 panic 后其余测试仍可继续（全局态由各自 setUp 重置）
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// 建独立临时 app_root 并覆盖全局（调用前必须已持锁）。
fn temp_app_root(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("hammy_env_tests").join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    hammy_env::set_app_root_for_tests(dir.clone());
    dir
}

// ── 1. Python 解释器解析 ──

/// Python 侧 `_resolve_portable_python_exe`：便携 python.exe 存在即命中。
/// python/python3 的 PATH 探测同源（`find_in_path` 纯函数），单测见下。
#[test]
fn resolve_python_prefers_portable_python() {
    let _g = lock();
    let root = temp_app_root("portable_python");
    let py_dir = root.join("python");
    fs::create_dir_all(&py_dir).unwrap();
    fs::write(py_dir.join("python.exe"), b"").unwrap();
    fs::write(py_dir.join("pythonw.exe"), b"").unwrap();

    assert_eq!(
        hammy_env::resolve_python(),
        py_dir.join("python.exe").to_string_lossy().into_owned()
    );
    assert!(hammy_env::python_available());
}

/// 无便携 Python：resolve_python 回退 PATH / current_exe。
#[test]
fn resolve_python_always_yields_existing_file_without_portable() {
    let _g = lock();
    let _root = temp_app_root("no_portable");
    let resolved = hammy_env::resolve_python();
    assert!(!resolved.is_empty());
    assert!(
        Path::new(&resolved).is_file(),
        "resolve_python 应返回真实存在的路径: {resolved}"
    );
}

/// 托管决策四分支：forced / 未检测到 / 不可用 / 可用。
#[test]
fn venv_python_arg_decide_branches() {
    // 系统 Python 可用 → 直接用
    let (arg, managed, reason) =
        hammy_env::venv_python_arg_decide(false, true, r"C:\py\python.exe", true);
    assert_eq!(arg, r"C:\py\python.exe");
    assert!(!managed);
    assert!(reason.is_none());

    // 未检测到 → 托管 3.12
    let (arg, managed, reason) = hammy_env::venv_python_arg_decide(false, false, "", false);
    assert_eq!(arg, hammy_env::MANAGED_PYTHON_SPEC);
    assert!(managed);
    assert!(reason.unwrap().contains("未检测到系统 Python"));

    // 存在但探测失败（商店占位符/损坏）→ 托管 3.12
    let (arg, managed, reason) =
        hammy_env::venv_python_arg_decide(false, true, r"C:\py\python.exe", false);
    assert_eq!(arg, hammy_env::MANAGED_PYTHON_SPEC);
    assert!(managed);
    assert!(reason.unwrap().contains("不可用"));

    // config.json 强制托管：即使系统 Python 可用也忽略
    let (arg, managed, reason) =
        hammy_env::venv_python_arg_decide(true, true, r"C:\py\python.exe", true);
    assert_eq!(arg, hammy_env::MANAGED_PYTHON_SPEC);
    assert!(managed);
    assert!(reason.unwrap().contains("仅使用"));
}

/// config.json 顶层 `force_managed_python=true` 时短路为托管（不探测系统 Python）。
#[test]
fn force_managed_python_config_switch() {
    let _g = lock();
    let ws = std::env::temp_dir().join(format!(
        "hammy_env_force_ws_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    fs::create_dir_all(&ws).unwrap();
    fs::write(ws.join("config.json"), r#"{"force_managed_python": true}"#).unwrap();
    hammy_app::services::workspace_paths::set_workspace_root_for_tests(ws.clone());
    hammy_app::services::workspace_store::reset_for_tests();

    let (arg, managed, reason) = hammy_env::venv_python_arg_detail();
    assert_eq!(arg, hammy_env::MANAGED_PYTHON_SPEC);
    assert!(managed);
    assert!(reason.unwrap().contains("仅使用"));

    let _ = fs::remove_dir_all(&ws);
}

/// `_resolve_python` 回退序逐位对位：便携 python.exe → 便携 pythonw.exe →
/// PATH python/python3 → current_exe。回归锁：便携仅存 pythonw.exe 时不得跳过而落 PATH
#[test]
fn resolve_python_fallback_order_matches_python() {
    let base = std::env::temp_dir()
        .join("hammy_env_tests")
        .join("resolve_py_order");
    let _ = fs::remove_dir_all(&base);
    let root = base.join("root");
    let py_dir = root.join("python");
    fs::create_dir_all(&py_dir).unwrap();
    let current = base.join("current.exe");
    fs::write(&current, b"").unwrap();
    let cur = current.to_string_lossy().into_owned();

    let hit_a = base.join("path_a");
    fs::create_dir_all(&hit_a).unwrap();
    fs::write(hit_a.join("python.exe"), b"").unwrap();
    let path_var = format!("Z:\\nope;{}", hit_a.display());

    // 1) 便携 python.exe 命中
    fs::write(py_dir.join("python.exe"), b"").unwrap();
    assert_eq!(
        hammy_env::resolve_python_from(&root, &path_var, &current),
        py_dir.join("python.exe").to_string_lossy().into_owned()
    );
    fs::remove_file(py_dir.join("python.exe")).unwrap();

    // 2) 仅便携 pythonw.exe → 先于 PATH 命中（回归锁本体）
    fs::write(py_dir.join("pythonw.exe"), b"").unwrap();
    assert_eq!(
        hammy_env::resolve_python_from(&root, &path_var, &current),
        py_dir.join("pythonw.exe").to_string_lossy().into_owned()
    );
    fs::remove_file(py_dir.join("pythonw.exe")).unwrap();

    // 3) 无便携 → PATH python
    assert_eq!(
        hammy_env::resolve_python_from(&root, &path_var, &current),
        hit_a.join("python.exe").to_string_lossy().into_owned()
    );

    // 4) PATH 全无效 → current exe（sys.executable 对位，保证总有值）
    assert_eq!(
        hammy_env::resolve_python_from(&root, "Z:\\nope_x", &current),
        cur
    );
    let _ = fs::remove_dir_all(&base);
}

/// `find_in_path` 纯函数单测：逐 `;` 目录探测、先命中先返回、剥引号、
/// 全无效 → None。对应 Python `shutil.which(name)` 的 PATH 扫描语义。
#[test]
fn find_in_path_scans_semicolon_dirs_in_order() {
    let base = std::env::temp_dir().join("hammy_env_tests").join("fip");
    let _ = fs::remove_dir_all(&base);
    let hit_a = base.join("a");
    fs::create_dir_all(&hit_a).unwrap();
    fs::write(hit_a.join("python.exe"), b"").unwrap();
    let hit_b = base.join("b");
    fs::create_dir_all(&hit_b).unwrap();
    fs::write(hit_b.join("python3.exe"), b"").unwrap();

    // 命中在前、无效目录混杂
    let path_var = format!(
        "Z:\\nope_1;{};Z:\\nope_2;{}",
        hit_a.display(),
        hit_b.display()
    );
    assert_eq!(
        hammy_env::find_in_path("python", &path_var).unwrap(),
        hit_a.join("python.exe").to_string_lossy().into_owned()
    );

    // python 缺、python3 在
    assert_eq!(
        hammy_env::find_in_path("python3", &path_var).unwrap(),
        hit_b.join("python3.exe").to_string_lossy().into_owned()
    );

    // 带引号的 PATH 条目应剥引号后探测（shutil.which Windows 语义）
    let quoted = format!("Z:\\nope;\"{}\"", hit_a.display());
    assert!(hammy_env::find_in_path("python", &quoted).is_some());

    // 全部目录无效 / 空 PATH → None（python_available 的不可用分支据此为假）
    assert_eq!(
        hammy_env::find_in_path("python", "Z:\\nope_x;Z:\\nope_y"),
        None
    );
    assert_eq!(hammy_env::find_in_path("python", ""), None);
}

// ── 2. ffmpeg/ffprobe 检测与 missing 文案 ──

/// app_root\ffmpeg\ 下建空 exe → find_tool 命中目录内路径，check_dependencies
/// ffmpeg/ffprobe 为真、路径正确、ok 为真。对应 Python
/// `os.path.isfile(FFMPEG_EXE)` 的 FFMPEG_EXE = APP_ROOT\ffmpeg\ffmpeg.exe 主路径。
#[test]
fn check_dependencies_ffmpeg_found_in_app_dir() {
    let _g = lock();
    let root = temp_app_root("ffmpeg_ok");
    let ff_dir = root.join("ffmpeg");
    fs::create_dir_all(&ff_dir).unwrap();
    fs::write(ff_dir.join("ffmpeg.exe"), b"").unwrap();
    fs::write(ff_dir.join("ffprobe.exe"), b"").unwrap();

    assert_eq!(
        hammy_env::ffmpeg_exe(),
        ff_dir.join("ffmpeg.exe").to_string_lossy().into_owned()
    );
    assert_eq!(
        hammy_env::ffprobe_exe(),
        ff_dir.join("ffprobe.exe").to_string_lossy().into_owned()
    );

    let deps = hammy_env::check_dependencies();
    assert_eq!(deps["ffmpeg"], true);
    assert_eq!(deps["ffprobe"], true);
    assert_eq!(
        deps["ffmpeg_path"],
        ff_dir.join("ffmpeg.exe").to_string_lossy().into_owned()
    );
    assert_eq!(
        deps["ffprobe_path"],
        ff_dir.join("ffprobe.exe").to_string_lossy().into_owned()
    );
    assert_eq!(deps["ok"], true);
    assert!(deps["missing"].as_array().unwrap().is_empty());
}
