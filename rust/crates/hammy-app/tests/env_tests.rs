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
    assert_eq!(
        hammy_env::pythonw_exe(),
        py_dir.join("pythonw.exe").to_string_lossy().into_owned()
    );
    // 便携存在 → python_available 为真（对应 Python `_python_available` 的
    // isfile(PYTHON_EXE) 分支）
    assert!(hammy_env::python_available());
}

/// `pythonw_exe`：便携 pythonw.exe 缺失 → 空串（Python `PYTHONW_EXE` 的 else ""）。
#[test]
fn pythonw_exe_empty_without_portable() {
    let _g = lock();
    let _root = temp_app_root("no_pythonw");
    assert_eq!(hammy_env::pythonw_exe(), "");
}

/// 无便携 Python：resolve_python 回退 PATH / current_exe，两者都是磁盘上
/// 真实存在的文件——Python「保证总有值」语义（bat 与依赖提示据此出安装命令）。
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

/// venv 创建的 `--python` 取值：Python 在位 → 真实解释器路径（非托管）；
/// 缺失 → uv 托管规格 3.12（方案 A：无系统 Python 时由 uv 自动下载）。
#[test]
fn venv_python_arg_selection() {
    let (arg, managed) = hammy_env::venv_python_arg_for(true);
    assert!(!managed);
    // 用 resolve_python（含便携 pythonw.exe），不再走 python_exe 的窄口径
    assert_eq!(arg, hammy_env::resolve_python());
    assert!(Path::new(&arg).is_file(), "真实解释器应在盘: {arg}");

    let (arg, managed) = hammy_env::venv_python_arg_for(false);
    assert!(managed);
    assert_eq!(arg, hammy_env::MANAGED_PYTHON_SPEC);
    assert_eq!(arg, "3.12");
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
/// PATH python/python3 → current_exe。回归锁：曾误经 `python_exe()` 委托，
/// 便携仅存 pythonw.exe 时会跳过它直接落 PATH（Python :59-60 先查 pythonw）。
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

/// 无任何 ffmpeg → missing 恰好两条、文案与 Python 一字不差、ok 为假。
///
/// 测试前提：本机 PATH、常见安装路径、WinGet Links **与归档包**（Rust 侧
/// 扩展回退）均无 ffmpeg/ffprobe。装了 ffmpeg 的机器（如 winget Gyan 归档）
/// 上 find_tool 会命中——此时断言命中分支（两条 missing 均不出现）。
#[test]
fn check_dependencies_reports_exact_missing_messages() {
    let _g = lock();
    let _root = temp_app_root("ffmpeg_missing");

    let machine_has_ffmpeg =
        !hammy_engine::dependencies::find_tool("ffmpeg", Path::new(r"\nonexistent-app-root"))
            .is_empty();
    let deps = hammy_env::check_dependencies();
    if machine_has_ffmpeg {
        // 机器上有可发现的 ffmpeg：missing 应为空、ok=true（fallback 生效）
        assert_eq!(deps["ffmpeg"], true);
        assert!(deps["missing"].as_array().unwrap().is_empty());
        assert_eq!(deps["ok"], true);
        return;
    }
    assert_eq!(deps["ffmpeg"], false);
    assert_eq!(deps["ffprobe"], false);
    assert_eq!(deps["ffmpeg_path"], "");
    assert_eq!(deps["ffprobe_path"], "");
    let missing = deps["missing"].as_array().unwrap();
    assert_eq!(missing.len(), 2);
    assert_eq!(
        missing[0],
        "ffmpeg.exe 未找到（目录内 ffmpeg\\ 或系统 PATH 均无）"
    );
    assert_eq!(
        missing[1],
        "ffprobe.exe 未找到（目录内 ffmpeg\\ 或系统 PATH 均无）"
    );
    assert_eq!(deps["ok"], false);
}

/// ok 语义：仅 ffmpeg 在、ffprobe 缺 → ok=false，missing 恰一条 ffprobe 文案。
///
/// 机器本身有可发现的 ffprobe（winget 归档等）时走命中分支：app_root 内的
/// ffmpeg.exe + 机器级 ffprobe → ok=true（此时 missing-1 语义由上面的
/// missing 分支与 find_tool 单测覆盖）。
#[test]
fn check_dependencies_ok_requires_both_tools() {
    let _g = lock();
    let root = temp_app_root("ffmpeg_partial");
    let ff_dir = root.join("ffmpeg");
    fs::create_dir_all(&ff_dir).unwrap();
    fs::write(ff_dir.join("ffmpeg.exe"), b"").unwrap();

    let machine_has_ffprobe =
        !hammy_engine::dependencies::find_tool("ffprobe", Path::new(r"\nonexistent-app-root"))
            .is_empty();
    let deps = hammy_env::check_dependencies();
    assert_eq!(deps["ffmpeg"], true);
    if machine_has_ffprobe {
        assert_eq!(deps["ffprobe"], true);
        assert_eq!(deps["ok"], true);
        return;
    }
    assert_eq!(deps["ffprobe"], false);
    assert_eq!(deps["ok"], false);
    let missing = deps["missing"].as_array().unwrap();
    assert_eq!(missing.len(), 1);
    assert_eq!(
        missing[0],
        "ffprobe.exe 未找到（目录内 ffmpeg\\ 或系统 PATH 均无）"
    );
}

// ── 3. 键序与全量检测 ──

/// 键序 = Python dict 字面量序（python_path 在 Python 里是运行期后插的键，
/// 同样垫底）；serde_json preserve_order 下对象保持插入序。
#[test]
fn check_dependencies_key_order_matches_python_dict() {
    let _g = lock();
    let _root = temp_app_root("key_order");
    let deps = hammy_env::check_dependencies();
    let keys: Vec<_> = deps.as_object().unwrap().keys().collect();
    assert_eq!(
        keys,
        [
            "ok",
            "missing",
            "python",
            "ffmpeg",
            "ffprobe",
            "ffmpeg_path",
            "ffprobe_path",
            "python_path"
        ]
    );
    // 序列化前缀：ok 恒为第一键（Python 端 json.dumps 同序）
    assert!(deps.to_string().starts_with("{\"ok\":"));
}

/// check_all_startup_deps 与 check_dependencies 同构（Rust 版无 win32 分支，
/// 不追加 webview2/dotnet 键）。
#[test]
fn check_all_startup_deps_same_structure_as_check_dependencies() {
    let _g = lock();
    let root = temp_app_root("all_deps");
    let ff_dir = root.join("ffmpeg");
    fs::create_dir_all(&ff_dir).unwrap();
    fs::write(ff_dir.join("ffmpeg.exe"), b"").unwrap();
    fs::write(ff_dir.join("ffprobe.exe"), b"").unwrap();

    let all = hammy_env::check_all_startup_deps();
    assert_eq!(all, hammy_env::check_dependencies());
    assert_eq!(
        all.as_object().unwrap().keys().collect::<Vec<_>>(),
        [
            "ok",
            "missing",
            "python",
            "ffmpeg",
            "ffprobe",
            "ffmpeg_path",
            "ffprobe_path",
            "python_path"
        ]
    );
}

// ── 4. 视频扩展名过滤器（与 Python 真值对比）──

/// Python 真值：batch_rename.env 的 VIDEO_EXTS_CERTAIN | VIDEO_EXTS_AMBIGUOUS
/// 经 `";".join(f"*{ext}" for ext in sorted(...))`（gui_app/env.py 第 43-46 行
/// 同源派生），由一次性脚本 `target/tmp_video_exts_truth.py` 导出（18 项）。
const PY_SORTED_EXTS: [&str; 18] = [
    ".3g2", ".3gp", ".avi", ".flv", ".m2ts", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg",
    ".mts", ".rm", ".rmvb", ".ts", ".vob", ".webm", ".wmv",
];
const PY_GLOB: &str = "*.3g2;*.3gp;*.avi;*.flv;*.m2ts;*.m4v;*.mkv;*.mov;*.mp4;*.mpeg;*.mpg;*.mts;*.rm;*.rmvb;*.ts;*.vob;*.webm;*.wmv";

#[test]
fn video_filter_glob_matches_python_truth() {
    // 引擎常量（CERTAIN ∪ AMBIGUOUS）与 Python frozenset 元素一致：集合无序
    //（Python VIDEO_EXTS 即 frozenset），排序后逐项比较
    let mut exts = hammy_env::video_exts();
    exts.sort_unstable();
    assert_eq!(exts, PY_SORTED_EXTS);
    assert_eq!(hammy_env::video_filter_glob(), PY_GLOB);
    // VIDEO_FILTER_WINFORMS：f"视频文件 ({VIDEO_FILTER_GLOB})"
    assert_eq!(
        hammy_env::video_filter_winforms(),
        format!("视频文件 ({PY_GLOB})")
    );
    // VIDEO_FILTER_NATIVE：f"视频文件\0{glob}\0所有文件\0*.*\0\0"——含两个
    // 结尾 NUL，共 5 个 \0 分隔符
    assert_eq!(
        hammy_env::video_filter_native(),
        format!("视频文件\0{PY_GLOB}\0所有文件\0*.*\0\0")
    );
    assert_eq!(hammy_env::video_filter_native().matches('\0').count(), 5);
}
