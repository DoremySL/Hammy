//! installer — 扩展模块共享安装基础设施（Python gui_app/installer.py 对位；UV/GPU 底座在 hammy-infra）。

use std::sync::Arc;

use serde_json::{json, Map, Value};

use hammy_engine::similarity::CancelFlag;
use hammy_infra::uv_env::{run_subprocess_streaming, UV_TIMEOUT_SEC};

use crate::services::py_compat::{install_cancelled, tail_chars};

// ═══ 前端事件 seam ══════════════════════════════════════════════

/// 前端事件推送 seam（services 层禁 tauri；对位 Python `js_pusher.push(name, *args)`）。
pub type EventPush = Arc<dyn Fn(&str, &[Value]) + Send + Sync>;

// ═══ 镜像表（Python :28-54 逐值对位，插入序即前端渲染序） ══════

/// 通用 PyPI 镜像条目（Python `PYPI_MIRRORS[k] = {"name", "url"}`）。
pub struct MirrorEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub url: &'static str,
}

/// Python 对位 `PYPI_MIRRORS`（默认 aliyun，表序 aliyun → nju → sjtu → official）。
pub const PYPI_MIRRORS: &[MirrorEntry] = &[
    MirrorEntry {
        id: "aliyun",
        name: "阿里云",
        url: "https://mirrors.aliyun.com/pypi/simple",
    },
    MirrorEntry {
        id: "nju",
        name: "南京大学",
        url: "https://mirrors.nju.edu.cn/pypi/web/simple",
    },
    MirrorEntry {
        id: "sjtu",
        name: "上海交通大学",
        url: "https://mirror.sjtu.edu.cn/pypi/web/simple",
    },
    MirrorEntry {
        id: "official",
        name: "PyPI 官方",
        url: "https://pypi.org/simple",
    },
];

/// Python 对位 `DEFAULT_PYPI_MIRROR`。
pub const DEFAULT_PYPI_MIRROR: &str = "aliyun";

/// NVIDIA 包索引（CUDA 依赖专用）。Python 对位 `NVIDIA_PYPI_URL`。
pub const NVIDIA_PYPI_URL: &str = "https://pypi.nvidia.cn";

/// TensorRT 站点条目（Python `TRT_SITES[k] = {"name", "pypi", "nvidia"}`）。
pub struct TrtSiteEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub pypi: &'static str,
    pub nvidia: &'static str,
}

/// Python 对位 `TRT_SITES`（Hammy-tagger 用；pypi/nvidia 取值与 Python 逐值一致）。
pub const TRT_SITES: &[TrtSiteEntry] = &[
    TrtSiteEntry {
        id: "aliyun",
        name: "阿里云",
        pypi: "https://mirrors.aliyun.com/pypi/simple",
        nvidia: NVIDIA_PYPI_URL,
    },
    TrtSiteEntry {
        id: "nju",
        name: "南京大学",
        pypi: "https://mirrors.nju.edu.cn/pypi/web/simple",
        nvidia: NVIDIA_PYPI_URL,
    },
    TrtSiteEntry {
        id: "sjtu",
        name: "上海交通大学",
        pypi: "https://mirror.sjtu.edu.cn/pypi/web/simple",
        nvidia: NVIDIA_PYPI_URL,
    },
    TrtSiteEntry {
        id: "official",
        name: "NVIDIA 官方",
        pypi: "https://pypi.org/simple",
        nvidia: "https://pypi.nvidia.com",
    },
];

/// Python 对位 `DEFAULT_TRT_SITE`。
pub const DEFAULT_TRT_SITE: &str = "aliyun";

// ═══ 镜像 / 站点解析 ════════════════════════════════════════════

/// Python 对位 `resolve_trt_site`（未知站点回退默认；键序 site→site_name→pypi_url→nvidia_url）。
pub fn resolve_trt_site(site: &str) -> Value {
    let st = TRT_SITES
        .iter()
        .find(|s| s.id == site)
        .or_else(|| TRT_SITES.iter().find(|s| s.id == DEFAULT_TRT_SITE))
        .expect("DEFAULT_TRT_SITE 必须在 TRT_SITES 内");
    serde_json::json!({
        "site": st.id,
        "site_name": st.name,
        "pypi_url": st.pypi,
        "nvidia_url": st.nvidia,
    })
}

/// Python 对位 `mirror_host`（scheme+host；不匹配返回原串）。
pub fn mirror_host(url: &str) -> String {
    let stripped = url.trim();
    for scheme in ["https://", "http://"] {
        if let Some(rest) = stripped.strip_prefix(scheme) {
            let host = rest.split('/').next().unwrap_or("");
            if !host.is_empty() {
                return format!("{scheme}{host}");
            }
        }
    }
    url.to_string()
}

/// Python 对位 `get_mirror_groups`（目前只有 "pypi" 组；无命中分组返回空 object）。
pub fn get_mirror_groups(groups: &[&str]) -> Value {
    let mut result = Map::new();
    if groups.contains(&"pypi") {
        let entries: Vec<Value> = PYPI_MIRRORS
            .iter()
            .map(|m| {
                serde_json::json!({
                    "id": m.id,
                    "name": m.name,
                    "url": m.url,
                    "desc": mirror_host(m.url),
                })
            })
            .collect();
        result.insert("pypi".to_string(), Value::Array(entries));
        result.insert(
            "default_pypi".to_string(),
            Value::String(DEFAULT_PYPI_MIRROR.to_string()),
        );
    }
    Value::Object(result)
}

/// Python 对位 `PYPI_MIRRORS.get(m, PYPI_MIRRORS[DEFAULT_PYPI_MIRROR])["url"]`。
pub fn pypi_mirror_url(mirror: &str) -> &'static str {
    let fallback = PYPI_MIRRORS
        .iter()
        .find(|m| m.id == DEFAULT_PYPI_MIRROR)
        .expect("DEFAULT_PYPI_MIRROR 必须在 PYPI_MIRRORS 内");
    PYPI_MIRRORS
        .iter()
        .find(|m| m.id == mirror)
        .unwrap_or(fallback)
        .url
}

// ═══ venv 无窗口子进程补丁 ══════════════════════════════════════

const NO_CONSOLE_PTH: &str = "hammy_no_console.pth";
const NO_CONSOLE_MOD: &str = "hammy_no_console.py";

/// venv 启动补丁：subprocess.Popen 一律追加 CREATE_NO_WINDOW（经 .pth 自动加载）。
const NO_CONSOLE_PY: &str = r#""""Hammy: hide console windows for child processes in this venv."""
import sys

if sys.platform == "win32":
    import subprocess

    _CREATE_NO_WINDOW = 0x08000000
    _CREATE_NEW_CONSOLE = 0x00000010
    _orig_popen = subprocess.Popen
    if not getattr(_orig_popen, "_hammy_no_console", False):
        class _Popen(_orig_popen):
            _hammy_no_console = True

            def __init__(self, *args, **kwargs):
                flags = int(kwargs.get("creationflags") or 0)
                if not (flags & _CREATE_NEW_CONSOLE):
                    kwargs["creationflags"] = flags | _CREATE_NO_WINDOW
                super().__init__(*args, **kwargs)

        subprocess.Popen = _Popen
"#;

/// 写入/刷新 venv 补丁（幂等；site-packages 不存在时跳过）。
fn install_no_console_patch(venv_dir: &std::path::Path) {
    let site = hammy_engine::utils::to_long_path(venv_dir.join("Lib").join("site-packages"));
    if !site.is_dir() {
        return;
    }
    let pth = site.join(NO_CONSOLE_PTH);
    let pth_text = "import hammy_no_console\n";
    if std::fs::read_to_string(&pth).ok().as_deref() != Some(pth_text) {
        let _ = std::fs::write(&pth, pth_text);
    }
    let module = site.join(NO_CONSOLE_MOD);
    if std::fs::read_to_string(&module).ok().as_deref() != Some(NO_CONSOLE_PY) {
        let _ = std::fs::write(&module, NO_CONSOLE_PY);
    }
    log::debug!("[venv] 无窗口子进程补丁已就绪: {}", site.display());
}

// ═══ venv 创建步骤（transcribe/tagger/ort_embedding 三处同构收敛） ════

/// 「步骤 2：创建虚拟环境」（Python 各模块 install 的 `uv venv` 段对位）：
/// 系统 Python 创建失败自动回退托管 3.12 一次；Err(Value) 由调用方 `?` 透传。
pub fn ensure_module_venv(
    uv_path: &str,
    uv_cache_dir: &std::path::Path,
    venv_dir: &std::path::Path,
    ready: bool,
    dyn_log: Option<&dyn Fn(&str)>,
    stop: Option<&dyn CancelFlag>,
    log: &dyn Fn(&str),
) -> Result<(), Value> {
    if ready {
        return Ok(());
    }
    let (py_arg, managed_py, reason) = crate::services::env::venv_python_arg_detail();
    if let Some(msg) = reason {
        log(msg);
    }
    let run_venv = |python: &str| -> (i32, String) {
        let cmd = vec![
            uv_path.to_string(),
            "venv".to_string(),
            venv_dir.to_string_lossy().to_string(),
            "--python".to_string(),
            python.to_string(),
        ];
        run_subprocess_streaming(&cmd, UV_TIMEOUT_SEC, dyn_log, stop, uv_cache_dir, None)
    };
    let (mut rc, mut out) = run_venv(&py_arg);
    if install_cancelled(stop) {
        log("安装已取消");
        return Err(json!({"ok": false, "cancelled": true, "error": "安装已取消"}));
    }
    // 系统 Python 探测通过但 uv venv 仍失败：清半成品，改用托管 3.12 再试一次
    if rc != 0 && !managed_py {
        log("使用系统 Python 创建虚拟环境失败，回退到 uv 托管 Python 3.12…");
        let _ = std::fs::remove_dir_all(hammy_engine::utils::to_long_path(venv_dir));
        (rc, out) = run_venv(crate::services::env::MANAGED_PYTHON_SPEC);
        if install_cancelled(stop) {
            log("安装已取消");
            return Err(json!({"ok": false, "cancelled": true, "error": "安装已取消"}));
        }
    }
    if rc != 0 {
        return Err(json!({
            "ok": false,
            "error": format!("创建虚拟环境失败: {}", tail_chars(&out, 300)),
        }));
    }
    install_no_console_patch(venv_dir);
    Ok(())
}

// ═══ 安装进度推送（Python _push_install_progress :467 / InstallSteps :476） ══

/// Python 对位 `_push_install_progress`（clamp [0,100] 后保留 1 位小数；无 sink 静默）。
pub fn push_install_progress(events: Option<&EventPush>, pct: f64) {
    let Some(push) = events else {
        return;
    };
    let clamped = pct.clamp(0.0, 100.0);
    // 对位 Python round(x, 1)（half-even vs half-away 差异仅 .x5 边界）
    let rounded = (clamped * 10.0).round() / 10.0;
    push("installProgress", &[Value::from(rounded)]);
}

/// Python 对位 `InstallSteps`：`push(step, frac)` → `((step-1)+frac)/total*100`。
#[derive(Clone)]
pub struct InstallSteps {
    total: usize,
    events: Option<EventPush>,
}

impl InstallSteps {
    /// Python `InstallSteps(total)`；`total` 下限 1（Python `max(1, total)`）。
    pub fn new(total: usize, events: Option<EventPush>) -> Self {
        Self {
            total: total.max(1),
            events,
        }
    }

    /// Python `push(step, frac=0.0)`。
    pub fn push(&self, step: usize, frac: f64) {
        let step = step.clamp(1, self.total);
        let frac = frac.clamp(0.0, 1.0);
        push_install_progress(
            self.events.as_ref(),
            ((step - 1) as f64 + frac) / self.total as f64 * 100.0,
        );
    }
}

// ═══ 测试 ═══════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// 收集 (事件名, 参数) 的 mock EventPush。
    type EventSink = Arc<Mutex<Vec<(String, Vec<Value>)>>>;

    fn mock_events(sink: &EventSink) -> EventPush {
        let sink = Arc::clone(sink);
        Arc::new(move |name: &str, args: &[Value]| {
            sink.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((name.to_string(), args.to_vec()));
        })
    }

    // ── 镜像 / 站点表 ──

    /// PYPI_MIRRORS 表逐键锁定（Python dict 字面量序与取值）。
    #[test]
    fn pypi_mirrors_table_locked() {
        let got: Vec<(&str, &str, &str)> =
            PYPI_MIRRORS.iter().map(|m| (m.id, m.name, m.url)).collect();
        assert_eq!(
            got,
            [
                (
                    "aliyun",
                    "阿里云",
                    "https://mirrors.aliyun.com/pypi/simple"
                ),
                (
                    "nju",
                    "南京大学",
                    "https://mirrors.nju.edu.cn/pypi/web/simple"
                ),
                (
                    "sjtu",
                    "上海交通大学",
                    "https://mirror.sjtu.edu.cn/pypi/web/simple"
                ),
                ("official", "PyPI 官方", "https://pypi.org/simple"),
            ]
        );
        assert_eq!(DEFAULT_PYPI_MIRROR, "aliyun");
        assert_eq!(NVIDIA_PYPI_URL, "https://pypi.nvidia.cn");
    }

    /// TRT_SITES 表逐键锁定（Python dict 字面量序与取值）。
    #[test]
    fn trt_sites_table_locked() {
        let got: Vec<(&str, &str, &str, &str)> = TRT_SITES
            .iter()
            .map(|s| (s.id, s.name, s.pypi, s.nvidia))
            .collect();
        assert_eq!(
            got,
            [
                (
                    "aliyun",
                    "阿里云",
                    "https://mirrors.aliyun.com/pypi/simple",
                    "https://pypi.nvidia.cn"
                ),
                (
                    "nju",
                    "南京大学",
                    "https://mirrors.nju.edu.cn/pypi/web/simple",
                    "https://pypi.nvidia.cn"
                ),
                (
                    "sjtu",
                    "上海交通大学",
                    "https://mirror.sjtu.edu.cn/pypi/web/simple",
                    "https://pypi.nvidia.cn"
                ),
                (
                    "official",
                    "NVIDIA 官方",
                    "https://pypi.org/simple",
                    "https://pypi.nvidia.com"
                ),
            ]
        );
        assert_eq!(DEFAULT_TRT_SITE, "aliyun");
    }

    /// resolve_trt_site 分支：命中 / 未知回退默认 / 键序。
    #[test]
    fn resolve_trt_site_cases() {
        let nju = resolve_trt_site("nju");
        assert_eq!(
            serde_json::to_string(&nju).unwrap(),
            r#"{"site":"nju","site_name":"南京大学","pypi_url":"https://mirrors.nju.edu.cn/pypi/web/simple","nvidia_url":"https://pypi.nvidia.cn"}"#
        );
        // 未知站点回退默认（Python `site if site in TRT_SITES else DEFAULT_TRT_SITE`）
        let unknown = resolve_trt_site("xyz");
        assert_eq!(unknown["site"], "aliyun");
        assert_eq!(unknown["site_name"], "阿里云");
        assert_eq!(
            unknown["pypi_url"],
            "https://mirrors.aliyun.com/pypi/simple"
        );
        assert_eq!(unknown["nvidia_url"], "https://pypi.nvidia.cn");
        let official = resolve_trt_site("official");
        assert_eq!(official["nvidia_url"], "https://pypi.nvidia.com");
    }

    /// mirror_host：构造对位 Python `re.match(r"(https?://[^/]+)")` 语义。
    #[test]
    fn mirror_host_cases() {
        assert_eq!(
            mirror_host("https://mirror.sjtu.edu.cn/pypi/web/simple"),
            "https://mirror.sjtu.edu.cn"
        );
        assert_eq!(mirror_host("http://a.b/c"), "http://a.b");
        assert_eq!(
            mirror_host("http://localhost:8080/x"),
            "http://localhost:8080"
        );
        assert_eq!(mirror_host("https://x.org"), "https://x.org");
        assert_eq!(mirror_host("https://"), "https://");
        assert_eq!(mirror_host("pypi.org/simple"), "pypi.org/simple");
        assert_eq!(mirror_host("ftp://a.b/c"), "ftp://a.b/c");
        assert_eq!(mirror_host(""), "");
        // 匹配前 strip；不匹配返回未 strip 原串（Python else 分支）
        assert_eq!(mirror_host("  https://a.b/c  "), "https://a.b");
        assert_eq!(mirror_host("  ftp://a.b  "), "  ftp://a.b  ");
        assert_eq!(mirror_host("HTTPS://a.b/c"), "HTTPS://a.b/c");
    }

    /// get_mirror_groups：pypi 组输出键序与未知分组空 object。
    #[test]
    fn get_mirror_groups_shape() {
        let g = get_mirror_groups(&["pypi"]);
        assert_eq!(
            serde_json::to_string(&g).unwrap(),
            concat!(
                r#"{"pypi":[{"id":"aliyun","name":"阿里云","url":"https://mirrors.aliyun.com/pypi/simple","desc":"https://mirrors.aliyun.com"},"#,
                r#"{"id":"nju","name":"南京大学","url":"https://mirrors.nju.edu.cn/pypi/web/simple","desc":"https://mirrors.nju.edu.cn"},"#,
                r#"{"id":"sjtu","name":"上海交通大学","url":"https://mirror.sjtu.edu.cn/pypi/web/simple","desc":"https://mirror.sjtu.edu.cn"},"#,
                r#"{"id":"official","name":"PyPI 官方","url":"https://pypi.org/simple","desc":"https://pypi.org"}],"#,
                r#""default_pypi":"aliyun"}"#
            )
        );
        assert_eq!(get_mirror_groups(&[]).to_string(), "{}");
        assert_eq!(get_mirror_groups(&["other"]).to_string(), "{}");
    }

    /// pypi_mirror_url：命中 / 未知回退默认（语音转录安装入口依赖）。
    #[test]
    fn pypi_mirror_url_cases() {
        assert_eq!(
            pypi_mirror_url("nju"),
            "https://mirrors.nju.edu.cn/pypi/web/simple"
        );
        assert_eq!(
            pypi_mirror_url("nope"),
            "https://mirrors.aliyun.com/pypi/simple"
        );
        assert_eq!(
            pypi_mirror_url(""),
            "https://mirrors.aliyun.com/pypi/simple"
        );
    }

    // ── 安装进度推送 ──

    /// InstallSteps 步进百分比序列（mock EventPush 收集 [installProgress, [pct]]）。
    #[test]
    fn install_steps_sequence() {
        let sink = Arc::new(Mutex::new(Vec::new()));
        let steps = InstallSteps::new(4, Some(mock_events(&sink)));
        steps.push(1, 0.0); // 0
        steps.push(2, 0.0); // 25
        steps.push(2, 0.5); // 37.5
        steps.push(3, 1.0); // 75
        steps.push(4, 0.0); // 75
        steps.push(4, 1.0); // 100
        let events = sink.lock().unwrap();
        let pcts: Vec<f64> = events
            .iter()
            .map(|(n, a)| {
                assert_eq!(n, "installProgress");
                a[0].as_f64().unwrap()
            })
            .collect();
        assert_eq!(pcts, [0.0, 25.0, 37.5, 75.0, 75.0, 100.0]);
    }

    /// InstallSteps 越界收敛（Python max/min 对位）。
    #[test]
    fn install_steps_clamping() {
        let sink = Arc::new(Mutex::new(Vec::new()));
        let steps = InstallSteps::new(4, Some(mock_events(&sink)));
        steps.push(0, 0.0); // step → 1 → 0
        steps.push(99, 0.0); // step → 4 → 75
        steps.push(2, -1.0); // frac → 0 → 25
        steps.push(2, 5.0); // frac → 1 → 50
        let pcts: Vec<f64> = sink
            .lock()
            .unwrap()
            .iter()
            .map(|(_, a)| a[0].as_f64().unwrap())
            .collect();
        assert_eq!(pcts, [0.0, 75.0, 25.0, 50.0]);

        let sink2 = Arc::new(Mutex::new(Vec::new()));
        let single = InstallSteps::new(0, Some(mock_events(&sink2))); // total → 1
        single.push(3, 1.0); // ((1-1)+1)/1*100 = 100
        assert_eq!(sink2.lock().unwrap()[0].1[0].as_f64().unwrap(), 100.0);
    }

    /// 无事件 sink 静默（Python 无 GUI 时 try/except 静默对位）。
    #[test]
    fn install_progress_silent_without_sink() {
        push_install_progress(None, 50.0);
        let steps = InstallSteps::new(4, None);
        steps.push(2, 0.5);
    }

    /// push_install_progress clamp + 1 位小数取整。
    #[test]
    fn push_install_progress_clamp_and_round() {
        let sink = Arc::new(Mutex::new(Vec::new()));
        push_install_progress(Some(&mock_events(&sink)), 150.0);
        push_install_progress(Some(&mock_events(&sink)), -5.0);
        push_install_progress(Some(&mock_events(&sink)), 100.0 / 3.0); // 33.333… → 33.3
        let pcts: Vec<f64> = sink
            .lock()
            .unwrap()
            .iter()
            .map(|(_, a)| a[0].as_f64().unwrap())
            .collect();
        assert_eq!(pcts, [100.0, 0.0, 33.3]);
    }

    // 取消语义由各安装循环的 stop 轮询承接。

    /// venv 无窗口补丁：写入 .pth + 模块，重复调用幂等。
    #[test]
    fn no_console_patch_written_and_idempotent() {
        let d = tempfile::tempdir().unwrap();
        let venv = d.path();
        let site = venv.join("Lib").join("site-packages");
        std::fs::create_dir_all(&site).unwrap();

        install_no_console_patch(venv);
        assert_eq!(
            std::fs::read_to_string(site.join(NO_CONSOLE_PTH)).unwrap(),
            "import hammy_no_console\n"
        );
        let module = std::fs::read_to_string(site.join(NO_CONSOLE_MOD)).unwrap();
        assert!(module.contains("CREATE_NO_WINDOW"));
        assert!(module.contains("subprocess.Popen = _Popen"));

        install_no_console_patch(venv);
        assert_eq!(
            std::fs::read_to_string(site.join(NO_CONSOLE_MOD)).unwrap(),
            NO_CONSOLE_PY
        );

        install_no_console_patch(&venv.join("nope"));
    }
}
