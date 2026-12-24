//! installer — 扩展模块共享安装基础设施（Python gui_app/installer.py 对位；UV/GPU 底座在 hammy-infra）。

use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use hammy_engine::similarity::CancelFlag;
use hammy_engine::utils::fmt_size;
use hammy_infra::downloader::{LogFn, ProgressEvent, ProgressFn};
use hammy_infra::uv_env::{run_subprocess_streaming, UV_TIMEOUT_SEC};

use crate::services::py_compat::{display_basename, install_cancelled, tail_chars};

// ═══ 前端事件 seam ══════════════════════════════════════════════

/// 前端事件推送 seam（services 层禁 tauri；对位 Python `js_pusher.push(name, *args)`）。
pub use crate::services::events::EventPush;

// ═══ 诊断日志（Python `_dbg` 对位） ═════════════════════════════

/// 诊断日志闭包类型。
pub type DbgLog = Box<dyn Fn(&str)>;

/// 诊断日志闭包：config `debug_log` 开时推 GUI（debug 级），否则丢弃。
pub fn dbg_logger() -> Option<DbgLog> {
    let on = crate::services::config_store::load_config()
        .ok()
        .and_then(|c| c.get("debug_log").and_then(Value::as_bool))
        .unwrap_or(false);
    on.then(|| Box::new(|m: &str| crate::services::llama_cpp::push_log(m, "debug")) as DbgLog)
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

/// Python 对位 `InstallSteps`：按步骤权重映射进度区间（默认等分）。
#[derive(Clone)]
pub struct InstallSteps {
    total: usize,
    /// 各步累计结束比例（归一化到 [0,1]）
    ends: Vec<f64>,
    events: Option<EventPush>,
}

impl InstallSteps {
    /// Python `InstallSteps(total, weights=None)`；`total` 下限 1（Python `max(1, total)`）。
    pub fn new(total: usize, weights: Option<&[f64]>, events: Option<EventPush>) -> Self {
        let total = total.max(1);
        let weights: Vec<f64> = match weights {
            Some(w) if !w.is_empty() => w.iter().copied().take(total).collect(),
            _ => vec![1.0; total],
        };
        let sum: f64 = weights.iter().sum();
        let total_w = if sum == 0.0 { 1.0 } else { sum };
        let mut ends = Vec::with_capacity(total);
        let mut acc = 0.0;
        for w in weights {
            acc += w;
            ends.push(acc / total_w);
        }
        Self {
            total,
            ends,
            events,
        }
    }

    /// Python `push(step, frac=0.0)`。
    pub fn push(&self, step: usize, frac: f64) {
        let step = step.clamp(1, self.total);
        let frac = frac.clamp(0.0, 1.0);
        let start = if step > 1 { self.ends[step - 2] } else { 0.0 };
        let end = self.ends.get(step - 1).copied().unwrap_or(1.0);
        push_install_progress(self.events.as_ref(), (start + (end - start) * frac) * 100.0);
    }
}

/// 下载进度回调：5% 去抖日志 + idx/count 步内分数（可选多段 slot）。
pub fn install_progress(
    steps: InstallSteps,
    log_fn: Option<LogFn>,
    step: usize,
    last_pct: Arc<Mutex<i64>>,
) -> ProgressFn {
    install_progress_slot(steps, log_fn, step, last_pct, 0, 1)
}

/// 多段下载进度回调：把单次下载映射到 step 的 `[slot/slots, (slot+1)/slots]` 区间。
pub fn install_progress_slot(
    steps: InstallSteps,
    log_fn: Option<LogFn>,
    step: usize,
    last_pct: Arc<Mutex<i64>>,
    slot: usize,
    slots: usize,
) -> ProgressFn {
    let slots = slots.max(1) as f64;
    let slot = slot as f64;
    Arc::new(move |ev: &ProgressEvent| match ev {
        ProgressEvent::Progress {
            file,
            done,
            total: Some(total),
            pct: Some(pct),
            idx,
            count,
            ..
        } if *total > 0 => {
            let mark = ((*pct * 100.0) / 5.0).floor() as i64;
            {
                let mut last = last_pct.lock().unwrap_or_else(|e| e.into_inner());
                if mark > *last {
                    *last = mark;
                    if let Some(f) = &log_fn {
                        f(&format!(
                            "  {} {}%（{}/{}）",
                            display_basename(file),
                            (*pct * 100.0) as i64,
                            fmt_size(*done as f64),
                            fmt_size(*total as f64),
                        ));
                    }
                }
            }
            let idx = idx.unwrap_or(1) as f64;
            let count = count.unwrap_or(1).max(1) as f64;
            let local = (idx - 1.0 + pct) / count;
            steps.push(step, (slot + local) / slots);
        }
        ProgressEvent::FileDone { idx, count, .. } | ProgressEvent::FileSkip { idx, count, .. } => {
            let idx = idx.unwrap_or(0) as f64;
            let count = count.unwrap_or(1).max(1) as f64;
            let local = idx / count;
            steps.push(step, (slot + local) / slots);
        }
        _ => {}
    })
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

    /// InstallSteps 步进百分比序列（mock EventPush 收集 [installProgress, [pct]]）。
    #[test]
    fn install_steps_sequence() {
        let sink = Arc::new(Mutex::new(Vec::new()));
        let steps = InstallSteps::new(4, None, Some(mock_events(&sink)));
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
        let steps = InstallSteps::new(4, None, Some(mock_events(&sink)));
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
        let single = InstallSteps::new(0, None, Some(mock_events(&sink2))); // total → 1
        single.push(3, 1.0); // ((1-1)+1)/1*100 = 100
        assert_eq!(sink2.lock().unwrap()[0].1[0].as_f64().unwrap(), 100.0);
    }

    /// 无事件 sink 静默（Python 无 GUI 时 try/except 静默对位）。
    #[test]
    fn install_progress_silent_without_sink() {
        push_install_progress(None, 50.0);
        let steps = InstallSteps::new(4, None, None);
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
