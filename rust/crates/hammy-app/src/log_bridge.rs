//! 进程级日志多路分发（Python env.logger + runner `_UIHandler` 对位）：stderr + 订阅者。

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// 订阅回调：(级别, target, 消息)；target 按 Python `_UIHandler` 口径过滤。
type LogCb = Arc<dyn Fn(log::Level, &str, &str) + Send + Sync>;

struct Subscriber {
    id: u64,
    cb: LogCb,
}

static SUBSCRIBERS: OnceLock<Mutex<Vec<Subscriber>>> = OnceLock::new();
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn subscribers() -> &'static Mutex<Vec<Subscriber>> {
    SUBSCRIBERS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Python `sys.stderr.write` 对位：直写 stderr，不走 log 门面。
pub fn stderr_line(msg: &str) {
    use std::io::Write;
    let mut err = std::io::stderr().lock();
    let _ = err.write_all(msg.as_bytes());
    let _ = err.write_all(b"\n");
}

/// 安装全局多路 logger（幂等；被抢先时静默放弃）。
pub fn init() {
    let _ = log::set_boxed_logger(Box::new(Multiplexer));
    log::set_max_level(log::LevelFilter::Info);
}

/// 订阅日志流，返回订阅 id（供 [`unsubscribe`]）。
pub fn subscribe(cb: LogCb) -> u64 {
    let id = NEXT_ID.fetch_add(1, Ordering::SeqCst);
    // poison 容错：回调 panic 后日志不得连锁 panic
    subscribers()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Subscriber { id, cb });
    id
}

/// 取消订阅（runner 结束时调用，防泄漏）。
pub fn unsubscribe(id: u64) {
    subscribers()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|s| s.id != id);
}

struct Multiplexer;

impl log::Log for Multiplexer {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        log::max_level() >= metadata.level()
    }

    fn log(&self, record: &log::Record) {
        let msg = format!("{}", record.args());
        // dev 构建直写 stderr（Python 对位）；release 只有订阅者
        #[cfg(debug_assertions)]
        if !msg.trim().is_empty() {
            eprintln!("[{}] {}", record.level(), msg);
        }
        for sub in subscribers()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
        {
            (sub.cb)(record.level(), record.target(), &msg);
        }
    }

    fn flush(&self) {}
}

/// GUI 转发过滤（Python `_UIHandler.emit` 对位）；None = 不转发，verbose = 全量推送。
pub fn ui_forward_filter(
    level: log::Level,
    msg: &str,
    verbose: bool,
) -> Option<(&'static str, String)> {
    let stripped = msg.trim();
    if stripped.is_empty() {
        return None;
    }
    if !verbose {
        if msg.starts_with("[改名]")
            || msg.starts_with("[NFO] 已生成")
            || msg.starts_with("[标签辅助] 集成完成")
            || msg.starts_with("[语音辅助] 已生成")
        {
            return None;
        }
        if stripped.chars().all(|c| c == '━' || c == '─' || c == '═') {
            return None;
        }
    }
    let lv = match level {
        log::Level::Error => "err",
        log::Level::Warn => "warn",
        log::Level::Debug | log::Level::Trace => "debug",
        _ if msg.starts_with("[debug]") => "debug",
        _ => "",
    };
    Some((lv, stripped.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_normal_lines() {
        let (lv, text) = ui_forward_filter(log::Level::Info, "[1/3] 处理中", false).unwrap();
        assert_eq!(lv, "");
        assert_eq!(text, "[1/3] 处理中");
        let (lv, text) = ui_forward_filter(log::Level::Warn, " 警告 ", false).unwrap();
        assert_eq!(lv, "warn");
        assert_eq!(text, "警告");
        let (lv, _) = ui_forward_filter(log::Level::Error, "boom", false).unwrap();
        assert_eq!(lv, "err");
        let (lv, _) =
            ui_forward_filter(log::Level::Info, "[debug] LLM 输入 ━━ a.mp4", false).unwrap();
        assert_eq!(lv, "debug");
        let (lv, _) = ui_forward_filter(log::Level::Debug, "细节", false).unwrap();
        assert_eq!(lv, "debug");
    }

    #[test]
    fn skip_detail_and_separator_lines() {
        assert!(ui_forward_filter(log::Level::Info, "[改名] a.mp4 -> b.mp4", false).is_none());
        assert!(ui_forward_filter(log::Level::Info, "[NFO] 已生成 xxx.nfo", false).is_none());
        assert!(ui_forward_filter(log::Level::Info, "━━━━━━", false).is_none());
        assert!(ui_forward_filter(log::Level::Info, "───", false).is_none());
        assert!(ui_forward_filter(log::Level::Info, "═══", false).is_none());
        assert!(ui_forward_filter(log::Level::Info, " ━━ ── ══ ", false).is_some());
        assert!(ui_forward_filter(log::Level::Info, "   ", false).is_none());
        assert!(ui_forward_filter(log::Level::Info, "━━x", false).is_some());
    }

    #[test]
    fn verbose_bypasses_filters() {
        assert!(ui_forward_filter(log::Level::Info, "[改名] a.mp4 -> b.mp4", true).is_some());
        assert!(ui_forward_filter(log::Level::Info, "━━━━━━", true).is_some());
        assert!(ui_forward_filter(log::Level::Info, "   ", true).is_none());
    }

    #[test]
    fn subscribe_and_unsubscribe_dispatch() {
        let got = Arc::new(Mutex::new(Vec::<(log::Level, String)>::new()));
        let g = Arc::clone(&got);
        let id = subscribe(Arc::new(move |lv, _target, msg| {
            g.lock().unwrap().push((lv, msg.to_string()));
        }));
        subscribers().lock().unwrap().retain(|_| true);
        unsubscribe(id);
        assert!(subscribers().lock().unwrap().iter().all(|s| s.id != id));
    }
}
