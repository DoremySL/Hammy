//! 事件推送共享通道（Python `js_pusher` 对位）。

use std::sync::{Arc, RwLock};

use serde_json::Value;

/// 事件推送回调：`(method, args)`。
pub type EventPush = Arc<dyn Fn(&str, &[Value]) + Send + Sync>;

#[cfg(not(test))]
mod imp {
    use super::{EventPush, RwLock, Value};

    static EVENT_PUSH: RwLock<Option<EventPush>> = RwLock::new(None);

    pub fn set_event_push(push: Option<EventPush>) {
        *EVENT_PUSH.write().unwrap_or_else(|e| e.into_inner()) = push;
    }

    pub fn event_push() -> Option<EventPush> {
        EVENT_PUSH.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn push_event(method: &str, args: &[Value]) {
        if let Some(p) = event_push() {
            p(method, args);
        }
    }
}

#[cfg(test)]
mod imp {
    use std::thread::ThreadId;

    use super::{EventPush, RwLock, Value};

    /// 测试期仅同线程投递，避免并行单测串到共享事件捕获。
    static EVENT_PUSH: RwLock<Option<(ThreadId, EventPush)>> = RwLock::new(None);

    pub fn set_event_push(push: Option<EventPush>) {
        let cur = std::thread::current().id();
        *EVENT_PUSH.write().unwrap_or_else(|e| e.into_inner()) = push.map(|p| (cur, p));
    }

    pub fn event_push() -> Option<EventPush> {
        let cur = std::thread::current().id();
        EVENT_PUSH
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .filter(|(tid, _)| *tid == cur)
            .map(|(_, p)| p.clone())
    }

    pub fn push_event(method: &str, args: &[Value]) {
        if let Some(p) = event_push() {
            p(method, args);
        }
    }
}

pub use imp::{event_push, push_event, set_event_push};
