//! Python 值语义小工具收敛点；每个函数注明 Python 对位。

use serde_json::Value;

use std::path::PathBuf;

use hammy_engine::subprocess::CancelFlag;
use hammy_infra::downloader::LogFn;

/// Python 真值语义（None/0/空串/空容器为假）。
pub(crate) fn truthy(v: Option<&Value>) -> bool {
    match v {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(Value::Null) | None => false,
    }
}

/// Python `str(x)` 宽松对位（bool 用 Python 形态；llama_cpp 的 Null→"" 是另一语义）。
pub(crate) fn value_to_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        other => other.to_string(),
    }
}

/// Python 对位 `s[-n:]`（按字符截尾，不炸 char boundary）。
pub(crate) fn tail_chars(s: &str, n: usize) -> String {
    let count = s.chars().count();
    if count <= n {
        s.to_string()
    } else {
        s.chars().skip(count - n).collect()
    }
}

/// Python 对位 `Path(f).name`（ms 仓库路径以 '/' 分隔；Windows 展示名兼容 '\\'）。
pub(crate) fn display_basename(file: &str) -> &str {
    file.rsplit(['/', '\\']).next().unwrap_or(file)
}

/// Python 对位 `str(f)[:n]`（按字符截断）。
pub(crate) fn trunc200(s: &str) -> String {
    s.chars().take(200).collect()
}

/// 安装期取消判定（stop 未传入 → 未取消；各服务安装循环共用）。
pub(crate) fn install_cancelled(stop: Option<&dyn CancelFlag>) -> bool {
    stop.is_some_and(|s| s.is_cancelled())
}

/// `LogFn`（Send+Sync Arc）→ infra 原语要求的 `Option<&dyn Fn(&str)>`。
pub(crate) fn as_dyn_log(log_fn: &Option<LogFn>) -> Option<&dyn Fn(&str)> {
    log_fn.as_ref().map(|a| a.as_ref() as &dyn Fn(&str))
}

/// 原子创建唯一参数临时文件（tagger/ort_embedding/transcribe 共用）。
pub(crate) fn write_params_tempfile(prefix: &str, params: &Value) -> Result<PathBuf, String> {
    use std::io::Write;
    let body = serde_json::to_string(params).map_err(|e| format!("参数文件写入失败: {e}"))?;
    let mut f = tempfile::Builder::new()
        .prefix(&format!("{prefix}_"))
        .suffix(".json")
        .tempfile()
        .map_err(|e| format!("参数文件写入失败: {e}"))?;
    f.write_all(body.as_bytes())
        .map_err(|e| format!("参数文件写入失败: {e}"))?;
    f.into_temp_path()
        .keep()
        .map_err(|e| format!("参数文件写入失败: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn helpers_utf8_and_tempfile() {
        assert_eq!(tail_chars("错误信息测试", 3), "息测试");
        assert_eq!(trunc200(&"x".repeat(300)).chars().count(), 200);
        assert_eq!(display_basename(r"a\b/c.mp4"), "c.mp4");
        let p = write_params_tempfile("tst", &json!({"a": 1})).unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), r#"{"a":1}"#);
        let _ = std::fs::remove_file(&p);
    }
}
