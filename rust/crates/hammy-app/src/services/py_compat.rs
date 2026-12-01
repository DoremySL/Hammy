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

/// Python `_tempfile_params` 对位（进程号+纳秒命名；失败清理半成品；tagger/ort_embedding 共用）。
pub(crate) fn write_params_tempfile(prefix: &str, params: &Value) -> Result<PathBuf, String> {
    let name = format!(
        "{prefix}_{}_{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let path = std::env::temp_dir().join(name);
    let body = serde_json::to_string(params).map_err(|e| format!("参数文件写入失败: {e}"))?;
    std::fs::write(&path, body.as_bytes()).map_err(|e| {
        let _ = std::fs::remove_file(&path);
        format!("参数文件写入失败: {e}")
    })?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Python 真值语义逐类。
    #[test]
    fn truthy_python_semantics() {
        assert!(!truthy(None));
        assert!(!truthy(Some(&json!(null))));
        assert!(!truthy(Some(&json!(false))));
        assert!(truthy(Some(&json!(true))));
        assert!(!truthy(Some(&json!(0))));
        assert!(truthy(Some(&json!(0.1))));
        assert!(!truthy(Some(&json!(""))));
        assert!(truthy(Some(&json!("x"))));
        assert!(!truthy(Some(&json!([]))));
        assert!(truthy(Some(&json!([0]))));
        assert!(!truthy(Some(&json!({}))));
        assert!(truthy(Some(&json!({"a": 0}))));
    }

    /// str() 宽松对位直译测试。
    #[test]
    fn value_to_str_passes_strings_through() {
        assert_eq!(value_to_str(&json!("中文")), "中文");
        assert_eq!(value_to_str(&json!(null)), "null");
        assert_eq!(value_to_str(&json!(3)), "3");
        assert_eq!(value_to_str(&json!(true)), "True");
        assert_eq!(value_to_str(&json!(false)), "False");
        assert_eq!(value_to_str(&json!([1])), "[1]");
    }

    /// 参数临时文件：写入成功、失败清理半成品。
    #[test]
    fn write_params_tempfile_writes_json() {
        let p = write_params_tempfile("tst", &json!({"a": 1})).unwrap();
        assert!(p.to_string_lossy().contains("tst_"));
        let body = std::fs::read_to_string(&p).unwrap();
        assert_eq!(body, r#"{"a":1}"#);
        let _ = std::fs::remove_file(&p);
    }

    /// `s[-n:]` 按字符截尾 + char boundary 安全。
    #[test]
    fn tail_chars_respects_char_boundary() {
        assert_eq!(tail_chars("abcdef", 3), "def");
        assert_eq!(tail_chars("ab", 10), "ab");
        assert_eq!(tail_chars("错误信息测试", 3), "息测试");
    }

    /// `Path(f).name`：'/' 与 '\\' 均作分隔；无分隔符原样。
    #[test]
    fn display_basename_splits_both_separators() {
        assert_eq!(display_basename("a/b/c.mp4"), "c.mp4");
        assert_eq!(display_basename(r"a\b\c.mp4"), "c.mp4");
        assert_eq!(display_basename("c.mp4"), "c.mp4");
    }

    /// `str(f)[:n]` 按字符截断。
    #[test]
    fn trunc200_takes_leading_chars() {
        assert_eq!(trunc200("abcdef"), "abcdef");
        assert_eq!(trunc200("错误信息测试").chars().count(), 6);
        let long: String = "x".repeat(300);
        assert_eq!(trunc200(&long).chars().count(), 200);
    }
}
