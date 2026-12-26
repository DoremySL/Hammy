//! AI 分析与 JSON 提取（Python `batch_rename/ai.py` 对位；reqwest blocking 非流式调用，重试层映射 openai SDK）。

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::thread;
use std::time::Duration;

use log::{debug, error, info, warn};
use serde_json::{Map, Value, json};

use crate::config::Config;
use crate::naming::path_stem;
use crate::similarity::CancelFlag;
use crate::term_recall::{TagItem, TermRecall};
use crate::types::Frame;
use crate::utils::{is_valid_thumb_time, norm_language, py_trim};

// ═══ 常量 ═══════════════════════════════════════════════════════

/// AI 上下文溢出错误检测关键词。Python 对位 `_CONTEXT_ERROR_KEYWORDS`（逐字对照）。
const CONTEXT_ERROR_KEYWORDS: [&str; 8] = [
    "context_length_exceeded",
    "context length",
    "max_length",
    "maximum context length",
    "maximum token",
    "message too long",
    "reduce the length",
    "too many tokens",
];

/// 退避策略：线性递增封顶 + 随机抖动。
const BACKOFF_BASE_SEC: f64 = 2.0;
const BACKOFF_MAX_SEC: f64 = 30.0;

/// 第二轮修订指令（中/英）。Python 对位 `_REFINE_INSTRUCTION`。
const REFINE_INSTRUCTION_ZH: &str = concat!(
    "请以画面为最高依据，对首轮 JSON 进行修订：\n",
    "1. tags：仅当对应角色/IP/概念确实出现时，采用词条中文名并统一首轮同义自造词；严禁塞入未出现词条。\n",
    "2. plot：仅在词条用词更准确时微调润色，保持100—260字与原约束，严禁提及词条或检索来源。\n",
    "3. title：仅在词条明显更准确时优化用词。\n",
);
const REFINE_INSTRUCTION_EN: &str = concat!(
    "Refine the round-1 JSON using the keyframes as ultimate truth (keep all text fields in Simplified Chinese):\n",
    "1. tags: Only when a candidate's character/IP/concept genuinely appears, adopt its Chinese name and ",
    "unify round-1 synonyms; never add unconfirmed terms.\n",
    "2. plot: Polish only when a term improves accuracy; keep the 100-260 Chinese-character limit and ",
    "never mention the glossary or retrieval source.\n",
    "3. title: Update wording only if a candidate clearly improves accuracy.\n",
);
/// Python 对位 `_REFINE_THUMB`。
const REFINE_THUMB_ZH: &str = "4. thumb_time：保持首轮结果不变。\n";
const REFINE_THUMB_EN: &str = "4. thumb_time: Keep the round-1 value unchanged.\n";
/// Python 对位 `_REFINE_TAIL`。
const REFINE_TAIL_ZH: &str =
    "输出完整修订后 JSON（结构、字段顺序与首轮一致），勿输出任何其他内容。";
const REFINE_TAIL_EN: &str = "Output the complete revised JSON matching the exact round-1 schema and field order, with no extra text.";

fn prompt_is_en(config: &Config) -> bool {
    norm_language(&config.prompt_language) == "en"
}

// ═══ 上下文溢出检测 ═════════════════════════════════════════════

/// 判断错误信息是否为上下文窗口溢出。Python 对位 `is_context_error`。
pub fn is_context_error(err_msg: &str) -> bool {
    let lower = err_msg.to_lowercase();
    CONTEXT_ERROR_KEYWORDS.iter().any(|k| lower.contains(k))
}

// ═══ 错误类型 ═══════════════════════════════════════════════════

/// analyze_frames 结果的 error_kind 分类；Python 对位字符串 `"" 成功 / format / empty / api / server / retryable / cancel / other`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// 成功（Python 对位空串 `""`）
    Success,
    /// AI 输出格式错误 / title 为空（立即重试分支）
    Format,
    /// 空内容
    Empty,
    /// API 错误（不可重试的 4xx，直接终止）
    Api,
    /// 服务器错误（APIStatusError 非 429/5xx 的分类标签）
    Server,
    /// 可重试（连接 / 超时 / 限流 / 5xx）
    Retryable,
    /// 已取消
    Cancel,
    /// 未知错误
    Other,
}

impl ErrorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ErrorKind::Success => "",
            ErrorKind::Format => "format",
            ErrorKind::Empty => "empty",
            ErrorKind::Api => "api",
            ErrorKind::Server => "server",
            ErrorKind::Retryable => "retryable",
            ErrorKind::Cancel => "cancel",
            ErrorKind::Other => "other",
        }
    }
}

/// AI 调用与解析错误（Python 对位 openai 异常类 + ai.py 自定义异常的统一映射）。
#[derive(Debug, Clone, thiserror::Error)]
pub enum AiError {
    /// 连接失败（DNS / 拒绝连接等）。Python 对位 `openai.APIConnectionError`。
    #[error("API 连接失败: {0}")]
    Connection(String),
    /// 请求超时（config.ai_timeout）。Python 对位 `openai.APITimeoutError`。
    #[error("API 请求超时: {0}")]
    Timeout(String),
    /// 限流（HTTP 429）。`retry_after` 为构造时解析的 Retry-After 头秒数
    ///（缺失/非法为 None）。
    #[error("API 限流 (HTTP 429): {message}")]
    RateLimit {
        message: String,
        retry_after: Option<f64>,
    },
    /// 服务端错误（HTTP 5xx）。Python 对位 `openai.InternalServerError`。
    #[error("API 服务器错误 (HTTP {status}): {message}")]
    Server {
        status: u16,
        message: String,
        retry_after: Option<f64>,
    },
    /// 其余 HTTP 状态错误（4xx 等）。Python 对位 `openai.APIStatusError`（非 429/5xx）。
    #[error("API 错误 (HTTP {status}): {message}")]
    ApiStatus {
        status: u16,
        message: String,
        retry_after: Option<f64>,
    },
    /// AI 输出 JSON 格式错误（可立即重试，无需退避）。Python 对位 `AIFormatError`。
    #[error("{0}")]
    Format(String),
    /// AI 返回的 title 为空（可立即重试，无需退避）。Python 对位 `AITitleEmptyError`。
    #[error("AI 返回的 title 为空")]
    TitleEmpty,
    /// AI 返回空内容。Python 对位 `ValueError("AI 返回空内容")`。
    #[error("AI 返回空内容")]
    Empty,
    /// 其余错误。
    #[error("{0}")]
    Other(String),
}

impl AiError {
    /// Python 对位 `_error_kind_of`：异常 → error_kind 分类（429/5xx → retryable，其余状态 → server）。
    pub fn kind(&self) -> ErrorKind {
        match self {
            // Python 对位 APIStatusError 分支：sc == 429 或 500 <= sc < 600
            AiError::RateLimit { .. } | AiError::Server { .. } => ErrorKind::Retryable,
            // Python 对位 APIStatusError 分支：其余状态 → "server"
            AiError::ApiStatus { .. } => ErrorKind::Server,
            // Python 对位 bindings.retryable_errors（APIConnectionError/APITimeoutError）
            AiError::Connection(_) | AiError::Timeout(_) => ErrorKind::Retryable,
            // Python 对位 ValueError（AIFormatError/AITitleEmptyError 同为 ValueError 子类，流程中先被立即重试分支截获）
            AiError::Empty | AiError::Format(_) | AiError::TitleEmpty => ErrorKind::Empty,
            AiError::Other(_) => ErrorKind::Other,
        }
    }

    pub fn retry_after_secs(&self) -> Option<f64> {
        match self {
            AiError::RateLimit { retry_after, .. }
            | AiError::Server { retry_after, .. }
            | AiError::ApiStatus { retry_after, .. } => *retry_after,
            _ => None,
        }
    }
}

// ═══ JSON 容错解析 ══════════════════════════════════════════════
//
// Python `json.loads(strict=False)` 三重容错对位：①括号配对扫描取首个 JSON 对象 ②尾随逗号修复重试 ③require_key 大小写不敏感；strict=False 由 escape_controls_in_strings 两段式复刻。

/// Python 对位 `json.loads(s, strict=False)`：字符串内裸控制字符转义后重解析；
/// NaN/Infinity → null、孤立代理 → U+FFFD（serde_json 无法表达的 Python 扩展）。
fn parse_loose_json(s: &str) -> Option<Value> {
    if let Ok(v) = serde_json::from_str(s) {
        return Some(v);
    }
    let sanitized = sanitize_json_extensions(s);
    if let Ok(v) = serde_json::from_str(&sanitized) {
        return Some(v);
    }
    serde_json::from_str(&escape_controls_in_strings(&sanitized)).ok()
}

/// 容忍 Python json 的 NaN/Infinity 字面量与孤立代理转义。
fn sanitize_json_extensions(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    let mut in_string = false;
    let mut i = 0usize;
    while i < s.len() {
        let c = s[i..].chars().next().unwrap();
        if in_string {
            if c == '"' {
                in_string = false;
                out.push(c);
                i += 1;
            } else if c == '\\' {
                if let Some(hex) = s.get(i + 2..i + 6).filter(|_| s[i..].starts_with("\\u"))
                    && let Ok(v) = u32::from_str_radix(hex, 16)
                {
                    if (0xD800..=0xDBFF).contains(&v) {
                        let pair = s
                            .get(i + 6..i + 12)
                            .filter(|p| p.starts_with("\\u"))
                            .and_then(|p| u32::from_str_radix(&p[2..], 16).ok())
                            .filter(|lo| (0xDC00..=0xDFFF).contains(lo));
                        if pair.is_some() {
                            out.push_str(&s[i..i + 12]);
                            i += 12;
                        } else {
                            out.push_str("\\uFFFD");
                            i += 6;
                        }
                    } else if (0xDC00..=0xDFFF).contains(&v) {
                        out.push_str("\\uFFFD");
                        i += 6;
                    } else {
                        out.push_str(&s[i..i + 6]);
                        i += 6;
                    }
                    continue;
                }
                out.push(c);
                i += 1;
                if i < s.len() {
                    let n = s[i..].chars().next().unwrap();
                    out.push(n);
                    i += n.len_utf8();
                }
            } else {
                out.push(c);
                i += c.len_utf8();
            }
        } else if c == '"' {
            in_string = true;
            out.push(c);
            i += 1;
        } else if s[i..].starts_with("NaN") {
            out.push_str("null");
            i += 3;
        } else if s[i..].starts_with("Infinity") {
            out.push_str("null");
            i += 8;
        } else if s[i..].starts_with("-Infinity") {
            out.push_str("null");
            i += 9;
        } else {
            out.push(c);
            i += c.len_utf8();
        }
    }
    out
}

/// 字符串字面量内的裸控制字符 → JSON 转义（strict=False 复刻第二段）；字符串外不动（两侧同样解析失败）。
fn escape_controls_in_strings(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    let mut in_string = false;
    let mut escape_next = false;
    for c in s.chars() {
        if escape_next {
            escape_next = false;
            out.push(c);
            continue;
        }
        if in_string {
            if c == '\\' {
                escape_next = true;
                out.push(c);
            } else if c == '"' {
                in_string = false;
                out.push(c);
            } else if (c as u32) < 0x20 {
                match c {
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    '\u{8}' => out.push_str("\\b"),
                    '\u{c}' => out.push_str("\\f"),
                    other => out.push_str(&format!("\\u{:04x}", other as u32)),
                }
            } else {
                out.push(c);
            }
            continue;
        }
        if c == '"' {
            in_string = true;
        }
        out.push(c);
    }
    out
}

/// Python 对位 `_strip_trailing_commas`：删除紧邻 } 或 ] 的尾随逗号（结构字符全 ASCII，逐字节扫描等价）。
fn strip_trailing_commas(s: &str) -> String {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut out: Vec<u8> = Vec::with_capacity(n);
    let mut in_string = false;
    let mut escape_next = false;
    let mut i = 0usize;
    while i < n {
        let ch = bytes[i];
        if escape_next {
            escape_next = false;
            out.push(ch);
            i += 1;
            continue;
        }
        if in_string {
            if ch == b'\\' {
                escape_next = true;
            } else if ch == b'"' {
                in_string = false;
            }
            out.push(ch);
            i += 1;
            continue;
        }
        if ch == b'"' {
            in_string = true;
            out.push(ch);
            i += 1;
            continue;
        }
        if ch == b',' {
            let mut j = i + 1;
            while j < n && matches!(bytes[j], b' ' | b'\t' | b'\r' | b'\n') {
                j += 1;
            }
            // 紧邻 } 或 ] 的逗号：跳过不输出
            if j < n && matches!(bytes[j], b'}' | b']') {
                i += 1;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }
    // 仅剔除 ASCII 结构字符，UTF-8 合法性不变
    String::from_utf8(out).expect("strip_trailing_commas 不破坏 UTF-8 合法性")
}

/// 提取首个包含 title 键的合法 JSON 对象。
fn extract_first_json(text: &str) -> Option<Map<String, Value>> {
    let bytes = text.as_bytes();
    let text_len = bytes.len();
    let mut search_from = 0usize;
    while search_from < text_len {
        let start = bytes[search_from..]
            .iter()
            .position(|&b| b == b'{')
            .map(|p| p + search_from)?;
        let mut depth = 0i32;
        let mut in_string = false;
        let mut escape_next = false;
        let mut closed_at: Option<usize> = None;
        let mut i = start;
        while i < text_len {
            let ch = bytes[i];
            if escape_next {
                escape_next = false;
                i += 1;
                continue;
            }
            if in_string && ch == b'\\' {
                escape_next = true;
                i += 1;
                continue;
            }
            if ch == b'"' {
                in_string = !in_string;
                i += 1;
                continue;
            }
            if in_string {
                i += 1;
                continue;
            }
            if ch == b'{' {
                depth += 1;
            } else if ch == b'}' {
                depth -= 1;
                if depth == 0 {
                    closed_at = Some(i);
                    break;
                }
            }
            i += 1;
        }
        let Some(end) = closed_at else {
            // Python for-else：该 { 无配对，从下一个 { 继续
            search_from = start + 1;
            continue;
        };
        let candidate = &text[start..=end];
        let obj = match parse_loose_json(candidate) {
            Some(o) => o,
            None => match parse_loose_json(&strip_trailing_commas(candidate)) {
                Some(o) => o,
                None => {
                    search_from = end + 1;
                    continue;
                }
            },
        };
        match obj {
            Value::Object(m) if m.keys().any(|k| k.to_lowercase() == "title") => {
                return Some(m);
            }
            // 非 dict（不可达）或缺 require_key：跳过该候选继续搜索
            _ => {
                search_from = end + 1;
                continue;
            }
        }
    }
    None
}

/// Python 对位 `_parse_ai_response`：先整串直接解析，再括号扫描取首个含 title 的对象；都失败 → [`AiError::Format`]。
fn parse_ai_response(raw: &str) -> Result<Map<String, Value>, AiError> {
    // Python 对位 raw.lstrip("\ufeff")
    let raw = raw.trim_start_matches('\u{feff}');
    if let Some(Value::Object(m)) = parse_loose_json(raw) {
        return Ok(m);
    }
    if let Some(m) = extract_first_json(raw) {
        return Ok(m);
    }
    debug!("原始内容: {}...", raw.chars().take(200).collect::<String>());
    Err(AiError::Format(
        "AI 输出格式错误 (未检测到包含 title 的完整JSON结构)".into(),
    ))
}

// ═══ 格式化与消息构建 ═══════════════════════════════════════════

/// 秒 → HH:MM:SS（四舍五入到秒，小时位补零）。
fn fmt_hms(seconds: f64) -> String {
    let total = ((seconds + 0.5).trunc() as i64).max(0);
    let (h, rem) = (total / 3600, total % 3600);
    let (m, s) = (rem / 60, rem % 60);
    format!("{h:02}:{m:02}:{s:02}")
}

/// Python 对位 `_build_messages`：构建 API 请求消息；recall_section 为首轮注入的字面召回段落。
#[allow(clippy::too_many_arguments)]
fn build_messages(
    frames: &[Frame],
    config: &Config,
    video_path: &str,
    duration: f64,
    container_title: &str,
    extra_meta: &str,
    recall_section: &str,
) -> Vec<Value> {
    // Python 对位 Path(video_path).name
    let vid_name = Path::new(video_path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let en = prompt_is_en(config);
    // Python 对位 `if duration > 0`（显式比较；NaN > 0 为假 → "未知"，同 Python）
    let dur_str = if duration > 0.0 {
        fmt_hms(duration)
    } else if en {
        "Unknown".to_string()
    } else {
        "未知".to_string()
    };
    let mut meta_parts = if en {
        vec![
            format!("- Original filename: {vid_name}"),
            format!("- Video duration: {dur_str}"),
        ]
    } else {
        vec![
            format!("- 原始文件名: {vid_name}"),
            format!("- 视频总时长: {dur_str}"),
        ]
    };
    // Python 对位 `if container_title:`（非空串真值）
    if !container_title.is_empty() {
        if en {
            meta_parts.push(format!("- Container title: {container_title}"));
        } else {
            meta_parts.push(format!("- 容器标题: {container_title}"));
        }
    }
    let meta_header = if en {
        "[Auxiliary Reference Info]"
    } else {
        "[辅助参考信息]"
    };
    let mut meta_info = format!("\n\n{meta_header}\n{}", meta_parts.join("\n"));
    if !extra_meta.is_empty() {
        meta_info.push_str("\n\n");
        meta_info.push_str(extra_meta);
    }

    let mut messages: Vec<Value> = Vec::new();
    // Python 对位 `if config.system_prompt:`（非空串真值）
    if !config.system_prompt.is_empty() {
        messages.push(json!({"role": "system", "content": config.system_prompt}));
    }

    let mut user_content: Vec<Value> = Vec::new();
    for frame in frames {
        // Python 对位 `if config.frame_time_tags:`（i64 真值：非 0 即真）
        if config.frame_time_tags != 0 {
            user_content.push(json!({
                "type": "text",
                "text": format!("\n{}:", fmt_hms(frame.ts)),
            }));
        }
        user_content.push(json!({
            "type": "image_url",
            "image_url": {"url": format!("data:image/jpeg;base64,{}", frame.b64)},
        }));
    }
    user_content.push(json!({"type": "text", "text": meta_info}));
    // Python 对位 config.prompt + ("\n\n" + recall_section if recall_section else "")
    let prompt_tail = if recall_section.is_empty() {
        String::new()
    } else {
        format!("\n\n{recall_section}")
    };
    user_content.push(json!({"type": "text", "text": format!("{}{}", config.prompt, prompt_tail)}));
    messages.push(json!({"role": "user", "content": user_content}));
    // Python 对位 debug 模式：LLM 输入摘要（[debug] 前缀行供日志界面高亮）
    if config.debug_log {
        let mut parts: Vec<String> = Vec::new();
        if !config.system_prompt.is_empty() {
            parts.push(format!(
                "[system 预设 {} 字]",
                config.system_prompt.chars().count()
            ));
        }
        for frame in frames {
            if config.frame_time_tags != 0 {
                parts.push(format!("{}: [图片]", fmt_hms(frame.ts)));
            } else {
                parts.push("[图片]".to_string());
            }
        }
        parts.push(format!("\n{}", meta_info.trim_start_matches('\n')));
        parts.push(format!(
            "[任务提示预设 {} 字]",
            config.prompt.chars().count()
        ));
        if !recall_section.is_empty() {
            parts.push(recall_section.to_string());
        }
        info!("[debug] LLM 输入 ━━ {vid_name}\n{}", parts.join("\n"));
    }
    messages
}

// ═══ Python 值语义辅助 ══════════════════════════════════════════

/// Python 真值对位：None/False/0/0.0/""/[]/{} 为假，其余为真。
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python `str(v)` 对位：字符串原样、true/false → "True"/"False"、Null → "None"、容器 JSON 序列化兜底。
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else {
                n.as_f64().map(|f| f.to_string()).unwrap_or_default()
            }
        }
        Value::Null => "None".to_string(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// Python 对位 `_get_ci`：大小写不敏感取键。
fn get_ci<'a>(data: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    let key = key.to_lowercase();
    data.iter()
        .find(|(k, _)| k.to_lowercase() == key)
        .map(|(_, v)| v)
}

/// Python 对位 `data.get(key) or _get_ci(data, key) or ""` 的真值链取值；全空返回 None。
fn data_field<'a>(data: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    get_ci(data, key).filter(|v| py_truthy(v))
}

/// Python 对位 `str(v).strip()`（真值链取值 + 剥空白）。
fn py_str_trimmed(v: Option<&Value>) -> String {
    match v {
        Some(v) => py_trim(&py_str(v)).to_string(),
        None => String::new(),
    }
}

/// Python 对位 `_clean_tags`：去重标签列表；str 按 `[,、，]` 切分兜底，真值过滤 + strip + lower 去重保序。
fn clean_tags(v: Option<&Value>) -> Vec<String> {
    let Some(v) = v else {
        return Vec::new(); // Python 对位 or 链兜底 []
    };
    let items: Vec<Value> = match v {
        // Python 对位 isinstance(tags, str) → re.split(r"[,、，]", tags)
        Value::String(s) => s
            .split([',', '、', '，'])
            .map(|f| Value::String(f.to_string()))
            .collect(),
        // Python 对位 isinstance(tags, list) → 逐元素
        Value::Array(a) => a.clone(),
        // Python 对位其余类型 → []
        _ => return Vec::new(),
    };
    let mut seen: HashSet<String> = HashSet::new();
    let mut unique: Vec<String> = Vec::new();
    for t in &items {
        // Python 对位 `if not t: continue`
        if !py_truthy(t) {
            continue;
        }
        // Python 对位 `s = str(t).strip()`
        let s = py_trim(&py_str(t)).to_string();
        // Python 对位 `s_lower = s.lower()`，去重保序
        let s_lower = s.to_lowercase();
        if seen.insert(s_lower) {
            unique.push(s);
        }
    }
    unique
}

// ═══ 结果类型 ═══════════════════════════════════════════════════

/// analyze_frames 的返回值（Python `AnalyzeResult(NamedTuple)` 对位；recalled = 增强模式候选数，-1 = 非增强）。
#[derive(Debug, Clone, PartialEq)]
pub struct AnalyzeResult {
    pub title: String,
    pub plot: String,
    pub tags: Vec<String>,
    pub retries: i64,
    pub err_msg: String,
    /// Python 对位字符串 error_kind（见 [`ErrorKind`]）
    pub error_kind: ErrorKind,
    pub thumb_time: String,
    pub raw: String,
    pub recalled: i64,
    pub recalled_keywords: Vec<String>,
}

impl AnalyzeResult {
    /// Python 对位 `AnalyzeResult(title, plot, tags, retries, err_msg[, error_kind])`：其余字段取 Python 默认。
    pub fn new(
        title: &str,
        plot: &str,
        tags: Vec<String>,
        retries: i64,
        err_msg: &str,
        error_kind: ErrorKind,
    ) -> Self {
        Self {
            title: title.to_string(),
            plot: plot.to_string(),
            tags,
            retries,
            err_msg: err_msg.to_string(),
            error_kind,
            thumb_time: String::new(),
            raw: String::new(),
            recalled: -1,
            recalled_keywords: Vec::new(),
        }
    }
}

// ═══ 传输层（Python OpenAIClient.chat.completions.create 对位） ═══

/// chat/completions 传输抽象（可注入桩传输单测）。
pub trait ChatTransport: Send + Sync {
    /// 单次非流式 chat/completions 调用：非 2xx → Err 状态变体；响应 JSON 解析失败 → Err(Other)。
    fn chat_completions(&self, body: Value, timeout_secs: u64) -> Result<Value, AiError>;
}

/// OpenAI 兼容客户端（仅发单次请求，重试统一由外层可取消重试循环负责）。
pub struct AiClient {
    pub base_url: String,
    pub api_key: String,
    http: reqwest::blocking::Client,
}

fn status_error(resp: reqwest::blocking::Response) -> AiError {
    let status = resp.status().as_u16();
    let retry_after = read_retry_after(resp.headers());
    let message = resp.text().unwrap_or_default();
    match status {
        429 => AiError::RateLimit {
            message,
            retry_after,
        },
        500..=599 => AiError::Server {
            status,
            message,
            retry_after,
        },
        _ => AiError::ApiStatus {
            status,
            message,
            retry_after,
        },
    }
}

impl AiClient {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Result<Self, AiError> {
        let http = reqwest::blocking::Client::builder()
            .user_agent(concat!("Hammy/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| AiError::Other(format!("创建 AI 客户端失败: {e}")))?;
        Ok(Self {
            base_url: base_url.into(),
            api_key: api_key.into(),
            http,
        })
    }

    fn chat_once(&self, body: &Value, timeout_secs: u64) -> Result<Value, AiError> {
        let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));
        let resp = self
            .http
            .post(&url)
            .bearer_auth(&self.api_key)
            .timeout(Duration::from_secs(timeout_secs))
            .json(body)
            .send()
            .map_err(reqwest_err_to_ai)?;
        if !resp.status().is_success() {
            return Err(status_error(resp));
        }
        resp.json::<Value>().map_err(reqwest_err_to_ai)
    }

    /// `GET {base_url}/models`（GUI 连接检测用）。
    pub fn list_models(&self, timeout_secs: u64) -> Result<Value, AiError> {
        let url = format!("{}/models", self.base_url.trim_end_matches('/'));
        let resp = self
            .http
            .get(&url)
            .bearer_auth(&self.api_key)
            .timeout(Duration::from_secs(timeout_secs))
            .send()
            .map_err(reqwest_err_to_ai)?;
        if !resp.status().is_success() {
            return Err(status_error(resp));
        }
        resp.json::<Value>().map_err(reqwest_err_to_ai)
    }
}

impl ChatTransport for AiClient {
    fn chat_completions(&self, body: Value, timeout_secs: u64) -> Result<Value, AiError> {
        self.chat_once(&body, timeout_secs)
    }
}

fn reqwest_err_to_ai(e: reqwest::Error) -> AiError {
    if e.is_timeout() {
        AiError::Timeout(e.to_string())
    } else if e.is_builder() {
        AiError::Other(e.to_string())
    } else {
        AiError::Connection(e.to_string())
    }
}

fn read_retry_after(headers: &reqwest::header::HeaderMap) -> Option<f64> {
    let v = headers.get("retry-after")?.to_str().ok()?;
    v.trim().parse::<f64>().ok()
}

// ═══ 退避与重试 ═════════════════════════════════════════════════

/// 轻量抖动熵源：LCG，[0,1) 均匀分布（random.uniform 对位）。
fn jitter_uniform() -> f64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static STATE: AtomicU64 = AtomicU64::new(0);
    let mut s = STATE.load(Ordering::Relaxed);
    if s == 0 {
        s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15)
            | 1;
    }
    s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    STATE.store(s, Ordering::Relaxed);
    // 取高 24 位 → [0, 1)
    (s >> 40) as f64 / (1u64 << 24) as f64
}

/// Python 对位 `_backoff_secs`：Retry-After（>0）直接采用封顶 30s；否则线性退避封顶 30s + 抖动 [0,1)。
fn backoff_secs(e: &AiError, attempt: i64) -> f64 {
    if let Some(ra) = e.retry_after_secs()
        && ra > 0.0
    {
        return ra.min(BACKOFF_MAX_SEC);
    }
    (BACKOFF_BASE_SEC * (attempt + 1) as f64).min(BACKOFF_MAX_SEC) + jitter_uniform()
}

/// Python 对位 `stop_event.wait(secs)`：等待 secs 或取消，true = 已取消。
fn wait_backoff(cancel: &dyn CancelFlag, secs: f64) -> bool {
    if cancel.is_cancelled() {
        return true;
    }
    let total = Duration::from_secs_f64(secs.max(0.0));
    let mut waited = Duration::ZERO;
    while waited < total {
        let step = Duration::from_millis(50).min(total - waited);
        thread::sleep(step);
        waited += step;
        if cancel.is_cancelled() {
            return true;
        }
    }
    false
}

/// Python 对位 `_KIND_PREFIX`：server/retryable/empty/other → 日志前缀（format/api/cancel 流程中不可达，空串兜底）。
fn kind_prefix(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::Server => "服务器错误",
        ErrorKind::Retryable => "可重试",
        ErrorKind::Empty => "空内容",
        ErrorKind::Other => "未知错误",
        _ => "",
    }
}

/// Python 对位 `_handle_retryable_error`：处理一次可重试异常；None = 退避后继续，Some = 终止。
fn handle_retryable_error(
    e: &AiError,
    attempt: i64,
    max_attempts: i64,
    cancel: &dyn CancelFlag,
) -> Option<AnalyzeResult> {
    let label = format!("{}/{}", attempt + 1, max_attempts);

    // ApiStatus 变体即「其余状态」（429→RateLimit、5xx→Server 已在构造边界分流），与 Python isinstance+状态码双判等价
    if matches!(e, AiError::ApiStatus { .. }) {
        error!("API 错误: {e}");
        return Some(AnalyzeResult::new(
            "",
            "",
            Vec::new(),
            attempt,
            &format!("API错误: {e}"),
            ErrorKind::Api,
        ));
    }

    let kind = e.kind();
    warn!("{} ({label}): {e}", kind_prefix(kind));
    if attempt + 1 < max_attempts && wait_backoff(cancel, backoff_secs(e, attempt)) {
        return Some(AnalyzeResult::new(
            "",
            "",
            Vec::new(),
            attempt,
            "已取消",
            ErrorKind::Cancel,
        ));
    }
    None
}

// ═══ 单次调用与解析 ═════════════════════════════════════════════

/// Python 对位 `_call_and_parse`：单次调用 AI 并解析响应；取消不是错误，以 Ok(error_kind=Cancel) 表达。
fn call_and_parse(
    client: &Arc<dyn ChatTransport>,
    model: &str,
    messages: &[Value],
    config: &Config,
    cancel: &dyn CancelFlag,
    slot_id: Option<i64>,
) -> Result<AnalyzeResult, AiError> {
    // Python 对位 create(timeout=config.ai_timeout)（未钳负值防御性按 1s 处理）
    let timeout_secs = config.ai_timeout.max(1) as u64;

    // 请求体按 Python kwargs 构造序插入（序列化键序见模块 doc B 层契约）
    let mut body = Map::new();
    body.insert("model".into(), json!(model));
    body.insert("messages".into(), Value::Array(messages.to_vec()));
    if let Some(id) = slot_id {
        // Python 对位 kwargs["extra_body"] = {"id_slot": ...}：SDK 合并进请求体顶层（llama-server 扩展字段）
        body.insert("id_slot".into(), json!(id));
    }
    if config.enforce_json_mode {
        // Python 对位 kwargs["response_format"] = {"type": "json_object"}
        body.insert("response_format".into(), json!({"type": "json_object"}));
    }
    let body = Value::Object(body);

    // Python 对位 while t.is_alive(): if stop_event.wait(0.2): return cancel 的 daemon 线程轮询；
    // 取消优先（结果照常丢弃，对位 daemon=True）；每轮先查取消再收结果，复刻竞态语义
    let (tx, rx) = channel();
    let worker = Arc::clone(client);
    let handle = thread::spawn(move || {
        let _ = tx.send(worker.chat_completions(body, timeout_secs));
    });
    let resp: Value = loop {
        if cancel.is_cancelled() {
            drop(handle);
            return Ok(AnalyzeResult::new(
                "",
                "",
                Vec::new(),
                0,
                "已取消",
                ErrorKind::Cancel,
            ));
        }
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(Ok(v)) => break v,
            Ok(Err(e)) => {
                drop(handle);
                return Err(e);
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                let _ = handle.join();
                return Err(AiError::Other("AI 调用线程异常退出".into()));
            }
        }
    };
    drop(handle);

    // Python 对位 `if not (resp.choices and resp.choices[0].message)`：缺失/非 dict → ValueError("AI 返回空内容")
    let message = resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"));
    let message = match message {
        Some(m @ Value::Object(_)) => m,
        _ => return Err(AiError::Empty),
    };
    // Python 对位 `(message.content or "").strip()`：非 str → SDK pydantic ValidationError（"empty" 分类）
    let raw = match message.get("content") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => py_trim(s).to_string(),
        Some(_) => return Err(AiError::Empty),
    };
    let data = parse_ai_response(&raw)?;
    // Python 对位真值链 + .strip('"\'').strip()：先剥引号（" 与 '），再剥空白
    let title = match data_field(&data, "title") {
        Some(v) => py_str(v),
        None => String::new(),
    };
    let title = py_trim(title.trim_matches(|c| c == '"' || c == '\'')).to_string();
    let plot = py_str_trimmed(data_field(&data, "plot"));
    // Python 对位 `_clean_tags(data.get("tags") or _get_ci(data, "tags") or [])`
    let tags = clean_tags(data_field(&data, "tags"));
    let thumb_time = py_str_trimmed(data_field(&data, "thumb_time"));
    let thumb_time = if is_valid_thumb_time(&thumb_time) {
        thumb_time
    } else {
        String::new()
    };
    if title.is_empty() {
        return Err(AiError::TitleEmpty);
    }
    Ok(AnalyzeResult {
        title,
        plot,
        tags,
        retries: 0,
        err_msg: String::new(),
        error_kind: ErrorKind::Success,
        thumb_time,
        raw,
        recalled: -1,
        recalled_keywords: Vec::new(),
    })
}

// ═══ RAG 二轮修订 ═══════════════════════════════════════════════

/// Python 对位 `_refine_round`：第二轮纯向量召回（排除首轮已注入关键词）→ assistant(首轮)+user(候选) 请求修订，失败沿用首轮。
#[allow(clippy::too_many_arguments)]
fn refine_round(
    client: Arc<dyn ChatTransport>,
    model: &str,
    messages: &[Value],
    result: AnalyzeResult,
    config: &Config,
    cancel: &dyn CancelFlag,
    video_path: &str,
    container_title: &str,
    extra_meta: &str,
    slot_id: Option<i64>,
    term_recall: &TermRecall,
    literal_keywords: &[String],
) -> AnalyzeResult {
    // BTreeMap 键序 ≠ Python dict 插入序，但段落顺序不影响召回（见 term_recall.rs）
    let mut parts = BTreeMap::new();
    parts.insert("plot".to_string(), result.plot.clone());
    // Python 对位 " ".join([*result.tags, result.title])
    parts.insert("tags".to_string(), {
        let mut kws = result.tags.clone();
        kws.push(result.title.clone());
        kws.join(" ")
    });
    // Python 对位 " ".join(x for x in (Path(video_path).stem, container_title) if x)
    parts.insert("filename".to_string(), {
        let stem = path_stem(Path::new(video_path));
        let mut segs: Vec<&str> = Vec::new();
        if !stem.is_empty() {
            segs.push(&stem);
        }
        if !container_title.is_empty() {
            segs.push(container_title);
        }
        segs.join(" ")
    });
    parts.insert("aux".to_string(), extra_meta.to_string());
    let candidates = term_recall.recall_dense(&parts, literal_keywords, Some(cancel));
    if cancel.is_cancelled() {
        return AnalyzeResult::new("", "", Vec::new(), 0, "已取消", ErrorKind::Cancel);
    }
    if candidates.is_empty() {
        if config.debug_log {
            info!(
                "[debug] 二轮：无向量候选，跳过 ━━ {}",
                Path::new(video_path)
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default()
            );
        }
        // 无候选：单轮结束（recalled=0）
        let mut r = result;
        r.recalled = 0;
        r.recalled_keywords = Vec::new();
        return r;
    }
    let keywords: Vec<String> = candidates.iter().map(|it| it.keyword.clone()).collect();

    let en = prompt_is_en(config);
    let instruction = if en {
        REFINE_INSTRUCTION_EN
    } else {
        REFINE_INSTRUCTION_ZH
    };
    let tail = if en { REFINE_TAIL_EN } else { REFINE_TAIL_ZH };
    // frame_time_tags==2 时提示模板才含 thumb_time 字段，修订项随之插入
    let thumb_line = if config.frame_time_tags == 2 {
        if en { REFINE_THUMB_EN } else { REFINE_THUMB_ZH }
    } else {
        ""
    };
    let cand_sec = term_recall.build_candidates_section(&candidates);
    let refine_prompt = format!("{}\n\n{}{}{}", cand_sec, instruction, thumb_line, tail,);
    // Python 对位 debug 模式：二轮修订上下文（沿用首轮输入 + 首轮回复 + 候选段）
    if config.debug_log {
        let n_img = messages
            .last()
            .and_then(|m| m.get("content"))
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter(|b| b.get("type").and_then(Value::as_str) == Some("image_url"))
                    .count()
            })
            .unwrap_or(0);
        let instr_len =
            instruction.chars().count() + thumb_line.chars().count() + tail.chars().count();
        info!(
            "[debug] LLM 二轮修订 ━━ {}\n[沿用首轮输入：{} 图片 + 预设]\n[assistant 首轮回复 {} 字]:\n{}\n{}\n[修订指令 {} 字]",
            Path::new(video_path)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default(),
            n_img,
            result.raw.chars().count(),
            result.raw,
            cand_sec,
            instr_len
        );
    }
    let mut msgs = messages.to_vec();
    msgs.push(json!({"role": "assistant", "content": result.raw}));
    msgs.push(json!({"role": "user", "content": refine_prompt}));
    let mut refined: Option<AnalyzeResult> = None;
    for _attempt2 in 0..2 {
        if cancel.is_cancelled() {
            return AnalyzeResult::new("", "", Vec::new(), 0, "已取消", ErrorKind::Cancel);
        }
        match call_and_parse(&client, model, &msgs, config, cancel, slot_id) {
            Ok(r) => {
                refined = Some(r);
                break;
            }
            // 格式错误：立即重试一次
            Err(AiError::Format(_)) | Err(AiError::TitleEmpty) => continue,
            Err(e) => {
                warn!(
                    "二轮修订失败，沿用首轮结果 ({}): {e}",
                    std::path::Path::new(video_path)
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| video_path.to_string())
                );
                let mut r = result;
                r.recalled = candidates.len() as i64;
                r.recalled_keywords = keywords;
                return r;
            }
        }
    }
    if refined
        .as_ref()
        .is_some_and(|r| r.error_kind == ErrorKind::Cancel)
    {
        return refined.expect("is_some_and 已判定存在");
    }
    let Some(refined) = refined.filter(|r| !r.title.is_empty()) else {
        // 两轮均格式失败 / 修订结果无 title：沿用首轮
        let mut r = result;
        r.recalled = candidates.len() as i64;
        r.recalled_keywords = keywords;
        return r;
    };

    // Python 对位 thumb_time 真值链：refined.thumb_time or result.thumb_time
    let thumb_time = if refined.thumb_time.is_empty() {
        result.thumb_time
    } else {
        refined.thumb_time
    };
    AnalyzeResult {
        title: refined.title,
        plot: refined.plot,
        tags: refined.tags,
        retries: result.retries,
        err_msg: String::new(),
        error_kind: ErrorKind::Success,
        thumb_time,
        raw: refined.raw,
        recalled: candidates.len() as i64,
        recalled_keywords: keywords,
    }
}

// ═══ 主入口 ═════════════════════════════════════════════════════

/// 调用 AI 分析关键帧；注入 tagger 命中与字面召回，enhanced 追加第二轮向量修订。
#[allow(clippy::too_many_arguments)]
pub fn analyze_frames(
    client: Arc<dyn ChatTransport>,
    model: &str,
    frames: &[Frame],
    config: &Config,
    cancel: &dyn CancelFlag,
    video_path: &str,
    duration: f64,
    container_title: &str,
    extra_meta: &str,
    tagger_hits: &[TagItem],
    tagger_general_hits: &[TagItem],
    slot_id: Option<i64>,
    term_recall: Option<&TermRecall>,
) -> AnalyzeResult {
    if frames.is_empty() {
        warn!("无有效帧可发送");
        return AnalyzeResult::new("", "", Vec::new(), 0, "无有效帧", ErrorKind::Other);
    }

    let recall_section;
    let lit_keywords: Vec<String>;
    match term_recall {
        Some(tr) => {
            let mut parts = BTreeMap::new();
            let stem = path_stem(Path::new(video_path));
            let mut segs: Vec<&str> = Vec::new();
            if !stem.is_empty() {
                segs.push(&stem);
            }
            if !container_title.is_empty() {
                segs.push(container_title);
            }
            parts.insert("filename".to_string(), segs.join(" "));
            let (section, kws) = tr.merged_injection(&parts, tagger_hits, tagger_general_hits);
            recall_section = section;
            lit_keywords = kws;
        }
        None => {
            recall_section = String::new();
            lit_keywords = Vec::new();
        }
    }
    let messages = build_messages(
        frames,
        config,
        video_path,
        duration,
        container_title,
        extra_meta,
        &recall_section,
    );
    let max_attempts = config.retry_times + 1;
    let mut last_error = "未知错误".to_string();
    let mut last_error_kind = ErrorKind::Other;

    let mut result: Option<AnalyzeResult> = None;
    // Python for 循环变量对位：break 时 = 当前 attempt；自然耗尽 = max_attempts-1
    let mut loop_attempt: i64 = 0;
    for attempt in 0..max_attempts {
        loop_attempt = attempt;
        if cancel.is_cancelled() {
            return AnalyzeResult::new("", "", Vec::new(), attempt, "已取消", ErrorKind::Cancel);
        }
        match call_and_parse(&client, model, &messages, config, cancel, slot_id) {
            Ok(r) => {
                result = Some(r);
                break;
            }
            // 格式错误 / title 空：立即重试，不退避
            Err(e @ (AiError::Format(_) | AiError::TitleEmpty)) => {
                last_error = e.to_string();
                last_error_kind = ErrorKind::Format;
                warn!("{e} ({}/{max_attempts})，立即重试...", attempt + 1);
            }
            Err(e) => {
                if let Some(r) = handle_retryable_error(&e, attempt, max_attempts, cancel) {
                    return r;
                }
                last_error = e.to_string();
                last_error_kind = e.kind();
            }
        }
    }

    let Some(result) = result else {
        return AnalyzeResult::new(
            "",
            "",
            Vec::new(),
            config.retry_times,
            &last_error,
            last_error_kind,
        );
    };
    let mut result = result;
    // Python 对位 `if term_recall is not None and has_dense and result.title and not stop_event.is_set()`
    if let Some(tr) = term_recall
        && tr.has_dense()
        && !result.title.is_empty()
        && !cancel.is_cancelled()
    {
        result = refine_round(
            Arc::clone(&client),
            model,
            &messages,
            result,
            config,
            cancel,
            video_path,
            container_title,
            extra_meta,
            slot_id,
            tr,
            &lit_keywords,
        );
    }
    // 首轮字面注入不计入 recalled（完成日志不追加召回后缀）
    result.retries = loop_attempt;
    result
}

// ═══ 管线辅助（Python batch_rename/pipeline.py 模块级函数） ═════

/// AI 超时后的额外宽限（网络延迟/进程清理）。Python 对位 `_TIMEOUT_GRACE_SEC`。
const TIMEOUT_GRACE_SEC: f64 = 10.0;

/// 单视频 AI 处理的最坏耗时估算。Python 对位 `_max_ai_seconds_per_video`。
pub fn max_ai_seconds_per_video(config: &Config) -> f64 {
    (config.ai_timeout as f64 + TIMEOUT_GRACE_SEC) * (config.retry_times + 1) as f64
}

/// 管线背压/join 超时用的单视频最坏耗时；增强档两轮按翻倍估算。Python 对位 `_ai_seconds_per_video`。
pub fn ai_seconds_per_video(config: &Config, two_round: bool) -> f64 {
    let secs = max_ai_seconds_per_video(config);
    if two_round { secs * 2.0 } else { secs }
}

/// worker i → 槽位 i % slots；slots <= 0（远程 API）返回全 None。Python 对位 `_worker_slot_ids`。
pub fn worker_slot_ids(n_workers: i64, slots: i64) -> Vec<Option<i64>> {
    if slots <= 0 {
        return vec![None; n_workers.max(0) as usize];
    }
    (0..n_workers).map(|i| Some(i % slots)).collect()
}

// ═══ 测试：Python tests/test_ai_parse.py + tests/test_rag_two_round.py 直译 ═══

#[cfg(test)]
mod tests {
    use super::*;
    use crate::similarity::AtomicCancel;
    use crate::term_recall::{DenseError, DenseMatch, DenseProvider, TagItem};
    use serde_json::json;
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;

    fn assert_json(got: Option<Map<String, Value>>, expected: Value) {
        assert_eq!(got.map(Value::Object), Some(expected));
    }

    #[test]
    fn extract_and_parse_ai_response() {
        assert_json(extract_first_json("prefix {\"title\": \"x\", \"tags\": []} suffix"), json!({"title": "x", "tags": []}));
        assert_json(extract_first_json("{\"foo\":1} {\"title\":\"x\"}"), json!({"title": "x"}));
        assert_json(extract_first_json("{\"title\":\"x\",\"inner\":{\"a\":1}}"), json!({"title": "x", "inner": {"a": 1}}));
        assert_json(extract_first_json("broken { text {\"title\": \"x\"}"), json!({"title": "x"}));
        assert_json(extract_first_json("{\"title\": \"a,}\", \"tags\": [\"b\",],}"), json!({"title": "a,}", "tags": ["b"]}));
        assert_json(extract_first_json("{\"Title\": \"x\", \"plot\": \"a\nb\"}"), json!({"Title": "x", "plot": "a\nb"}));
        assert!(extract_first_json("no json here").is_none());
        assert!(extract_first_json("stray { only").is_none());

        for raw in [
            "{\"title\":\"x\"}",
            "\u{feff}{\"title\":\"x\"}",
            "```json\n{\"title\":\"x\"}\n```",
            "[{\"title\":\"x\"}]",
            "here {\"title\":\"x\"} done",
        ] {
            assert_eq!(Value::Object(parse_ai_response(raw).unwrap()), json!({"title": "x"}));
        }
        assert!(matches!(parse_ai_response("not json"), Err(AiError::Format(_))));
        assert!(matches!(parse_ai_response("{\"foo\":1} only"), Err(AiError::Format(_))));
    }

    #[test]
    fn clean_tags_cases() {
        assert_eq!(clean_tags(Some(&json!(["a", "b", "a"]))), ["a", "b"]);
        assert_eq!(clean_tags(Some(&json!(["Cat", "cat", "CAT"]))), ["Cat"]);
        assert_eq!(clean_tags(Some(&json!(["  x  ", "", null, "y"]))), ["x", "y"]);
        assert!(clean_tags(Some(&json!(42))).is_empty() && clean_tags(None).is_empty());
        assert_eq!(clean_tags(Some(&json!("a, b、c，d"))), ["a", "b", "c", "d"]);
        assert_eq!(clean_tags(Some(&json!("solo"))), ["solo"]);
    }

    fn resp(content: String) -> Value {
        json!({
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 5000, "completion_tokens": 300},
        })
    }

    struct FakeClient {
        script: Mutex<VecDeque<Result<String, AiError>>>,
        calls: Mutex<Vec<Value>>,
    }

    impl FakeClient {
        fn new(script: Vec<Result<String, AiError>>) -> Self {
            Self {
                script: Mutex::new(script.into()),
                calls: Mutex::new(Vec::new()),
            }
        }
        fn calls(&self) -> Vec<Value> {
            self.calls.lock().unwrap().clone()
        }
    }

    impl ChatTransport for FakeClient {
        fn chat_completions(&self, body: Value, _timeout: u64) -> Result<Value, AiError> {
            self.calls.lock().unwrap().push(body);
            match self.script.lock().unwrap().pop_front() {
                None => Err(AiError::Other("脚本耗尽".into())),
                Some(Ok(content)) => Ok(resp(content)),
                Some(Err(e)) => Err(e),
            }
        }
    }

    fn ok(content: String) -> Result<String, AiError> {
        Ok(content)
    }

    fn dumps(v: Value) -> String {
        serde_json::to_string(&v).unwrap()
    }

    fn r1() -> String {
        dumps(json!({"plot": "她穿着泳装在海边漫步", "tags": ["沙滩"], "title": "海边-沙滩", "thumb_time": "00:01:02"}))
    }
    fn r2() -> String {
        dumps(json!({"plot": "她穿着泳装在海边漫步", "tags": ["沙滩", "海边", "泳装"], "title": "海边-沙滩"}))
    }
    fn r1_city() -> String {
        dumps(json!({"plot": "城市霓虹夜景", "tags": ["夜景"], "title": "城市-夜景"}))
    }
    fn items() -> Value {
        json!([
            {"keyword": "海边", "description": "海边的场景"},
            {"keyword": "泳装", "description": "游泳服装"},
            {"keyword": "制服", "description": "制服"},
        ])
    }
    fn on() -> TermRecall {
        TermRecall::from_json(&items(), 40, None, None, 20, "on")
    }
    fn enh(dense: Option<Box<dyn DenseProvider + Send>>) -> TermRecall {
        TermRecall::from_json(&items(), 40, dense, None, 20, "enhanced")
    }

    struct FakeDense {
        hits: Vec<(String, f64)>,
        kw2idx: BTreeMap<String, usize>,
        last_parts: Arc<Mutex<Option<BTreeMap<String, String>>>>,
    }

    impl FakeDense {
        fn new(hits: Vec<(&str, f64)>) -> Self {
            Self {
                hits: hits.into_iter().map(|(kw, sc)| (kw.to_string(), sc)).collect(),
                kw2idx: BTreeMap::new(),
                last_parts: Arc::new(Mutex::new(None)),
            }
        }
    }

    impl DenseProvider for FakeDense {
        fn build_index(&mut self, items_: &[TagItem]) -> Result<(), DenseError> {
            self.kw2idx = items_.iter().enumerate().map(|(i, it)| (it.keyword.clone(), i)).collect();
            Ok(())
        }
        fn search(&mut self, parts: &BTreeMap<String, String>, _top_k: usize) -> Result<Vec<DenseMatch>, DenseError> {
            *self.last_parts.lock().unwrap() = Some(parts.clone());
            Ok(self.hits.iter().filter_map(|(kw, sc)| {
                self.kw2idx.get(kw).map(|&idx| DenseMatch { idx: idx as i64, score: *sc })
            }).collect())
        }
    }

    fn cfg() -> Config {
        Config { ai_timeout: 5, retry_times: 1, ..Config::default() }
    }
    fn frames() -> Vec<Frame> {
        vec![Frame { ts: 0.0, b64: "fakeb64".into(), point_index: -1 }]
    }
    fn cancel() -> AtomicCancel {
        AtomicCancel::new()
    }
    fn call(client: Arc<dyn ChatTransport>, video: &str, slot_id: Option<i64>, tr: Option<&TermRecall>) -> AnalyzeResult {
        analyze_frames(client, "m", &frames(), &cfg(), &cancel(), video, 60.0, "", "", &[], &[], slot_id, tr)
    }

    #[test]
    fn two_round_prefix_slot_and_result_adoption() {
        let dense = FakeDense::new(vec![("海边", 0.8), ("泳装", 0.7)]);
        let last_parts = Arc::clone(&dense.last_parts);
        let fc = Arc::new(FakeClient::new(vec![ok(r1()), ok(r2())]));
        let tr = enh(Some(Box::new(dense)));
        let result = call(fc.clone(), "C:/视频/【海边】测试.mp4", Some(2), Some(&tr));
        let calls = fc.calls();
        assert_eq!(calls.len(), 2);
        assert_eq!((&calls[0]["id_slot"], &calls[1]["id_slot"]), (&json!(2), &json!(2)));

        let r1_text = calls[0]["messages"].to_string();
        assert!(r1_text.contains("【词条参考】") && r1_text.contains("- 海边：海边的场景") && !r1_text.contains("泳装"));

        let msgs1 = calls[0]["messages"].as_array().unwrap();
        let msgs2 = calls[1]["messages"].as_array().unwrap();
        assert_eq!(msgs2.len(), msgs1.len() + 2);
        assert_eq!(&msgs2[..msgs1.len()], &msgs1[..]);
        assert_eq!(msgs2[msgs1.len()]["role"], json!("assistant"));
        assert_eq!(msgs2[msgs1.len()]["content"].as_str().unwrap(), r1());
        let refine = msgs2[msgs1.len() + 1]["content"].as_str().unwrap();
        assert!(refine.contains("召回候选") && !refine.contains("海边") && refine.contains("泳装"));

        assert_eq!((result.title.as_str(), result.thumb_time.as_str(), result.recalled), ("海边-沙滩", "00:01:02", 1));
        assert_eq!(result.tags, ["沙滩", "海边", "泳装"]);

        let last = last_parts.lock().unwrap().clone().unwrap();
        assert_eq!(last.len(), 4);
        assert!(last.get("filename").unwrap().contains("海边"));
    }

    #[test]
    fn single_round_when_no_recall_or_no_candidates() {
        let fc = Arc::new(FakeClient::new(vec![ok(r1())]));
        let r = call(fc.clone(), "C:/a.mp4", None, None);
        assert!(fc.calls()[0].get("id_slot").is_none());
        assert_eq!(r.recalled, -1);

        let fc2 = Arc::new(FakeClient::new(vec![ok(r1_city())]));
        let tr = enh(Some(Box::new(FakeDense::new(vec![]))));
        let r2 = call(fc2.clone(), "C:/城市夜景.mp4", Some(0), Some(&tr));
        assert_eq!((fc2.calls().len(), r2.recalled), (1, 0));
    }

    #[test]
    fn two_round_fallbacks_and_enhanced_degrade() {
        // 第 2 轮抛错或格式错误 → 沿用首轮
        for script in [
            vec![ok(r1()), Err(AiError::Other("boom".into()))],
            vec![ok(r1()), ok(dumps(json!({"plot": "无 title"}))), ok(dumps(json!({"plot": "无 title"})))],
        ] {
            let fc = Arc::new(FakeClient::new(script));
            let tr = enh(Some(Box::new(FakeDense::new(vec![("海边", 0.8), ("泳装", 0.7)]))));
            let r = call(fc, "C:/【海边】测试.mp4", None, Some(&tr));
            assert_eq!((r.tags.as_slice(), r.err_msg.as_str(), r.recalled), (&["沙滩".to_string()][..], "", 1));
        }

        // 无向量模型时 enhanced 降级等同 on
        let fc = Arc::new(FakeClient::new(vec![ok(r1())]));
        let r = call(fc.clone(), "C:/【海边】测试.mp4", None, Some(&enh(None)));
        assert_eq!((fc.calls().len(), r.recalled), (1, -1));
        assert!(fc.calls()[0]["messages"].to_string().contains("【词条参考】"));
    }

    fn text_parts(call: &Value) -> Vec<String> {
        call["messages"].as_array().unwrap().last().unwrap()["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|p| p["text"].as_str().map(str::to_string))
            .collect()
    }

    #[test]
    fn single_round_injection_layout_and_frame_stamps() {
        let tr = on();
        let fc = Arc::new(FakeClient::new(vec![ok(r1())]));
        let mut m = BTreeMap::new();
        m.insert("filename".to_string(), "海边".to_string());
        let (expected, kws) = tr.merged_injection(&m, &[], &[]);
        assert_eq!(kws, vec!["海边"]);

        analyze_frames(fc.clone(), "m", &frames(), &Config { frame_time_tags: 0, ..cfg() }, &cancel(), "C:/海边.mp4", 60.0, "", "", &[], &[], None, Some(&tr));
        let texts = text_parts(&fc.calls()[0]);
        assert_eq!(texts.len(), 2);
        assert!(texts.last().unwrap().ends_with(&format!("\n\n{expected}")));

        let fc2 = Arc::new(FakeClient::new(vec![ok(r1())]));
        let frs = frames();
        analyze_frames(fc2.clone(), "m", &frs, &Config { frame_time_tags: 2, ..cfg() }, &cancel(), "C:/海边.mp4", 60.0, "", "", &[], &[], None, Some(&tr));
        let call0 = &fc2.calls()[0];
        let parts = call0["messages"].as_array().unwrap().last().unwrap()["content"].as_array().unwrap();
        assert_eq!(text_parts(call0).len(), frs.len() + 2);
        assert_eq!(parts[0], json!({"type": "text", "text": "\n00:00:00:"}));
        assert_eq!(parts[1]["type"], json!("image_url"));
    }

    #[test]
    fn tagger_hits_and_extra_meta_isolation() {
        // off 档仅注入 tagger_hits，不做字面召回
        let fc = Arc::new(FakeClient::new(vec![ok(r1_city())]));
        let tr_off = TermRecall::from_json(&items(), 40, None, None, 20, "off");
        let hits = vec![TagItem { keyword: "灵梦".into(), description: "红白".into(), related: "hakurei_reimu".into(), group: "Hammy-tagger".into() }];
        let r = analyze_frames(fc.clone(), "m", &frames(), &cfg(), &cancel(), "C:/城市夜景.mp4", 60.0, "", "", &hits, &[], None, Some(&tr_off));
        let t = fc.calls()[0]["messages"].to_string();
        assert!(t.contains("- 灵梦：红白") && !t.contains("海边") && r.recalled == -1);

        // extra_meta 不参与首轮字面查询；tagger_general_hits 参与注入
        let fc2 = Arc::new(FakeClient::new(vec![ok(r1_city())]));
        analyze_frames(fc2.clone(), "m", &frames(), &cfg(), &cancel(), "C:/城市夜景.mp4", 60.0, "", "[辅助]\n- 海边", &[], &[], None, Some(&on()));
        assert!(!fc2.calls()[0]["messages"].to_string().contains("【词条参考】"));

        let fc3 = Arc::new(FakeClient::new(vec![ok(r1_city())]));
        let gen_hits = vec![TagItem { keyword: "泳装".into(), description: "游泳服装".into(), related: "swimsuit".into(), group: "Hammy-tagger-G".into() }];
        analyze_frames(fc3.clone(), "m", &frames(), &cfg(), &cancel(), "C:/城市夜景.mp4", 60.0, "", "", &[], &gen_hits, None, Some(&on()));
        assert!(fc3.calls()[0]["messages"].to_string().contains("- 泳装：游泳服装"));
    }

    #[test]
    fn backoff_fmt_hms_and_loose_json() {
        let with_ra = |ra: f64| AiError::RateLimit { message: "x".into(), retry_after: Some(ra) };
        assert_eq!(backoff_secs(&with_ra(5.0), 0), 5.0);
        assert_eq!(backoff_secs(&with_ra(120.0), 3), 30.0);
        assert!((2.0..=3.0).contains(&backoff_secs(&with_ra(0.0), 0)));
        assert!((30.0..=31.0).contains(&backoff_secs(&AiError::Connection("x".into()), 20)));

        assert_eq!(fmt_hms(0.0), "00:00:00");
        assert_eq!(fmt_hms(62.5), "00:01:03");
        assert_eq!(fmt_hms(-3.0), "00:00:00");
        assert_eq!(fmt_hms(360000.0), "100:00:00");

        assert!(parse_loose_json("{\"a\": \"x\ny\"}").is_some());
        assert!(parse_loose_json("{\"a\": 1,}").is_none());
        assert_eq!(parse_loose_json("{\"a\": NaN}").unwrap()["a"], Value::Null);
        assert_eq!(parse_loose_json("{\"a\": \"\\ud800\"}").unwrap()["a"], "\u{fffd}");
        assert_eq!(parse_loose_json("{\"a\": \"\\ud83d\\ude00\"}").unwrap()["a"], "😀");
    }

    struct BlockingTransport {
        started: Arc<AtomicBool>,
        release: Mutex<std::sync::mpsc::Receiver<()>>,
    }

    impl ChatTransport for BlockingTransport {
        fn chat_completions(&self, _body: serde_json::Value, _timeout_secs: u64) -> Result<serde_json::Value, AiError> {
            self.started.store(true, std::sync::atomic::Ordering::SeqCst);
            let _ = self.release.lock().unwrap_or_else(|e| e.into_inner()).recv_timeout(std::time::Duration::from_secs(5));
            Err(AiError::Connection("released".into()))
        }
    }

    #[test]
    fn cancel_during_request() {
        use std::sync::atomic::Ordering;
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let transport = Arc::new(BlockingTransport {
            started: Arc::new(AtomicBool::new(false)),
            release: Mutex::new(release_rx),
        });
        let config = Config { ai_timeout: 60, retry_times: 0, ..Config::default() };
        let stop = Arc::new(crate::similarity::AtomicCancel::new());
        let stop2 = stop.clone();
        let transport2 = transport.clone();
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            let frames = vec![Frame { ts: 0.0, b64: String::new(), point_index: -1 }];
            let r = analyze_frames(transport2, "m", &frames, &config, stop2.as_ref(), "v.mp4", 10.0, "", "", &[], &[], None, None);
            let _ = result_tx.send(r);
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while !transport.started.load(Ordering::SeqCst) {
            assert!(std::time::Instant::now() < deadline, "transport 未启动");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        stop.cancel();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while !handle.is_finished() {
            assert!(std::time::Instant::now() < deadline, "取消后 analyze_frames 未即时返回");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        release_tx.send(()).ok();
        let r = result_rx.recv().unwrap();
        assert_eq!((r.error_kind, r.err_msg.as_str(), r.retries), (ErrorKind::Cancel, "已取消", 0));
    }
}
