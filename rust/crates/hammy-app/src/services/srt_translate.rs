//! srt_translate — SRT 字幕翻译（Python `gui_app/srt_translate.py` 全量对位；AI 调用走 hammy_engine::ai）。

use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use fancy_regex::Regex;
use hammy_engine::ai::{AiClient, AiError, ChatTransport};
use hammy_engine::similarity::CancelFlag;
use hammy_engine::utils::py_decimal;
use serde_json::{json, Map, Value};

// ═══ 常量（Python 模块级常量逐项对照，数值与文本不得漂移） ═══════

/// 初始每批段落数。Python 对位 `_BATCH_SIZE = 64`。
pub const BATCH_SIZE: usize = 64;

/// 这些批次大小有 1 次重试机会，其余失败直接拆分；Python 对位 `_RETRY_SIZES = {16, 8}`。
const RETRY_SIZES: [usize; 2] = [16, 8];

/// 单次请求超时（秒）；翻译任务专用，不读取设置页 ai_timeout 等配置。Python 对位 `_REQUEST_TIMEOUT = 60`。
pub const REQUEST_TIMEOUT: u64 = 60;

/// 系统提示词（中/英）。Python 对位 `_SYSTEM_PROMPT`。
pub const SYSTEM_PROMPT_ZH: &str = "你是专业字幕翻译专家，将带编号的语音转写文本逐行译为自然口语化的简体中文（严禁繁体字）。\n要求：\n1. 忠实原貌，允许直白或粗俗表达，不删减不回避；\n2. 结合语境修正明显转写错词，译文简短适合屏幕显示；\n3. 专名与称呼结合上文保持前后一致；\n4. 严禁合并、拆分、调换或跳过任何行（含极短句与语气词）。\n输出格式：\n1. 行数与编号 1~n 必须与输入完全一致；\n2. 全部结果包裹在 <textarea>...</textarea> 内；\n3. 每行仅输出“编号. 译文”，不要原文、注释或多余文字。";
pub const SYSTEM_PROMPT_EN: &str = "You are a subtitle translator. Translate the numbered ASR lines line by line into natural, concise Simplified Chinese (Traditional Chinese is forbidden).\nRules:\n1. Stay faithful—preserve blunt or explicit phrasing without censoring or omitting;\n2. Fix obvious ASR errors via context; keep lines short for on-screen reading;\n3. Keep proper nouns and terms consistent with prior context;\n4. Never merge, split, reorder, or skip any line (including short fragments or interjections).\nOutput format:\n1. Match the exact input line count and numbering (1 to n);\n2. Wrap all output inside <textarea>...</textarea>;\n3. Output strictly \"Number. Translation\" per line, with no source text or commentary.";

/// Python 对位 `_CONTEXT_HEADER` / `_TRANSLATE_HEADER`。
const CONTEXT_HEADER_ZH: &str = "### 上文参考（仅作语境与译名参考，勿翻译或输出）：";
const CONTEXT_HEADER_EN: &str = "### Prior Context (reference only; do NOT translate or output):";
const TRANSLATE_HEADER_ZH: &str =
    "### 请逐行翻译（共 {n} 行，编号 1~{n}，结果用 <textarea> 包裹）：";
const TRANSLATE_HEADER_EN: &str =
    "### Translate line by line ({n} lines, numbered 1~{n}; wrap in <textarea>, output Simplified Chinese):";

/// Python 对位 `_norm_language`。
fn norm_language(value: &str) -> &'static str {
    if value.trim().to_lowercase() == "en" {
        "en"
    } else {
        "zh"
    }
}

/// Python 对位 `_TEMPERATURE = 0.2`（翻译用低温：输出更稳定、措辞更一致）。
pub const TEMPERATURE: f64 = 0.2;

// ═══ 错误类型 ═══════════════════════════════════════════════════

/// translate_srt_file 的错误（Python 对位：Cancelled ← TranslationCancelled、Invalid ← ValueError、Io ← OSError、Thread ← 工作线程 panic）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SrtTranslateError {
    /// 翻译被用户取消（stop_event 置位）。Python 对位 `TranslationCancelled`。
    Cancelled,
    /// `ValueError` 对位（消息原文透传）。
    Invalid(String),
    /// `OSError` 对位（读/写文件失败）。
    Io(String),
    /// 工作线程 panic（防御路径）。
    Thread(String),
}

impl fmt::Display for SrtTranslateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // Python `TranslationCancelled()` 无消息体
            SrtTranslateError::Cancelled => write!(f, "翻译已取消"),
            SrtTranslateError::Invalid(s)
            | SrtTranslateError::Io(s)
            | SrtTranslateError::Thread(s) => {
                write!(f, "{s}")
            }
        }
    }
}

impl std::error::Error for SrtTranslateError {}

// ═══ 段落结构与 Python 值语义辅助 ═══════════════════════════════

/// SRT 段落。Python 对位 `{'idx': int, 'time': str, 'text': str}`。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    /// 原始编号（仅日志显示用；重建 SRT 时按位置重新从 1 编号）
    pub idx: i64,
    /// 时间轴行（如 `00:00:01,000 --> 00:00:02,000`）
    pub time: String,
    /// 文本行（多行以 `\n` 连接）
    pub text: String,
}

/// 共享段落（各 chunk 线程就地改写 text；Python dict 共享引用的对位）。
type SharedSeg = Arc<Mutex<Segment>>;

/// Python 对位 `str.strip()`：剥除首尾 Python 空白（含 U+001C..=U+001F，
/// Rust 的 `char::is_whitespace` 不覆盖这四个）。
fn py_trim(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// Python 对位 `str.splitlines()`（Python 换行集切分；结尾换行不产生尾随空行）。
pub(crate) fn py_splitlines(s: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cur = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\n' => lines.push(std::mem::take(&mut cur)),
            '\r' => {
                lines.push(std::mem::take(&mut cur));
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
            }
            // \v \f \x1c \x1d \x1e \x85(NEL) \u2028 \u2029
            '\u{b}' | '\u{c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}'
            | '\u{2029}' => lines.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    // Python：结尾剩余段非空才输出（"a\n" → ["a"]；"a\n\n" → ["a", ""]）
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

/// Python 对位 `str.isdigit()`（Nd 数字并集；'²' 等上标 Python isdigit 为真但 int() 崩溃，
/// 此处按非数字跳过）。
fn py_isdigit(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| py_decimal(c).is_some())
}

/// Nd 数字串 → i64（Python `int()` 对位；空串/非 Nd/溢出 → None）。
fn py_nd_parse_i64(s: &str) -> Option<i64> {
    if s.is_empty() {
        return None;
    }
    let mut v: i64 = 0;
    for c in s.chars() {
        let d = py_decimal(c)? as i64;
        v = v.checked_mul(10)?.checked_add(d)?;
    }
    Some(v)
}

// ═══ 解析与重建 ═════════════════════════════════════════════════

/// 解析 SRT 内容为段落列表；Python 对位 `_parse_srt`（块分隔 `re.split(r'\n\s*\n')`，行数<3/首行非数字/次行无 --> 跳过）。
pub fn parse_srt(srt_content: &str) -> Vec<Segment> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"\n\s*\n").expect("静态正则必然合法"));
    let mut segments = Vec::new();
    for block in re.split(py_trim(srt_content)) {
        let Ok(block) = block else { continue };
        let lines = py_splitlines(py_trim(block));
        if lines.len() < 3 {
            continue;
        }
        let idx_line = py_trim(&lines[0]);
        let time_line = py_trim(&lines[1]);
        let text_lines = &lines[2..];
        if !py_isdigit(idx_line) || !time_line.contains("-->") {
            continue;
        }
        // Python int 无界；i64 溢出属病态输入，饱和处理（idx 仅日志显示用）
        let idx = py_nd_parse_i64(idx_line).unwrap_or(i64::MAX);
        segments.push(Segment {
            idx,
            time: time_line.to_string(),
            text: text_lines.join("\n"),
        });
    }
    segments
}

/// 从段落列表重建 SRT 内容；Python 对位 `_build_srt`（编号从 1 重排，整体以单个 \n 结尾）。
pub fn build_srt(segments: &[Segment]) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(segments.len() * 4);
    for (i, seg) in segments.iter().enumerate() {
        parts.push((i + 1).to_string());
        parts.push(seg.time.clone());
        parts.push(seg.text.clone());
        parts.push(String::new());
    }
    parts.join("\n")
}

// ═══ OpenAI 兼容调用（与项目其他 AI 调用统一走 hammy_engine::ai） ═══

/// 客户端缓存类型：`(api_key, base_url)` → client（Python `_client_cache`）。
type ClientCache = Mutex<HashMap<(String, String), Arc<AiClient>>>;

/// 客户端缓存：`(api_key, base_url)` → client；Python 对位 `_client_cache` + `_client_cache_lock`。
fn client_cache() -> &'static ClientCache {
    static CACHE: OnceLock<ClientCache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// 获取（并缓存）AI client；Python 对位 `_get_client`（缓存键用原始 api_key，构造时空串替换为 "not-needed"）。
fn get_client(api_key: &str, base_url: &str) -> Result<Arc<AiClient>, SrtTranslateError> {
    let key = (api_key.to_string(), base_url.to_string());
    let mut cache = client_cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = cache.get(&key) {
        return Ok(Arc::clone(c));
    }
    let effective_key = if api_key.is_empty() {
        "not-needed"
    } else {
        api_key
    };
    let client = AiClient::new(base_url, effective_key)
        .map_err(|e| SrtTranslateError::Invalid(format!("创建 AI 客户端失败: {e}")))?;
    let client = Arc::new(client);
    cache.insert(key, Arc::clone(&client));
    Ok(client)
}

/// 单次调用上下文（client + model；测试注入 [`ChatTransport`] mock 的载体）。
struct CallCtx {
    client: Arc<dyn ChatTransport>,
    model: String,
}

/// 调用 OpenAI 兼容 API（同步），参数用本模块专用常量；Python 对位 `_call_ai`。
fn call_ai(ctx: &CallCtx, prompt: &str, prompt_language: &str) -> Result<String, AiError> {
    let system_prompt = if norm_language(prompt_language) == "en" {
        SYSTEM_PROMPT_EN
    } else {
        SYSTEM_PROMPT_ZH
    };
    // 请求体按 Python kwargs 构造序插入（timeout 不进请求体）
    let mut body = Map::new();
    body.insert("model".into(), json!(ctx.model));
    body.insert(
        "messages".into(),
        json!([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]),
    );
    body.insert("temperature".into(), json!(TEMPERATURE));
    let resp = ctx
        .client
        .chat_completions(Value::Object(body), REQUEST_TIMEOUT)?;
    // Python 对位 `if not (resp.choices and resp.choices[0].message)` → ValueError("AI 返回空内容")
    let message = resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"));
    let message = match message {
        Some(m @ Value::Object(_)) => m,
        _ => return Err(AiError::Empty),
    };
    // Python 对位 `(content or "").strip()`（非 str 类型 Python 抛 AttributeError，Rust 归 Empty）
    let raw = match message.get("content") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => py_trim(s).to_string(),
        Some(_) => return Err(AiError::Empty),
    };
    Ok(raw)
}

/// 将调用异常转为 (人类可读描述, fatal)；Python 对位 `_describe_error`（文案逐字一致，认证/端点类 fatal）。
fn describe_error(e: &AiError) -> (String, bool) {
    match e {
        // Python：APITimeoutError 是 APIConnectionError 的子类，先判超时
        AiError::Timeout(_) => (format!("请求超时（{REQUEST_TIMEOUT}s）"), false),
        AiError::Connection(_) => (
            "无法连接 AI 服务，请检查 base_url 与网络".to_string(),
            false,
        ),
        // Python: RateLimitError 是 APIStatusError(429) 子类；Rust 构造边界已分流为独立变体
        AiError::RateLimit { .. } => ("限流 (429)".to_string(), false),
        // Python 对位 APIStatusError 分支 500 <= sc < 600
        AiError::Server { status, .. } => (format!("服务器错误 ({status})"), false),
        AiError::ApiStatus { status, .. } => match status {
            401 | 403 => (format!("认证失败 ({status})，请检查 api_key"), true),
            404 => (format!("端点不存在 ({status})，请检查 base_url"), true),
            // 429 在构造边界已分流为 RateLimit；防御兜底保持同一文案
            429 => ("限流 (429)".to_string(), false),
            500..=599 => (format!("服务器错误 ({status})"), false),
            _ => (format!("API 错误 ({status})"), true),
        },
        // Python: DependencyError 分支不存在（编译期依赖）；其余走 isinstance 链兜底
        _ => (e.to_string(), false),
    }
}

// ═══ 提示词构建 & 响应解析 ═══════════════════════════════════════

/// 构建翻译提示词；prev_ctx 为上一批结尾 (原文, 译文) 参考。Python 对位 `_build_prompt`。
fn build_prompt(
    batch: &[SharedSeg],
    prev_ctx: Option<&[(String, String)]>,
    prompt_language: &str,
) -> String {
    let en = norm_language(prompt_language) == "en";
    let mut parts: Vec<String> = Vec::new();
    if let Some(ctx) = prev_ctx {
        parts.push(
            if en {
                CONTEXT_HEADER_EN
            } else {
                CONTEXT_HEADER_ZH
            }
            .to_string(),
        );
        for (src, dst) in ctx {
            parts.push(format!("{src} → {dst}"));
        }
        parts.push(String::new());
    }
    let n = batch.len();
    let header = if en {
        TRANSLATE_HEADER_EN
    } else {
        TRANSLATE_HEADER_ZH
    };
    parts.push(header.replace("{n}", &n.to_string()));
    parts.push("<textarea>".to_string());
    for (j, seg) in batch.iter().enumerate() {
        let text = seg.lock().unwrap_or_else(|e| e.into_inner()).text.clone();
        parts.push(format!("{}. {}", j + 1, text));
    }
    parts.push("</textarea>".to_string());
    parts.join("\n")
}

/// 从 AI 响应中提取翻译结果；Python 对位 `_extract_translation`（取最后一个 <textarea>，同编号后者覆盖，全无编号按行序回退）。
pub fn extract_translation(raw_response: &str) -> HashMap<i64, String> {
    static RE_TEXTAREA: OnceLock<Regex> = OnceLock::new();
    static RE_LINE: OnceLock<Regex> = OnceLock::new();
    let re_textarea = RE_TEXTAREA.get_or_init(|| {
        // Python re.DOTALL → (?s)
        Regex::new(r"(?s)<textarea[^>]*>(.*?)</textarea>").expect("静态正则必然合法")
    });
    let re_line = RE_LINE.get_or_init(|| {
        // \u3001(、) \uff0e(．) 按码点转义；^$ 无 MULTILINE，逐行匹配语义同 Python
        Regex::new(r"^(\d+)[.\x{3001}\x{FF0E})]\s*(.+)$").expect("静态正则必然合法")
    });

    // Python 对位 `textarea_matches[-1].strip() if textarea_matches else raw_response`
    let mut last_textarea: Option<String> = None;
    for caps in re_textarea.captures_iter(raw_response).flatten() {
        if let Some(m) = caps.get(1) {
            last_textarea = Some(m.as_str().to_string());
        }
    }
    let content = match last_textarea {
        Some(t) => py_trim(&t).to_string(),
        None => raw_response.to_string(),
    };

    let mut trans_map: HashMap<i64, String> = HashMap::new();
    for line in py_splitlines(&content) {
        let line = py_trim(&line);
        if line.is_empty() {
            continue;
        }
        if let Ok(Some(caps)) = re_line.captures(line) {
            // Python `int(m.group(1))`（非 ASCII 数字解析失败跳过该行）
            if let Some(num) = py_nd_parse_i64(&caps[1]) {
                trans_map.insert(num, py_trim(&caps[2]).to_string());
            }
        }
    }

    // 回退：无编号时按行序生成（Python 先过滤空行再 enumerate——编号连续）
    if trans_map.is_empty() {
        let lines = py_splitlines(&content);
        let plain_lines: Vec<&str> = lines
            .iter()
            .map(|l| py_trim(l))
            .filter(|l| !l.is_empty())
            .collect();
        for (i, line) in plain_lines.iter().enumerate() {
            trans_map.insert(i as i64 + 1, line.to_string());
        }
    }
    trans_map
}

/// 将翻译映射应用到批次段落。Python 对位 `_apply_map`：按位置编号 j+1 查映射。
fn apply_map(batch: &[SharedSeg], trans_map: &HashMap<i64, String>) {
    for (j, seg) in batch.iter().enumerate() {
        if let Some(t) = trans_map.get(&((j + 1) as i64)) {
            seg.lock().unwrap_or_else(|e| e.into_inner()).text = t.clone();
        }
    }
}

// ═══ 核心翻译逻辑 ═══════════════════════════════════════════════

/// 翻译日志回调；Python 对位 `log_fn: Optional[Callable[[str], None]]`。
pub type LogFn<'a> = &'a (dyn Fn(&str) + Send + Sync);

/// 缺省日志（Python `make_logger("srt_translate")` 的 stderr 形态）。
fn default_log(msg: &str) {
    eprintln!("[srt_translate] {msg}");
}

/// Python 对位 `_check_stop`（置位后在下一批翻译前抛 TranslationCancelled）。
fn check_stop(stop_event: Option<&dyn CancelFlag>) -> Result<(), SrtTranslateError> {
    if stop_event.is_some_and(|s| s.is_cancelled()) {
        return Err(SrtTranslateError::Cancelled);
    }
    Ok(())
}

/// 翻译 SRT 文件为简体中文并保存（Python `translate_srt_file` 对位；失败批次保留原文，stop 置位返回 Cancelled）。
#[allow(clippy::too_many_arguments)]
pub fn translate_srt_file(
    src_path: &Path,
    dest_path: &Path,
    api_key: &str,
    base_url: &str,
    model: &str,
    workers: usize,
    log_fn: Option<LogFn<'_>>,
    stop_event: Option<&dyn CancelFlag>,
    prompt_language: &str,
) -> Result<(), SrtTranslateError> {
    let client = get_client(api_key, base_url)?;
    translate_srt_file_with(
        client,
        src_path,
        dest_path,
        model,
        workers,
        log_fn,
        stop_event,
        prompt_language,
    )
}

/// [`translate_srt_file`] 的传输注入版（单测 mock [`ChatTransport`] 入口）。
#[allow(clippy::too_many_arguments)]
pub fn translate_srt_file_with(
    client: Arc<dyn ChatTransport>,
    src_path: &Path,
    dest_path: &Path,
    model: &str,
    workers: usize,
    log_fn: Option<LogFn<'_>>,
    stop_event: Option<&dyn CancelFlag>,
    prompt_language: &str,
) -> Result<(), SrtTranslateError> {
    let log: LogFn<'_> = log_fn.unwrap_or(&(default_log as fn(&str)));
    check_stop(stop_event)?;
    let srt_content =
        std::fs::read_to_string(src_path).map_err(|e| SrtTranslateError::Io(e.to_string()))?;
    let segments = parse_srt(&srt_content);
    if segments.is_empty() {
        return Err(SrtTranslateError::Invalid("SRT 文件无有效段落".to_string()));
    }

    // 拆成 workers 份（每份内部再按 BATCH_SIZE 分批）；Python 对位 chunk_count = min(workers, max(1, ceil(n/64)))（workers=0 防御按 1）。
    let n = segments.len();
    let workers = workers.max(1);
    let chunk_count = workers.min(n.div_ceil(BATCH_SIZE)).max(1);
    let chunk_size = n.div_ceil(chunk_count);

    // Python 段落是共享 dict（chunks 持引用就地改写）；Rust 对位 Arc<Mutex>
    let shared: Vec<SharedSeg> = segments
        .into_iter()
        .map(|s| Arc::new(Mutex::new(s)))
        .collect();
    let ctx = CallCtx {
        client,
        model: model.to_string(),
    };

    let translate_result = if chunk_count <= 1 {
        translate_chunk(&shared, &ctx, log, stop_event, prompt_language)
    } else {
        // Python ThreadPoolExecutor(max_workers=chunk_count) 同构：join 全部取首个 Err（完成序差异不影响写回内容）
        std::thread::scope(|s| {
            let ctx_ref: &CallCtx = &ctx;
            let mut handles = Vec::new();
            for start in (0..n).step_by(chunk_size) {
                let chunk: Vec<SharedSeg> = shared[start..(start + chunk_size).min(n)].to_vec();
                handles.push(s.spawn(move || {
                    translate_chunk(&chunk, ctx_ref, log, stop_event, prompt_language)
                }));
            }
            let mut first_err: Option<SrtTranslateError> = None;
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err = Some(SrtTranslateError::Thread(
                                "翻译工作线程异常退出".to_string(),
                            ));
                        }
                    }
                }
            }
            match first_err {
                Some(e) => Err(e),
                None => Ok(()),
            }
        })
    };
    translate_result?;

    // Python 对位 result = _build_srt(segments)（写回顺序 = 段落位置，与完成序无关）
    let done: Vec<Segment> = shared
        .iter()
        .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()).clone())
        .collect();
    let result = build_srt(&done);
    // Python 对位 text-mode write（newline=None）：\n → CRLF（Windows）
    let result = result.replace('\n', "\r\n");
    std::fs::write(dest_path, result).map_err(|e| SrtTranslateError::Io(e.to_string()))?;
    Ok(())
}

/// 翻译一个分片内的所有批次（带校验、重试；每批前检查取消）；Python 对位内嵌 `_translate_chunk`。
fn translate_chunk(
    chunk: &[SharedSeg],
    ctx: &CallCtx,
    log: LogFn<'_>,
    stop_event: Option<&dyn CancelFlag>,
    prompt_language: &str,
) -> Result<(), SrtTranslateError> {
    let mut prev_ctx: Option<Vec<(String, String)>> = None;
    for i in (0..chunk.len()).step_by(BATCH_SIZE) {
        check_stop(stop_event)?;
        prev_ctx = translate_batch_with_retry(
            &chunk[i..(i + BATCH_SIZE).min(chunk.len())],
            ctx,
            log,
            prev_ctx,
            prompt_language,
        );
    }
    Ok(())
}

/// 翻译单个批次，带行数校验 + 分级重试/拆分；Python 对位 `_translate_batch_with_retry`
///（失败保留原文不向上抛）。成功返回本批末两行 (原文, 译文) 供下一批参考。
type BatchCtx = Vec<(String, String)>;

fn translate_batch_with_retry(
    batch: &[SharedSeg],
    ctx: &CallCtx,
    log: LogFn<'_>,
    prev_ctx: Option<BatchCtx>,
    prompt_language: &str,
) -> Option<BatchCtx> {
    let size = batch.len();
    if size == 0 {
        return None;
    }

    let has_retry = RETRY_SIZES.contains(&size);
    let max_attempts = if has_retry { 2 } else { 1 };

    for attempt in 0..max_attempts {
        let prompt = build_prompt(batch, prev_ctx.as_deref(), prompt_language);
        let outcome = call_ai(ctx, &prompt, prompt_language).map(|raw| extract_translation(&raw));
        match outcome {
            Ok(trans_map) => {
                if trans_map.len() == size {
                    // Python 对位：成功批返回末尾 2 条 (原文, 译文) 作下一批上下文
                    let start = size.saturating_sub(2);
                    let mut ctx_out: BatchCtx = Vec::with_capacity(size - start);
                    for (j, seg) in batch.iter().enumerate().skip(start) {
                        let src = seg.lock().unwrap_or_else(|e| e.into_inner()).text.clone();
                        let dst = trans_map
                            .get(&(j as i64 + 1))
                            .cloned()
                            .unwrap_or_else(|| src.clone());
                        ctx_out.push((collapse_spaces(&src), collapse_spaces(&dst)));
                    }
                    apply_map(batch, &trans_map);
                    return Some(ctx_out);
                }
                // 行数校验失败：Python 静默 continue（不记日志）
                if attempt + 1 < max_attempts {
                    continue;
                }
            }
            Err(e) => {
                let (desc, fatal) = describe_error(&e);
                log(&format!("  批次请求失败（{size}段）: {desc}"));
                if fatal {
                    // 认证/端点/配置类错误：重试与拆分均无意义，直接保留原文
                    let first = batch[0].lock().unwrap_or_else(|e| e.into_inner()).idx;
                    let last = batch[size - 1]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .idx;
                    log(&format!("  片段 {first}~{last} 因 {desc} 保留原文"));
                    return None;
                }
                if attempt + 1 < max_attempts {
                    continue;
                }
            }
        }
    }

    // 所有尝试失败：拆分或放弃（ctx2 or ctx1 对位）
    if size > 8 {
        let mid = size / 2;
        let ctx1 = translate_batch_with_retry(&batch[..mid], ctx, log, prev_ctx, prompt_language);
        let ctx2 =
            translate_batch_with_retry(&batch[mid..], ctx, log, ctx1.clone(), prompt_language);
        return ctx2.or(ctx1);
    }
    let first = batch[0].lock().unwrap_or_else(|e| e.into_inner()).idx;
    let last = batch[size - 1]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .idx;
    log(&format!(
        "  片段 {first}~{last} 翻译失败（重试耗尽），保留原文"
    ));
    None
}

/// Python 对位 `' '.join(s.split())`：按空白切分后单空格重组。
fn collapse_spaces(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

// ═══ 测试（Python 侧无独立测试文件，按真值源行为直译） ═══════════

#[cfg(test)]
mod tests {
    use super::*;
    use hammy_engine::similarity::AtomicCancel;
    use std::collections::VecDeque;
    use std::io::Write;

    // ── mock 传输（Python 对位 mock SDK client 的 _FakeClient） ──

    struct MockChatTransport {
        /// 脚本：逐次消费；耗尽后返回 Err(Other("脚本耗尽"))（非 fatal，对位 Python mock 抛普通异常）
        script: Mutex<VecDeque<Result<String, AiError>>>,
        calls: Mutex<Vec<(Value, u64)>>,
        /// 每次调用后的副作用钩子（取消中途测试用）
        on_call: Option<Box<dyn Fn(usize) + Send + Sync>>,
    }

    impl MockChatTransport {
        fn new(script: Vec<Result<String, AiError>>) -> Self {
            Self {
                script: Mutex::new(script.into()),
                calls: Mutex::new(Vec::new()),
                on_call: None,
            }
        }

        fn with_on_call(mut self, f: impl Fn(usize) + Send + Sync + 'static) -> Self {
            self.on_call = Some(Box::new(f));
            self
        }

        fn call_count(&self) -> usize {
            self.calls.lock().unwrap().len()
        }

        fn prompts(&self) -> Vec<String> {
            self.calls
                .lock()
                .unwrap()
                .iter()
                .map(|(body, _)| {
                    body["messages"][1]["content"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string()
                })
                .collect()
        }
    }

    impl ChatTransport for MockChatTransport {
        fn chat_completions(&self, body: Value, timeout: u64) -> Result<Value, AiError> {
            let n = {
                let mut calls = self.calls.lock().unwrap();
                calls.push((body, timeout));
                calls.len()
            };
            if let Some(f) = &self.on_call {
                f(n);
            }
            match self.script.lock().unwrap().pop_front() {
                None => Err(AiError::Other("脚本耗尽".to_string())),
                Some(Ok(content)) => Ok(json!({
                    "choices": [{"message": {"content": content}}],
                })),
                Some(Err(e)) => Err(e),
            }
        }
    }

    /// 把编号行脚本变成响应：`"<textarea>1. 甲\n2. 乙</textarea>"`。
    fn ta(lines: &[&str]) -> Result<String, AiError> {
        Ok(format!("<textarea>{}</textarea>", lines.join("\n")))
    }

    /// n 个测试段落（text = "t{i}"）。Python 对位 `[{'idx': i, 'time': ..., 'text': ...}]`。
    fn segs(n: usize) -> Vec<Segment> {
        (1..=n)
            .map(|i| Segment {
                idx: i as i64,
                time: format!("00:00:{:02},000 --> 00:00:{:02},500", i, i),
                text: format!("t{i}"),
            })
            .collect()
    }

    fn write_tmp(name: &str, content: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hammy_srt_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(content.as_bytes()).unwrap();
        p
    }

    /// 触盘测试一律持全局测试锁（test_util 纪律）。
    fn disk_lock() -> std::sync::MutexGuard<'static, ()> {
        crate::services::test_util::test_lock()
    }

    // ── _parse_srt ──

    #[test]
    fn parse_srt_golden() {
        let srt = "1\n00:00:01,000 --> 00:00:02,000\nHello\nworld\n\n2\n00:00:03,000 --> 00:00:04,000\nSecond\n";
        let segs = parse_srt(srt);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].idx, 1);
        assert_eq!(segs[0].time, "00:00:01,000 --> 00:00:02,000");
        assert_eq!(segs[0].text, "Hello\nworld");
        assert_eq!(segs[1].idx, 2);
        assert_eq!(segs[1].text, "Second");
    }

    #[test]
    fn parse_srt_crlf_and_blank_lines() {
        // CRLF + 时间轴后多个空行（\n \t \n 也算块分隔）
        let srt = "1\r\n00:00:01,000 --> 00:00:02,000\r\nLine A\r\n\r\n2\r\n00:00:03,000 --> 00:00:04,000\r\nLine B\r\n\r\n\r\n3\r\n00:00:05,000 --> 00:00:06,000\r\nLine C\r\n";
        let segs = parse_srt(srt);
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].text, "Line A");
        assert_eq!(segs[1].text, "Line B");
        assert_eq!(segs[2].text, "Line C");
    }

    #[test]
    fn parse_srt_skips_invalid_blocks() {
        // <3 行 / 首行非数字 / 次行无 -->：逐类跳过
        let srt = "only two lines\nhere\n\nnot-a-number\n00:00:01,000 --> 00:00:02,000\nx\n\n1\nno timeline here\nx\n\n2\n00:00:01,000 --> 00:00:02,000\nkept\n";
        let segs = parse_srt(srt);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].idx, 2);
        assert_eq!(segs[0].text, "kept");
    }

    #[test]
    fn parse_srt_empty() {
        assert!(parse_srt("").is_empty());
        assert!(parse_srt("\n\n  \n").is_empty());
    }

    // ── _build_srt 还原逐字节 ──

    #[test]
    fn build_srt_bytes() {
        let segs = vec![
            Segment {
                idx: 7,
                time: "00:00:01,000 --> 00:00:02,000".into(),
                text: "甲\n乙".into(),
            },
            Segment {
                idx: 9,
                time: "00:00:03,000 --> 00:00:04,000".into(),
                text: "丙".into(),
            },
        ];
        // 编号重排为 1/2；每段 4 行（编号/时间/文本/空行）；整体以单个 \n 结尾
        assert_eq!(
            build_srt(&segs),
            "1\n00:00:01,000 --> 00:00:02,000\n甲\n乙\n\n2\n00:00:03,000 --> 00:00:04,000\n丙\n"
        );
    }

    #[test]
    fn build_srt_roundtrip_canonical() {
        // 规范 LF 输入：parse → build 逐字节还原
        let srt = "1\n00:00:01,000 --> 00:00:02,000\nHello\nworld\n\n2\n00:00:03,000 --> 00:00:04,000\nSecond\n";
        assert_eq!(build_srt(&parse_srt(srt)), srt);
    }

    #[test]
    fn build_srt_normalizes_crlf() {
        // CRLF 输入：解析后重建为 LF（Python splitlines 同样剥 \r）
        let srt = "1\r\n00:00:01,000 --> 00:00:02,000\r\nLine A\r\n";
        assert_eq!(
            build_srt(&parse_srt(srt)),
            "1\n00:00:01,000 --> 00:00:02,000\nLine A\n"
        );
    }

    // ── _extract_translation 容错 ──

    #[test]
    fn extract_textarea_last_wins() {
        let raw = "<textarea>1. 旧</textarea> 中间说明 <textarea>1. 新\n2. 乙</textarea>";
        let m = extract_translation(raw);
        assert_eq!(m.get(&1).unwrap(), "新");
        assert_eq!(m.get(&2).unwrap(), "乙");
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn extract_no_textarea_uses_whole_response() {
        let m = extract_translation("1. 甲\n2. 乙");
        assert_eq!(m.get(&1).unwrap(), "甲");
        assert_eq!(m.get(&2).unwrap(), "乙");
    }

    #[test]
    fn extract_all_separators_and_tolerance() {
        // 分隔符 . 、 ． )；编号缺失行/纯说明行跳过；同编号后者覆盖；乱序可解析
        let raw = "<textarea>\n1. 甲\n说明行（无编号）\n3、丙\n2．乙\n4)丁\n1. 甲改\n</textarea>";
        let m = extract_translation(raw);
        assert_eq!(m.get(&1).unwrap(), "甲改");
        assert_eq!(m.get(&2).unwrap(), "乙");
        assert_eq!(m.get(&3).unwrap(), "丙");
        assert_eq!(m.get(&4).unwrap(), "丁");
        assert_eq!(m.len(), 4);
    }

    #[test]
    fn extract_fallback_line_order() {
        // 全部无编号：按行序生成 1..n
        let m = extract_translation("<textarea>甲\n\n乙</textarea>");
        assert_eq!(m.get(&1).unwrap(), "甲");
        assert_eq!(m.get(&2).unwrap(), "乙");
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn extract_empty_response() {
        assert!(extract_translation("").is_empty());
        assert!(extract_translation("<textarea>  </textarea>").is_empty());
    }

    // ── _describe_error 映射表 ──

    #[test]
    fn describe_error_mapping() {
        let table: Vec<(AiError, &str, bool)> = vec![
            (AiError::Timeout("t".into()), "请求超时（60s）", false),
            (
                AiError::Connection("c".into()),
                "无法连接 AI 服务，请检查 base_url 与网络",
                false,
            ),
            (
                AiError::RateLimit {
                    message: "r".into(),
                    retry_after: None,
                },
                "限流 (429)",
                false,
            ),
            (
                AiError::Server {
                    status: 503,
                    message: "s".into(),
                    retry_after: None,
                },
                "服务器错误 (503)",
                false,
            ),
            (
                AiError::ApiStatus {
                    status: 401,
                    message: "a".into(),
                    retry_after: None,
                },
                "认证失败 (401)，请检查 api_key",
                true,
            ),
            (
                AiError::ApiStatus {
                    status: 403,
                    message: "a".into(),
                    retry_after: None,
                },
                "认证失败 (403)，请检查 api_key",
                true,
            ),
            (
                AiError::ApiStatus {
                    status: 404,
                    message: "a".into(),
                    retry_after: None,
                },
                "端点不存在 (404)，请检查 base_url",
                true,
            ),
            (
                AiError::ApiStatus {
                    status: 422,
                    message: "a".into(),
                    retry_after: None,
                },
                "API 错误 (422)",
                true,
            ),
            (AiError::Empty, "AI 返回空内容", false),
            (AiError::Format("f".into()), "f", false),
            (AiError::Other("o".into()), "o", false),
        ];
        for (e, desc, fatal) in table {
            let (got_desc, got_fatal) = describe_error(&e);
            assert_eq!(got_desc, desc, "desc mismatch for {e:?}");
            assert_eq!(got_fatal, fatal, "fatal mismatch for {e:?}");
        }
    }

    // ── _call_ai 请求体形状 ──

    #[test]
    fn call_ai_body_shape() {
        let mock = Arc::new(MockChatTransport::new(vec![ta(&["1. 甲"])]));
        let ctx = CallCtx {
            client: mock.clone(),
            model: "m1".into(),
        };
        // Python _call_ai 只返回 content.strip()（textarea 提取在 _extract_translation）
        let raw = call_ai(&ctx, "p", "zh").unwrap();
        assert_eq!(raw, "<textarea>1. 甲</textarea>");
        let (body, timeout) = mock.calls.lock().unwrap()[0].clone();
        // 只含 model + messages + temperature（timeout 走每请求选项 60）
        assert_eq!(timeout, REQUEST_TIMEOUT);
        assert_eq!(body["model"], "m1");
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], SYSTEM_PROMPT_ZH);
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(msgs[1]["content"], "p");
        assert!(body.get("max_tokens").is_none());
        assert_eq!(body["temperature"], json!(TEMPERATURE));
        assert!(body.get("top_p").is_none());
        assert!(body.get("response_format").is_none());
    }

    #[test]
    fn call_ai_message_shapes() {
        struct Static(Value);
        impl ChatTransport for Static {
            fn chat_completions(&self, _b: Value, _t: u64) -> Result<Value, AiError> {
                Ok(self.0.clone())
            }
        }
        // choices 空 / 首项 message 缺失或 null → ValueError("AI 返回空内容")
        for resp in [
            json!({"choices": []}),
            json!({"choices": [{"message": null}]}),
        ] {
            let ctx = CallCtx {
                client: Arc::new(Static(resp)),
                model: "m".into(),
            };
            let err = call_ai(&ctx, "p", "zh").unwrap_err();
            assert!(matches!(err, AiError::Empty), "{err:?}");
            let (desc, fatal) = describe_error(&err);
            assert_eq!(desc, "AI 返回空内容");
            assert!(!fatal);
        }
        // content null → `(content or "").strip()` = ""，正常返回（不抛）
        let ctx = CallCtx {
            client: Arc::new(Static(json!({"choices": [{"message": {"content": null}}]}))),
            model: "m".into(),
        };
        assert_eq!(call_ai(&ctx, "p", "zh").unwrap(), "");
    }

    // ── 端到端：批次循环 / 拆分 / 重试规则 / 取消 / 写回顺序 ──

    /// 对传入 prompt 中的编号行回复 "n. 译{原文}"（覆盖全部编号，保留原文可验证写回位置）。
    fn echo_reply(prompt: &str) -> String {
        let mut lines = Vec::new();
        for line in prompt.lines() {
            if let Some((n, text)) = line.split_once(". ") {
                if n.parse::<usize>().is_ok() {
                    lines.push(format!("{n}. 译{text}"));
                }
            }
        }
        format!("<textarea>{}</textarea>", lines.join("\n"))
    }

    struct EchoTransport {
        delay_ms: usize,
        on_call: Option<Box<dyn Fn(usize) + Send + Sync>>,
    }
    impl ChatTransport for EchoTransport {
        fn chat_completions(&self, body: Value, _t: u64) -> Result<Value, AiError> {
            let prompt = body["messages"][1]["content"].as_str().unwrap_or_default();
            let reply = echo_reply(prompt);
            std::thread::sleep(std::time::Duration::from_millis(self.delay_ms as u64));
            if let Some(f) = &self.on_call {
                f(0);
            }
            Ok(json!({"choices": [{"message": {"content": reply}}]}))
        }
    }

    #[test]
    fn translate_success_preserves_order() {
        let _g = disk_lock();
        let src = write_tmp("ok.srt", &build_srt(&segs(130)));
        let dest = src.with_extension("zh.srt");
        // 130 段 → 3 个 chunk（44+44+42）并行；延迟让 chunk 完成序乱序
        let client: Arc<dyn ChatTransport> = Arc::new(EchoTransport {
            delay_ms: 20,
            on_call: None,
        });
        let logs: Mutex<Vec<String>> = Mutex::new(Vec::new());
        translate_srt_file_with(
            client,
            &src,
            &dest,
            "m",
            4,
            Some(&|m: &str| logs.lock().unwrap().push(m.to_string())),
            None,
            "zh",
        )
        .unwrap();
        // 写回顺序 = 段落位置（与 chunk 完成序无关）：每段 text = 译{原文}
        let out = std::fs::read_to_string(&dest).unwrap();
        let parsed = parse_srt(&out);
        assert_eq!(parsed.len(), 130);
        for (i, seg) in parsed.iter().enumerate() {
            assert_eq!(seg.text, format!("译t{}", i + 1), "第 {} 段错位", i + 1);
            assert_eq!(seg.idx, (i + 1) as i64);
        }
        assert!(logs.lock().unwrap().is_empty());
    }

    #[test]
    fn translate_empty_file_rejected() {
        let _g = disk_lock();
        let src = write_tmp("empty.srt", "no valid blocks\n\nhere\n");
        let dest = src.with_extension("zh.srt");
        let client: Arc<dyn ChatTransport> = Arc::new(MockChatTransport::new(vec![]));
        let err =
            translate_srt_file_with(client, &src, &dest, "m", 4, None, None, "zh").unwrap_err();
        assert_eq!(
            err,
            SrtTranslateError::Invalid("SRT 文件无有效段落".to_string())
        );
        assert!(!dest.exists(), "失败不应写目标文件");
    }

    #[test]
    fn translate_stop_before_start() {
        let _g = disk_lock();
        let src = write_tmp("stop0.srt", &build_srt(&segs(3)));
        let dest = src.with_extension("zh.srt");
        let stop = AtomicCancel::new();
        stop.cancel();
        let client: Arc<dyn ChatTransport> = Arc::new(MockChatTransport::new(vec![]));
        let err = translate_srt_file_with(client, &src, &dest, "m", 4, None, Some(&stop), "zh")
            .unwrap_err();
        assert_eq!(err, SrtTranslateError::Cancelled);
        assert!(!dest.exists());
    }

    #[test]
    fn translate_cancel_between_batches() {
        let _g = disk_lock();
        // 2 批（128 段，workers=1 → 单 chunk 顺序执行）：首批完成后取消
        let src = write_tmp("cancel.srt", &build_srt(&segs(128)));
        let dest = src.with_extension("zh.srt");
        let stop = Arc::new(AtomicCancel::new());
        let stop_for_hook = Arc::clone(&stop);
        let mock =
            Arc::new(MockChatTransport::new(vec![]).with_on_call(move |_| stop_for_hook.cancel()));
        let client: Arc<dyn ChatTransport> = mock;
        let err =
            translate_srt_file_with(client, &src, &dest, "m", 1, None, Some(stop.as_ref()), "zh")
                .unwrap_err();
        assert_eq!(err, SrtTranslateError::Cancelled);
        // 首批的请求已发出（第二批在批间检查点被拦截）
        assert!(!dest.exists(), "取消路径不写目标文件");
    }

    #[test]
    fn batch_retry_rule_for_size_16() {
        // 16 段批（在 _RETRY_SIZES 内）：首次行数不符 → 重试一次成功
        let _g = disk_lock();
        let src = write_tmp("r16.srt", &build_srt(&segs(16)));
        let dest = src.with_extension("zh.srt");
        // 脚本 1：只回 1 条（len != 16 → 校验失败）→ 脚本 2：全量成功
        let mock = Arc::new(MockChatTransport::new(vec![
            ta(&["1. 译1"]),
            ta(&[
                "1. 译1",
                "2. 译2",
                "3. 译3",
                "4. 译4",
                "5. 译5",
                "6. 译6",
                "7. 译7",
                "8. 译8",
                "9. 译9",
                "10. 译10",
                "11. 译11",
                "12. 译12",
                "13. 译13",
                "14. 译14",
                "15. 译15",
                "16. 译16",
            ]),
        ]));
        let client: Arc<dyn ChatTransport> = mock.clone();
        translate_srt_file_with(client, &src, &dest, "m", 1, None, None, "zh").unwrap();
        assert_eq!(mock.call_count(), 2, "16 段批应有 1 次重试");
        let out = std::fs::read_to_string(&dest).unwrap();
        assert!(out.contains("译16"));
    }

    #[test]
    fn batch_no_retry_for_size_64_splits() {
        // 64 段批（不在 _RETRY_SIZES）：失败直接拆分 → 32/32 → 16/16 → 8/8 → 放弃
        let _g = disk_lock();
        let src = write_tmp("s64.srt", &build_srt(&segs(64)));
        let dest = src.with_extension("zh.srt");
        let mock = Arc::new(MockChatTransport::new(vec![])); // 脚本耗尽 → 恒 Err(Other)
        let client: Arc<dyn ChatTransport> = mock.clone();
        let logs: Mutex<Vec<String>> = Mutex::new(Vec::new());
        translate_srt_file_with(
            client,
            &src,
            &dest,
            "m",
            1,
            Some(&|m: &str| logs.lock().unwrap().push(m.to_string())),
            None,
            "zh",
        )
        .unwrap();
        // 调用次数 = 1(64) + 1+1(32×2) + 2×4(16，重试态) + 2×8(8，重试态) = 27
        assert_eq!(mock.call_count(), 27);
        // 8 段批重试耗尽 → 记录放弃日志；16/32/64 段失败不记"重试耗尽"
        let logs = logs.lock().unwrap();
        let giveups = logs.iter().filter(|m| m.contains("重试耗尽")).count();
        assert_eq!(giveups, 8, "8 个 8 段批各记一次放弃");
        let out = std::fs::read_to_string(&dest).unwrap();
        assert!(out.contains("t1"), "全部失败应保留原文");
        assert!(out.contains("t64"));
    }

    #[test]
    fn batch_fatal_error_keeps_original_without_split() {
        // 401（fatal）：不重试、不拆分，整批保留原文
        let _g = disk_lock();
        let src = write_tmp("f401.srt", &build_srt(&segs(64)));
        let dest = src.with_extension("zh.srt");
        let mock = Arc::new(MockChatTransport::new(vec![Err(AiError::ApiStatus {
            status: 401,
            message: "bad key".into(),
            retry_after: None,
        })]));
        let client: Arc<dyn ChatTransport> = mock.clone();
        let logs: Mutex<Vec<String>> = Mutex::new(Vec::new());
        translate_srt_file_with(
            client,
            &src,
            &dest,
            "m",
            1,
            Some(&|m: &str| logs.lock().unwrap().push(m.to_string())),
            None,
            "zh",
        )
        .unwrap();
        assert_eq!(mock.call_count(), 1, "fatal 错误不应拆分或重试");
        let logs = logs.lock().unwrap();
        assert!(logs
            .iter()
            .any(|m| m.contains("批次请求失败（64段）: 认证失败 (401)，请检查 api_key")));
        assert!(logs
            .iter()
            .any(|m| m.contains("片段 1~64 因 认证失败 (401)，请检查 api_key 保留原文")));
        let out = std::fs::read_to_string(&dest).unwrap();
        assert!(out.contains("t64"), "保留原文");
    }

    #[test]
    fn batch_success_applies_translation() {
        let _g = disk_lock();
        let src = write_tmp("succ.srt", &build_srt(&segs(3)));
        let dest = src.with_extension("zh.srt");
        let mock = Arc::new(MockChatTransport::new(vec![ta(&[
            "1. 甲", "2. 乙", "3. 丙",
        ])]));
        let client: Arc<dyn ChatTransport> = mock.clone();
        translate_srt_file_with(client, &src, &dest, "m", 1, None, None, "zh").unwrap();
        assert_eq!(mock.call_count(), 1);
        // prompt 含行数头 + 编号行 + 原文（首批无 prev_ctx：无上文参考段）
        let prompt = mock.prompts()[0].clone();
        assert!(prompt.starts_with("### 请逐行翻译（共 3 行，编号 1~3，结果用 <textarea> 包裹）：\n<textarea>\n1. t1\n2. t2\n3. t3\n</textarea>"));
        let out = std::fs::read_to_string(&dest).unwrap();
        assert_eq!(out, "1\r\n00:00:01,000 --> 00:00:01,500\r\n甲\r\n\r\n2\r\n00:00:02,000 --> 00:00:02,500\r\n乙\r\n\r\n3\r\n00:00:03,000 --> 00:00:03,500\r\n丙\r\n");
    }

    #[test]
    fn get_client_caches_by_key_and_url() {
        let _g = disk_lock();
        let a = get_client("key1", "http://x/v1").unwrap();
        let b = get_client("key1", "http://x/v1").unwrap();
        let c = get_client("key2", "http://x/v1").unwrap();
        let d = get_client("key1", "http://y/v1").unwrap();
        assert!(Arc::ptr_eq(&a, &b), "同 (api_key, base_url) 应命中缓存");
        assert!(!Arc::ptr_eq(&a, &c));
        assert!(!Arc::ptr_eq(&a, &d));
    }
}
