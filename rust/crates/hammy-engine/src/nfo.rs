//! NFO 媒体信息文件生成（Python `batch_rename/nfo.py` 对位；XML 与 minidom.toprettyxml 输出逐字节一致）。

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::{DateTime, Datelike, Local};
use log::warn;
use serde_json::Value;

use crate::naming::parse_creation_time;
use crate::utils::to_long_path;

/// XML 1.0 不允许的字符：U+0000-U+001F 中除 tab(0x09)、LF(0x0a)、CR(0x0d) 外，及 U+FFFE/U+FFFF
fn is_illegal_xml_char(c: char) -> bool {
    let u = c as u32;
    (u <= 0x08)
        || (0x0b..=0x0c).contains(&u)
        || (0x0e..=0x1f).contains(&u)
        || u == 0xFFFE
        || u == 0xFFFF
}

fn _safe_xml_text(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    text.chars().filter(|c| !is_illegal_xml_char(*c)).collect()
}

/// 隔行扫描场序标识
const _INTERLACE_ORDERS: [&str; 6] = ["tt", "bb", "tb", "bt", "tff", "bff"];

// ── 流字段映射表：(源字段, XML标签, 格式化函数) ──
const _VIDEO_FIELD_MAP: [(&str, &str, FieldFmt); 14] = [
    ("codec", "codec", FieldFmt::Text),
    ("width", "width", FieldFmt::Str),
    ("height", "height", FieldFmt::Str),
    ("frame_rate", "framerate", FieldFmt::Float3),
    ("bit_rate", "bitrate", FieldFmt::FloorDiv1000),
    ("pix_fmt", "pixfmt", FieldFmt::Text),
    ("profile", "profile", FieldFmt::Text),
    ("duration", "durationinseconds", FieldFmt::IntStr),
    ("display_aspect_ratio", "aspect", FieldFmt::Text),
    ("color_space", "colorspace", FieldFmt::Text),
    ("color_range", "colorrange", FieldFmt::Text),
    ("color_transfer", "colortransfer", FieldFmt::Text),
    ("color_primaries", "colorprimaries", FieldFmt::Text),
    ("level", "level", FieldFmt::Str),
];

const _AUDIO_FIELD_MAP: [(&str, &str, FieldFmt); 6] = [
    ("codec", "codec", FieldFmt::Text),
    ("channels", "channels", FieldFmt::Str),
    ("sample_rate", "samplerate", FieldFmt::Str),
    ("channel_layout", "channellayout", FieldFmt::Text),
    ("language", "language", FieldFmt::Text),
    ("bit_rate", "bitrate", FieldFmt::FloorDiv1000),
];

#[derive(Clone, Copy)]
enum FieldFmt {
    /// `_safe_xml_text`（要求字符串；非字符串 Python 侧抛异常）
    Text,
    /// `str(v)`（任意标量）
    Str,
    /// `f"{v:.3f}"`（要求数值）
    Float3,
    /// `str(v // 1000)`（bit_rate 恒为整数）
    FloorDiv1000,
    /// `str(int(v))`
    IntStr,
}

/// Python 真值语义（bool 是 int、容器按长度）：`py_truthy(v) == bool(v)`。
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

/// Python 对位 `str(v)`（标量；复合类型本项目数据不会出现，serde 序列化兜底）。
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::Number(n) => n.to_string(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// Python 对位 `f"{v:.3f}"`；非数值 → Err（Python 侧 TypeError → 整个 NFO 失败）。
fn py_float3(v: &Value) -> Result<String, String> {
    let f = match v {
        // bool 是 int 子类：f"{True:.3f}" == "1.000"
        Value::Bool(b) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
        _ => v.as_f64().ok_or_else(|| format!("{v} is not a float"))?,
    };
    Ok(format!("{f:.3}"))
}

/// Python 对位 `str(v // 1000)`：浮点输入按 "X.0" 形态字符串处理（已评估不出现）。
fn py_floor_div_1000(v: &Value) -> Result<String, String> {
    match v {
        Value::Bool(_) => Ok("0".to_string()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok((i / 1000).to_string())
            } else {
                let f = n.as_f64().unwrap_or(0.0);
                let d = (f / 1000.0).floor();
                Ok(if d.fract() == 0.0 && d.abs() < 1e15 {
                    format!("{d:.1}")
                } else {
                    format!("{d}")
                })
            }
        }
        _ => Err(format!("{v} is not a number")),
    }
}

/// Python 对位 `str(int(v))`：浮点截断、数字串解析；其余 → Err。
fn py_int_str(v: &Value) -> Result<String, String> {
    match v {
        Value::Bool(b) => Ok(if *b { "1" } else { "0" }.to_string()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.to_string())
            } else {
                let f = n.as_f64().unwrap_or(f64::NAN);
                if f.is_finite() {
                    Ok((f.trunc() as i64).to_string())
                } else {
                    Err("non-finite float".to_string())
                }
            }
        }
        Value::String(s) => s
            .trim()
            .parse::<i64>()
            .map(|i| i.to_string())
            .map_err(|_| format!("invalid literal for int(): {s:?}")),
        _ => Err(format!("int() argument must be a string or a number: {v}")),
    }
}

// ── 结构化 XML 树（仅覆盖本模块的固定输出形态）──

/// 元素节点：children 空 → 叶子（text 空 → `<tag/>` 自闭合），非空 → 展开子元素。
struct XmlNode {
    tag: String,
    attrs: Vec<(String, String)>,
    text: String,
    children: Vec<XmlNode>,
}

fn leaf(tag: &str, text: String) -> XmlNode {
    XmlNode {
        tag: tag.to_string(),
        attrs: Vec::new(),
        text,
        children: Vec::new(),
    }
}

fn node(tag: &str) -> XmlNode {
    XmlNode {
        tag: tag.to_string(),
        attrs: Vec::new(),
        text: String::new(),
        children: Vec::new(),
    }
}

/// saxutils.escape 语义：仅转义 & < >（& 必须最先替换）
fn escape_text(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// minidom 属性值转义：额外转义双引号
fn escape_attr(s: &str) -> String {
    escape_text(s).replace('"', "&quot;")
}

fn unescape_xml_text(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let after = &rest[i..];
        if let Some(semi) = after.find(';') {
            let ent = &after[1..semi];
            let ch = match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ => None,
            };
            if let Some(c) = ch {
                out.push(c);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = &rest[i + 1..];
    }
    out.push_str(rest);
    out
}

fn find_tag_spans(xml: &str) -> Vec<(usize, usize, String)> {
    let mut spans = Vec::new();
    let mut pos = 0;
    while let Some(rel) = xml[pos..].find("<tag") {
        let start = pos + rel;
        let after_tag = start + 4;
        let Some(next) = xml.as_bytes().get(after_tag).copied() else {
            break;
        };
        if next != b'>' && !next.is_ascii_whitespace() && next != b'/' {
            pos = after_tag;
            continue;
        }
        let Some(gt_rel) = xml[after_tag..].find('>') else {
            break;
        };
        let open_end = after_tag + gt_rel + 1;
        if xml[after_tag..open_end - 1].ends_with('/') {
            spans.push((start, open_end, String::new()));
            pos = open_end;
            continue;
        }
        let Some(close_rel) = xml[open_end..].find("</tag>") else {
            break;
        };
        let close_start = open_end + close_rel;
        let end = close_start + 6;
        let text = unescape_xml_text(xml[open_end..close_start].trim());
        spans.push((start, end, text));
        pos = end;
    }
    spans
}

fn line_indent_start(xml: &str, idx: usize) -> usize {
    let bytes = xml.as_bytes();
    let mut i = idx;
    while i > 0 && matches!(bytes[i - 1], b' ' | b'\t') {
        i -= 1;
    }
    i
}

/// 从 NFO XML 中移除匹配的 `<tag>` 节点；为空或解析失败原样返回。
pub fn remove_nfo_tag(xml: &str, tag: &str) -> String {
    if xml.is_empty() || tag.is_empty() || !xml.contains("</movie>") {
        return xml.to_string();
    }
    let spans = find_tag_spans(xml);
    let mut remove_ranges: Vec<(usize, usize)> = Vec::new();
    for (start, end, text) in spans {
        if text != tag {
            continue;
        }
        let line_start = line_indent_start(xml, start);
        let at_line_start = line_start == 0 || xml[..line_start].ends_with('\n');
        let mut cut_start = if at_line_start { line_start } else { start };
        let mut cut_end = end;
        if at_line_start {
            if xml[cut_end..].starts_with("\r\n") {
                cut_end += 2;
            } else if xml[cut_end..].starts_with('\n') {
                cut_end += 1;
            } else if cut_start > 0 {
                if xml[..cut_start].ends_with("\r\n") {
                    cut_start -= 2;
                } else if xml[..cut_start].ends_with('\n') {
                    cut_start -= 1;
                }
            }
        }
        remove_ranges.push((cut_start, cut_end));
    }
    if remove_ranges.is_empty() {
        return xml.to_string();
    }
    let mut out = String::with_capacity(xml.len());
    let mut cursor = 0;
    for (s, e) in remove_ranges {
        if s >= cursor {
            out.push_str(&xml[cursor..s]);
            cursor = e;
        }
    }
    out.push_str(&xml[cursor..]);
    out
}

/// 向 NFO XML 追加去重后的 `<tag>` 节点（置于 `<hammy>` 前）；为空或解析失败原样返回。
pub fn add_nfo_tags(xml: &str, items: &[(String, (String, String))]) -> String {
    if xml.is_empty() || items.is_empty() || !xml.contains("</movie>") {
        return xml.to_string();
    }
    let mut existing: HashSet<String> = find_tag_spans(xml)
        .into_iter()
        .map(|(_, _, t)| t.to_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    let nl = if xml.contains("\r\n") { "\r\n" } else { "\n" };
    let mut ins = String::new();
    for (label, (k1, k2)) in items {
        let t = _safe_xml_text(label.trim());
        let keys: Vec<String> = [k1.trim(), k2.trim()]
            .into_iter()
            .filter(|k| !k.is_empty())
            .map(|k| k.to_lowercase())
            .collect();
        if t.is_empty() || keys.is_empty() || keys.iter().any(|k| existing.contains(k)) {
            continue;
        }
        for k in keys {
            existing.insert(k);
        }
        ins.push_str(&format!("    <tag>{}</tag>{nl}", escape_text(&t)));
    }
    if ins.is_empty() {
        return xml.to_string();
    }
    let anchor = xml
        .find("<hammy")
        .or_else(|| xml.rfind("</movie>"))
        .unwrap_or(xml.len());
    let insert_at = line_indent_start(xml, anchor);
    let mut out = String::with_capacity(xml.len() + ins.len());
    out.push_str(&xml[..insert_at]);
    out.push_str(&ins);
    out.push_str(&xml[insert_at..]);
    out
}

fn write_xml(node: &XmlNode, depth: usize, out: &mut String) {
    let indent = "    ".repeat(depth);
    out.push_str(&indent);
    out.push('<');
    out.push_str(&node.tag);
    for (k, v) in &node.attrs {
        out.push_str(&format!(" {k}=\"{}\"", escape_attr(v)));
    }
    if node.children.is_empty() {
        // minidom 解析期会把文本中的 \r\n / \r 归一化为 \n（XML 规范）
        let norm = node.text.replace("\r\n", "\n").replace('\r', "\n");
        if norm.is_empty() {
            out.push_str("/>\n");
        } else {
            out.push_str(&format!(">{}</{}>\n", escape_text(&norm), node.tag));
        }
    } else {
        out.push_str(">\n");
        for c in &node.children {
            write_xml(c, depth + 1, out);
        }
        out.push_str(&format!("{indent}</{}>\n", node.tag));
    }
}

/// 按映射表生成子元素（值为 None 或空串时跳过，0 视为有效值）。
fn add_stream_fields(
    parent: &mut XmlNode,
    stream: &serde_json::Map<String, Value>,
    field_map: &[(&str, &str, FieldFmt)],
) -> Result<(), String> {
    for (src_key, xml_tag, fmt) in field_map {
        let Some(val) = stream.get(*src_key) else {
            continue;
        };
        // Python 对位 `val is not None and val != ""`：None 与 "" 都跳过
        if val.is_null() || matches!(val, Value::String(s) if s.is_empty()) {
            continue;
        }
        let text = match fmt {
            FieldFmt::Text => {
                // Python 对位 `_safe_xml_text` 首行假值短路 → 空元素
                if !py_truthy(val) {
                    String::new()
                } else {
                    let s = val
                        .as_str()
                        .ok_or_else(|| format!("{src_key} is not a string"))?;
                    _safe_xml_text(s)
                }
            }
            FieldFmt::Str => py_str(val),
            FieldFmt::Float3 => py_float3(val)?,
            FieldFmt::FloorDiv1000 => py_floor_div_1000(val)?,
            FieldFmt::IntStr => py_int_str(val)?,
        };
        parent.children.push(leaf(xml_tag, text));
    }
    Ok(())
}

fn _build_nfo_xml(
    title: &str,
    plot: &str,
    tags: &[String],
    info: &Value,
    original_name: &str,
    status: &str,
) -> Result<String, String> {
    // Python 对位 `info.get(...)`：info 非 dict → 属性错误 → 整个 NFO 失败
    let info_map = match info {
        Value::Object(m) => m,
        _ => return Err("'dict' object has no attribute 'get'".to_string()),
    };
    let get = |key: &str| info_map.get(key);

    let mut movie = node("movie");

    movie.children.push(leaf("title", _safe_xml_text(title)));
    movie.children.push(leaf("plot", _safe_xml_text(plot)));

    // Python 对位 `info.get("duration", 0.0)` 后 `duration > 0`：缺失/False → 0.0；null 等 → TypeError → 失败
    let duration = match get("duration") {
        None => 0.0,
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::Bool(b)) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
        Some(Value::Null) => return Err("'>' not supported between NoneType and int".to_string()),
        Some(other) => return Err(format!("duration {other} is not comparable")),
    };
    if duration > 0.0 {
        // Python 对位 str(int(duration / 60))：inf → int() OverflowError
        let t = duration / 60.0;
        if !t.is_finite() {
            return Err("cannot convert float infinity to integer".to_string());
        }
        movie.children.push(leaf("runtime", (t as i64).to_string()));
    }

    movie
        .children
        .push(leaf("originaltitle", _safe_xml_text(original_name)));

    // Python 对位 `info.get("creation_time", "")` 后真值判断；非字符串真值 → str.replace 抛异常 → 失败
    match get("creation_time") {
        None | Some(Value::Null) => {}
        Some(Value::String(ct)) if !ct.is_empty() => {
            if let Some(dt) = parse_creation_time(ct) {
                let local: DateTime<Local> = dt.with_timezone(&Local);
                movie
                    .children
                    .push(leaf("premiered", local.format("%Y-%m-%d").to_string()));
                movie.children.push(leaf("year", local.year().to_string()));
            }
        }
        Some(Value::String(_)) => {}
        Some(Value::Number(n)) if n.as_f64() == Some(0.0) => {}
        Some(Value::Bool(false)) => {}
        Some(Value::Array(a)) if a.is_empty() => {}
        Some(Value::Object(m)) if m.is_empty() => {}
        Some(_) => return Err("creation_time is not a string".to_string()),
    }

    // Python 对位 `info.get("video", {})` 真值判断；truthy 非 dict → .get 抛异常 → 失败
    let video = match get("video") {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) if m.is_empty() => None,
        Some(Value::Object(m)) => Some(m),
        Some(Value::String(s)) if s.is_empty() => None,
        Some(Value::Number(n)) if n.as_f64() == Some(0.0) => None,
        Some(Value::Bool(false)) => None,
        Some(Value::Array(a)) if a.is_empty() => None,
        Some(_) => return Err("video is not a dict".to_string()),
    };

    if let Some(video) = video {
        let mut fileinfo = node("fileinfo");
        let mut streamdetails = node("streamdetails");
        let mut ve = node("video");
        add_stream_fields(&mut ve, video, &_VIDEO_FIELD_MAP)?;

        // Python 对位 `video.get("field_order") or ""`：null/缺失/0/False/空容器 → ""
        let fo = match video.get("field_order") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(Value::Number(n)) if n.as_f64() == Some(0.0) => String::new(),
            Some(Value::Bool(false)) => String::new(),
            Some(Value::Array(a)) if a.is_empty() => String::new(),
            Some(Value::Object(m)) if m.is_empty() => String::new(),
            Some(_) => return Err("field_order is not a string".to_string()),
        };
        let scantype = if !fo.is_empty() && _INTERLACE_ORDERS.contains(&fo.to_lowercase().as_str())
        {
            "Interlaced"
        } else {
            "Progressive"
        };
        ve.children.push(leaf("scantype", scantype.to_string()));
        streamdetails.children.push(ve);

        // Python 对位 `info.get("audio", [])`：null → TypeError；空 dict/空串 → 迭代 0 次
        let audio_list = match get("audio") {
            None => Vec::new(),
            Some(Value::Array(a)) => a.clone(),
            Some(Value::String(s)) if s.is_empty() => Vec::new(),
            Some(Value::Object(m)) if m.is_empty() => Vec::new(),
            Some(Value::Null) => return Err("'NoneType' object is not iterable".to_string()),
            Some(_) => return Err("audio is not a list".to_string()),
        };
        for audio in &audio_list {
            let Value::Object(a) = audio else {
                return Err("'dict' object has no attribute 'get'".to_string());
            };
            let mut ae = node("audio");
            add_stream_fields(&mut ae, a, &_AUDIO_FIELD_MAP)?;
            streamdetails.children.push(ae);
        }

        fileinfo.children.push(streamdetails);
        movie.children.push(fileinfo);
    }

    for tag in tags {
        movie.children.push(leaf("tag", _safe_xml_text(tag)));
    }

    // Python 对位 `status or "ok"`
    let status_text = if status.is_empty() { "ok" } else { status };
    let mut hammy = XmlNode {
        tag: "hammy".to_string(),
        attrs: vec![("version".to_string(), "1".to_string())],
        text: String::new(),
        children: Vec::new(),
    };
    hammy
        .children
        .push(leaf("status", _safe_xml_text(status_text)));
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    hammy
        .children
        .push(leaf("processed_at", format!("{now:.3}")));
    // Python 对位 `(info or {}).get("thumb_time") or ""`；真值非字符串 → _safe_xml_text 抛异常 → 失败
    match get("thumb_time") {
        None | Some(Value::Null) => {}
        Some(Value::Number(n)) if n.as_f64() == Some(0.0) => {}
        Some(Value::Bool(false)) => {}
        Some(Value::Array(a)) if a.is_empty() => {}
        Some(Value::Object(m)) if m.is_empty() => {}
        Some(Value::String(s)) if !s.is_empty() => {
            hammy.children.push(leaf("thumb_time", _safe_xml_text(s)));
        }
        Some(Value::String(_)) => {}
        Some(_) => return Err("thumb_time is not a string".to_string()),
    }
    movie.children.push(hammy);

    let mut out = String::from("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n");
    write_xml(&movie, 0, &mut out);
    // Python 对位 minidom.parseString 校验：非法 XML 控制字符 → ExpatError → 失败
    if out.chars().any(is_illegal_xml_char) {
        return Err("not well-formed (invalid token)".to_string());
    }
    Ok(out)
}

static _TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// 生成 NFO XML 内容；失败返回空串。
pub fn build_nfo_xml(
    title: &str,
    plot: &str,
    tags: &[String],
    info: &Value,
    original_name: &str,
    status: &str,
) -> String {
    match _build_nfo_xml(title, plot, tags, info, original_name, status) {
        Ok(xml) => xml,
        Err(e) => {
            warn!("[NFO] 生成失败: {e}");
            String::new()
        }
    }
}

/// 原子写入 NFO XML 到目标路径。
pub fn write_nfo_xml(target: &str, content: &str) -> Result<(), String> {
    let safe_target = to_long_path(Path::new(target));
    let content = if cfg!(windows) {
        content.replace('\n', "\r\n")
    } else {
        content.to_string()
    };
    let tmp = format!(
        "{}.{}.{}.tmp",
        safe_target.to_string_lossy(),
        std::process::id(),
        _TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    );
    let write_result = (|| -> Result<(), String> {
        fs::write(&tmp, &content).map_err(|e| e.to_string())?;
        fs::rename(&tmp, &safe_target).map_err(|e| e.to_string())
    })();
    if let Err(e) = write_result {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // ═══ TestSafeXmlText（Python tests/test_nfo.py 直译）═══

    #[test]
    fn strips_control_chars() {
        assert_eq!(_safe_xml_text("a\x00b\x08c"), "abc");
    }

    #[test]
    fn preserves_tab_newline_cr() {
        assert_eq!(_safe_xml_text("a\tb\nc\rd"), "a\tb\nc\rd");
    }

    #[test]
    fn empty() {
        assert_eq!(_safe_xml_text(""), "");
    }

    #[test]
    fn normal_text_unchanged() {
        assert_eq!(
            _safe_xml_text("正常文本 <tag> & more"),
            "正常文本 <tag> & more"
        );
    }

    // ═══ TestBuildNfoXml ═══

    fn build(title: &str, plot: &str, tags: &[&str], info: &Value, original_name: &str) -> String {
        let tags: Vec<String> = tags.iter().map(|s| s.to_string()).collect();
        _build_nfo_xml(title, plot, &tags, info, original_name, "ok").unwrap()
    }

    fn strip_time(xml: &str) -> String {
        let mut s = xml
            .lines()
            .map(|l| {
                if l.trim_start().starts_with("<processed_at>") {
                    "        <processed_at>T</processed_at>"
                } else {
                    l
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        if xml.ends_with('\n') {
            s.push('\n');
        }
        s
    }

    #[test]
    fn basic_structure() {
        let xml = build(
            "标题",
            "剧情描述",
            &["tag1", "tag2"],
            &json!({}),
            "原文件名",
        );
        assert!(xml.contains("<movie>"), "xml: {xml}");
        assert!(xml.contains("<title>标题</title>"));
        assert!(xml.contains("<plot>剧情描述</plot>"));
        assert!(xml.contains("<originaltitle>原文件名</originaltitle>"));
        assert!(xml.contains("<tag>tag1</tag>"));
        assert!(xml.contains("<tag>tag2</tag>"));
        // golden 字节级比对（NFO XML 与 minidom 输出逐字节一致）
        let expected = "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n\
            <movie>\n    \
            <title>标题</title>\n    \
            <plot>剧情描述</plot>\n    \
            <originaltitle>原文件名</originaltitle>\n    \
            <tag>tag1</tag>\n    \
            <tag>tag2</tag>\n    \
            <hammy version=\"1\">\n        \
            <status>ok</status>\n        \
            <processed_at>T</processed_at>\n    \
            </hammy>\n\
            </movie>\n";
        assert_eq!(strip_time(&xml), expected);
    }

    #[test]
    fn runtime_from_duration() {
        let xml = build("t", "p", &[], &json!({"duration": 150.0}), "orig");
        assert!(xml.contains("<runtime>2</runtime>"), "xml: {xml}");
    }

    #[test]
    fn no_runtime_when_zero_duration() {
        let xml = build("t", "p", &[], &json!({"duration": 0}), "orig");
        assert!(!xml.contains("<runtime"), "xml: {xml}");
    }

    #[test]
    fn creation_time_generates_premiered_and_year() {
        let xml = build(
            "t",
            "p",
            &[],
            &json!({"creation_time": "2023-05-10T12:30:00Z"}),
            "orig",
        );
        assert!(xml.contains("<premiered>2023-"), "xml: {xml}");
        // year 取决于本地时区转换，但应该是 2023 或 2024（UTC+12 以上）
        let year_line = xml.lines().find(|l| l.contains("<year>")).unwrap();
        let year = year_line
            .trim()
            .trim_start_matches("<year>")
            .trim_end_matches("</year>");
        assert!(year == "2023" || year == "2024", "year: {year}");
    }

    #[test]
    fn invalid_creation_time_no_premiered() {
        let xml = build(
            "t",
            "p",
            &[],
            &json!({"creation_time": "1970-01-01T00:00:00Z"}),
            "orig",
        );
        assert!(!xml.contains("<premiered"), "xml: {xml}");
    }

    #[test]
    fn video_stream_details() {
        let info = json!({
            "duration": 120.0,
            "video": {"codec": "h264", "width": 1920, "height": 1080,
                      "frame_rate": 29.97, "field_order": "progressive"},
            "audio": [{"codec": "aac", "channels": 2, "sample_rate": 48000}],
        });
        let xml = build("t", "p", &[], &info, "orig");
        assert!(xml.contains("<fileinfo>"), "xml: {xml}");
        assert!(xml.contains("<streamdetails>"));
        assert!(xml.contains("<codec>h264</codec>"));
        assert!(xml.contains("<width>1920</width>"));
        assert!(xml.contains("<scantype>Progressive</scantype>"));
        assert!(xml.contains("<codec>aac</codec>"));
        assert!(xml.contains("<channels>2</channels>"));
    }

    #[test]
    fn interlaced_detection() {
        let info = json!({"video": {"codec": "mpeg2", "field_order": "tt"}});
        let xml = build("t", "p", &[], &info, "orig");
        assert!(
            xml.contains("<scantype>Interlaced</scantype>"),
            "xml: {xml}"
        );
    }

    #[test]
    fn illegal_chars_in_title_cleaned() {
        let xml = build("ti\x00tle", "pl\x08ot", &[], &json!({}), "orig");
        assert!(xml.contains("<title>title</title>"), "xml: {xml}");
        assert!(xml.contains("<plot>plot</plot>"));
    }

    #[test]
    fn escaping_and_empty_leaf() {
        let xml = build("a&b<c>d", "", &[], &json!({}), "orig");
        assert!(
            xml.contains("<title>a&amp;b&lt;c&gt;d</title>"),
            "xml: {xml}"
        );
        assert!(xml.contains("<plot/>"), "xml: {xml}");
    }

    #[test]
    fn write_nfo_xml_smoke() {
        let d = tempfile::tempdir().unwrap();
        let xml = build_nfo_xml(
            "标题",
            "剧情",
            &["t1".to_string()],
            &json!({"duration": 120.0}),
            "视频.mp4",
            "ok",
        );
        let out = d.path().join("视频.nfo");
        write_nfo_xml(out.to_string_lossy().as_ref(), &xml).unwrap();
        let content = fs::read_to_string(&out).unwrap();
        assert!(content.starts_with("<?xml version=\"1.0\" encoding=\"utf-8\"?>"));
        assert!(content.contains("<title>标题</title>"));
    }

    #[test]
    fn remove_and_add_nfo_tags_roundtrip() {
        let xml = build(
            "T",
            "P",
            &["Alpha", "A & B", "Beta"],
            &json!({"duration": 90.0}),
            "orig.mp4",
        );
        let removed = remove_nfo_tag(&xml, "A & B");
        assert!(!removed.contains("<tag>A &amp; B</tag>"));
        assert!(removed.contains("<tag>Alpha</tag>"));
        assert!(removed.contains("<tag>Beta</tag>"));

        let added = add_nfo_tags(
            &removed,
            &[
                ("重复".to_string(), ("alpha".to_string(), "重复".to_string())),
                ("C < D".to_string(), ("c_d".to_string(), "C < D".to_string())),
            ],
        );
        assert!(!added.contains("重复"));
        assert!(added.contains("    <tag>C &lt; D</tag>\n    <hammy"));
        assert_eq!(remove_nfo_tag("", "A"), "");
        assert_eq!(add_nfo_tags("<movie><broken>", &[("X".into(), ("x".into(), String::new()))]), "<movie><broken>");
    }
}
