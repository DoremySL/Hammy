//! nfo_import — 添加源时扫描带 hammy 标记的 NFO，重建 history 与 NFO 缓存
//!（Python `gui_app/nfo_import.py` 对位；自写 NFO 子集 XML 解析器，按 XML 声明编码解码）。

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use hammy_engine::collector::is_video_file;
use hammy_engine::env::SKIP_DIRS;
use hammy_engine::naming::path_stem;
use hammy_engine::utils::{
    is_junction, is_valid_thumb_time, normcase_normpath, py_path_str, to_long_path,
};

use crate::services::workspace_paths::stable_id;
use crate::services::workspace_store::{append_history_entry, load_history_paths};

pub const MARKER_TAG: &str = "hammy";
pub const MARKER_VERSION: &str = "1";
/// XML 嵌套深度上限（超限按解析失败）
const MAX_XML_DEPTH: usize = 64;

// ═══ 极简 XML 元素树（覆盖 NFO 固定结构） ═════════════════════

/// 元素节点；`text` 为首个子元素前的直接文本（Python `Element.text` 语义，`findtext` 即取该值）。
struct XmlElem {
    tag: String,
    attrs: Vec<(String, String)>,
    text: String,
    children: Vec<XmlElem>,
}

impl XmlElem {
    /// Python 对位 `el.find(tag)`：首个同名直接子元素。
    fn find(&self, tag: &str) -> Option<&XmlElem> {
        self.children.iter().find(|c| c.tag == tag)
    }

    /// Python 对位 `el.findall(tag)`：全部同名直接子元素。
    fn findall(&self, tag: &str) -> Vec<&XmlElem> {
        self.children.iter().filter(|c| c.tag == tag).collect()
    }

    /// Python 对位 `root.findtext(path)`（'/' 分隔的直接子链；元素不存在返回 None）。
    fn findtext(&self, path: &str) -> Option<&str> {
        let mut cur = self;
        for seg in path.split('/') {
            cur = cur.find(seg)?;
        }
        Some(cur.text.as_str())
    }

    /// Python 对位 `el.get(name)`：属性缺失返回 ""（与 `el.get(k) or ""` 等价）。
    fn get(&self, name: &str) -> &str {
        self.attrs
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
            .unwrap_or("")
    }
}

// ═══ 极简 XML 解析器 ═══════════════════════════════════════════

struct XmlParser<'a> {
    s: &'a str,
    b: &'a [u8],
    pos: usize,
}

impl<'a> XmlParser<'a> {
    fn new(s: &'a str) -> Self {
        XmlParser {
            s,
            b: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
            self.pos += 1;
        }
    }

    fn starts_with(&self, pat: &str) -> bool {
        self.s[self.pos..].starts_with(pat)
    }

    fn skip_comment(&mut self) -> Option<()> {
        // pos 位于 "<!--"
        self.pos += 4;
        let end = self.s[self.pos..].find("-->")? + self.pos;
        self.pos = end + 3;
        Some(())
    }

    fn skip_pi(&mut self) -> Option<()> {
        self.pos += 2; // "<?"
        let end = self.s[self.pos..].find("?>")? + self.pos;
        self.pos = end + 2;
        Some(())
    }

    fn skip_doctype(&mut self) -> Option<()> {
        self.pos += 9; // "<!DOCTYPE"
        let mut bracket = 0usize;
        while self.pos < self.b.len() {
            match self.b[self.pos] {
                b'[' => bracket += 1,
                b']' => bracket = bracket.saturating_sub(1),
                b'>' if bracket == 0 => {
                    self.pos += 1;
                    return Some(());
                }
                _ => {}
            }
            self.pos += 1;
        }
        None
    }

    /// 跳过序言（空白/声明/注释/DOCTYPE）。
    fn skip_prolog(&mut self) {
        loop {
            self.skip_ws();
            if self.pos >= self.b.len() {
                return;
            }
            if self.starts_with("<!--") {
                if self.skip_comment().is_none() {
                    return;
                }
            } else if self.starts_with("<?") {
                if self.skip_pi().is_none() {
                    return;
                }
            } else if self.starts_with("<!DOCTYPE") {
                if self.skip_doctype().is_none() {
                    return;
                }
            } else {
                return;
            }
        }
    }

    fn parse_name(&mut self) -> Option<String> {
        let start = self.pos;
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            if c.is_ascii_whitespace() || matches!(c, b'/' | b'>' | b'=') {
                break;
            }
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        let name = &self.s[start..self.pos];
        // expat 名称校验：首字符不能是数字/标点
        let mut chars = name.chars();
        let first = chars.next()?;
        if !(first.is_alphabetic() || first == '_' || first == ':') {
            return None;
        }
        if !chars.all(|c| c.is_alphanumeric() || matches!(c, '.' | '-' | '_' | ':')) {
            return None;
        }
        Some(name.to_string())
    }

    fn parse_attrs(&mut self) -> Option<Vec<(String, String)>> {
        let mut attrs: Vec<(String, String)> = Vec::new();
        loop {
            self.skip_ws();
            if self.pos >= self.b.len() {
                return None;
            }
            if matches!(self.b[self.pos], b'/' | b'>') {
                return Some(attrs);
            }
            let name = self.parse_name()?;
            // 同名属性重复 → expat 报 "duplicate attribute"（ParseError 对位）
            if attrs.iter().any(|(k, _)| *k == name) {
                return None;
            }
            self.skip_ws();
            if self.pos >= self.b.len() || self.b[self.pos] != b'=' {
                return None;
            }
            self.pos += 1;
            self.skip_ws();
            if self.pos >= self.b.len() {
                return None;
            }
            let quote = self.b[self.pos];
            if quote != b'"' && quote != b'\'' {
                return None;
            }
            self.pos += 1;
            let start = self.pos;
            while self.pos < self.b.len() && self.b[self.pos] != quote {
                self.pos += 1;
            }
            if self.pos >= self.b.len() {
                return None;
            }
            let raw = &self.s[start..self.pos];
            self.pos += 1;
            let val = decode_entities(&normalize_cr(raw))?;
            attrs.push((name, val));
        }
    }

    fn parse_element(&mut self, depth: usize) -> Option<XmlElem> {
        if depth > MAX_XML_DEPTH {
            return None; // 超深嵌套按解析失败，防栈溢出
        }
        if self.pos >= self.b.len() || self.b[self.pos] != b'<' {
            return None;
        }
        self.pos += 1;
        let tag = self.parse_name()?;
        let attrs = self.parse_attrs()?;
        self.skip_ws();
        if self.pos >= self.b.len() {
            return None;
        }
        if self.starts_with("/>") {
            self.pos += 2;
            return Some(XmlElem {
                tag,
                attrs,
                text: String::new(),
                children: Vec::new(),
            });
        }
        if self.b[self.pos] != b'>' {
            return None;
        }
        self.pos += 1;
        let mut text = String::new();
        let mut children: Vec<XmlElem> = Vec::new();
        loop {
            // 文本 run（expat 语义：\r\n → \n 归一化 + 实体解码）
            let start = self.pos;
            while self.pos < self.b.len() && self.b[self.pos] != b'<' {
                self.pos += 1;
            }
            if self.pos >= self.b.len() {
                return None; // 未闭合
            }
            if children.is_empty() && self.pos > start {
                let raw = &self.s[start..self.pos];
                text.push_str(&decode_entities(&normalize_cr(raw))?);
            }
            if self.starts_with("</") {
                self.pos += 2;
                self.skip_ws();
                let name = self.parse_name()?;
                self.skip_ws();
                if self.pos >= self.b.len() || self.b[self.pos] != b'>' {
                    return None;
                }
                self.pos += 1;
                if name != tag {
                    return None; // 闭合标签不匹配
                }
                break;
            } else if self.starts_with("<!--") {
                self.skip_comment()?;
            } else if self.starts_with("<![CDATA[") {
                self.pos += 9;
                let end = self.s[self.pos..].find("]]>")? + self.pos;
                if children.is_empty() {
                    text.push_str(&normalize_cr(&self.s[self.pos..end]));
                }
                self.pos = end + 3;
            } else if self.starts_with("<?") {
                self.skip_pi()?;
            } else {
                children.push(self.parse_element(depth + 1)?);
            }
        }
        Some(XmlElem {
            tag,
            attrs,
            text,
            children,
        })
    }
}

/// XML 1.0 Char 合法范围（expat 一致）。
fn is_xml_char(c: char) -> bool {
    matches!(
        c as u32,
        0x9 | 0xA | 0xD | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF
    )
}

/// XML 文本/属性值的 `\r\n`/`\r` → `\n` 归一化（expat 语义）。
fn normalize_cr(s: &str) -> String {
    if !s.contains('\r') {
        return s.to_string();
    }
    s.replace("\r\n", "\n").replace('\r', "\n")
}

/// 解码标准实体与数字实体；未知/未闭合实体 → None（expat 报 ParseError 对位）。
fn decode_entities(s: &str) -> Option<String> {
    if !s.contains('&') {
        return Some(s.to_string());
    }
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < s.len() {
        if s.as_bytes()[i] == b'&' {
            let end = s[i..].find(';')? + i;
            let ent = &s[i + 1..end];
            let decoded = match ent {
                "amp" => "&".to_string(),
                "lt" => "<".to_string(),
                "gt" => ">".to_string(),
                "quot" => "\"".to_string(),
                "apos" => "'".to_string(),
                _ if ent.len() > 2
                    && ent.starts_with("#x")
                    && ent.as_bytes()[2..].iter().all(|b| b.is_ascii_hexdigit()) =>
                {
                    let v = u32::from_str_radix(&ent[2..], 16).ok()?;
                    char::from_u32(v).filter(|c| is_xml_char(*c))?.to_string()
                }
                _ if ent.len() > 1
                    && ent.starts_with('#')
                    && ent.as_bytes()[1..].iter().all(|b| b.is_ascii_digit()) =>
                {
                    let v = ent[1..].parse::<u32>().ok()?;
                    char::from_u32(v).filter(|c| is_xml_char(*c))?.to_string()
                }
                _ => return None, // 未定义实体 → expat ParseError
            };
            out.push_str(&decoded);
            i = end + 1;
        } else {
            let ch = s[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Some(out)
}

/// Python 对位 `ET.fromstring(data)`（尾部注释/PI 允许，其余尾随内容为 ParseError；BOM 剥除对位）。
fn parse_xml_root(s: &str) -> Option<XmlElem> {
    let s = s.strip_prefix('\u{feff}').unwrap_or(s);
    if !s.chars().all(is_xml_char) {
        return None;
    }
    let mut p = XmlParser::new(s);
    p.skip_prolog();
    p.skip_ws();
    if p.pos >= p.b.len() {
        return None;
    }
    let root = p.parse_element(0)?;
    // 尾部仅允许空白/注释/PI（元素 → "junk after document element"）
    loop {
        p.skip_ws();
        if p.pos >= p.b.len() {
            return Some(root);
        }
        if p.starts_with("<!--") {
            p.skip_comment()?;
        } else if p.starts_with("<?") {
            p.skip_pi()?;
        } else {
            return None;
        }
    }
}

// ═══ 常量与工具 ════════════════════════════════════════════════

fn _norm(p: &str) -> String {
    normcase_normpath(p)
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// 收集路径涉及的 NFO：目录递归（跳过 _failed/_duplicates）；文件需为 .nfo 或视频（查同 stem 兄弟）。
fn _collect_nfo_files(path: &str) -> Vec<String> {
    let p = Path::new(path);
    if p.is_dir() {
        let base = py_basename(path).to_lowercase();
        if SKIP_DIRS.contains(&base.as_str()) {
            return Vec::new();
        }
        let mut out: Vec<String> = Vec::new();
        _walk_nfo(p, &mut out);
        return out;
    }
    if p.is_file() {
        let normalized = py_path_str(p);
        let suffix = p
            .extension()
            .map(|e| format!(".{}", e.to_string_lossy().to_lowercase()))
            .unwrap_or_default();
        if suffix == ".nfo" {
            return vec![normalized];
        }
        let sibling: PathBuf = p.with_extension("nfo");
        if sibling.is_file() {
            return vec![py_path_str(&sibling)];
        }
    }
    Vec::new()
}

fn py_basename(p: &str) -> String {
    if p.ends_with('\\') || p.ends_with('/') {
        return String::new();
    }
    Path::new(p)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// 目录递归收集 NFO（跳过 _failed/_duplicates；非 junction 符号链接目录不下钻）。
fn _walk_nfo(dir: &Path, out: &mut Vec<String>) {
    let Ok(read) = fs::read_dir(dir) else {
        return;
    };
    let mut dirs: Vec<String> = Vec::new();
    let mut files: Vec<String> = Vec::new();
    for entry in read.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_link = entry.file_type().map(|t| t.is_symlink()).unwrap_or(false);
        // CPython 3.14 os.walk：is_dir() 跟随链接（junction 按目录；断链按文件）
        let junction = is_link && is_junction(entry.path());
        let is_dir = if is_link {
            junction
                || fs::metadata(entry.path())
                    .map(|m| m.is_dir())
                    .unwrap_or(false)
        } else {
            entry.file_type().map(|t| t.is_dir()).unwrap_or(false)
        };
        if is_dir {
            if SKIP_DIRS.contains(&name.to_lowercase().as_str()) {
                continue; // dirnames 过滤
            }
            // 真符号链接目录不下钻（followlinks=False）；junction 不受此门限制
            if is_link && !junction {
                continue;
            }
            dirs.push(name);
        } else {
            files.push(name);
        }
    }
    dirs.sort();
    files.sort();
    for f in &files {
        if f.to_lowercase().ends_with(".nfo") {
            out.push(dir.join(f).to_string_lossy().into_owned());
        }
    }
    for d in &dirs {
        _walk_nfo(&dir.join(d), out);
    }
}

/// 目录内视频文件按 stem（小写）分组。
fn _stem_video_map(directory: &str) -> HashMap<String, Vec<String>> {
    let mut mapping: HashMap<String, Vec<String>> = HashMap::new();
    let Ok(read) = fs::read_dir(directory) else {
        return mapping;
    };
    let mut names: Vec<String> = read
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    for name in names {
        let full = Path::new(directory).join(&name);
        // Python: os.path.isfile(full) and is_video_file(full)
        if !full.is_file() || !is_video_file(full.to_string_lossy().as_ref()) {
            continue;
        }
        let stem = path_stem(&full).to_lowercase();
        mapping
            .entry(stem)
            .or_default()
            .push(full.to_string_lossy().into_owned());
    }
    mapping
}

// ═══ 标记解析 ══════════════════════════════════════════════════

struct MarkerInfo {
    status: String,
    processed_at: f64,
    thumb_time: String,
}

fn decode_utf16(bytes: &[u8], le: bool) -> Option<String> {
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let units: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|c| {
            if le {
                u16::from_le_bytes([c[0], c[1]])
            } else {
                u16::from_be_bytes([c[0], c[1]])
            }
        })
        .collect();
    String::from_utf16(&units).ok()
}

fn xml_decl_encoding(head: &str) -> Option<String> {
    let s = head.trim_start();
    let rest = s.strip_prefix("<?xml")?;
    let end = rest.find("?>")?;
    let decl = &rest[..end];
    let pos = decl.find("encoding")?;
    let after = decl[pos + "encoding".len()..].trim_start();
    let after = after.strip_prefix('=')?.trim_start();
    let quote = after.chars().next().filter(|&c| c == '"' || c == '\'')?;
    let rest = &after[1..];
    let qend = rest.find(quote)?;
    Some(rest[..qend].trim().to_ascii_lowercase())
}

fn decode_xml_bytes(data: &[u8]) -> Option<String> {
    if let Some(rest) = data.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return std::str::from_utf8(rest).ok().map(str::to_string);
    }
    if let Some(rest) = data.strip_prefix(&[0xFF, 0xFE]) {
        return decode_utf16(rest, true);
    }
    if let Some(rest) = data.strip_prefix(&[0xFE, 0xFF]) {
        return decode_utf16(rest, false);
    }
    if data.starts_with(&[0x3C, 0x00, 0x3F, 0x00]) {
        return decode_utf16(data, true);
    }
    if data.starts_with(&[0x00, 0x3C, 0x00, 0x3F]) {
        return decode_utf16(data, false);
    }
    let head = String::from_utf8_lossy(&data[..data.len().min(256)]);
    match xml_decl_encoding(&head).as_deref() {
        None | Some("utf-8" | "utf8" | "ascii" | "us-ascii") => {
            std::str::from_utf8(data).ok().map(str::to_string)
        }
        Some("iso-8859-1" | "latin-1" | "latin1") => {
            Some(data.iter().map(|&b| b as char).collect())
        }
        Some("utf-16" | "utf-16le") => decode_utf16(data, true),
        Some("utf-16be") => decode_utf16(data, false),
        Some(_) => None,
    }
}

/// 解析 hammy 标记块，返回 (标记字段, NFO root, UTF-8 XML)；无标记/解析失败/版本不符返回 None。
fn _parse_marker(nfo_path: &str) -> Option<(MarkerInfo, XmlElem, String)> {
    let data = fs::read(to_long_path(nfo_path)).ok()?;
    let text = decode_xml_bytes(&data)?;
    if !text.contains(MARKER_TAG) {
        return None;
    }
    let root = parse_xml_root(&text)?;
    let marker = root.find(MARKER_TAG)?;
    if marker.get("version") != MARKER_VERSION {
        return None;
    }
    let status = marker
        .findtext("status")
        .unwrap_or("")
        .trim()
        .to_lowercase();
    if status != "ok" && status != "skipped" {
        return None;
    }
    let processed_at = marker
        .findtext("processed_at")
        .and_then(|t| t.trim().parse::<f64>().ok())
        .unwrap_or_else(now_secs);
    let raw_thumb = marker
        .findtext("thumb_time")
        .unwrap_or("")
        .trim()
        .to_string();
    let thumb_time = if is_valid_thumb_time(&raw_thumb) {
        raw_thumb
    } else {
        String::new()
    };
    Some((
        MarkerInfo {
            status,
            processed_at,
            thumb_time,
        },
        root,
        text,
    ))
}

// ═══ 条目构建与缓存 ════════════════════════════════════════════

fn join_original_path(video_path: &str, original_name: &str) -> String {
    let parent = Path::new(video_path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new(""));
    py_path_str(&parent.join(original_name))
}

/// 由 NFO 标准元素 + 标记块重建 history 条目。
fn _build_entry(video_path: &str, marker: &MarkerInfo, root: &XmlElem, nfo_xml: &str) -> Value {
    // Python: (root.findtext("originaltitle") or "").strip()
    let original_name = root
        .findtext("originaltitle")
        .unwrap_or("")
        .trim()
        .to_string();
    let width = root
        .findtext("fileinfo/streamdetails/video/width")
        .unwrap_or("")
        .trim()
        .to_string();
    let height = root
        .findtext("fileinfo/streamdetails/video/height")
        .unwrap_or("")
        .trim()
        .to_string();
    // Python: int(float(root.findtext(...) or 0))，ValueError → 0（"inf" 微差：Python OverflowError、Rust 饱和）
    let duration: i64 = root
        .findtext("fileinfo/streamdetails/video/durationinseconds")
        .map(|t| t.trim())
        .filter(|t| !t.is_empty())
        .and_then(|t| t.parse::<f64>().ok())
        .map(|f| f as i64)
        .unwrap_or(0);
    // Python: os.path.getsize(to_long_path(video_path))，OSError → 0
    let size = fs::metadata(to_long_path(video_path))
        .map(|m| m.len())
        .unwrap_or(0);
    let resolution = if !width.is_empty() && !height.is_empty() {
        format!("{width}x{height}")
    } else {
        String::new()
    };
    // Python: [t.text.strip() for t in root.findall("tag") if t.text]
    let tags: Vec<Value> = root
        .findall("tag")
        .into_iter()
        .filter(|t| !t.text.is_empty())
        .map(|t| json!(t.text.trim()))
        .collect();
    // 键序契约：id → original_path → new_path → original_name → new_name →
    // status → title → plot → tags → info → processed_at（thumb_time 末尾追加）
    let mut entry = json!({
        "id": stable_id(video_path),
        "original_path": if original_name.is_empty() {
            Value::String(video_path.to_string())
        } else {
            json!(join_original_path(video_path, &original_name))
        },
        "new_path": video_path,
        "original_name": original_name,
        "new_name": file_name_of(video_path),
        "status": marker.status,
        "title": root.findtext("title").unwrap_or("").trim(),
        "plot": root.findtext("plot").unwrap_or("").trim(),
        "tags": tags,
        "info": {
            "duration": duration,
            "size": size,
            "resolution": resolution,
            "codec": root
                .findtext("fileinfo/streamdetails/video/codec")
                .unwrap_or("")
                .trim(),
        },
        "processed_at": serde_json::Number::from_f64(marker.processed_at)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        "nfo_xml": nfo_xml,
    });
    if !marker.thumb_time.is_empty() {
        // Python: entry["thumb_time"] = ...（新键追加到 dict 末尾）
        entry["thumb_time"] = json!(marker.thumb_time);
    }
    entry
}

fn file_name_of(p: &str) -> String {
    Path::new(p)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

// ═══ 导入 ══════════════════════════════════════════════════════

/// 扫描源路径，导入带标记的 NFO（返回键序：imported → skipped_dup → skipped_no_video → skipped_bad）。
pub fn import_from_sources(paths: &[String]) -> io::Result<Value> {
    let mut counts = json!({
        "imported": 0,
        "skipped_dup": 0,
        "skipped_no_video": 0,
        "skipped_bad": 0,
    });
    let mut known_ids: HashSet<String> = HashSet::new();
    let mut known_new_paths: HashSet<String> = HashSet::new();
    for (vid, _, _, new_p) in load_history_paths() {
        if !vid.is_empty() {
            known_ids.insert(vid);
        }
        if !new_p.is_empty() {
            known_new_paths.insert(_norm(&new_p));
        }
    }

    let mut bump = |key: &str| {
        let n = counts[key].as_i64().unwrap_or(0);
        counts[key] = json!(n + 1);
    };

    let mut stem_maps: HashMap<String, HashMap<String, Vec<String>>> = HashMap::new();
    for path in paths {
        for nfo_path in _collect_nfo_files(path) {
            let Some((marker, root, nfo_xml)) = _parse_marker(&nfo_path) else {
                bump("skipped_bad");
                continue;
            };
            let directory = Path::new(&nfo_path)
                .parent()
                .map(py_path_str)
                .unwrap_or_else(|| py_path_str(Path::new(&nfo_path)));
            let map = stem_maps
                .entry(directory.clone())
                .or_insert_with(|| _stem_video_map(&directory));
            let stem = path_stem(Path::new(&nfo_path)).to_lowercase();
            let candidates = map.get(&stem).cloned().unwrap_or_default();
            if candidates.len() != 1 {
                bump("skipped_no_video");
                continue;
            }
            let video_path = candidates.into_iter().next().expect("len == 1");
            let vid = stable_id(&video_path);
            if known_ids.contains(&vid) || known_new_paths.contains(&_norm(&video_path)) {
                bump("skipped_dup");
                continue;
            }
            let entry = _build_entry(&video_path, &marker, &root, &nfo_xml);
            append_history_entry(&entry)?;
            known_ids.insert(vid);
            known_new_paths.insert(_norm(&video_path));
            bump("imported");
        }
    }
    Ok(counts)
}

// ═══ 单元测试：仅覆盖不依赖 workspace root override 的纯函数与解析器 ══
// （触盘的导入测试在 tests/prompts_workspace_nfo_import_tests.rs 独立二进制串行运行。）

#[cfg(test)]
mod tests {
    use super::*;

    /// Python 测试对位 `_make_nfo_xml`：经 engine NFO writer 生成逐字节一致的 XML。
    fn make_nfo(
        dir: &Path,
        name: &str,
        status: &str,
        thumb_time: &str,
        original_name: &str,
    ) -> String {
        let mut info = json!({
            "duration": 120.0,
            "size": 1000,
            "video": {"codec": "h264", "width": 1280, "height": 720, "duration": 120.0},
        });
        if !thumb_time.is_empty() {
            info["thumb_time"] = json!(thumb_time);
        }
        let xml = hammy_engine::nfo::build_nfo_xml(
            "标题",
            "剧情",
            &["t1".to_string(), "t2".to_string()],
            &info,
            original_name,
            status,
        );
        assert!(!xml.is_empty(), "NFO 生成失败");
        let target = dir.join(name);
        hammy_engine::nfo::write_nfo_xml(target.to_string_lossy().as_ref(), &xml).unwrap();
        fs::read_to_string(to_long_path(&target)).unwrap()
    }

    fn temp_dir_for(tag: &str) -> PathBuf {
        let uniq = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let d = std::env::temp_dir().join(format!(
            "hammy_nfo_unit_{tag}_{}_{}",
            std::process::id(),
            uniq
        ));
        fs::create_dir_all(&d).unwrap();
        d
    }

    // ═══ TestNfoMarker 直译（经自写解析器；NFO 生成用 engine writer） ═══

    /// TestNfoMarker::test_marker_fields
    #[test]
    fn marker_fields() {
        let dir = temp_dir_for("marker");
        let xml = make_nfo(&dir, "video.nfo", "ok", "00:02:15", "原始.mp4");
        let root = parse_xml_root(&xml).expect("可解析");
        let hammy = root.find("hammy").expect("有 hammy 标记");
        assert_eq!(hammy.get("version"), "1");
        assert_eq!(hammy.findtext("status"), Some("ok"));
        assert!(hammy
            .findtext("processed_at")
            .unwrap()
            .parse::<f64>()
            .is_ok());
        assert_eq!(hammy.findtext("thumb_time"), Some("00:02:15"));
        let _ = fs::remove_dir_all(&dir);
    }

    /// TestNfoMarker::test_marker_no_thumb_time
    #[test]
    fn marker_no_thumb_time() {
        let dir = temp_dir_for("marker_no_tt");
        let xml = make_nfo(&dir, "video.nfo", "skipped", "", "原始.mp4");
        let root = parse_xml_root(&xml).expect("可解析");
        let hammy = root.find("hammy").expect("有 hammy 标记");
        assert_eq!(hammy.findtext("status"), Some("skipped"));
        assert!(hammy.find("thumb_time").is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    /// thumb_time 校验：\d{1,3}:\d{2}:\d{2}。
    #[test]
    fn thumb_time_validation() {
        assert!(is_valid_thumb_time("00:12:34"));
        assert!(is_valid_thumb_time("1:23:45"));
        assert!(is_valid_thumb_time("123:45:67"));
        assert!(!is_valid_thumb_time("1234:45:67"));
        assert!(!is_valid_thumb_time("0:1:2"));
        assert!(!is_valid_thumb_time("00:12:34 "));
        assert!(!is_valid_thumb_time("aa:12:34"));
        assert!(!is_valid_thumb_time(""));
    }

    /// XML 解析器：实体解码 / 属性 / CDATA / 注释 / 闭合不匹配。
    #[test]
    fn xml_parser_basics() {
        // 实体解码 + 属性 + findtext
        let root = parse_xml_root(
            "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<movie><title>a&amp;b&lt;c</title><hammy version=\"1\"><status>ok</status></hammy></movie>",
        )
        .unwrap();
        assert_eq!(root.findtext("title"), Some("a&b<c"));
        assert_eq!(root.find("hammy").unwrap().get("version"), "1");
        // 注释与 CDATA
        let root = parse_xml_root(
            "<!-- 前 注释 --><movie><!-- inner --><title><![CDATA[<raw>]]></title></movie><!-- 尾 -->",
        )
        .unwrap();
        assert_eq!(root.findtext("title"), Some("<raw>"));
        // 闭合不匹配 / 尾随元素 / 未闭合
        assert!(parse_xml_root("<movie></tvshow>").is_none());
        assert!(parse_xml_root("<movie/><movie/>").is_none());
        assert!(parse_xml_root("<movie>").is_none());
        assert!(parse_xml_root("plain text").is_none());
        // 未知实体 → 解析失败
        assert!(parse_xml_root("<movie><title>&nbsp;</title></movie>").is_none());
        // 数字实体
        let root = parse_xml_root("<movie><title>&#x4F60;&#22909;</title></movie>").unwrap();
        assert_eq!(root.findtext("title"), Some("你好"));
        // DOCTYPE（含内部子集）
        let root = parse_xml_root(
            "<!DOCTYPE movie [<!ELEMENT title (#PCDATA)>]><movie><title>t</title></movie>",
        )
        .unwrap();
        assert_eq!(root.findtext("title"), Some("t"));
    }

    /// UTF-8 BOM：expat 识别并剥除，可正常解析。
    #[test]
    fn xml_bom_stripped() {
        let root = parse_xml_root("\u{feff}<movie><title>t</title></movie>").unwrap();
        assert_eq!(root.findtext("title"), Some("t"));
    }

    /// CDATA 内换行同样归一（expat 语义）；非法元素名按解析失败。
    #[test]
    fn xml_cdata_and_name_strictness() {
        let root = parse_xml_root("<movie><title><![CDATA[a\r\nb]]></title></movie>").unwrap();
        assert_eq!(root.findtext("title"), Some("a\nb"));
        assert!(parse_xml_root("<1movie/>").is_none());
    }

    /// 超深嵌套按解析失败处理，不栈溢出。
    #[test]
    fn xml_depth_limit() {
        let mut s = String::new();
        for _ in 0..200 {
            s.push_str("<a>");
        }
        s.push('x');
        for _ in 0..200 {
            s.push_str("</a>");
        }
        assert!(parse_xml_root(&s).is_none());
    }

    /// 同名属性重复 → expat 报 ParseError（对位为解析失败）。
    #[test]
    fn xml_duplicate_attr_rejected() {
        assert!(parse_xml_root("<m a=\"1\" a=\"2\"/>").is_none());
    }

    #[test]
    fn join_original_path_cases() {
        assert_eq!(
            join_original_path("X:/media/sub/new.mp4", "orig.mp4"),
            "X:\\media\\sub\\orig.mp4"
        );
        assert_eq!(join_original_path("new.mp4", "orig.mp4"), "orig.mp4");
    }

    #[test]
    fn py_basename_python_reference() {
        assert_eq!(py_basename("C:/foo/_failed/"), "");
        assert_eq!(py_basename("C:/foo/_failed"), "_failed");
        assert_eq!(py_basename("C:"), "");
        assert_eq!(py_basename("C:/"), "");
    }
}
