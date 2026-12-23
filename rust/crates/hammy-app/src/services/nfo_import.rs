//! nfo_import — 添加源时扫描带 hammy 标记的 NFO，重建 history 与 NFO 缓存
//!（Python `gui_app/nfo_import.py` 对位；自写 NFO 子集 XML 解析器，按 XML 声明编码解码）。

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use hammy_engine::collector::is_video_file;
use hammy_engine::naming::path_stem;
use hammy_engine::utils::{is_junction, normcase_normpath, py_decimal, py_path_str, to_long_path};

use crate::services::workspace_paths::stable_id;
use crate::services::workspace_store::{append_history_entry, load_history_paths};

pub const MARKER_TAG: &str = "hammy";
pub const MARKER_VERSION: &str = "1";
const _SKIP_DIRS: [&str; 2] = ["_failed", "_duplicates"];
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

/// Python 对位 `_THUMB_TIME_RE.fullmatch(thumb_time)`（r"\d{1,3}:\d{2}:\d{2}"）。
fn _thumb_time_valid(s: &str) -> bool {
    let parts: Vec<&str> = s.split(':').collect();
    if parts.len() != 3 {
        return false;
    }
    // 位数精确的全数字段（\d{n}）
    let is_digits = |seg: &str, count: usize| -> bool {
        seg.chars().all(|c| py_decimal(c).is_some()) && seg.chars().count() == count
    };
    (is_digits(parts[0], 1) || is_digits(parts[0], 2) || is_digits(parts[0], 3))
        && is_digits(parts[1], 2)
        && is_digits(parts[2], 2)
}

// ═══ NFO 收集 ══════════════════════════════════════════════════

/// Python 对位 `os.path.basename`（ntpath；尾分隔符 → 空串，与 `Path::file_name` 不同）。
fn py_basename(p: &str) -> String {
    if p.ends_with('\\') || p.ends_with('/') {
        return String::new();
    }
    Path::new(p)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// 收集路径涉及的 NFO：目录递归（跳过 _failed/_duplicates）；文件需为 .nfo 或视频（查同 stem 兄弟）。
fn _collect_nfo_files(path: &str) -> Vec<String> {
    let p = Path::new(path);
    if p.is_dir() {
        // Python: 根目录自身名为 _failed/_duplicates 时直接返回空（尾分隔符 basename 为空串，不命中）
        let base = py_basename(path).to_lowercase();
        if _SKIP_DIRS.contains(&base.as_str()) {
            return Vec::new();
        }
        let mut out: Vec<String> = Vec::new();
        _walk_nfo(p, &mut out);
        return out;
    }
    if p.is_file() {
        // Python 对位 `p = Path(path)`：str(p) 归一分隔符（正斜杠→反斜杠）
        let normalized = crate::services::llama_cpp::py_path_str(p);
        // Python: p.suffix.lower() == ".nfo"
        let suffix = p
            .extension()
            .map(|e| format!(".{}", e.to_string_lossy().to_lowercase()))
            .unwrap_or_default();
        if suffix == ".nfo" {
            return vec![normalized];
        }
        // Python: sibling = p.with_suffix(".nfo")；存在才收集
        let sibling: PathBuf = p.with_extension("nfo");
        if sibling.is_file() {
            return vec![crate::services::llama_cpp::py_path_str(&sibling)];
        }
    }
    Vec::new()
}

/// Python 对位 `os.walk`（topdown、两层各自排序、子目录大小写不敏感过滤；链接目录归 dirs 但不下钻）。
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
            if _SKIP_DIRS.contains(&name.to_lowercase().as_str()) {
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

// ═══ NFO 字节解码（按 XML 声明编码） ════════════════════════════

/// 提取 XML prolog 声明的编码；无声明返回 None（expat 默认 UTF-8）。
fn declared_encoding(data: &[u8]) -> Option<String> {
    if !data.starts_with(b"<?xml") {
        return None;
    }
    let end = data.windows(2).position(|w| w == b"?>")?;
    let prolog = &data[..end];
    let key = b"encoding"; // 键名大小写敏感（对位 expat）
    let mut i = 0usize;
    loop {
        let pos = prolog[i..].windows(key.len()).position(|w| w == key)?;
        let mut j = i + pos + key.len();
        while j < prolog.len() && prolog[j].is_ascii_whitespace() {
            j += 1;
        }
        if j < prolog.len() && prolog[j] == b'=' {
            j += 1;
            while j < prolog.len() && prolog[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < prolog.len() && (prolog[j] == b'"' || prolog[j] == b'\'') {
                let q = prolog[j];
                let start = j + 1;
                let close = prolog[start..].iter().position(|&b| b == q)?;
                let val = std::str::from_utf8(&prolog[start..start + close]).ok()?;
                return Some(val.to_lowercase());
            }
        }
        i += 1;
    }
}

/// XML 声明编码别名 → 规范名（Python codecs 常用别名子集）。
fn canonical_encoding(name: &str) -> String {
    match name.replace('_', "-").as_str() {
        "utf8" | "utf-8-sig" | "utf8-sig" | "utf" | "u8" | "cp65001" | "utf8-ucs2"
        | "utf8-ucs4" => "utf-8",
        "ascii" | "us-ascii" | "us" | "646" | "cp367" | "ibm367" | "csascii" | "iso-ir-6"
        | "iso646-us" | "ansi-x3.4-1968" | "ansi-x3-4-1968" | "ansi-x3.4-1986"
        | "iso-646.irv-1991" => "ascii",
        "latin1" | "latin-1" | "latin" | "iso8859-1" | "iso-8859-1" | "iso-8859-1-1987"
        | "iso-ir-100" | "cp819" | "ibm819" | "l1" | "8859" | "iso8859" | "csisolatin1" => {
            "iso-8859-1"
        }
        "cp437" | "ibm437" | "437" | "cspc8codepage437" => "cp437",
        "cp874" | "iso-8859-11" | "iso8859-11" | "iso-8859-11-2001" | "tis-620" | "tis620"
        | "874" | "ms874" | "thai" => "windows-874",
        "cp1250" | "1250" => "windows-1250",
        "cp1251" | "1251" => "windows-1251",
        "cp1252" | "1252" => "windows-1252",
        "cp1253" | "1253" => "windows-1253",
        "cp1254" | "1254" => "windows-1254",
        "cp1255" | "1255" => "windows-1255",
        "cp1256" | "1256" => "windows-1256",
        "cp1257" | "1257" => "windows-1257",
        "cp1258" | "1258" => "windows-1258",
        "koi8" | "koi8r" | "koi8-r" | "cskoi8r" => "koi8-r",
        "koi8u" | "koi8-u" => "koi8-u",
        "cp866" | "866" | "csibm866" => "ibm866",
        "latin2" | "l2" | "iso8859-2" | "csisolatin2" | "iso-8859-2-1987" | "iso-ir-101" => {
            "iso-8859-2"
        }
        "latin3" | "l3" | "iso8859-3" | "csisolatin3" | "iso-8859-3-1988" | "iso-ir-109" => {
            "iso-8859-3"
        }
        "latin4" | "l4" | "iso8859-4" | "csisolatin4" | "iso-8859-4-1988" | "iso-ir-110" => {
            "iso-8859-4"
        }
        "iso8859-5" | "cyrillic" | "csisolatincyrillic" | "iso-8859-5-1988" | "iso-ir-144" => {
            "iso-8859-5"
        }
        "iso8859-6" | "arabic" | "asmo-708" | "csisolatinarabic" | "ecma-114"
        | "iso-8859-6-1987" | "iso-ir-127" => "iso-8859-6",
        "iso8859-7" | "greek" | "greek8" | "csisolatingreek" | "ecma-118" | "elot-928"
        | "iso-8859-7-1987" | "iso-ir-126" => "iso-8859-7",
        "iso8859-8" | "hebrew" | "csisolatinhebrew" | "iso-8859-8-1988" | "iso-8859-8-e"
        | "iso-8859-8-i" | "iso-ir-138" => "iso-8859-8",
        "latin5" | "l5" | "iso8859-9" | "csisolatin5" | "iso-8859-9-1989" | "iso-ir-148" => {
            "iso-8859-9"
        }
        "latin6" | "l6" | "iso8859-10" | "csisolatin6" | "iso-8859-10-1992" | "iso-ir-157" => {
            "iso-8859-10"
        }
        "latin7" | "l7" | "iso8859-13" => "iso-8859-13",
        "latin8" | "l8" | "iso8859-14" | "iso-celtic" | "iso-8859-14-1998" | "iso-ir-199" => {
            "iso-8859-14"
        }
        "latin9" | "l9" | "iso8859-15" => "iso-8859-15",
        "latin10" | "l10" | "iso8859-16" | "iso-8859-16-2001" | "iso-ir-226" => "iso-8859-16",
        "gb2312" | "2312" | "cp936" | "ms936" | "windows-936" | "x-gbk" | "936" | "chinese"
        | "csiso58gb231280" | "euc-cn" | "euccn" | "eucgb2312-cn" | "gb2312-1980" | "gb2312-80"
        | "iso-ir-58" | "x-mac-simp-chinese" => "gbk",
        "54936" | "gb18030-2000" => "gb18030",
        "big5-hkscs" | "cp950" | "x-x-big5" | "big5-tw" | "csbig5" | "x-mac-trad-chinese" => "big5",
        "sjis" | "windows-31j" | "cp932" | "ms932" | "x-sjis" | "shiftjis" | "csshiftjis"
        | "s-jis" | "x-mac-japanese" => "shift-jis",
        "eucjp" | "x-euc-jp" | "ujis" | "u-jis" => "euc-jp",
        "windows-949" | "cp949" | "ksc5601" | "ks-c-5601" | "euckr" | "korean"
        | "ks-c-5601-1987" | "ks-x-1001" | "cseuckr" | "ksx1001" | "x-mac-korean" => "euc-kr",
        "mac" | "mac-roman" | "macintosh" | "macroman" => "macintosh",
        "iso2022jp" | "csiso2022jp" => "iso-2022-jp",
        other => other,
    }
    .to_string()
}

/// CP437 高半区（0x80-0xFF）；encoding_rs 未收录 DOS 代码页。
const CP437_HIGH: [char; 128] = [
    'Ç', 'ü', 'é', 'â', 'ä', 'à', 'å', 'ç', 'ê', 'ë', 'è', 'ï', 'î', 'ì', 'Ä', 'Å', 'É', 'æ', 'Æ',
    'ô', 'ö', 'ò', 'û', 'ù', 'ÿ', 'Ö', 'Ü', '¢', '£', '¥', '₧', 'ƒ', 'á', 'í', 'ó', 'ú', 'ñ', 'Ñ',
    'ª', 'º', '¿', '⌐', '¬', '½', '¼', '¡', '«', '»', '░', '▒', '▓', '│', '┤', '╡', '╢', '╖', '╕',
    '╣', '║', '╗', '╝', '╜', '╛', '┐', '└', '┴', '┬', '├', '─', '┼', '╞', '╟', '╚', '╔', '╩', '╦',
    '╠', '═', '╬', '╧', '╨', '╤', '╥', '╙', '╘', '╒', '╓', '╫', '╪', '┘', '┌', '█', '▄', '▌', '▐',
    '▀', 'α', 'ß', 'Γ', 'π', 'Σ', 'σ', 'µ', 'τ', 'Φ', 'Θ', 'Ω', 'δ', '∞', 'φ', 'ε', '∩', '≡', '±',
    '≥', '≤', '⌠', '⌡', '÷', '≈', '°', '∙', '·', '√', 'ⁿ', '²', '■', '\u{a0}',
];

fn decode_cp437(data: &[u8]) -> String {
    data.iter()
        .map(|&b| {
            if b < 0x80 {
                b as char
            } else {
                CP437_HIGH[(b - 0x80) as usize]
            }
        })
        .collect()
}

/// 声明编码字节 → UTF-8 文本；无法解码返回 None（skipped_bad）。
fn decode_nfo_text(data: &[u8]) -> Option<String> {
    let data = data
        .strip_prefix([0xEF, 0xBB, 0xBF].as_slice())
        .unwrap_or(data);
    let declared = declared_encoding(data).unwrap_or_default();
    match canonical_encoding(&declared).as_str() {
        "" | "utf-8" => std::str::from_utf8(data).ok().map(Into::into),
        "ascii" => {
            if data.iter().all(|&b| b < 0x80) {
                Some(String::from_utf8_lossy(data).into_owned())
            } else {
                None
            }
        }
        "iso-8859-1" => Some(data.iter().map(|&b| b as char).collect()),
        "cp437" => Some(decode_cp437(data)),
        name => {
            let enc = match name {
                "windows-1252" => encoding_rs::WINDOWS_1252,
                "windows-1250" => encoding_rs::WINDOWS_1250,
                "windows-1251" => encoding_rs::WINDOWS_1251,
                "windows-1253" => encoding_rs::WINDOWS_1253,
                "windows-1254" => encoding_rs::WINDOWS_1254,
                "windows-1255" => encoding_rs::WINDOWS_1255,
                "windows-1256" => encoding_rs::WINDOWS_1256,
                "windows-1257" => encoding_rs::WINDOWS_1257,
                "windows-1258" => encoding_rs::WINDOWS_1258,
                "windows-874" => encoding_rs::WINDOWS_874,
                "koi8-r" => encoding_rs::KOI8_R,
                "koi8-u" => encoding_rs::KOI8_U,
                "iso-8859-2" => encoding_rs::ISO_8859_2,
                "iso-8859-3" => encoding_rs::ISO_8859_3,
                "iso-8859-4" => encoding_rs::ISO_8859_4,
                "iso-8859-5" => encoding_rs::ISO_8859_5,
                "iso-8859-6" => encoding_rs::ISO_8859_6,
                "iso-8859-7" => encoding_rs::ISO_8859_7,
                "iso-8859-8" => encoding_rs::ISO_8859_8,
                // encoding_rs 未收录 ISO-8859-9：WHATWG 同义归 windows-1254
                "iso-8859-9" => encoding_rs::WINDOWS_1254,
                "iso-8859-10" => encoding_rs::ISO_8859_10,
                "iso-8859-13" => encoding_rs::ISO_8859_13,
                "iso-8859-14" => encoding_rs::ISO_8859_14,
                "iso-8859-15" => encoding_rs::ISO_8859_15,
                "iso-8859-16" => encoding_rs::ISO_8859_16,
                "ibm866" => encoding_rs::IBM866,
                "gbk" => encoding_rs::GBK,
                "gb18030" => encoding_rs::GB18030,
                "big5" => encoding_rs::BIG5,
                "shift-jis" => encoding_rs::SHIFT_JIS,
                "euc-jp" => encoding_rs::EUC_JP,
                "euc-kr" => encoding_rs::EUC_KR,
                "macintosh" => encoding_rs::MACINTOSH,
                "iso-2022-jp" => encoding_rs::ISO_2022_JP,
                _ => return None,
            };
            let (text, had_errors) = enc.decode_without_bom_handling(data);
            if had_errors {
                None
            } else {
                Some(text.into_owned())
            }
        }
    }
}

// ═══ 标记解析 ══════════════════════════════════════════════════

/// hammy 标记块字段（Python 对位 dict {"status", "processed_at", "thumb_time"}）。
struct MarkerInfo {
    status: String,
    processed_at: f64,
    thumb_time: String,
}

/// 把 XML 声明中的 encoding="..." 统一替换为 encoding="utf-8"。
fn normalize_xml_decl_utf8(text: String) -> String {
    let trimmed = text.trim_start();
    if let Some(end) = trimmed.find("?>") {
        let decl = &trimmed[..end];
        let lower = decl.to_lowercase();
        if let Some(pos) = lower.find("encoding") {
            let after_key = &decl[pos + "encoding".len()..];
            let trimmed_eq = after_key.trim_start();
            if let Some(after_eq) = trimmed_eq.strip_prefix('=') {
                let after_ws = after_eq.trim_start();
                if let Some(q) = after_ws.chars().next().filter(|&c| c == '"' || c == '\'') {
                    if let Some(close) = after_ws[1..].find(q) {
                        let offset_start =
                            (trimmed.as_ptr() as usize - text.as_ptr() as usize)
                                + (after_ws.as_ptr() as usize - trimmed.as_ptr() as usize)
                                + 1;
                        let mut out = String::with_capacity(text.len());
                        out.push_str(&text[..offset_start]);
                        out.push_str("utf-8");
                        out.push_str(&text[offset_start + close..]);
                        return out;
                    }
                }
            }
        }
    }
    text
}

/// 解析 hammy 标记块，返回 (标记字段, NFO root, UTF-8 XML)；无标记/解析失败/版本不符返回 None。
fn _parse_marker(nfo_path: &str) -> Option<(MarkerInfo, XmlElem, String)> {
    let data = fs::read(to_long_path(nfo_path)).ok()?;
    // Python: if b"hammy" not in data: return None
    if !data
        .windows(MARKER_TAG.len())
        .any(|w| w == MARKER_TAG.as_bytes())
    {
        return None;
    }
    // ET.fromstring(bytes) 解码语义对位
    let text = normalize_xml_decl_utf8(decode_nfo_text(&data)?);
    let root = parse_xml_root(&text)?;
    let marker = root.find(MARKER_TAG)?;
    // Python: (marker_el.get("version") or "") != MARKER_VERSION
    if marker.get("version") != MARKER_VERSION {
        return None;
    }
    // Python: (marker_el.findtext("status") or "").strip().lower()
    let status = marker
        .findtext("status")
        .unwrap_or("")
        .trim()
        .to_lowercase();
    if status != "ok" && status != "skipped" {
        return None;
    }
    // Python: float(marker_el.findtext("processed_at") or "")，失败 → time.time()
    let processed_at = marker
        .findtext("processed_at")
        .and_then(|t| t.trim().parse::<f64>().ok())
        .unwrap_or_else(now_secs);
    // Python: thumb_time = (...).strip()；正则不符 → ""
    let raw_thumb = marker
        .findtext("thumb_time")
        .unwrap_or("")
        .trim()
        .to_string();
    let thumb_time = if _thumb_time_valid(&raw_thumb) {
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

/// Python 对位 `str(Path(parent) / name)`（PureWindowsPath 语义：分隔符统一 `\`、折叠空段与 `.`、全空 → "."）。
fn py_path_join(parent: &str, name: &str) -> String {
    let b = parent.as_bytes();
    let is_sep = |c: u8| c == b'\\' || c == b'/';
    // name 以 ≥2 个分隔符开头：pathlib 把 name 解析为绝对路径（父成分丢弃）；
    // 规则 = ntpath.splitroot（归一 / 后）+ pathlib 补根（真机 3.14 参考值见测试）
    let nb = name.as_bytes();
    if nb.len() >= 2 && is_sep(nb[0]) && is_sep(nb[1]) {
        let norm: Vec<u8> = nb
            .iter()
            .map(|&c| if c == b'/' { b'\\' } else { c })
            .collect();
        let find_from = |from: usize| {
            norm[from..]
                .iter()
                .position(|&c| c == b'\\')
                .map(|i| i + from)
        };
        // ntpath.splitroot UNC 段：share 结尾分隔符缺失 → 整串为 drive
        let (drv, tail_start, mut has_root) = match find_from(2).and_then(|i1| find_from(i1 + 1)) {
            Some(i2) => (name[..i2].replace('/', "\\"), i2 + 1, true),
            None => (name.replace('/', "\\"), nb.len(), false),
        };
        if !has_root {
            // pathlib _parse_path 补根判定
            let parts: Vec<&str> = drv.split('\\').collect();
            let patch = drv.starts_with('\\')
                && !drv.ends_with('\\')
                && ((parts.len() == 4 && parts[2].chars().any(|c| c != '?' && c != '.'))
                    || parts.len() == 6);
            if patch {
                has_root = true;
            }
        }
        let comps: Vec<&str> = name[tail_start..]
            .split(['\\', '/'])
            .filter(|s| !s.is_empty() && *s != ".")
            .collect();
        let mut out = drv;
        if has_root {
            out.push('\\');
        }
        out.push_str(&comps.join("\\"));
        return out;
    }
    let mut prefix = String::new();
    let mut has_root = false;
    let mut rest_start = 0usize;
    if b.len() >= 2 && b[1] == b':' && (b[0] as char).is_ascii_alphabetic() {
        // 盘符 X:
        prefix = parent[..2].to_string();
        rest_start = 2;
        if rest_start < b.len() && is_sep(b[rest_start]) {
            has_root = true;
            rest_start += 1;
        }
    } else if b.len() >= 2 && is_sep(b[0]) && is_sep(b[1]) && !(b.len() > 2 && is_sep(b[2])) {
        // UNC \\server\share（在归一副本上找边界，按原串切分后归一分隔符）
        let norm: Vec<u8> = b
            .iter()
            .map(|&c| if c == b'/' { b'\\' } else { c })
            .collect();
        let find_from = |from: usize| {
            norm[from..]
                .iter()
                .position(|&c| c == b'\\')
                .map(|i| i + from)
        };
        match find_from(2).and_then(|i1| find_from(i1 + 1).map(|i2| (i1, i2))) {
            Some((_, i2)) => {
                prefix = parent[..i2].replace('/', "\\");
                rest_start = i2;
                if rest_start < b.len() && is_sep(b[rest_start]) {
                    has_root = true;
                    rest_start += 1;
                }
            }
            // share 缺失 → 整串为前缀（Python str(Path('//server')) = '\\\\server'）
            None => {
                prefix = parent.replace('/', "\\");
                rest_start = b.len();
            }
        }
    }
    let mut comps: Vec<&str> = parent[rest_start..]
        .split(['\\', '/'])
        .filter(|s| !s.is_empty() && *s != ".")
        .collect();
    // name 以分隔符开头 → 带根（Python: Path('C:/a') / '\\x' → 'C:\\x'，
    // 父成分被丢弃、根保留）
    let name_rooted = name.starts_with('\\') || name.starts_with('/');
    if name_rooted {
        has_root = true;
        comps.clear();
    }
    for seg in name.split(['\\', '/']) {
        if !seg.is_empty() && seg != "." {
            comps.push(seg);
        }
    }
    if prefix.is_empty() && !has_root && comps.is_empty() {
        return ".".to_string();
    }
    let mut out = prefix;
    if has_root {
        out.push('\\');
    }
    out.push_str(&comps.join("\\"));
    out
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
            // Python: str(Path(video_path).parent / original_name)
            let parent = match Path::new(video_path).parent() {
                Some(p) if p.as_os_str().is_empty() => String::new(),
                Some(p) => p.to_string_lossy().into_owned(),
                // Python：根路径的 parent 为自身
                None => video_path.to_string(),
            };
            json!(py_path_join(&parent, &original_name))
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

    /// NFO 字节解码矩阵（Python `ET.fromstring(bytes)` 实测行为对位）。
    #[test]
    fn decode_nfo_text_encoding_matrix() {
        // GBK 声明：「中文测试」GBK = D6 D0 CE C4 B2 E2 CA D4
        let gbk_bytes: &[u8] = b"<?xml version=\"1.0\" encoding=\"gbk\"?><movie><title>\xd6\xd0\xce\xc4\xb2\xe2\xca\xd4</title></movie>";
        let text = decode_nfo_text(gbk_bytes).unwrap();
        assert!(text.contains("中文测试"), "GBK 声明应可解码: {text:?}");

        let gb2312: &[u8] = b"<?xml version=\"1.0\" encoding=\"gb2312\"?><movie><title>\xd6\xd0\xce\xc4</title></movie>";
        assert!(decode_nfo_text(gb2312).unwrap().contains("中文"));

        // Big5「中文」= A4 A4 A4 E5
        let big5: &[u8] = b"<?xml version=\"1.0\" encoding=\"big5\"?><movie><title>\xa4\xa4\xa4\xe5</title></movie>";
        assert!(decode_nfo_text(big5).unwrap().contains("中文"));

        let latin1: &[u8] =
            b"<?xml version=\"1.0\" encoding=\"iso-8859-1\"?><movie><title>caf\xe9</title></movie>";
        assert_eq!(
            decode_nfo_text(latin1).unwrap(),
            "<?xml version=\"1.0\" encoding=\"iso-8859-1\"?><movie><title>café</title></movie>"
        );

        // 别名归一：latin1 / utf-8-sig / cp874
        let latin1_alias: &[u8] =
            b"<?xml version=\"1.0\" encoding=\"latin1\"?><movie><title>caf\xe9</title></movie>";
        assert!(decode_nfo_text(latin1_alias).unwrap().contains("café"));

        let utf8_sig: &[u8] = b"<?xml version=\"1.0\" encoding=\"utf-8-sig\"?><movie><title>\xe4\xb8\xad</title></movie>";
        assert!(decode_nfo_text(utf8_sig).unwrap().contains('中'));

        let cp874: &[u8] =
            b"<?xml version=\"1.0\" encoding=\"cp874\"?><movie><title>\xa1</title></movie>";
        assert!(decode_nfo_text(cp874).unwrap().contains('ก'));

        // CP437 高半区单字节映射
        let cp437: &[u8] =
            b"<?xml version=\"1.0\" encoding=\"cp437\"?><movie><title>\x80\x81</title></movie>";
        assert!(decode_nfo_text(cp437).unwrap().contains("Çü"));

        // 无声明 + GBK 字节 → None
        let bare: &[u8] = b"<movie><title>\xd6\xd0\xce\xc4</title></movie>";
        assert!(decode_nfo_text(bare).is_none(), "无声明非 UTF-8 应失败");

        // 声明 utf-8 但字节是 GBK → None（不回退）
        let bad_utf8: &[u8] =
            b"<?xml version=\"1.0\" encoding=\"utf-8\"?><movie><title>\xd6\xd0</title></movie>";
        assert!(decode_nfo_text(bad_utf8).is_none());

        // 声明 us-ascii 但含高位字节 → None
        let bad_ascii: &[u8] =
            b"<?xml version=\"1.0\" encoding=\"us-ascii\"?><movie><title>caf\xe9</title></movie>";
        assert!(decode_nfo_text(bad_ascii).is_none());

        // 键名大小写敏感：大写 ENCODING 视为未声明
        let upper: &[u8] =
            b"<?xml version=\"1.0\" ENCODING=\"gbk\"?><movie><title>\xd6\xd0</title></movie>";
        assert!(decode_nfo_text(upper).is_none());

        // 编码名大小写不敏感
        let upper_val: &[u8] =
            b"<?xml version=\"1.0\" encoding=\"GBK\"?><movie><title>\xd6\xd0</title></movie>";
        assert!(decode_nfo_text(upper_val).unwrap().contains("中"));

        // 单引号声明
        let single: &[u8] =
            b"<?xml version='1.0' encoding='gbk'?><movie><title>\xd6\xd0</title></movie>";
        assert!(decode_nfo_text(single).unwrap().contains("中"));

        let trailing: &[u8] = b"<?xml version=\"1.0\" encoding=\"gbk\" standalone=\"yes\"?><movie><title>\xd6\xd0</title></movie>";
        assert!(decode_nfo_text(trailing).unwrap().contains("中"));

        // UTF-8 BOM 剥除
        let bom: &[u8] = b"\xef\xbb\xbf<?xml version=\"1.0\" encoding=\"gbk\"?><movie><title>\xd6\xd0</title></movie>";
        assert!(decode_nfo_text(bom).unwrap().contains("中"));

        let bom_utf8: &[u8] =
            b"\xef\xbb\xbf<?xml version=\"1.0\"?><movie><title>\xe4\xb8\xad</title></movie>";
        assert!(decode_nfo_text(bom_utf8).unwrap().contains('中'));

        // 未知编码名 → None
        let bogus: &[u8] =
            b"<?xml version=\"1.0\" encoding=\"notacodec\"?><movie><title>x</title></movie>";
        assert!(decode_nfo_text(bogus).is_none());

        // GBK 声明但截断双字节 → None
        let trunc: &[u8] =
            b"<?xml version=\"1.0\" encoding=\"gbk\"?><movie><title>\xd6</title></movie>";
        assert!(decode_nfo_text(trunc).is_none());
    }

    /// GBK 声明的 NFO 经 `_parse_marker` 完整路径。
    #[test]
    fn parse_marker_gbk_encoded_nfo() {
        let dir = temp_dir_for("gbk");
        let video = dir.join("video.mp4");
        fs::write(&video, b"x").unwrap();
        let xml: &[u8] = b"<?xml version=\"1.0\" encoding=\"gbk\"?>\n\
            <movie><hammy version=\"1\"><status>ok</status>\
            <processed_at>1700000000.0</processed_at><thumb_time>00:00:10</thumb_time></hammy>\
            <title>\xd6\xd0\xce\xc4\xb2\xe2\xca\xd4</title>\
            <originaltitle>\xd4\xad\xc3\xfb.mp4</originaltitle>\
            </movie>";
        let nfo = dir.join("video.nfo");
        fs::write(&nfo, xml).unwrap();
        let (marker, root, nfo_xml) =
            _parse_marker(&nfo.to_string_lossy()).expect("GBK NFO 应可解析");
        assert_eq!(marker.status, "ok");
        assert_eq!(marker.thumb_time, "00:00:10");
        assert!(nfo_xml.contains("encoding=\"utf-8\""));
        assert_eq!(root.findtext("title").unwrap(), "中文测试");
        let entry = _build_entry(&video.to_string_lossy(), &marker, &root, &nfo_xml);
        assert_eq!(entry["title"], json!("中文测试"));
        assert_eq!(entry["original_name"], json!("原名.mp4"));
        fs::remove_dir_all(&dir).ok();
    }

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

    /// thumb_time 正则校验：\d{1,3}:\d{2}:\d{2} fullmatch。
    #[test]
    fn thumb_time_validation() {
        assert!(_thumb_time_valid("00:12:34"));
        assert!(_thumb_time_valid("1:23:45"));
        assert!(_thumb_time_valid("123:45:67"));
        assert!(!_thumb_time_valid("1234:45:67")); // 4 位小时
        assert!(!_thumb_time_valid("0:1:2")); // 分秒必须两位
        assert!(!_thumb_time_valid("00:12:34 ")); // fullmatch（外部已 trim）
        assert!(!_thumb_time_valid("aa:12:34"));
        assert!(!_thumb_time_valid(""));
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

    /// Python 参考值（python 3.14 探针：`str(Path(parent) / name)`）。
    #[test]
    fn py_path_join_python_reference() {
        assert_eq!(py_path_join("", "orig.mp4"), "orig.mp4");
        assert_eq!(py_path_join(".", "o.mp4"), "o.mp4");
        assert_eq!(py_path_join("X:/a/./b/c", "o.mp4"), "X:\\a\\b\\c\\o.mp4");
        assert_eq!(
            py_path_join("X:/media/sub", "orig.mp4"),
            "X:\\media\\sub\\orig.mp4"
        );
        assert_eq!(py_path_join("C:/", "x.mp4"), "C:\\x.mp4");
        assert_eq!(py_path_join("C:", "x.mp4"), "C:x.mp4");
        assert_eq!(py_path_join("a", ".."), "a\\..");
        assert_eq!(py_path_join("C:/a", "\\x.mp4"), "C:\\x.mp4");
        // name 自带 UNC 前缀 → 绝对路径（父丢弃；python 3.14 真机参考值）
        assert_eq!(
            py_path_join("a", "//server/share/x"),
            "\\\\server\\share\\x"
        );
        // share 结尾分隔符缺失 → 整串为 drive + 补根判定（4 段形补尾 \）
        assert_eq!(py_path_join("C:/a", "//s/x.mp4"), "\\\\s\\x.mp4\\");
        assert_eq!(py_path_join("a", "//server/share"), "\\\\server\\share\\");
        assert_eq!(py_path_join("a", "//a//b/c"), "\\\\a\\\\b\\c");
        // server 缺失/纯分隔符串 → 不补根
        assert_eq!(py_path_join("a", "//s"), "\\\\s");
        assert_eq!(py_path_join("a", "///"), "\\\\\\");
        assert_eq!(py_path_join("a", "//"), "\\\\");
    }

    /// Python 参考值（os.path.basename）：路径以分隔符结尾 → 空串。
    #[test]
    fn py_basename_python_reference() {
        assert_eq!(py_basename("C:/foo/_failed/"), "");
        assert_eq!(py_basename("C:/foo/_failed"), "_failed");
        assert_eq!(py_basename("C:"), "");
        assert_eq!(py_basename("C:/"), "");
    }
}
