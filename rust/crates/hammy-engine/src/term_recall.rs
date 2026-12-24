//! 词条检索：on/enhanced 共用首轮字面召回；enhanced 追加第二轮纯向量召回（Python `batch_rename/term_recall.py` 对位）。

use std::collections::{BTreeMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::Serialize;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

use crate::subprocess::CancelFlag;
use crate::utils::{py_is_space, py_trim};

// ═══ 常量 ═══════════════════════════════════════════════════════

/// 段落连接符（Python 对位 `_FIELD_SEP = "\x00"`）。
const FIELD_SEP: &str = "\x00";

/// 全分组共用注入头（Python 对位 `_LITERAL_HEADER` 中/英）。
const LITERAL_HEADER_ZH: &str = "【词条参考】\n以下为词条库检索结果（前段为视觉模型高置信度识别项，后段为元数据匹配候选）。仅在画面或上下文明确印证时用于规范角色/IP/专名的中文写法；严禁硬塞无关词条：";
const LITERAL_HEADER_EN: &str = "[Term Reference]\nGlossary matches below (visual-model detections by confidence first, metadata matches second). Use only to standardize Simplified Chinese names for confirmed characters/IPs/proper nouns; never force irrelevant terms into output:";

/// Python 对位 `_CAND_HEADER` 中/英。
const CAND_HEADER_ZH: &str =
    "【词条参考·召回候选】\n以下为召回的候选词条（可能含无关噪音），仅作识别与中文专名标准化参考：";
const CAND_HEADER_EN: &str = "[Term Reference · Recalled Candidates]\nRetrieved candidate terms below (may include irrelevant noise); use strictly as reference for recognition and Chinese name standardization:";

/// Python 对位 `str(prompt_language or "").strip().lower() == "en"`。
fn norm_language(value: &str) -> &'static str {
    if value.trim().to_lowercase() == "en" {
        "en"
    } else {
        "zh"
    }
}

/// CJK 词边界字符类（Python 对位 `_CJK_CHARS`）：命中段两侧不得邻接这些字符。
fn is_cjk_boundary_char(c: char) -> bool {
    matches!(
        c,
        '\u{3040}'..='\u{30ff}'
            | '\u{3400}'..='\u{4dbf}'
            | '\u{4e00}'..='\u{9fff}'
            | '\u{f900}'..='\u{faff}'
            | '\u{3005}'
    )
}

// ═══ 数据类型 ═══════════════════════════════════════════════════

/// 词条库条目（字段序 keyword→description→related→group = Python dict 构造序，
/// `_items_hash` 按该序哈希）。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TagItem {
    pub keyword: String,
    pub description: String,
    pub related: String,
    pub group: String,
}

/// 向量检索单条命中（typed，替代 Python 后端返回 dict 的 int()/float() 歧义）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenseMatch {
    /// 词条库下标（items 顺序即 idx，词面/向量两路共用）
    pub idx: i64,
    /// 相似度得分
    pub score: f64,
}

/// dense（向量检索）后端错误（Python 对位：后端抛任意异常，recall 捕获后词面降级）。
#[derive(Debug, thiserror::Error)]
#[error("向量检索后端错误: {0}")]
pub struct DenseError(pub String);

/// dense（向量检索）后端协议（Python 对位：鸭子类型 dense 对象；失败 Err 由 [`TermRecall`] 统一降级词面）。
pub trait DenseProvider {
    /// 构建向量索引（items 顺序即 idx，词面/向量两路共用）。
    fn build_index(&mut self, items: &[TagItem]) -> Result<(), DenseError>;
    /// 按召回段落检索，返回至多 top_k 条命中（调用方还会按 vec_top_n 再截断）。
    fn search(
        &mut self,
        parts: &BTreeMap<String, String>,
        top_k: usize,
    ) -> Result<Vec<DenseMatch>, DenseError>;
}

/// 检索模式（Python 字符串 `"off" | "on" | "enhanced"`；非法值与空库统一落 Off）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// 不注入
    Off,
    /// 首轮字面召回注入（单轮）
    On,
    /// 字面注入 + 第二轮向量召回修订
    Enhanced,
}

impl Mode {
    /// Python 对位 `m = str(mode or "").strip().lower()`；非法值按 Off。
    fn parse(mode: &str) -> Mode {
        match mode.trim().to_lowercase().as_str() {
            "on" => Mode::On,
            "enhanced" => Mode::Enhanced,
            _ => Mode::Off,
        }
    }
}

/// 词面两级匹配等级（Python 对位 `_match` 返回的字符串 kind）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatchKind {
    Exact,
    Compact,
}

impl MatchKind {
    /// Python 对位 `KIND_SCORE = {"exact": 1.0, "compact": 0.9}`。
    fn score(self) -> f64 {
        match self {
            MatchKind::Exact => 1.0,
            MatchKind::Compact => 0.9,
        }
    }
}

// ═══ 文本归一化 ═════════════════════════════════════════════════

/// Python 对位 `_SEP_RE = re.compile(r"[\s_\-]+")` 的字符集（`\s` 多出 Rust 不含的 U+001C..U+001F）。
fn is_sep_char(c: char) -> bool {
    c == '_' || c == '-' || py_is_space(c)
}

/// 规范化：NFKC、小写、分隔符（空格/_/-）统一为单空格（Python `_norm` 对位）。
fn norm(s: &str) -> String {
    // Python 对位 `unicodedata.normalize("NFKC", str(s or "")).lower()`
    let lowered: String = s.nfkc().collect::<String>().to_lowercase();
    let mut out = String::with_capacity(lowered.len());
    let mut in_run = false;
    for c in lowered.chars() {
        if is_sep_char(c) {
            if !in_run {
                out.push(' ');
                in_run = true;
            }
        } else {
            in_run = false;
            out.push(c);
        }
    }
    // Python 对位 `.strip()`：sub 之后残留的空白只可能是单个 ' '，trim() 足够
    out.trim().to_string()
}

/// 紧凑规范化：去掉全部分隔符（Python `_compact` 对位；测试锚点，锁定与 [`compact_of_norm`] 输出逐位一致）。
#[cfg(test)]
fn compact(s: &str) -> String {
    let lowered: String = s.nfkc().collect::<String>().to_lowercase();
    lowered.chars().filter(|c| !is_sep_char(*c)).collect()
}

/// `compact(x)` 的免 NFKC 形态：norm 输出里分隔符已折叠为单空格，filter 掉 ' ' 即等价（NFKC 幂等）。
fn compact_of_norm(normed: &str) -> String {
    normed.chars().filter(|c| *c != ' ').collect()
}

/// Python 对位 `_LATIN_RE.search(norm)`：norm 中存在 [a-z0-9] 字符。
fn has_latin(s: &str) -> bool {
    s.chars()
        .any(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
}

/// 条目列表 → 提示词段落（- 关键词：描述；不含关联词）。Python 对位 `build_section`。
pub fn build_section(items: &[TagItem], header: &str) -> String {
    let mut lines = vec![header.to_string()];
    for it in items {
        // Python 对位 `f"- {it['keyword']}：{desc}" if desc else f"- {it['keyword']}"`（全角冒号）
        if it.description.is_empty() {
            lines.push(format!("- {}", it.keyword));
        } else {
            lines.push(format!("- {}：{}", it.keyword, it.description));
        }
    }
    lines.join("\n")
}

// ═══ 匹配索引 ═══════════════════════════════════════════════════

/// 精确匹配档位（Python `_Target.exact_re` 的手写扫描化）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExactKind {
    /// `(?<![a-z0-9])pat(?![a-z0-9])`（含拉丁字符的目标）
    LatinBoundary,
    /// `(?<![CJK])pat(?![CJK])`（纯 CJK 目标一律走词边界）
    CjkBoundary,
}

/// 单个匹配目标（关键词或单个关联词）的预计算匹配数据；Python 对位 `_Target`（手写扫描免 fancy-regex 编译）。
struct Target {
    norm: String,
    compact: String,
    /// flex 匹配用的模式字符序列（= compact 字符，构建期预存免热路径分配）
    compact_chars: Vec<char>,
    exact_kind: ExactKind,
}

/// 单个词条的预计算匹配索引；Python 对位 `_Entry`。
struct Entry {
    idx: usize,
    item: TagItem,
    targets: Vec<Target>,
}

impl Entry {
    fn new(idx: usize, item: &TagItem) -> Entry {
        // Python 对位 `for text in (item["keyword"], item.get("related", ""))`
        let texts: Vec<&str> = vec![item.keyword.as_str(), item.related.as_str()];

        let mut targets = Vec::with_capacity(texts.len());
        for text in texts {
            let norm = norm(text);
            if norm.is_empty() {
                continue;
            }
            // Python 对位 `if _LATIN_RE.search(norm):` → 拉丁边界 + flex 紧凑；else → CJK 词边界（compact 置空）
            let (comp, exact_kind) = if has_latin(&norm) {
                (compact_of_norm(&norm), ExactKind::LatinBoundary)
            } else {
                (String::new(), ExactKind::CjkBoundary)
            };
            let compact_chars = comp.chars().collect();
            targets.push(Target {
                norm,
                compact: comp,
                compact_chars,
                exact_kind,
            });
        }
        Entry {
            idx,
            item: item.clone(),
            targets,
        }
    }
}

/// [a-z0-9] 字符判定（flex 边界复核用；exact 走字节版）。
fn is_alnum_byte(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit()
}

/// Python 对位 `(?<![a-z0-9])<pat>(?![a-z0-9])` 的 search：子串定位 + 首尾边界复核（[a-z0-9] 全单字节）；首处边界不满足继续找下一处（与正则 search 一致）。
fn exact_hit(hay: &str, pat: &str) -> bool {
    let hb = hay.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = hay[from..].find(pat) {
        let s = from + rel;
        let e = s + pat.len();
        let before_ok = s == 0 || !is_alnum_byte(hb[s - 1]);
        let after_ok = e == hb.len() || !is_alnum_byte(hb[e]);
        if before_ok && after_ok {
            return true;
        }
        // 推进一个 pat 首字符宽度（保证 from 始终落在字符边界上）
        from = s + pat.chars().next().unwrap().len_utf8();
    }
    false
}

/// Python 对位 flex 正则 `(?<![a-z0-9])c1[\s_-]*c2…cn(?![a-z0-9])` 的 search（线性扫描与正则回溯逐例等价）。
fn flex_hit(chars: &[char], pat: &[char]) -> bool {
    let n = chars.len();
    for (i, &c) in chars.iter().enumerate() {
        if c != pat[0] {
            continue;
        }
        // lookbehind：前邻不得为 [a-z0-9]（非 ASCII 字符不可能命中该类）
        if i > 0 {
            let prev = chars[i - 1];
            if prev.is_ascii() && is_alnum_byte(prev as u8) {
                continue;
            }
        }
        let mut pos = i + 1; // 已消费 pat[0]
        let mut k = 1;
        let mut ok = true;
        while k < pat.len() {
            // 跳过 [\s_-]* 间隙
            while pos < n && is_sep_char(chars[pos]) {
                pos += 1;
            }
            if pos >= n || chars[pos] != pat[k] {
                ok = false;
                break;
            }
            pos += 1;
            k += 1;
        }
        if !ok {
            continue;
        }
        // lookahead：尾后一字符不得为 [a-z0-9]
        if pos < n {
            let next = chars[pos];
            if next.is_ascii() && is_alnum_byte(next as u8) {
                continue;
            }
        }
        return true;
    }
    false
}

/// Python 对位 `(?<![CJK_CHARS])<pat>(?![CJK_CHARS])` 的 search：子串定位 + CJK 词边界复核（按完整字符判断）。
fn cjk_hit(hay: &str, pat: &str) -> bool {
    let mut from = 0usize;
    while let Some(rel) = hay[from..].find(pat) {
        let s = from + rel;
        let e = s + pat.len();
        let before_ok = s == 0
            || !hay[..s]
                .chars()
                .next_back()
                .is_some_and(is_cjk_boundary_char);
        let after_ok = e >= hay.len() || !hay[e..].chars().next().is_some_and(is_cjk_boundary_char);
        if before_ok && after_ok {
            return true;
        }
        // 推进一个 pat 首字符宽度（保证 from 始终落在字符边界上）
        from = s + pat.chars().next().unwrap().len_utf8();
    }
    false
}

/// 任一匹配目标两级命中即召回：精确 → 紧凑（Python `TermRecall._match` 对位）。
fn match_entry(e: &Entry, hay_n: &str, hay_c: &str, hay_chars: &[char]) -> Option<MatchKind> {
    for t in &e.targets {
        // Python 对位 `t.norm in hay_n and (t.exact_re is None or t.exact_re.search(hay_n))`
        let exact = match t.exact_kind {
            ExactKind::LatinBoundary => exact_hit(hay_n, &t.norm),
            ExactKind::CjkBoundary => cjk_hit(hay_n, &t.norm),
        };
        if exact {
            return Some(MatchKind::Exact);
        }
        if !t.compact.is_empty()
            && hay_c.contains(&t.compact)
            && flex_hit(hay_chars, &t.compact_chars)
        {
            return Some(MatchKind::Compact);
        }
    }
    None
}

// ═══ JSON 清洗（Python __init__ 的 isinstance 过滤对位） ════════

/// Python 对位 `str(v or "")`（假值→""、true→"True"、数字→str 形式）。
fn py_truthy_str(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => String::new(),
        Value::Number(n) => {
            let falsy = n.as_i64() == Some(0) || n.as_f64().is_some_and(|f| f == 0.0);
            if falsy { String::new() } else { n.to_string() }
        }
        Value::String(s) => s.clone(),
        Value::Array(a) if a.is_empty() => String::new(),
        Value::Object(o) if o.is_empty() => String::new(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// Python 对位 `__init__` 的 isinstance 过滤：items 非 list → 空库；元素非 dict 跳过；keyword 为 `str(it.get("keyword", "") or "").strip()` 空则跳过。
fn items_from_json(items: &Value) -> Vec<TagItem> {
    let mut out = Vec::new();
    let Value::Array(list) = items else {
        return out; // Python 对位 `isinstance(items, list)` 不过 → 空库
    };
    for it in list {
        let Value::Object(map) = it else {
            continue; // 非 dict 跳过
        };
        // Python 对位 `kw = str(it.get("keyword", "") or "").strip()`；空则跳过
        let kw_raw = py_truthy_str(map.get("keyword").unwrap_or(&Value::Null));
        let kw = py_trim(&kw_raw);
        if kw.is_empty() {
            continue;
        }
        let description = map.get("description").unwrap_or(&Value::Null);
        let related = map.get("related").unwrap_or(&Value::Null);
        let group = map.get("group").unwrap_or(&Value::Null);
        out.push(TagItem {
            keyword: kw.to_string(),
            description: py_trim(&py_truthy_str(description)).to_string(),
            related: py_trim(&py_truthy_str(related)).to_string(),
            group: py_trim(&py_truthy_str(group)).to_string(),
        });
    }
    out
}

/// Python 对位 `_FIELD_SEP.join(v for v in parts.values() if v)`（空串为假值，剔除）。
fn join_parts(parts: &BTreeMap<String, String>) -> String {
    let vals: Vec<&str> = parts
        .values()
        .map(String::as_str)
        .filter(|v| !v.is_empty())
        .collect();
    vals.join(FIELD_SEP)
}

// ═══ TermRecall ══════════════════════════════════════════════════

/// dense 后端槽位：Python 对位 `self.dense` + `_dense_built` 标志
/// （双检锁的两半收存在同一把 Mutex 后面）。
struct DenseState {
    /// Python 对位 `self.dense`；构建失败后置 None（Python `self.dense = None`）
    provider: Option<Box<dyn DenseProvider + Send>>,
    /// Python 对位 `_dense_built`：构建成功后置 true
    built: bool,
}

/// 词条检索提供方：首轮字面召回注入（on/enhanced）+ enhanced 第二轮纯向量召回（Python 对位 `TermRecall`）。
pub struct TermRecall {
    /// 清洗后条目数（Python 对位 `self.total_items`）
    pub total_items: usize,
    /// 清洗后条目（Python 对位 `self.items`）
    pub items: Vec<TagItem>,
    /// 词面候选上限（Python 对位 `self.top_k`，已按 `max(1, int(top_k or 40))` 钳制）
    pub top_k: usize,
    /// Python 对位 `self.mode`：非法值/空库一律 Off
    pub mode: Mode,
    /// 向量命中得分阈值（Python 对位 `self.vec_threshold`，已钳制 [0,1]，None→0.45）
    vec_threshold: f64,
    /// 向量候选上限（Python 对位 `self.vec_top_n`，已钳制 ≥1）
    vec_top_n: usize,
    /// Python 对位 `self.dense` + `_dense_built`/`_dense_lock`
    dense: Mutex<DenseState>,
    /// provider 是否存在（无锁快查，避免 has_dense 等 build_index）
    dense_present: AtomicBool,
    /// on/enhanced 的预计算匹配索引（Python 对位 `self._entries`）
    entries: Vec<Entry>,
    /// 提示词语言 zh/en（Python 对位 `self.prompt_language`）
    prompt_language: &'static str,
}

impl TermRecall {
    /// 类型化构造入口：字段视为已清洗（JSON 输入请走 [`TermRecall::from_json`]）；非法 mode 按 off。
    pub fn new(
        items: Vec<TagItem>,
        top_k: usize,
        dense: Option<Box<dyn DenseProvider + Send>>,
        vec_threshold: Option<f64>,
        vec_top_n: usize,
        mode: &str,
    ) -> Self {
        Self::build(items, top_k, dense, vec_threshold, vec_top_n, mode)
    }

    /// JSON 构造入口，逐行对位 Python `__init__` 的 isinstance 过滤（见 `items_from_json`）。
    pub fn from_json(
        items: &serde_json::Value,
        top_k: usize,
        dense: Option<Box<dyn DenseProvider + Send>>,
        vec_threshold: Option<f64>,
        vec_top_n: usize,
        mode: &str,
    ) -> Self {
        Self::build(
            items_from_json(items),
            top_k,
            dense,
            vec_threshold,
            vec_top_n,
            mode,
        )
    }

    fn build(
        items: Vec<TagItem>,
        top_k: usize,
        dense: Option<Box<dyn DenseProvider + Send>>,
        vec_threshold: Option<f64>,
        vec_top_n: usize,
        mode: &str,
    ) -> Self {
        let total_items = items.len();
        // Python 对位 `self.top_k = max(1, int(top_k or 40))`：0 为假值 → 40
        let top_k = top_k.max(1);
        // Python 对位 `self.vec_top_n = max(1, int(vec_top_n or 0))`：0 → 1（or 默认与 top_k 不同）
        let vec_top_n = vec_top_n.max(1);
        // Python 对位 `max(0.0, min(1.0, ...))`（微差：NaN → Python 1.0、Rust 保持；serde_json 表达不了 NaN）
        let vec_threshold = vec_threshold.unwrap_or(0.45).clamp(0.0, 1.0);
        // Python 对位 `m in ("off","on","enhanced") and self.total_items > 0`：空库一律不注入
        let mode = if total_items > 0 {
            Mode::parse(mode)
        } else {
            Mode::Off
        };
        let entries = if matches!(mode, Mode::On | Mode::Enhanced) {
            items
                .iter()
                .enumerate()
                // Python 对位 `_Entry(i, it)`
                .map(|(i, it)| Entry::new(i, it))
                .collect()
        } else {
            Vec::new()
        };
        let dense_present = dense.is_some();
        TermRecall {
            total_items,
            items,
            top_k,
            mode,
            vec_threshold,
            vec_top_n,
            dense: Mutex::new(DenseState {
                provider: dense,
                built: false,
            }),
            dense_present: AtomicBool::new(dense_present),
            entries,
            prompt_language: "zh",
        }
    }

    /// 设置提示词语言（Python `TermRecall(..., prompt_language=...)` 对位）。
    pub fn with_prompt_language(mut self, prompt_language: &str) -> Self {
        self.prompt_language = norm_language(prompt_language);
        self
    }

    /// enhanced 档两轮生效的前提：向量后端存在（Python `has_dense` property）。
    pub fn has_dense(&self) -> bool {
        self.mode == Mode::Enhanced && self.dense_present.load(Ordering::SeqCst)
    }

    /// 首轮字面召回（关键词+关联词两级匹配，top_k 截断）；Python 对位 `recall_literal(parts)`。
    ///
    /// 入参 BTreeMap 序 ≠ Python dict 插入序，但 \x00 连接的段内匹配使顺序不影响结果。
    pub fn recall_literal(&self, parts: &BTreeMap<String, String>) -> Vec<TagItem> {
        if !matches!(self.mode, Mode::On | Mode::Enhanced) || self.entries.is_empty() {
            return Vec::new();
        }
        let hay_n = norm(&join_parts(parts));
        let hay_c = compact_of_norm(&hay_n);
        let hay_chars: Vec<char> = hay_n.chars().collect();

        let mut hits: Vec<(f64, usize, &Entry)> = Vec::new();
        for e in &self.entries {
            if let Some(kind) = match_entry(e, &hay_n, &hay_c, &hay_chars) {
                hits.push((kind.score(), e.idx, e));
            }
        }
        // Python 对位 `hits.sort(key=lambda h: (-h[0], h[1]))`：得分降序，同分按 idx 升序
        hits.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        // Python 对位 `return [e.item for _, _, e in hits[: self.top_k]]`
        hits.iter()
            .take(self.top_k)
            .map(|h| h.2.item.clone())
            .collect()
    }

    /// tagger 角色/IP 置顶 + 字面召回 + tagger General 补足，共享 top_k 去重。
    pub fn merged_injection(
        &self,
        parts: &BTreeMap<String, String>,
        hits: &[TagItem],
        tail_hits: &[TagItem],
    ) -> (String, Vec<String>) {
        let mut items: Vec<TagItem> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for it in hits {
            if it.keyword.is_empty() || !seen.insert(it.keyword.clone()) {
                continue;
            }
            items.push(it.clone());
        }
        for it in self.recall_literal(parts) {
            if items.len() >= self.top_k {
                break;
            }
            if !seen.insert(it.keyword.clone()) {
                continue;
            }
            items.push(it);
        }
        if matches!(self.mode, Mode::On | Mode::Enhanced) {
            for it in tail_hits {
                if items.len() >= self.top_k {
                    break;
                }
                if it.keyword.is_empty() || !seen.insert(it.keyword.clone()) {
                    continue;
                }
                items.push(it.clone());
            }
        }
        if items.is_empty() {
            return (String::new(), Vec::new());
        }
        let keywords = items.iter().map(|it| it.keyword.clone()).collect();
        let header = if self.prompt_language == "en" {
            LITERAL_HEADER_EN
        } else {
            LITERAL_HEADER_ZH
        };
        (build_section(&items, header), keywords)
    }

    /// 第二轮纯向量召回：排除 exclude 关键词后取最多 vec_top_n 条；失败返回 []（跳过第二轮）；Python 对位 `recall_dense`。
    pub fn recall_dense(
        &self,
        parts: &BTreeMap<String, String>,
        exclude: &[String],
        stop: Option<&dyn CancelFlag>,
    ) -> Vec<TagItem> {
        if !self.has_dense() {
            return Vec::new();
        }
        // Python 对位 `try/except Exception: return []`：构建失败置空 provider（后续恒跳过）；搜索失败不动 provider，下轮重试
        // 超额取回：排除首轮命中后仍能补足 vec_top_n 条
        let searched = self.ensure_dense_built(stop).and_then(|()| {
            if let Some(s) = stop
                && s.is_cancelled()
            {
                return Err(DenseError("已取消".to_string()));
            }
            // 持锁搜索：并发 recall_dense 串行化，provider 不会被取空
            let mut st = self.dense.lock().unwrap_or_else(|p| p.into_inner());
            match st.provider.as_mut() {
                Some(p) => p.search(parts, self.vec_top_n + exclude.len()),
                None => Ok(Vec::new()),
            }
        });
        let vec = match searched {
            Ok(v) => v,
            Err(e) => {
                log::warn!("向量召回失败，沿用首轮结果: {e}");
                return Vec::new();
            }
        };
        let mut out: Vec<TagItem> = Vec::new();
        let mut seen: HashSet<&str> = exclude.iter().map(String::as_str).collect();
        for m in vec {
            if m.score < self.vec_threshold {
                continue;
            }
            if m.idx < 0 {
                continue;
            }
            let idx = m.idx as usize;
            if idx >= self.items.len() {
                continue;
            }
            let kw = self.items[idx].keyword.as_str();
            if seen.contains(kw) {
                continue;
            }
            seen.insert(kw);
            out.push(self.items[idx].clone());
            if out.len() >= self.vec_top_n {
                break;
            }
        }
        out
    }

    /// 预热：提前构建向量索引；Python 对位 `warmup_dense`（构建失败上抛，向量层已禁用）。
    pub fn warmup_dense(&self, stop: Option<&dyn CancelFlag>) -> Result<(), DenseError> {
        // Python 对位 `if self.dense is not None and self.mode == "enhanced"`
        if self.mode == Mode::Enhanced
            && self.has_dense()
            && let Err(e) = self.ensure_dense_built(stop)
        {
            // 停止路径静默（Python ensure 遇 stop 直接 return）
            if stop.is_some_and(|s| s.is_cancelled()) {
                return Ok(());
            }
            return Err(e);
        }
        Ok(())
    }

    /// Python 对位 `_ensure_dense_built`：惰性构建一次；持锁等待可被 stop 取消（0.2s 轮询）。
    fn ensure_dense_built(&self, stop: Option<&dyn CancelFlag>) -> Result<(), DenseError> {
        let mut st_guard = loop {
            if let Some(s) = stop
                && s.is_cancelled()
            {
                return Err(DenseError("已取消".to_string()));
            }
            match self.dense.try_lock() {
                Ok(g) => break g,
                Err(std::sync::TryLockError::Poisoned(p)) => break p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    std::thread::sleep(std::time::Duration::from_millis(200))
                }
            }
        };
        let result = ensure_built_locked(&mut st_guard, &self.items);
        if result.is_err() {
            // 构建失败 → provider 已被清空，同步无锁状态
            self.dense_present.store(false, Ordering::SeqCst);
        }
        result
    }

    /// 候选条目 → 第二轮提示词段落。Python 对位 `build_candidates_section`。
    pub fn build_candidates_section(&self, candidates: &[TagItem]) -> String {
        let header = if self.prompt_language == "en" {
            CAND_HEADER_EN
        } else {
            CAND_HEADER_ZH
        };
        build_section(candidates, header)
    }
}

/// 已持锁的惰性构建（Python 对位 `_ensure_dense_built` 双检锁主体：失败置空 provider 后上抛）。
fn ensure_built_locked(st: &mut DenseState, items: &[TagItem]) -> Result<(), DenseError> {
    if st.built {
        return Ok(());
    }
    let result = match st.provider.as_mut() {
        Some(p) => p.build_index(items),
        // 调用方（recall/warmup）已判 provider 存在；防御性空操作
        None => return Ok(()),
    };
    match result {
        Ok(()) => {
            st.built = true;
            Ok(())
        }
        Err(e) => {
            // Python 对位 `except: self.dense = None; raise`：向量层禁用（built 保持 false）
            st.provider = None;
            Err(e)
        }
    }
}

// ═══ 测试：Python tests/test_term_recall.py + test_term_recall_dense.py 直译 ═══

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::Arc;

    /// Python 对位 test_term_recall.py 的 ITEMS
    fn items() -> Vec<TagItem> {
        vec![
            TagItem {
                keyword: "制服".into(),
                description: "穿着制服的场景".into(),
                related: String::new(),
                group: String::new(),
            },
            TagItem {
                keyword: "office_lady".into(),
                description: "职业女性".into(),
                related: String::new(),
                group: String::new(),
            },
            TagItem {
                keyword: "1girl".into(),
                description: "单人女性".into(),
                related: String::new(),
                group: String::new(),
            },
            TagItem {
                keyword: "sunset beach".into(),
                description: String::new(),
                related: String::new(),
                group: String::new(),
            },
            TagItem {
                keyword: "未命中词".into(),
                description: "x".into(),
                related: String::new(),
                group: String::new(),
            },
        ]
    }

    /// Python 对位 test_term_recall_dense.py 的 ITEMS
    fn dense_items() -> Vec<TagItem> {
        vec![
            TagItem {
                keyword: "海边".into(),
                description: "海边的场景".into(),
                related: String::new(),
                group: String::new(),
            },
            TagItem {
                keyword: "制服".into(),
                description: "制服".into(),
                related: String::new(),
                group: String::new(),
            },
            TagItem {
                keyword: "演播室".into(),
                description: "演播室场景".into(),
                related: String::new(),
                group: String::new(),
            },
            TagItem {
                keyword: "洛丽塔".into(),
                description: "洛丽塔裙装".into(),
                related: String::new(),
                group: String::new(),
            },
            TagItem {
                keyword: "未命中词".into(),
                description: "x".into(),
                related: String::new(),
                group: String::new(),
            },
        ]
    }

    /// Python 对位 `_on(items=ITEMS, **kw)`：mode="on"，其余取 `__init__` 缺省。
    fn on() -> TermRecall {
        TermRecall::new(items(), 40, None, None, 20, "on")
    }

    fn on_over(items: Vec<TagItem>) -> TermRecall {
        TermRecall::new(items, 40, None, None, 20, "on")
    }

    /// Python 对位 `_on(items=items, top_k=n)`。
    fn on_top(items: Vec<TagItem>, top_k: usize) -> TermRecall {
        TermRecall::new(items, top_k, None, None, 20, "on")
    }

    /// Python 对位 `_enh(dense=None, **kw)`：mode="enhanced"。
    fn enh(dense: Option<Box<dyn DenseProvider + Send>>) -> TermRecall {
        TermRecall::new(dense_items(), 40, dense, None, 20, "enhanced")
    }

    fn parts(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    fn kws(cands: &[TagItem]) -> Vec<&str> {
        cands.iter().map(|c| c.keyword.as_str()).collect()
    }

    // ── TestNormalize ──

    /// Python 测试直译：tests/test_term_recall.py::TestNormalize::test_norm
    #[test]
    fn test_norm() {
        assert_eq!(norm("Office_Lady"), "office lady");
        assert_eq!(norm("ＯＬ・装"), "ol・装"); // 全角→半角，NFKC
        // Python 对位 _norm(None)（str(None or "") == ""）；Rust 类型化入参无 None
        assert_eq!(norm(""), "");
    }

    /// Python 测试直译：TestNormalize::test_compact
    #[test]
    fn test_compact() {
        assert_eq!(compact("Office-Lady"), "officelady");
        assert_eq!(compact("1 girl"), "1girl");
    }

    // ── TestModeRouting ──

    /// Python 测试直译：TestModeRouting::test_explicit_modes
    #[test]
    fn test_explicit_modes() {
        assert_eq!(
            TermRecall::new(items(), 40, None, None, 20, "on").mode,
            Mode::On
        );
        assert_eq!(
            TermRecall::new(items(), 40, None, None, 20, "enhanced").mode,
            Mode::Enhanced
        );
        assert_eq!(
            TermRecall::new(items(), 40, None, None, 20, "off").mode,
            Mode::Off
        );
        // Python 对位 `TermRecall(ITEMS)`：缺省参数 mode="off"（缺省关闭）
        assert_eq!(
            TermRecall::new(items(), 40, None, None, 20, "off").mode,
            Mode::Off
        );
        // 非法值按 off
        assert_eq!(
            TermRecall::new(items(), 40, None, None, 20, "bogus").mode,
            Mode::Off
        );
        // 补充语义锁定：Python 对位 `str(mode or "")` 的假值穿透（mode=None/"" → off）
        assert_eq!(
            TermRecall::new(items(), 40, None, None, 20, "").mode,
            Mode::Off
        );
    }

    /// Python 测试直译：TestModeRouting::test_on_with_single_item
    #[test]
    fn test_on_with_single_item() {
        let single = vec![items()[0].clone()];
        assert_eq!(
            TermRecall::new(single, 40, None, None, 20, "on").mode,
            Mode::On
        );
    }

    /// Python 测试直译：TestModeRouting::test_empty_items_off
    #[test]
    fn test_empty_items_off() {
        assert_eq!(
            TermRecall::new(Vec::new(), 40, None, None, 20, "on").mode,
            Mode::Off
        );
    }

    /// Python 测试直译：TestModeRouting::test_has_dense
    #[test]
    fn test_has_dense() {
        assert!(!TermRecall::new(items(), 40, None, None, 20, "on").has_dense()); // on 档不用向量
        assert!(!TermRecall::new(items(), 40, None, None, 20, "enhanced").has_dense()); // 无后端
        assert!(
            TermRecall::new(items(), 40, Some(Box::new(NoDense)), None, 20, "enhanced").has_dense()
        );
        assert!(
            !TermRecall::new(items(), 40, Some(Box::new(NoDense)), None, 20, "off").has_dense()
        );
    }

    /// Python 测试直译：TestModeRouting::test_off_no_injection
    #[test]
    fn test_off_no_injection() {
        let (section, kws) = TermRecall::new(items(), 40, None, None, 20, "off")
            .merged_injection(&parts(&[("filename", "制服")]), &[], &[]);
        assert_eq!(section, "");
        assert!(kws.is_empty());
    }

    // ── TestRecallMatch ──

    /// Python 测试直译：TestRecallMatch::test_exact_chinese
    #[test]
    fn test_exact_chinese() {
        let cands = on().recall_literal(&parts(&[("filename", "【制服】花絮")]));
        let got = kws(&cands);
        assert!(got.contains(&"制服"));
        assert!(!got.contains(&"未命中词"));
        // 词边界语义：中文邻接裸子串不再命中
        assert!(
            on().recall_literal(&parts(&[("filename", "她穿着制服奔跑")]))
                .is_empty()
        );
    }

    /// Python 测试直译：TestRecallMatch::test_compact_match
    #[test]
    fn test_compact_match() {
        let cands = on().recall_literal(&parts(&[("aux", "officelady主题的短剧")]));
        assert!(kws(&cands).contains(&"office_lady"));
    }

    /// Python 测试直译：TestRecallMatch::test_exact_via_separator_unify
    #[test]
    fn test_exact_via_separator_unify() {
        // keyword 分隔符与文本分隔符不同 → 规范化后按 exact 命中
        let cands = on().recall_literal(&parts(&[("aux", "Office Lady 主题的短剧")]));
        assert!(kws(&cands).contains(&"office_lady"));
    }

    /// Python 测试直译：TestRecallMatch::test_token_no_match（分词级已删）
    #[test]
    fn test_token_no_match() {
        let cands = on().recall_literal(&parts(&[("aux", "the beach at sunset is beautiful")]));
        assert!(!kws(&cands).contains(&"sunset beach"));
    }

    /// Python 测试直译：TestRecallMatch::test_cjk_boundary（邻接汉字/假名拒，数字/标点/拉丁/端点收）
    #[test]
    fn test_cjk_boundary() {
        let items: Vec<TagItem> = [
            ("日常", "Hammy-tagger"),
            ("原神", "Hammy-tagger"),
            ("初音ミク", "Hammy-tagger"),
        ]
        .into_iter()
        .map(|(kw, g)| TagItem {
            keyword: kw.into(),
            description: String::new(),
            related: String::new(),
            group: g.into(),
        })
        .collect();
        let tr = TermRecall::new(items, 40, None, None, 20, "on");
        let kws_of = |p: &[(&str, &str)]| -> Vec<String> {
            tr.recall_literal(&parts(p))
                .iter()
                .map(|c| c.keyword.clone())
                .collect()
        };
        // 拒
        assert!(
            !kws_of(&[("filename", "我的日常vlog记录")])
                .iter()
                .any(|k| k == "日常")
        );
        assert!(
            !kws_of(&[("filename", "原神同人志整理")])
                .iter()
                .any(|k| k == "原神")
        );
        assert!(
            !kws_of(&[("filename", "初音ミク演唱会现场")])
                .iter()
                .any(|k| k == "初音ミク")
        );
        // 收
        assert!(
            kws_of(&[("filename", "【日常】制作花絮")])
                .iter()
                .any(|k| k == "日常")
        );
        assert!(
            kws_of(&[("filename", "原神2024新春会")])
                .iter()
                .any(|k| k == "原神")
        );
        assert!(kws_of(&[("filename", "原神")]).iter().any(|k| k == "原神"));
        assert!(
            kws_of(&[("filename", "【初音ミク】演唱会")])
                .iter()
                .any(|k| k == "初音ミク")
        );
    }

    /// Python 测试直译：TestRecallMatch::test_cjk_boundary_group_agnostic
    #[test]
    fn test_cjk_boundary_group_agnostic() {
        let tr = TermRecall::new(
            vec![TagItem {
                keyword: "日常".into(),
                description: String::new(),
                related: String::new(),
                group: String::new(),
            }],
            40,
            None,
            None,
            20,
            "on",
        );
        assert!(
            tr.recall_literal(&parts(&[("filename", "我的日常vlog记录")]))
                .is_empty()
        );
    }

    /// Python 测试直译：TestRecallMatch::test_cjk_boundary_latin_unchanged
    #[test]
    fn test_cjk_boundary_latin_unchanged() {
        let tr = TermRecall::new(
            vec![TagItem {
                keyword: "胶片".into(),
                description: String::new(),
                related: "film grain".into(),
                group: "Hammy-tagger".into(),
            }],
            40,
            None,
            None,
            20,
            "on",
        );
        assert_eq!(
            kws(&tr.recall_literal(&parts(&[("aux", "很有filmgrain质感")]))),
            vec!["胶片"]
        );
        assert_eq!(
            kws(&tr.recall_literal(&parts(&[("aux", "film grain 质感")]))),
            vec!["胶片"]
        );
    }

    /// Python 测试直译：TestRecallMatch::test_no_match
    #[test]
    fn test_no_match() {
        let cands = on().recall_literal(&parts(&[("filename", "城市夜景与霓虹灯")]));
        assert!(cands.is_empty());
    }

    /// Python 测试直译：TestRecallMatch::test_kind_score_ordering
    #[test]
    fn test_kind_score_ordering() {
        // 同抢最后一个 top_k 名额：精确(1.0) > 紧凑(0.9)
        let its = vec![
            // 分隔符被打散 → 紧凑命中
            TagItem {
                keyword: "office lady".into(),
                description: String::new(),
                related: String::new(),
                group: String::new(),
            },
            TagItem {
                keyword: "制服".into(),
                description: String::new(),
                related: String::new(),
                group: String::new(),
            },
        ];
        let cands = TermRecall::new(its, 1, None, None, 20, "on")
            .recall_literal(&parts(&[("filename", "officelady主题【制服】")]));
        assert_eq!(kws(&cands), vec!["制服"]);
    }

    /// Python 测试直译：TestRecallMatch::test_topk_and_stable_order
    #[test]
    fn test_topk_and_stable_order() {
        let its: Vec<TagItem> = ["bbb", "aaa", "ccc"]
            .into_iter()
            .map(|kw| TagItem {
                keyword: kw.to_string(),
                description: String::new(),
                related: String::new(),
                group: String::new(),
            })
            .collect();
        let cands = TermRecall::new(its, 2, None, None, 20, "on")
            .recall_literal(&parts(&[("aux", "aaa bbb ccc")]));
        assert_eq!(cands.len(), 2);
        // 同为 exact，按词条库原始顺序
        assert_eq!(kws(&cands), vec!["bbb", "aaa"]);
    }

    /// Python 测试直译：TestRecallMatch::test_multi_part_joined
    #[test]
    fn test_multi_part_joined() {
        let cands = on().recall_literal(&parts(&[
            ("filename", "【制服】合集"),
            ("aux", "1girl 题材"),
        ]));
        assert_eq!(kws(&cands), vec!["制服", "1girl"]);
    }

    // ── TestRelatedRecall ──

    /// Python 测试直译：TestRelatedRecall::test_related_exact
    #[test]
    fn test_related_exact() {
        let its = vec![TagItem {
            keyword: "4K".into(),
            description: String::new(),
            related: "2160p UHD".into(),
            group: String::new(),
        }];
        for hay in ["一部2160p UHD的影片", "一部2160p-UHD的影片"] {
            let cands = TermRecall::new(its.clone(), 40, None, None, 20, "on")
                .recall_literal(&parts(&[("aux", hay)]));
            assert_eq!(kws(&cands), vec!["4K"], "hay: {hay}");
        }
    }

    /// Python 测试直译：TestRelatedRecall::test_related_not_split
    #[test]
    fn test_related_not_split() {
        // 单值化：逗号/顿号关联串整体当一个词，逗号后的部分不再独立匹配
        let its = vec![TagItem {
            keyword: "4K".into(),
            description: String::new(),
            related: "2160p,超清".into(),
            group: String::new(),
        }];
        let cands = TermRecall::new(its.clone(), 40, None, None, 20, "on")
            .recall_literal(&parts(&[("aux", "这部影片是超清制作")]));
        assert!(cands.is_empty());
        let cands = TermRecall::new(its, 40, None, None, 20, "on")
            .recall_literal(&parts(&[("aux", "标记为2160p,超清的版本")]));
        assert_eq!(kws(&cands), vec!["4K"]);
    }

    /// Python 测试直译：TestRelatedRecall::test_related_compact_match
    #[test]
    fn test_related_compact_match() {
        let its = vec![
            TagItem {
                keyword: "胶片".into(),
                description: String::new(),
                related: "film grain".into(),
                group: String::new(),
            },
            TagItem {
                keyword: "HDR".into(),
                description: String::new(),
                related: "dolby vision".into(),
                group: String::new(),
            },
        ];
        let cands = TermRecall::new(its.clone(), 40, None, None, 20, "on")
            .recall_literal(&parts(&[("aux", "很有filmgrain质感")]));
        assert!(kws(&cands).contains(&"胶片"));
        let cands = TermRecall::new(its, 40, None, None, 20, "on")
            .recall_literal(&parts(&[("aux", "dolbyvision编码")]));
        assert!(kws(&cands).contains(&"HDR"));
    }

    /// Python 测试直译：TestRelatedRecall::test_group_not_matched（分组名不参与词面召回）
    #[test]
    fn test_group_not_matched() {
        let tr = TermRecall::from_json(
            &json!([{ "keyword": "4K", "description": "", "related": "", "group": "画质" }]),
            40,
            None,
            None,
            20,
            "on",
        );
        assert!(tr.recall_literal(&parts(&[("aux", "画质细腻")])).is_empty());
    }

    /// Python 测试直译：TestRelatedRecall::test_section_excludes_related
    #[test]
    fn test_section_excludes_related() {
        let its = vec![TagItem {
            keyword: "4K".into(),
            description: "高分辨率".into(),
            related: "2160p".into(),
            group: String::new(),
        }];
        let tr = on_over(its);
        let (section, _) = tr.merged_injection(&parts(&[("aux", "2160p")]), &[], &[]);
        assert!(section.contains("- 4K：高分辨率"));
        assert!(!section.contains("2160p"));
        let section2 = tr.build_candidates_section(&tr.items);
        assert!(!section2.contains("2160p"));
    }

    /// Python 测试直译：TestRelatedRecall::test_related_items_passed_to_dense（索引材料含 related）
    #[test]
    fn test_related_items_passed_to_dense() {
        let tr = TermRecall::from_json(
            &json!([{ "keyword": "4K", "description": "高分辨率", "related": "2160p" }]),
            40,
            None,
            None,
            20,
            "enhanced",
        );
        assert_eq!(
            tr.items,
            vec![TagItem {
                keyword: "4K".into(),
                description: "高分辨率".into(),
                related: "2160p".into(),
                group: String::new(),
            }]
        );
    }

    // ── TestMergedInjection ──

    /// Python 测试直译：TestMergedInjection::test_injection_with_literal_hits
    #[test]
    fn test_injection_with_literal_hits() {
        let (section, kws) = on().merged_injection(&parts(&[("filename", "制服")]), &[], &[]);
        assert!(section.contains("【词条参考】"));
        assert!(section.contains("- 制服：穿着制服的场景"));
        assert_eq!(kws, vec!["制服"]);
    }

    /// Python 测试直译：TestMergedInjection::test_injection_without_hits
    #[test]
    fn test_injection_without_hits() {
        let (section, kws) = on().merged_injection(&parts(&[("filename", "无关文件名")]), &[], &[]);
        assert_eq!(section, "");
        assert!(kws.is_empty());
    }

    /// Python 测试直译：TestMergedInjection::test_tagger_hits_priority_and_dedup
    #[test]
    fn test_tagger_hits_priority_and_dedup() {
        let its = vec![
            TagItem {
                keyword: "制服".into(),
                description: "穿着制服".into(),
                related: String::new(),
                group: String::new(),
            },
            TagItem {
                keyword: "海边".into(),
                description: String::new(),
                related: String::new(),
                group: String::new(),
            },
        ];
        let hits = vec![
            TagItem {
                keyword: "视觉确认".into(),
                description: "A段".into(),
                related: String::new(),
                group: String::new(),
            },
            TagItem {
                keyword: "制服".into(),
                description: "重复条目".into(),
                related: String::new(),
                group: String::new(),
            },
        ];
        let (_, kws) = on_top(its.clone(), 2).merged_injection(
            &parts(&[("filename", "【制服】【海边】")]),
            &hits,
            &[],
        );
        // 预算被置顶条目吃满，海边挤出
        assert_eq!(kws, vec!["视觉确认", "制服"]);
        let (section, kws) = on_top(its, 3).merged_injection(
            &parts(&[("filename", "【制服】【海边】")]),
            &hits,
            &[],
        );
        assert_eq!(kws, vec!["视觉确认", "制服", "海边"]);
        assert!(
            section.find("- 视觉确认").unwrap() < section.find("- 海边").unwrap(),
            "tagger 条目应置顶"
        );
    }

    /// Python 测试直译：TestMergedInjection::test_tagger_hits_only_when_off
    #[test]
    fn test_tagger_hits_only_when_off() {
        let tr = TermRecall::new(items(), 40, None, None, 20, "off");
        let (section, kws) = tr.merged_injection(
            &parts(&[("filename", "制服")]),
            &[TagItem {
                keyword: "视觉确认".into(),
                description: String::new(),
                related: String::new(),
                group: String::new(),
            }],
            &[TagItem {
                keyword: "女仆头饰".into(),
                description: String::new(),
                related: String::new(),
                group: String::new(),
            }],
        );
        assert_eq!(kws, vec!["视觉确认"]);
        assert!(section.contains("视觉确认"));
    }

    #[test]
    fn test_tail_hits_priority_and_exact() {
        let its = vec![
            TagItem {
                keyword: "海边".into(),
                description: String::new(),
                related: String::new(),
                group: String::new(),
            },
            TagItem {
                keyword: "女仆".into(),
                description: String::new(),
                related: String::new(),
                group: String::new(),
            },
        ];
        let tr = on_top(its, 3);
        let (_, kws) = tr.merged_injection(
            &parts(&[("filename", "【海边】")]),
            &[TagItem {
                keyword: "灵梦".into(),
                description: String::new(),
                related: String::new(),
                group: String::new(),
            }],
            &[
                TagItem {
                    keyword: "女仆头饰".into(),
                    description: String::new(),
                    related: String::new(),
                    group: String::new(),
                },
                TagItem {
                    keyword: "海边".into(),
                    description: String::new(),
                    related: String::new(),
                    group: String::new(),
                },
                TagItem {
                    keyword: "猫耳".into(),
                    description: String::new(),
                    related: String::new(),
                    group: String::new(),
                },
            ],
        );
        assert_eq!(kws, vec!["灵梦", "海边", "女仆头饰"]);
    }

    // ── TestSections ──

    /// Python 测试直译：TestSections::test_candidates_section
    #[test]
    fn test_candidates_section() {
        let tr = on();
        let section = tr.build_candidates_section(&[
            TagItem {
                keyword: "制服".into(),
                description: "穿着制服".into(),
                related: String::new(),
                group: String::new(),
            },
            TagItem {
                keyword: "海边".into(),
                description: String::new(),
                related: String::new(),
                group: String::new(),
            },
        ]);
        assert!(section.contains("【词条参考·召回候选】"));
        assert!(section.contains("- 制服：穿着制服"));
        assert!(section.contains("- 海边"));
    }

    /// Python 测试直译：TestSections::test_build_section_header
    #[test]
    fn test_build_section_header() {
        let s = build_section(
            &[TagItem {
                keyword: "a".into(),
                description: String::new(),
                related: String::new(),
                group: String::new(),
            }],
            "头",
        );
        assert_eq!(s, "头\n- a");
    }

    // ── test_term_recall_dense.py：第二轮纯向量召回 ──

    /// Python 测试桩 FakeDense 的可观察状态（Rust 经 Arc<Mutex<_>> 句柄读取）。
    #[derive(Default)]
    struct FakeDenseObs {
        build_count: usize,
        built_keywords: Option<Vec<String>>,
        last_parts: Option<BTreeMap<String, String>>,
    }

    /// Python 测试桩 FakeDense 直译：预置 (keyword, score) 命中表后端；fail 用共享句柄（Python 测试改 `dense.fail = True` 触发 search 失败）。
    struct FakeDense {
        keyword_scores: Vec<(String, f64)>,
        fail: Arc<Mutex<bool>>,
        kw2idx: BTreeMap<String, usize>,
        obs: Arc<Mutex<FakeDenseObs>>,
    }

    impl FakeDense {
        fn new(keyword_scores: Vec<(&str, f64)>, obs: Arc<Mutex<FakeDenseObs>>) -> Self {
            FakeDense {
                keyword_scores: keyword_scores
                    .into_iter()
                    .map(|(kw, score)| (kw.to_string(), score))
                    .collect(),
                fail: Arc::new(Mutex::new(false)),
                kw2idx: BTreeMap::new(),
                obs,
            }
        }

        /// Python 对位 `FakeDense(fail=True)`
        fn failing(obs: Arc<Mutex<FakeDenseObs>>) -> Self {
            let d = FakeDense::new(vec![], obs);
            *d.fail.lock().unwrap() = true;
            d
        }
    }

    /// 无命中表的空后端（test_has_dense 用 `object()` 占位）。
    struct NoDense;

    impl DenseProvider for NoDense {
        fn build_index(&mut self, _items: &[TagItem]) -> Result<(), DenseError> {
            Ok(())
        }
        fn search(
            &mut self,
            _parts: &BTreeMap<String, String>,
            _top_k: usize,
        ) -> Result<Vec<DenseMatch>, DenseError> {
            Ok(Vec::new())
        }
    }

    impl DenseProvider for FakeDense {
        fn build_index(&mut self, items: &[TagItem]) -> Result<(), DenseError> {
            if *self.fail.lock().unwrap() {
                return Err(DenseError("boom".into()));
            }
            let mut obs = self.obs.lock().unwrap();
            obs.build_count += 1;
            obs.built_keywords = Some(items.iter().map(|it| it.keyword.clone()).collect());
            self.kw2idx = items
                .iter()
                .enumerate()
                .map(|(i, it)| (it.keyword.clone(), i))
                .collect();
            Ok(())
        }

        fn search(
            &mut self,
            parts: &BTreeMap<String, String>,
            _top_k: usize,
        ) -> Result<Vec<DenseMatch>, DenseError> {
            if *self.fail.lock().unwrap() {
                return Err(DenseError("boom".into()));
            }
            self.obs.lock().unwrap().last_parts = Some(parts.clone());
            // Python 对位：按预置表顺序返回全部命中
            let mut out = Vec::new();
            for (kw, score) in &self.keyword_scores {
                if let Some(&idx) = self.kw2idx.get(kw) {
                    out.push(DenseMatch {
                        idx: idx as i64,
                        score: *score,
                    });
                }
            }
            Ok(out)
        }
    }

    fn fake_obs() -> Arc<Mutex<FakeDenseObs>> {
        Arc::new(Mutex::new(FakeDenseObs::default()))
    }

    /// Python 测试直译：TestDenseRecall::test_dense_candidate
    #[test]
    fn test_dense_candidate() {
        let dense = FakeDense::new(vec![("演播室", 0.68)], fake_obs());
        let cands = enh(Some(Box::new(dense))).recall_dense(
            &parts(&[("plot", "女主播在演播室播报")]),
            &[],
            None,
        );
        assert!(kws(&cands).contains(&"演播室"));
    }

    /// Python 测试直译：TestDenseRecall::test_threshold_filters
    #[test]
    fn test_threshold_filters() {
        let dense = FakeDense::new(vec![("演播室", 0.40), ("洛丽塔", 0.62)], fake_obs());
        let cands = TermRecall::new(
            dense_items(),
            40,
            Some(Box::new(dense)),
            Some(0.45),
            20,
            "enhanced",
        )
        .recall_dense(&parts(&[("plot", "无关文本")]), &[], None);
        let got = kws(&cands);
        assert!(!got.contains(&"演播室"));
        assert!(got.contains(&"洛丽塔"));
    }

    /// Python 测试直译：TestDenseRecall::test_top_n_cap
    #[test]
    fn test_top_n_cap() {
        let dense = FakeDense::new(
            vec![
                ("海边", 0.9),
                ("制服", 0.9),
                ("演播室", 0.9),
                ("洛丽塔", 0.9),
            ],
            fake_obs(),
        );
        let cands = TermRecall::new(
            dense_items(),
            40,
            Some(Box::new(dense)),
            Some(0.45),
            1,
            "enhanced",
        )
        .recall_dense(&parts(&[("plot", "无关文本")]), &[], None);
        assert_eq!(kws(&cands), vec!["海边"]);
    }

    /// Python 测试直译：TestDenseRecall::test_exclude_literal_tops_up
    /// 排除首轮已注入关键词后，从更深排名补足 vec_top_n。
    #[test]
    fn test_exclude_literal_tops_up() {
        let dense = FakeDense::new(
            vec![("海边", 0.9), ("制服", 0.85), ("演播室", 0.8)],
            fake_obs(),
        );
        let exclude = vec!["海边".to_string()];
        let cands = TermRecall::new(
            dense_items(),
            40,
            Some(Box::new(dense)),
            None,
            2,
            "enhanced",
        )
        .recall_dense(&parts(&[("plot", "x")]), &exclude, None);
        assert_eq!(kws(&cands), vec!["制服", "演播室"]);
    }

    /// Python 测试直译：TestDenseRecall::test_invalid_idx_skipped
    #[test]
    fn test_invalid_idx_skipped() {
        let dense = FakeDense::new(vec![], fake_obs());
        let tr = enh(Some(Box::new(dense)));
        let out = tr.recall_dense(&parts(&[("plot", "x")]), &[], None);
        assert!(out.is_empty());
    }

    /// 并发 recall_dense：后进调用等待在途搜索，而不是拿到空候选。
    #[test]
    fn recall_dense_concurrent_waits() {
        struct BlockingDense {
            started: std::sync::mpsc::Sender<()>,
            gate: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
        }
        impl DenseProvider for BlockingDense {
            fn build_index(&mut self, _items: &[TagItem]) -> Result<(), DenseError> {
                Ok(())
            }
            fn search(
                &mut self,
                _parts: &BTreeMap<String, String>,
                _top_k: usize,
            ) -> Result<Vec<DenseMatch>, DenseError> {
                let _ = self.started.send(());
                let (lock, cvar) = &*self.gate;
                let mut released = lock.lock().unwrap();
                while !*released {
                    released = cvar.wait(released).unwrap();
                }
                Ok(vec![DenseMatch { idx: 0, score: 0.9 }])
            }
        }
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let tr = Arc::new(enh(Some(Box::new(BlockingDense {
            started: started_tx,
            gate: Arc::clone(&gate),
        }))));
        let p = parts(&[("plot", "海边")]);

        let tr1 = Arc::clone(&tr);
        let p1 = p.clone();
        let h1 = std::thread::spawn(move || tr1.recall_dense(&p1, &[], None));
        started_rx.recv().unwrap(); // 首个搜索已持锁

        let tr2 = Arc::clone(&tr);
        let p2 = p.clone();
        let h2 = std::thread::spawn(move || tr2.recall_dense(&p2, &[], None));
        std::thread::sleep(std::time::Duration::from_millis(100));

        let (lock, cvar) = &*gate;
        *lock.lock().unwrap() = true;
        cvar.notify_all();

        let first = h1.join().unwrap();
        let second = h2.join().unwrap();
        assert!(!first.is_empty());
        assert!(!second.is_empty(), "并发调用不应拿到空候选");
    }

    /// Python 测试直译：TestDenseRecall::test_dense_failure_skips_round2
    #[test]
    fn test_dense_failure_skips_round2() {
        let dense = FakeDense::failing(fake_obs());
        let tr = enh(Some(Box::new(dense)));
        assert!(
            tr.recall_dense(&parts(&[("plot", "她在海边漫步")]), &[], None)
                .is_empty()
        );
        assert!(
            tr.dense
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .provider
                .is_none()
        );
        assert!(!tr.has_dense());
    }

    /// Python 测试直译：TestDenseRecall::test_search_failure_returns_empty
    #[test]
    fn test_search_failure_returns_empty() {
        let obs = fake_obs();
        let dense = FakeDense::new(vec![("海边", 0.6)], obs.clone());
        let fail_flag = Arc::clone(&dense.fail);
        let tr = enh(Some(Box::new(dense)));
        tr.recall_dense(&parts(&[("plot", "海边")]), &[], None); // 触发 build
        *fail_flag.lock().unwrap() = true; // Python 对位 `dense.fail = True`
        assert!(
            tr.recall_dense(&parts(&[("plot", "海边")]), &[], None)
                .is_empty()
        );
        assert!(
            tr.dense
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .provider
                .is_some()
        );
    }

    /// Python 测试直译：TestDenseRecall::test_build_once
    #[test]
    fn test_build_once() {
        let obs = fake_obs();
        let dense = FakeDense::new(vec![("海边", 0.6)], obs.clone());
        let tr = enh(Some(Box::new(dense)));
        tr.recall_dense(&parts(&[("plot", "海边")]), &[], None);
        tr.recall_dense(&parts(&[("plot", "海边")]), &[], None);
        assert_eq!(obs.lock().unwrap().build_count, 1);
    }

    /// Python 测试直译：TestDenseRecall::test_warmup
    #[test]
    fn test_warmup() {
        let obs = fake_obs();
        let dense = FakeDense::new(vec![], obs.clone());
        let tr = enh(Some(Box::new(dense)));
        tr.warmup_dense(None).unwrap();
        assert_eq!(obs.lock().unwrap().build_count, 1);
    }

    /// Python 测试直译：TestDenseRecall::test_all_parts_passed_to_dense
    #[test]
    fn test_all_parts_passed_to_dense() {
        let obs = fake_obs();
        let dense = FakeDense::new(vec![("演播室", 0.68)], obs.clone());
        let tr = enh(Some(Box::new(dense)));
        tr.recall_dense(
            &parts(&[
                ("plot", "女主播在演播室播报"),
                ("tags", "演播室"),
                ("filename", "测试一下"),
                ("aux", "辅助文本"),
            ]),
            &[],
            None,
        );
        let last = obs
            .lock()
            .unwrap()
            .last_parts
            .clone()
            .expect("last_parts 已记录");
        assert_eq!(last.len(), 4);
        assert_eq!(last.get("filename").unwrap(), "测试一下");
    }

    /// Python 测试直译：TestDenseRecall::test_on_mode_ignores_dense
    #[test]
    fn test_on_mode_ignores_dense() {
        let obs = fake_obs();
        let dense = FakeDense::new(vec![("海边", 0.6)], obs.clone());
        let tr = TermRecall::new(items(), 40, Some(Box::new(dense)), None, 20, "on");
        assert_eq!(tr.mode, Mode::On);
        assert_eq!(obs.lock().unwrap().build_count, 0); // on 模式不构建向量索引
        assert!(!tr.has_dense());
        assert!(
            tr.recall_dense(&parts(&[("plot", "海边")]), &[], None)
                .is_empty()
        ); // on 模式不走向量召回
    }

    /// Python 测试直译：TestDenseRecall::test_off_mode_ignores_dense
    #[test]
    fn test_off_mode_ignores_dense() {
        let dense = FakeDense::new(vec![("海边", 0.6)], fake_obs());
        let tr = TermRecall::new(items(), 40, Some(Box::new(dense)), None, 20, "off");
        assert!(!tr.has_dense());
        assert!(
            tr.recall_dense(&parts(&[("plot", "海边")]), &[], None)
                .is_empty()
        );
    }

    /// Python 测试直译：TestDenseRecall::test_enhanced_without_dense_degrades（字面召回照常，等同 on）
    #[test]
    fn test_enhanced_without_dense_degrades() {
        let tr = enh(None);
        assert!(!tr.has_dense());
        let (section, kws) = tr.merged_injection(&parts(&[("filename", "海边")]), &[], &[]);
        assert!(section.contains("- 海边：海边的场景"));
        assert_eq!(kws, vec!["海边"]);
    }

    // ── 补充语义锁定（Python 行为无显式测试的静默差异） ──

    /// 构造参数钳制逐条对位 `__init__`。
    #[test]
    fn constructor_clamps_python_semantics() {
        assert_eq!(TermRecall::new(items(), 0, None, None, 20, "on").top_k, 1);
        assert_eq!(TermRecall::new(items(), 3, None, None, 20, "on").top_k, 3);
        // Python 对位 `max(1, int(vec_top_n or 0))`：0 → 1（注意两个 or 默认值不同）
        let tr = TermRecall::new(items(), 40, None, None, 0, "on");
        assert_eq!(tr.vec_top_n, 1);
        // Python 对位 None → 0.45
        let tr = TermRecall::new(items(), 40, None, None, 20, "on");
        assert_eq!(tr.vec_threshold, 0.45);
        // Python 对位 max(0.0, min(1.0, x)) 钳制
        assert_eq!(
            TermRecall::new(items(), 40, None, Some(1.7), 20, "on").vec_threshold,
            1.0
        );
        assert_eq!(
            TermRecall::new(items(), 40, None, Some(-0.2), 20, "on").vec_threshold,
            0.0
        );
        assert_eq!(
            TermRecall::new(items(), 40, None, None, 20, "on").total_items,
            5
        );
    }

    /// from_json 的 isinstance 过滤与 `str(v or "").strip()` 真值语义。
    #[test]
    fn from_json_truthy_semantics() {
        let tr = TermRecall::from_json(
            &json!([
                { "keyword": "  a  " },                   // strip
                { "keyword": true },                      // str(True) == "True"
                { "keyword": 3, "description": 3.5 },     // str(3)=="3"、str(3.5)=="3.5"
                { "keyword": 0 },                         // 假值 → "" → 跳过
                { "keyword": null },                      // → "" → 跳过
                { "keyword": "" },                        // 空串 → 跳过
                { "keyword": false, "description": "x" }, // 假值 → 跳过
                "非 dict 跳过",
                42,
                { "description": "缺 keyword 跳过" },
                { "keyword": "b", "related": true },      // related = "True"
            ]),
            40,
            None,
            None,
            20,
            "on",
        );
        assert_eq!(
            tr.items,
            vec![
                TagItem {
                    keyword: "a".into(),
                    description: String::new(),
                    related: String::new(),
                    group: String::new(),
                },
                TagItem {
                    keyword: "True".into(),
                    description: String::new(),
                    related: String::new(),
                    group: String::new(),
                },
                TagItem {
                    keyword: "3".into(),
                    description: "3.5".into(),
                    related: String::new(),
                    group: String::new(),
                },
                TagItem {
                    keyword: "b".into(),
                    description: String::new(),
                    related: "True".into(),
                    group: String::new(),
                },
            ]
        );
        // Python 对位 isinstance(items, list) 不过 → 空库 → off
        let tr = TermRecall::from_json(&json!("not-a-list"), 40, None, None, 20, "on");
        assert_eq!(tr.total_items, 0);
        assert_eq!(tr.mode, Mode::Off);
    }
}
