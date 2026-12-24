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

/// 任一匹配目标两级命中即召回：先遍历全部目标做精确匹配，再做紧凑匹配。
fn match_entry(e: &Entry, hay_n: &str, hay_c: &str, hay_chars: &[char]) -> Option<MatchKind> {
    for t in &e.targets {
        let exact = match t.exact_kind {
            ExactKind::LatinBoundary => exact_hit(hay_n, &t.norm),
            ExactKind::CjkBoundary => cjk_hit(hay_n, &t.norm),
        };
        if exact {
            return Some(MatchKind::Exact);
        }
    }
    for t in &e.targets {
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
            if items.len() >= self.top_k {
                break;
            }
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
                if stop.is_some_and(|s| s.is_cancelled()) || e.0 == "已取消" {
                    return Vec::new();
                }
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

    fn item(kw: &str, desc: &str, rel: &str, group: &str) -> TagItem {
        TagItem {
            keyword: kw.into(),
            description: desc.into(),
            related: rel.into(),
            group: group.into(),
        }
    }

    fn items() -> Vec<TagItem> {
        vec![
            item("制服", "穿着制服的场景", "", ""),
            item("office_lady", "职业女性", "", ""),
            item("1girl", "单人女性", "", ""),
            item("sunset beach", "", "", ""),
            item("未命中词", "x", "", ""),
        ]
    }

    fn dense_items() -> Vec<TagItem> {
        vec![
            item("海边", "海边的场景", "", ""),
            item("制服", "制服", "", ""),
            item("演播室", "演播室场景", "", ""),
            item("洛丽塔", "洛丽塔裙装", "", ""),
            item("未命中词", "x", "", ""),
        ]
    }

    fn on() -> TermRecall {
        TermRecall::new(items(), 40, None, None, 20, "on")
    }
    fn on_top(its: Vec<TagItem>, top_k: usize) -> TermRecall {
        TermRecall::new(its, top_k, None, None, 20, "on")
    }
    fn enh(dense: Option<Box<dyn DenseProvider + Send>>) -> TermRecall {
        TermRecall::new(dense_items(), 40, dense, None, 20, "enhanced")
    }
    fn parts(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }
    fn kws(cands: &[TagItem]) -> Vec<&str> {
        cands.iter().map(|c| c.keyword.as_str()).collect()
    }

    struct NoDense;
    impl DenseProvider for NoDense {
        fn build_index(&mut self, _: &[TagItem]) -> Result<(), DenseError> { Ok(()) }
        fn search(&mut self, _: &BTreeMap<String, String>, _: usize) -> Result<Vec<DenseMatch>, DenseError> { Ok(Vec::new()) }
    }

    #[derive(Default)]
    struct FakeDenseObs {
        build_count: usize,
        last_parts: Option<BTreeMap<String, String>>,
    }

    struct FakeDense {
        keyword_scores: Vec<(String, f64)>,
        fail: Arc<Mutex<bool>>,
        kw2idx: BTreeMap<String, usize>,
        obs: Arc<Mutex<FakeDenseObs>>,
    }

    impl FakeDense {
        fn new(keyword_scores: Vec<(&str, f64)>, obs: Arc<Mutex<FakeDenseObs>>) -> Self {
            Self {
                keyword_scores: keyword_scores.into_iter().map(|(kw, s)| (kw.to_string(), s)).collect(),
                fail: Arc::new(Mutex::new(false)),
                kw2idx: BTreeMap::new(),
                obs,
            }
        }
        fn failing(obs: Arc<Mutex<FakeDenseObs>>) -> Self {
            let d = Self::new(vec![], obs);
            *d.fail.lock().unwrap() = true;
            d
        }
    }

    impl DenseProvider for FakeDense {
        fn build_index(&mut self, its: &[TagItem]) -> Result<(), DenseError> {
            if *self.fail.lock().unwrap() {
                return Err(DenseError("boom".into()));
            }
            self.obs.lock().unwrap().build_count += 1;
            self.kw2idx = its.iter().enumerate().map(|(i, it)| (it.keyword.clone(), i)).collect();
            Ok(())
        }
        fn search(&mut self, p: &BTreeMap<String, String>, _: usize) -> Result<Vec<DenseMatch>, DenseError> {
            if *self.fail.lock().unwrap() {
                return Err(DenseError("boom".into()));
            }
            self.obs.lock().unwrap().last_parts = Some(p.clone());
            Ok(self.keyword_scores.iter().filter_map(|(kw, sc)| {
                self.kw2idx.get(kw).map(|&idx| DenseMatch { idx: idx as i64, score: *sc })
            }).collect())
        }
    }

    fn fake_obs() -> Arc<Mutex<FakeDenseObs>> {
        Arc::new(Mutex::new(FakeDenseObs::default()))
    }

    #[test]
    fn normalize_and_compact() {
        assert_eq!(norm("Office_Lady"), "office lady");
        assert_eq!(norm("ＯＬ・装"), "ol・装");
        assert_eq!(norm(""), "");
        assert_eq!(compact("Office-Lady"), "officelady");
        assert_eq!(compact("1 girl"), "1girl");
    }

    #[test]
    fn mode_routing_and_has_dense() {
        assert_eq!(TermRecall::new(items(), 40, None, None, 20, "on").mode, Mode::On);
        assert_eq!(TermRecall::new(items(), 40, None, None, 20, "enhanced").mode, Mode::Enhanced);
        assert_eq!(TermRecall::new(items(), 40, None, None, 20, "bogus").mode, Mode::Off);
        assert_eq!(TermRecall::new(Vec::new(), 40, None, None, 20, "on").mode, Mode::Off);

        assert!(!TermRecall::new(items(), 40, Some(Box::new(NoDense)), None, 20, "on").has_dense());
        assert!(!TermRecall::new(items(), 40, None, None, 20, "enhanced").has_dense());
        assert!(TermRecall::new(items(), 40, Some(Box::new(NoDense)), None, 20, "enhanced").has_dense());
        assert!(!TermRecall::new(items(), 40, Some(Box::new(NoDense)), None, 20, "off").has_dense());

        let (sec, k) = TermRecall::new(items(), 40, None, None, 20, "off")
            .merged_injection(&parts(&[("filename", "制服")]), &[], &[]);
        assert!(sec.is_empty() && k.is_empty());
    }

    #[test]
    fn literal_match_exact_compact_and_multi_part() {
        let tr = on();
        assert_eq!(kws(&tr.recall_literal(&parts(&[("filename", "【制服】花絮")]))), vec!["制服"]);
        assert!(tr.recall_literal(&parts(&[("filename", "她穿着制服奔跑")])).is_empty());
        assert!(kws(&tr.recall_literal(&parts(&[("aux", "officelady主题")]))).contains(&"office_lady"));
        assert!(kws(&tr.recall_literal(&parts(&[("aux", "Office Lady 主题")]))).contains(&"office_lady"));
        assert!(!kws(&tr.recall_literal(&parts(&[("aux", "the beach at sunset")]))).contains(&"sunset beach"));
        assert!(tr.recall_literal(&parts(&[("filename", "城市夜景")])).is_empty());
        assert_eq!(
            kws(&tr.recall_literal(&parts(&[("filename", "【制服】合集"), ("aux", "1girl 题材")]))),
            vec!["制服", "1girl"]
        );
    }

    #[test]
    fn cjk_and_latin_boundary() {
        let tr = TermRecall::new(
            vec![
                item("日常", "", "", "Hammy-tagger"),
                item("原神", "", "", "Hammy-tagger"),
                item("初音ミク", "", "", "Hammy-tagger"),
                item("胶片", "", "film grain", "Hammy-tagger"),
            ],
            40,
            None,
            None,
            20,
            "on",
        );
        for reject in ["我的日常vlog记录", "原神同人志整理", "初音ミク演唱会现场"] {
            assert!(tr.recall_literal(&parts(&[("filename", reject)])).is_empty(), "should reject: {reject}");
        }
        assert_eq!(kws(&tr.recall_literal(&parts(&[("filename", "【日常】制作花絮")]))), vec!["日常"]);
        assert_eq!(kws(&tr.recall_literal(&parts(&[("filename", "原神2024新春会")]))), vec!["原神"]);
        assert_eq!(kws(&tr.recall_literal(&parts(&[("filename", "【初音ミク】演唱会")]))), vec!["初音ミク"]);
        assert_eq!(kws(&tr.recall_literal(&parts(&[("aux", "很有filmgrain质感")]))), vec!["胶片"]);
    }

    #[test]
    fn scoring_and_topk_stable_order() {
        let cands = on_top(vec![item("office lady", "", "", ""), item("制服", "", "", "")], 1)
            .recall_literal(&parts(&[("filename", "officelady主题【制服】")]));
        assert_eq!(kws(&cands), vec!["制服"]);

        let cands2 = on_top(
            vec![item("bbb", "", "", ""), item("aaa", "", "", ""), item("ccc", "", "", "")],
            2,
        )
        .recall_literal(&parts(&[("aux", "aaa bbb ccc")]));
        assert_eq!(kws(&cands2), vec!["bbb", "aaa"]);
    }

    #[test]
    fn related_recall_and_section_exclusion() {
        let tr = TermRecall::new(
            vec![
                item("4K", "高分辨率", "2160p UHD", ""),
                item("单值", "", "2160p,超清", ""),
                item("HDR", "", "dolby vision", ""),
            ],
            40,
            None,
            None,
            20,
            "on",
        );
        assert_eq!(kws(&tr.recall_literal(&parts(&[("aux", "一部2160p-UHD影片")]))), vec!["4K"]);
        assert!(tr.recall_literal(&parts(&[("aux", "超清制作")])).is_empty());
        assert_eq!(kws(&tr.recall_literal(&parts(&[("aux", "2160p,超清版本")]))), vec!["单值"]);
        assert_eq!(kws(&tr.recall_literal(&parts(&[("aux", "dolbyvision编码")]))), vec!["HDR"]);

        let (sec, _) = tr.merged_injection(&parts(&[("aux", "2160p UHD")]), &[], &[]);
        assert!(sec.contains("- 4K：高分辨率") && !sec.contains("2160p"));
        assert!(!tr.build_candidates_section(&tr.items).contains("2160p"));

        let tr_grp = TermRecall::from_json(&json!([{"keyword": "4K", "group": "画质"}]), 40, None, None, 20, "on");
        assert!(tr_grp.recall_literal(&parts(&[("aux", "画质细腻")])).is_empty());
    }

    #[test]
    fn merged_injection_priority_dedup_and_tail() {
        let its = vec![item("海边", "", "", ""), item("制服", "穿着制服", "", "")];
        let hits = vec![item("视觉确认", "A段", "", ""), item("制服", "重复", "", "")];
        let (_, k2) = on_top(its.clone(), 2).merged_injection(&parts(&[("filename", "【制服】【海边】")]), &hits, &[]);
        assert_eq!(k2, vec!["视觉确认", "制服"]);

        let (sec3, k3) = on_top(its.clone(), 3).merged_injection(&parts(&[("filename", "【制服】【海边】")]), &hits, &[]);
        assert_eq!(k3, vec!["视觉确认", "制服", "海边"]);
        assert!(sec3.find("- 视觉确认").unwrap() < sec3.find("- 海边").unwrap());

        // off 档仅置顶 hits，不含 tail / 字面
        let (_, koff) = TermRecall::new(items(), 40, None, None, 20, "off")
            .merged_injection(&parts(&[("filename", "制服")]), &[item("视觉确认", "", "", "")], &[item("尾项", "", "", "")]);
        assert_eq!(koff, vec!["视觉确认"]);

        // tail_hits 按优先级补位并去重
        let (_, ktail) = on_top(its, 3).merged_injection(
            &parts(&[("filename", "【海边】")]),
            &[item("灵梦", "", "", "")],
            &[item("女仆头饰", "", "", ""), item("海边", "", "", ""), item("猫耳", "", "", "")],
        );
        assert_eq!(ktail, vec!["灵梦", "海边", "女仆头饰"]);

        let csec = on().build_candidates_section(&[item("制服", "穿着制服", "", ""), item("海边", "", "", "")]);
        assert!(csec.contains("【词条参考·召回候选】") && csec.contains("- 制服：穿着制服") && csec.contains("- 海边"));
    }

    #[test]
    fn dense_threshold_top_n_and_exclude_top_up() {
        let d1 = FakeDense::new(vec![("演播室", 0.40), ("洛丽塔", 0.62)], fake_obs());
        let c1 = TermRecall::new(dense_items(), 40, Some(Box::new(d1)), Some(0.45), 20, "enhanced")
            .recall_dense(&parts(&[("plot", "无关")]), &[], None);
        assert_eq!(kws(&c1), vec!["洛丽塔"]);

        let d2 = FakeDense::new(vec![("海边", 0.9), ("制服", 0.85), ("演播室", 0.8)], fake_obs());
        let c2 = TermRecall::new(dense_items(), 40, Some(Box::new(d2)), None, 2, "enhanced")
            .recall_dense(&parts(&[("plot", "x")]), &["海边".to_string()], None);
        assert_eq!(kws(&c2), vec!["制服", "演播室"]);
    }

    #[test]
    fn recall_dense_concurrent_waits() {
        struct BlockingDense {
            started: std::sync::mpsc::Sender<()>,
            gate: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
        }
        impl DenseProvider for BlockingDense {
            fn build_index(&mut self, _: &[TagItem]) -> Result<(), DenseError> { Ok(()) }
            fn search(&mut self, _: &BTreeMap<String, String>, _: usize) -> Result<Vec<DenseMatch>, DenseError> {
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
        let tr = Arc::new(enh(Some(Box::new(BlockingDense { started: started_tx, gate: Arc::clone(&gate) }))));
        let p = parts(&[("plot", "海边")]);
        let (tr1, p1) = (Arc::clone(&tr), p.clone());
        let h1 = std::thread::spawn(move || tr1.recall_dense(&p1, &[], None));
        started_rx.recv().unwrap();
        let (tr2, p2) = (Arc::clone(&tr), p);
        let h2 = std::thread::spawn(move || tr2.recall_dense(&p2, &[], None));
        std::thread::sleep(std::time::Duration::from_millis(50));
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        assert!(!h1.join().unwrap().is_empty());
        assert!(!h2.join().unwrap().is_empty());
    }

    #[test]
    fn dense_lifecycle_build_once_warmup_and_failures() {
        // build_index 失败 → 禁用 provider
        let tr_fail = enh(Some(Box::new(FakeDense::failing(fake_obs()))));
        assert!(tr_fail.recall_dense(&parts(&[("plot", "海边")]), &[], None).is_empty());
        assert!(!tr_fail.has_dense());

        // build_once + search 失败保留 provider
        let obs = fake_obs();
        let dense = FakeDense::new(vec![("海边", 0.6)], obs.clone());
        let fail_flag = Arc::clone(&dense.fail);
        let tr = enh(Some(Box::new(dense)));
        tr.warmup_dense(None).unwrap();
        assert_eq!(kws(&tr.recall_dense(&parts(&[("plot", "海边"), ("filename", "f")]), &[], None)), vec!["海边"]);
        assert_eq!(obs.lock().unwrap().build_count, 1);
        assert_eq!(obs.lock().unwrap().last_parts.as_ref().unwrap().get("filename").unwrap(), "f");
        *fail_flag.lock().unwrap() = true;
        assert!(tr.recall_dense(&parts(&[("plot", "海边")]), &[], None).is_empty());
        assert!(tr.has_dense());

        // on 模式忽略 dense；enhanced 无 dense 照常字面召回
        let obs_on = fake_obs();
        let tr_on = TermRecall::new(items(), 40, Some(Box::new(FakeDense::new(vec![("海边", 0.6)], obs_on.clone()))), None, 20, "on");
        assert!(tr_on.recall_dense(&parts(&[("plot", "海边")]), &[], None).is_empty());
        assert_eq!(obs_on.lock().unwrap().build_count, 0);

        let (sec, k) = enh(None).merged_injection(&parts(&[("filename", "海边")]), &[], &[]);
        assert!(sec.contains("- 海边：海边的场景") && k == vec!["海边"]);
    }
}
