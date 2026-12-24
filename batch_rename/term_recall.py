"""词条检索：首轮字面召回（on/enhanced 共用），enhanced 追加第二轮向量召回（dense 缺失等同 on）。"""
from __future__ import annotations

import re
import threading
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from .env import logger

KIND_SCORE = {"exact": 1.0, "compact": 0.9}

_SEP_RE = re.compile(r"[\s_\-]+")
_LATIN_RE = re.compile(r"[a-z0-9]+")
# CJK 词边界字符类：命中段两侧不得邻接这些字符
_CJK_CHARS = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3005"

_FIELD_SEP = "\x00"

# 全分组共用注入头
_LITERAL_HEADER = {
    "zh": ("【词条参考】\n以下为词条库检索结果（前段为视觉模型高置信度识别项，后段为元数据匹配候选）。"
           "仅在画面或上下文明确印证时用于规范角色/IP/专名的中文写法；严禁硬塞无关词条："),
    "en": ("[Term Reference]\nGlossary matches below (visual-model detections by confidence first, "
           "metadata matches second). Use only to standardize Simplified Chinese names for confirmed "
           "characters/IPs/proper nouns; never force irrelevant terms into output:"),
}
_CAND_HEADER = {
    "zh": "【词条参考·召回候选】\n以下为召回的候选词条（可能含无关噪音），仅作识别与中文专名标准化参考：",
    "en": ("[Term Reference · Recalled Candidates]\nRetrieved candidate terms below "
           "(may include irrelevant noise); use strictly as reference for recognition and "
           "Chinese name standardization:"),
}

def _norm(s: Any) -> str:
    """规范化：全角→半角、小写、分隔符（空格/_/-）统一为单空格。"""
    s = unicodedata.normalize("NFKC", str(s or "")).lower()
    return _SEP_RE.sub(" ", s).strip()

def _compact(s: Any) -> str:
    """紧凑规范化：在 _norm 基础上再去掉全部分隔符（office_lady / office-lady / office lady 互通）。"""
    s = unicodedata.normalize("NFKC", str(s or "")).lower()
    return _SEP_RE.sub("", s)

def build_section(items: List[Dict[str, str]], header: str) -> str:
    """条目列表 → 提示词段落（- 关键词：描述；不含关联词）。"""
    lines = [header]
    for it in items:
        desc = it.get("description", "")
        lines.append(f"- {it['keyword']}：{desc}" if desc else f"- {it['keyword']}")
    return "\n".join(lines)

class _Target:
    """单个词面匹配目标（正则按需惰性编译）。"""
    __slots__ = ("norm", "compact", "is_latin", "_exact_re", "_compact_re")

    def __init__(self, norm: str, compact: str, is_latin: bool):
        self.norm = norm
        self.compact = compact
        self.is_latin = is_latin
        self._exact_re: Optional[re.Pattern] = None
        self._compact_re: Optional[re.Pattern] = None

    def match_exact(self, hay_n: str) -> bool:
        if self.norm not in hay_n:
            return False
        pat = self._exact_re
        if pat is None:
            if self.is_latin:
                pat = re.compile(rf"(?<![a-z0-9]){re.escape(self.norm)}(?![a-z0-9])")
            else:
                pat = re.compile(rf"(?<![{_CJK_CHARS}]){re.escape(self.norm)}(?![{_CJK_CHARS}])")
            self._exact_re = pat
        return pat.search(hay_n) is not None

    def match_compact(self, hay_n: str, hay_c: str) -> bool:
        if not self.compact or self.compact not in hay_c:
            return False
        pat = self._compact_re
        if pat is None:
            flex = r"[\s_-]*".join(map(re.escape, self.compact))
            pat = re.compile(rf"(?<![a-z0-9]){flex}(?![a-z0-9])")
            self._compact_re = pat
        return pat.search(hay_n) is not None


class _Entry:
    """单标签匹配索引：关键词与关联词各一组目标。"""
    __slots__ = ("idx", "item", "targets")

    def __init__(self, idx: int, item: Dict[str, str]):
        self.idx = idx
        self.item = item
        self.targets: List[_Target] = []
        for text in (item["keyword"], item.get("related", "")):
            norm = _norm(text)
            if not norm:
                continue
            is_latin = _LATIN_RE.search(norm) is not None
            compact = _compact(text) if is_latin else ""
            self.targets.append(_Target(norm, compact, is_latin))

class TermRecall:
    """词条检索提供方：首轮字面召回注入（on/enhanced）+ enhanced 第二轮纯向量召回。"""

    def __init__(self, items: Any, top_k: int = 40, dense=None,
                 vec_threshold: float = 0.45, vec_top_n: int = 20,
                 mode: str = "off", prompt_language: str = "zh"):
        """mode：off / on（字面召回）/ enhanced（追加向量召回，dense 缺失等同 on）；非法值按 off。"""
        norm_items: List[Dict[str, str]] = []
        if isinstance(items, list):
            for it in items:
                if not isinstance(it, dict):
                    continue
                kw = str(it.get("keyword", "") or "").strip()
                if not kw:
                    continue
                norm_items.append({"keyword": kw,
                                   "description": str(it.get("description", "") or "").strip(),
                                   "related": str(it.get("related", "") or "").strip(),
                                   "group": str(it.get("group", "") or "").strip()})

        self.total_items = len(norm_items)
        self.items = norm_items
        self.top_k = max(1, int(40 if top_k is None else top_k))
        self.dense = dense
        self.vec_threshold = max(0.0, min(1.0, float(0.45 if vec_threshold is None else vec_threshold)))
        self.vec_top_n = max(1, int(0 if vec_top_n is None else vec_top_n))
        self.prompt_language = "en" if str(prompt_language or "").strip().lower() == "en" else "zh"
        self._dense_built = False
        self._dense_lock = threading.Lock()

        # 空库一律不注入
        m = str(mode or "").strip().lower()
        self.mode = m if m in ("off", "on", "enhanced") and self.total_items > 0 else "off"

        self._entries = ([_Entry(i, it) for i, it in enumerate(norm_items)]
                         if self.mode in ("on", "enhanced") else [])

    @property
    def has_dense(self) -> bool:
        """enhanced 且向量后端可用（构建失败时被置 None）。"""
        return self.mode == "enhanced" and self.dense is not None

    def recall_literal(self, parts: Dict[str, str]) -> List[Dict[str, str]]:
        """首轮字面召回（关键词+关联词两级匹配，top_k 截断）；仅 on/enhanced 有效。"""
        if self.mode not in ("on", "enhanced") or not self._entries:
            return []
        hay_n = _norm(_FIELD_SEP.join(v for v in parts.values() if v))
        hay_c = _compact(hay_n)

        hits = []
        for e in self._entries:
            kind = self._match(e, hay_n, hay_c)
            if kind is not None:
                hits.append((KIND_SCORE[kind], e.idx, e))
        hits.sort(key=lambda h: (-h[0], h[1]))
        return [e.item for _, _, e in hits[: self.top_k]]

    def merged_injection(self, parts: Dict[str, str], hits: Any,
                         tail_hits: Any = None) -> Tuple[str, List[str]]:
        """tagger 角色/IP 置顶 + 字面召回 + tagger General 补足，共享 top_k 去重。"""
        items: List[Dict[str, str]] = []
        seen = set()
        for it in (hits or ()):
            if not isinstance(it, dict) or not it.get("keyword"):
                continue
            kw = it["keyword"]
            if kw in seen:
                continue
            seen.add(kw)
            items.append(it)
        for it in self.recall_literal(parts):
            if len(items) >= self.top_k:
                break
            if it["keyword"] in seen:
                continue
            seen.add(it["keyword"])
            items.append(it)
        if self.mode in ("on", "enhanced"):
            for it in (tail_hits or ()):
                if len(items) >= self.top_k:
                    break
                if not isinstance(it, dict) or not it.get("keyword"):
                    continue
                kw = it["keyword"]
                if kw in seen:
                    continue
                seen.add(kw)
                items.append(it)
        if not items:
            return "", []
        return build_section(items, _LITERAL_HEADER[self.prompt_language]), [it["keyword"] for it in items]

    def recall_dense(self, parts: Dict[str, str],
                     exclude: Any = (),
                     stop_event: Optional[threading.Event] = None
                     ) -> List[Dict[str, str]]:
        """第二轮向量召回：排除首轮已注入关键词后取 vec_top_n 条；失败或停止返回 []。"""
        if not self.has_dense:
            return []
        ex = {str(k) for k in (exclude or ())}
        try:
            self._ensure_dense_built(stop_event)
            if stop_event is not None and stop_event.is_set():
                return []
            # 超额取回：排除首轮命中后仍能补足 vec_top_n 条
            vec = self.dense.search(parts, top_k=self.vec_top_n + len(ex))
        except Exception as e:
            logger.warning(f"向量召回失败，沿用首轮结果: {e}")
            return []
        out, seen = [], set(ex)
        for m in vec:
            if float(m.get("score", 0.0)) < self.vec_threshold:
                continue
            idx = int(m.get("idx", -1))
            if not (0 <= idx < len(self.items)):
                continue
            kw = self.items[idx]["keyword"]
            if kw in seen:
                continue
            seen.add(kw)
            out.append(self.items[idx])
            if len(out) >= self.vec_top_n:
                break
        return out

    def _ensure_dense_built(self, stop_event: Optional[threading.Event] = None) -> None:
        """惰性构建向量索引一次（items 顺序即 idx，与词条库共用）；停止时放弃。"""
        if self._dense_built:
            return
        if stop_event is not None and stop_event.is_set():
            return
        while not self._dense_lock.acquire(timeout=0.2):
            if stop_event is not None and stop_event.is_set():
                return
        try:
            if self._dense_built:
                return
            try:
                self.dense.build_index(self.items)
                self._dense_built = True
            except Exception:
                self.dense = None
                raise
        finally:
            self._dense_lock.release()

    def warmup_dense(self, stop_event: Optional[threading.Event] = None) -> None:
        """预热：提前构建向量索引（管线启动前调用，避免首个视频承担构建耗时）。"""
        if self.dense is not None and self.mode == "enhanced":
            self._ensure_dense_built(stop_event)

    @staticmethod
    def _match(e: _Entry, hay_n: str, hay_c: str) -> Optional[str]:
        """任一匹配目标两级命中即召回：精确 → 紧凑。"""
        for t in e.targets:
            if t.match_exact(hay_n):
                return "exact"
            if t.match_compact(hay_n, hay_c):
                return "compact"
        return None

    def build_candidates_section(self, candidates: List[Dict[str, str]]) -> str:
        """候选条目 → 第二轮提示词段落。"""
        return build_section(candidates, _CAND_HEADER[self.prompt_language])
