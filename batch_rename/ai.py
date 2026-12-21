"""AI 分析与 JSON 提取。"""
import json
import random
import re
import threading
from pathlib import Path
from typing import List, Optional, Dict, Any, NamedTuple, Sequence

from .env import logger
from .dependencies import bindings, DependencyError
from .config import Config, OpenAIClient
from .types import Frame


# ── AI 上下文溢出错误检测关键词 ──
_CONTEXT_ERROR_KEYWORDS = (
    "context_length_exceeded", "context length", "max_length",
    "maximum context length", "maximum token", "message too long",
    "reduce the length", "too many tokens",
)


def is_context_error(err_msg: str) -> bool:
    """判断错误信息是否为上下文窗口溢出。"""
    lower = err_msg.lower()
    return any(k in lower for k in _CONTEXT_ERROR_KEYWORDS)


# ── 可立即重试的 AI 解析异常 ──
class AIFormatError(ValueError):
    """AI 输出 JSON 格式错误（可立即重试，无需退避）。"""


class AITitleEmptyError(ValueError):
    """AI 返回的 title 为空（可立即重试，无需退避）。"""


def _strip_trailing_commas(s: str) -> str:
    """删除紧邻 } 或 ] 的尾随逗号。"""
    out: List[str] = []
    in_string = False
    escape_next = False
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        if escape_next:
            escape_next = False
            out.append(ch)
            i += 1
            continue
        if in_string:
            if ch == '\\':
                escape_next = True
            elif ch == '"':
                in_string = False
            out.append(ch)
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == ',':
            j = i + 1
            while j < n and s[j] in ' \t\r\n':
                j += 1
            if j < n and s[j] in '}]':
                i += 1
                continue
        out.append(ch)
        i += 1
    return ''.join(out)


def _extract_first_json(text: str, require_key: Optional[str] = "title") -> Optional[Dict[str, Any]]:
    """提取首个完整合法的 JSON 对象。"""
    search_from = 0
    text_len = len(text)
    while search_from < text_len:
        start = text.find('{', search_from)
        if start == -1:
            return None
        depth = 0
        in_string = False
        escape_next = False
        for i in range(start, text_len):
            ch = text[i]
            if escape_next:
                escape_next = False
                continue
            if in_string and ch == '\\':
                escape_next = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    if require_key is None:
                        try:
                            return json.loads(candidate, strict=False)
                        except json.JSONDecodeError:
                            search_from = i + 1
                            break
                    try:
                        obj = json.loads(candidate, strict=False)
                    except json.JSONDecodeError:
                        try:
                            obj = json.loads(_strip_trailing_commas(candidate), strict=False)
                        except json.JSONDecodeError:
                            search_from = i + 1
                            break
                    if isinstance(obj, dict) and any(k.lower() == require_key for k in obj):
                        return obj
                    search_from = i + 1
                    break
        else:
            # 该 { 无配对，从下一个 { 继续
            search_from = start + 1
            continue
    return None


class AnalyzeResult(NamedTuple):
    """analyze_frames 结果；recalled=-1 表示未发生向量召回（完成日志不追加召回后缀）。"""
    title: str
    plot: str
    tags: List[str]
    retries: int
    err_msg: str
    # error_kind: "" 成功 / format / empty / api / server / retryable / cancel / other
    error_kind: str = ""
    thumb_time: str = ""
    raw: str = ""
    recalled: int = -1
    recalled_keywords: Sequence[str] = ()


def _fmt_hms(seconds: float) -> str:
    """秒 → HH:MM:SS（四舍五入到秒，小时位补零）。"""
    total = max(0, int(seconds + 0.5))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


_THUMB_TIME_RE = re.compile(r"\d{1,3}:\d{2}:\d{2}")


def _build_messages(frames: List[Frame], config: Config, video_path: str,
                    duration: float, container_title: str = "",
                    extra_meta: str = "", recall_section: str = "") -> list:
    """构建 API 请求消息；recall_section 为首轮注入的字面召回标签段落（无命中传空）。"""
    vid_name = Path(video_path).name
    en = str(getattr(config, "prompt_language", "zh")).lower() == "en"
    dur_str = _fmt_hms(duration) if duration > 0 else ("Unknown" if en else "未知")
    if en:
        meta_parts = [f"- Original filename: {vid_name}", f"- Video duration: {dur_str}"]
        if container_title:
            meta_parts.append(f"- Container title: {container_title}")
        meta_info = "\n\n[Auxiliary Reference Info]\n" + "\n".join(meta_parts)
    else:
        meta_parts = [f"- 原始文件名: {vid_name}", f"- 视频总时长: {dur_str}"]
        if container_title:
            meta_parts.append(f"- 容器标题: {container_title}")
        meta_info = "\n\n[辅助参考信息]\n" + "\n".join(meta_parts)
    if extra_meta:
        meta_info += "\n\n" + extra_meta

    messages = []
    if config.system_prompt:
        messages.append({"role": "system", "content": config.system_prompt})

    user_content = []
    for frame in frames:
        if config.frame_time_tags:
            user_content.append({"type": "text", "text": f"\n{_fmt_hms(frame.ts)}:"})
        user_content.append({"type": "image_url",
                             "image_url": {"url": f"data:image/jpeg;base64,{frame.b64}"}})
    user_content.append({"type": "text", "text": meta_info})
    user_content.append({"type": "text",
                         "text": config.prompt + ("\n\n" + recall_section if recall_section else "")})
    messages.append({"role": "user", "content": user_content})
    if config.debug_log:
        parts = []
        if config.system_prompt:
            parts.append(f"[system 预设 {len(config.system_prompt)} 字]")
        parts += [f"{_fmt_hms(f.ts)}: [图片]" if config.frame_time_tags else "[图片]"
                  for f in frames]
        parts.append("\n" + meta_info.lstrip("\n"))
        parts.append(f"[任务提示预设 {len(config.prompt)} 字]")
        if recall_section:
            parts.append(recall_section)
        logger.info("[debug] LLM 输入 ━━ " + vid_name + "\n" + "\n".join(parts))
    return messages


def _parse_ai_response(raw: str) -> Dict[str, Any]:
    """从响应提取并解析 JSON。"""
    raw = raw.lstrip("\ufeff")
    try:
        data = json.loads(raw, strict=False)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict):
        return data
    data = _extract_first_json(raw, require_key="title")
    if data is None:
        logger.debug(f"原始内容: {raw[:200]}...")
        raise AIFormatError("AI 输出格式错误 (未检测到包含 title 的完整JSON结构)")
    return data


def _get_ci(data: Dict[str, Any], key: str) -> Any:
    """大小写不敏感取键。"""
    key = key.lower()
    for k, v in data.items():
        if k.lower() == key:
            return v
    return None


def _clean_tags(tags: Any) -> List[str]:
    """去重标签列表（字符串输入切分兜底）。"""
    if isinstance(tags, str):
        tags = re.split(r"[,、，]", tags)
    elif not isinstance(tags, list):
        return []
    seen: set = set()
    unique: list = []
    for t in tags:
        if not t:
            continue
        s = str(t).strip()
        s_lower = s.lower()
        if s_lower not in seen:
            seen.add(s_lower)
            unique.append(s)
    return unique


def _call_and_parse(client: OpenAIClient, model: str, messages: list,
                    config: Config, stop_event: threading.Event,
                    slot_id: Optional[int] = None) -> AnalyzeResult:
    """单次调用 AI 并解析响应；slot_id 非 None 时透传 llama-server 槽位固定参数。"""
    kwargs = {
        "model": model,
        "messages": messages,
        "timeout": config.ai_timeout,
    }
    if slot_id is not None:
        kwargs["extra_body"] = {"id_slot": int(slot_id)}
    if config.enforce_json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    box: dict = {}

    def _do_call():
        try:
            box["resp"] = client.chat.completions.create(**kwargs)
        except Exception as e:
            box["err"] = e

    t = threading.Thread(target=_do_call, daemon=True)
    t.start()
    while t.is_alive():
        if stop_event.wait(0.2):
            return AnalyzeResult("", "", [], 0, "已取消", "cancel")
        t.join(timeout=0.2)
    if "err" in box:
        raise box["err"]
    resp = box.get("resp")

    if not (resp.choices and resp.choices[0].message):
        raise ValueError("AI 返回空内容")
    raw = (resp.choices[0].message.content or "").strip()
    data = _parse_ai_response(raw)
    title = str(data.get("title") or _get_ci(data, "title") or "").strip('"\'').strip()
    plot = str(data.get("plot") or _get_ci(data, "plot") or "").strip()
    tags = _clean_tags(data.get("tags") or _get_ci(data, "tags") or [])
    thumb_time = str(data.get("thumb_time") or _get_ci(data, "thumb_time") or "").strip()
    if not _THUMB_TIME_RE.fullmatch(thumb_time):
        thumb_time = ""
    if not title:
        raise AITitleEmptyError("AI 返回的 title 为空")
    return AnalyzeResult(title, plot, tags, 0, "", thumb_time=thumb_time, raw=raw)


def _api_status_cls():
    """返回 bindings.APIStatusError 类，依赖未加载时抛 DependencyError。"""
    cls = bindings.APIStatusError
    if cls is None:
        raise DependencyError("openai 依赖未加载，请先调用 ensure_dependencies()")
    return cls


def _error_kind_of(e: Exception) -> str:
    """对异常进行错误分类，返回 error_kind 字符串。"""
    if isinstance(e, _api_status_cls()):
        sc = getattr(e, "status_code", None)
        # 429/5xx 可重试，其余 4xx 终止
        if sc == 429 or (isinstance(sc, int) and 500 <= sc < 600):
            return "retryable"
        return "server"
    if isinstance(e, bindings.retryable_errors):
        return "retryable"
    if isinstance(e, ValueError):
        return "empty"
    return "other"


_KIND_PREFIX = {
    "server": "服务器错误",
    "retryable": "可重试",
    "empty": "空内容",
    "other": "未知错误",
}

# 退避策略：线性递增封顶 + 随机抖动
_BACKOFF_BASE_SEC = 2.0
_BACKOFF_MAX_SEC = 30.0


def _retry_after_secs(e: Exception) -> Optional[float]:
    """从 429 响应的 Retry-After 头提取服务端建议等待秒数，无则返回 None。"""
    try:
        resp = getattr(e, "response", None)
        if resp is None:
            return None
        ra = resp.headers.get("Retry-After")
        return float(ra) if ra else None
    except (TypeError, ValueError):
        return None


def _backoff_secs(e: Exception, attempt: int) -> float:
    """计算退避等待秒数。"""
    ra = _retry_after_secs(e)
    if ra is not None and ra > 0:
        return min(ra, _BACKOFF_MAX_SEC)
    return min(_BACKOFF_BASE_SEC * (attempt + 1), _BACKOFF_MAX_SEC) + random.uniform(0, 1)


def _handle_retryable_error(e: Exception, attempt: int, max_attempts: int,
                            stop_event: threading.Event) -> Optional[AnalyzeResult]:
    """处理一次可重试异常：返回 None 表示退避后继续，返回结果表示终止。"""
    label = f"{attempt + 1}/{max_attempts}"

    # APIStatusError：限流(429)与 5xx 可重试；其余（如 4xx 配置错误）直接终止不重试
    if isinstance(e, _api_status_cls()):
        sc = e.status_code
        if not (sc == 429 or (isinstance(sc, int) and 500 <= sc < 600)):
            logger.error(f"API 错误: {e}")
            return AnalyzeResult("", "", [], attempt, f"API错误: {e}", "api")

    kind = _error_kind_of(e)
    logger.warning(f"{_KIND_PREFIX[kind]} ({label}): {e}")
    if stop_event.wait(_backoff_secs(e, attempt)):
        return AnalyzeResult("", "", [], attempt, "已取消", "cancel")
    return None


_REFINE_INSTRUCTION = {
    "zh": (
        "请以画面为最高依据，对首轮 JSON 进行修订：\n"
        "1. tags：仅当对应角色/IP/概念确实出现时，采用词条中文名并统一首轮同义自造词；严禁塞入未出现词条。\n"
        "2. plot：仅在词条用词更准确时微调润色，保持150—300字与原约束，严禁提及词条或检索来源。\n"
        "3. title：仅在词条明显更准确时优化用词。\n"
    ),
    "en": (
        "Refine the round-1 JSON using the keyframes as ultimate truth (keep all text fields in Simplified Chinese):\n"
        "1. tags: Only when a candidate's character/IP/concept genuinely appears, adopt its Chinese name and "
        "unify round-1 synonyms; never add unconfirmed terms.\n"
        "2. plot: Polish only when a term improves accuracy; keep the 150-300 Chinese-character limit and "
        "never mention the glossary or retrieval source.\n"
        "3. title: Update wording only if a candidate clearly improves accuracy.\n"
    ),
}
_REFINE_THUMB = {
    "zh": "4. thumb_time：保持首轮结果不变。\n",
    "en": "4. thumb_time: Keep the round-1 value unchanged.\n",
}
_REFINE_TAIL = {
    "zh": "输出完整修订后 JSON（结构、字段顺序与首轮一致），勿输出任何其他内容。",
    "en": "Output the complete revised JSON matching the exact round-1 schema and field order, with no extra text.",
}


def _refine_round(client: OpenAIClient, model: str, messages: list,
                  result: AnalyzeResult, config: Config,
                  stop_event: threading.Event, video_path: str,
                  container_title: str, extra_meta: str,
                  slot_id: Optional[int], term_recall,
                  literal_keywords: Sequence[str] = ()) -> AnalyzeResult:
    """第二轮：纯向量召回（排除首轮已注入关键词）→ 追加候选请求修订，失败沿用首轮。"""
    parts = {
        "plot": result.plot,
        "tags": " ".join([*result.tags, result.title]),
        "filename": " ".join(x for x in (Path(video_path).stem, container_title) if x),
        "aux": extra_meta,
    }
    candidates = term_recall.recall_dense(parts, exclude=literal_keywords,
                                          stop_event=stop_event)
    if stop_event.is_set():
        return AnalyzeResult("", "", [], 0, "已取消", "cancel")
    if not candidates:
        if config.debug_log:
            logger.info("[debug] 二轮：无向量候选，跳过 ━━ " + Path(video_path).name)
        return result._replace(recalled=0, recalled_keywords=[])
    keywords = [it["keyword"] for it in candidates]

    # frame_time_tags==2 时提示词模板才含 thumb_time 字段
    language = "en" if str(getattr(config, "prompt_language", "zh")).lower() == "en" else "zh"
    thumb_line = _REFINE_THUMB[language] if config.frame_time_tags == 2 else ""
    instruction = _REFINE_INSTRUCTION[language]
    tail = _REFINE_TAIL[language]
    cand_sec = term_recall.build_candidates_section(candidates)
    refine_prompt = cand_sec + "\n\n" + instruction + thumb_line + tail
    if config.debug_log:
        n_img = sum(1 for b in messages[-1]["content"] if b.get("type") == "image_url")
        instr_len = len(instruction) + len(thumb_line) + len(tail)
        logger.info("[debug] LLM 二轮修订 ━━ " + Path(video_path).name + "\n"
                    + f"[沿用首轮输入：{n_img} 图片 + 预设]\n"
                    + f"[assistant 首轮回复 {len(result.raw)} 字]:\n{result.raw}\n"
                    + cand_sec + "\n"
                    + f"[修订指令 {instr_len} 字]")
    msgs = messages + [
        {"role": "assistant", "content": result.raw},
        {"role": "user", "content": refine_prompt},
    ]
    refined: Optional[AnalyzeResult] = None
    for _attempt in range(2):
        if stop_event.is_set():
            return AnalyzeResult("", "", [], 0, "已取消", "cancel")
        try:
            refined = _call_and_parse(client, model, msgs, config, stop_event,
                                      slot_id=slot_id)
            break
        except (AIFormatError, AITitleEmptyError):
            continue  # 格式错误：立即重试一次
        except Exception:
            # 第二轮失败沿用首轮
            return result._replace(recalled=len(candidates), recalled_keywords=keywords)
    if refined is not None and refined.error_kind == "cancel":
        return refined
    if refined is None or not refined.title:
        return result._replace(recalled=len(candidates), recalled_keywords=keywords)

    return AnalyzeResult(refined.title, refined.plot, refined.tags, result.retries, "",
                         thumb_time=refined.thumb_time or result.thumb_time,
                         raw=refined.raw, recalled=len(candidates),
                         recalled_keywords=keywords)


def analyze_frames(
    client: OpenAIClient, model: str, frames: List[Frame], config: Config,
    stop_event: threading.Event, video_path: str, duration: float,
    container_title: str = "", extra_meta: str = "",
    literal_meta: Optional[str] = None,
    tagger_hits: Optional[List[Dict[str, str]]] = None,
    slot_id: Optional[int] = None, term_recall=None,
) -> AnalyzeResult:
    """调用 AI 分析关键帧；literal_meta（tagger C 段名单）作字面召回查询词，
    tagger_hits（A 组条目）直接置顶注入；enhanced 追加第二轮向量召回修订。"""
    if not frames:
        logger.warning("无有效帧可发送")
        return AnalyzeResult("", "", [], 0, "无有效帧", "other")

    recall_section = ""
    lit_keywords: List[str] = []
    if term_recall is not None:
        recall_section, lit_keywords = term_recall.merged_injection({
            "filename": " ".join(x for x in (Path(video_path).stem, container_title) if x),
            "aux": literal_meta or "",
        }, tagger_hits)
    messages = _build_messages(frames, config, video_path, duration,
                               container_title, extra_meta,
                               recall_section=recall_section)
    max_attempts = config.retry_times + 1
    last_error = "未知错误"
    last_error_kind = "other"

    result: Optional[AnalyzeResult] = None
    for attempt in range(max_attempts):
        if stop_event.is_set():
            return AnalyzeResult("", "", [], attempt, "已取消", "cancel")
        try:
            result = _call_and_parse(client, model, messages, config, stop_event,
                                     slot_id=slot_id)
            break
        except (AIFormatError, AITitleEmptyError) as e:
            # 格式错误 / title 空：立即重试，不退避
            last_error = str(e)
            last_error_kind = "format"
            logger.warning(f"{e} ({attempt + 1}/{max_attempts})，立即重试...")
            continue
        except Exception as e:
            result = _handle_retryable_error(e, attempt, max_attempts, stop_event)
            if result is not None:
                return result
            last_error = str(e)
            last_error_kind = _error_kind_of(e)
            continue

    if result is None:
        return AnalyzeResult("", "", [], config.retry_times, last_error, last_error_kind)

    if term_recall is not None and term_recall.has_dense \
            and result.title and not stop_event.is_set():
        result = _refine_round(client, model, messages, result, config, stop_event,
                               video_path, container_title, extra_meta,
                               slot_id, term_recall, lit_keywords)
    # 首轮字面注入不计入 recalled（完成日志不追加召回后缀）
    return result._replace(retries=attempt)
