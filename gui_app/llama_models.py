"""llama.cpp 模型扫描、GGUF 头解析与 per-model 参数记忆。"""
from __future__ import annotations

import hashlib
import os
import re
import struct
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .env import APP_ROOT
from batch_rename.utils import safe_int

MODELS_DIR = APP_ROOT / "models"

# ── 默认启动参数 ──
DEFAULTS: Dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 8080,
    "threads": -1,
    "threads_batch": -1,
    "ngl": "all",
    "ctx": 32768,
    "batch": 4096,
    "ubatch": 512,
    "npredict": -1,
    "parallel": 4,
    "timeout": 1200,
    "kv_quant": "",
    "kv_preset": "kv_unified",
    "reasoning_mode": "off",
    "load_mode": "none",
    "image_min_tokens": "",
    "image_max_tokens": "",
    "extra_args": [],
    "alias": "",
    "mmproj": "",
    "mmproj_auto": True,
    "no_mmproj_offload": False,
    "spec_draft_n": "",
    "n_cpu_moe": 0,
    "moe_cache_mib": 0,
}

GLOBAL_ONLY_KEYS = frozenset({
    "model", "auto_run", "show_logs", "models_dir", "last_model",
    "integrate", "enabled",
})

_SHARD_RE = re.compile(r"^(.+)-(\d+)-of-\d+\.gguf$", re.I)
_GGUF_INT_TYPES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 10: "Q", 11: "q"}

_scan_cache_lock = threading.Lock()
_last_scan: Dict[str, Tuple[str, List[Dict[str, Any]]]] = {}


def _abs_dir(d: str) -> str:
    """目录配置归一为绝对路径；空值 = 默认 models/。"""
    d = str(d or "").strip()
    if not d:
        return str(MODELS_DIR)
    p = Path(d)
    return str(p if p.is_absolute() else APP_ROOT / p)


def get_models_dir() -> Path:
    """返回模型文件夹路径。"""
    from .config_store import load_llama_config
    return Path(_abs_dir(load_llama_config().get("models_dir", "")))


def _path_in_dir(p: str, d: str) -> bool:
    """p（绝对路径）是否位于目录 d 下（大小写与分隔符归一）。"""
    if not d:
        return False
    p = os.path.normcase(os.path.normpath(str(p))).replace("\\", "/")
    d = os.path.normcase(os.path.normpath(str(d))).replace("\\", "/").rstrip("/")
    return p == d or p.startswith(d + "/")


def _same_path(a: str, b: str) -> bool:
    try:
        return Path(a) == Path(b)
    except (TypeError, ValueError):
        return False


def _is_mmproj_name(name: str) -> bool:
    return "mmproj" in name.lower()


def _is_mtp_name(name: str) -> bool:
    return name.lower().startswith("mtp")


def _shard_prefix(name: str) -> str:
    m = _SHARD_RE.match(name)
    return m.group(1) if m else ""


def _is_first_shard(name: str) -> bool:
    m = _SHARD_RE.match(name)
    return m is None or int(m.group(2)) == 1


def find_draft_model(model_path: Path, root: Optional[Path] = None) -> Optional[Path]:
    """查找投机解码草稿模型（mtp*.gguf），多个时取体积最小。"""
    try:
        base = root or get_models_dir()
        files = {p for p in model_path.parent.rglob("mtp*.gguf") if p.is_file()}
        if not _same_path(str(model_path.parent), str(base)):
            files.update(p for p in model_path.parent.parent.glob("mtp*.gguf") if p.is_file())
        candidates = [(p.stat().st_size, str(p), p) for p in files]
        return min(candidates)[2] if candidates else None
    except OSError:
        return None


def scan_mmprojs(model_path: Path, root: Optional[Path] = None) -> List[str]:
    """列出模型目录及上一级目录下的 mmproj 投影文件。"""
    d = Path(model_path).parent
    if not d.is_dir():
        return []
    base = root or get_models_dir()
    found = {str(p) for p in d.rglob("*.gguf") if _is_mmproj_name(p.name)}
    if not _same_path(str(d), str(base)):
        found.update(str(p) for p in d.parent.glob("*.gguf") if _is_mmproj_name(p.name))
    return sorted(found)


def pick_mmproj(model_path: Path, mmprojs: List[str]) -> str:
    if not mmprojs:
        return ""
    if len(mmprojs) == 1:
        return mmprojs[0]
    m_tokens = set(re.split(r"[^a-zA-Z0-9]+", Path(model_path).stem.lower()))

    def _score(p: str) -> int:
        p_tokens = set(re.split(r"[^a-zA-Z0-9]+", Path(p).stem.lower()))
        return len(m_tokens & p_tokens)

    return max(sorted(mmprojs), key=_score)


def _read_gguf_meta(path: Path, max_bytes: int = 16 << 20) -> Dict[str, Any]:
    """读取 GGUF 文件头部的 KV 元数据。"""
    try:
        with open(path, "rb") as f:
            head = f.read(max_bytes)
    except OSError:
        return {}
    if len(head) < 28 or head[:4] != b"GGUF":
        return {}
    try:
        ver, = struct.unpack_from("<I", head, 4)
    except struct.error:
        return {}
    if ver not in (1, 2, 3):
        return {}
    out: Dict[str, Any] = {}

    fixed_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def _skip(t: int, pos: int) -> int:
        if t in fixed_sizes:
            nxt = pos + fixed_sizes[t]
            if nxt > len(head):
                raise ValueError("GGUF 截断")
            return nxt
        if t == 8:
            n, = struct.unpack_from("<Q", head, pos)
            nxt = pos + 8 + n
            if nxt > len(head):
                raise ValueError("GGUF 截断")
            return nxt
        if t == 9:
            at, cnt = struct.unpack_from("<IQ", head, pos)
            pos += 12
            if at in fixed_sizes:
                nxt = pos + fixed_sizes[at] * cnt
                if nxt > len(head):
                    raise ValueError("GGUF 截断")
                return nxt
            for _ in range(cnt):
                pos = _skip(at, pos)
            return pos
        raise ValueError(f"未知 GGUF 类型: {t}")

    def _val(t: int, pos: int):
        if t in _GGUF_INT_TYPES:
            fmt = "<" + _GGUF_INT_TYPES[t]
            v, = struct.unpack_from(fmt, head, pos)
            return v, pos + struct.calcsize(fmt)
        if t == 6:
            v, = struct.unpack_from("<f", head, pos)
            return v, pos + 4
        if t == 7:
            return bool(head[pos]), pos + 1
        if t == 8:
            n, = struct.unpack_from("<Q", head, pos)
            pos += 8
            if pos + n > len(head):
                raise ValueError("GGUF 字符串截断")
            return head[pos:pos + n].decode("utf-8", "replace"), pos + n
        if t == 9:
            at, cnt = struct.unpack_from("<IQ", head, pos)
            if cnt > 256:
                return None, _skip(t, pos)
            pos += 12
            arr = []
            for _ in range(cnt):
                v, pos = _val(at, pos)
                arr.append(v)
            return arr, pos
        if t == 12:
            v, = struct.unpack_from("<d", head, pos)
            return v, pos + 8
        raise ValueError(f"未知 GGUF 类型: {t}")

    try:
        _, kv_count = struct.unpack_from("<QQ", head, 8)
        pos = 24
        for _ in range(kv_count):
            n, = struct.unpack_from("<Q", head, pos)
            pos += 8
            if pos + n > len(head):
                break
            key = head[pos:pos + n].decode("utf-8", "replace")
            pos += n
            t, = struct.unpack_from("<I", head, pos)
            pos += 4
            if t == 9 and key.startswith("tokenizer."):
                pos = _skip(t, pos)
                continue
            val, pos = _val(t, pos)
            if val is not None:
                out[key] = val
    except (struct.error, IndexError, OverflowError, ValueError):
        return out
    return out


def _extract_model_info(meta: Dict[str, Any]) -> Dict[str, Any]:
    """从 GGUF 元数据提取 ctx/层数/专家数/NextN 层数。"""
    arch = meta.get("general.architecture") or ""
    if not arch:
        return {"ctx": 0, "layers": 0, "experts": 0, "nextn": 0, "moe": False}
    prefix = f"{arch}."

    def g(key: str) -> int:
        v = meta.get(prefix + key)
        if v is None or isinstance(v, list):
            return 0
        try:
            return int(v)
        except (ValueError, TypeError):
            return 0

    ctx = g("context_length")
    layers = g("block_count")
    experts = g("expert_count")
    nextn = g("nextn_predict_layers")
    return {"ctx": ctx, "layers": layers, "experts": experts,
            "nextn": nextn, "moe": experts > 1}


def model_layers(model_path: Path) -> int:
    return int(_extract_model_info(_read_gguf_meta(model_path))["layers"])


def _dir_fingerprint(base: Path) -> str:
    """模型目录指纹：所有 *.gguf 的（相对路径, 大小, mtime_ns）。"""
    entries = []
    for p in base.rglob("*.gguf"):
        try:
            st = p.stat()
            entries.append((str(p.relative_to(base)), st.st_size, st.st_mtime_ns))
        except OSError:
            entries.append((str(p.relative_to(base)), -1, -1))
    digest = hashlib.sha1()
    for e in sorted(entries):
        digest.update(repr(e).encode("utf-8", "surrogatepass"))
    return digest.hexdigest()


def _load_scan_cache() -> Dict[str, Any]:
    try:
        from .workspace_paths import LLAMA_SCAN_CACHE_FILE
        from .workspace_store import read_json_cached
        return read_json_cached(LLAMA_SCAN_CACHE_FILE)
    except Exception:
        return {}


def _save_scan_cache(models_dir: str, fingerprint: str,
                     models: List[Dict[str, Any]]) -> None:
    try:
        from .workspace_paths import LLAMA_SCAN_CACHE_FILE
        from .workspace_store import write_json
        data = _load_scan_cache()
        dirs = data.setdefault("dirs", {})
        dirs[models_dir] = {"fingerprint": fingerprint, "models": models}
        write_json(LLAMA_SCAN_CACHE_FILE, data)
    except Exception:
        pass


def _scan_full(base: Path) -> List[Dict[str, Any]]:
    """全量扫描：过滤主模型，合片统计大小，读 GGUF 头并聚合 mmproj。"""
    all_gguf = sorted(base.rglob("*.gguf"))
    models = [p for p in all_gguf
              if not _is_mmproj_name(p.name) and not _is_mtp_name(p.name)
              and _is_first_shard(p.name)]

    mmprojs_all = sorted(str(p) for p in all_gguf if _is_mmproj_name(p.name))
    shards: Dict[Tuple[str, str], List[Path]] = {}
    for p in all_gguf:
        prefix = _shard_prefix(p.name)
        if prefix:
            shards.setdefault((str(p.parent), prefix), []).append(p)

    out = []
    draft_cache: Dict[Path, Optional[Path]] = {}
    for p in models:
        pdir = p.parent
        prefix = _shard_prefix(p.name)
        if prefix:
            files = shards[(str(pdir), prefix)]
            name = prefix + ".gguf"
        else:
            files, name = [p], p.name
        size_mb = 0.0
        for f in files:
            try:
                size_mb += f.stat().st_size / (1024 * 1024)
            except OSError:
                pass
        info = _extract_model_info(_read_gguf_meta(p))
        if pdir in draft_cache:
            draft = draft_cache[pdir]
        else:
            draft = find_draft_model(p, root=base)
            draft_cache[pdir] = draft
        near = {pdir} if _same_path(str(pdir), str(base)) else {pdir, pdir.parent}
        mmprojs = [m for m in mmprojs_all
                   if Path(m).parent in near or _path_in_dir(m, str(pdir))]
        out.append({
            "name": name, "path": str(p), "size_mb": round(size_mb, 1),
            "mmprojs": mmprojs,
            "pick_mmproj": pick_mmproj(p, mmprojs),
            "mtp_draft": str(draft) if draft else "",
            "moe": info["moe"],
            "expert_count": info["experts"],
            "ctx": info["ctx"],
            "layers": info["layers"],
            "nextn": info["nextn"],
        })
    return out


def scan_models(models_dir: Optional[Path] = None,
                force: bool = False) -> List[Dict[str, Any]]:
    """扫描模型文件夹下的 .gguf 模型（排除 mmproj 与分片非首片）。"""
    base = models_dir or get_models_dir()
    if not base.is_dir():
        return []
    with _scan_cache_lock:
        fp = _dir_fingerprint(base)
        hit = _last_scan.get(str(base))
        if hit and hit[0] == fp:
            return hit[1]
        cached = _load_scan_cache().get("dirs", {}).get(str(base))
        if cached and cached.get("fingerprint") == fp:
            models = cached.get("models") or []
            _last_scan[str(base)] = (fp, models)
            return models
        out = _scan_full(base)
        _save_scan_cache(str(base), fp, out)
        _last_scan[str(base)] = (fp, out)
        return out


# ── per-model 参数记忆 ──

def model_cfg_for(path: str, cfgs: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """按路径取 per-model 配置，返回 (实际键, 配置)；大小写/分隔符不同也能命中。"""
    if not isinstance(cfgs, dict):
        return path, {}
    cfg = cfgs.get(path)
    if isinstance(cfg, dict):
        return path, cfg
    for key, val in cfgs.items():
        if isinstance(val, dict) and _same_path(key, path):
            return key, val
    return path, {}


def model_config_updates(params: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """从提交的完整参数中拆分 per-model 更新（剔除全局键）。"""
    model = str(params.get("model") or "")
    if not model:
        return "", {}
    updates: Dict[str, Any] = {}
    for k, v in params.items():
        if k in GLOBAL_ONLY_KEYS:
            continue
        if k in ("n_cpu_moe", "moe_cache_mib"):
            try:
                n = int(v or 0)
            except (ValueError, TypeError):
                n = 0
            updates[k] = n if n > 0 else None
        else:
            updates[k] = v
    return model, updates


def apply_model_configs(params: Dict[str, Any]) -> bool:
    """把提交参数合并进指定模型的 per-model 配置。"""
    from .config_store import update_llama_model_configs
    model, updates = model_config_updates(params)
    if not model or not updates:
        return False

    def _mutate(mcfgs):
        key, _ = model_cfg_for(model, mcfgs)
        if key != model:
            mcfgs.pop(key, None)
        entry = mcfgs.setdefault(model, {})
        for k, v in updates.items():
            if v is None:
                entry.pop(k, None)
            else:
                entry[k] = v
        return mcfgs

    update_llama_model_configs(_mutate)
    return True


def ensure_model_configs(models: List[Dict[str, Any]]) -> Dict[str, Any]:
    """为扫描到的新模型初始化 per-model 配置。"""
    from .config_store import load_llama_model_configs, update_llama_model_configs
    by_path = {str(m["path"]): m for m in models if m.get("path")}
    if not by_path:
        return {}
    mcfgs = load_llama_model_configs()
    missing = [p for p in by_path if p not in mcfgs]
    if missing:

        def _mutate(inner):
            for p in missing:
                entry = dict(DEFAULTS)
                mctx = safe_int(by_path[p].get("ctx"), 0)
                entry["ctx"] = min(DEFAULTS["ctx"], mctx) if mctx > 0 else DEFAULTS["ctx"]
                entry.pop("n_cpu_moe", None)
                entry.pop("moe_cache_mib", None)
                inner[p] = entry
            return inner

        update_llama_model_configs(_mutate)
        mcfgs = load_llama_model_configs()
    return mcfgs


def purge_stale_after_dir_change(old_dir: str, new_dir: str) -> bool:
    """模型目录变更后清理失效的 per-model 配置与 last_model。"""
    from .config_store import (
        load_llama_config, load_llama_model_configs,
        update_llama_config, update_llama_model_configs,
    )
    if str(old_dir or "") == str(new_dir or ""):
        return False
    nd = _abs_dir(new_dir)
    mcfgs = load_llama_model_configs()
    stale = [p for p in mcfgs if not _path_in_dir(p, nd)]
    lm = str(load_llama_config().get("last_model") or "")
    lm_stale = bool(lm) and not _path_in_dir(lm, nd)
    if not stale and not lm_stale:
        return False

    if stale:
        def _mutate(inner):
            for p in stale:
                inner.pop(p, None)
            return inner

        update_llama_model_configs(_mutate)
    if lm_stale:
        def _mutate_cfg(c):
            c.pop("last_model", None)
            return c

        update_llama_config(_mutate_cfg)
    return True
