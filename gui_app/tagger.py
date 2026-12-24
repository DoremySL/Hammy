"""Hammy-tagger：安装、模型管理、抽帧复用与推理子进程（推理/构建脚本在模型仓库内）。"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from batch_rename.subprocess_registry import register_subprocess, unregister_subprocess
from batch_rename.env import SUBPROCESS_KWARGS
from batch_rename.config import Config
from batch_rename.utils import force_rmtree, safe_int
from batch_rename.video import probe_and_extract_point_keyframes
from .env import APP_ROOT, PYTHON_EXE, make_logger
from .js_push import js_pusher
from . import installer
from .installer import (
    ensure_uv_and_mirror as _ensure_uv_and_mirror,
    make_step_download_progress,
    pick_nvidia_mirror as _pick_nvidia_mirror,
    run_subprocess_streaming as _run_subprocess_streaming,
    InstallSteps,
    UV_TIMEOUT_SEC,
    unlink_quiet,
    venv_python_path,
    write_params_tempfile,
    terminate_proc,
)

# ── 路径常量 ──
TAGGER_DIR = APP_ROOT / "Tagger"
VENV_DIR = TAGGER_DIR / "venv"
MODEL_DIR = TAGGER_DIR / "models"  # 模型根目录（魔搭 作者/仓库 布局）

REPO_ID = "DoremySL/Hammy-tagger-onnx"  # v5 单引擎动态五档仓库

TAG_THRESHOLD = 0.75
TAGGER_MAX_SIDE = 672
PRESET_TERMS_FILE = "preset_terms.json"  # 模型仓库预设标签包（安装时导入词条检索）
# 库分组：A=角色/IP（preset char/ip 段，置顶注入）；C=preset general 段（查询词召回）
GROUP_CHAR_IP = "Hammy-tagger"
_SEC_KEYS = ("character_tags", "ip_tags", "general_tags")

# 仓库文件：共享文件长期保留，构建脚本仅 TRT 安装期需要
SHARED_FILES = ("config.json", "char_ip_map.json", PRESET_TERMS_FILE,
                "hammy_tagger.py", "hammy_server.py")
TRT_FILES = ("build_trt.py",)
PROBE_FILE = "webgpu_probe.py"
_CRITICAL_SHARED = ("config.json", "char_ip_map.json", "hammy_tagger.py", "hammy_server.py")

# 依赖锁定测试版本
_WEBGPU_PACKAGES = ("numpy", "pillow", "onnxruntime==1.32.0",
                    "onnxruntime-ep-webgpu==0.6.0")
_CPU_PACKAGES = ("numpy", "pillow", "onnxruntime==1.32.0")


# 子进程超时
_INSTALL_TIMEOUT_SEC = 2400.0
_BUILD_TIMEOUT_SEC = 1800.0
_PROBE_TIMEOUT_SEC = 60.0
_INFERENCE_BASE_SEC = 240.0
_INFERENCE_PER_VIDEO_SEC = 120.0
_CLOSE_GRACE_SEC = 30.0   # close() 优雅等待上限


_log = make_logger("tagger")


def _repo_dir() -> Path:
    """模型仓库本地目录。"""
    return MODEL_DIR / REPO_ID


def _engines_dir() -> Path:
    return _repo_dir() / "engines"


def _engine_path() -> Path:
    return _engines_dir() / "tagger.trt"


def _onnx_path(precision: str) -> Path:
    return _repo_dir() / f"{precision}-onnx" / "tagger.onnx"


def _server_script() -> Path:
    return _repo_dir() / "hammy_server.py"


def get_mirrors_info() -> Dict[str, Any]:
    """返回 tagger 安装弹窗数据（GPU 检测与推荐后端）。"""
    gpu = installer.detect_gpu_cached()
    issue = installer.trt_gpu_issue(gpu)
    return {
        "gpu": gpu,
        "gpu_issue": issue,
        "recommended_backend": "webgpu" if issue else "trt",
    }


def _resolve_precision(gpu: Dict[str, Any]) -> str:
    """按显卡解析引擎精度（无 Tensor Core 的卡用 fp32）。"""
    if installer.gpu_has_tensor_core(gpu.get("gpu_name") or ""):
        return "fp16"
    return "fp32"


def _onnx_precision(cfg: Dict[str, Any]) -> str:
    """读取配置中记录的 ONNX 精度（默认 fp32）。"""
    precision = str(cfg.get("precision") or "")
    return precision if precision in ("fp16", "fp32") else "fp32"


_lib_cache: Dict[str, Any] = {"sig": None, "map": None}


def load_term_library_map() -> Optional[Dict[str, Dict[str, str]]]:
    """词条库英文名 → {zh, desc, group}（A/C 组全量）；None = 库缺失/空。"""
    from . import term_store
    from .workspace_paths import WORKSPACE_DB_FILE
    global _lib_cache
    try:
        st = WORKSPACE_DB_FILE.stat()
        sig = (str(WORKSPACE_DB_FILE), st.st_mtime_ns, st.st_size, term_store.term_library_version())
    except OSError:
        _lib_cache = {"sig": None, "map": None}
        return None
    if _lib_cache["sig"] == sig:
        return _lib_cache["map"]
    mapping: Optional[Dict[str, Dict[str, str]]] = None
    try:
        rows = term_store.load_tagger_term_rows()
        if rows is not None:
            lib: Dict[str, Dict[str, str]] = {}
            dup: List[str] = []
            for zh, desc, en, grp in rows:
                if not en or not zh:
                    continue
                key = en.lower()
                if key in lib:
                    dup.append(en)
                    continue
                lib[key] = {"zh": zh, "desc": desc, "group": grp}
            if lib:
                mapping = lib
            if dup:
                js_pusher.push("appendLog", "[词条检索] 词条库存在重复英文名（取首见为准，请清理）: "
                               + ", ".join(sorted(set(dup))), "info")
    except Exception as e:
        _log(f"[词条检索] 词条库解析失败，本次不过滤降级为仅英文: {e}")
        mapping = None
    _lib_cache = {"sig": sig, "map": mapping}
    return mapping


def import_preset_terms(log_fn: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """安装尾部导入预设标签包到词条检索库（幂等，按英文名去重）。"""
    from .term_store import import_terms
    from .workspace_store import read_json
    src = _repo_dir() / PRESET_TERMS_FILE
    if not src.is_file():
        _log("[词条检索] 预设标签包缺失，跳过导入", log_fn)
        return {"imported": 0, "skipped": 0, "missing": True}
    data = read_json(src, None)
    if isinstance(data, dict):
        data = data.get("items")
    entries = data if isinstance(data, list) else None
    if not entries:
        _log("[词条检索] 预设标签包格式无效，跳过导入", log_fn)
        return {"imported": 0, "skipped": 0}
    r = import_terms(entries)
    _log(f"[词条检索] 预设标签导入完成: 新增 {r['imported']} 条，跳过 {r['skipped']} 条（已存在）", log_fn)
    return {"imported": r["imported"], "skipped": r["skipped"], "mode": r["mode"]}


def tagger_injection(entry: Dict[str, Any], lib: Optional[Dict[str, Dict[str, str]]],
                     gen_n: int,
                     disabled_groups: Iterable[str] = ()) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """entry → (A 组置顶条目, C 组 General 条目)，均按分数降序并跳过停用分组。"""
    if lib is None:
        return [], []
    disabled = set(disabled_groups)
    hits, general_hits = [], []
    for key in _SEC_KEYS:
        for t in (entry.get(key) or []):
            name = str(t.get("name") or "")
            v = lib.get(name.lower())
            if v is None or v["group"] in disabled:
                continue
            item = {"keyword": v["zh"], "related": name,
                    "description": v["desc"], "group": v["group"]}
            score = -float(t.get("score") or 0)
            if v["group"] == GROUP_CHAR_IP:
                hits.append((score, item))
            else:
                general_hits.append((score, item))
    hits.sort(key=lambda h: h[0])
    general_hits.sort(key=lambda h: h[0])
    return [h[1] for h in hits], [g[1] for g in general_hits[:max(0, gen_n)]]


def filter_display_tags(entry: Dict[str, Any],
                        lib: Optional[Dict[str, Dict[str, str]]],
                        gen_n: int) -> Dict[str, List[Dict[str, Any]]]:
    """按词条库映射过滤 tagger 条目并截取 general_tags 前 gen_n 个。"""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for key in _SEC_KEYS:
        tags = list(entry.get(key) or [])
        if lib is not None:
            tags = [{**t, "zh": v["zh"], "desc": v["desc"]}
                    for t in tags
                    if (v := lib.get(str(t.get("name") or "").lower())) is not None]
        if key == "general_tags":
            tags = tags[:gen_n]
        out[key] = tags
    return out


def processed_tagger_items(entry: Optional[Dict[str, Any]],
                           lib: Optional[Dict[str, Dict[str, str]]]) -> List[Tuple[str, Tuple[str, ...]]]:
    """提取已处理视图展示的辅助标签（IP/角色）：返回 [(展示名, 去重键元组)]。"""
    if not entry:
        return []
    items: List[Tuple[str, Tuple[str, ...]]] = []
    for group in ("ip_tags", "character_tags"):
        for t in entry.get(group) or []:
            name = str(t.get("name") or "").strip()
            if not name:
                continue
            if lib is not None:
                hit = lib.get(name.lower())
                if hit is None:
                    continue
                zh = str(hit.get("zh") or "").strip()
            else:
                zh = ""
            items.append((zh or name, (name, zh)))
    return items


def load_processed_tagger_map(vids: List[str]) -> Dict[str, List[Tuple[str, Tuple[str, ...]]]]:
    """批量加载已处理视频的辅助标签条目：{vid: [(展示名, 去重键元组)]}。"""
    tagger_map = load_tagger_map(vids)
    if not tagger_map:
        return {}
    lib = load_term_library_map()
    return {
        vid: items
        for vid, entry in tagger_map.items()
        if (items := processed_tagger_items(entry, lib))
    }


def save_tag_results(results: Dict[str, Any]) -> None:
    """将辅助分类标签结果合并保存到 tagger.db。"""
    from .sqlite_util import TAGGER_SCHEMA, connect_db
    from .workspace_paths import TAGGER_DB_FILE

    valid = [(vid, data) for vid, data in results.items() if not data.get("error")]
    if not valid:
        return
    with connect_db(TAGGER_DB_FILE, TAGGER_SCHEMA) as conn:
        for vid, data in valid:
            vid_s = str(vid)
            cat = str(data.get("category") or "")
            conn.execute(
                "INSERT OR REPLACE INTO tagger_videos (vid, category) VALUES (?, ?)",
                (vid_s, cat),
            )
            rows = []
            for gkey in _SEC_KEYS:
                for pos, t in enumerate(data.get(gkey) or []):
                    name = str(t.get("name") or "")
                    if name:
                        rows.append((vid_s, gkey, name, float(t.get("score") or 0), pos))
            if rows:
                conn.executemany(
                    "INSERT OR REPLACE INTO tagger_tags (vid, group_name, name, score, pos) "
                    "VALUES (?, ?, ?, ?, ?)",
                    rows,
                )


def load_tagger_entry(vid: str) -> Optional[Dict[str, Any]]:
    """查询单个视频的 tagger 结果。"""
    from .sqlite_util import TAGGER_SCHEMA, connect_db
    from .workspace_paths import TAGGER_DB_FILE
    if not TAGGER_DB_FILE.exists():
        return None
    with connect_db(TAGGER_DB_FILE, TAGGER_SCHEMA) as conn:
        vrow = conn.execute(
            "SELECT category FROM tagger_videos WHERE vid = ?", (str(vid),)
        ).fetchone()
        if vrow is None:
            return None
        entry: Dict[str, Any] = {
            "character_tags": [],
            "ip_tags": [],
            "general_tags": [],
        }
        if vrow["category"]:
            entry["category"] = vrow["category"]
        for r in conn.execute(
            "SELECT group_name, name, score FROM tagger_tags WHERE vid = ? ORDER BY pos ASC",
            (str(vid),),
        ):
            if r["group_name"] in entry:
                entry[r["group_name"]].append({"name": r["name"], "score": r["score"]})
        return entry


def load_tagger_map(vids: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
    """批量加载 tagger 结果（vids=None 时全量）。"""
    from .sqlite_util import TAGGER_SCHEMA, connect_db
    from .workspace_paths import TAGGER_DB_FILE
    if not TAGGER_DB_FILE.exists():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    with connect_db(TAGGER_DB_FILE, TAGGER_SCHEMA) as conn:
        if vids is not None:
            keys = [str(v) for v in vids]
            if not keys:
                return {}
            vrows, trows = [], []
            for i in range(0, len(keys), 500):
                chunk = keys[i:i + 500]
                ph = ",".join("?" for _ in chunk)
                vrows.extend(conn.execute(f"SELECT vid, category FROM tagger_videos WHERE vid IN ({ph})", chunk))
                trows.extend(conn.execute(
                    f"SELECT vid, group_name, name, score FROM tagger_tags "
                    f"WHERE vid IN ({ph}) ORDER BY vid, pos ASC",
                    chunk,
                ))
        else:
            vrows = conn.execute("SELECT vid, category FROM tagger_videos")
            trows = conn.execute(
                "SELECT vid, group_name, name, score FROM tagger_tags ORDER BY vid, pos ASC"
            )
        for r in vrows:
            ent: Dict[str, Any] = {
                "character_tags": [],
                "ip_tags": [],
                "general_tags": [],
            }
            if r["category"]:
                ent["category"] = r["category"]
            out[r["vid"]] = ent
        for r in trows:
            ent = out.get(r["vid"])
            if ent is not None and r["group_name"] in ent:
                ent[r["group_name"]].append({"name": r["name"], "score": r["score"]})
    return out


def get_tagged_vids() -> List[str]:
    from .sqlite_util import TAGGER_SCHEMA, connect_db
    from .workspace_paths import TAGGER_DB_FILE
    if not TAGGER_DB_FILE.exists():
        return []
    with connect_db(TAGGER_DB_FILE, TAGGER_SCHEMA) as conn:
        return [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT vid FROM tagger_tags "
                "WHERE group_name IN ('character_tags', 'ip_tags')"
            )
        ]


def get_category_map() -> Dict[str, str]:
    from .sqlite_util import TAGGER_SCHEMA, connect_db
    from .workspace_paths import TAGGER_DB_FILE
    if not TAGGER_DB_FILE.exists():
        return {}
    with connect_db(TAGGER_DB_FILE, TAGGER_SCHEMA) as conn:
        return {
            r[0]: r[1]
            for r in conn.execute("SELECT vid, category FROM tagger_videos WHERE category != ''")
        }


def delete_tagger_tag(vid: str, group: str, name: str) -> bool:
    """删除指定视频的一条 tagger 标签，返回角色/IP 段是否仍非空。"""
    from .sqlite_util import TAGGER_SCHEMA, connect_db
    from .workspace_paths import TAGGER_DB_FILE
    if not TAGGER_DB_FILE.exists():
        return False
    vid_s = str(vid)
    with connect_db(TAGGER_DB_FILE, TAGGER_SCHEMA) as conn:
        conn.execute(
            "DELETE FROM tagger_tags WHERE vid = ? AND group_name = ? AND name = ?",
            (vid_s, group, name),
        )
        row = conn.execute(
            "SELECT 1 FROM tagger_tags WHERE vid = ? "
            "AND group_name IN ('character_tags', 'ip_tags') LIMIT 1",
            (vid_s,),
        ).fetchone()
        return row is not None


def clear_tagger_tags() -> None:
    from .sqlite_util import TAGGER_SCHEMA, connect_db
    from .workspace_paths import TAGGER_DB_FILE
    if not TAGGER_DB_FILE.exists():
        return
    with connect_db(TAGGER_DB_FILE, TAGGER_SCHEMA) as conn:
        conn.execute("DELETE FROM tagger_videos")


def rename_tagger_vid(old_vid: str, new_vid: str) -> None:
    from .sqlite_util import TAGGER_SCHEMA, connect_db
    from .workspace_paths import TAGGER_DB_FILE
    if not TAGGER_DB_FILE.exists():
        return
    with connect_db(TAGGER_DB_FILE, TAGGER_SCHEMA) as conn:
        if conn.execute("SELECT 1 FROM tagger_videos WHERE vid = ?", (old_vid,)).fetchone() is None:
            return
        conn.execute("DELETE FROM tagger_videos WHERE vid = ?", (new_vid,))
        conn.execute("UPDATE tagger_videos SET vid = ? WHERE vid = ?", (new_vid, old_vid))


def get_status() -> Dict[str, Any]:
    """获取 Hammy-tagger 安装状态（后端/精度读安装时写入的配置值）。"""
    from .config_store import load_tagger_config
    cfg = load_tagger_config()
    backend = cfg["backend"]
    precision = str(cfg.get("precision") or "")
    if backend != "trt":
        precision = _onnx_precision(cfg)
    venv_python = venv_python_path(VENV_DIR)
    venv_ok = VENV_DIR.is_dir() and venv_python.exists()
    shared_ok = all((_repo_dir() / n).is_file() for n in _CRITICAL_SHARED)
    model_ok = (_onnx_path(precision).is_file()
                if backend in ("webgpu", "ort") else _engine_path().is_file())
    return {
        "dir_exists": TAGGER_DIR.is_dir(),
        "backend": backend,
        "precision": precision,
        "ready": venv_ok and shared_ok and model_ok,
    }


def _probe_webgpu(venv_py: str, log_fn: Optional[Callable[[str], None]],
                  stop_event: Optional[threading.Event]) -> Optional[str]:
    """下载并运行 WebGPU fp16 探针；返回 fp16/fp32，None = 下载失败或已取消。"""
    from . import models_downloader
    _log("探测 WebGPU fp16 支持…", log_fn)
    dl = models_downloader.download_files(
        "ms", REPO_ID, [PROBE_FILE], str(MODEL_DIR),
        log_fn=lambda m: _log(m, log_fn), cancel_event=stop_event)
    if dl.get("cancelled"):
        return None
    if not dl.get("ok"):
        err = dl.get("error") or str((dl.get("failed") or [{}])[0].get("error", ""))[:200]
        _log(f"WebGPU 探针下载失败: {err}", log_fn)
        return None
    rc, _ = _run_subprocess_streaming(
        [venv_py, str(_repo_dir() / PROBE_FILE)],
        _PROBE_TIMEOUT_SEC, log_fn, stop_event)
    if stop_event is not None and stop_event.is_set():
        return None
    precision = "fp16" if rc == 0 else "fp32"
    _log(f"检测结果：{'fp16 可用' if rc == 0 else 'fp16 不可用'}，使用 {precision.upper()} 模型", log_fn)
    return precision


def install_dependencies(
    backend: str = "trt",
    log_fn: Optional[Callable[[str], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """按后端安装依赖（uv + venv + 推理依赖 + 模型下载；TRT 额外构建引擎）。"""
    if backend not in ("trt", "webgpu", "ort"):
        return {"ok": False, "error": f"不支持的后端: {backend}"}
    is_trt = backend == "trt"
    is_webgpu = backend == "webgpu"
    precision = "fp32"
    steps = InstallSteps(5 if is_trt else 3)

    TAGGER_DIR.mkdir(parents=True, exist_ok=True)

    def _cancelled() -> Optional[Dict[str, Any]]:
        if stop_event is not None and stop_event.is_set():
            _log("安装已取消", log_fn)
            return {"ok": False, "cancelled": True, "error": "安装已取消"}
        return None

    # ── 步骤 1：显卡预检（TRT）或直接准备环境（WebGPU/CPU）──
    step = 1
    steps.push(step)
    if not is_trt:
        _log(f"━━ 步骤 {step}/{steps.total}：检测 UV 并创建虚拟环境 ━━", log_fn)
    else:
        _log(f"━━ 步骤 {step}/{steps.total}：检测显卡与驱动 ━━", log_fn)
        gpu = installer.detect_gpu_cached()
        issue = installer.trt_gpu_issue(gpu)
        if issue:
            return {"ok": False, "error": issue}
        precision = _resolve_precision(gpu)
        _log(f"GPU: {gpu.get('gpu_name')}（驱动 {gpu.get('driver_version')}）"
             f" → 引擎精度 {precision.upper()}", log_fn)
        step += 1
        steps.push(step)
        _log(f"━━ 步骤 {step}/{steps.total}：检测 UV 并创建虚拟环境 ━━", log_fn)

    uv, pypi_url = _ensure_uv_and_mirror(log_fn, stop_event)
    r = _cancelled()
    if r:
        return r
    if not uv:
        return {"ok": False, "error": "UV 安装失败"}
    if not pypi_url:
        return {"ok": False, "error": "所有下载源均不可用，请检查网络"}
    if not venv_python_path(VENV_DIR).exists():
        rc, out = _run_subprocess_streaming(
            [uv, "venv", str(VENV_DIR), "--python", PYTHON_EXE],
            UV_TIMEOUT_SEC, log_fn, stop_event,
        )
        r = _cancelled()
        if r:
            return r
        if rc != 0:
            return {"ok": False, "error": f"创建虚拟环境失败: {out[-300:]}"}
    _log("虚拟环境就绪", log_fn)
    venv_py = str(venv_python_path(VENV_DIR))

    # ── 步骤 2：推理依赖 ──
    step += 1
    steps.push(step)
    if is_trt:
        _log(f"━━ 步骤 {step}/{steps.total}：安装推理依赖 ━━", log_fn)
        rc, out = _run_subprocess_streaming(
            [uv, "pip", "install", "--python", venv_py,
             "numpy", "pillow", "cuda-bindings",
             "nvidia-cuda-runtime", "nvidia-cuda-nvrtc",
             "--index-url", pypi_url],
            _INSTALL_TIMEOUT_SEC, log_fn, stop_event,
        )
        r = _cancelled()
        if r:
            return r
        if rc != 0:
            return {"ok": False, "error": f"安装推理依赖失败: {out[-500:]}"}
        _log("→ 测速选择 NVIDIA 源…", log_fn)
        nvidia_url = _pick_nvidia_mirror(log_fn, stop_event)
        r = _cancelled()
        if r:
            return r
        if not nvidia_url:
            return {"ok": False, "error": "NVIDIA 源不可用，请检查网络"}
        _log("→ tensorrt（NVIDIA 索引 + PyPI 主索引，约 2GB）…", log_fn)
        rc, out = _run_subprocess_streaming(
            [uv, "pip", "install", "--python", venv_py,
             "tensorrt>=11,<12", "--extra-index-url", nvidia_url],
            _INSTALL_TIMEOUT_SEC, log_fn, stop_event,
            idle_hint="tensorrt-cu13-libs（约 1.8GiB）下载中，请耐心等待",
        )
        r = _cancelled()
        if r:
            return r
        if rc != 0:
            return {"ok": False, "error": f"安装 tensorrt 失败: {out[-500:]}"}
    else:
        label = "WebGPU" if is_webgpu else "CPU"
        packages = _WEBGPU_PACKAGES if is_webgpu else _CPU_PACKAGES
        _log(f"━━ 步骤 {step}/{steps.total}：安装 {label} 推理依赖 ━━", log_fn)
        rc, out = _run_subprocess_streaming(
            [uv, "pip", "install", "--python", venv_py, *packages,
             "--index-url", pypi_url],
            _INSTALL_TIMEOUT_SEC, log_fn, stop_event,
        )
        r = _cancelled()
        if r:
            return r
        if rc != 0:
            return {"ok": False, "error": f"安装 {label} 推理依赖失败: {out[-500:]}"}

    # ── 步骤 3：模型下载 ──
    step += 1
    from . import models_downloader
    if not models_downloader.begin_download():
        return {"ok": False, "busy": True, "error": "已有下载任务进行中，请稍后再试"}
    try:
        if is_webgpu:
            precision = _probe_webgpu(venv_py, log_fn, stop_event)
            r = _cancelled()
            if r:
                return r
            if precision is None:
                return {"ok": False, "error": "WebGPU 探针失败，请尝试重新安装"}
        model_step = step
        steps.push(model_step)
        files = [f"{precision}-onnx/tagger.onnx", *SHARED_FILES]
        if is_trt:
            files += list(TRT_FILES)
        _log(f"━━ 步骤 {model_step}/{steps.total}：下载 Hammy tagger 模型与脚本"
             f"（{precision.upper()}，共 {len(files)} 个文件）━━", log_fn)
        dl = models_downloader.download_files(
            "ms", REPO_ID, files, str(MODEL_DIR),
            log_fn=lambda m: _log(m, log_fn),
            progress_cb=make_step_download_progress(steps, model_step, log_fn, _log),
            cancel_event=stop_event, cleanup_on_cancel=True)
        if dl.get("cancelled"):
            return {"ok": False, "cancelled": True, "error": "模型下载已取消"}
        if not dl.get("ok"):
            err = dl.get("error") or str((dl.get("failed") or [{}])[0].get("error", ""))[:200]
            return {"ok": False, "error": f"模型下载失败: {err}，请尝试重新安装"}
    finally:
        models_downloader.end_download()

    if is_trt:
        # ── 步骤 4：构建 TRT 引擎（build_trt.py 构建成功后自动删除 ONNX）──
        step += 1
        steps.push(step)
        _log(f"━━ 步骤 {step}/{steps.total}：构建 TensorRT 引擎 ━━", log_fn)
        from .llama_cpp import pause_for_task
        pause_for_task(log_fn=log_fn)  # 让出显存
        rc, out = _run_subprocess_streaming(
            [venv_py, str(_repo_dir() / "build_trt.py"), "--precision", precision],
            _BUILD_TIMEOUT_SEC, log_fn, stop_event,
        )
        if stop_event is not None and stop_event.is_set():
            return {"ok": False, "cancelled": True, "error": "安装已取消"}
        if rc != 0:
            return {"ok": False, "error": f"引擎构建失败: {out[-300:]}"}
        if not _engine_path().is_file():
            return {"ok": False, "error": "引擎构建失败: tagger.trt 未生成"}

    from .config_store import update_tagger_config
    update_tagger_config(lambda c: c.update(backend=backend, precision=precision))
    _log("━━ 全部完成 ━━", log_fn)
    return {"ok": True, "error": None}


def ensure_model_files() -> Optional[str]:
    """分析前预检：后端模型或关键仓库文件缺失一律报重装。返回错误信息或 None。"""
    from .config_store import load_tagger_config
    cfg = load_tagger_config()
    backend = cfg["backend"]
    if backend in ("webgpu", "ort"):
        model = _onnx_path(_onnx_precision(cfg))
        missing = [] if model.is_file() else [model.relative_to(_repo_dir()).as_posix()]
    else:
        model = _engine_path()
        missing = [] if model.is_file() else [model.name]
    missing += [n for n in _CRITICAL_SHARED if not (_repo_dir() / n).is_file()]
    if missing:
        return f"文件缺失（{'、'.join(missing)}），请卸载后重新安装 Hammy-tagger"
    return None


def remove_tagger() -> Dict[str, Any]:
    """删除 Tagger 文件夹与模块数据文件夹（_workspace/tagger/）。"""
    existed = TAGGER_DIR.exists()
    if existed:
        try:
            force_rmtree(TAGGER_DIR)
        except Exception as e:
            return {"ok": False, "error": f"删除失败: {e}"}
    from .sqlite_util import remove_db_files
    from .workspace_paths import TAGGER_CONFIG_FILE, TAGGER_DB_FILE
    remove_db_files(TAGGER_DB_FILE)
    shutil.rmtree(TAGGER_CONFIG_FILE.parent, ignore_errors=True)
    return {"ok": True,
            "message": "已删除 Tagger 文件夹" if existed else "目录不存在，无需删除"}


# ── 抽帧与推理 ──

_NO_STOP = threading.Event()


def video_sampling_config() -> Config:
    """手动 Tagger 抽帧配置：复用设置页点位数，长边固定 672。"""
    from .config_store import load_config
    video = load_config().get("video") or {}
    cfg = Config(
        sampling_points=max(1, safe_int(video.get("sampling_points"), 11)),
        frames_per_point=1,
        frame_max_side=TAGGER_MAX_SIDE,
    )
    cfg.validate()
    return cfg


def per_point_frames(frames):
    """每点位取首个存活帧。"""
    picked, seen = [], set()
    for f in frames:
        if f.point_index not in seen:
            seen.add(f.point_index)
            picked.append(f)
    return picked


def extract_frames_for_tagger(video_path: str,
                              stop_event: Optional[threading.Event] = None,
                              config: Optional[Config] = None) -> List[str]:
    """复用公用抽帧（点位同设置页）；每点位取落点关键帧，由 per_point_frames 限为一帧。"""
    if stop_event is None:
        stop_event = _NO_STOP
    if stop_event.is_set():
        return []
    _, frames = probe_and_extract_point_keyframes(
        video_path, config or video_sampling_config(), stop_event)
    return [f.b64 for f in per_point_frames(frames)]


def _inference_timeout(video_count: int) -> float:
    return _INFERENCE_BASE_SEC + _INFERENCE_PER_VIDEO_SEC * max(1, video_count)


class AnalyzeStream:
    """交互式分析子进程（模型仓库 hammy_server.py）：stdin 逐视频送入，stdout 流式回传。"""

    def __init__(self, params: Dict[str, Any], video_count: int,
                 stop_event=None,
                 on_log: Optional[Callable[[str], None]] = None):
        self.stop_event = stop_event
        self.on_log = on_log
        self.broken = False  # 子进程异常/停止/超时后置位
        self._deadline = time.time() + _inference_timeout(video_count)
        self._result_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self._ready_ev = threading.Event()
        self._err_tail: "deque[str]" = deque(maxlen=200)
        self._error = ""

        py = venv_python_path(VENV_DIR)
        if not py.is_file():
            raise RuntimeError(f"模块环境不存在: {py}")
        script = _server_script()
        if not script.is_file():
            raise RuntimeError(f"分析服务脚本不存在: {script}")

        try:
            self._params_path = write_params_tempfile(params, prefix="modjob_")
        except Exception as e:
            raise RuntimeError(f"参数文件写入失败: {e}")

        try:
            self.p = subprocess.Popen(
                [str(py), str(script), self._params_path],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
                **SUBPROCESS_KWARGS,
            )
        except Exception as e:
            unlink_quiet(self._params_path)
            raise RuntimeError(f"启动失败: {e}")
        register_subprocess(self.p)

        def _read_stdout():
            assert self.p.stdout is not None
            try:
                for line in self.p.stdout:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    if obj.get("ready"):
                        self._ready_ev.set()
                    elif obj.get("log"):
                        if self.on_log is not None:
                            try:
                                self.on_log(str(obj["log"]))
                            except Exception:
                                pass
                    elif "video_result" in obj and isinstance(obj["video_result"], dict):
                        self._result_q.put(obj["video_result"])
                    elif obj.get("error"):
                        self._error = str(obj["error"])
            except Exception:
                pass
            self._ready_ev.set()
            self._result_q.put(None)  # stdout EOF 哨兵

        def _read_stderr():
            assert self.p.stderr is not None
            try:
                for line in self.p.stderr:
                    self._err_tail.append(line.rstrip())
            except Exception:
                pass

        self._out_thread = threading.Thread(target=_read_stdout, name="tagger-out-reader", daemon=True)
        self._err_thread = threading.Thread(target=_read_stderr, name="tagger-err-reader", daemon=True)
        self._out_thread.start()
        self._err_thread.start()

    def send(self, item: Dict[str, Any]) -> bool:
        """发送一个视频请求，子进程已退出或推理超时返回 False。"""
        if self.broken or self.p.poll() is not None:
            return False
        if time.time() > self._deadline:  # 超时后不再发送，防管道阻塞无限等
            self.broken = True
            self._error = "推理超时"
            return False
        try:
            assert self.p.stdin is not None
            self.p.stdin.write(json.dumps(item, ensure_ascii=False) + "\n")
            self.p.stdin.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            self.broken = True
            return False

    def next_result(self) -> Optional[Dict[str, Any]]:
        """阻塞等待下一个 video_result，停止/超时/子进程退出时返回 None。"""
        while True:
            if self.stop_event is not None and self.stop_event.is_set():
                self.broken = True
                return None
            if time.time() > self._deadline:
                self.broken = True
                self._error = "推理超时"
                terminate_proc(self.p)
                return None
            try:
                vr = self._result_q.get(timeout=0.25)
            except queue.Empty:
                continue  # 只信 EOF 哨兵，避免 poll 竞态丢尾部结果
            if vr is None:  # stdout EOF
                self.broken = True
                return None
            return vr

    def wait_ready(self, timeout: float = 120.0) -> bool:
        """等待分析子进程加载与预热就绪；停止/失败/超时返回 False。"""
        end = min(self._deadline, time.time() + timeout)
        while not self._ready_ev.wait(0.1):
            if self.stop_event is not None and self.stop_event.is_set():
                self.broken = True
                return False
            if time.time() > end:
                self.broken = True
                self._error = "引擎启动超时"
                terminate_proc(self.p)
                return False
        if self.p.poll() is not None or self._error:
            self.broken = True
            return False
        return True

    def try_next_result(self) -> Optional[Dict[str, Any]]:
        """非阻塞版 next_result：无就绪结果时返回 None（不置位 broken）。"""
        if self.broken:
            return None
        try:
            vr = self._result_q.get_nowait()
        except queue.Empty:
            return None
        if vr is None:  # stdout EOF
            self.broken = True
            return None
        return vr

    def close(self) -> Dict[str, Any]:
        """关闭子进程并回收。Returns: {"ok": bool, "error": str|None}。"""
        stopped = self.stop_event is not None and self.stop_event.is_set()
        if stopped or self.broken:
            try:
                terminate_proc(self.p, wait_sec=1.0)
            except Exception:
                pass
        else:
            try:
                if self.p.stdin is not None:
                    self.p.stdin.close()
            except (OSError, ValueError):
                pass
        if stopped:
            wait_sec = 2.0
            join_sec = 2.0
        else:
            wait_sec = max(10.0, min(self._deadline - time.time(), _CLOSE_GRACE_SEC))
            join_sec = 10
        try:
            self.p.wait(timeout=wait_sec)
        except subprocess.TimeoutExpired:
            terminate_proc(self.p)
        try:
            self._out_thread.join(timeout=join_sec)
            self._err_thread.join(timeout=join_sec)
        except Exception:
            pass
        unregister_subprocess(self.p)
        try:
            os.unlink(self._params_path)
        except OSError:
            pass

        rc = self.p.returncode if self.p.returncode is not None else -1
        if self.stop_event is not None and self.stop_event.is_set():
            return {"ok": False, "error": "已停止"}
        if rc != 0:
            if self._error:
                return {"ok": False, "error": self._error}
            tail = "\n".join(list(self._err_tail)[-20:])
            return {"ok": False,
                    "error": f"推理失败: {tail[-500:] if tail else '子进程异常退出'}"}
        return {"ok": True, "error": None}


def start_analyze_stream(
    video_count: int,
    tag_threshold: float = TAG_THRESHOLD,
    ip_threshold: float = TAG_THRESHOLD,
    stop_event=None,
    on_log: Optional[Callable[[str], None]] = None,
) -> Optional[AnalyzeStream]:
    """启动交互式分析子进程（模型仓库 hammy_server.py）。"""
    status = get_status()
    if not status["ready"]:
        return None
    from .config_store import load_tagger_config
    cfg = load_tagger_config()
    backend = cfg["backend"]
    precision = (str(cfg.get("precision") or "fp16") if backend == "trt"
                 else _onnx_precision(cfg))
    params = {
        "backend": backend,
        "precision": precision,
        "char_threshold": tag_threshold,
        "ip_threshold": ip_threshold,
        "general_threshold": tag_threshold,
    }
    try:
        return AnalyzeStream(params, video_count,
                             stop_event=stop_event, on_log=on_log)
    except Exception as e:
        _log(f"启动分析引擎失败: {e}", on_log)
        return None
