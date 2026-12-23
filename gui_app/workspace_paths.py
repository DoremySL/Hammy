"""工作区路径常量与稳定 ID。"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = APP_ROOT / "_workspace"
THUMB_DIR = WORKSPACE_DIR / "thumbnails"
WORKSPACE_DB_FILE = WORKSPACE_DIR / "workspace.db"
CACHE_DB_FILE = WORKSPACE_DIR / "cache.db"
MANIFEST_FILE = WORKSPACE_DIR / "manifest.json"
PROMPTS_FILE = WORKSPACE_DIR / "prompts.json"
CONFIG_FILE = WORKSPACE_DIR / "config.json"
# 扩展模块数据目录（卸载时整目录删除）
LLAMA_CONFIG_FILE = WORKSPACE_DIR / "llama" / "config.json"
LLAMA_MODEL_CONFIGS_FILE = WORKSPACE_DIR / "llama" / "model_configs.json"
LLAMA_SCAN_CACHE_FILE = WORKSPACE_DIR / "llama" / "scan_cache.json"
TAGGER_CONFIG_FILE = WORKSPACE_DIR / "tagger" / "config.json"
TAGGER_DB_FILE = WORKSPACE_DIR / "tagger" / "tagger.db"
TRANSCRIBE_CONFIG_FILE = WORKSPACE_DIR / "transcribe" / "config.json"
TRANSCRIBE_DB_FILE = WORKSPACE_DIR / "transcribe" / "transcribe.db"
TRANSCRIBE_SRT_DIR = WORKSPACE_DIR / "transcribe" / "srt"


def stable_id(path: str) -> str:
    """对路径做稳定哈希，作为缩略图的文件名。"""
    norm = os.path.normcase(os.path.normpath(path))
    return hashlib.md5(norm.encode("utf-8")).hexdigest()[:16]


def thumb_path(vid: str) -> Path:
    return THUMB_DIR / f"{vid}.jpg"
