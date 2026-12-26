"""SQLite 连接与表结构初始化工具。"""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Set

WORKSPACE_SCHEMA = """
CREATE TABLE IF NOT EXISTS term_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS term_items (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    keyword     TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    related     TEXT NOT NULL DEFAULT '',
    group_name  TEXT NOT NULL DEFAULT '',
    sort_order  INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_term_keyword ON term_items(keyword COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_term_group ON term_items(group_name);
CREATE INDEX IF NOT EXISTS idx_term_related ON term_items(related);

CREATE TABLE IF NOT EXISTS history (
    id            TEXT NOT NULL,
    original_path TEXT NOT NULL DEFAULT '',
    new_path      TEXT NOT NULL DEFAULT '',
    original_name TEXT NOT NULL DEFAULT '',
    new_name      TEXT NOT NULL DEFAULT '',
    status        TEXT NOT NULL DEFAULT '',
    title         TEXT NOT NULL DEFAULT '',
    plot          TEXT NOT NULL DEFAULT '',
    thumb_time    TEXT NOT NULL DEFAULT '',
    duration      REAL NOT NULL DEFAULT 0,
    size          INTEGER NOT NULL DEFAULT 0,
    resolution    TEXT NOT NULL DEFAULT '',
    codec         TEXT NOT NULL DEFAULT '',
    processed_at  REAL NOT NULL DEFAULT 0,
    nfo_xml       TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (id, original_path)
);
CREATE INDEX IF NOT EXISTS idx_history_id ON history(id);
CREATE INDEX IF NOT EXISTS idx_history_new_path ON history(new_path);

CREATE TABLE IF NOT EXISTS history_tags (
    id            TEXT NOT NULL,
    original_path TEXT NOT NULL DEFAULT '',
    pos           INTEGER NOT NULL,
    tag           TEXT NOT NULL,
    PRIMARY KEY (id, original_path, pos),
    FOREIGN KEY (id, original_path) REFERENCES history(id, original_path) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_history_tags_tag ON history_tags(tag);
"""

CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS probe_cache (
    path_key    TEXT PRIMARY KEY,
    mtime       INTEGER NOT NULL,
    size        INTEGER NOT NULL,
    duration    REAL NOT NULL,
    resolution  TEXT NOT NULL DEFAULT '',
    codec       TEXT NOT NULL DEFAULT '',
    audio_codec TEXT NOT NULL DEFAULT '',
    has_audio   INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS probe_kf_cache (
    cache_key   TEXT PRIMARY KEY,
    fp          TEXT NOT NULL,
    meta_json   TEXT NOT NULL,
    key_ts_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS similar_cache (
    path_key     TEXT NOT NULL,
    mode         TEXT NOT NULL,
    mtime        INTEGER NOT NULL,
    size         INTEGER NOT NULL,
    windows_json TEXT NOT NULL,
    PRIMARY KEY (path_key, mode)
);
"""

TAGGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS tagger_videos (
    vid      TEXT PRIMARY KEY,
    category TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS tagger_tags (
    vid        TEXT NOT NULL,
    group_name TEXT NOT NULL,
    name       TEXT NOT NULL,
    score      REAL NOT NULL DEFAULT 0,
    pos        INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (vid, group_name, name),
    FOREIGN KEY (vid) REFERENCES tagger_videos(vid) ON DELETE CASCADE ON UPDATE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_tagger_tags_vid_group ON tagger_tags(vid, group_name, pos);
"""

TRANSCRIBE_SCHEMA = """
CREATE TABLE IF NOT EXISTS transcripts (
    vid      TEXT PRIMARY KEY,
    language TEXT NOT NULL DEFAULT '',
    model    TEXT NOT NULL DEFAULT ''
);
"""


_init_lock = threading.Lock()
_initialized_dbs: Set[str] = set()


def _open(path: Path, init_wal: bool) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    if init_wal:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def remove_db_files(path: Path) -> None:
    """删除数据库主文件及其 WAL/SHM 附属文件。"""
    with _init_lock:
        _initialized_dbs.discard(str(path))
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(path) + suffix)
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def _ensure_init(path: Path, schema: str) -> sqlite3.Connection:
    key = str(path)
    with _init_lock:
        need_init = not path.exists() or key not in _initialized_dbs
        conn = _open(path, init_wal=need_init)
        if need_init:
            if schema:
                conn.executescript(schema)
            _initialized_dbs.add(key)
        return conn


@contextmanager
def connect_db(path: Path, schema: str = "", cache: bool = False) -> Iterator[sqlite3.Connection]:
    """打开数据库连接并按需初始化表；cache=True 时库损坏自动删库重建。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = None
    try:
        conn = _ensure_init(path, schema)
    except sqlite3.DatabaseError:
        if conn is not None:
            conn.close()
        if not cache:
            raise
        remove_db_files(path)
        conn = _ensure_init(path, schema)
    closed = False
    try:
        yield conn
        conn.commit()
    except sqlite3.DatabaseError:
        try:
            conn.rollback()
        except sqlite3.Error:
            pass
        if cache:
            conn.close()
            closed = True
            remove_db_files(path)
        raise
    except Exception:
        try:
            conn.rollback()
        except sqlite3.Error:
            pass
        raise
    finally:
        if not closed:
            conn.close()
