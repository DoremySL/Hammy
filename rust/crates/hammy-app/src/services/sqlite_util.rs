//! SQLite 连接与表结构初始化工具（Python `sqlite_util.py` 对位）。

use std::collections::HashSet;
use std::fs;
use std::io;
use std::path::Path;
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

use hammy_engine::utils::to_long_path;
use rusqlite::Connection;

pub const WORKSPACE_SCHEMA: &str = "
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
";

pub const CACHE_SCHEMA: &str = "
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
";

pub const TAGGER_SCHEMA: &str = "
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
";

pub const TRANSCRIBE_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS transcripts (
    vid      TEXT PRIMARY KEY,
    language TEXT NOT NULL DEFAULT '',
    model    TEXT NOT NULL DEFAULT ''
);
";

static INIT_LOCK: Mutex<()> = Mutex::new(());
static INITIALIZED_DBS: LazyLock<Mutex<HashSet<String>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

fn open_raw(path: &Path, init_wal: bool) -> rusqlite::Result<Connection> {
    let conn = Connection::open(path)?;
    conn.busy_timeout(Duration::from_secs(30))?;
    if init_wal {
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
    }
    conn.execute_batch("PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000;")?;
    Ok(conn)
}

/// 删除数据库主文件及 WAL/SHM 附属文件。
pub fn remove_db_files(path: &Path) {
    let key = path.to_string_lossy().into_owned();
    {
        let _g = INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        INITIALIZED_DBS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
    }
    for suffix in ["", "-wal", "-shm"] {
        let _ = fs::remove_file(to_long_path(Path::new(&format!("{key}{suffix}"))));
    }
}

/// 重置已初始化标记（供单测隔离使用）。
pub fn reset_db_tracking_for_tests() {
    let _g = INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    INITIALIZED_DBS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

fn ensure_init(path: &Path, schema: &str) -> rusqlite::Result<Connection> {
    let key = path.to_string_lossy().into_owned();
    let _g = INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut inited = INITIALIZED_DBS.lock().unwrap_or_else(|e| e.into_inner());
    let need_init = !path.exists() || !inited.contains(&key);
    let conn = open_raw(path, need_init)?;
    if need_init {
        if !schema.is_empty() {
            conn.execute_batch(schema)?;
        }
        inited.insert(key);
    }
    Ok(conn)
}

fn is_corrupt_err(e: &rusqlite::Error) -> bool {
    matches!(
        e,
        rusqlite::Error::SqliteFailure(err, _)
            if matches!(
                err.code,
                rusqlite::ErrorCode::DatabaseCorrupt | rusqlite::ErrorCode::NotADatabase
            )
    )
}

/// 打开数据库连接并按需初始化表；cache=true 时库损坏自动删库重建。
pub fn connect_db(path: &Path, schema: &str, cache: bool) -> io::Result<Connection> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(to_long_path(parent))?;
    }
    match ensure_init(path, schema) {
        Ok(conn) => Ok(conn),
        Err(e) => {
            if !cache || !is_corrupt_err(&e) {
                return Err(io::Error::other(e.to_string()));
            }
            remove_db_files(path);
            ensure_init(path, schema).map_err(|err| io::Error::other(err.to_string()))
        }
    }
}

fn map_db_err(path: &Path, cache: bool, e: rusqlite::Error) -> io::Error {
    if cache && is_corrupt_err(&e) {
        remove_db_files(path);
    }
    io::Error::other(e.to_string())
}

/// 在事务中执行数据库操作并自动提交。
pub fn with_db_tx<T, F>(path: &Path, schema: &str, cache: bool, f: F) -> io::Result<T>
where
    F: FnOnce(&rusqlite::Transaction<'_>) -> rusqlite::Result<T>,
{
    let mut conn = connect_db(path, schema, cache)?;
    let res = (|| -> rusqlite::Result<T> {
        let tx = conn.transaction()?;
        let out = f(&tx)?;
        tx.commit()?;
        Ok(out)
    })();
    match res {
        Ok(v) => Ok(v),
        Err(e) => {
            drop(conn);
            Err(map_db_err(path, cache, e))
        }
    }
}

/// 执行只读或非事务操作（如 VACUUM）。
pub fn with_db<T, F>(path: &Path, schema: &str, cache: bool, f: F) -> io::Result<T>
where
    F: FnOnce(&mut Connection) -> rusqlite::Result<T>,
{
    let mut conn = connect_db(path, schema, cache)?;
    match f(&mut conn) {
        Ok(v) => Ok(v),
        Err(e) => {
            drop(conn);
            Err(map_db_err(path, cache, e))
        }
    }
}
