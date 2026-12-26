//! term_store — 词条库 SQLite 存储与互斥读写（从 prompts.rs 拆分）。

use std::collections::{HashMap, HashSet};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use rusqlite::OptionalExtension;
use serde_json::{json, Value};

use crate::services::sqlite_util::{with_db, with_db_tx, WORKSPACE_SCHEMA};
use crate::services::workspace_paths::workspace_db_file;

const TAGGER_GROUPS: [&str; 2] = ["Hammy-tagger", "Hammy-tagger-G"];
static TERM_VERSION: AtomicU64 = AtomicU64::new(0);
static TERM_LOCK: Mutex<()> = Mutex::new(());

pub fn term_library_version() -> u64 {
    TERM_VERSION.load(Ordering::Relaxed)
}

fn _norm_mode(value: Option<&Value>) -> &'static str {
    match py_or_str_strip(value).to_lowercase().as_str() {
        "on" => "on",
        "enhanced" => "enhanced",
        _ => "off",
    }
}

fn py_or_str_strip(v: Option<&Value>) -> String {
    let raw = match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => {
            if *b {
                "True".to_string()
            } else {
                String::new()
            }
        }
        Some(Value::Number(n)) => {
            if n.as_f64().is_some_and(|f| f == 0.0) {
                String::new()
            } else {
                n.to_string()
            }
        }
        Some(Value::Array(a)) if a.is_empty() => String::new(),
        Some(Value::Object(o)) if o.is_empty() => String::new(),
        Some(other) => serde_json::to_string(other).unwrap_or_default(),
    };
    raw.trim().to_string()
}

fn py_str_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Value::Number(n) => n.to_string(),
        Value::Null => String::new(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// 规范化词条检索列表。
pub fn normalize_term_library_items(items: &Value) -> Value {
    let arr = match items.as_array() {
        Some(a) => a,
        None => return json!([]),
    };
    let mut out: Vec<Value> = Vec::new();
    for it in arr {
        let Some(obj) = it.as_object() else {
            continue;
        };
        let kw = py_or_str_strip(obj.get("keyword"));
        if kw.is_empty() {
            continue;
        }
        out.push(json!({
            "keyword": kw,
            "description": py_or_str_strip(obj.get("description")),
            "related": py_or_str_strip(obj.get("related")),
            "group": py_or_str_strip(obj.get("group")),
        }));
    }
    Value::Array(out)
}

/// 分组停用黑名单：去重去空格；空串条目代表默认分组。
pub fn normalize_disabled_groups(value: &Value) -> Value {
    let arr = match value.as_array() {
        Some(a) => a,
        None => return json!([]),
    };
    let mut out: Vec<String> = Vec::new();
    for g in arr {
        let s = match g {
            Value::Null => String::new(),
            other => py_str_of(other),
        };
        let s = s.trim().to_string();
        if !out.contains(&s) {
            out.push(s);
        }
    }
    json!(out)
}

fn _norm_single_item(it: &Value) -> Option<(String, String, String, String)> {
    let obj = it.as_object()?;
    let kw = py_or_str_strip(obj.get("keyword"));
    if kw.is_empty() {
        return None;
    }
    Some((
        kw,
        py_or_str_strip(obj.get("description")),
        py_or_str_strip(obj.get("related")),
        py_or_str_strip(obj.get("group")),
    ))
}

fn _item_json(id: i64, kw: &str, desc: &str, rel: &str, grp: &str) -> Value {
    json!({
        "id": id,
        "keyword": kw,
        "description": desc,
        "related": rel,
        "group": grp,
    })
}

fn _read_meta(conn: &rusqlite::Connection) -> rusqlite::Result<(String, Vec<String>)> {
    let mut rows = HashMap::new();
    {
        let mut stmt = conn.prepare("SELECT key, value FROM term_meta")?;
        let mut rs = stmt.query([])?;
        while let Some(r) = rs.next()? {
            rows.insert(r.get::<_, String>(0)?, r.get::<_, String>(1)?);
        }
    }
    let mode = _norm_mode(rows.get("mode").map(|s| Value::String(s.clone())).as_ref()).to_string();
    let dg_raw: Value = rows
        .get("disabled_groups")
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or_else(|| json!([]));
    let dg: Vec<String> = normalize_disabled_groups(&dg_raw)
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    Ok((mode, dg))
}

fn _prune_disabled_groups(conn: &rusqlite::Connection) -> rusqlite::Result<Vec<String>> {
    let (_, dg) = _read_meta(conn)?;
    if dg.is_empty() {
        return Ok(Vec::new());
    }
    let live: HashSet<String> = {
        let mut stmt = conn.prepare("SELECT DISTINCT group_name FROM term_items")?;
        let res = stmt
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<HashSet<String>>>()?;
        res
    };
    let pruned: Vec<String> = dg.iter().filter(|g| live.contains(*g)).cloned().collect();
    if pruned != dg {
        let encoded = serde_json::to_string(&pruned).unwrap_or_else(|_| "[]".to_string());
        conn.execute(
            "INSERT OR REPLACE INTO term_meta (key, value) VALUES ('disabled_groups', ?1)",
            [encoded],
        )?;
    }
    Ok(pruned)
}

fn _check_term_conflict(
    conn: &rusqlite::Connection,
    kw: &str,
    rel: &str,
    grp: &str,
    exclude_id: Option<i64>,
) -> rusqlite::Result<Option<String>> {
    let kw_low = kw.to_lowercase();
    let hit = conn
        .query_row(
            "SELECT id FROM term_items WHERE lower(keyword) = ?1 AND (?2 IS NULL OR id != ?2) LIMIT 1",
            rusqlite::params![kw_low, exclude_id],
            |r| r.get::<_, i64>(0),
        )
        .optional()?;
    if hit.is_some() {
        return Ok(Some(format!("词条已存在: {kw}")));
    }
    if TAGGER_GROUPS.contains(&grp) && !rel.is_empty() {
        let rel_low = rel.to_lowercase();
        let hit = conn
            .query_row(
                "SELECT id FROM term_items
                 WHERE group_name IN ('Hammy-tagger', 'Hammy-tagger-G')
                 AND lower(related) = ?1 AND (?2 IS NULL OR id != ?2) LIMIT 1",
                rusqlite::params![rel_low, exclude_id],
                |r| r.get::<_, i64>(0),
            )
            .optional()?;
        if hit.is_some() {
            return Ok(Some(format!("该英文名在 tagger 分组已存在: {rel}")));
        }
    }
    Ok(None)
}

/// 读取词条库（mode、disabled_groups、items）。
pub fn load_term_library() -> Value {
    let db = workspace_db_file();
    if !db.exists() {
        return json!({"mode": "off", "disabled_groups": [], "items": []});
    }
    with_db(&db, WORKSPACE_SCHEMA, false, |conn| {
        let (mode, disabled_groups) = _read_meta(conn)?;
        let mut stmt = conn.prepare(
            "SELECT id, keyword, description, related, group_name
             FROM term_items ORDER BY sort_order ASC, id ASC",
        )?;
        let items: Vec<Value> = stmt
            .query_map([], |r| {
                Ok(_item_json(
                    r.get(0)?,
                    &r.get::<_, String>(1)?,
                    &r.get::<_, String>(2)?,
                    &r.get::<_, String>(3)?,
                    &r.get::<_, String>(4)?,
                ))
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(json!({
            "mode": mode,
            "disabled_groups": disabled_groups,
            "items": items,
        }))
    })
    .unwrap_or_else(|_| json!({"mode": "off", "disabled_groups": [], "items": []}))
}

/// 全量保存词条库；黑名单只保留现存分组。
pub fn save_term_library(
    items: &Value,
    mode: &Value,
    disabled_groups: Option<&Value>,
) -> io::Result<Value> {
    let _g = TERM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let m = _norm_mode(Some(mode));
    let norm_items = normalize_term_library_items(items);
    let arr = norm_items.as_array().cloned().unwrap_or_default();
    let live: HashSet<String> = arr
        .iter()
        .filter_map(|it| it.get("group").and_then(Value::as_str).map(str::to_string))
        .collect();
    let empty = Value::Array(Vec::new());
    let dg: Vec<String> = normalize_disabled_groups(disabled_groups.unwrap_or(&empty))
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|g| g.as_str().map(str::to_string))
        .filter(|s| live.contains(s))
        .collect();

    with_db_tx(&workspace_db_file(), WORKSPACE_SCHEMA, false, |tx| {
        tx.execute("DELETE FROM term_items", [])?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO term_items (keyword, description, related, group_name, sort_order)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )?;
            for (i, it) in arr.iter().enumerate() {
                stmt.execute(rusqlite::params![
                    it["keyword"].as_str().unwrap_or(""),
                    it["description"].as_str().unwrap_or(""),
                    it["related"].as_str().unwrap_or(""),
                    it["group"].as_str().unwrap_or(""),
                    i as i64,
                ])?;
            }
        }
        tx.execute(
            "INSERT OR REPLACE INTO term_meta (key, value) VALUES ('mode', ?1)",
            [m],
        )?;
        let dg_json = serde_json::to_string(&dg).unwrap_or_else(|_| "[]".to_string());
        tx.execute(
            "INSERT OR REPLACE INTO term_meta (key, value) VALUES ('disabled_groups', ?1)",
            [dg_json],
        )?;
        Ok(())
    })?;
    TERM_VERSION.fetch_add(1, Ordering::Relaxed);
    Ok(json!({"ok": true}))
}

/// 设置词条检索模式。
pub fn set_term_library_mode(mode: &Value) -> io::Result<Value> {
    let _g = TERM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let m = _norm_mode(Some(mode));
    with_db_tx(&workspace_db_file(), WORKSPACE_SCHEMA, false, |tx| {
        tx.execute(
            "INSERT OR REPLACE INTO term_meta (key, value) VALUES ('mode', ?1)",
            [m],
        )?;
        Ok(())
    })?;
    TERM_VERSION.fetch_add(1, Ordering::Relaxed);
    Ok(json!({"ok": true, "mode": m}))
}

/// 设置停用分组黑名单（自动剔除无词条的分组）。
pub fn set_term_library_disabled_groups(disabled_groups: &Value) -> io::Result<Value> {
    let _g = TERM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dg = with_db_tx(&workspace_db_file(), WORKSPACE_SCHEMA, false, |tx| {
        let live: HashSet<String> = {
            let mut stmt = tx.prepare("SELECT DISTINCT group_name FROM term_items")?;
            let res = stmt
                .query_map([], |r| r.get(0))?
                .collect::<rusqlite::Result<HashSet<String>>>()?;
            res
        };
        let dg: Vec<String> = normalize_disabled_groups(disabled_groups)
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|g| g.as_str().map(str::to_string))
            .filter(|s| live.contains(s))
            .collect();
        let encoded = serde_json::to_string(&dg).unwrap_or_else(|_| "[]".to_string());
        tx.execute(
            "INSERT OR REPLACE INTO term_meta (key, value) VALUES ('disabled_groups', ?1)",
            [encoded],
        )?;
        Ok(dg)
    })?;
    TERM_VERSION.fetch_add(1, Ordering::Relaxed);
    Ok(json!({"ok": true, "disabled_groups": dg}))
}

/// 新增单条词条（插到列表顶部）。
pub fn add_term(item: &Value) -> io::Result<Value> {
    let _g = TERM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((kw, desc, rel, grp)) = _norm_single_item(item) else {
        return Ok(json!({"ok": false, "error": "关键词不能为空"}));
    };
    let res = with_db_tx(&workspace_db_file(), WORKSPACE_SCHEMA, false, |tx| {
        if let Some(err) = _check_term_conflict(tx, &kw, &rel, &grp, None)? {
            return Ok(json!({"ok": false, "error": err}));
        }
        let min_order: i64 = tx.query_row(
            "SELECT COALESCE(MIN(sort_order), 0) - 1 FROM term_items",
            [],
            |r| r.get(0),
        )?;
        tx.execute(
            "INSERT INTO term_items (keyword, description, related, group_name, sort_order)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![kw, desc, rel, grp, min_order],
        )?;
        let new_id = tx.last_insert_rowid();
        Ok(json!({"ok": true, "item": _item_json(new_id, &kw, &desc, &rel, &grp)}))
    })?;
    if res["ok"] == json!(true) {
        TERM_VERSION.fetch_add(1, Ordering::Relaxed);
    }
    Ok(res)
}

/// 按 id 更新单条词条。
pub fn update_term(term_id: &Value, item: &Value) -> io::Result<Value> {
    let _g = TERM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tid = match term_id {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    };
    let Some(tid) = tid else {
        return Ok(json!({"ok": false, "error": "无效的词条 ID"}));
    };
    let Some((kw, desc, rel, grp)) = _norm_single_item(item) else {
        return Ok(json!({"ok": false, "error": "关键词不能为空"}));
    };
    let res = with_db_tx(&workspace_db_file(), WORKSPACE_SCHEMA, false, |tx| {
        let exists = tx
            .query_row("SELECT 1 FROM term_items WHERE id = ?1", [tid], |r| {
                r.get::<_, i64>(0)
            })
            .optional()?;
        if exists.is_none() {
            return Ok(json!({"ok": false, "error": "词条不存在"}));
        }
        if let Some(err) = _check_term_conflict(tx, &kw, &rel, &grp, Some(tid))? {
            return Ok(json!({"ok": false, "error": err}));
        }
        tx.execute(
            "UPDATE term_items SET keyword = ?1, description = ?2, related = ?3, group_name = ?4
             WHERE id = ?5",
            rusqlite::params![kw, desc, rel, grp, tid],
        )?;
        let dg = _prune_disabled_groups(tx)?;
        Ok(json!({
            "ok": true,
            "item": _item_json(tid, &kw, &desc, &rel, &grp),
            "disabled_groups": dg,
        }))
    })?;
    if res["ok"] == json!(true) {
        TERM_VERSION.fetch_add(1, Ordering::Relaxed);
    }
    Ok(res)
}

/// 按 id 列表批量删除词条。
pub fn delete_terms(term_ids: &Value) -> io::Result<Value> {
    let _g = TERM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ids: Vec<i64> = term_ids
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|x| match x {
                    Value::Number(n) => n.as_i64(),
                    Value::String(s) => s.trim().parse::<i64>().ok(),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();
    if ids.is_empty() {
        let db = workspace_db_file();
        let dg = if db.exists() {
            with_db(&db, WORKSPACE_SCHEMA, false, |conn| Ok(_read_meta(conn)?.1))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        return Ok(json!({"ok": true, "deleted": 0, "disabled_groups": dg}));
    }
    let (deleted, dg) = with_db_tx(&workspace_db_file(), WORKSPACE_SCHEMA, false, |tx| {
        let mut deleted = 0usize;
        {
            let mut stmt = tx.prepare("DELETE FROM term_items WHERE id = ?1")?;
            for id in &ids {
                deleted += stmt.execute([id])?;
            }
        }
        let dg = _prune_disabled_groups(tx)?;
        Ok((deleted, dg))
    })?;
    if deleted > 0 {
        TERM_VERSION.fetch_add(1, Ordering::Relaxed);
    }
    Ok(json!({"ok": true, "deleted": deleted, "disabled_groups": dg}))
}

/// 批量去重导入词条，新增条目插到顶部。
pub fn import_terms(items: &Value) -> io::Result<Value> {
    let _g = TERM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let norm_items = normalize_term_library_items(items);
    let norm_arr = norm_items.as_array().cloned().unwrap_or_default();
    let res = with_db_tx(&workspace_db_file(), WORKSPACE_SCHEMA, false, |tx| {
        let (mode, _) = _read_meta(tx)?;
        let mut existing_kw = HashSet::new();
        let mut existing_rel = HashSet::new();
        {
            let mut stmt = tx.prepare("SELECT keyword, related, group_name FROM term_items")?;
            let mut rows = stmt.query([])?;
            while let Some(r) = rows.next()? {
                let kw: String = r.get(0)?;
                let rel: String = r.get(1)?;
                let grp: String = r.get(2)?;
                existing_kw.insert(kw.to_lowercase());
                if TAGGER_GROUPS.contains(&grp.as_str()) && !rel.is_empty() {
                    existing_rel.insert(rel.to_lowercase());
                }
            }
        }
        let mut fresh: Vec<(String, String, String, String)> = Vec::new();
        let mut rel_skipped = 0usize;
        for it in &norm_arr {
            let kw = it["keyword"].as_str().unwrap_or("").to_string();
            let desc = it["description"].as_str().unwrap_or("").to_string();
            let rel = it["related"].as_str().unwrap_or("").to_string();
            let grp = it["group"].as_str().unwrap_or("").to_string();
            let kw_low = kw.to_lowercase();
            if existing_kw.contains(&kw_low) {
                continue;
            }
            existing_kw.insert(kw_low);
            if TAGGER_GROUPS.contains(&grp.as_str()) {
                let rel_low = rel.to_lowercase();
                if !rel_low.is_empty() && existing_rel.contains(&rel_low) {
                    rel_skipped += 1;
                    continue;
                }
                if !rel_low.is_empty() {
                    existing_rel.insert(rel_low);
                }
            }
            fresh.push((kw, desc, rel, grp));
        }

        let mut inserted = Vec::new();
        if !fresh.is_empty() {
            let min_order: i64 = tx.query_row(
                "SELECT COALESCE(MIN(sort_order), 0) FROM term_items",
                [],
                |r| r.get(0),
            )?;
            let start = min_order - fresh.len() as i64;
            let mut stmt = tx.prepare(
                "INSERT INTO term_items (keyword, description, related, group_name, sort_order)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )?;
            for (idx, (kw, desc, rel, grp)) in fresh.iter().enumerate() {
                stmt.execute(rusqlite::params![kw, desc, rel, grp, start + idx as i64])?;
                let id = tx.last_insert_rowid();
                inserted.push(_item_json(id, kw, desc, rel, grp));
            }
        }
        let skipped = norm_arr.len() - inserted.len();
        Ok((mode, inserted, skipped, rel_skipped))
    })?;
    let (mode, inserted, skipped, rel_skipped) = res;
    if !inserted.is_empty() {
        TERM_VERSION.fetch_add(1, Ordering::Relaxed);
    }
    Ok(json!({
        "ok": true,
        "imported": inserted.len(),
        "skipped": skipped,
        "rel_skipped": rel_skipped,
        "mode": mode,
        "items": inserted,
    }))
}

/// 按 tagger 英文名查单条词条。
pub fn get_tagger_term(en_name: &str) -> Option<Value> {
    let db = workspace_db_file();
    if en_name.is_empty() || !db.exists() {
        return None;
    }
    with_db(&db, WORKSPACE_SCHEMA, false, |conn| {
        let mut stmt = conn.prepare(
            "SELECT id, keyword, description, related, group_name FROM term_items
             WHERE group_name IN ('Hammy-tagger', 'Hammy-tagger-G') AND lower(related) = lower(?1)
             ORDER BY sort_order ASC, id ASC LIMIT 1",
        )?;
        let mut rows = stmt.query([en_name])?;
        match rows.next()? {
            Some(r) => Ok(Some(_item_json(
                r.get(0)?,
                &r.get::<_, String>(1)?,
                &r.get::<_, String>(2)?,
                &r.get::<_, String>(3)?,
                &r.get::<_, String>(4)?,
            ))),
            None => Ok(None),
        }
    })
    .ok()
    .flatten()
}

/// 仅读取 tagger 相关分组词条；库未初始化返回 None。
pub fn load_tagger_term_rows() -> Option<Vec<(String, String, String, String)>> {
    let db = workspace_db_file();
    if !db.exists() {
        return None;
    }
    with_db(&db, WORKSPACE_SCHEMA, false, |conn| {
        let mut stmt = conn.prepare(
            "SELECT keyword, description, related, group_name FROM term_items
             WHERE group_name IN ('Hammy-tagger', 'Hammy-tagger-G')
             ORDER BY sort_order ASC, id ASC",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?;
        rows.collect()
    })
    .ok()
}
