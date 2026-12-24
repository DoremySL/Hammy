//! 失败文件移动收尾（Python `batch_rename/failed.py` 对位）。

use std::fs;
use std::path::{Path, PathBuf};

use log::{info, warn};

use crate::env::FAILED_DIR;
use crate::naming::{CollisionStatus, MAX_COLLISION_SUFFIX, path_stem, path_suffix, resolve_collision};
use crate::utils::{path_exists, rename_file, to_long_path};

/// 把文件移入自身目录的 <subdir>/ 子目录，并带上同名 .nfo；返回 (ok, dest, err)。
pub fn move_with_companion(full_path: &str, subdir: &str) -> (bool, Option<PathBuf>, String) {
    match move_with_companion_inner(full_path, subdir) {
        Ok(v) => v,
        // Python 对位外层 try/except Exception → (False, None, str(e))
        Err(e) => (false, None, e),
    }
}

fn move_with_companion_inner(
    full_path: &str,
    subdir: &str,
) -> Result<(bool, Option<PathBuf>, String), String> {
    if !path_exists(full_path) {
        return Ok((false, None, "文件不存在".to_string()));
    }
    let p = PathBuf::from(full_path);
    let dest_dir = p.parent().unwrap_or(Path::new("")).join(subdir);
    fs::create_dir_all(to_long_path(&dest_dir)).map_err(|e| e.to_string())?;
    let (dest, status) = resolve_collision(
        &dest_dir,
        &path_stem(&p),
        &path_suffix(&p),
        &to_long_path(full_path),
        MAX_COLLISION_SUFFIX,
    );
    match status {
        CollisionStatus::Skipped => return Ok((true, dest, String::new())),
        CollisionStatus::Error => return Ok((false, None, "路径冲突".to_string())),
        CollisionStatus::Ok => {}
    }
    let dest = dest.expect("status Ok implies dest");
    let (ok, err) = rename_file(full_path, &dest);
    if !ok {
        return Ok((
            false,
            None,
            if err.is_empty() {
                "系统重命名失败".to_string()
            } else {
                err
            },
        ));
    }
    let src_nfo = p.with_extension("nfo");
    if path_exists(&src_nfo) {
        let dst_nfo = dest.with_extension("nfo");
        let (nfo_ok, nfo_err) = rename_file(&src_nfo, &dst_nfo);
        if !nfo_ok {
            let name = src_nfo
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            warn!("移动伴随 NFO 失败: {name}: {nfo_err}");
        }
    }
    Ok((true, Some(dest), String::new()))
}

/// 将处理失败的文件移入 _failed 子目录。
pub fn move_to_failed(error_files: &[(String, String)]) {
    for (full_path, fname) in error_files {
        let (ok, dest, err) = move_with_companion(full_path, FAILED_DIR);
        if !ok {
            let tail = if err.is_empty() {
                String::new()
            } else {
                format!(": {err}")
            };
            warn!("移动失败文件失败: {fname}{tail}");
            continue;
        }
        if let Some(dest) = dest {
            let parent_name = dest
                .parent()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            let file_name = dest
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            info!("已将失败文件移至: {parent_name}/{file_name}");
        }
    }
}
