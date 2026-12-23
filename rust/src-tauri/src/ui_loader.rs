//! UI 静态回源：`ui://` 从 exe 同级 `ui\` 目录按 URI 路径读文件（前端不内嵌，改前端无需重编译）。

use std::path::PathBuf;

use hammy_app::services::env::app_root;

/// 前端资源根目录（exe 同级 `ui\`）。
pub fn ui_dir() -> PathBuf {
    app_root().join("ui")
}

/// 按扩展名给 Content-Type。
fn mime(rel: &str) -> &'static str {
    let ext = rel.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        _ => "application/octet-stream",
    }
}

/// 解析 URI 路径 → `(文件字节, Content-Type)`；拒绝 `..`/越界路径（穿越防护），缺失 → None（404）。
pub fn resolve(uri_path: &str) -> Option<(Vec<u8>, String)> {
    let rel = uri_path.trim_start_matches('/');
    let rel = if rel.is_empty() {
        "index_tauri.html"
    } else {
        rel
    };
    if rel.split(['/', '\\']).any(|seg| seg == "..") {
        return None;
    }
    let base = ui_dir().canonicalize().ok()?;
    let full = base.join(rel);
    let canon = full.canonicalize().ok()?;
    if !canon.starts_with(&base) {
        return None;
    }
    let body = std::fs::read(canon).ok()?;
    Some((body, mime(rel).to_string()))
}
