//! UI 静态回源：`ui://` 从 exe 同级 `ui\` 目录按 URI 路径读文件；`index.html` 动态替换为静态 CSS/JS 引用。

use std::path::PathBuf;

use hammy_app::services::env::app_root;

const JS_MODS: &[&str] = &[
    "bridge.js",
    "core.js",
    "grid.js",
    "detail.js",
    "sources.js",
    "actions.js",
    "rename.js",
    "settings.js",
    "prompts.js",
    "terms.js",
    "workspace.js",
    "experimental.js",
    "bootstrap.js",
];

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

/// 将共用模板 `ui/index.html` 占位符展开为 Tauri 静态资源引用。
fn render_index_html(raw: &str) -> Vec<u8> {
    const CSS_OLD: &str = "<style>\n<!--INJECT_CSS-->\n</style>";
    const CSS_NEW: &str =
        "<link rel=\"icon\" href=\"data:,\" />\n<link rel=\"stylesheet\" href=\"styles.css\" />";
    const JS_OLD: &str = "<script>\n<!--INJECT_JS-->\n</script>";
    let js_new: String = JS_MODS
        .iter()
        .map(|m| format!("<script src=\"js/{m}\"></script>"))
        .collect::<Vec<_>>()
        .join("\n");
    let normalized = raw.replace("\r\n", "\n");
    let html = normalized
        .replace(CSS_OLD, CSS_NEW)
        .replace(JS_OLD, &js_new)
        .replace("<input ", "<input autocomplete=\"off\" ");
    html.into_bytes()
}

/// 解析 URI 路径 → `(文件字节, Content-Type)`；拒绝 `..`/越界路径（穿越防护），缺失 → None（404）。
pub fn resolve(uri_path: &str) -> Option<(Vec<u8>, String)> {
    let rel = uri_path.trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };
    if rel.split(['/', '\\']).any(|seg| seg == "..") {
        return None;
    }
    let base = ui_dir().canonicalize().ok()?;
    let full = base.join(rel);
    let canon = full.canonicalize().ok()?;
    if !canon.starts_with(&base) {
        return None;
    }
    let body = if rel.eq_ignore_ascii_case("index.html") {
        let raw = std::fs::read_to_string(canon).ok()?;
        render_index_html(&raw)
    } else {
        std::fs::read(canon).ok()?
    };
    Some((body, mime(rel).to_string()))
}
