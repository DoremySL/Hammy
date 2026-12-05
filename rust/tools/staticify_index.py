# -*- coding: utf-8 -*-
"""把共用 ui/index.html 模板的占位符改为静态引用，产出 Rust 入口 ui/index_tauri.html。"""
import io
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
UI = Path(__file__).resolve().parent.parent.parent / "ui"
p = UI / "index.html"
out = UI / "index_tauri.html"
t = p.read_text(encoding="utf-8")

css_old = "<style>\n<!--INJECT_CSS-->\n</style>"
css_new = '<link rel="icon" href="data:," />\n<link rel="stylesheet" href="styles.css" />'
js_old = "<script>\n<!--INJECT_JS-->\n</script>"
mods = [
    "bridge.js", "core.js", "grid.js", "detail.js", "sources.js",
    "actions.js", "rename.js", "settings.js", "prompts.js", "terms.js",
    "workspace.js", "experimental.js", "bootstrap.js",
]
js_new = "\n".join(f'<script src="js/{m}"></script>' for m in mods)

assert css_old in t, "CSS 占位符形态不匹配"
assert js_old in t, "JS 占位符形态不匹配"
t = t.replace(css_old, css_new).replace(js_old, js_new)
# 禁用 WebView2 输入历史下拉（动态输入框由 bridge.js 兜底）
t = t.replace("<input ", '<input autocomplete="off" ')
# Tauri 2 全局 API（bridge.js 依赖 window.__TAURI__）
head_inject = '<meta name="viewport" content="width=device-width, initial-scale=1" />'
t = t.replace(
    head_inject,
    head_inject + '\n<!-- Tauri 全局桥（bridge.js 依赖 window.__TAURI__） -->',
    1,
)
out.write_text(t, encoding="utf-8", newline="\n")
print("OK — script count:", t.count('<script src="js/'))
