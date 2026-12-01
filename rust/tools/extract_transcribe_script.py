# -*- coding: utf-8 -*-
"""从 Python 真值源拷贝 transcribe_worker.py 原文，生成黄金串并同步 Rust 常量。

0.3.1 起，转录脚本由内联 `_TRANSCRIBE_SCRIPT` 改为真实文件
`gui_app/transcribe_worker.py`（按 `python transcribe_worker.py params.json`
执行），本工具改为整文件字节拷贝。

Rust 对位（crates/hammy-app/src/services/transcribe.rs 的 TRANSCRIBE_WORKER 常量）
在内联测试中 include_str! 本工具产出的黄金串逐字节比对，保证 worker 常量与
Python 原文零漂移；同时直接重写 transcribe.rs 内的常量体（raw string，
Python 版更新后跑一次本脚本即完成同步）。

用法（在仓库根目录下）：
    python tools\\extract_transcribe_script.py

产出：
    crates/hammy-app/tests/fixtures/transcribe_worker.py（黄金串）
    crates/hammy-app/src/services/transcribe.rs（TRANSCRIBE_WORKER 常量体）
"""

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# Python 真值源（bug修复版树；后续 Python 侧更新后改此路径）
PY_SRC = REPO.parent / "Hammy-v0.3.1" / "gui_app" / "transcribe_worker.py"
OUT = REPO / "crates" / "hammy-app" / "tests" / "fixtures" / "transcribe_worker.py"
RS = REPO / "crates" / "hammy-app" / "src" / "services" / "transcribe.rs"

CONST_HEAD = 'pub const TRANSCRIBE_WORKER: &str = r#"'
CONST_TAIL = '"#;'


def main() -> None:
    worker = PY_SRC.read_text(encoding="utf-8")
    if '"#' in worker:
        raise SystemExit('worker 含 `"#` 序列，无法作为 Rust raw string 嵌入')

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(worker.encode("utf-8"))
    print(f"written: {OUT} ({len(worker.encode('utf-8'))} bytes)")

    rs_text = RS.read_text(encoding="utf-8")
    start = rs_text.find(CONST_HEAD)
    if start < 0:
        raise SystemExit(f"未找到 Rust 常量头：{CONST_HEAD!r}")
    body_start = start + len(CONST_HEAD)
    end = rs_text.find(CONST_TAIL, body_start)
    if end < 0:
        raise SystemExit(f"未找到 Rust 常量尾：{CONST_TAIL!r}")
    rs_text = rs_text[:body_start] + worker + rs_text[end:]
    RS.write_text(rs_text, encoding="utf-8", newline="\n")
    print(f"synced:  {RS} (TRANSCRIBE_WORKER)")


if __name__ == "__main__":
    main()
