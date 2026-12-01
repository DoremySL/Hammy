# -*- coding: utf-8 -*-
r"""性能对照脚本（Python 0.2.5 原版 vs Rust 版同一负载）。

用法：python tools\perf_compare_py.py
与 Rust 侧基准（cargo test --release -p hammy-engine bench -- --ignored --nocapture）
的数据集生成逻辑逐位一致（同 LCG、同条目/查询构造），可交叉验证：
1. 命中数一致 → 功能等价；
2. 耗时对比 → 优化效果。
"""
import sys
import time
from pathlib import Path

PY_SRC = Path(__file__).resolve().parent.parent.parent / "Hammy-main 0.2.5"
sys.path.insert(0, str(PY_SRC))

from batch_rename.tag_recall import TagRecall  # noqa: E402

MASK = (1 << 64) - 1


def lcg(state):
    """Rust benches.rs 同款 LCG（u64 wrapping）。state 为单元素列表。"""
    state[0] = (state[0] * 6364136223846793005 + 1442695040888963407) & MASK
    return state[0] >> 33


def bench_items(n):
    items = []
    for i in range(n):
        desc = f"测试描述 {i}： 场景说明文本"
        if i % 3 == 0:
            related = f"alias_{i} alt-name-{i}"
        elif i % 3 == 1:
            related = f"别名{i}"
        else:
            related = ""
        r = i % 4
        if r == 0:
            kw = f"标签{i}"
        elif r == 1:
            kw = f"latin_tag_{i}"
        elif r == 2:
            kw = f"Multi Word {i}"
        else:
            kw = f"compound_tag-{i}"
        items.append({
            "keyword": kw,
            "description": desc,
            "related": related,
            "group": "分组A" if i % 5 == 0 else "分组B",
        })
    return items


def query_text(state, items_len):
    words = []
    for _ in range(3):
        i = lcg(state) % items_len
        r = i % 4
        if r == 0:
            words.append(f"标签{i}")
        elif r == 1:
            words.append(f"latin_tag_{i}")
        elif r == 2:
            words.append(f"multi word {i}")
        else:
            words.append(f"compound_tag-{i}")
    words.append("背景是夜晚的城市街道，主角缓慢走进一栋旧公寓")
    return "，".join(words)


def main():
    items = bench_items(2000)

    t = time.perf_counter()
    tr = TagRecall(items, mode="on")
    build_ms = (time.perf_counter() - t) * 1000.0

    state = [0xDEADBEEF]
    queries = [query_text(state, 2000) for _ in range(200)]

    t = time.perf_counter()
    hits = 0
    for q in queries:
        _, kws = tr.literal_injection({"filename": q, "aux": ""})
        hits += len(kws)
    recall_ms = (time.perf_counter() - t) * 1000.0

    print(f"py  tag_recall_build  (2000 条): {build_ms:.1f} ms")
    print(f"py  tag_recall_recall (200 次): {recall_ms:.1f} ms（{hits} 次命中）")
    print("对照 Rust bench：hits 应同为 598（功能等价）")


if __name__ == "__main__":
    main()
