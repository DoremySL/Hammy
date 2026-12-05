# -*- coding: utf-8 -*-
"""快速查看 golden.json 形状（开发辅助，不进对拍链路）。"""
import io
import json
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
p = Path(__file__).resolve().parent.parent / "crates" / "hammy-engine" / "tests" / "fixtures" / "golden" / "golden.json"
d = json.loads(p.read_text(encoding="utf-8"))
for v in d["videos"]:
    print(v["video"], "| key_ts:", len(v["key_ts"]), "| sampled:", v["sampled_ts"],
          "| frames:", len(v["frames"]), "| stem:", v["new_stem"], "| status:", v["rename_status"],
          "| renamed:", v["renamed_to"], "| dur:", v["meta"]["duration"],
          "| ct:", repr(v["meta"]["creation_time"]),
          "| video:", "None" if v["meta"]["video"] is None else list(v["meta"]["video"].keys())[:3])
print("scan:", d["tree"]["scan"])
print("dups:", json.dumps(d["tree"]["dup_groups"], ensure_ascii=False)[:500])
print("dup_hash:", d["tree"]["dup_hash"])
