# -*- coding: utf-8 -*-
"""Phase 0 golden 数据采集（计划书 §Phase 0.3）。

用 Python 原版引擎（Hammy-0.2.3 的 batch_rename 包）对测试视频导出基准数据，
供 Rust 侧 real_golden.rs 集成测试逐字段对拍。
产出两文件：golden.json（本机视频元数据，不入库）、tree.json（合成数据，入库）。

用法（在仓库根目录下）：
    set PATH=<ffmpeg bin>;%PATH%
    set PYTHONIOENCODING=utf-8
    python tools\\collect_golden.py

产出目录：crates/hammy-engine/tests/fixtures/golden/
"""

import base64
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parent.parent
# rust/ 可能在仓库内或临时工作目录，引擎源用环境变量优先
PY_SRC = Path(os.environ.get("HAMMY_PY_SRC") or REPO.parent)
VIDEOS = Path(os.environ.get("HAMMY_TEST_VIDEOS") or REPO.parent.parent / "测试视频")
OUT = REPO / "crates" / "hammy-engine" / "tests" / "fixtures" / "golden"

sys.path.insert(0, str(PY_SRC))

from batch_rename.config import Config  # noqa: E402
from batch_rename import video as video_mod  # noqa: E402
from batch_rename.collector import VideoCollector  # noqa: E402
from batch_rename.dedup import find_duplicates, partial_hash  # noqa: E402
from batch_rename.dependencies import ffmpeg_tools  # noqa: E402
from batch_rename.naming import build_new_stem, rename_video  # noqa: E402
from batch_rename.nfo import _build_nfo_xml  # noqa: E402

GOLDEN_MTIME = 1600000000  # 2020-09-13，重命名基准的固定 mtime


def md5_of(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def collect_video_golden(name: str) -> dict:
    """对单个测试视频导出：probe 元数据、关键帧、抽帧 md5、NFO、重命名。"""
    src = VIDEOS / name
    # 副本放系统临时目录（不进 fixtures；重命名日期取自副本创建时间，两侧各自
    # 运行时生成，对拍时按「日期段归一」比较）
    work = Path(tempfile.mkdtemp(prefix="hammy-golden-"))
    vp = work / Path(name).name
    shutil.copy2(src, vp)
    # 固定 mtime（creation_time 存在于元数据时日期取自元数据，此为兜底基准）
    os.utime(vp, (GOLDEN_MTIME, GOLDEN_MTIME))
    vp_str = str(vp)

    ev = threading.Event()
    cfg = Config()
    cfg.validate()
    info = video_mod._probe_meta(vp_str, ev)
    duration = info.get("duration") or (info.get("video") or {}).get("duration") or 0.0
    key_ts = video_mod._staggered_keyframe_probe(
        vp_str, cfg, ev, duration, info.get("start_time", 0.0)
    ) or []
    timestamps = [t for t, _ in video_mod.select_point_samples(
        duration, key_ts, cfg.sampling_points, cfg.frames_per_point)]
    info2, frames = video_mod.probe_and_extract_keyframes(vp_str, cfg, ev)
    # 未裁剪帧两侧复用同一 ffmpeg 输出可 md5 对拍；裁剪帧经 PIL 重编码，
    # 字节依赖编码器，仅对拍尺寸（等价裁剪框决策）
    ref_cmd = [ffmpeg_tools.ffmpeg, "-y", "-ss", "0", "-i", vp_str, "-vframes", "1",
               "-vf", video_mod._default_frame_vf(cfg), "-q:v", "2",
               "-f", "image2", "pipe:1"]
    rc, ref_out, _ = video_mod.run_subprocess_with_cancel(ref_cmd, 30.0, ev)
    ref_wh = Image.open(io.BytesIO(ref_out)).size if rc == 0 and ref_out else None
    frames_gold = []
    for f in frames:
        raw = base64.b64decode(f.b64)
        w, h = Image.open(io.BytesIO(raw)).size
        cropped = ref_wh is not None and (w, h) != ref_wh
        frames_gold.append({"ts": f.ts, "w": w, "h": h,
                            "md5": None if cropped else md5_of(raw)})

    nfo = _build_nfo_xml("测试标题", "测试剧情", ["tag1", "tag2"], info2, Path(name).stem, "ok")
    # processed_at 与时间相关，对拍时归一
    nfo_norm = "\n".join(
        "        <processed_at>T</processed_at>" if l.strip().startswith("<processed_at>") else l
        for l in nfo.splitlines()
    ) + "\n"

    # 重命名（真实 os.replace；重命名后 NFO 等伴随逻辑不在 golden 范围）
    stem = build_new_stem(vp_str, info2, "测试标题", cfg)
    ph = partial_hash(vp_str)  # rename 前计算（rename 后路径失效）
    new_path, status = rename_video(vp_str, stem, cfg)

    return {
        "video": name,
        "meta": info,
        "key_ts": key_ts,
        "sampled_ts": timestamps,
        "frames": frames_gold,
        "nfo_xml": nfo_norm,
        "new_stem": stem,
        "rename_status": status,
        "renamed_to": Path(new_path).name,
        "partial_hash": ph,
    }


def collect_tree_golden() -> dict:
    """合成目录树：collector 扫描顺序 + 去重分组。"""
    tree = OUT / "tree"
    if tree.exists():
        shutil.rmtree(tree)
    (tree / "sub").mkdir(parents=True)
    (tree / "_failed").mkdir()
    (tree / "_duplicates").mkdir()
    (tree / "emptydir").mkdir()
    (tree / "a.mp4").write_bytes(b"x")
    (tree / "b.mkv").write_bytes(b"x")
    (tree / "notes.txt").write_bytes(b"x")
    (tree / "photo.jpg").write_bytes(b"x")
    (tree / "video (1).mp4").write_bytes(b"x")
    (tree / ".hidden.mp4").write_bytes(b"x")
    (tree / "sub" / "c.mp4").write_bytes(b"x")
    (tree / "_failed" / "x.mp4").write_bytes(b"x")
    (tree / "_duplicates" / "y.mp4").write_bytes(b"x")
    # MPEG-TS 头：4 个 188 字节包，每包首字节 0x47
    ts_header = (bytes([0x47]) + bytes(187)) * 4
    (tree / "real.ts").write_bytes(ts_header)
    (tree / "typescript.ts").write_bytes(
        b'import { Component } from "@angular/core";\n\nexport class A {}\n'
    )

    # 去重目录先建（扫描基准 = 最终树状态，Rust 对拍时树一致）
    dups = tree / "dups"
    dups.mkdir()
    payload_d = b"dup content here!!" * 50
    payload_e = b"same size other one" * 50
    payload_f = b"unique size content" * 60
    (dups / "video.mp4").write_bytes(payload_d)
    (dups / "video (1).mp4").write_bytes(payload_d)
    (dups / "other.mp4").write_bytes(payload_e)
    (dups / "deep2").mkdir()
    (dups / "deep2" / "x.mp4").write_bytes(payload_d)
    (dups / "unique.mp4").write_bytes(payload_f)

    videos = VideoCollector.collect([str(tree)])
    rels = [str(Path(p).relative_to(tree)).replace("/", "\\") for p in videos]

    paths = [str(dups / n) for n in ("video.mp4", "video (1).mp4", "other.mp4", "unique.mp4")]
    paths.append(str(dups / "deep2" / "x.mp4"))
    groups = find_duplicates(paths)

    def norm_group(g):
        return {
            "keeps": [str(Path(p).relative_to(tree)).replace("/", "\\") for p in g["keeps"]],
            "remove": [str(Path(p).relative_to(tree)).replace("/", "\\") for p in g["remove"]],
            "size": g["size"],
        }

    return {
        "scan": rels,
        "dup_groups": [norm_group(g) for g in groups],
        "dup_hash": partial_hash(str(dups / "video.mp4")),
    }


# 代表性样本：相对 测试视频/ 的路径（容器/编码/时长/命名压力覆盖，排除 GB 级大文件）
GOLDEN_VIDEOS = [
    "hammy_bench 多种编码与容器/sample_anime.mp4",
    "hammy_bench 多种编码与容器/batch_01.ts",
    "hammy_bench 多种编码与容器/batch_06.mp4",
    "hammy_bench 多种编码与容器/sample_10min.mkv",
    "hammy_bench 多种编码与容器/sample_short.mp4",
    "hammy_bench 多种编码与容器/中文 新闻播报.mp4",
    "hammy_bench 多种编码与容器/英文.flv",
]


def main() -> None:
    if not ffmpeg_tools.ffmpeg or not ffmpeg_tools.ffprobe:
        ffmpeg_tools.locate()
    print(f"ffmpeg: {ffmpeg_tools.ffmpeg}")
    OUT.mkdir(parents=True, exist_ok=True)

    result = {"videos": []}
    for name in GOLDEN_VIDEOS:
        if not (VIDEOS / name).is_file():
            print(f"=== 跳过（缺失）: {name} ===")
            continue
        print(f"=== {name} ===")
        result["videos"].append(collect_video_golden(name))
    tree = collect_tree_golden()

    # golden.json 含本机视频元数据，不入库；tree.json 为合成数据，随库分发
    out_file = OUT / "golden.json"
    out_file.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {out_file}（含本机视频元数据，不入库）")
    tree_file = OUT / "tree.json"
    tree_file.write_text(json.dumps(tree, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {tree_file}（合成数据，入库）")


if __name__ == "__main__":
    main()
