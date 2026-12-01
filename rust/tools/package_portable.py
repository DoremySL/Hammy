"""package_portable.py — 便携版打包脚本（计划书 §7.5 打包纪律）。

布局（就地更新模式）：
  dist/hammy-portable/hammy.exe          # 主程序（前端走 ui 目录磁盘加载）
  dist/hammy-portable/ui/                # 前端资源（必须与 exe 同级，不可删）
  dist/hammy-portable/README-portable.txt# 使用说明 + ffmpeg 引导
  dist/hammy-portable/ffmpeg/            # 可选：用户自带 ffmpeg（存在则复制）
  dist/hammy-portable/_workspace/        # 用户数据（已存在则【绝不触碰】）
  dist/hammy-portable/models/ 等         # 同上，绝不 wipe

纪律（计划书 §7.5）：只覆盖产物，绝不删除 Tagger/venv/_workspace/ffmpeg 等
用户数据/目录；打包产物 zip 命名带版本号。
"""

import os
import shutil
import subprocess
import sys
import zipfile

sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # hammy/
EXE = os.path.join(ROOT, "target", "release", "hammy.exe")
DIST = os.path.join(ROOT, "dist")
OUT_DIR = os.path.join(DIST, "hammy-portable")
VERSION = "0.3.2"

README_PORTABLE = """Hammy 便携版
============

启动
  双击 hammy.exe（需 Windows 10 1809+ 与 WebView2 Runtime；
  Win11 自带。缺 WebView2 时请安装：
  https://developer.microsoft.com/microsoft-edge/webview2/）

  ui\\ 文件夹是前端资源，必须与 hammy.exe 同级，不可删除或改名。

ffmpeg 放置（必需）
  把 ffmpeg.exe / ffprobe.exe 放进本目录的 ffmpeg\\ 文件夹，
  或安装到系统 PATH。缺少时程序启动会给出指引。

数据目录（全部在本目录内，不写系统盘）
  _workspace\\   配置 / 缩略图 / NFO / history / 临时文件 / WebView2 缓存
  models\\       llama.cpp 的 .gguf 模型默认目录

升级
  直接用新 hammy.exe 覆盖本文件即可；_workspace 与已安装的
  扩展模块（faster-whisper / Tagger / ort-embedding / llama.cpp /
  UV-Tool）全部保留，不会被删除。

扩展模块
  首次使用在「扩展功能」页安装；依赖 uv（自动下载到 UV-Tool\\）。
"""


def main() -> int:
    if not os.path.isfile(EXE):
        print("缺少 release 产物，先执行：cargo build --release -p hammy")
        return 1
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. 主程序（只覆盖产物）
    shutil.copy2(EXE, os.path.join(OUT_DIR, "hammy.exe"))

    # 2. 说明文件
    with open(
        os.path.join(OUT_DIR, "README-portable.txt"), "w", encoding="utf-8", newline="\r\n"
    ) as f:
        f.write(README_PORTABLE)

    # 2.5 前端资源（UI 磁盘加载，必须与 exe 同级；只覆盖应用自有文件）
    #     前端与 Python 版共用仓库顶层 ui/（Rust 入口 index_tauri.html 在其中）
    shutil.copytree(
        os.path.join(os.path.dirname(ROOT), "ui"),
        os.path.join(OUT_DIR, "ui"),
        dirs_exist_ok=True,
    )

    # 3. 可选：用户已在本仓库测试用的 ffmpeg/ 随包（存在才带）
    src_ffmpeg = os.path.join(ROOT, "ffmpeg")
    dst_ffmpeg = os.path.join(OUT_DIR, "ffmpeg")
    if os.path.isdir(src_ffmpeg) and not os.path.isdir(dst_ffmpeg):
        shutil.copytree(src_ffmpeg, dst_ffmpeg)
        print("已随包 ffmpeg/")

    # 4. 绝不 wipe 用户数据：_workspace/models 等已存在则原样保留
    for keep in ("_workspace", "models", "llama.cpp", "UV-Tool",
                 "faster-whisper", "Tagger", "ort-embedding"):
        os.makedirs(os.path.join(OUT_DIR, keep), exist_ok=True)

    # 5. zip——只收应用自有产物（exe / 说明 / ui\ / 可选 ffmpeg\）。
    #    _workspace、models、llama.cpp、UV-Tool、扩展模块等运行期数据
    #    【绝不入包】：那是本机使用产生的（含按需下载的大文件），不是交付物
    zip_path = os.path.join(DIST, f"hammy-portable-{VERSION}.zip")
    if os.path.exists(zip_path):
        os.remove(zip_path)
    allowed_top = {"hammy.exe", "README-portable.txt", "ui", "ffmpeg"}
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for entry in sorted(os.listdir(OUT_DIR)):
            if entry not in allowed_top:
                continue
            full = os.path.join(OUT_DIR, entry)
            if os.path.isfile(full):
                z.write(full, os.path.join("hammy-portable", entry))
                continue
            for dirpath, _dirs, files in os.walk(full):
                for fn in files:
                    fp = os.path.join(dirpath, fn)
                    z.write(
                        fp,
                        os.path.join("hammy-portable", os.path.relpath(fp, OUT_DIR)),
                    )
    size_mb = os.path.getsize(zip_path) / 1024 / 1024
    print(f"便携包完成: {zip_path} ({size_mb:.1f} MB)")

    # 6. 校验：exe 可执行（--help 不存在，直接检查 PE 头）
    with open(os.path.join(OUT_DIR, "hammy.exe"), "rb") as f:
        assert f.read(2) == b"MZ", "exe 损坏"
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
