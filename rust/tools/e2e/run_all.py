# -*- coding: utf-8 -*-
"""run_all.py — hammy e2e 一键跑批：smoke_ui + six_scenarios 顺序执行并汇总。

用法：
    python run_all.py              # 全量（冒烟 + 六场景）
    python run_all.py --only smoke # 只跑冒烟
    python run_all.py --only six   # 只跑六场景
    python run_all.py --exe <path> --port 9400

退出码：0 = 全部场景 PASS；1 = 存在 FAIL（FAIL 明细见 e2e_report.md 与 out/*.json）。
运行前自动：构建桩 exe（若缺）、清扫残留进程。运行后自动：杀干净 hammy.exe /
msedgewebview2（仅命令行含 hammy 的）/ 桩进程。
"""
import argparse
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cdp_client as cdp  # noqa: E402


# 仓库根目录（脚本位于 <repo>/tools/e2e/）
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SMOKE = os.path.join(HERE, "smoke_ui.py")
SIX = os.path.join(HERE, "six_scenarios.py")
STUB_DIR = os.path.join(HERE, "stub_llama_exe")
STUB_BUILD = os.path.join(STUB_DIR, "target", "release", "llama-server.exe")
CARGO = os.environ.get("CARGO", "cargo")


def ensure_stub_built():
    if os.path.isfile(STUB_BUILD):
        return True
    print("== 构建 stub llama-server.exe ==")
    r = subprocess.run([CARGO, "build", "--release"], cwd=STUB_DIR,
                       capture_output=True, timeout=300)
    ok = os.path.isfile(STUB_BUILD)
    if not ok:
        print(r.stdout.decode("utf-8", "replace")[-1500:])
        print(r.stderr.decode("utf-8", "replace")[-1500:])
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(
    REPO_ROOT, "dist", "hammy-portable", "hammy.exe"))
    ap.add_argument("--port", type=int, default=9400)
    ap.add_argument("--only", choices=["smoke", "six"], default=None)
    args = ap.parse_args()

    if not os.path.isfile(args.exe):
        print("EXE 不存在:", args.exe)
        return 1

    cdp.cleanup_webviews()
    results = {}
    if not ensure_stub_built():
        print("stub exe 构建失败")
        return 1

    rc_smoke = rc_six = None
    if args.only in (None, "smoke"):
        print("\n" + "=" * 64)
        print("== 阶段 1/2：UI 冒烟（smoke_ui.py）==")
        print("=" * 64)
        rc_smoke = subprocess.run([sys.executable, SMOKE, "--exe", args.exe,
                                   "--port", str(args.port)]).returncode
        results["smoke_ui"] = "PASS" if rc_smoke == 0 else "FAIL"
    if args.only in (None, "six"):
        print("\n" + "=" * 64)
        print("== 阶段 2/2：桩 llama 六场景（six_scenarios.py）==")
        print("=" * 64)
        rc_six = subprocess.run([sys.executable, SIX, "--exe", args.exe,
                                 "--port", str(args.port)]).returncode
        results["six_scenarios"] = "PASS" if rc_six == 0 else "FAIL"

    # 终局清扫
    cdp.cleanup_webviews()
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)

    print("\n" + "=" * 64)
    print("== 汇总 ==")
    for k, v in results.items():
        print("  %-16s %s" % (k, v))
    print("FAIL 明细：out/smoke_result.json / out/scenarios_result.json")
    print("=" * 64)

    all_rc = max(rc for rc in (rc_smoke, rc_six) if rc is not None) \
        if results else 1
    print("RUN_ALL:", "PASS" if all_rc == 0 else "FAIL")
    return all_rc


if __name__ == "__main__":
    sys.exit(main())
