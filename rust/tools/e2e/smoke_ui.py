# -*- coding: utf-8 -*-
"""smoke_ui.py — CDP 驱动 hammy.exe 的 UI 冒烟测试。

流程：
 1. 用真实 ffmpeg 生成 3s 测试视频（ffmpeg 路径取自 hammy check_startup，
    兜底 winget 全局匹配）
 2. 启动 release exe（CDP 9400）→ 等 pywebviewready → 等 <main> 渲染
 3. 断言 window.__ui 存在、前端根节点有内容（真的渲染了）
 4. 逐个 API 断言：check_startup / get_config / get_experimental_status /
    scan / list_presets
 5. 启动窗口期 console error 检查（ready 后再观察 5s）
 6. add_sources 测试视频 → scan 断言 pending≥1（不跑 AI 处理）→ 撤销 adhoc
 7. 收尾：杀 hammy.exe / msedgewebview2（仅命令行含 hammy 的）

退出码 0=全 PASS，1=有 FAIL。结果 JSON 同时写入 tools/e2e/out/smoke_result.json。
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cdp_client as cdp  # noqa: E402


# 仓库根目录（脚本位于 <repo>/tools/e2e/）
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_EXE = os.path.join(
    os.environ.get("E2E_REPO_ROOT", REPO_ROOT),
    "dist", "hammy-portable", "hammy.exe")
DEFAULT_PORT = 9400
OUT_DIR = os.path.join(HERE, "out")
TMP_DIR = os.path.join(HERE, "tmp")

RESULTS = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    RESULTS.append({"name": name, "status": status, "detail": str(detail)[:500]})
    print("[%s] %s%s" % (status, name, (" — " + str(detail)[:300]) if detail else ""))
    return cond


def find_ffmpeg_fallback():
    m = glob.glob(
        os.path.expandvars(
            r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg_*\bin\ffmpeg.exe"
        )
    )
    if m:
        return sorted(m)[-1]
    for d in os.environ.get("PATH", "").split(os.pathsep):
        p = os.path.join(d, "ffmpeg.exe")
        if os.path.isfile(p):
            return p
    return None


def gen_video(ffmpeg, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path):
        os.remove(out_path)
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=10",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", out_path,
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=120)
    if r.returncode != 0 or not os.path.isfile(out_path):
        raise RuntimeError("ffmpeg 生成测试视频失败: %s" % r.stderr.decode("utf-8", "replace")[-400:])
    return os.path.getsize(out_path)


def api_eval(c, method, *args, timeout=40):
    """经前端桥调用 hammy API（与真实 UI 同路径），返回解析后的 JSON。"""
    js = "window.pywebview.api.%s(%s)" % (
        method, ",".join(json.dumps(a) for a in args),
    )
    v = c.eval_js(js, await_promise=True, timeout=timeout)
    if isinstance(v, str) and v.startswith("{") or isinstance(v, str) and v.startswith("["):
        try:
            return json.loads(v)
        except Exception:
            return v
    return v


def norm(p):
    return os.path.normcase(os.path.normpath(p or ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=DEFAULT_EXE)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--skip-cleanup", action="store_true")
    args = ap.parse_args()

    exe = os.path.abspath(args.exe)
    if not os.path.isfile(exe):
        print("EXE 不存在:", exe)
        return 1
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    # 0. 残留清扫（上次异常退出的 hammy/webview）
    cdp.cleanup_webviews()
    time.sleep(0.5)

    proc = None
    client = None
    try:
        # 1. 启动 + CDP 挂载
        print("== 启动 hammy.exe（CDP 端口 %d）==" % args.port)
        t0 = time.time()
        proc = cdp.launch_hammy(exe, args.port)
        client = cdp.connect_to_hammy(args.port, timeout=30)
        print("CDP 已挂载，耗时 %.1fs" % (time.time() - t0))
        # 尽早挂 unhandledrejection/error 钩子（辅助定位启动期未捕获异常）
        try:
            client.eval_js(
                "window.__e2e_errs=window.__e2e_errs||[];"
                "window.addEventListener('unhandledrejection',function(e){"
                "var r=e.reason;var m='';try{m=String(r&&(r.stack||r.message)||r)}"
                "catch(_){m='?'}window.__e2e_errs.push({t:'rejection',msg:m});});"
                "window.addEventListener('error',function(e){"
                "window.__e2e_errs.push({t:'error',msg:e.message});});", timeout=5)
        except cdp.CDPError:
            pass

        # 2. 等 pywebviewready（桥就绪）+ 前端渲染
        ready = client.wait_ready(timeout=60)
        t_ready = time.time()
        check("pywebviewready 桥就绪", ready is True)
        main_nodes = client.wait_main_content(timeout=30)
        check("前端 <main> 根节点有内容", main_nodes > 0, "%d 个元素" % main_nodes)

        ui_obj = client.eval_js(
            "(typeof window.__ui === 'object' && window.__ui !== null "
            "&& typeof window.__ui.appendLog === 'function')", timeout=5)
        check("window.__ui 事件对象存在", ui_obj is True, "appendLog 可调")

        # bootstrap 是否真正完成：#app-loading 应被 hideAppLoading 隐藏
        boot_ok = False
        try:
            deadline = time.time() + 30
            while time.time() < deadline:
                if client.eval_js(
                    "(function(){var el=document.getElementById('app-loading');"
                    "return el ? (el.style.display==='none'||el.style.opacity==='0') : true;})()",
                    timeout=5,
                ):
                    boot_ok = True
                    break
                time.sleep(1)
        except cdp.CDPError:
            pass
        check("bootstrap 完成（#app-loading 隐藏）", boot_ok,
              "未完成：页面停在『正在加载…』——疑似 bug：pywebview.api Proxy 未屏蔽 "
              "then，Promise.resolve(api) 永不 resolve（详见 e2e_report.md）")

        # 3. console error 观察：ready 后再等 5s，汇总启动窗口期错误
        time.sleep(5)
        errs = [e for e in client.console_errors if "favicon" not in e.get("text", "")]
        check("启动窗口期无 console error", len(errs) == 0,
              "; ".join(e.get("text", "")[:200] for e in errs) if errs else "0 条")
        try:
            hook_errs = client.eval_js("JSON.stringify(window.__e2e_errs||[])", timeout=5)
            if hook_errs:
                print("页面 unhandledrejection/error 钩子捕获:",
                      json.dumps(json.loads(hook_errs), ensure_ascii=False)[:800])
        except cdp.CDPError:
            pass
        with open(os.path.join(OUT_DIR, "smoke_console.json"), "w", encoding="utf-8") as f:
            json.dump(client.console_all, f, ensure_ascii=False, indent=2)

        # 4. API 面逐个断言
        su = api_eval(client, "check_startup", timeout=60)
        check("check_startup ok=true", isinstance(su, dict) and su.get("ok") is True,
              json.dumps(su, ensure_ascii=False)[:220])
        check("check_startup ffmpeg=true", isinstance(su, dict) and su.get("ffmpeg") is True,
              su.get("ffmpeg_path") if isinstance(su, dict) else su)
        ffmpeg = (su or {}).get("ffmpeg_path") or find_ffmpeg_fallback()

        cfg = api_eval(client, "get_config")
        ai = (cfg or {}).get("ai") if isinstance(cfg, dict) else None
        check("get_config 有 ai 段", isinstance(ai, dict) and bool(ai.get("base_url")),
              "base_url=%s" % (ai or {}).get("base_url"))

        exp = api_eval(client, "get_experimental_status")
        sections = ["uv", "llama", "tagger", "whisper", "ragvec"]
        missing = [s for s in sections
                   if not isinstance((exp or {}).get(s), dict)]
        check("get_experimental_status 五段齐全", not missing and isinstance(exp, dict),
              "缺: %s" % (missing or "无") + "；keys=%s" % sorted((exp or {}).keys()))

        scan0 = api_eval(client, "scan")
        ok_scan = isinstance(scan0, dict) and all(
            isinstance(scan0.get(k), list) for k in ("pending", "processed", "failed"))
        check("scan 返回 pending/processed/failed 数组", ok_scan,
              "pending=%d processed=%d failed=%d" % (
                  len((scan0 or {}).get("pending", [])),
                  len((scan0 or {}).get("processed", [])),
                  len((scan0 or {}).get("failed", []))) if ok_scan else scan0)

        presets = api_eval(client, "list_presets")
        check("list_presets 非空", isinstance(presets, list) and len(presets) >= 1,
              "%d 个预设" % len(presets) if isinstance(presets, list) else presets)

        # 5. 测试视频 → add_sources → scan pending≥1
        video = os.path.join(TMP_DIR, "e2e_smoke_video.mp4")
        size = gen_video(ffmpeg, video)
        print("测试视频已生成: %s (%.1f KB)" % (video, size / 1024))
        add = api_eval(client, "add_sources", [video])
        pend_paths = [norm(e.get("path")) for e in (add or {}).get("pending", [])]
        check("add_sources 后 scan pending≥1 且含测试视频",
              norm(video) in pend_paths,
              "pending=%d" % len(pend_paths))
        if norm(video) not in pend_paths:
            # 容错：再扫一次
            scan2 = api_eval(client, "scan")
            pend_paths2 = [norm(e.get("path")) for e in (scan2 or {}).get("pending", [])]
            check("重扫后 pending 含测试视频", norm(video) in pend_paths2,
                  "pending=%d" % len(pend_paths2))

        # 撤销 adhoc（不跑 AI 处理，留给场景六）
        api_eval(client, "remove_source", video, True)
        scan3 = api_eval(client, "scan")
        pend3 = [norm(e.get("path")) for e in (scan3 or {}).get("pending", [])]
        check("撤销 adhoc 后 pending 归零", norm(video) not in pend3 and len(pend3) == 0,
              "pending=%d" % len(pend3))

        print("== smoke 完成（%.1fs）==" % (time.time() - t_ready))
        return 0 if all(r["status"] == "PASS" for r in RESULTS) else 1
    finally:
        try:
            if client:
                client.close()
        except Exception:
            pass
        if proc:
            cdp.kill_tree(proc.pid)
        pids = cdp.cleanup_webviews()
        if pids:
            print("兜底清扫 webview/hammy 进程: %s" % pids)
        with open(os.path.join(OUT_DIR, "smoke_result.json"), "w", encoding="utf-8") as f:
            json.dump(RESULTS, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        check("smoke 异常终止", False, repr(e))
        rc = 1
    finally:
        # 异常路径也补一次清扫
        cdp.cleanup_webviews()
    print("SMOKE RESULT:", "PASS" if rc == 0 else "FAIL")
    sys.exit(rc)
