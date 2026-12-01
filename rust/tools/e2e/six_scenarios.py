# -*- coding: utf-8 -*-
"""six_scenarios.py — 桩 llama-server 六场景 e2e（全部经 CDP 调 hammy API）。

场景：
  S1 正常启停      : stub ok 模式 → launch→running→stop→停止
  S2 秒退          : stub exit 模式 → launch 返回 ok=false 且 error 含「退出」
  S3 启动中手动停止: stub hang 模式 → launch 挂起中 5s 后 stop → cancelled
  S4 端口冲突      : Python 占 8099 → launch 返回端口占用错误
  S5 健康超时回收  : stub hang 模式不手动停 → 90s 健康超时自动回收
  S6 处理链路      : 预写 config（ai.base_url=Python 桩 /v1）→ 真实 ffmpeg
                     测试视频 → process → onProcessDone → 改名 + NFO 断言

桩 exe（tools/e2e/stub_llama_exe，零依赖 Rust）被复制为
dist/hammy-portable/llama.cpp/llama-server.exe，行为由 exe 同目录
stub-mode.txt（每次 launch 前改写）决定：ok / exit / hang / flap。

退出码 0=全 PASS；结果写 tools/e2e/out/scenarios_result.json。
"""
import argparse
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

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
STUB_BUILD = os.path.join(HERE, "stub_llama_exe", "target", "release", "llama-server.exe")
STUB_SRC_PY = os.path.join(HERE, "stub_llama_server.py")
OUT_DIR = os.path.join(HERE, "out")
TMP_DIR = os.path.join(HERE, "tmp")

APP_DIR = os.path.dirname(os.path.abspath(DEFAULT_EXE))
LLAMA_DIR = os.path.join(APP_DIR, "llama.cpp")
STUB_EXE = os.path.join(LLAMA_DIR, "llama-server.exe")
STUB_MODE_FILE = os.path.join(LLAMA_DIR, "stub-mode.txt")
MODELS_DIR = os.path.join(APP_DIR, "models")
STUB_MODEL = os.path.join(MODELS_DIR, "e2e-stub-model.gguf")
CONFIG_FILE = os.path.join(APP_DIR, "_workspace", "config.json")
NFO_DIR = os.path.join(APP_DIR, "_workspace", "nfo")

S6_TITLE = "E2E测试标题六"
S6_AI_PORT = 8123

RESULTS = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    RESULTS.append({"name": name, "status": status, "detail": str(detail)[:600]})
    print("[%s] %s%s" % (status, name, (" — " + str(detail)[:280]) if detail else ""))
    return cond


def set_stub_mode(mode):
    with open(STUB_MODE_FILE, "w", encoding="ascii") as f:
        f.write(mode)


def api_eval(c, method, *args, timeout=60):
    """直连 pywebview.api（绕过前端 pywebviewReady——后者因桥 bug 不 resolve）。"""
    js = "window.pywebview.api.%s(%s)" % (
        method, ",".join(json.dumps(a) for a in args))
    return c.eval_js(js, await_promise=True, timeout=timeout)


def norm(p):
    return os.path.normcase(os.path.normpath(p or ""))


def setup_stub_exe():
    os.makedirs(LLAMA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    if not os.path.isfile(STUB_BUILD):
        raise RuntimeError("stub exe 未构建: %s（先跑 cargo build --release）" % STUB_BUILD)
    shutil.copy2(STUB_BUILD, STUB_EXE)
    if not os.path.isfile(STUB_MODEL):
        # 假 GGUF（launch 只要求文件存在；stub 不读模型）
        with open(STUB_MODEL, "wb") as f:
            f.write(b"E2E-STUB-GGUF\x00" + b"\x00" * 64)
    set_stub_mode("ok")
    return STUB_EXE


def find_ffmpeg(client=None):
    m = glob.glob(os.path.expandvars(
        r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg_*\bin\ffmpeg.exe"))
    if m:
        return sorted(m)[-1]
    if client is not None:
        try:
            su = api_eval(client, "check_startup", timeout=60)
            p = (su or {}).get("ffmpeg_path")
            if p and os.path.isfile(p):
                return p
        except Exception:
            pass
    return "ffmpeg"


def gen_video(ffmpeg, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path):
        os.remove(out_path)
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=10",
           "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-c:a", "aac", out_path]
    r = subprocess.run(cmd, capture_output=True, timeout=120)
    if r.returncode != 0 or not os.path.isfile(out_path):
        raise RuntimeError("ffmpeg 生成视频失败: %s"
                           % r.stderr.decode("utf-8", "replace")[-300:])
    return out_path


EVENT_RECORDER_JS = """
(function(){
  if (window.__e2e_installed) return 'already';
  window.__e2e_installed = true;
  window.__e2e_events = [];
  function trim(v){
    if (typeof v === 'string' && v.length > 300) return v.slice(0, 300) + '…';
    if (Array.isArray(v)) return v.slice(0, 5).map(trim);
    if (v && typeof v === 'object') { var o = {}, k = 0;
      for (var key in v) { if (k++ > 15) break; o[key] = trim(v[key]); } return o; }
    return v;
  }
  window.__TAURI__.event.listen('ui', function(e){
    var p = (e && e.payload) || {};
    var args = null;
    try { args = JSON.parse(JSON.stringify(p.args || [])); } catch (_) { args = null; }
    window.__e2e_events.push({method: p.method, args: args ? args.map(trim) : null, t: Date.now()});
  });
  return 'installed';
})()
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=DEFAULT_EXE)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--skip-cleanup", action="store_true")
    args = ap.parse_args()

    global APP_DIR, LLAMA_DIR, STUB_EXE, STUB_MODE_FILE, MODELS_DIR, STUB_MODEL, CONFIG_FILE, NFO_DIR
    APP_DIR = os.path.dirname(os.path.abspath(args.exe))
    LLAMA_DIR = os.path.join(APP_DIR, "llama.cpp")
    STUB_EXE = os.path.join(LLAMA_DIR, "llama-server.exe")
    STUB_MODE_FILE = os.path.join(LLAMA_DIR, "stub-mode.txt")
    MODELS_DIR = os.path.join(APP_DIR, "models")
    STUB_MODEL = os.path.join(MODELS_DIR, "e2e-stub-model.gguf")
    CONFIG_FILE = os.path.join(APP_DIR, "_workspace", "config.json")
    NFO_DIR = os.path.join(APP_DIR, "_workspace", "nfo")

    if not os.path.isfile(args.exe):
        print("EXE 不存在:", args.exe)
        return 1
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)

    cdp.cleanup_webviews()
    time.sleep(0.5)

    # ── 环境准备 ──
    setup_stub_exe()
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        cfg_backup = f.read()

    proc = None
    client = None
    ai_stub = None
    occupied_sock = None
    try:
        proc = cdp.launch_hammy(args.exe, args.port)
        client = cdp.connect_to_hammy(args.port, timeout=30)
        client.wait_ready(timeout=60)
        time.sleep(1.0)
        client.eval_js(EVENT_RECORDER_JS, timeout=10)
        print("hammy 已启动（CDP %d），事件记录器已挂载" % args.port)

        ffmpeg = find_ffmpeg(client)
        video_s6 = gen_video(ffmpeg, os.path.join(TMP_DIR, "e2e_s6_video.mp4"))
        print("S6 测试视频:", video_s6)

        # stub 就绪性（S1 前置断言）
        st0 = api_eval(client, "get_llama_status")
        check("S0 stub exe 就绪（llama.cpp/llama-server.exe）",
              st0.get("ready") is True, "ready=%s dir=%s" % (st0.get("ready"), LLAMA_DIR))

        # ═══ S1 正常启停 ═══
        # 已知 bug（见 e2e_report.md #2）：launch_llama 同步读子进程 stdout，
        # 健康检查永不执行 → 桩活着时 launch 永不返回。此处 45s 超时取证后
        # 强制 stop 收尾，S1 按实际行为判 FAIL。
        print("── S1 正常启停 ──")
        set_stub_mode("ok")
        r1 = None
        try:
            r1 = api_eval(client, "launch_llama", STUB_MODEL, {"port": 8091}, timeout=45)
        except cdp.CDPError as e:
            check("S1 launch_llama 返回", False,
                  "45s 未返回（launch 线程卡在读子进程 stdout，健康检查未执行）——%s" % str(e)[:120])
        if r1 is not None:
            check("S1 launch_llama ok=true", (r1 or {}).get("ok") is True,
                  json.dumps(r1, ensure_ascii=False)[:200])
        s1 = api_eval(client, "get_llama_status")
        check("S1 get_status running=true",
              s1.get("running") is True and s1.get("starting") is False,
              "running=%s starting=%s（bug#2 下恒卡 starting=true）" % (
                  s1.get("running"), s1.get("starting")))
        # 强制收尾：杀掉卡死的 launch
        p1 = api_eval(client, "stop_llama", timeout=30)
        print("  S1 强制 stop_llama:", json.dumps(p1, ensure_ascii=False)[:120])
        time.sleep(2)
        s1b = api_eval(client, "get_llama_status")
        check("S1 停止后 running=false", s1b.get("running") is False,
              "running=%s" % s1b.get("running"))

        # ═══ S2 秒退 ═══
        print("── S2 秒退 ──")
        set_stub_mode("exit")
        r2 = api_eval(client, "launch_llama", STUB_MODEL, {"port": 8092}, timeout=60)
        check("S2 launch ok=false", (r2 or {}).get("ok") is False, json.dumps(r2, ensure_ascii=False)[:200])
        check("S2 error 含「退出」", "退出" in str((r2 or {}).get("error", "")),
              (r2 or {}).get("error"))
        s2 = api_eval(client, "get_llama_status")
        check("S2 状态 running=false", s2.get("running") is False, "running=%s" % s2.get("running"))

        # ═══ S3 启动中手动停止 ═══
        print("── S3 启动中手动停止 ──")
        set_stub_mode("hang")
        client.eval_js(
            "window.__e2e_launch = window.pywebview.api.launch_llama(%s, %s); 'started'"
            % (json.dumps(STUB_MODEL), json.dumps({"port": 8094})), timeout=10)
        time.sleep(5)
        s3mid = api_eval(client, "get_llama_status")
        check("S3 挂起中 starting=true", s3mid.get("starting") is True,
              "starting=%s running=%s" % (s3mid.get("starting"), s3mid.get("running")))
        p3 = api_eval(client, "stop_llama", timeout=30)
        check("S3 手动 stop ok=true", (p3 or {}).get("ok") is True, json.dumps(p3, ensure_ascii=False)[:120])
        r3 = client.eval_js("window.__e2e_launch", await_promise=True, timeout=60)
        check("S3 launch 返回 cancelled",
              (r3 or {}).get("ok") is False and (r3 or {}).get("cancelled") is True
              and "启动已手动停止" in str((r3 or {}).get("error", "")),
              json.dumps(r3, ensure_ascii=False)[:200])
        s3 = api_eval(client, "get_llama_status")
        check("S3 状态 running=false", s3.get("running") is False, "running=%s" % s3.get("running"))

        # ═══ S4 端口冲突 ═══
        print("── S4 端口冲突 ──")
        occupied_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        occupied_sock.bind(("127.0.0.1", 8099))
        occupied_sock.listen(1)
        r4 = api_eval(client, "launch_llama", STUB_MODEL, {"port": 8099}, timeout=60)
        ok4 = ((r4 or {}).get("ok") is False and "8099" in str((r4 or {}).get("error", ""))
               and "已被占用" in str((r4 or {}).get("error", "")))
        check("S4 端口占用错误", ok4, json.dumps(r4, ensure_ascii=False)[:200])
        occupied_sock.close()
        occupied_sock = None
        s4 = api_eval(client, "get_llama_status")
        check("S4 未拉起进程 running=false", s4.get("running") is False, "running=%s" % s4.get("running"))

        # ═══ S5 健康超时自动回收 ═══
        # 已知 bug（#2）：健康检查与 90s 超时回收同处 wait_for_health，
        # 永远执行不到 → 最长等 100s 后强制收尾，按实际行为判 FAIL。
        print("── S5 健康超时回收（观察 100s）──")
        set_stub_mode("hang")
        client.eval_js(
            "window.__e2e_launch5 = window.pywebview.api.launch_llama(%s, %s); 'started'"
            % (json.dumps(STUB_MODEL), json.dumps({"port": 8095})), timeout=10)
        t5 = time.time()
        s5 = {}
        recycled = False
        while time.time() - t5 < 100:
            s5 = api_eval(client, "get_llama_status", timeout=20)
            if s5.get("running") is False and s5.get("starting") is False \
                    and (s5.get("launch_failed") or ""):
                recycled = True
                break
            time.sleep(3)
        elapsed5 = time.time() - t5
        check("S5 %.0fs 内健康超时自动回收" % elapsed5, recycled,
              "100s 内未回收：running=%s starting=%s launch_failed=%r"
              % (s5.get("running"), s5.get("starting"), s5.get("launch_failed"))
              + "（bug#2：wait_for_health 不可达，90s 超时回收永不生效）")
        check("S5 launch_failed 非空且含 90s 文案",
              bool(s5.get("launch_failed")) and "90" in str(s5.get("launch_failed")),
              str(s5.get("launch_failed"))[:220])
        # 强制收尾
        try:
            api_eval(client, "stop_llama", timeout=30)
            time.sleep(2)
        except Exception:
            pass
        s5b = api_eval(client, "get_llama_status")
        check("S5 强制收尾后 running=false", s5b.get("running") is False,
              "running=%s" % s5b.get("running"))

        # ═══ S6 处理链路（远程 AI 桩） ═══
        print("── S6 处理链路 ──")
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        cfg.setdefault("ai", {})["base_url"] = "http://127.0.0.1:%d/v1" % S6_AI_PORT
        cfg["ai"]["retry_times"] = 0
        cfg["ai"]["ai_timeout"] = 60
        cfg.setdefault("naming", {})["naming_mode"] = "none"
        cfg.setdefault("experimental", {})["llama_enabled"] = False
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        print("config 已预写（ai.base_url=桩 /v1，naming=none，llama_enabled=false）")

        req_log = os.path.join(OUT_DIR, "stub_ai_requests.log")
        if os.path.exists(req_log):
            os.remove(req_log)
        ai_stub = subprocess.Popen(
            [sys.executable, STUB_SRC_PY, "--mode", "ok", "--port", str(S6_AI_PORT),
             "--title", S6_TITLE, "--request-log", req_log],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW)
        t_wait = time.time()
        ai_up = False
        while time.time() - t_wait < 15:
            try:
                with urllib.request.urlopen("http://127.0.0.1:%d/health" % S6_AI_PORT, timeout=2) as r:
                    if r.status == 200:
                        ai_up = True
                        break
            except Exception:
                time.sleep(0.4)
        check("S6 AI 桩服务器就绪", ai_up and ai_stub.poll() is None,
              "health=%s pid=%s" % (ai_up, ai_stub.pid))
        if not ai_up:
            raise RuntimeError("AI 桩未就绪，S6 无法继续")

        nfo_before = set(glob.glob(os.path.join(NFO_DIR, "*.nfo")))
        add6 = api_eval(client, "add_sources", [video_s6], timeout=60)
        pend6 = [norm(e.get("path")) for e in (add6 or {}).get("pending", [])]
        check("S6 add_sources 后 pending 含测试视频", norm(video_s6) in pend6,
              "pending=%d" % len(pend6))
        client.eval_js("window.__e2e_events.length = 0; 'cleared'", timeout=10)

        r6 = api_eval(client, "process", [video_s6], timeout=30)
        check("S6 process 受理", (r6 or {}).get("ok") is True, json.dumps(r6, ensure_ascii=False)[:200])

        done6 = False
        summary6 = None
        t6 = time.time()
        while time.time() - t6 < 180:
            done6 = client.eval_js(
                "(window.__e2e_events||[]).some(function(e){return e.method==='onProcessDone'})",
                timeout=10)
            if done6:
                break
            time.sleep(2)
        check("S6 onProcessDone 事件到达", done6, "等待 %.0fs" % (time.time() - t6))

        ev6 = json.loads(client.eval_js("JSON.stringify(window.__e2e_events||[])", timeout=10))
        with open(os.path.join(OUT_DIR, "scenarios_events.json"), "w", encoding="utf-8") as f:
            json.dump(ev6, f, ensure_ascii=False, indent=2)
        methods = [e.get("method") for e in ev6]
        summaries = [e["args"][0] for e in ev6
                     if e.get("method") == "onProcessDone" and e.get("args")]
        summary6 = summaries[-1] if summaries else {}
        check("S6 summary ok_count=1 error_count=0",
              summary6.get("ok_count") == 1 and summary6.get("error_count") == 0,
              json.dumps(summary6, ensure_ascii=False)[:220])

        file_dones = [e["args"][0] for e in ev6
                      if e.get("method") == "onFileDone" and e.get("args")]
        fd_ok = [f for f in file_dones if f.get("status") == "ok"]
        renamed_path = (fd_ok[-1].get("new_path") if fd_ok else "") or ""
        expected_renamed = os.path.join(os.path.dirname(video_s6), S6_TITLE + ".mp4")
        check("S6 onFileDone status=ok 且新路径=标题.mp4",
              bool(fd_ok) and norm(renamed_path) == norm(expected_renamed),
              "new_path=%s" % (renamed_path or "(无 ok 事件)")[:220])
        check("S6 文件已改名为标题.mp4", os.path.isfile(expected_renamed),
              expected_renamed)
        check("S6 原文件名已消失", not os.path.isfile(video_s6),
              video_s6)

        time.sleep(1)
        nfo_after = set(glob.glob(os.path.join(NFO_DIR, "*.nfo")))
        nfo_new = sorted(nfo_after - nfo_before)
        check("S6 NFO 已生成（_workspace/nfo）", len(nfo_new) >= 1,
              "; ".join(os.path.basename(p) for p in nfo_new) or "无新增")
        if nfo_new:
            with open(nfo_new[-1], "r", encoding="utf-8", errors="replace") as f:
                nfo_head = f.read(400)
            check("S6 NFO 含标题", S6_TITLE in nfo_head, nfo_head[:180].replace("\n", " "))
        stub_req = 0
        if os.path.isfile(req_log):
            with open(req_log, "r", encoding="utf-8") as f:
                stub_req = sum(1 for ln in f if "POST /v1/chat/completions" in ln)
        check("S6 AI 桩收到 chat/completions 请求", stub_req >= 1, "POST 次数=%d" % stub_req)

        # S6 撤场：移除 adhoc（旧名/新名都试）
        for p in (video_s6, expected_renamed):
            try:
                api_eval(client, "remove_source", p, True, timeout=30)
            except Exception:
                pass

        return 0 if all(r["status"] == "PASS" for r in RESULTS) else 1
    finally:
        try:
            if client:
                client.close()
        except Exception:
            pass
        if occupied_sock:
            try:
                occupied_sock.close()
            except Exception:
                pass
        if proc:
            cdp.kill_tree(proc.pid)
        if ai_stub:
            try:
                ai_stub.terminate()
                ai_stub.wait(10)
            except Exception:
                pass
        cdp.cleanup_webviews()
        # 还原 config（hammy 退出可能写回，故在杀进程后还原）
        try:
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                f.write(cfg_backup)
        except Exception as e:
            print("config 还原失败:", e)
        # 清 S6 产物文件（改名后的视频 + NFO 缓存增量）
        try:
            ren = os.path.join(TMP_DIR, S6_TITLE + ".mp4")
            for p in (ren,):
                if os.path.isfile(p):
                    os.remove(p)
            for p in glob.glob(os.path.join(NFO_DIR, "*.nfo")):
                if os.path.getmtime(p) > time.time() - 7200:
                    os.remove(p)
            if os.path.isdir(NFO_DIR) and not os.listdir(NFO_DIR):
                os.rmdir(NFO_DIR)
        except Exception:
            pass
        with open(os.path.join(OUT_DIR, "scenarios_result.json"), "w", encoding="utf-8") as f:
            json.dump(RESULTS, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        check("六场景异常终止", False, repr(e))
        rc = 1
    finally:
        cdp.cleanup_webviews()
    print("SIX-SCENARIOS RESULT:", "PASS" if rc == 0 else "FAIL")
    sys.exit(rc)
