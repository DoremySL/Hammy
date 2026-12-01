# -*- coding: utf-8 -*-
"""收尾清理：e2e 临时文件 + _workspace 测试残留（config.json 保留）。"""
import os
import shutil


# 仓库根目录（脚本位于 <repo>/tools/e2e/）
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.join(REPO_ROOT, "dist", "hammy-portable", "_workspace")
LLAMA_DIR = os.path.join(REPO_ROOT, "dist", "hammy-portable", "llama.cpp")

# 1. tmp 测试视频
shutil.rmtree(os.path.join(HERE, "tmp"), ignore_errors=True)
os.makedirs(os.path.join(HERE, "tmp"), exist_ok=True)

# 2. out 里的诊断残留（保留 *_result.json / scenarios_events.json / stub_ai_requests.log 作证据）
for junk in ("cap8091.txt", "_probe8080.log", "_probe8080b.log", "smoke_console.json"):
    p = os.path.join(HERE, "out", junk)
    if os.path.isfile(p):
        os.remove(p)

# 3. _workspace 测试残留（原始工作区只有 config.json）
for name in ("history.json", "manifest.json", "prompts.json"):
    p = os.path.join(WS, name)
    if os.path.isfile(p):
        os.remove(p)
        print("removed", p)
ll = os.path.join(WS, "llama")
if os.path.isdir(ll):
    shutil.rmtree(ll, ignore_errors=True)
    print("removed", ll)

# 4. stub 审计日志清空（保留 exe 与 mode 文件供复跑）
log = os.path.join(LLAMA_DIR, "stub-requests.log")
if os.path.isfile(log):
    os.remove(log)
    print("removed", log)

# 5. __pycache__
pc = os.path.join(HERE, "__pycache__")
if os.path.isdir(pc):
    shutil.rmtree(pc, ignore_errors=True)
print("cleanup done")
