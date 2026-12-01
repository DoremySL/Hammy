# Hammy Rust 重构 e2e 测试报告

- 日期：2026-11-01 深夜（单轮验收 + 多轮诊断）
- 被测产物：`<仓库>/dist/hammy-portable/hammy.exe`（release + custom-protocol，前端内嵌）
- 驱动方式：CDP（`WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=--remote-debugging-port`）+ WebSocket `Runtime.evaluate`，全部经前端真实桥（`window.pywebview.api`）调用 API
- 结论总览：**冒烟 11/13 PASS，六场景 17/21 PASS；发现 2 个 P0 级真实 bug**（前端桥 thenable 死锁、launch_llama 同步读 stdout），两个 P0 均附最小复现与修复建议

---

## 一、场景结果台账

### 1. UI 冒烟（smoke_ui.py，13 项断言）

| # | 断言 | 结果 | 关键值 / 证据 |
|---|------|------|---------------|
| 1 | pywebviewready 桥就绪（api Proxy 注入且 scan 可调） | PASS | 连接后 0.5s |
| 2 | 前端 `<main>` 根节点有内容 | PASS | 120 个元素 |
| 3 | `window.__ui` 事件对象存在（appendLog 可调） | PASS | — |
| 4 | **bootstrap 完成（#app-loading 隐藏）** | **FAIL** | 页面 8s+ 仍停在「正在加载…」→ bug #1 |
| 5 | **启动窗口期无 console error** | **FAIL** | `Uncaught (in promise) \| reason='未实现的 API 方法: then'` → bug #1 |
| 6 | check_startup ok=true | PASS | `{ok:true, missing:[], python:true, ffmpeg:true, ffprobe:true}` |
| 7 | check_startup ffmpeg=true | PASS | winget ffmpeg-9.0.2-full_build |
| 8 | get_config 有 ai 段 | PASS | base_url=http://localhost:8080/v1 |
| 9 | get_experimental_status 五段齐全 | PASS | uv/llama/tagger/whisper/ragvec 全为对象，另有 cfg |
| 10 | scan 返回 pending/processed/failed 数组 | PASS | 0/0/0 |
| 11 | list_presets 非空 | PASS | 1 个预设 |
| 12 | 真实 ffmpeg 生成 3s 测试视频 → add_sources → pending≥1 | PASS | pending=1，视频 41.8KB |
| 13 | 撤销 adhoc 后 pending 归零 | PASS | pending=0 |

说明：任务书写的「#app 根节点」实际不存在——index.html 的根容器是 `<main>`（63 行），断言按 `<main>` 执行。

### 2. 桩 llama 六场景（six_scenarios.py，21 项断言）

桩：`tools/e2e/stub_llama_exe`（零依赖 Rust，编译为 `llama-server.exe` 放入 `dist/hammy-portable/llama.cpp/`，行为由同目录 `stub-mode.txt` 切换 ok/exit/hang/flap；假模型 `models/e2e-stub-model.gguf`）。

| 场景 | 断言 | 结果 | 关键值 / 证据 |
|------|------|------|---------------|
| S1 正常启停 | launch_llama 返回 | **FAIL** | 45s 未返回（launch 线程卡在读子进程 stdout）→ bug #2 |
| | get_status running=true | **FAIL** | 恒卡 `running=true starting=true`（健康检查未执行）→ bug #2 |
| | 强制 stop 后 running=false | PASS | stop_llama `{ok:true}`（能救活卡死的 launch） |
| S2 秒退 | launch ok=false 且 error 含「退出」 | PASS | `{"ok":false,"error":"llama-server 进程已退出，最后输出：stub llama-server (exit)；stub llama-server: exit mode, aborting immediately"}` |
| | running=false | PASS | — |
| S3 启动中手动停止 | 挂起中 starting=true | PASS | 5s 时 `starting=True running=True` |
| | 手动 stop ok=true | PASS | `{ok:true}` |
| | launch 返回 cancelled | PASS | **逐字命中** `{"ok": false, "cancelled": true, "error": "启动已手动停止"}` |
| | running=false | PASS | — |
| S4 端口冲突 | 端口占用错误 | PASS | `{"ok": false, "error": "端口 8099 已被占用，请更换端口或停止占用它的进程"}` |
| | 未拉起进程 | PASS | running=false |
| S5 健康超时回收 | 100s 内自动回收 | **FAIL** | 100s 后仍 `running=true starting=true launch_failed=None` → bug #2（wait_for_health 不可达，90s 超时永不生效） |
| | launch_failed 含 90s 文案 | **FAIL** | None |
| | 强制收尾后 running=false | PASS | — |
| S6 处理链路 | AI 桩（Python http.server :8123）就绪 | PASS | /health 200 |
| | add_sources 后 pending 含测试视频 | PASS | pending=1 |
| | process 受理 | PASS | `{ok:true}` |
| | onProcessDone 事件到达（经 `__TAURI__.event.listen('ui')` 记录器） | PASS | 2s |
| | summary ok_count=1 error_count=0 | PASS | `{ok:true, ok_count:1, error_count:0, total:1, processed:1}` |
| | onFileDone status=ok 且 new_path=标题.mp4 | PASS | `new_path=...\tmp\E2E测试标题六.mp4` |
| | 文件改名 + 原名消失 | PASS | 真实 ffmpeg 抽帧 → 桩 AI 返回 → 改名成功 |
| | NFO 生成且含标题 | PASS | `_workspace/nfo/9accb8393ad409fc.nfo`，`<title>E2E测试标题六</title>` |
| | AI 桩收到 chat/completions | PASS | POST ×1（OpenAI 兼容请求体含 base64 帧） |

---

## 二、发现的 bug 清单（按严重度；只报告，未改任何源码）

### BUG #1（P0）前端桥 Proxy 把 `pywebview.api` 变成无限 thenable → UI 启动即死锁

- **位置**：`ui/js/bridge.js:19-31`（makeApi 的 Proxy get trap）与 `ui/js/core.js:356-361`（`Promise.resolve(_pywebviewApi)`）联动触发；错误文案出自 `crates/hammy-app/src/lib.rs:789`（`未实现的 API 方法: {other}`）。
- **现象**（不依赖 CDP，普通双击启动即复现）：
  1. 启动后 UI 永远停在「正在加载…」（`#app-loading` 不消失），grid 不加载数据；
  2. console 出现 `Uncaught (in promise)`，rejection reason 为字符串 `'未实现的 API 方法: then'`；
  3. 页面自身的 `apiCall('get_config')` 永不 resolve（CDP awaitPromise 25s 超时实测）。
- **机理**：Proxy 的 get trap 对任意字符串属性（包括 `then`）都返回函数 → `window.pywebview.api` 成为一个「恒 thenable」。`core.js pywebviewReady()` 里 `return Promise.resolve(_pywebviewApi)` / `res(_pywebviewApi)` 触发 thenable 收养协议 → 引擎调用 `api.then(resolve, reject)` → 被桥转成 `invoke('api_call', {method:'then', ...})` → Rust 返回 Err → invoke Promise 拒绝（无人接住 → Uncaught）；而 resolve/reject 回调永远不被调用 → 外层 Promise 永远 pending → bootstrap 第一句 `apiCall('get_config')` 就挂死。
- **影响**：整个前端启动流程（get_config → 检测服务 → scan → hideAppLoading）全部不可用；凡走 `apiCall` 的 UI 功能全灭。e2e 冒烟的「bootstrap 完成」「console 无 error」两项 FAIL 即此。
- **复现**：`python tools/e2e/smoke_ui.py`（断言 4/5），或直接启动 hammy.exe 观察 8s+ 仍显示「正在加载…」。
- **修复建议**（任选其一，最小改动在 bridge.js）：Proxy get trap 对 `then`/`catch`/`finally`/`toJSON`/`Symbol.*` 等语言内部名返回 `undefined`；例如：
  ```js
  get(_t, method) {
    if (typeof method !== 'string') return undefined;   // 现有
    if (method === 'then' || method === 'catch' || method === 'finally'
        || method === 'toJSON' || method === 'inspect') return undefined;
    return function (...args) { return invoke('api_call', {method, args}); };
  }
  ```
- **验证方式**：修复后 `python tools/e2e/smoke_ui.py` 断言 4/5 应转 PASS。

### BUG #2（P0）launch_llama 同步读取子进程 stdout → 健康检查与 90s 超时回收永不可达

- **位置**：`crates/hammy-app/src/services/llama_cpp.rs`
  - `reader_thread`（:1533-1579）——函数体是纯同步读循环，**没有 `std::thread::spawn`**；
  - 调用处 `launch()`（:1849-1857 stdout、:1858-1866 stderr）——**也是直接调用，未包线程**。注释写明意图是「stdout/stderr 各一个读取线程」。
- **现象**（e2e 六场景 S1/S5 实测）：
  1. `launch_llama` 拉起 llama-server 后永久阻塞在第一个 `reader_thread(stdout)` 的 `read_line`（CPU 0%，线程阻塞态）；
  2. `wait_for_health`（:1869）永远执行不到 → `/health` 轮询、`running/starting` 状态翻转、「90 秒内未就绪自动回收」全部失效 → **S1（正常启停）与 S5（超时回收）不可用**；
  3. 唯一能解阻塞的方式是让子进程退出：S2（秒退，EOF 后 launch 正常返回错误）与 S3（手动 stop 杀进程 → 返回 `{"ok":false,"cancelled":true,"error":"启动已手动停止"}`）因此侥幸可用。
- **定位过程**（排查链完整保留在 `tools/e2e/_diag/`）：健康检查零连接（桩连接审计 `stub-requests.log` 只有外部进程）→ hammy 对**别的进程**的监听连接正常（`check_connection` 0.3s 连上 Python 桩；连到 Python 持有的 8091 也成功）→ CPU 采样排除自旋 → 杀子进程后 0.07s 内打出「进程在启动过程中异常退出」（EOF 解锁）→ 锁定「launch 线程正阻塞在子进程 stdout 的 read_line」→ 复查源码发现 `reader_thread` 无 spawn。
- **影响**：本地推理（llama.cpp 集成）正常启动路径完全不可用；用户界面上「正在启动」永不结束，也不会自动回收。
- **复现**：`python tools/e2e/six_scenarios.py`（S1/S5 两处 FAIL，关键值见台账）；桩的连接审计 `dist/hammy-portable/llama.cpp/stub-requests.log` 在卡死期间无任何 hammy 来源的 /health 请求。
- **修复建议**：两处调用改为
  ```rust
  std::thread::Builder::new().name("llama-stdout-reader".into())
      .spawn(move || reader_thread(Arc::clone(&proc), r, Arc::clone(&server_log), Some(Arc::clone(&out_tail))))
      .map_err(|e| format!("启动读取线程失败: {e}"))?;
  ```
  （stderr 同理；注意 `out_tail` 等捕获的 Arc 拆分。）修复后 `six_scenarios.py` 的 S1/S5 应转 PASS（`run_all.py --only six` 可单独回归）。

### 其他观察（非缺陷，备忘）

- `index.html` 无 `#app` 元素，根容器为 `<main>`（63 行）——e2e 断言按 `<main>` 执行。
- `dist/hammy-portable/llama.cpp/` 原为空目录（未安装 llama.cpp），e2e 注入了桩 exe（见下「运行方式」），如需完全还原可删除 `llama-server.exe`、`stub-mode.txt` 与 `models/e2e-stub-model.gguf`。

---

## 三、运行方式（后人如何重跑）

```bat
:: 0. 依赖（一次性）：pip install websocket-client（本机已装 1.9.2；走代理：
::    python -m pip install websocket-client --proxy <HTTP_PROXY>）

:: 1. 全量（冒烟 + 六场景，约 3.5 分钟）：
cd tools/e2e
python run_all.py

:: 只跑其一：
python run_all.py --only smoke
python run_all.py --only six

:: 指定 exe / CDP 端口（默认 9400，避开 launch_cdp.py 的 9333）：
python run_all.py --exe dist/hammy-portable/hammy.exe --port 9400
```

- 桩 exe 首次缺失时 `run_all.py` 会自动 `cargo build --release`（cargo 路径已内置）；也可手动：
  `cd tools/e2e/stub_llama_exe && cargo build --release`
- 单脚本均可独立运行：`python smoke_ui.py` / `python six_scenarios.py`。
- 产物：
  - `tools/e2e/out/smoke_result.json`、`out/scenarios_result.json`（断言台账）
  - `out/scenarios_events.json`（S6 的 UI 事件流：appendLog/setProgress/onFileDone/onProcessDone 原始记录）
  - `out/stub_ai_requests.log`（S6 AI 桩收到的请求）
- 运行器自动收尾：`taskkill /T /F` 杀 hammy 树 + 兜底清扫「命令行含 hammy 的 msedgewebview2/hammy.exe」（不碰系统 SearchHost 等），并结束 Python 桩与 llama-server 桩。
- 注入产物（保留以便复跑，可手工删除还原）：`dist/hammy-portable/llama.cpp/{llama-server.exe, stub-mode.txt}`、`dist/hammy-portable/models/e2e-stub-model.gguf`；`_workspace/config.json` 每轮自动备份/还原，测试残留（history/manifest/prompts/llama 缓存）由 `tools/e2e/_cleanup_ws.py` 清理（已执行，`_workspace` 已还原为仅 config.json）。

---

## 四、收尾确认

- [x] hammy.exe / msedgewebview2（仅命令行含 hammy 的）已全部结束（tasklist 复查无残留；系统 SearchHost 的 webview 未受影响）
- [x] llama-server 桩、Python AI 桩已结束
- [x] 临时测试视频（tools/e2e/tmp）已删除；`_workspace` 还原为仅 config.json（ai.base_url/naming_mode/experimental 均为原值）
- [x] 未改动 `crates/`、`ui/`、根 Cargo.toml 的任何文件；新增文件全部位于 `tools/e2e/`（脚本 + 桩工程 + 诊断存档 `_diag/`）
- [x] 结果 JSON 与本报告留存于 `tools/e2e/`（`out/`、`e2e_report.md`）
