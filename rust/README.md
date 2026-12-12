# Hammy（Rust 版）

## 构建

工具链：Rust 1.9x（MSVC）+ Node 无需 + WebView2 Runtime（Win11 自带）。

```bat
cargo build --release
python tools\package_portable.py     :: 产出 dist\hammy-portable-<ver>.zip
```

## 运行

1. 把 `ffmpeg.exe` / `ffprobe.exe` 放到 exe 同级的 `ffmpeg\` 目录，或安装到
   PATH（winget 装 Gyan.FFmpeg 亦可，会自动探测）。建议 8.1.1 或以上：
   部分旧版本有 bug 会导致快速抽帧不生效
2. 双击 `hammy.exe`（`ui\` 文件夹须与 exe 同级）。全部运行期数据写在
   exe 同级：`_workspace\`（配置/缩略图/NFO/history/临时文件/WebView2
   缓存）、`models\`（llama.cpp 模型）与各扩展目录——系统盘零写入
   （仅当把应用本身放在 C 盘时才占用 C 盘）；llama.cpp 与 .gguf 模型
   均为需要时才下载。支持中文路径（应用目录/工作区/视频文件均可）
3. 设置页填 AI 服务（本地 llama-server 或任意 OpenAI 兼容端点）即可开始

### 扩展模块的 Python 解释器

- 默认优先使用系统 Python（便携 `python\` → PATH 的 python/python3）；
  找不到、或找到但实际无法运行时（商店占位符/损坏安装），自动改用 uv
  托管的 Python 3.12，下载到 exe 同级的 `python\`。
- `_workspace\config.json` 顶层 `"force_managed_python": true`（默认
  `false`）：忽略系统 Python，扩展模块一律使用 uv 托管的 3.12；重启应用
  后生效。

## 仓库结构

```
crates/hammy-engine    引擎：naming/ai/similarity/dedup/pipeline/preprocess/phash/term_recall/...
crates/hammy-infra     基础设施：ffmpeg 下载器/gguf/gpu/uv
crates/hammy-app       应用层：命令分发/事件桥/扩展编排/辅助 worker
src-tauri              Tauri 壳：窗口/托盘/单实例/命令注册
../ui/                 前端（与 Python 版共用；Rust 入口 index_tauri.html + js/bridge.js 也在其中）
tools/                 golden 采集/打包/e2e 辅助脚本
```

## 正则方言

手动重命名使用 fancy-regex，与 Python `re` 存在方言差异：

- 不支持 Python 的 `\Z`、`\N{...}` 与三位八进制转义（如 `\123`），显式报「正则表达式错误」。
- 额外支持 Python 拒绝的 `\p{...}` 与 `(?<name>...)` 命名组。

## 测试

```bat
cargo test --workspace                 :: 885 单测
cargo test -p hammy-engine -- --ignored :: golden 对拍 + 真 ffmpeg 集成
```

golden 基准用 Python 版引擎采集（`HAMMY_PY_SRC` 指向仓库根，缺省取上级目录）：

```bat
python tools\collect_golden.py
```

采集产出两文件：`golden.json`（本机视频元数据，不入库，缺失时对拍自动跳过）
与 `tree.json`（合成数据，随库分发）。对拍的测试视频根目录默认取仓库同级
`测试视频\`，可用环境变量 `HAMMY_TEST_VIDEOS` 覆盖。

## License

MIT（与上游一致）。
