# Hammy

Hammy 是本仓鼠党自用的整理入库杂乱网络视频的小工具(不是视频管理器哦)，可从视频中抽取关键帧，喂给支持视觉的 AI 模型（本地或云端都行），自动生成标题、剧情描述与标签并重命名，顺带可选生成 Kodi/Jellyfin/Emby 可用的 `.nfo` 和 AI 挑选的封面缩略图。

仓库根目录是 **Python 版**，`rust/` 里是功能一致的 **Rust 重构版**，两边可共用同一套 `ui/`与配置文件。

---

## 功能特性

- **AI 分析**：按点位抽关键帧→ 丢给 Vision 模型 → 返回结构化 `{"plot", "tags", "title"}` JSON。
- **自动重命名 & 封面**：根据模型返回内容自动重命名，顺便让 AI 从截图里挑最合适的一张做封面，可导出到视频文件夹解决 Jellyfin 固定抽 10% 位置截到黑屏的尴尬。
- **NFO 生成**：输出兼容 Kodi / Emby / Jellyfin 的 `movie` XML（含标题、简介、标签、时长、分辨率、编码、音轨等）。

- **视频去重**：快速排除完全相同的副本，也支持按时长预筛 + 分阶段指纹比对找出相似版本。

- **格式修复**：给缺后缀的视频补全后缀，把抽帧与播放兼容性差的 `.ts` 等流媒体容器重封装为 `.mp4`。
- **本地推理集成**：内置 `llama.cpp` 安装管理、参数配置与模型下载，开启集成后自动接管 AI 地址。
- **可选 transcribe.cpp**：转写语音注入提示词辅助 AI 理解，也支持调用 AI 翻译并导出中文字幕。
- **可选 Hammy-tagger**：识别角色、作品/IP 与 General 标签，辅助检索、分类、重命名，可跳过LLM自动重命名部分只使用tagger模型输出的标签导出NFO

---

## 快速开始

#### 方式一: 下载分发的Rust版直接启动

- 双击 `hammy.exe`启动界面。
- 点左上连接胶囊或左下设置按钮进配置页，填好 API（或在扩展功能里装好 `llama.cpp` 并下载模型）。
- 主界面加视频 → 点右下角按钮开始 AI 重命名；选中视频卡片右键还有更多操作（按住 `Ctrl`可以多选）。

#### 方式二:下载源码使用python版或是丢给AI Agent

- 通过`GUI Launcher.bat`启动python版UI
- 可以让 AI 自动装依赖；
- 可以让 AI 定时或盯着文件夹变化自动跑；
- ~~AI 跑不起来它会自己改 bug；~~

> 无论哪个版本，都需要 `ffmpeg` / `ffprobe`（建议 **8.1.1+**，部分旧版快速抽帧不生效），放到程序同级 `ffmpeg\` 目录或丢进系统 `PATH` 即可。

---

## 环境与构建

### Python 版

- **系统需求**：Windows（改改也许能在别的平台跑），还需要 **Python 3.11+**和系统自带的 WebView2 / .NET 4.8。

- 安装 Python 依赖：
  
  ```bash
  pip install openai pywebview pystray
  ```

### Rust 版（`rust/`）

- **工具链**：Rust 1.9x（MSVC）+ WebView2（Win11 自带，不用装 Node）。在 `rust/` 下构建打包：
  
  ```bat
  cargo build --release
  python tools\package_portable.py     :: 产出 rust\dist\hammy-portable-<ver>.zip
  ```

---

## 仓库结构

```
batch_rename/    Python 版核心引擎       gui_app/   Python 版 GUI 与扩展管理
ui/              两版共用的前端界面       tests/     Python 版测试
rust/            Rust 版工作区
```

---

## 点位抽帧机制

抽帧按设置页的「采样点位 × 每点帧数」走：

- 沿时间轴均匀撒 N 个点位，每个点位划一个互斥分区（半径 5~60 秒自适应，不超过点位间距的一半）；
- 每个分区最多取 M 个关键帧（每点帧数为 1 时直接取离点位最近的一帧），没关键帧的点位跳过；
- 和 Tagger 共用预处理：剔除黑帧 / 纯色帧、裁掉四边黑边、同点位近似帧去重。

想主要靠语音转写生成描述的话，可以把采样改成 `5×1` 省点上下文，再去扩展功能页的语音转写设置里调大「提示词截断」（默认 2000 字符），塞进更完整的台词。

---

## Hammy-tagger 与词条检索

Hammy-tagger 训练集用了大量 Danbooru 素材，可能吐出 NSFW 内容。应用只会展示和采用词条库里 `Hammy-tagger` 与 `Hammy-tagger-G` 两个分组中已有的词条，另外的约 3000 个隐藏标签需要的话可以自己往这两个组里加，或者让 AI 配合网上的 D 站标签库生成带翻译描述的 JSON 导入。

Hammy-tagger组优先级更高，可自动注入提示词与和llm生成标签一起导出到.NFO

---

## 推荐模型

- **Gemma4 系列**（12B / 26B / 31B）：默认 640 长边单图只要 140 token，文笔流畅，对整段视频的理解较强；
- **Qwen3.X 系列**：4B 就能老实按格式输出，单图物体和角色识别比 Gemma4 强不少，就是描述偏生硬，需要改改提示词；
- **WeMM-Video**：腾讯出品，基于 Qwen3.6 系列，世界知识稍弱但视频识别比原版 Qwen3.6 强，且意外地没什么甲；
- **Glimmer 30B**：小模型中识图能力最强，但中文不太行，不配合tagger使用会大量输出音译，而且在 `llama.cpp` 里关不掉思考,Glimmer 1.5效果好了很多,但中文语料缺少这点没变。

---

## 致谢 & License

Hammy 源码**不包含**下列项目源码，仅在需要时引导或自动装到隔离目录调用：

- **ffmpeg**（抽帧 / 探针 / 缩略图）：https://ffmpeg.org/
- **llama.cpp**（本地视觉模型推理）：https://github.com/ggml-org/llama.cpp
- **transcribe.cpp**（本地语音转写）：https://github.com/handy-computer/transcribe.cpp

MIT License
