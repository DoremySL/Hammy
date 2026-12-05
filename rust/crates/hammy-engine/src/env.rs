//! 环境常量与日志约定（Python `batch_rename/env.py` 对位；日志走 `log` 门面）。

/// Windows 长路径前缀，突破 260 字符限制。
pub const LONG_PATH_PREFIX: &str = "\\\\?\\";

/// 视频扩展名分级（CERTAIN 直接收集，AMBIGUOUS 需魔数嗅探）；小写带点，调用方归一大小写。
pub const VIDEO_EXTS_CERTAIN: &[&str] = &[
    ".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".flv", ".webm", ".mts", ".m2ts", ".mpg",
    ".mpeg", ".vob", ".3gp", ".3g2", ".rm", ".rmvb",
];
pub const VIDEO_EXTS_AMBIGUOUS: &[&str] = &[".ts"];

/// Windows 下隐藏子进程控制台窗口（`subprocess.CREATE_NO_WINDOW` 对位）。
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

// ── 终端显示 ──
pub const SEP_CHAR: &str = "━";
pub const SEP_CHAR_SOFT: &str = "─";
pub const SEP_WIDTH: usize = 74;
pub const SEP_INDENT: &str = " ";
