//! 环境常量（纯 Windows）。

/// Windows 长路径前缀，突破 260 字符限制。
pub const LONG_PATH_PREFIX: &str = "\\\\?\\";

/// 视频扩展名分级（CERTAIN 直接收集，AMBIGUOUS 需魔数嗅探）；小写带点。
pub const VIDEO_EXTS_CERTAIN: &[&str] = &[
    ".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".flv", ".webm", ".mts", ".m2ts", ".mpg",
    ".mpeg", ".vob", ".3gp", ".3g2", ".rm", ".rmvb",
];
pub const VIDEO_EXTS_AMBIGUOUS: &[&str] = &[".ts"];

/// 弱索引封装格式（无容器关键帧索引，需格式转换）。
pub const WEAK_CONTAINER_EXTS: &[&str] = &[".ts", ".mts", ".m2ts", ".mpg", ".mpeg", ".vob", ".flv"];

/// 排除子目录名。
pub const FAILED_DIR: &str = "_failed";
pub const DUPLICATES_DIR: &str = "_duplicates";
pub const SKIP_DIRS: &[&str] = &[FAILED_DIR, DUPLICATES_DIR];

/// Windows 隐藏子进程控制台窗口。
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
