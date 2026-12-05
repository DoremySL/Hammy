//! 管线共享数据类型（Python `batch_rename/types.py` 对位）。

/// 单条重命名结果状态（Python 字符串 `"ok" | "skipped" | "error"`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordStatus {
    Ok,
    Skipped,
    Error,
}

/// 单条重命名结果记录（Python `RenameRecord(NamedTuple)` 对位）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenameRecord {
    pub status: RecordStatus,
    pub old_name: String,
    pub new_name: String,
    pub message: String,
}

/// 单帧抽帧结果：时间戳（秒）+ JPEG base64；point_index 为采样点位（0 起），-1 表示回退。
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub ts: f64,
    pub b64: String,
    pub point_index: i64,
}

/// 批处理结果统计，由管线填充后传给报告函数。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SummaryStats {
    pub results: Vec<RenameRecord>,
    pub ok: usize,
    pub skipped: usize,
    pub error: usize,
    /// 停止/熔断时已入队但未处理的视频数
    pub cancelled: usize,
    pub elapsed: f64,
    /// 实际参与处理的视频数
    pub processed_count: usize,
}
