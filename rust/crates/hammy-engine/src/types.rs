//! 管线共享数据类型（Python `batch_rename/types.py` 对位）。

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
    pub ok: usize,
    pub skipped: usize,
    pub error: usize,
    /// 停止/熔断时已入队但未处理的视频数
    pub cancelled: usize,
    pub elapsed: f64,
    /// 实际参与处理的视频数
    pub processed_count: usize,
}
