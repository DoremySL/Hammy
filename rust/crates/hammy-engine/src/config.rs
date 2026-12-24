//! 配置数据类（Python `batch_rename/config.py` 对位），由 GUI config.json 填充。

/// `naming_mode` 重命名模式（Python 字符串 `"date" | "original" | "both" | "none"`；未知值落 None）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NamingMode {
    #[default]
    Date,
    Original,
    Both,
    None,
}

impl Config {
    /// Python 对位 `naming_mode in ("date", "both")`。
    pub fn naming_uses_date(&self) -> bool {
        matches!(self.naming_mode, NamingMode::Date | NamingMode::Both)
    }

    /// Python 对位 `naming_mode in ("original", "both")`。
    pub fn naming_uses_original(&self) -> bool {
        matches!(self.naming_mode, NamingMode::Original | NamingMode::Both)
    }
}

/// 所有用户可配置参数，由 GUI config.json 填充。
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub model: String,
    pub base_url: String,
    pub api_key: String,
    pub sampling_points: i64,
    pub frames_per_point: i64,
    pub frame_max_side: i64,
    /// 0=不添加 1=添加时间标签 2=添加并用于优化缩略图（不钳制）
    pub frame_time_tags: i64,
    pub ai_workers: i64,
    pub retry_times: i64,
    pub ai_timeout: i64,
    pub enforce_json_mode: bool,
    /// prompt / system_prompt 由 GUI 注入激活预设
    pub system_prompt: String,
    pub prompt: String,
    pub naming_mode: NamingMode,
    pub prompt_language: String,
    pub rag_top_k: i64,
    pub llama_slots: i64,
    pub rag_vec_enabled: bool,
    /// 嵌入设备（安装时选定并写入：gpu / cpu；空 = 未安装）
    pub rag_vec_device: String,
    /// 余弦相似度阈值
    pub rag_vec_threshold: f64,
    /// 向量候选上限
    pub rag_vec_top_n: i64,
    /// debug 模式：日志界面放行引擎明细 + LLM 输入摘要（Python `debug_log` 对位）
    pub debug_log: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: "gpt-4o".into(),
            base_url: "http://localhost:8080/v1".into(),
            api_key: "not-needed".into(),
            sampling_points: 11,
            frames_per_point: 2,
            frame_max_side: 672,
            frame_time_tags: 0,
            ai_workers: 4,
            retry_times: 2,
            ai_timeout: 60,
            enforce_json_mode: true,
            system_prompt: String::new(),
            prompt: String::new(),
            naming_mode: NamingMode::Date,
            prompt_language: "zh".into(),
            rag_top_k: 40,
            llama_slots: 0,
            rag_vec_enabled: false,
            rag_vec_device: String::new(),
            rag_vec_threshold: 0.45,
            rag_vec_top_n: 20,
            debug_log: false,
        }
    }
}

/// Python `min(a, b)` 两参语义：第二参为 NaN 时返回 a（f64::min 相反）。
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Python `max(a, b)` 两参语义：第二参为 NaN 时 `b > a` 恒假 → 返回 a。
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

impl Config {
    /// 钳制所有数值参数到有效范围（Python `validate()` 逐项对照）。
    pub fn validate(&mut self) {
        // Python max/min 对 NaN 返回上界，f64::clamp 会传播 NaN
        self.sampling_points = self.sampling_points.max(1);
        // 错位探针每点位目标封顶 12 → per_point 有效上限 11
        self.frames_per_point = self.frames_per_point.clamp(1, 11);
        self.frame_max_side = self.frame_max_side.max(64);
        self.ai_workers = self.ai_workers.max(1);
        self.ai_timeout = self.ai_timeout.max(1);
        self.retry_times = self.retry_times.max(0);
        self.prompt_language = crate::utils::norm_language(&self.prompt_language).into();
        self.rag_top_k = self.rag_top_k.max(1);
        self.llama_slots = self.llama_slots.max(0);
        self.rag_vec_threshold = py_max(0.0, py_min(1.0, self.rag_vec_threshold));
        self.rag_vec_top_n = self.rag_vec_top_n.max(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_clamps_bounds() {
        let mut c = Config {
            frame_max_side: 10,
            sampling_points: 0,
            frames_per_point: -2,
            ai_workers: 0,
            retry_times: -5,
            rag_vec_threshold: f64::INFINITY,
            prompt_language: "EN".into(),
            ..Config::default()
        };
        c.validate();
        assert_eq!(c.frame_max_side, 64);
        assert_eq!(c.sampling_points, 1);
        assert_eq!(c.frames_per_point, 1);
        assert_eq!(c.ai_workers, 1);
        assert_eq!(c.retry_times, 0);
        assert_eq!(c.rag_vec_threshold, 1.0);
        assert_eq!(c.prompt_language, "en");

        c.frames_per_point = 20;
        c.rag_vec_threshold = f64::NEG_INFINITY;
        c.prompt_language = "xx".into();
        c.validate();
        assert_eq!(c.frames_per_point, 11);
        assert_eq!(c.rag_vec_threshold, 0.0);
        assert_eq!(c.prompt_language, "zh");
    }
}
