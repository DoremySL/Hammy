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
    pub max_tokens: i64,
    pub temperature: f64,
    pub top_p: f64,
    pub enforce_json_mode: bool,
    pub nfo_target_dir: Option<String>,
    /// prompt / system_prompt 由 GUI 注入激活预设
    pub system_prompt: String,
    pub prompt: String,
    pub naming_mode: NamingMode,
    pub rag_top_k: i64,
    pub llama_slots: i64,
    pub rag_vec_enabled: bool,
    /// 嵌入设备（安装时选定并写入：gpu / cpu；空 = 未安装）
    pub rag_vec_device: String,
    /// 余弦相似度阈值
    pub rag_vec_threshold: f64,
    /// 向量候选上限
    pub rag_vec_top_n: i64,
    /// debug 模式：日志界面放行引擎明细 + LLM 输入摘要（Python 0.3.1 `debug_log`）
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
            frame_time_tags: 2,
            ai_workers: 4,
            retry_times: 2,
            ai_timeout: 60,
            max_tokens: 500,
            temperature: 0.6,
            top_p: 0.8,
            enforce_json_mode: true,
            nfo_target_dir: None,
            system_prompt: String::new(),
            prompt: String::new(),
            naming_mode: NamingMode::Date,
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
        self.temperature = py_max(0.0, py_min(2.0, self.temperature));
        self.top_p = py_max(0.0, py_min(1.0, self.top_p));
        self.max_tokens = self.max_tokens.max(1);
        self.sampling_points = self.sampling_points.max(1);
        // 错位探针每点位目标封顶 12 → per_point 有效上限 11
        self.frames_per_point = self.frames_per_point.clamp(1, 11);
        self.frame_max_side = self.frame_max_side.max(64);
        self.ai_workers = self.ai_workers.max(1);
        self.ai_timeout = self.ai_timeout.max(1);
        self.retry_times = self.retry_times.max(0);
        self.rag_top_k = self.rag_top_k.max(1);
        self.llama_slots = self.llama_slots.max(0);
        self.rag_vec_threshold = py_max(0.0, py_min(1.0, self.rag_vec_threshold));
        self.rag_vec_top_n = self.rag_vec_top_n.max(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Python 测试直译：tests/test_config.py::TestConfigValidate
    mod validate_clamp {
        use super::*;

        fn validated(mut c: Config) -> Config {
            c.validate();
            c
        }

        #[test]
        fn temperature_clamp_high() {
            assert_eq!(
                validated(Config {
                    temperature: 5.0,
                    ..Config::default()
                })
                .temperature,
                2.0
            );
        }

        #[test]
        fn temperature_clamp_low() {
            assert_eq!(
                validated(Config {
                    temperature: -1.0,
                    ..Config::default()
                })
                .temperature,
                0.0
            );
        }

        #[test]
        fn top_p_clamp() {
            assert_eq!(
                validated(Config {
                    top_p: 2.0,
                    ..Config::default()
                })
                .top_p,
                1.0
            );
        }

        #[test]
        fn max_tokens_min() {
            assert_eq!(
                validated(Config {
                    max_tokens: 0,
                    ..Config::default()
                })
                .max_tokens,
                1
            );
        }

        #[test]
        fn frame_max_side_min() {
            assert_eq!(
                validated(Config {
                    frame_max_side: 10,
                    ..Config::default()
                })
                .frame_max_side,
                64
            );
        }

        #[test]
        fn sampling_points_min() {
            assert_eq!(
                validated(Config {
                    sampling_points: 0,
                    ..Config::default()
                })
                .sampling_points,
                1
            );
        }

        #[test]
        fn frames_per_point_min() {
            assert_eq!(
                validated(Config {
                    frames_per_point: -2,
                    ..Config::default()
                })
                .frames_per_point,
                1
            );
        }

        #[test]
        fn frames_per_point_max() {
            assert_eq!(
                validated(Config {
                    frames_per_point: 20,
                    ..Config::default()
                })
                .frames_per_point,
                11
            );
        }

        #[test]
        fn ai_workers_min() {
            assert_eq!(
                validated(Config {
                    ai_workers: 0,
                    ..Config::default()
                })
                .ai_workers,
                1
            );
        }

        #[test]
        fn retry_times_min() {
            assert_eq!(
                validated(Config {
                    retry_times: -5,
                    ..Config::default()
                })
                .retry_times,
                0
            );
        }

        /// Python 语义锁定：max(0.0, min(2.0, nan)) == 2.0（NaN 不传播）。
        #[test]
        fn nan_clamps_to_upper_bound() {
            let mut c = Config {
                temperature: f64::NAN,
                top_p: f64::NAN,
                rag_vec_threshold: f64::NAN,
                ..Config::default()
            };
            c.validate();
            assert_eq!(c.temperature, 2.0);
            assert_eq!(c.top_p, 1.0);
            assert_eq!(c.rag_vec_threshold, 1.0);
        }

        /// ±inf 与 Python max/min 组合一致：inf → 上界、-inf → 下界。
        #[test]
        fn inf_clamps() {
            let mut c = Config {
                temperature: f64::INFINITY,
                top_p: f64::NEG_INFINITY,
                rag_vec_threshold: f64::INFINITY,
                ..Config::default()
            };
            c.validate();
            assert_eq!(c.temperature, 2.0);
            assert_eq!(c.top_p, 0.0);
            assert_eq!(c.rag_vec_threshold, 1.0);
        }
    }

    /// 默认值全表锁定（Python dataclass 默认逐项对照）。
    #[test]
    fn defaults_match_python() {
        let c = Config::default();
        assert_eq!(c.model, "gpt-4o");
        assert_eq!(c.base_url, "http://localhost:8080/v1");
        assert_eq!(c.api_key, "not-needed");
        assert_eq!(c.sampling_points, 11);
        assert_eq!(c.frames_per_point, 2);
        assert_eq!(c.frame_max_side, 672);
        assert_eq!(c.frame_time_tags, 2);
        assert_eq!(c.ai_workers, 4);
        assert_eq!(c.retry_times, 2);
        assert_eq!(c.ai_timeout, 60);
        assert_eq!(c.max_tokens, 500);
        assert_eq!(c.temperature, 0.6);
        assert_eq!(c.top_p, 0.8);
        assert!(c.enforce_json_mode);
        assert_eq!(c.nfo_target_dir, None);
        assert_eq!(c.system_prompt, "");
        assert_eq!(c.prompt, "");
        assert_eq!(c.naming_mode, NamingMode::Date);
        assert_eq!(c.rag_top_k, 40);
        assert_eq!(c.llama_slots, 0);
        assert!(!c.rag_vec_enabled);
        assert_eq!(c.rag_vec_device, "");
        assert_eq!(c.rag_vec_threshold, 0.45);
        assert_eq!(c.rag_vec_top_n, 20);
    }
}
