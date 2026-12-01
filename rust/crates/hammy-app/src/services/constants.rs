//! constants — GUI 层数值常量（Python `gui_app/constants.py` 对位）。

pub const THUMB_MAX_SIDE: u32 = 320;
pub const THUMB_TIMEOUT: f64 = 15.0;
pub const THUMB_LRU_MAX: usize = 500;
pub const PROBE_TIMEOUT: f64 = 30.0;
pub const PROBE_POOL_WORKERS: usize = 8;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_python() {
        assert_eq!(THUMB_MAX_SIDE, 320);
        assert_eq!(THUMB_TIMEOUT, 15.0);
        assert_eq!(THUMB_LRU_MAX, 500);
        assert_eq!(PROBE_TIMEOUT, 30.0);
        assert_eq!(PROBE_POOL_WORKERS, 8);
    }
}
