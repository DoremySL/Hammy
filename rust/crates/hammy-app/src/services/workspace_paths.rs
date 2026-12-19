//! workspace_paths — 工作区路径与稳定 ID（Python `gui_app/workspace_paths.py` 对位）。

use std::path::PathBuf;
use std::sync::{OnceLock, RwLock};

use hammy_engine::utils::normcase_normpath;
use md5::Digest;

/// workspace 根目录 override（Python 测试 patch 常量的对位 seam）。
static WORKSPACE_ROOT_OVERRIDE: RwLock<Option<PathBuf>> = RwLock::new(None);

static DEFAULT_WORKSPACE_ROOT: OnceLock<PathBuf> = OnceLock::new();

/// workspace 根目录 override 为 None 时的默认值：`current_exe()` 父目录 + `_workspace`。
fn default_workspace_root() -> PathBuf {
    DEFAULT_WORKSPACE_ROOT
        .get_or_init(|| {
            std::env::current_exe()
                .ok()
                .and_then(|exe| exe.parent().map(|d| d.to_path_buf()))
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
                .join("_workspace")
        })
        .clone()
}

/// Python 对位模块常量 `WORKSPACE_DIR`（尊重 override，默认值缓存）。
pub fn workspace_root() -> PathBuf {
    let guard = WORKSPACE_ROOT_OVERRIDE
        .read()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(p) = guard.as_ref() {
        return p.clone();
    }
    drop(guard);
    default_workspace_root()
}

/// 【测试辅助】重定向 workspace 根目录（切换后须 reset_for_tests）。
#[doc(hidden)]
pub fn set_workspace_root_for_tests(root: PathBuf) {
    let mut guard = WORKSPACE_ROOT_OVERRIDE
        .write()
        .unwrap_or_else(|e| e.into_inner());
    *guard = Some(root);
}

// ═══ 路径常量 → 函数（Python 常量名 snake_case 直译）═══════════════

/// Python 对位 `THUMB_DIR`。
pub fn thumb_dir() -> PathBuf {
    workspace_root().join("thumbnails")
}

/// Python 对位 `NFO_DIR`。
pub fn nfo_dir() -> PathBuf {
    workspace_root().join("nfo")
}

/// Python 对位 `MANIFEST_FILE`。
pub fn manifest_file() -> PathBuf {
    workspace_root().join("manifest.json")
}

/// Python 对位 `HISTORY_FILE`。
pub fn history_file() -> PathBuf {
    workspace_root().join("history.json")
}

/// Python 对位 `PROMPTS_FILE`。
pub fn prompts_file() -> PathBuf {
    workspace_root().join("prompts.json")
}

/// Python 对位 `CONFIG_FILE`。
pub fn config_file() -> PathBuf {
    workspace_root().join("config.json")
}

/// Python 对位 `PROBE_CACHE_FILE`。
pub fn probe_cache_file() -> PathBuf {
    workspace_root().join("probe_cache.json")
}

/// 关键帧探针缓存（meta + key_ts）。
pub fn probe_kf_cache_file() -> PathBuf {
    workspace_root().join("probe_kf_cache.json")
}

/// Python 对位 `SIMILAR_CACHE_FILE`。
pub fn similar_cache_file() -> PathBuf {
    workspace_root().join("similar_cache.json")
}

// ── 扩展模块数据目录（可插拔：卸载模块时整目录删除，config.json 不持有模块键）──

/// Python 对位 `LLAMA_CONFIG_FILE`（llama.cpp：全局运行参数与开关）。
pub fn llama_config_file() -> PathBuf {
    workspace_root().join("llama").join("config.json")
}

/// Python 对位 `LLAMA_MODEL_CONFIGS_FILE`（每模型一套运行参数）。
pub fn llama_model_configs_file() -> PathBuf {
    workspace_root().join("llama").join("model_configs.json")
}

/// Python 对位 `LLAMA_SCAN_CACHE_FILE`（模型扫描缓存）。
pub fn llama_scan_cache_file() -> PathBuf {
    workspace_root().join("llama").join("scan_cache.json")
}

/// Python 对位 `TAGGER_CONFIG_FILE`（Hammy-tagger 配置）。
pub fn tagger_config_file() -> PathBuf {
    workspace_root().join("tagger").join("config.json")
}

/// Python 对位 `TAGGER_TAGS_FILE`（标签结果）。
pub fn tagger_tags_file() -> PathBuf {
    workspace_root().join("tagger").join("tags.json")
}

/// Python 对位 `TRANSCRIBE_CONFIG_FILE`（语音转录模块配置）。
pub fn transcribe_config_file() -> PathBuf {
    workspace_root().join("transcribe").join("config.json")
}

/// Python 对位 `TRANSCRIBE_TRANSCRIPTS_FILE`（轻量转录索引）。
pub fn transcribe_transcripts_file() -> PathBuf {
    workspace_root().join("transcribe").join("transcripts.json")
}

/// Python 对位 `TRANSCRIBE_SRT_DIR`（SRT 字幕）。
pub fn transcribe_srt_dir() -> PathBuf {
    workspace_root().join("transcribe").join("srt")
}

/// Python 对位 `TAG_LIBRARY_FILE`。
pub fn term_library_file() -> PathBuf {
    workspace_root().join("term_library.json")
}

// ═══ 稳定 ID ════════════════════════════════════════════════════

/// Python 对位 `stable_id`：`normcase(normpath(path))` 的 UTF-8 MD5 前 16 hex。
pub fn stable_id(path: &str) -> String {
    let norm = normcase_normpath(path);
    let mut h = md5::Md5::new();
    h.update(norm.as_bytes());
    format!("{:x}", h.finalize())[..16].to_string()
}

/// Python 对位 `thumb_path`。
pub fn thumb_path(vid: &str) -> PathBuf {
    thumb_dir().join(format!("{vid}.jpg"))
}

/// Python 对位 `nfo_path`。
pub fn nfo_path(vid: &str) -> PathBuf {
    nfo_dir().join(format!("{vid}.nfo"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(data: &[u8]) -> String {
        use md5::Digest;
        let mut h = md5::Md5::new();
        h.update(data);
        format!("{:x}", h.finalize())
    }

    /// Python 参考值（hashlib.md5）：RFC 1321 标准向量 + 多块输入。
    #[test]
    fn md5_reference_vectors() {
        assert_eq!(hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(hex(b"a"), "0cc175b9c0f1b6a831c399e269772661");
        assert_eq!(hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(hex(b"message digest"), "f96b697d7cb7938d525a2f31aaf161d0");
        // 100 字节 → 两个块
        assert_eq!(
            hex("0123456789".repeat(10).as_bytes()),
            "7a08b07e84641703e5f2c836aa59a170"
        );
    }

    /// Python 参考值（hashlib.md5(normcase(normpath(p)))[:16]，python -c 直出）。
    #[test]
    fn stable_id_python_reference() {
        assert_eq!(stable_id("C:\\Videos\\Movie A.mp4"), "f11237a8627d44ec");
        assert_eq!(stable_id("/v/1.mp4"), "35183e9c28a5e36c");
        // 含中文/非 ASCII：ensure 一侧 UTF-8 编码一致（d:\媒体库\电影\movie 中文.mp4）
        assert_eq!(
            stable_id("D:/媒体库/电影/Movie 中文.mp4"),
            "f1a7848a54ec4934"
        );
    }

    /// normcase 语义锁定：大小写与斜杠差异不影响 stable_id。
    #[test]
    fn stable_id_normcase_insensitive() {
        assert_eq!(
            stable_id("C:/VIDEOS/MOVIE A.MP4"),
            stable_id("c:\\videos\\movie a.mp4")
        );
    }

    #[test]
    fn thumb_and_nfo_paths() {
        // 全局根会随其他用例切换，需持共享测试锁
        let _g = crate::services::test_util::test_lock();
        let root = workspace_root();
        assert_eq!(
            thumb_path("abc123"),
            root.join("thumbnails").join("abc123.jpg")
        );
        assert_eq!(nfo_path("abc123"), root.join("nfo").join("abc123.nfo"));
        assert_eq!(llama_config_file(), root.join("llama").join("config.json"));
        assert_eq!(term_library_file(), root.join("term_library.json"));
    }
}
