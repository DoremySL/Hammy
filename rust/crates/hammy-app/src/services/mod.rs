//! 应用服务层（Python gui_app 各模块对位；各子模块文件头标注对位来源；
//! 纪律：services 层禁 tauri 依赖，窗口/事件胶水在 crate 根 shell 模块）。

pub(crate) mod py_compat;

pub mod config_store;
pub mod constants;
pub mod discovery;
pub mod env;
pub mod events;
pub mod gates;
pub mod installer;
pub mod llama_cpp;
pub mod llama_integration;
pub mod media_ops;
pub mod models_api;
pub mod nfo_import;
pub mod ort_embedding;
pub mod prompts;
pub mod rename_aux;
pub mod similar;
pub mod sqlite_util;
pub mod srt_translate;
pub mod tagger;
pub mod term_store;
#[cfg(test)]
pub(crate) mod test_util;
pub mod transcribe;
pub mod workspace_paths;
pub mod workspace_service;
pub mod workspace_store;
