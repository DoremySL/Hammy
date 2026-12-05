//! 运行时依赖引导：ffmpeg/ffprobe 定位（Python `batch_rename/dependencies.py` 对位）。

use std::path::{Path, PathBuf};

/// 运行时依赖缺失（文案与 Python DependencyError 对位）。
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("{0}")]
pub struct DependencyError(pub String);

/// ffmpeg/ffprobe 可执行文件路径。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FFmpegTools {
    pub ffmpeg: String,
    pub ffprobe: String,
}

impl FFmpegTools {
    /// 定位 ffmpeg/ffprobe，失败返回 DependencyError（文案与 Python 一致）。
    pub fn locate(&mut self, app_root: &Path) -> Result<(), DependencyError> {
        self.ffmpeg = find_tool("ffmpeg", app_root);
        self.ffprobe = find_tool("ffprobe", app_root);
        let missing: Vec<&str> = [
            ("ffmpeg", self.ffmpeg.is_empty()),
            ("ffprobe", self.ffprobe.is_empty()),
        ]
        .into_iter()
        .filter(|(_, m)| *m)
        .map(|(n, _)| n)
        .collect();
        if !missing.is_empty() {
            return Err(DependencyError(format!(
                "找不到: {}\n请安装 ffmpeg 并确保在系统 PATH 中或放在脚本目录的 ffmpeg/ 下。",
                missing.join(", ")
            )));
        }
        Ok(())
    }
}

/// 定位可执行文件：脚本目录 ffmpeg/ → PATH → 常见安装路径（Python `find_tool` 对位）。
pub fn find_tool(name: &str, app_root: &Path) -> String {
    let ext = ".exe";
    let local = app_root.join("ffmpeg").join(format!("{name}{ext}"));
    if local.exists() {
        return local.to_string_lossy().to_string();
    }
    // shutil.which 对位
    if let Ok(found) = which::which(name) {
        return found.to_string_lossy().to_string();
    }
    // WinGet Links 目录（旧版 winget v1.7 及以前）
    let local_appdata = std::env::var("LOCALAPPDATA").unwrap_or_default();
    let program_files = std::env::var("ProgramFiles").unwrap_or_default();
    let winget_links = PathBuf::from(&local_appdata)
        .join("Microsoft")
        .join("WinGet")
        .join("Links");
    if winget_links.exists() {
        let p = winget_links.join(format!("{name}{ext}"));
        if p.exists() {
            return p.to_string_lossy().to_string();
        }
    }
    // WinGet portable 包归档布局（如 Gyan.FFmpeg 9.x），Python 原版不覆盖的 Rust 侧扩展兜底
    let winget_packages = PathBuf::from(&local_appdata)
        .join("Microsoft")
        .join("WinGet")
        .join("Packages");
    if winget_packages.exists() {
        let pkgs = match std::fs::read_dir(&winget_packages) {
            Ok(p) => p,
            Err(_) => return String::new(),
        };
        for pkg in pkgs.flatten() {
            if !pkg
                .file_name()
                .to_string_lossy()
                .to_lowercase()
                .starts_with("gyan.ffmpeg")
            {
                continue;
            }
            // 包目录下按 walkdir 找 bin/{name}.exe（深度限 4 防大目录扫描）
            let mut stack = vec![(pkg.path(), 0usize)];
            let mut found: Option<PathBuf> = None;
            while let Some((dir, depth)) = stack.pop() {
                if depth > 4 {
                    continue;
                }
                let Ok(rd) = std::fs::read_dir(&dir) else {
                    continue;
                };
                for e in rd.flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        stack.push((p, depth + 1));
                    } else if p
                        .file_name()
                        .map(|n| n.to_string_lossy() == format!("{name}{ext}"))
                        .unwrap_or(false)
                    {
                        found = Some(p);
                        break;
                    }
                }
                if found.is_some() {
                    break;
                }
            }
            if let Some(f) = found {
                return f.to_string_lossy().to_string();
            }
        }
    }
    for base in [
        r"C:\ffmpeg\bin",
        r"C:\Program Files\ffmpeg\bin",
        r"C:\Program Files (x86)\ffmpeg\bin",
    ] {
        let p = PathBuf::from(base).join(format!("{name}{ext}"));
        if p.exists() {
            return p.to_string_lossy().to_string();
        }
    }
    // winget 安装后的默认路径（用户级）
    for user_base in [&local_appdata, &program_files] {
        if user_base.is_empty() {
            continue;
        }
        for sub in ["ffmpeg", "Gyan.FFmpeg", "Gyan.FFmpeg.Shared"] {
            let p = PathBuf::from(user_base)
                .join(sub)
                .join("bin")
                .join(format!("{name}{ext}"));
            if p.exists() {
                return p.to_string_lossy().to_string();
            }
        }
    }
    String::new()
}

/// 确保 ffmpeg/ffprobe 可用（Python `ensure_dependencies` 的 ffmpeg 半边）。
pub fn ensure_ffmpeg(app_root: &Path) -> Result<FFmpegTools, DependencyError> {
    let mut tools = FFmpegTools::default();
    tools.locate(app_root)?;
    Ok(tools)
}
