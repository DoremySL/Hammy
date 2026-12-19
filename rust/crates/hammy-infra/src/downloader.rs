//! 模型搜索与下载（Python gui_app/models_downloader.py 对位；HTTP seam 注入、
//! 取消走 CancelFlag、单任务互斥；进度事件字段序 = Python dict 构造序）。

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use hammy_engine::similarity::{AtomicCancel, CancelFlag};
use hammy_engine::utils as eng_utils;
use regex::Regex;
use serde::Serialize;
use serde_json::Value;

// ═══ 全局配置（Python 模块级常量逐项对照，数值不得漂移） ═════════════

/// Python 对位 `HF_ENDPOINT`。
pub const HF_ENDPOINT_DEFAULT: &str = "https://hf-mirror.com";
/// Python 对位 `MS_ENDPOINT`。
pub const MS_ENDPOINT_DEFAULT: &str = "https://modelscope.cn";
/// Python 对位 `DEFAULT_TIMEOUT`。
pub const DEFAULT_TIMEOUT: u64 = 30;
/// Python 对位 `FAIL_FAST_CONNECT_TIMEOUT`。
pub const FAIL_FAST_CONNECT_TIMEOUT: u64 = 10;
/// Python 对位 `DEFAULT_RETRIES`。
pub const DEFAULT_RETRIES: u32 = 3;

/// 未知大小给 24h，兜底「服务端永不回响应头」的挂起。
fn download_total_timeout(expected_size: u64) -> Duration {
    if expected_size == 0 {
        Duration::from_secs(24 * 3600)
    } else {
        Duration::from_secs(expected_size / 20_000 + 60)
    }
}
/// Python 对位 `DOWNLOAD_CHUNK`。
pub const DOWNLOAD_CHUNK: usize = 1024 * 256;
/// Python 对位 `USER_AGENT`。
pub const USER_AGENT: &str = "video-rename-gui";

/// Python 对位 `CHUNK_MIN_SIZE`（200MB）。
pub const CHUNK_MIN_SIZE: u64 = 200 * 1024 * 1024;
/// Python 对位 `CHUNK_WORKERS`。
pub const CHUNK_WORKERS: usize = 4;
/// Python 对位 `CHUNK_SEG_SIZE`。
pub const CHUNK_SEG_SIZE: u64 = 64 * 1024 * 1024;
/// Python 对位 `CHUNK_MAX_SEGS`。
pub const CHUNK_MAX_SEGS: usize = 256;
/// Python 对位 `MIN_SPEED`/`SPEED_WINDOW`（卡速阈值与观测窗口）。
pub const MIN_SPEED: f64 = 64.0 * 1024.0;
pub const SPEED_WINDOW: f64 = 10.0;
/// Python 对位 `CHUNK_TIMEOUT`。
pub const CHUNK_TIMEOUT: u64 = 30;

/// Python 对位 `HF_ENDPOINT`（每次调用读取，便于测试）。
pub fn hf_endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .unwrap_or_else(|_| HF_ENDPOINT_DEFAULT.to_string())
        .trim_end_matches('/')
        .to_string()
}

/// Python 对位 `MS_ENDPOINT`。
pub fn ms_endpoint() -> String {
    std::env::var("MODELSCOPE_ENDPOINT")
        .unwrap_or_else(|_| MS_ENDPOINT_DEFAULT.to_string())
        .trim_end_matches('/')
        .to_string()
}

// ═══ 错误类型 ═══════════════════════════════════════════════════

/// 下载层错误（Python 异常类逐一对应；重试分组与 Python except 一致）。
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DownloadError {
    /// Python 对位 `HttpError`：HTTP 请求/解析失败（重试后仍失败）。
    #[error("{0}")]
    Http(String),
    /// Python 对位裸 OSError/URLError（未包成 HttpError 的普通失败）。
    #[error("{0}")]
    Net(String),
    /// Python 对位 `DownloadCancelled`：下载被用户取消。
    #[error("下载被取消")]
    Cancelled,
    /// Python 对位 `ChunkedFallback`：分片下载不可用（服务端忽略 Range），回退单流。
    #[error("分片下载不可用，回退单流")]
    ChunkedFallback,
    /// Python 对位私有 `_SegmentIncomplete`：连接提前关闭/速度过低，触发该段重试。
    #[error("{0}")]
    SegmentIncomplete(String),
}

// ═══ HTTP seam（设计决策注入点） ════════════════════════════════

/// 请求描述（Python 对位 `urllib.request.Request`）。
#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub url: String,
    pub method: String,
    pub headers: Vec<(String, String)>,
    pub body: Option<Vec<u8>>,
}

/// seam 层错误（Python 对位 `urllib.error.HTTPError` / OSError；Display 文案 =
/// `"HTTP Error {code}: {reason}"`，416 判定依赖 code）。
#[derive(Debug, thiserror::Error)]
pub enum HttpSeamError {
    #[error("HTTP Error {code}: {message}")]
    Http { code: u16, message: String },
    #[error("{0}")]
    Net(String),
}

/// 响应体读取器（支持取消的 Read 对位；测试 mock 用 blanket 实现）。
pub trait BodyReader: Send {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize>;

    /// Python `start_cancel_watcher` 对位：可取消读取（默认忽略取消）。
    fn read_cancellable(
        &mut self,
        buf: &mut [u8],
        cancel: Option<&dyn CancelFlag>,
    ) -> std::io::Result<usize> {
        let _ = cancel;
        self.read(buf)
    }
}

impl<T: Read + Send> BodyReader for T {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        Read::read(self, buf)
    }
}

/// HTTP 响应（Python `urlopen` 响应对象对位）。
pub struct HttpResponse {
    pub status: u16,
    /// 保留原始大小写与重复头（Link 翻页解析需要）。
    pub headers: Vec<(String, String)>,
    /// 响应体流（测试注入 `Cursor`/分块 reader；生产为 reqwest 响应体）。
    pub reader: Box<dyn BodyReader>,
}

impl HttpResponse {
    /// 大小写不敏感取第一个匹配头（Python `resp.headers.get` 对位）。
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// 可取消读入（PumpReader 轮询取消并中断）。
    pub fn read_into_cancellable(
        &mut self,
        buf: &mut [u8],
        cancel: Option<&dyn CancelFlag>,
    ) -> std::io::Result<usize> {
        self.reader.read_cancellable(buf, cancel)
    }

    /// 读尽响应体（Python 对位 `resp.read()`；gzip 魔数兜底解压，`llama_cpp._fetch_json` 同款）。
    pub fn read_body(&mut self) -> std::io::Result<Vec<u8>> {
        let mut v = Vec::new();
        let mut buf = [0u8; 64 * 1024];
        loop {
            match self.reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => v.extend_from_slice(&buf[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(decode_gzip_if_needed(v))
    }

    /// 可取消读体：每块之间检查取消（Python `start_cancel_watcher` 对位）。
    pub fn read_body_cancellable(&mut self, cancel: &dyn CancelFlag) -> std::io::Result<Vec<u8>> {
        let mut v = Vec::new();
        let mut buf = [0u8; 64 * 1024];
        loop {
            if cancel.is_cancelled() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "已取消",
                ));
            }
            let n = self.reader.read_cancellable(&mut buf, Some(cancel))?;
            if n == 0 {
                break;
            }
            v.extend_from_slice(&buf[..n]);
        }
        Ok(decode_gzip_if_needed(v))
    }
}

/// gzip 魔数兜底解压。
fn decode_gzip_if_needed(v: Vec<u8>) -> Vec<u8> {
    if v.len() >= 2 && v[0] == 0x1f && v[1] == 0x8b {
        let mut out = Vec::new();
        let mut dec = flate2::read::GzDecoder::new(&v[..]);
        if dec.read_to_end(&mut out).is_ok() {
            return out;
        }
    }
    v
}

/// HTTP 执行 seam（Python 测试 `mock.patch("urllib.request.urlopen")` 的注入对位）。
pub trait Http: Send + Sync {
    /// 4xx/5xx 返回 [`HttpSeamError::Http`]（Python HTTPError 对位）；跟随重定向。
    fn urlopen(&self, req: &HttpRequest, timeout_secs: u64) -> Result<HttpResponse, HttpSeamError>;

    /// 带总超时的请求（覆盖建连+响应头+读体；默认实现忽略总超时）。
    fn urlopen_total(
        &self,
        req: &HttpRequest,
        timeout_secs: u64,
        _total: Duration,
    ) -> Result<HttpResponse, HttpSeamError> {
        self.urlopen(req, timeout_secs)
    }
}

/// 生产实现：reqwest blocking（响应体经泵线程转 channel，读超时/取消解除阻塞）。
pub struct RealHttp {
    client: reqwest::blocking::Client,
}

impl RealHttp {
    pub fn new() -> Self {
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(DEFAULT_TIMEOUT))
            .user_agent(concat!("Hammy/", env!("CARGO_PKG_VERSION")))
            .build()
            .expect("reqwest blocking client 初始化失败（TLS 后端不可用）");
        Self { client }
    }
}

impl Default for RealHttp {
    fn default() -> Self {
        Self::new()
    }
}

/// 泵线程 reader：channel 每条消息为一块响应体；错误粘性（Python 对位）。
struct PumpReader {
    rx: mpsc::Receiver<std::io::Result<Vec<u8>>>,
    leftover: Vec<u8>,
    off: usize,
    timeout: Duration,
    failed: Option<std::io::Error>,
}

impl PumpReader {
    fn read_inner(
        &mut self,
        buf: &mut [u8],
        cancel: Option<&dyn CancelFlag>,
    ) -> std::io::Result<usize> {
        if let Some(e) = &self.failed {
            return Err(std::io::Error::new(e.kind(), e.to_string()));
        }
        if cancel.is_some_and(|c| c.is_cancelled()) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "已取消",
            ));
        }
        if self.off < self.leftover.len() {
            let n = (self.leftover.len() - self.off).min(buf.len());
            buf[..n].copy_from_slice(&self.leftover[self.off..self.off + n]);
            self.off += n;
            if self.off >= self.leftover.len() {
                self.leftover.clear();
                self.off = 0;
            }
            return Ok(n);
        }
        // 短轮询等待：取消检查最迟在下一个 read 生效，不活动超时口径不变
        let deadline = std::time::Instant::now() + self.timeout;
        loop {
            if cancel.is_some_and(|c| c.is_cancelled()) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "已取消",
                ));
            }
            let wait = deadline.saturating_duration_since(std::time::Instant::now());
            if wait.is_zero() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "读取响应体超时（不活动）",
                ));
            }
            match self.rx.recv_timeout(wait.min(Duration::from_millis(200))) {
                Ok(Ok(chunk)) => {
                    let n = chunk.len().min(buf.len());
                    buf[..n].copy_from_slice(&chunk[..n]);
                    if n < chunk.len() {
                        self.leftover = chunk;
                        self.off = n;
                    }
                    return Ok(n);
                }
                Ok(Err(e)) => {
                    self.failed = Some(std::io::Error::new(e.kind(), e.to_string()));
                    return Err(std::io::Error::new(e.kind(), e.to_string()));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(0), // EOF
            }
        }
    }
}

impl BodyReader for PumpReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.read_inner(buf, None)
    }

    fn read_cancellable(
        &mut self,
        buf: &mut [u8],
        cancel: Option<&dyn CancelFlag>,
    ) -> std::io::Result<usize> {
        self.read_inner(buf, cancel)
    }
}

impl RealHttp {
    /// 实际发送：`total` 为整个请求总超时；`None` 仅建连超时 + 响应体不活动超时。
    fn send(
        &self,
        req: &HttpRequest,
        timeout_secs: u64,
        total: Option<Duration>,
    ) -> Result<HttpResponse, HttpSeamError> {
        let method = reqwest::Method::from_bytes(req.method.as_bytes())
            .map_err(|e| HttpSeamError::Net(format!("非法 HTTP 方法 {}: {e}", req.method)))?;
        let mut rb = self.client.request(method, &req.url);
        if let Some(total) = total {
            rb = rb.timeout(total);
        }
        for (k, v) in &req.headers {
            rb = rb.header(k, v);
        }
        if let Some(b) = &req.body {
            rb = rb.body(b.clone());
        }
        let resp = rb.send().map_err(|e| HttpSeamError::Net(format!("{e}")))?;
        let status = resp.status().as_u16();
        let headers: Vec<(String, String)> = resp
            .headers()
            .iter()
            .map(|(k, v)| {
                (
                    k.as_str().to_string(),
                    String::from_utf8_lossy(v.as_bytes()).into_owned(),
                )
            })
            .collect();
        // Python 对位：4xx/5xx 抛 HTTPError，文案 = "HTTP Error {code}: {reason}"
        if status >= 400 {
            return Err(HttpSeamError::Http {
                code: status,
                message: resp.status().canonical_reason().unwrap_or("").to_string(),
            });
        }
        // 响应体经泵线程转 channel（不活动超时 + 读端丢弃即关连接）
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut resp = resp;
            let mut buf = vec![0u8; DOWNLOAD_CHUNK];
            loop {
                match Read::read(&mut resp, &mut buf) {
                    Ok(0) => break, // EOF：tx 随之丢弃
                    Ok(n) => {
                        if tx.send(Ok(buf[..n].to_vec())).is_err() {
                            break; // 读端已丢弃（取消/提前退出）→ 关闭连接
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
        });
        Ok(HttpResponse {
            status,
            headers,
            reader: Box::new(PumpReader {
                rx,
                leftover: Vec::new(),
                off: 0,
                timeout: Duration::from_secs(timeout_secs.max(1)),
                failed: None,
            }),
        })
    }
}

impl Http for RealHttp {
    fn urlopen(&self, req: &HttpRequest, timeout_secs: u64) -> Result<HttpResponse, HttpSeamError> {
        self.send(req, timeout_secs, None)
    }

    fn urlopen_total(
        &self,
        req: &HttpRequest,
        timeout_secs: u64,
        total: Duration,
    ) -> Result<HttpResponse, HttpSeamError> {
        self.send(req, timeout_secs, Some(total))
    }
}

// ═══ 注入点类型 ═════════════════════════════════════════════════

/// 退避睡眠注入点：cancel 为 Some 时等待期间置位即返回 `Err(Cancelled)`。
pub type SleepFn =
    Arc<dyn Fn(Option<&dyn CancelFlag>, f64) -> Result<(), DownloadError> + Send + Sync>;

/// 磁盘剩余空间查询注入点（Python 对位 `shutil.disk_usage(dir).free`；None = 跳过预检）。
pub type DiskFreeFn = Arc<dyn Fn(&Path) -> Option<u64> + Send + Sync>;

/// 日志回调。Python 对位 `log_fn: Callable[[str], None]`。
pub type LogFn = Arc<dyn Fn(&str) + Send + Sync>;

/// 进度回调（Python 对位 `progress_cb: Callable[[Dict], None]`；字段序 = Python dict 构造序）。
pub type ProgressFn = Arc<dyn Fn(&ProgressEvent) + Send + Sync>;

/// 生产默认睡眠：分片轮询检查取消（对位 `Event.wait` 的可打断语义）。
fn default_sleep() -> SleepFn {
    Arc::new(|cancel, secs| {
        let Some(c) = cancel else {
            std::thread::sleep(Duration::from_secs_f64(secs));
            return Ok(());
        };
        let total = Duration::from_secs_f64(secs.max(0.0));
        let step = Duration::from_millis(50);
        let mut waited = Duration::ZERO;
        loop {
            if c.is_cancelled() {
                return Err(DownloadError::Cancelled);
            }
            if waited >= total {
                return Ok(());
            }
            let d = step.min(total - waited);
            std::thread::sleep(d);
            waited += d;
        }
    })
}

/// 生产默认磁盘查询（GetDiskFreeSpaceExW 原生直调；失败 → None 跳过预检）。
fn default_disk_free() -> DiskFreeFn {
    Arc::new(|dir: &Path| {
        let s = abspath(dir).to_string_lossy().into_owned();
        let bytes = s.as_bytes();
        if bytes.len() < 2 || !bytes[0].is_ascii_alphabetic() || bytes[1] != b':' {
            return None;
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
            let wide: Vec<u16> = s.encode_utf16().chain(std::iter::once(0)).collect();
            let mut quota_free: u64 = 0;
            let mut total: u64 = 0;
            let mut total_free: u64 = 0;
            // shutil.disk_usage().free = lpTotalNumberOfFreeBytes（全盘剩余，非配额值）
            let ok = unsafe {
                GetDiskFreeSpaceExW(wide.as_ptr(), &mut quota_free, &mut total, &mut total_free)
            };
            if ok != 0 { Some(total_free) } else { None }
        }
        #[cfg(not(windows))]
        {
            let _ = &s;
            None
        }
    })
}

// ═══ 事件 / 结果结构（B 层契约：字段序 = Python dict 构造序） ════

/// 批次进度（Python 对位 `_batch_ev` 附加的 batch_* 三字段）。
#[derive(Debug, Clone, Copy, Serialize)]
pub struct BatchInfo {
    pub batch_done: u64,
    pub batch_total: u64,
    pub batch_pct: f64,
}

/// 进度事件（serde tag `"type"` 首位；字段序 = Python dict 构造序；
/// total/pct 未知为 null，并发聚合口径 idx/count 键缺席）。
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type")]
pub enum ProgressEvent {
    #[serde(rename = "progress")]
    Progress {
        file: String,
        done: u64,
        total: Option<u64>,
        pct: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        idx: Option<usize>,
        #[serde(skip_serializing_if = "Option::is_none")]
        count: Option<usize>,
        #[serde(flatten, skip_serializing_if = "Option::is_none")]
        batch: Option<BatchInfo>,
        #[serde(skip_serializing_if = "Option::is_none")]
        speed: Option<f64>,
    },
    #[serde(rename = "file_done")]
    FileDone {
        file: String,
        size: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        idx: Option<usize>,
        #[serde(skip_serializing_if = "Option::is_none")]
        count: Option<usize>,
        #[serde(flatten, skip_serializing_if = "Option::is_none")]
        batch: Option<BatchInfo>,
    },
    #[serde(rename = "file_skip")]
    FileSkip {
        file: String,
        size: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        idx: Option<usize>,
        #[serde(skip_serializing_if = "Option::is_none")]
        count: Option<usize>,
        #[serde(flatten, skip_serializing_if = "Option::is_none")]
        batch: Option<BatchInfo>,
    },
    #[serde(rename = "file_start")]
    FileStart {
        file: String,
        idx: usize,
        count: usize,
        #[serde(flatten, skip_serializing_if = "Option::is_none")]
        batch: Option<BatchInfo>,
    },
}

impl ProgressEvent {
    pub fn event_type(&self) -> &'static str {
        match self {
            ProgressEvent::Progress { .. } => "progress",
            ProgressEvent::FileDone { .. } => "file_done",
            ProgressEvent::FileSkip { .. } => "file_skip",
            ProgressEvent::FileStart { .. } => "file_start",
        }
    }

    /// Python 对位 `{**ev, "file": display, "idx": idx, "count": count}`。
    pub fn wrapped(self, file: &str, idx: usize, count: usize) -> ProgressEvent {
        match self {
            ProgressEvent::Progress {
                done,
                total,
                pct,
                batch,
                speed,
                ..
            } => ProgressEvent::Progress {
                file: file.to_string(),
                done,
                total,
                pct,
                idx: Some(idx),
                count: Some(count),
                batch,
                speed,
            },
            ProgressEvent::FileDone { size, batch, .. } => ProgressEvent::FileDone {
                file: file.to_string(),
                size,
                idx: Some(idx),
                count: Some(count),
                batch,
            },
            ProgressEvent::FileSkip { size, batch, .. } => ProgressEvent::FileSkip {
                file: file.to_string(),
                size,
                idx: Some(idx),
                count: Some(count),
                batch,
            },
            ProgressEvent::FileStart { batch, .. } => ProgressEvent::FileStart {
                file: file.to_string(),
                idx,
                count,
                batch,
            },
        }
    }

    /// Python 对位 `_batch_ev`：附带批次进度与速度（仅 progress 带 speed）。
    pub fn with_batch(self, done: u64, total: u64, speed: Option<f64>) -> ProgressEvent {
        let batch = Some(BatchInfo {
            batch_done: done,
            batch_total: total,
            batch_pct: if total > 0 {
                done as f64 / total as f64
            } else {
                0.0
            },
        });
        match self {
            ProgressEvent::Progress {
                file,
                done: d,
                total: t,
                pct,
                idx,
                count,
                ..
            } => ProgressEvent::Progress {
                file,
                done: d,
                total: t,
                pct,
                idx,
                count,
                batch,
                speed,
            },
            ProgressEvent::FileDone {
                file,
                size,
                idx,
                count,
                ..
            } => ProgressEvent::FileDone {
                file,
                size,
                idx,
                count,
                batch,
            },
            ProgressEvent::FileSkip {
                file,
                size,
                idx,
                count,
                ..
            } => ProgressEvent::FileSkip {
                file,
                size,
                idx,
                count,
                batch,
            },
            ProgressEvent::FileStart {
                file, idx, count, ..
            } => ProgressEvent::FileStart {
                file,
                idx,
                count,
                batch,
            },
        }
    }

    /// 聚合口径取值（Python `int(ev.get("done" if typ == "progress" else "size") or 0)` 对位）。
    pub fn payload_value(&self) -> u64 {
        match self {
            ProgressEvent::Progress { done, .. } => *done,
            ProgressEvent::FileDone { size, .. } | ProgressEvent::FileSkip { size, .. } => *size,
            ProgressEvent::FileStart { .. } => 0,
        }
    }
}

/// 单文件失败条目（Python 对位 `{"file": …, "error": …}`，error 截断 200 字符）。
#[derive(Debug, Clone, Serialize)]
pub struct FailedEntry {
    pub file: String,
    pub error: String,
}

/// 下载结果（Python 返回 dict 对位；统一字段序，dir/error 缺席时不序列化）。
#[derive(Debug, Clone, Serialize)]
pub struct DownloadResult {
    pub ok: bool,
    pub downloaded: usize,
    pub failed: Vec<FailedEntry>,
    pub cancelled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// 仓库文件树条目（Python 归一化 `{"path","size","type"}` 构造序）。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TreeFile {
    pub path: String,
    pub size: i64,
    #[serde(rename = "type")]
    pub file_type: String,
}

/// 魔搭搜索归一化条目（Python 对位 `{"id","downloads","likes","lastModified"}` 构造序）。
#[derive(Debug, Clone, Serialize)]
pub struct ModelEntry {
    pub id: String,
    pub downloads: i64,
    pub likes: i64,
    #[serde(rename = "lastModified")]
    pub last_modified: Option<String>,
}

/// 分类结果（Python 对位 `{"gguf": [], "mmproj": [], "other": []}` 构造序）。
#[derive(Debug, Clone, Serialize)]
pub struct ClassifiedFiles {
    pub gguf: Vec<ClassifiedFile>,
    pub mmproj: Vec<ClassifiedFile>,
    pub other: Vec<ClassifiedFile>,
}

/// 分类条目（Python 对位 `{"name": …, "size": …}` 构造序）。
#[derive(Debug, Clone, Serialize)]
pub struct ClassifiedFile {
    pub name: String,
    pub size: i64,
}

/// 分片参数（Python 测试 monkeypatch 模块常量的注入对位；默认取全局常量）。
#[derive(Debug, Clone, Copy)]
pub struct ChunkLimits {
    pub min_size: u64,
    pub seg_size: u64,
    pub workers: usize,
    pub max_segs: usize,
}

impl Default for ChunkLimits {
    fn default() -> Self {
        Self {
            min_size: CHUNK_MIN_SIZE,
            seg_size: CHUNK_SEG_SIZE,
            workers: CHUNK_WORKERS,
            max_segs: CHUNK_MAX_SEGS,
        }
    }
}

/// 下载条目（Python 对位 `{"url","dest","display","size"}`）。
struct DlEntry {
    url: String,
    dest: PathBuf,
    display: String,
    size: u64,
}

// ═══ 工具函数 ═══════════════════════════════════════════════════

/// Python 对位 `os.path.abspath`（GetFullPathNameW：不解析符号链接）。
fn abspath(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            std::env::current_dir().unwrap_or_default().join(p)
        }
    })
}

/// Python 对位 `urllib.parse.quote(s)`（默认 safe='/'；非 ASCII 按 UTF-8 逐字节转义）。
fn quote_path(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' | b'/' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Python 对位 `urllib.parse.quote_plus(s)`（空格 → '+'，表单编码）。
fn quote_plus(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => {
                out.push(b as char)
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Python 对位 `unquote_plus`（'+' → 空格，%XX 解码，UTF-8 宽松替换）。
fn unquote_plus(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3])
                    .ok()
                    .and_then(|h| u8::from_str_radix(h, 16).ok());
                match hex {
                    Some(b) => {
                        out.push(b);
                        i += 3;
                    }
                    None => {
                        out.push(b'%');
                        i += 1;
                    }
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Python 对位 `urlencode(params, doseq=True)`：doseq 已在调用点展开为重复键。
fn urlencode(params: &[(String, String)]) -> String {
    params
        .iter()
        .map(|(k, v)| format!("{}={}", quote_plus(k), quote_plus(v)))
        .collect::<Vec<_>>()
        .join("&")
}

/// Python 对位 `parse_qs(q)`（默认 keep_blank_values=False：空值键丢弃）。
fn parse_qs(q: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for pair in q.split('&') {
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        if v.is_empty() {
            continue;
        }
        out.push((unquote_plus(k), unquote_plus(v)));
    }
    out
}

/// 仓库 ID -> (author, repo_name)。Python 对位 `split_repo_id`。
pub fn split_repo_id(repo_id: &str) -> (String, String) {
    match repo_id.split_once('/') {
        Some((a, n)) => (a.to_string(), n.to_string()),
        None => (String::new(), repo_id.to_string()),
    }
}

/// 路径成分检查（Python 对位 `_safe_relpath`；app 层 mixin 也使用，故 pub）。
pub fn safe_relpath(path: &str) -> bool {
    path.split('/')
        .all(|p| !matches!(p, "" | "." | "..") && !p.contains(':') && !p.contains('\\'))
}

/// 固定 UA 基础头。Python 对位 `_headers(extra)`。
fn base_headers() -> Vec<(String, String)> {
    vec![("User-Agent".to_string(), USER_AGENT.to_string())]
}

/// Python 对位 `str(e)[:200]`（按字符截断）。
fn trunc200(s: &str) -> String {
    s.chars().take(200).collect()
}

/// Python 真值对位（null/false/0/空串/空容器 → false）。
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python 对位 `int(v)`（失败 → None）。
fn json_int_opt(v: Option<&Value>) -> Option<i64> {
    eng_utils::safe_int_opt(v)
}

/// Python 对位 `int(v) or 0`（解析失败/None 回 0；真实 API 数据形状恒有该字段）。
fn json_int_or0(v: Option<&Value>) -> i64 {
    json_int_opt(v).unwrap_or(0)
}

/// Python 对位 `_ms_ts_to_iso`（失败/t <= 0 → None）。
fn ms_ts_to_iso(ts: Option<&Value>) -> Option<String> {
    let t = json_int_opt(ts)?;
    if t <= 0 {
        return None;
    }
    chrono::DateTime::from_timestamp(t, 0).map(|dt| dt.format("%Y-%m-%dT%H:%M:%S.000Z").to_string())
}

/// Python 对位 `_delete_sibling_parts`：删除 dest 同目录下 `dest.part*` 残留。
fn delete_sibling_parts(dest_path: &Path) {
    let Some(parent) = dest_path.parent() else {
        return;
    };
    let prefix = format!(
        "{}.part",
        dest_path.file_name().unwrap_or_default().to_string_lossy()
    );
    if let Ok(rd) = std::fs::read_dir(parent) {
        for e in rd.flatten() {
            let name = e.file_name();
            if name.to_string_lossy().starts_with(&prefix) {
                delete_quiet(&e.path());
            }
        }
    }
}

fn delete_quiet(path: &Path) {
    let _ = fs::remove_file(eng_utils::to_long_path(path));
}

/// Python 对位 `_retriable`：HTTP 4xx 仅 408/429 可重试；其余一律可重试。
fn retriable_http(code: u16) -> bool {
    !(400..500).contains(&code) || code == 408 || code == 429
}

/// DownloadError 版：seam 层 Http 错误形态为 "HTTP Error {code}: {message}"，还原 code。
fn retriable(e: &DownloadError) -> bool {
    if let DownloadError::Http(msg) = e
        && let Some(rest) = msg.strip_prefix("HTTP Error ")
        && let Some(code) = rest.split(':').next()
        && let Ok(code) = code.trim().parse::<u16>()
    {
        return retriable_http(code);
    }
    true
}

/// HttpSeamError 版（retry_request 直连 seam 层）。
fn retriable_seam(e: &HttpSeamError) -> bool {
    match e {
        HttpSeamError::Http { code, .. } => retriable_http(*code),
        HttpSeamError::Net(_) => true,
    }
}

fn cancelled_now(cancel: Option<&dyn CancelFlag>) -> bool {
    cancel.is_some_and(|c| c.is_cancelled())
}

/// Python 对位 `os.path.getsize(p) if os.path.exists(p) else default`。
fn file_size_or(path: &Path, default: u64) -> u64 {
    if eng_utils::path_exists(path) {
        eng_utils::path_stat(path)
            .map(|m| m.len())
            .unwrap_or(default)
    } else {
        default
    }
}

fn io_to_net(e: std::io::Error) -> DownloadError {
    DownloadError::Net(e.to_string())
}

fn seam_to_dl(e: HttpSeamError) -> DownloadError {
    match e {
        // Display 已是 Python `str(HTTPError)` 形态（"HTTP Error {code}: {reason}"）
        HttpSeamError::Http { .. } => DownloadError::Http(e.to_string()),
        HttpSeamError::Net(s) => DownloadError::Net(s),
    }
}

/// Python 对位 `open(dest, "wb")`（长路径经 to_long_path）。
fn open_write(path: &Path) -> std::io::Result<fs::File> {
    fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(eng_utils::to_long_path(path))
}

/// Python 对位 `open(dest, "ab")`。
fn open_append(path: &Path) -> std::io::Result<fs::File> {
    fs::OpenOptions::new()
        .append(true)
        .open(eng_utils::to_long_path(path))
}

/// Python 对位 `os.open(part, O_RDWR|O_CREAT|O_BINARY, 0o644)`。
fn open_part_rw(path: &Path) -> std::io::Result<fs::File> {
    fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(eng_utils::to_long_path(path))
}

/// Python 对位 `os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)`。
fn make_parent_dirs(dest: &Path) -> Result<(), DownloadError> {
    let parent = abspath(dest)
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_default();
    fs::create_dir_all(eng_utils::to_long_path(&parent))
        .map_err(|e| DownloadError::Net(format!("创建目录失败: {e}")))
}

// ═══ 源适配层 ═══════════════════════════════════════════════════

/// 模型源。Python 对位 `HFSource`/`MSSource` + `get_source` 分发。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// hf-mirror.com。Python 对位 `HFSource`（id="hf"）。
    Hf,
    /// modelscope.cn 魔搭（LFS 经阿里 CDN，支持 Range）。Python 对位 `MSSource`。
    Ms,
}

impl Source {
    pub fn id(self) -> &'static str {
        match self {
            Source::Hf => "hf",
            Source::Ms => "ms",
        }
    }

    /// Python 对位 `default_revision`（hf="main"，ms="master"）。
    pub fn default_revision(self) -> &'static str {
        match self {
            Source::Hf => "main",
            Source::Ms => "master",
        }
    }

    fn search(
        self,
        d: &Downloader,
        keyword: &str,
        sort: &str,
        limit: i64,
        cursor: &str,
    ) -> Result<(Vec<Value>, Option<String>), DownloadError> {
        match self {
            Source::Hf => d.hf_search(keyword, sort, limit, cursor),
            Source::Ms => d.ms_search(keyword, sort, limit, cursor),
        }
    }

    fn list_files(
        self,
        d: &Downloader,
        repo_id: &str,
        revision: &str,
        cancel: Option<&dyn CancelFlag>,
    ) -> Result<Vec<TreeFile>, DownloadError> {
        match self {
            Source::Hf => d.hf_list_files(repo_id, revision, cancel),
            Source::Ms => d.ms_list_files(repo_id, revision, cancel),
        }
    }

    /// 文件下载地址。Python 对位 `file_url`（fname 不做 URL 编码，仅去前导斜杠）。
    pub fn file_url(self, repo_id: &str, filename: &str, revision: &str) -> String {
        let fname = filename.trim_start_matches('/');
        match self {
            Source::Hf => format!(
                "{}/{}/resolve/{}/{}",
                hf_endpoint(),
                quote_path(repo_id),
                quote_path(revision),
                fname
            ),
            Source::Ms => format!(
                "{}/models/{}/resolve/{}/{}",
                ms_endpoint(),
                quote_path(repo_id),
                quote_path(revision),
                fname
            ),
        }
    }

    /// 仓库页面地址。Python 对位 `repo_page_url`。
    pub fn repo_page_url(self, repo_id: &str) -> String {
        match self {
            Source::Hf => format!("{}/{}", hf_endpoint(), quote_path(repo_id)),
            Source::Ms => format!("{}/models/{}", ms_endpoint(), quote_path(repo_id)),
        }
    }
}

/// Python 对位 `get_source`（未知源报 `HttpError("未知模型源: …")`，空源显示 "(空)"）。
pub fn get_source(source: &str) -> Result<Source, DownloadError> {
    match source.trim().to_ascii_lowercase().as_str() {
        "hf" => Ok(Source::Hf),
        "ms" => Ok(Source::Ms),
        _ => Err(DownloadError::Http(format!(
            "未知模型源: {}",
            if source.is_empty() { "(空)" } else { source }
        ))),
    }
}

// ═══ 下载器主体 ═════════════════════════════════════════════════

/// 模型下载器（HTTP seam + 注入点 + 文件树会话缓存；app 层持有一份）。
pub struct Downloader {
    http: Arc<dyn Http>,
    sleep_fn: SleepFn,
    disk_free: DiskFreeFn,
    /// 仓库文件树会话内缓存。Python 对位 `_tree_cache`。
    tree_cache: Mutex<HashMap<String, Vec<TreeFile>>>,
    /// 分片参数注入（Python 测试 monkeypatch 模块常量的对位）。
    pub chunk_limits: ChunkLimits,
}

impl Default for Downloader {
    fn default() -> Self {
        Self::new()
    }
}

impl Downloader {
    pub fn new() -> Self {
        Self::with_http(Arc::new(RealHttp::new()))
    }

    /// 注入 HTTP seam（单测对位 `mock.patch("urllib.request.urlopen")`）。
    pub fn with_http(http: Arc<dyn Http>) -> Self {
        Self {
            http,
            sleep_fn: default_sleep(),
            disk_free: default_disk_free(),
            tree_cache: Mutex::new(HashMap::new()),
            chunk_limits: ChunkLimits::default(),
        }
    }

    /// 注入退避睡眠（单测对位 `mock.patch("…time.sleep")`）。
    pub fn with_sleep(mut self, sleep: SleepFn) -> Self {
        self.sleep_fn = sleep;
        self
    }

    /// 注入磁盘剩余空间查询（单测对位 `mock.patch("…shutil.disk_usage")`）。
    pub fn with_disk_free(mut self, f: DiskFreeFn) -> Self {
        self.disk_free = f;
        self
    }

    /// 退避睡眠（可注入；等待期间取消置位 → Err(Cancelled)）。
    fn sleep(&self, cancel: Option<&dyn CancelFlag>, secs: f64) -> Result<(), DownloadError> {
        (self.sleep_fn)(cancel, secs)
    }

    // ── HTTP 请求层 ──

    /// 带重试退避的 urlopen。Python 对位 `_retry_request`（每轮查取消；耗尽报 HttpError）。
    fn retry_request(
        &self,
        req: &HttpRequest,
        timeout: u64,
        cancel: Option<&dyn CancelFlag>,
        mut out_headers: Option<&mut Vec<(String, String)>>,
    ) -> Result<HttpResponse, DownloadError> {
        let mut last_err: Option<String> = None;
        for attempt in 1..=DEFAULT_RETRIES {
            if cancelled_now(cancel) {
                return Err(DownloadError::Cancelled);
            }
            // 元数据请求：Python urlopen(timeout) 为 socket 级逐操作超时、无总上限；取 10 分钟宽限防挂死
            match self
                .http
                .urlopen_total(req, timeout, Duration::from_secs(600))
            {
                Ok(resp) => {
                    if let Some(out) = out_headers.as_deref_mut() {
                        *out = resp.headers.clone();
                    }
                    return Ok(resp);
                }
                Err(e) => {
                    if cancelled_now(cancel) {
                        return Err(DownloadError::Cancelled);
                    }
                    // Python 对位：非可重试错误（4xx 除 408/429）立即失败
                    if !retriable_seam(&e) {
                        return Err(DownloadError::Http(format!(
                            "请求失败: {}\n原因: {e}",
                            req.url
                        )));
                    }
                    last_err = Some(e.to_string());
                    if attempt < DEFAULT_RETRIES {
                        self.sleep(cancel, 1.0 * f64::from(attempt))?;
                    }
                }
            }
        }
        Err(DownloadError::Http(format!(
            "请求失败({DEFAULT_RETRIES}次尝试后): {}\n原因: {}",
            req.url,
            last_err.unwrap_or_default()
        )))
    }

    /// 单次 urlopen（不走 [`Self::retry_request`]；`llama_cpp._fetch_json` 等自带重试策略的调用方自行编排）。
    pub fn urlopen_once(
        &self,
        req: &HttpRequest,
        timeout: u64,
    ) -> Result<HttpResponse, HttpSeamError> {
        self.http
            .urlopen_total(req, timeout, Duration::from_secs(timeout.max(1)))
    }

    /// GET 请求并解析 JSON。Python 对位 `get_json`。
    pub fn get_json(
        &self,
        url: &str,
        params: Option<&[(String, String)]>,
        cancel: Option<&dyn CancelFlag>,
        out_headers: Option<&mut Vec<(String, String)>>,
    ) -> Result<Value, DownloadError> {
        let mut url = url.to_string();
        if let Some(ps) = params
            && !ps.is_empty()
        {
            url.push('?');
            url.push_str(&urlencode(ps));
        }
        let req = HttpRequest {
            url,
            method: "GET".to_string(),
            headers: base_headers(),
            body: None,
        };
        let mut resp = self.retry_request(&req, DEFAULT_TIMEOUT, cancel, out_headers)?;
        let body = resp.read_body().map_err(io_to_net)?;
        serde_json::from_slice(&body)
            .map_err(|e| DownloadError::Http(format!("响应 JSON 解析失败: {e}")))
    }

    /// PUT 请求（JSON body）并解析 JSON。Python 对位 `put_json`。
    pub fn put_json(
        &self,
        url: &str,
        body: &impl Serialize,
        cancel: Option<&dyn CancelFlag>,
    ) -> Result<Value, DownloadError> {
        let data = serde_json::to_vec(body)
            .map_err(|e| DownloadError::Http(format!("请求体序列化失败: {e}")))?;
        let mut headers = base_headers();
        headers.push(("Content-Type".to_string(), "application/json".to_string()));
        let req = HttpRequest {
            url: url.to_string(),
            method: "PUT".to_string(),
            headers,
            body: Some(data),
        };
        let mut resp = self.retry_request(&req, DEFAULT_TIMEOUT, cancel, None)?;
        let body = resp.read_body().map_err(io_to_net)?;
        serde_json::from_slice(&body)
            .map_err(|e| DownloadError::Http(format!("响应 JSON 解析失败: {e}")))
    }

    // ── HF 源 ──

    /// Python 对位 `HFSource.search`。排序 token 直接透传 HF API。
    fn hf_search(
        &self,
        keyword: &str,
        sort: &str,
        limit: i64,
        cursor: &str,
    ) -> Result<(Vec<Value>, Option<String>), DownloadError> {
        let mut params: Vec<(String, String)> = vec![
            ("search".to_string(), keyword.to_string()),
            ("sort".to_string(), sort.to_string()),
            ("direction".to_string(), "-1".to_string()),
            ("limit".to_string(), limit.to_string()),
            // 接口仅在 sort=lastModified 时返回 lastModified，需显式展开
            ("expand[]".to_string(), "lastModified".to_string()),
            ("expand[]".to_string(), "downloads".to_string()),
            ("expand[]".to_string(), "likes".to_string()),
            ("expand[]".to_string(), "pipeline_tag".to_string()),
            ("expand[]".to_string(), "gated".to_string()),
        ];
        if !cursor.is_empty() {
            params.push(("cursor".to_string(), cursor.to_string()));
        }
        let mut headers: Vec<(String, String)> = Vec::new();
        let data = self.get_json(
            &format!("{}/api/models", hf_endpoint()),
            Some(&params),
            None,
            Some(&mut headers),
        )?;
        let Value::Array(list) = data else {
            return Err(DownloadError::Http("搜索结果格式异常, 非数组".to_string()));
        };
        Ok((list, Self::next_cursor(&headers)))
    }

    /// 从 Link 响应头解析 `rel="next"` 翻页游标。Python 对位 `HFSource._next_cursor`。
    fn next_cursor(headers: &[(String, String)]) -> Option<String> {
        static RE: OnceLock<Regex> = OnceLock::new();
        let re = RE.get_or_init(|| Regex::new(r#"<([^>]+)>;\s*rel="next""#).expect("静态正则"));
        let link = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("Link"))
            .map(|(_, v)| v.as_str())
            .unwrap_or("");
        let m = re.captures(link)?;
        let url = &m[1];
        // parse_qs(urlparse(m.group(1)).query).get("cursor", [None])[0]
        let query = url.split_once('?').map(|(_, q)| q).unwrap_or("");
        parse_qs(query)
            .into_iter()
            .find(|(k, _)| k == "cursor")
            .map(|(_, v)| v)
    }

    /// 递归获取仓库全部文件，归一化为 [{path, size, type}]。Python 对位 `HFSource.list_files`。
    fn hf_list_files(
        &self,
        repo_id: &str,
        revision: &str,
        cancel: Option<&dyn CancelFlag>,
    ) -> Result<Vec<TreeFile>, DownloadError> {
        let url = format!(
            "{}/api/models/{}/tree/{}",
            hf_endpoint(),
            quote_path(repo_id),
            quote_path(revision)
        );
        let params = vec![("recursive".to_string(), "true".to_string())];
        let data = self.get_json(&url, Some(&params), cancel, None)?;
        let Some(arr) = data.as_array() else {
            return Err(DownloadError::Http("文件列表格式异常".to_string()));
        };
        // Python 对位：[{"path": f.get("path") or "", "size": int(lfs.size or f.size) or 0,
        //   "type": f.get("type") or "file"} for f in data if f.get("path")]
        let mut files = Vec::new();
        for f in arr {
            let path = f.get("path").and_then(Value::as_str).unwrap_or("");
            if path.is_empty() {
                continue;
            }
            let lfs_truthy = f.get("lfs").map(truthy).unwrap_or(false);
            let size_raw = if lfs_truthy {
                f.get("lfs").and_then(|l| l.get("size"))
            } else {
                f.get("size")
            };
            files.push(TreeFile {
                path: path.to_string(),
                size: json_int_or0(size_raw),
                file_type: f
                    .get("type")
                    .filter(|t| truthy(t))
                    .and_then(Value::as_str)
                    .unwrap_or("file")
                    .to_string(),
            });
        }
        Ok(files)
    }

    // ── 魔搭源 ──

    /// 搜索模型（PUT dolphin 接口）。Python 对位 `MSSource.search`（cursor 传页码字符串）。
    fn ms_search(
        &self,
        keyword: &str,
        sort: &str,
        limit: i64,
        cursor: &str,
    ) -> Result<(Vec<Value>, Option<String>), DownloadError> {
        // Python 对位：page = int(cursor) if isdigit else 1；溢出按超出末页处理
        let page: i64 = {
            let c = cursor.trim();
            if !c.is_empty() && c.bytes().all(|b| b.is_ascii_digit()) {
                c.parse().unwrap_or(i64::MAX)
            } else {
                1
            }
        };
        let sort_by = match sort {
            "trendingScore" => "Default",
            "downloads" => "DownloadsCount",
            "likes" => "StarsCount",
            _ => "Default",
        };
        let body = MsSearchBody {
            page_size: limit,
            page_number: page,
            name: keyword,
            sort_by,
            target: "",
            single_criterion: vec![],
        };
        // Python 对位：put_json 未传 cancel_event（保持原状）
        let data = self.put_json(
            &format!("{}/api/v1/dolphin/models", ms_endpoint()),
            &body,
            None,
        )?;
        // Python `data.get("Code") != 200`：数值相等（200.0 也算通过）
        if !data.is_object() || data.get("Code").and_then(Value::as_f64) != Some(200.0) {
            let msg: String = if data.is_object() {
                data.get("Message")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string()
            } else {
                data.to_string()
            };
            let msg = if msg.is_empty() {
                "响应格式异常"
            } else {
                msg.as_str()
            };
            return Err(DownloadError::Http(format!("搜索失败: {msg}")));
        }
        // Python 对位：model = (data.get("Data") or {}).get("Model") or {}
        let model = data
            .get("Data")
            .filter(|v| truthy(v))
            .and_then(|d| d.get("Model"))
            .filter(|v| truthy(v))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        let total = json_int_or0(model.get("TotalCount").filter(|v| truthy(v)));
        let mut entries: Vec<Value> = Vec::new();
        for it in model
            .get("Models")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[])
        {
            let org = it.get("Path").and_then(Value::as_str).unwrap_or("").trim();
            let name = it.get("Name").and_then(Value::as_str).unwrap_or("").trim();
            if org.is_empty() || name.is_empty() {
                continue;
            }
            entries.push(
                serde_json::to_value(ModelEntry {
                    id: format!("{org}/{name}"),
                    downloads: json_int_or0(it.get("Downloads").filter(|v| truthy(v))),
                    likes: json_int_or0(it.get("Stars").filter(|v| truthy(v))),
                    last_modified: ms_ts_to_iso(it.get("LastUpdatedTime")),
                })
                .unwrap_or(Value::Null),
            );
        }
        let has_next = page * limit < total;
        Ok((
            entries,
            if has_next {
                Some((page + 1).to_string())
            } else {
                None
            },
        ))
    }

    /// Python 对位 `MSSource.list_files`。
    fn ms_list_files(
        &self,
        repo_id: &str,
        revision: &str,
        cancel: Option<&dyn CancelFlag>,
    ) -> Result<Vec<TreeFile>, DownloadError> {
        let url = format!(
            "{}/api/v1/models/{}/repo/files",
            ms_endpoint(),
            quote_path(repo_id)
        );
        let params = vec![
            ("Revision".to_string(), revision.to_string()),
            ("Recursive".to_string(), "true".to_string()),
        ];
        let data = self.get_json(&url, Some(&params), cancel, None)?;
        // Python `data.get("Code") != 200`：数值相等（同 ms_search）
        if !data.is_object() || data.get("Code").and_then(Value::as_f64) != Some(200.0) {
            return Err(DownloadError::Http("文件列表格式异常".to_string()));
        }
        // Python 对位：files = (data.get("Data") or {}).get("Files") or []
        let files = data
            .get("Data")
            .filter(|v| truthy(v))
            .and_then(|d| d.get("Files"))
            .filter(|v| truthy(v))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        // Python 对位：[{"path": f.get("Path") or "", "size": int(f.get("Size") or 0),
        //   "type": "directory" if f.get("Type") == "tree" else "file"} for f in files if f.get("Path")]
        let mut out = Vec::new();
        for f in &files {
            let path = f.get("Path").and_then(Value::as_str).unwrap_or("");
            if path.is_empty() {
                continue;
            }
            out.push(TreeFile {
                path: path.to_string(),
                size: json_int_or0(f.get("Size").filter(|v| truthy(v))),
                file_type: if f.get("Type").and_then(Value::as_str) == Some("tree") {
                    "directory"
                } else {
                    "file"
                }
                .to_string(),
            });
        }
        Ok(out)
    }

    // ── B/C 层门面 ──

    /// 搜索模型仓库，返回 (结果列表, 下一页游标)。Python 对位 `api_search_models`。
    pub fn api_search_models(
        &self,
        source: &str,
        keyword: &str,
        sort: &str,
        limit: i64,
        cursor: &str,
    ) -> Result<(Vec<Value>, Option<String>), DownloadError> {
        get_source(source)?.search(self, keyword, sort, limit, cursor)
    }

    /// 递归获取仓库全部文件（会话内缓存）。Python 对位 `api_list_files`。
    pub fn api_list_files(
        &self,
        source: &str,
        repo_id: &str,
        revision: &str,
        cancel: Option<&dyn CancelFlag>,
    ) -> Result<Vec<TreeFile>, DownloadError> {
        let s = get_source(source)?;
        let rev = if revision.is_empty() {
            s.default_revision()
        } else {
            revision
        };
        let key = format!("{}:{}@{}", s.id(), repo_id, rev);
        if let Some(cached) = self.tree_cache.lock().expect("tree_cache 锁").get(&key) {
            return Ok(cached.clone());
        }
        let files = s.list_files(self, repo_id, rev, cancel)?;
        self.tree_cache
            .lock()
            .expect("tree_cache 锁")
            .insert(key, files.clone());
        Ok(files)
    }

    // ── 文件分类 ──

    /// 拉取文件树建立 path→size 映射。Python 对位 `_fetch_sizes`（Cancelled 上抛，其余吞掉降级为空）。
    fn fetch_sizes(
        &self,
        source: &str,
        repo_id: &str,
        revision: &str,
        cancel: Option<&dyn CancelFlag>,
    ) -> Result<HashMap<String, i64>, DownloadError> {
        match self.api_list_files(source, repo_id, revision, cancel) {
            Ok(files) => Ok(files
                .into_iter()
                .filter(|f| f.file_type != "directory" && !f.path.is_empty())
                .map(|f| (f.path, f.size))
                .collect()),
            Err(DownloadError::Cancelled) => Err(DownloadError::Cancelled),
            Err(_) => Ok(HashMap::new()),
        }
    }

    /// 磁盘空间预检（Python 对位 `_disk_error`；不足返回错误文案）。
    fn disk_error(&self, dest_dir: &Path, need: u64) -> Option<String> {
        if need == 0 {
            return None;
        }
        let free = (self.disk_free)(dest_dir)?;
        if free > 0 && (free as f64) < need as f64 * 1.05 {
            return Some(format!(
                "磁盘空间不足：约需 {}，剩余 {}",
                eng_utils::fmt_size(need as f64),
                eng_utils::fmt_size(free as f64)
            ));
        }
        None
    }

    // ── 下载层 ──

    /// 单次下载尝试。Python 对位 `_download_once`（Range 续传/从头/416，完成后校验大小）。
    ///
    /// connect_timeout > 0 时整个建连阶段（含跳转与响应头）限时。
    #[allow(clippy::too_many_arguments)]
    fn download_once(
        &self,
        url: &str,
        dest_path: &Path,
        filename: &str,
        log: &LogFn,
        progress_cb: Option<&ProgressFn>,
        cancel: Option<&dyn CancelFlag>,
        expected_size: u64,
        timeout: u64,
        slow_kick: bool,
        connect_timeout: u64,
    ) -> Result<(), DownloadError> {
        let resumed = file_size_or(dest_path, 0);
        let mut headers = base_headers();
        if resumed > 0 {
            headers.push(("Range".to_string(), format!("bytes={resumed}-")));
        }
        let req = HttpRequest {
            url: url.to_string(),
            method: "GET".to_string(),
            headers,
            body: None,
        };
        // 发送放后台线程、主线程 200ms 轮询取消（Python cancel watcher 对位）
        let (rtx, rrx) = mpsc::channel();
        let http = Arc::clone(&self.http);
        let req2 = req.clone();
        let total = download_total_timeout(expected_size);
        std::thread::spawn(move || {
            let _ = rtx.send(http.urlopen_total(&req2, timeout, total));
        });
        let deadline =
            (connect_timeout > 0).then(|| Instant::now() + Duration::from_secs(connect_timeout));
        let send_result = loop {
            match rrx.recv_timeout(Duration::from_millis(200)) {
                Ok(r) => break r,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if cancelled_now(cancel) {
                        return Err(DownloadError::Cancelled);
                    }
                    if deadline.is_some_and(|d| Instant::now() >= d) {
                        match rrx.try_recv() {
                            Ok(r) => break r,
                            Err(_) => {
                                return Err(DownloadError::Net(format!(
                                    "建连超时（{connect_timeout}s）"
                                )));
                            }
                        }
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(DownloadError::Net("请求线程异常退出".to_string()));
                }
            }
        };
        let mut resp = match send_result {
            Ok(r) => r,
            // Python 对位：except HTTPError，416 = Range 超出（本地已 >= 服务器大小）
            Err(HttpSeamError::Http { code: 416, .. }) => {
                if expected_size == 0 || resumed == expected_size {
                    log(&format!(
                        "  已是完整文件，跳过: {filename}（{}）",
                        eng_utils::fmt_size(resumed as f64)
                    ));
                    return Ok(());
                }
                delete_quiet(dest_path);
                return Err(DownloadError::Http(format!("本地文件大小异常: {filename}")));
            }
            Err(e) => return Err(seam_to_dl(e)),
        };
        // 206 → 追加续传；200 或服务器忽略 Range → 从头覆盖
        let (resumed, cl, append) = if resp.status == 206 {
            (
                resumed,
                resp.header("Content-Length")
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .unwrap_or(0),
                true,
            )
        } else {
            (
                0u64,
                resp.header("Content-Length")
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .unwrap_or(0),
                false,
            )
        };
        let mut total = if append { resumed + cl } else { cl };
        if total == 0 {
            total = expected_size; // 响应头缺失时用文件树大小兜底
        }
        log(&format!(
            "  {}下载: {filename}（共 {}）",
            if append { "继续" } else { "开始" },
            if total > 0 {
                eng_utils::fmt_size(total as f64)
            } else {
                "?".to_string()
            }
        ));
        let mut downloaded = resumed;
        let mut last_pct: f64 = -1.0;
        let mut last_report: u64 = 0;
        let mut fp = if append {
            open_append(dest_path)
        } else {
            open_write(dest_path)
        }
        .map_err(|e| DownloadError::Net(format!("打开文件失败: {e}")))?;
        let read_result: Result<(), DownloadError> = (|| {
            // 速度窗口：首块数据到达后才起算（Python 对位）
            let mut speed_t0: Option<Instant> = None;
            let mut speed_n0 = downloaded;
            let mut buf = vec![0u8; DOWNLOAD_CHUNK];
            loop {
                let n = resp.read_into_cancellable(&mut buf, cancel).map_err(|e| {
                    if cancelled_now(cancel) {
                        DownloadError::Cancelled
                    } else {
                        io_to_net(e)
                    }
                })?;
                if n == 0 {
                    if downloaded < total {
                        return Err(DownloadError::SegmentIncomplete("连接提前关闭".to_string()));
                    }
                    break;
                }
                fp.write_all(&buf[..n]).map_err(io_to_net)?;
                downloaded += n as u64;
                if cancelled_now(cancel) {
                    return Err(DownloadError::Cancelled);
                }
                let now = Instant::now();
                match speed_t0 {
                    None => speed_t0 = Some(now),
                    Some(t0) => {
                        let dt = now.duration_since(t0).as_secs_f64();
                        if dt >= SPEED_WINDOW {
                            let speed = (downloaded - speed_n0) as f64 / dt;
                            if speed < MIN_SPEED && slow_kick && (total == 0 || downloaded < total)
                            {
                                return Err(DownloadError::SegmentIncomplete(format!(
                                    "速度过低 {}/s",
                                    eng_utils::fmt_size(speed)
                                )));
                            }
                            speed_t0 = Some(now);
                            speed_n0 = downloaded;
                        }
                    }
                }
                if let Some(cb) = progress_cb {
                    if total > 0 {
                        let pct = downloaded as f64 / total as f64;
                        // ≥1% 单文件口径（或已到 100%）
                        if pct - last_pct >= 0.01 || downloaded >= total {
                            last_pct = pct;
                            cb(&ProgressEvent::Progress {
                                file: filename.to_string(),
                                done: downloaded,
                                total: Some(total),
                                pct: Some(pct),
                                idx: None,
                                count: None,
                                batch: None,
                                speed: None,
                            });
                        }
                    } else if downloaded.saturating_sub(last_report) >= 2 * 1024 * 1024 {
                        last_report = downloaded;
                        cb(&ProgressEvent::Progress {
                            file: filename.to_string(),
                            done: downloaded,
                            total: None,
                            pct: None,
                            idx: None,
                            count: None,
                            batch: None,
                            speed: None,
                        });
                    }
                }
            }
            Ok(())
        })();
        drop(fp);
        read_result?;
        let final_size = file_size_or(dest_path, 0);
        let expect = if expected_size > 0 {
            expected_size
        } else {
            total
        };
        if expect > 0 && final_size != expect {
            delete_quiet(dest_path);
            return Err(DownloadError::Http(format!(
                "校验失败: {filename}（本地 {final_size}，预期 {expect}）"
            )));
        }
        if let Some(cb) = progress_cb {
            cb(&ProgressEvent::FileDone {
                file: filename.to_string(),
                size: final_size,
                idx: None,
                count: None,
                batch: None,
            });
        }
        log(&format!(
            "  下载完成: {filename}（{}）",
            eng_utils::fmt_size(final_size as f64)
        ));
        Ok(())
    }

    /// 下载单个文件。Python 对位 `_download_file`（已完整跳过/续传/失败重试/取消清理半成品）。
    ///
    /// fail_fast：只试一次且低速即失败，交给调用方换源重试。
    #[allow(clippy::too_many_arguments)]
    fn download_file(
        &self,
        url: &str,
        dest_path: &Path,
        filename: &str,
        log: &LogFn,
        progress_cb: Option<&ProgressFn>,
        cancel: Option<&dyn CancelFlag>,
        expected_size: u64,
        timeout: u64,
        fail_fast: bool,
    ) -> Result<(), DownloadError> {
        make_parent_dirs(dest_path)?;
        // 清掉上次中断残留的 .part*（Python 对位 _delete_sibling_parts）
        delete_sibling_parts(dest_path);
        if cancelled_now(cancel) {
            return Err(DownloadError::Cancelled);
        }
        let exist_size = file_size_or(dest_path, 0);
        if expected_size > 0 && exist_size == expected_size {
            log(&format!(
                "  已是完整文件，跳过: {filename}（{}）",
                eng_utils::fmt_size(exist_size as f64)
            ));
            if let Some(cb) = progress_cb {
                cb(&ProgressEvent::FileSkip {
                    file: filename.to_string(),
                    size: exist_size,
                    idx: None,
                    count: None,
                    batch: None,
                });
            }
            return Ok(());
        }
        if expected_size > 0 && exist_size > expected_size {
            delete_quiet(dest_path);
            log(&format!("  本地文件大小异常，重新下载: {filename}"));
        }

        let attempts = if fail_fast { 1 } else { DEFAULT_RETRIES };
        let mut last_err: Option<DownloadError> = None;
        for attempt in 1..=attempts {
            if cancelled_now(cancel) {
                return Err(DownloadError::Cancelled);
            }
            match self.download_once(
                url,
                dest_path,
                filename,
                log,
                progress_cb,
                cancel,
                expected_size,
                timeout,
                // slow_kick：末轮不因低速踢出（Python attempt<RETRIES）
                fail_fast || attempt < DEFAULT_RETRIES,
                if fail_fast {
                    FAIL_FAST_CONNECT_TIMEOUT
                } else {
                    0
                },
            ) {
                Ok(()) => return Ok(()),
                Err(DownloadError::Cancelled) => {
                    delete_quiet(dest_path); // 取消清理半成品
                    return Err(DownloadError::Cancelled);
                }
                Err(e) => {
                    if cancelled_now(cancel) {
                        delete_quiet(dest_path);
                        return Err(DownloadError::Cancelled);
                    }
                    // Python 对位：非可重试错误立即失败
                    if !retriable(&e) {
                        return Err(DownloadError::Http(format!(
                            "下载失败: {filename}\n原因: {e}"
                        )));
                    }
                    last_err = Some(e);
                }
            }
            if attempt < attempts {
                if cancelled_now(cancel) {
                    return Err(DownloadError::Cancelled);
                }
                let err = last_err.as_ref().expect("重试前必有错误");
                log(&format!(
                    "  下载中断（{err}），{attempt}s 后重试（{attempt}/{}）…",
                    attempts - 1
                ));
                self.sleep(cancel, f64::from(attempt))?;
            }
        }
        Err(DownloadError::Http(format!(
            "下载失败({attempts}次尝试后): {filename}\n原因: {}",
            last_err.map(|e| e.to_string()).unwrap_or_default()
        )))
    }

    // ── 分片下载 ──

    /// 把文件切成大小均等的段。Python 对位 `_make_chunk_ranges`（size=0 防御性返回空表）。
    fn make_chunk_ranges(size: u64, seg_size: u64, max_segs: usize) -> Vec<(u64, u64, usize)> {
        let segs = size.div_ceil(seg_size).min(max_segs as u64);
        if segs == 0 {
            return Vec::new();
        }
        let seg_len = size.div_ceil(segs);
        let mut ranges = Vec::new();
        for i in 0..segs {
            let s = i * seg_len;
            let e = (s + seg_len).min(size);
            if e > s {
                ranges.push((s, e, i as usize));
            }
        }
        ranges
    }

    /// 单文件多连接分片下载：段级断点续传 + 失败降级单流。Python 对位 `_download_file_chunked`。
    #[allow(clippy::too_many_arguments)]
    fn download_file_chunked(
        &self,
        url: &str,
        dest_path: &Path,
        filename: &str,
        log: &LogFn,
        progress_cb: Option<&ProgressFn>,
        cancel: Option<&dyn CancelFlag>,
        expected_size: u64,
        timeout: u64,
    ) -> Result<(), DownloadError> {
        let lim = self.chunk_limits;
        make_parent_dirs(dest_path)?;
        if expected_size == 0 || expected_size < lim.min_size {
            return Err(DownloadError::Http(format!("分片条件不足: {filename}")));
        }

        let ranges = Self::make_chunk_ranges(expected_size, lim.seg_size, lim.max_segs);
        let part_paths: Vec<PathBuf> = ranges
            .iter()
            .map(|(_, _, i)| PathBuf::from(format!("{}.part{i}", dest_path.to_string_lossy())))
            .collect();
        log(&format!(
            "  分片下载: {filename}（{}，{} 段/{} 连接）",
            eng_utils::fmt_size(expected_size as f64),
            ranges.len(),
            lim.workers
        ));

        let outer_tries = 2;
        let mut last_err: Option<DownloadError> = None;
        let mut outer = 1;
        'outer: while outer <= outer_tries {
            // Python 对位：abort = Event()；progress 初值 = 现有分段大小之和
            let abort = Arc::new(AtomicBool::new(false));
            let initial: u64 = part_paths.iter().map(|p| file_size_or(p, 0)).sum();
            let progress = Arc::new(ChunkProgress::new(expected_size, initial));

            let (tx, rx) = mpsc::channel::<Result<(), DownloadError>>();
            std::thread::scope(|s| {
                let next_idx = Arc::new(AtomicUsize::new(0));
                let ranges_ref: &[(u64, u64, usize)] = &ranges;
                let parts_ref: &[PathBuf] = &part_paths;
                for _ in 0..lim.workers {
                    let tx = tx.clone();
                    let next_idx = Arc::clone(&next_idx);
                    let abort = Arc::clone(&abort);
                    let progress = Arc::clone(&progress);
                    s.spawn(move || {
                        loop {
                            let i = next_idx.fetch_add(1, AtomicOrdering::Relaxed);
                            if i >= ranges_ref.len() {
                                break;
                            }
                            let (seg_s, seg_e, idx) = ranges_ref[i];
                            let r = self.chunk_worker(
                                url,
                                filename,
                                seg_s,
                                seg_e,
                                idx,
                                &parts_ref[idx],
                                &progress,
                                progress_cb,
                                cancel,
                                &abort,
                                expected_size,
                                timeout,
                            );
                            if r.is_err() {
                                abort.store(true, AtomicOrdering::Relaxed);
                            }
                            let _ = tx.send(r);
                        }
                    });
                }
            });
            drop(tx);
            // 通道保序 = 完成序：首个 Err 对位 as_completed 首个异常
            let mut first_err: Option<DownloadError> = None;
            for r in rx {
                if first_err.is_none()
                    && let Err(e) = r
                {
                    first_err = Some(e);
                }
            }

            match first_err {
                // Python 对位：except (ChunkedFallback, DownloadCancelled): _delete_parts; raise
                Some(e @ (DownloadError::ChunkedFallback | DownloadError::Cancelled)) => {
                    delete_parts(&part_paths);
                    return Err(e);
                }
                Some(e) => {
                    last_err = Some(e.clone());
                    // Python 对位：非可重试错误 break 外层，立即降级单流
                    if !retriable(&e) {
                        break 'outer;
                    }
                }
                None => {
                    // 段校验 + 合并（失败计入 last_err 走外层重试）
                    match Self::verify_and_merge_parts(
                        dest_path,
                        filename,
                        &ranges,
                        &part_paths,
                        expected_size,
                    ) {
                        Ok(()) => {
                            if let Some(cb) = progress_cb {
                                cb(&ProgressEvent::FileDone {
                                    file: filename.to_string(),
                                    size: expected_size,
                                    idx: None,
                                    count: None,
                                    batch: None,
                                });
                            }
                            log(&format!(
                                "  分片下载完成: {filename}（{}）",
                                eng_utils::fmt_size(expected_size as f64)
                            ));
                            return Ok(());
                        }
                        Err(e) => {
                            // Python 对位：非可重试错误跳过保留进度重试，直接降级单流
                            if !retriable(&e) {
                                break 'outer;
                            }
                            last_err = Some(e);
                        }
                    }
                }
            }
            if outer < outer_tries {
                let tries_left = outer_tries - 1;
                let err = last_err.as_ref().expect("进入重试必有错误");
                log(&format!(
                    "  分片失败，保留进度重试（{outer}/{tries_left}）: {err}"
                ));
                self.sleep(cancel, f64::from(outer))?;
            }
            outer += 1;
        }

        log(&format!(
            "  分片多次失败（{}），降级单流: {filename}",
            last_err
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_default()
        ));
        // Python 对位：try: merge + _download_file finally: _delete_parts
        let result = match merge_prefix_into_dest(dest_path, &ranges, &part_paths) {
            Err(e) => Err(DownloadError::Net(format!("合并前缀段失败: {e}"))),
            Ok(()) => self.download_file(
                url,
                dest_path,
                filename,
                log,
                progress_cb,
                cancel,
                expected_size,
                timeout,
                false,
            ),
        };
        delete_parts(&part_paths);
        result
    }

    /// 段校验 + 合并进 dest。Python 对位「段校验 → 合并 → 终校验」。
    fn verify_and_merge_parts(
        dest_path: &Path,
        filename: &str,
        ranges: &[(u64, u64, usize)],
        part_paths: &[PathBuf],
        expected_size: u64,
    ) -> Result<(), DownloadError> {
        for (s, e, i) in ranges {
            let actual = if eng_utils::path_exists(&part_paths[*i]) {
                file_size_or(&part_paths[*i], 0) as i64
            } else {
                -1
            };
            let expected = (*e - *s) as i64;
            if actual != expected {
                return Err(DownloadError::Http(format!(
                    "分片校验失败: {filename}（段 {i} 本地 {actual}，预期 {expected}）"
                )));
            }
        }
        let mut out = open_write(dest_path).map_err(io_to_net)?;
        for (_, _, i) in ranges {
            let mut pin =
                fs::File::open(eng_utils::to_long_path(&part_paths[*i])).map_err(io_to_net)?;
            std::io::copy(&mut pin, &mut out).map_err(io_to_net)?;
            drop(pin);
            // Python 对位：os.remove(part_paths[i])（失败上抛走外层重试）
            fs::remove_file(eng_utils::to_long_path(&part_paths[*i])).map_err(io_to_net)?;
        }
        drop(out);
        let final_size = file_size_or(dest_path, 0);
        if final_size != expected_size {
            return Err(DownloadError::Http(format!(
                "分片校验失败: {filename}（本地 {final_size}，预期 {expected_size}）"
            )));
        }
        Ok(())
    }

    /// 单段下载 worker（含段内重试）。Python 对位 `_download_file_chunked.worker`
    ///（Cancelled/ChunkedFallback/416-Http 立即上抛；其余段内重试）。
    #[allow(clippy::too_many_arguments)]
    fn chunk_worker(
        &self,
        url: &str,
        filename: &str,
        start: u64,
        end: u64,
        idx: usize,
        part_path: &Path,
        progress: &ChunkProgress,
        progress_cb: Option<&ProgressFn>,
        cancel: Option<&dyn CancelFlag>,
        abort: &AtomicBool,
        expected_size: u64,
        timeout: u64,
    ) -> Result<(), DownloadError> {
        let seg_bytes = end - start;
        let mut last_err: Option<String> = None;
        for attempt in 1..=DEFAULT_RETRIES {
            if cancelled_now(cancel) {
                return Err(DownloadError::Cancelled);
            }
            if abort.load(AtomicOrdering::Relaxed) {
                return Ok(());
            }
            let mut existing = file_size_or(part_path, 0);
            if existing > seg_bytes {
                delete_quiet(part_path);
                existing = 0;
            }
            if existing >= seg_bytes {
                return Ok(()); // 段已完整，跳过
            }
            let attempt_result: Result<(), DownloadError> = (|| {
                let mut wfd = open_part_rw(part_path).map_err(io_to_net)?;
                let inner: Result<(), DownloadError> = (|| {
                    if existing > 0 {
                        wfd.seek(SeekFrom::Start(existing)).map_err(io_to_net)?;
                    }
                    let mut written = existing;
                    let mut headers = base_headers();
                    headers.push((
                        "Range".to_string(),
                        format!("bytes={}-{}", start + existing, end - 1),
                    ));
                    let req = HttpRequest {
                        url: url.to_string(),
                        method: "GET".to_string(),
                        headers,
                        body: None,
                    };
                    // Python 对位：urlopen 放后台线程，主 worker 每 0.2s 轮询取消/中止
                    let (rtx, rrx) = mpsc::channel();
                    let http = Arc::clone(&self.http);
                    let req2 = req.clone();
                    let total = download_total_timeout(seg_bytes);
                    std::thread::spawn(move || {
                        let r = http.urlopen_total(&req2, timeout, total);
                        let _ = rtx.send(r);
                    });
                    let open_result: Result<HttpResponse, DownloadError> = loop {
                        match rrx.recv_timeout(Duration::from_millis(200)) {
                            Ok(Ok(r)) => break Ok(r),
                            Ok(Err(HttpSeamError::Http { code: 416, .. })) => {
                                // Python 对位：段 416 → 转 HttpError 上抛（不走段内重试）
                                break Err(DownloadError::Http(format!(
                                    "分片下载失败: {filename}（段 {idx} 返回 416，文件树大小与服务器不符）"
                                )));
                            }
                            // Python 对位：非 416 4xx（除 408/429）_retriable=false → 立即上抛
                            Ok(Err(HttpSeamError::Http { code, .. }))
                                if (400..500).contains(&code) && code != 408 && code != 429 =>
                            {
                                break Err(DownloadError::Http(format!(
                                    "分片下载失败: {filename}（段 {idx}: HTTP {code}）"
                                )));
                            }
                            // 其余（5xx/网络）：可重试，段内重试
                            Ok(Err(e)) => break Err(DownloadError::Net(e.to_string())),
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                if cancelled_now(cancel) {
                                    return Err(DownloadError::Cancelled);
                                }
                                if abort.load(AtomicOrdering::Relaxed) {
                                    return Ok(());
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => {
                                break Err(DownloadError::Net("urlopen 线程异常退出".to_string()));
                            }
                        }
                    };
                    let mut resp = open_result?;
                    // Python 对位：if getattr(resp, "status", 200) == 200: raise ChunkedFallback()
                    if resp.status == 200 {
                        return Err(DownloadError::ChunkedFallback);
                    }
                    // 速度窗口：首块数据到达后才起算（Python 对位）
                    let mut speed_t0: Option<Instant> = None;
                    let mut speed_n0 = written;
                    let mut buf = vec![0u8; DOWNLOAD_CHUNK];
                    while written < seg_bytes {
                        if abort.load(AtomicOrdering::Relaxed) {
                            return Ok(());
                        }
                        if cancelled_now(cancel) {
                            return Err(DownloadError::Cancelled);
                        }
                        // 不越过段末尾多读（Python read(min(chunk, seg_bytes - written))）
                        let want = (DOWNLOAD_CHUNK as u64).min(seg_bytes - written) as usize;
                        let n = resp
                            .read_into_cancellable(&mut buf[..want], cancel)
                            .map_err(|e| {
                                if cancelled_now(cancel) {
                                    DownloadError::Cancelled
                                } else {
                                    io_to_net(e)
                                }
                            })?;
                        if n == 0 {
                            return Err(DownloadError::SegmentIncomplete(
                                "连接提前关闭".to_string(),
                            ));
                        }
                        wfd.write_all(&buf[..n]).map_err(io_to_net)?;
                        written += n as u64;
                        let now = Instant::now();
                        match speed_t0 {
                            None => speed_t0 = Some(now),
                            Some(t0) => {
                                let dt = now.duration_since(t0).as_secs_f64();
                                if dt >= SPEED_WINDOW {
                                    let speed = (written - speed_n0) as f64 / dt;
                                    if speed < MIN_SPEED
                                        && attempt < DEFAULT_RETRIES
                                        && written < seg_bytes
                                    {
                                        return Err(DownloadError::SegmentIncomplete(format!(
                                            "速度过低 {}/s",
                                            eng_utils::fmt_size(speed)
                                        )));
                                    }
                                    speed_t0 = Some(now);
                                    speed_n0 = written;
                                }
                            }
                        }
                        let (report, done) = progress.add(n as u64);
                        if report && let Some(cb) = progress_cb {
                            cb(&ProgressEvent::Progress {
                                file: filename.to_string(),
                                done,
                                total: Some(expected_size),
                                pct: Some(done as f64 / expected_size as f64),
                                idx: None,
                                count: None,
                                batch: None,
                                speed: None,
                            });
                        }
                    }
                    Ok(())
                })();
                drop(wfd); // Python 对位：finally: os.close(wfd)
                inner
            })();
            match attempt_result {
                Ok(()) => return Ok(()),
                Err(
                    e @ (DownloadError::Cancelled
                    | DownloadError::ChunkedFallback
                    | DownloadError::Http(_)),
                ) => return Err(e),
                Err(e) => {
                    if cancelled_now(cancel) {
                        return Err(DownloadError::Cancelled);
                    }
                    // Python 对位：非可重试错误直接上抛
                    if !retriable(&e) {
                        return Err(e);
                    }
                    last_err = Some(e.to_string());
                }
            }
            if attempt < DEFAULT_RETRIES {
                self.sleep(cancel, f64::from(attempt))?;
            }
        }
        Err(DownloadError::Http(format!(
            "分片下载失败: {filename}（段 {idx}: {}）",
            last_err.unwrap_or_default()
        )))
    }

    // ── 条目编排 ──

    /// 取消清理（Python 对位 `_on_cancel`）：cleanup_on_cancel 时整体 rmtree。
    fn on_cancel(
        partial_files: &[PathBuf],
        cleanup_dir: &Path,
        cleanup_on_cancel: bool,
        log: &LogFn,
    ) {
        if !cleanup_dir.as_os_str().is_empty() && cleanup_on_cancel {
            // Python 对位 shutil.rmtree(cleanup_dir, ignore_errors=True)：尽力清理
            eng_utils::rmtree_ignore_errors(cleanup_dir);
            log("已取消，未完成的下载文件已清理");
            return;
        }
        let mut removed = 0;
        for f in partial_files {
            if fs::remove_file(eng_utils::to_long_path(f)).is_ok() {
                removed += 1;
            }
        }
        log(if removed > 0 {
            "已取消，未完成的文件已清理"
        } else {
            "已取消，无未完成的文件"
        });
    }

    /// 逐条目下载。Python 对位 `_download_entries`：非并发逐个（大文件分片多连接）；
    /// 并发错峰 1s 单流 + 总字节进度聚合。
    ///
    /// fail_fast：每个文件只试一次、失败即计入 failed，由调用方换源重试。
    #[allow(clippy::too_many_arguments)]
    fn download_entries(
        &self,
        entries: &[DlEntry],
        cleanup_dir: &Path,
        log: &LogFn,
        progress_cb: Option<&ProgressFn>,
        cancel: Option<&dyn CancelFlag>,
        cleanup_on_cancel: bool,
        concurrent: bool,
        fail_fast: bool,
    ) -> DownloadResult {
        let lim = self.chunk_limits;
        let mut partial_files: Vec<PathBuf> = Vec::new();
        let mut ok = 0usize;
        let mut failed: Vec<FailedEntry> = Vec::new();
        let mut cancelled = false;

        if !concurrent {
            let count = entries.len();
            let batch_total: u64 = entries.iter().map(|e| e.size).sum();
            let mut batch_done: u64 = 0;
            for (i, ent) in entries.iter().enumerate() {
                let idx = i + 1; // Python enumerate(entries, 1)
                if cancelled_now(cancel) {
                    cancelled = true;
                    Self::on_cancel(&partial_files, cleanup_dir, cleanup_on_cancel, log);
                    break;
                }
                // Python 对位：file_cb（display/idx 缺省参数绑定 + {**ev, file, idx, count}）
                let file_cb: ProgressFn = {
                    let display = ent.display.clone();
                    let outer = progress_cb.map(|p| Arc::clone(p));
                    let exp = ent.size;
                    let base = batch_done;
                    let speed_state = Arc::new(Mutex::new((None::<Instant>, 0u64)));
                    Arc::new(move |ev: &ProgressEvent| {
                        let Some(cb) = &outer else { return };
                        let done = base
                            + match ev {
                                ProgressEvent::Progress { done, .. } => *done,
                                ProgressEvent::FileDone { size, .. }
                                | ProgressEvent::FileSkip { size, .. } => {
                                    if *size > 0 {
                                        *size
                                    } else {
                                        exp
                                    }
                                }
                                ProgressEvent::FileStart { .. } => 0,
                            };
                        let speed = match ev {
                            ProgressEvent::Progress { done, .. } => {
                                let mut st = speed_state.lock().unwrap_or_else(|e| e.into_inner());
                                let now = Instant::now();
                                let v = st.0.and_then(|t0| {
                                    let dt = now.duration_since(t0).as_secs_f64();
                                    if dt > 0.0 {
                                        Some((*done as f64 - st.1 as f64) / dt)
                                    } else {
                                        None
                                    }
                                });
                                st.0 = Some(now);
                                st.1 = *done;
                                v
                            }
                            _ => None,
                        };
                        cb(&ev.clone().wrapped(&display, idx, count).with_batch(
                            done,
                            batch_total,
                            speed,
                        ));
                    })
                };
                if let Some(cb) = progress_cb {
                    cb(&ProgressEvent::FileStart {
                        file: ent.display.clone(),
                        idx,
                        count,
                        batch: None,
                    }
                    .with_batch(batch_done, batch_total, None));
                }
                partial_files.push(ent.dest.clone());
                let result = if ent.size >= lim.min_size && !eng_utils::path_exists(&ent.dest) {
                    match self.download_file_chunked(
                        &ent.url,
                        &ent.dest,
                        &ent.display,
                        log,
                        Some(&file_cb),
                        cancel,
                        ent.size,
                        CHUNK_TIMEOUT,
                    ) {
                        Err(DownloadError::ChunkedFallback) => {
                            log(&format!("  分片不可用，回退单流: {}", ent.display));
                            self.download_file(
                                &ent.url,
                                &ent.dest,
                                &ent.display,
                                log,
                                Some(&file_cb),
                                cancel,
                                ent.size,
                                DEFAULT_TIMEOUT,
                                false,
                            )
                        }
                        r => r,
                    }
                } else {
                    self.download_file(
                        &ent.url,
                        &ent.dest,
                        &ent.display,
                        log,
                        Some(&file_cb),
                        cancel,
                        ent.size,
                        DEFAULT_TIMEOUT,
                        fail_fast,
                    )
                };
                match result {
                    Ok(()) => {
                        ok += 1;
                        batch_done += ent.size;
                        partial_files.retain(|p| p != &ent.dest);
                    }
                    Err(DownloadError::Cancelled) => {
                        cancelled = true;
                        Self::on_cancel(&partial_files, cleanup_dir, cleanup_on_cancel, log);
                        break;
                    }
                    Err(e) => {
                        let msg = trunc200(&e.to_string());
                        failed.push(FailedEntry {
                            file: ent.display.clone(),
                            error: msg.clone(),
                        });
                        log(&format!("  失败: {} — {msg}", ent.display));
                        partial_files.retain(|p| p != &ent.dest);
                    }
                }
            }
        } else {
            // 并发口径：总字节聚合进度（≥0.5%）
            let total: u64 = entries.iter().map(|e| e.size).sum();
            let agg = Arc::new(Mutex::new(AggState {
                dones: HashMap::new(),
                last_pct: 0.0,
            }));
            // Python 对位：quiet_log（抑制逐文件的开始/继续/完成日志）
            let quiet_log: LogFn = {
                let inner = Arc::clone(log);
                Arc::new(move |msg: &str| {
                    if !msg.starts_with("  开始下载")
                        && !msg.starts_with("  继续下载")
                        && !msg.starts_with("  下载完成")
                    {
                        inner(msg);
                    }
                })
            };
            if !entries.is_empty() {
                for ent in entries {
                    partial_files.push(ent.dest.clone());
                }
                let (tx, rx) = mpsc::channel::<(usize, Result<(), DownloadError>)>();
                std::thread::scope(|s| {
                    for (i, ent) in entries.iter().enumerate() {
                        let tx = tx.clone();
                        let quiet_log = Arc::clone(&quiet_log);
                        let agg = Arc::clone(&agg);
                        s.spawn(move || {
                            let delay = i; // Python 对位：enumerate 从 0 起的错峰秒数
                            // Python 对位：cb → file_cb(ev, ent["display"])
                            let cb: ProgressFn = {
                                let display = ent.display.clone();
                                let agg = Arc::clone(&agg);
                                let outer = progress_cb.map(|p| Arc::clone(p));
                                Arc::new(move |ev: &ProgressEvent| {
                                    if !matches!(
                                        ev.event_type(),
                                        "progress" | "file_done" | "file_skip"
                                    ) {
                                        return;
                                    }
                                    let value = ev.payload_value();
                                    let mut emit = None;
                                    {
                                        let mut st = agg.lock().expect("agg 锁");
                                        st.dones.insert(display.clone(), value);
                                        if total > 0 {
                                            let sum: u64 = st.dones.values().sum();
                                            let pct = (sum as f64 / total as f64).min(1.0);
                                            if pct - st.last_pct >= 0.005 || pct >= 1.0 {
                                                st.last_pct = pct;
                                                emit = Some(ProgressEvent::Progress {
                                                    file: display.clone(),
                                                    done: sum,
                                                    total: Some(total),
                                                    pct: Some(pct),
                                                    idx: None,
                                                    count: None,
                                                    batch: None,
                                                    speed: None,
                                                });
                                            }
                                        }
                                    }
                                    if let (Some(e), Some(cb)) = (emit, &outer) {
                                        cb(&e);
                                    }
                                })
                            };
                            let r = (|| {
                                if delay > 0 {
                                    self.sleep(cancel, delay as f64)?;
                                }
                                if cancelled_now(cancel) {
                                    return Err(DownloadError::Cancelled);
                                }
                                self.download_file(
                                    &ent.url,
                                    &ent.dest,
                                    &ent.display,
                                    &quiet_log,
                                    Some(&cb),
                                    cancel,
                                    ent.size,
                                    DEFAULT_TIMEOUT,
                                    fail_fast,
                                )
                            })();
                            let _ = tx.send((i, r));
                        });
                    }
                });
                drop(tx);
                // 按提交序处理结果（Python 对位：for ent, fu in futs: fu.result()）
                let mut results: Vec<Option<Result<(), DownloadError>>> =
                    (0..entries.len()).map(|_| None).collect();
                for (i, r) in rx {
                    results[i] = Some(r);
                }
                for (i, ent) in entries.iter().enumerate() {
                    match results[i].take().expect("worker 结果必有") {
                        Ok(()) => {
                            ok += 1;
                            partial_files.retain(|p| p != &ent.dest);
                        }
                        Err(DownloadError::Cancelled) => cancelled = true,
                        Err(e) => {
                            let msg = trunc200(&e.to_string());
                            failed.push(FailedEntry {
                                file: ent.display.clone(),
                                error: msg.clone(),
                            });
                            log(&format!("  失败: {} — {msg}", ent.display));
                        }
                    }
                }
            }
            if cancelled {
                Self::on_cancel(&partial_files, cleanup_dir, cleanup_on_cancel, log);
            }
        }

        if concurrent && failed.is_empty() && !cancelled {
            let parts = entries
                .iter()
                .filter(|e| e.size > 0)
                .map(|e| format!("{} {}", e.display, eng_utils::fmt_size(e.size as f64)))
                .collect::<Vec<_>>()
                .join("、");
            let detail = if parts.is_empty() {
                String::new()
            } else {
                format!("（{parts}）")
            };
            log(&format!(
                "下载完成{detail}  |  保存于 {}",
                abspath(cleanup_dir).to_string_lossy()
            ));
        } else if !concurrent {
            log(&format!(
                "完成：成功 {ok} / 失败 {}{}  |  保存于 {}",
                failed.len(),
                if cancelled { " / 已取消" } else { "" },
                abspath(cleanup_dir).to_string_lossy()
            ));
        }
        DownloadResult {
            ok: failed.is_empty() && !cancelled,
            downloaded: ok,
            failed,
            cancelled,
            dir: Some(abspath(cleanup_dir).to_string_lossy().into_owned()),
            error: None,
        }
    }

    // ── 顶层入口 ──

    /// 从指定源按勾选文件下载（作者/仓库名 两级目录）。Python 对位 `download_files`。
    #[allow(clippy::too_many_arguments)]
    pub fn download_files(
        &self,
        source: &str,
        repo_id: &str,
        filenames: &[String],
        dest_root: &Path,
        log_fn: Option<LogFn>,
        progress_cb: Option<ProgressFn>,
        cancel: Option<&dyn CancelFlag>,
        revision: &str,
        cleanup_on_cancel: bool,
    ) -> Result<DownloadResult, DownloadError> {
        let log: LogFn = log_fn.unwrap_or_else(|| Arc::new(|_| {}));
        let s = get_source(source)?;
        let rev = if revision.is_empty() {
            s.default_revision()
        } else {
            revision
        };
        if !safe_relpath(repo_id) {
            return Ok(DownloadResult {
                ok: false,
                downloaded: 0,
                failed: Vec::new(),
                cancelled: false,
                dir: None,
                error: Some(format!("仓库名不合法: {repo_id}")),
            });
        }
        let (author, repo_name) = split_repo_id(repo_id);
        let repo_dir = if author.is_empty() {
            dest_root.join(&repo_name)
        } else {
            dest_root.join(&author).join(&repo_name)
        };
        fs::create_dir_all(eng_utils::to_long_path(&repo_dir))
            .map_err(|e| DownloadError::Net(format!("创建目录失败: {e}")))?;
        log(&format!(
            "开始下载 {repo_id}（{}）→ {}（共 {} 个文件）",
            s.id(),
            abspath(&repo_dir).to_string_lossy(),
            filenames.len()
        ));

        let size_by_path = self.fetch_sizes(s.id(), repo_id, rev, cancel)?;
        if size_by_path.is_empty() {
            log("提示：未能获取文件大小信息，本次下载将跳过完整性校验");
        }
        let need: u64 = filenames
            .iter()
            .map(|f| size_by_path.get(f).copied().unwrap_or(0).max(0) as u64)
            .sum();
        if let Some(err) = self.disk_error(&repo_dir, need) {
            return Ok(DownloadResult {
                ok: false,
                downloaded: 0,
                failed: Vec::new(),
                cancelled: false,
                dir: None,
                error: Some(err),
            });
        }

        let mut entries = Vec::new();
        let mut pre_failed = Vec::new();
        for filename in filenames {
            if !safe_relpath(filename) {
                pre_failed.push(FailedEntry {
                    file: filename.clone(),
                    error: "路径不合法".to_string(),
                });
                continue;
            }
            entries.push(DlEntry {
                url: s.file_url(repo_id, filename, rev),
                dest: filename
                    .split('/')
                    .fold(repo_dir.clone(), |p, part| p.join(part)),
                display: filename.clone(),
                size: size_by_path.get(filename).copied().unwrap_or(0).max(0) as u64,
            });
        }
        let mut r = self.download_entries(
            &entries,
            &repo_dir,
            &log,
            progress_cb.as_ref(),
            cancel,
            cleanup_on_cancel,
            false,
            false,
        );
        if !pre_failed.is_empty() {
            let mut failed = pre_failed;
            failed.extend(r.failed);
            r.failed = failed;
            r.ok = false;
        }
        Ok(r)
    }

    /// 直连 URL 并发下载。Python 对位 `download_urls_parallel`
    ///（items = [{"url","filename","size","label"?}]）。
    ///
    /// fail_fast：每个文件只试一次且低速即失败，由调用方换源重试。
    pub fn download_urls_parallel(
        &self,
        items: &[Value],
        dest_root: &Path,
        log_fn: Option<LogFn>,
        progress_cb: Option<ProgressFn>,
        cancel: Option<&dyn CancelFlag>,
        fail_fast: bool,
    ) -> Result<DownloadResult, DownloadError> {
        let log: LogFn = log_fn.unwrap_or_else(|| Arc::new(|_| {}));
        fs::create_dir_all(eng_utils::to_long_path(dest_root))
            .map_err(|e| DownloadError::Net(format!("创建目录失败: {e}")))?;
        let mut entries = Vec::new();
        let mut pre_failed = Vec::new();
        for it in items {
            // Python 对位：fn = str(it.get("filename") or "")；display = str(it.get("label") or fn)
            let fname = it.get("filename").and_then(Value::as_str).unwrap_or("");
            if fname.is_empty() || !safe_relpath(fname) {
                pre_failed.push(FailedEntry {
                    file: if fname.is_empty() { "?" } else { fname }.to_string(),
                    error: "文件名不合法".to_string(),
                });
                continue;
            }
            let label = it.get("label").and_then(Value::as_str).unwrap_or("");
            entries.push(DlEntry {
                url: it
                    .get("url")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                dest: fname
                    .split('/')
                    .fold(dest_root.to_path_buf(), |p, part| p.join(part)),
                display: if label.is_empty() { fname } else { label }.to_string(),
                size: json_int_or0(it.get("size").filter(|v| truthy(v))).max(0) as u64,
            });
        }
        let total: u64 = entries.iter().map(|e| e.size).sum();
        if let Some(err) = self.disk_error(dest_root, total) {
            return Ok(DownloadResult {
                ok: false,
                downloaded: 0,
                failed: pre_failed,
                cancelled: false,
                dir: Some(abspath(dest_root).to_string_lossy().into_owned()),
                error: Some(err),
            });
        }
        log(&format!("正在下载 {} 个文件", entries.len()));
        let mut r = self.download_entries(
            &entries,
            dest_root,
            &log,
            progress_cb.as_ref(),
            cancel,
            false,
            true,
            fail_fast,
        );
        if !pre_failed.is_empty() {
            let mut failed = pre_failed;
            failed.extend(r.failed);
            r.failed = failed;
            r.ok = false;
        }
        Ok(r)
    }
}

/// dolphin PUT 搜索请求体（字段序 = Python dict 构造序）。
#[derive(Serialize)]
#[serde(rename_all = "PascalCase")]
struct MsSearchBody<'a> {
    page_size: i64,
    page_number: i64,
    name: &'a str,
    sort_by: &'a str,
    target: &'a str,
    single_criterion: Vec<Value>,
}

/// 分片进度累加器（Python 对位 `_ChunkProgress`；≥1% 或 100% 上报）。
struct ChunkProgress {
    state: Mutex<ChunkProgressState>,
}

struct ChunkProgressState {
    total: u64,
    done: u64,
    last_pct: f64,
}

impl ChunkProgress {
    fn new(total: u64, initial: u64) -> Self {
        Self {
            state: Mutex::new(ChunkProgressState {
                total,
                done: initial,
                last_pct: -1.0,
            }),
        }
    }

    fn add(&self, n: u64) -> (bool, u64) {
        let mut st = self.state.lock().expect("progress 锁");
        st.done += n;
        let pct = st.done as f64 / st.total as f64;
        let report = pct - st.last_pct >= 0.01 || st.done >= st.total;
        if report {
            st.last_pct = pct;
        }
        (report, st.done)
    }
}

/// Python 对位 `_delete_parts`。
fn delete_parts(part_paths: &[PathBuf]) {
    for p in part_paths {
        delete_quiet(p);
    }
}

/// 把从头连续的前缀段合并进 dest，供单流从断点续传。Python 对位 `_merge_prefix_into_dest`。
fn merge_prefix_into_dest(
    dest_path: &Path,
    ranges: &[(u64, u64, usize)],
    part_paths: &[PathBuf],
) -> std::io::Result<()> {
    let mut n = 0;
    for (s, e, i) in ranges {
        let seg = e - s;
        let actual = file_size_or(&part_paths[*i], 0);
        if actual == 0 || actual > seg {
            break;
        }
        n += 1;
        if actual < seg {
            break;
        }
    }
    if n == 0 {
        return Ok(());
    }
    let mut out = open_write(dest_path)?;
    for part in part_paths.iter().take(n) {
        let mut pin = fs::File::open(eng_utils::to_long_path(part))?;
        std::io::copy(&mut pin, &mut out)?;
    }
    Ok(())
}

/// 并发聚合状态（Python 对位 `agg_lock` + `dones` dict + `last` 列表）。
struct AggState {
    dones: HashMap<String, u64>,
    last_pct: f64,
}

// ═══ 并发保护：同一时刻只允许一个下载任务 ═══════════════════════

/// Python 模块级 `_dl_lock`/`_dl_cancel`/`_dl_active` 的结构对位（app 层持有一份）。
pub struct DownloadManager {
    active: Mutex<bool>,
    cancel: Arc<AtomicCancel>,
}

impl Default for DownloadManager {
    fn default() -> Self {
        Self::new()
    }
}

impl DownloadManager {
    pub fn new() -> Self {
        Self {
            active: Mutex::new(false),
            cancel: Arc::new(AtomicCancel::new()),
        }
    }

    /// Python 对位 `get_cancel_event()`。
    pub fn get_cancel_event(&self) -> Arc<AtomicCancel> {
        Arc::clone(&self.cancel)
    }

    /// 尝试占坑（Python 对位 `begin_download`，占坑同时清除取消标志）。
    pub fn begin_download(&self) -> bool {
        let mut active = self.active.lock().expect("dl_lock 锁");
        if *active {
            return false;
        }
        *active = true;
        self.cancel.reset();
        true
    }

    /// Python 对位 `end_download()`。
    pub fn end_download(&self) {
        *self.active.lock().expect("dl_lock 锁") = false;
    }

    /// Python 对位 `set_cancel()`。
    pub fn set_cancel(&self) {
        self.cancel.cancel();
    }
}

// ═══ 文件分类 ═══════════════════════════════════════════════════

/// 按文件名分类。Python 对位 `classify_files`（mmproj → gguf → other，按 name 稳定排序）。
pub fn classify_files(files: &[TreeFile]) -> ClassifiedFiles {
    let mut out = ClassifiedFiles {
        gguf: Vec::new(),
        mmproj: Vec::new(),
        other: Vec::new(),
    };
    for f in files {
        if f.file_type == "directory" {
            continue;
        }
        let name = &f.path;
        if name.is_empty() {
            continue;
        }
        let entry = ClassifiedFile {
            name: name.clone(),
            size: f.size,
        };
        // Python 对位："mmproj" in Path(name).name.lower()
        let basename = name.rsplit('/').find(|p| !p.is_empty()).unwrap_or(name);
        if basename.to_lowercase().contains("mmproj") {
            out.mmproj.push(entry);
        } else if name.to_lowercase().ends_with(".gguf") {
            out.gguf.push(entry);
        } else {
            out.other.push(entry);
        }
    }
    // Python 对位：sort(key=name) 稳定排序
    out.gguf.sort_by(|a, b| a.name.cmp(&b.name));
    out.mmproj.sort_by(|a, b| a.name.cmp(&b.name));
    out.other.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

// ═══ 便捷门面（纯字符串构造，无需 Downloader 实例） ═════════════

/// 文件下载地址（revision 空串用源默认）。Python 对位 `resolve_download_url`。
pub fn resolve_download_url(
    source: &str,
    repo_id: &str,
    filename: &str,
    revision: &str,
) -> Result<String, DownloadError> {
    let s = get_source(source)?;
    let rev = if revision.is_empty() {
        s.default_revision()
    } else {
        revision
    };
    Ok(s.file_url(repo_id, filename, rev))
}

/// 仓库页面地址。Python 对位 `repo_page_url`。
pub fn repo_page_url(source: &str, repo_id: &str) -> Result<String, DownloadError> {
    Ok(get_source(source)?.repo_page_url(repo_id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    // ═══ mock seam（Python mock.patch urlopen / Request wraps 对位） ══════

    type Handler = Box<dyn Fn(&HttpRequest) -> Result<HttpResponse, HttpSeamError> + Send + Sync>;

    struct MockHttp {
        handler: Handler,
        calls: Mutex<Vec<HttpRequest>>,
    }

    impl Http for MockHttp {
        fn urlopen(&self, req: &HttpRequest, _timeout: u64) -> Result<HttpResponse, HttpSeamError> {
            self.calls.lock().unwrap().push(req.clone());
            (self.handler)(req)
        }
    }

    /// 分块 reader（Python mock `read.side_effect=[body, OSError]` 对位）。
    struct ChunkReader {
        chunks: Vec<Result<Vec<u8>, String>>,
        pos: usize,
        off: usize,
    }

    impl ChunkReader {
        fn new(chunks: Vec<Result<Vec<u8>, String>>) -> Self {
            Self {
                chunks,
                pos: 0,
                off: 0,
            }
        }
    }

    impl Read for ChunkReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            while self.pos < self.chunks.len() {
                match &mut self.chunks[self.pos] {
                    Ok(v) => {
                        if self.off >= v.len() {
                            self.pos += 1;
                            self.off = 0;
                            continue;
                        }
                        let n = (v.len() - self.off).min(buf.len());
                        buf[..n].copy_from_slice(&v[self.off..self.off + n]);
                        self.off += n;
                        return Ok(n);
                    }
                    Err(e) => return Err(std::io::Error::other(e.clone())),
                }
            }
            Ok(0)
        }
    }

    /// Python 对位 `_resp(status, body, cl)`。
    fn resp(status: u16, body: &[u8], cl: Option<u64>) -> HttpResponse {
        HttpResponse {
            status,
            headers: vec![(
                "Content-Length".to_string(),
                cl.unwrap_or(body.len() as u64).to_string(),
            )],
            reader: Box::new(ChunkReader::new(vec![Ok(body.to_vec())])),
        }
    }

    /// Python 对位 `_json_resp(data, headers)`。
    fn json_resp(data: Value, headers: Vec<(String, String)>) -> HttpResponse {
        HttpResponse {
            status: 200,
            headers,
            reader: Box::new(ChunkReader::new(vec![Ok(
                serde_json::to_vec(&data).unwrap()
            )])),
        }
    }

    fn net_err(msg: &str) -> HttpSeamError {
        HttpSeamError::Net(msg.to_string())
    }

    /// 依次弹出预置响应（Python `urlopen side_effect=[…]` 对位）。
    fn seq_handler(items: Vec<Result<HttpResponse, HttpSeamError>>) -> Handler {
        let q = Mutex::new(items);
        Box::new(move |_req| {
            let mut q = q.lock().unwrap();
            if q.is_empty() {
                return Err(net_err("mock 响应耗尽"));
            }
            q.remove(0)
        })
    }

    /// 树请求（按 URL 片段识别）返回 tree JSON，文件请求按序弹出（Python mock.patch _fetch_sizes 对位）。
    fn tree_then_files(
        tree: Value,
        files: Vec<Result<HttpResponse, HttpSeamError>>,
        tree_marker: &'static str,
    ) -> Handler {
        let q = Mutex::new(files);
        Box::new(move |req| {
            if req.url.contains(tree_marker) {
                return Ok(json_resp(tree.clone(), vec![]));
            }
            let mut q = q.lock().unwrap();
            if q.is_empty() {
                return Err(net_err("mock 文件响应耗尽"));
            }
            q.remove(0)
        })
    }

    /// Event.wait(attempt) 语义对位：等待期间已取消 → Cancelled。
    fn mock_sleep() -> SleepFn {
        Arc::new(|cancel, _secs| {
            if cancelled_now(cancel) {
                return Err(DownloadError::Cancelled);
            }
            Ok(())
        })
    }

    fn test_dl(handler: Handler) -> (Downloader, Arc<MockHttp>) {
        let http = Arc::new(MockHttp {
            handler,
            calls: Mutex::new(Vec::new()),
        });
        let dyn_http: Arc<dyn Http> = http.clone();
        let dl = Downloader::with_http(dyn_http).with_sleep(mock_sleep());
        (dl, http)
    }

    fn log_fn(v: &Arc<Mutex<Vec<String>>>) -> LogFn {
        let v = Arc::clone(v);
        Arc::new(move |s: &str| v.lock().unwrap().push(s.to_string()))
    }

    fn event_fn(v: &Arc<Mutex<Vec<ProgressEvent>>>) -> ProgressFn {
        let v = Arc::clone(v);
        Arc::new(move |e: &ProgressEvent| v.lock().unwrap().push(e.clone()))
    }

    fn log_contains(logs: &Arc<Mutex<Vec<String>>>, needle: &str) -> bool {
        logs.lock().unwrap().iter().any(|s| s.contains(needle))
    }

    fn hf_tree(entries: &[(&str, i64)]) -> Value {
        serde_json::json!(
            entries
                .iter()
                .map(|(p, s)| serde_json::json!({"path": p, "size": s, "type": "blob"}))
                .collect::<Vec<_>>()
        )
    }

    fn ms_tree(entries: &[(&str, i64)]) -> Value {
        serde_json::json!({"Code": 200, "Data": {"Files": entries
            .iter()
            .map(|(p, s)| serde_json::json!({"Path": p, "Type": "blob", "Size": s}))
            .collect::<Vec<_>>()}})
    }

    // ═══ B 层契约：进度事件字段序 = Python dict 构造序（serde 序列化锁定） ═══

    #[test]
    fn test_progress_event_field_order() {
        let ev = ProgressEvent::Progress {
            file: "m.gguf".into(),
            done: 50,
            total: Some(100),
            pct: Some(0.5),
            idx: Some(1),
            count: Some(2),
            batch: Some(BatchInfo {
                batch_done: 150,
                batch_total: 300,
                batch_pct: 0.5,
            }),
            speed: Some(1024.0),
        };
        assert_eq!(
            serde_json::to_string(&ev).unwrap(),
            r#"{"type":"progress","file":"m.gguf","done":50,"total":100,"pct":0.5,"idx":1,"count":2,"batch_done":150,"batch_total":300,"batch_pct":0.5,"speed":1024.0}"#
        );
        let ev = ProgressEvent::Progress {
            file: "m.gguf".into(),
            done: 1,
            total: None,
            pct: None,
            idx: None,
            count: None,
            batch: None,
            speed: None,
        };
        assert_eq!(
            serde_json::to_string(&ev).unwrap(),
            r#"{"type":"progress","file":"m.gguf","done":1,"total":null,"pct":null}"#
        );
        let ev = ProgressEvent::FileStart {
            file: "m.gguf".into(),
            idx: 1,
            count: 2,
            batch: Some(BatchInfo {
                batch_done: 0,
                batch_total: 300,
                batch_pct: 0.0,
            }),
        };
        assert_eq!(
            serde_json::to_string(&ev).unwrap(),
            r#"{"type":"file_start","file":"m.gguf","idx":1,"count":2,"batch_done":0,"batch_total":300,"batch_pct":0.0}"#
        );
        let ev = ProgressEvent::FileDone {
            file: "m.gguf".into(),
            size: 100,
            idx: Some(1),
            count: Some(2),
            batch: Some(BatchInfo {
                batch_done: 150,
                batch_total: 300,
                batch_pct: 0.5,
            }),
        };
        assert_eq!(
            serde_json::to_string(&ev).unwrap(),
            r#"{"type":"file_done","file":"m.gguf","size":100,"idx":1,"count":2,"batch_done":150,"batch_total":300,"batch_pct":0.5}"#
        );
        let ev = ProgressEvent::FileSkip {
            file: "m.gguf".into(),
            size: 100,
            idx: None,
            count: None,
            batch: None,
        };
        assert_eq!(
            serde_json::to_string(&ev).unwrap(),
            r#"{"type":"file_skip","file":"m.gguf","size":100}"#
        );
    }

    // ═══ TestApiLayer（get_json 重试 / api_search_models / api_list_files / URL 构造） ═══

    #[test]
    fn test_api_layer_get_json_retry_then_success() {
        let (dl, http) = test_dl(seq_handler(vec![
            Err(net_err("reset")),
            Ok(json_resp(serde_json::json!([1, 2]), vec![])),
        ]));
        let data = dl
            .get_json(
                "http://x/api",
                Some(&[("a".to_string(), "b".to_string())]),
                None,
                None,
            )
            .unwrap();
        assert_eq!(data, serde_json::json!([1, 2]));
        assert_eq!(http.calls.lock().unwrap().len(), 2);
    }

    #[test]
    fn test_api_layer_get_json_gives_up_after_retries() {
        let (dl, http) = test_dl(Box::new(|_req| Err(net_err("reset"))));
        let r = dl.get_json("http://x/api", None, None, None);
        assert!(matches!(r, Err(DownloadError::Http(_))));
        assert_eq!(http.calls.lock().unwrap().len(), 3);
    }

    #[test]
    fn test_api_layer_search_models_params() {
        let (dl, http) = test_dl(Box::new(|_req| {
            Ok(json_resp(serde_json::json!([]), vec![]))
        }));
        dl.api_search_models("hf", "gguf", "downloads", 10, "")
            .unwrap();
        let url = http.calls.lock().unwrap().last().unwrap().url.clone();
        for frag in [
            "/api/models",
            "search=gguf",
            "sort=downloads",
            "direction=-1",
            "limit=10",
            "lastModified",
        ] {
            assert!(url.contains(frag), "url={url}");
        }
    }

    #[test]
    fn test_api_layer_search_models_cursor() {
        let link = "<https://huggingface.co/api/models?search=gguf&sort=trendingScore&cursor=abc%3D%3D>; rel=\"next\"".to_string();
        let (dl, http) = test_dl(Box::new(move |_req| {
            Ok(json_resp(
                serde_json::json!([{"id": "a/gguf"}]),
                vec![("Link".to_string(), link.clone())],
            ))
        }));
        let (data, cur) = dl
            .api_search_models("hf", "gguf", "trendingScore", 20, "xyz=")
            .unwrap();
        let ids: Vec<&str> = data
            .iter()
            .filter_map(|m| m.get("id").and_then(Value::as_str))
            .collect();
        assert_eq!(ids, ["a/gguf"]);
        assert_eq!(cur.as_deref(), Some("abc=="));
        let url = http.calls.lock().unwrap().last().unwrap().url.clone();
        assert!(url.contains("cursor=xyz%3D"));
        assert!(!url.contains("offset"));
    }

    #[test]
    fn test_api_layer_search_models_no_cursor_when_last_page() {
        let (dl, _http) = test_dl(Box::new(|_req| {
            Ok(json_resp(
                serde_json::json!([]),
                vec![("Link".to_string(), "<http://x>; rel=\"prev\"".to_string())],
            ))
        }));
        let (data, cur) = dl
            .api_search_models("hf", "gguf", "trendingScore", 20, "")
            .unwrap();
        assert!(data.is_empty());
        assert!(cur.is_none());
    }

    #[test]
    fn test_api_layer_list_files_recursive() {
        let (dl, http) = test_dl(Box::new(|_req| {
            Ok(json_resp(serde_json::json!([]), vec![]))
        }));
        dl.api_list_files("hf", "unsloth/Qwen-GGUF", "", None)
            .unwrap();
        let url = http.calls.lock().unwrap().last().unwrap().url.clone();
        assert!(url.contains("/api/models/unsloth/Qwen-GGUF/tree/main"));
        assert!(url.contains("recursive=true"));
    }

    #[test]
    fn test_api_layer_resolve_download_url() {
        let url =
            resolve_download_url("hf", "unsloth/Qwen-GGUF", "Qwen-GGUF-Q4_K_M.gguf", "").unwrap();
        assert_eq!(
            url,
            format!(
                "{}/unsloth/Qwen-GGUF/resolve/main/Qwen-GGUF-Q4_K_M.gguf",
                hf_endpoint()
            )
        );
    }

    // ═══ TestModelScopeSource（魔搭源：归一化 / 排序映射 / 页码游标 / URL 形态） ═══

    #[test]
    fn test_ms_source_search_normalize_and_cursor() {
        let data = serde_json::json!({"Code": 200, "Data": {"Model": {
            "TotalCount": 25,
            "Models": [
                {"Path": "unsloth", "Name": "Qwen3-GGUF", "Downloads": 111,
                 "Stars": 7, "LastUpdatedTime": 1749401232},
                {"Path": "", "Name": "bad"},
                {},
            ],
        }}});
        let (dl, http) = test_dl(Box::new(move |_req| Ok(json_resp(data.clone(), vec![]))));
        let (entries, cur) = dl
            .api_search_models("ms", "qwen", "downloads", 20, "")
            .unwrap();
        assert_eq!(entries.len(), 1);
        let e = &entries[0];
        assert_eq!(e["id"], "unsloth/Qwen3-GGUF");
        assert_eq!(e["downloads"], 111);
        assert_eq!(e["likes"], 7);
        let lm = e["lastModified"].as_str().unwrap();
        assert!(lm.starts_with("2025-06-08T"), "{lm}");
        assert!(lm.ends_with('Z'));
        assert_eq!(cur.as_deref(), Some("2"));
        // Python 对位：body = pj.call_args.args[1]
        let body: Value =
            serde_json::from_slice(http.calls.lock().unwrap()[0].body.as_ref().unwrap()).unwrap();
        assert_eq!(body["SortBy"], "DownloadsCount");
        assert_eq!(body["PageSize"], 20);
    }

    #[test]
    fn test_ms_source_search_last_page_no_cursor() {
        let data = serde_json::json!({"Code": 200, "Data": {"Model": {"TotalCount": 20, "Models": [
            {"Path": "a", "Name": "b"}]}}});
        let (dl, _http) = test_dl(Box::new(move |_req| Ok(json_resp(data.clone(), vec![]))));
        let (entries, cur) = dl
            .api_search_models("ms", "q", "trendingScore", 20, "")
            .unwrap();
        assert_eq!(entries.len(), 1);
        assert!(cur.is_none());
    }

    #[test]
    fn test_ms_source_search_invalid_cursor_falls_back_page1() {
        let data =
            serde_json::json!({"Code": 200, "Data": {"Model": {"TotalCount": 100, "Models": []}}});
        let (dl, http) = test_dl(Box::new(move |_req| Ok(json_resp(data.clone(), vec![]))));
        let (_, cur) = dl
            .api_search_models("ms", "q", "trendingScore", 20, "abc")
            .unwrap();
        let body: Value =
            serde_json::from_slice(http.calls.lock().unwrap()[0].body.as_ref().unwrap()).unwrap();
        assert_eq!(body["PageNumber"], 1);
        assert_eq!(cur.as_deref(), Some("2"));
    }

    #[test]
    fn test_ms_source_search_unsupported_sort_falls_back_default() {
        let data =
            serde_json::json!({"Code": 200, "Data": {"Model": {"TotalCount": 0, "Models": []}}});
        let (dl, http) = test_dl(Box::new(move |_req| Ok(json_resp(data.clone(), vec![]))));
        dl.api_search_models("ms", "q", "lastModified", 20, "")
            .unwrap();
        let body: Value =
            serde_json::from_slice(http.calls.lock().unwrap()[0].body.as_ref().unwrap()).unwrap();
        assert_eq!(body["SortBy"], "Default");
    }

    #[test]
    fn test_ms_source_search_error_raises() {
        let data =
            serde_json::json!({"Code": 10010202002i64, "Message": "参数错误", "Success": false});
        let (dl, _http) = test_dl(Box::new(move |_req| Ok(json_resp(data.clone(), vec![]))));
        match dl.api_search_models("ms", "q", "trendingScore", 20, "") {
            Err(DownloadError::Http(msg)) => assert!(msg.contains("搜索失败"), "{msg}"),
            other => panic!("期望 HttpError，实际 {other:?}"),
        }
    }

    #[test]
    fn test_ms_source_list_files_normalized_and_cached() {
        let data = serde_json::json!({"Code": 200, "Data": {"Files": [
            {"Path": "sub", "Type": "tree", "Size": 0},
            {"Path": "m.gguf", "Type": "blob", "Size": 5},
        ]}});
        let (dl, http) = test_dl(Box::new(move |_req| Ok(json_resp(data.clone(), vec![]))));
        let files = dl.api_list_files("ms", "org/repo", "", None).unwrap();
        let files_again = dl.api_list_files("ms", "org/repo", "", None).unwrap();
        assert_eq!(
            files,
            vec![
                TreeFile {
                    path: "sub".into(),
                    size: 0,
                    file_type: "directory".into()
                },
                TreeFile {
                    path: "m.gguf".into(),
                    size: 5,
                    file_type: "file".into()
                },
            ]
        );
        assert_eq!(files_again, files);
        assert_eq!(http.calls.lock().unwrap().len(), 1); // 缓存命中不发请求
        let url = http.calls.lock().unwrap()[0].url.clone();
        assert!(url.contains("/api/v1/models/org/repo/repo/files"));
    }

    #[test]
    fn test_ms_source_urls_use_master() {
        assert_eq!(
            resolve_download_url("ms", "org/repo", "f.gguf", "").unwrap(),
            format!("{}/models/org/repo/resolve/master/f.gguf", ms_endpoint())
        );
        assert_eq!(
            repo_page_url("ms", "org/repo").unwrap(),
            format!("{}/models/org/repo", ms_endpoint())
        );
    }

    #[test]
    fn test_ms_source_download_uses_master_url_and_layout() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path();
        let (dl, http) = test_dl(tree_then_files(
            ms_tree(&[("model.gguf", 10)]),
            vec![Ok(resp(200, &[b'x'; 10], Some(10)))],
            "/repo/files",
        ));
        let names = vec!["model.gguf".to_string()];
        let r = dl
            .download_files("ms", "org/repo", &names, root, None, None, None, "", false)
            .unwrap();
        assert!(r.ok);
        assert_eq!(
            std::fs::read(root.join("org").join("repo").join("model.gguf")).unwrap(),
            vec![b'x'; 10]
        );
        let expect = format!(
            "{}/models/org/repo/resolve/master/model.gguf",
            ms_endpoint()
        );
        assert!(
            http.calls
                .lock()
                .unwrap()
                .iter()
                .any(|c| c.url.contains(&expect))
        );
    }

    #[test]
    fn test_ms_source_unknown_source_rejected() {
        let (dl, http) = test_dl(Box::new(|_req| Err(net_err("不应发起请求"))));
        match dl.api_search_models("xx", "q", "trendingScore", 20, "") {
            Err(DownloadError::Http(msg)) => assert!(msg.contains("未知模型源"), "{msg}"),
            other => panic!("期望 HttpError，实际 {other:?}"),
        }
        assert!(http.calls.lock().unwrap().is_empty());
    }

    // ═══ TestClassifyFiles（gguf / mmproj / other 分类） ══════════════

    #[test]
    fn test_classify_files_classify() {
        let files = vec![
            TreeFile {
                path: "README.md".into(),
                size: 100,
                file_type: "file".into(),
            },
            TreeFile {
                path: "model-Q4_K_M.gguf".into(),
                size: 1 << 20,
                file_type: "file".into(),
            },
            TreeFile {
                path: "mmproj-Qwen-VL-f16.gguf".into(),
                size: 500,
                file_type: "file".into(),
            },
            TreeFile {
                path: "sub/dir/model.gguf".into(),
                size: 300,
                file_type: "file".into(),
            },
            TreeFile {
                path: "sub".into(),
                size: 0,
                file_type: "directory".into(),
            },
        ];
        let r = classify_files(&files);
        fn names_of(v: &[ClassifiedFile]) -> Vec<&str> {
            v.iter().map(|f| f.name.as_str()).collect()
        }
        assert_eq!(
            names_of(&r.gguf),
            ["model-Q4_K_M.gguf", "sub/dir/model.gguf"]
        );
        assert_eq!(names_of(&r.mmproj), ["mmproj-Qwen-VL-f16.gguf"]);
        assert_eq!(names_of(&r.other), ["README.md"]);
        assert_eq!(r.gguf[0].size, 1 << 20);
    }

    #[test]
    fn test_classify_files_mmproj_any_case() {
        let r = classify_files(&[TreeFile {
            path: "MMPROJ-X.gguf".into(),
            size: 0,
            file_type: "file".into(),
        }]);
        assert_eq!(
            r.mmproj.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
            ["MMPROJ-X.gguf"]
        );
        assert!(r.gguf.is_empty());
    }

    // ═══ TestDownloadFile（跳过完整 / 续传 / 从头 / 416 / 校验 / 取消 / 放弃） ═══

    /// Python 对位 `TestDownloadFile._run`。
    #[allow(clippy::too_many_arguments)]
    fn run_download_file(
        handler: Handler,
        dest: &Path,
        logs: &Arc<Mutex<Vec<String>>>,
        events: &Arc<Mutex<Vec<ProgressEvent>>>,
        cancel: Option<&dyn CancelFlag>,
        expected_size: u64,
        prefill: usize,
    ) -> (Result<(), DownloadError>, Arc<MockHttp>) {
        if prefill > 0 {
            std::fs::write(dest, vec![b'A'; prefill]).unwrap();
        }
        let (dl, http) = test_dl(handler);
        let r = dl.download_file(
            "http://x/model.gguf",
            dest,
            "model.gguf",
            &log_fn(logs),
            Some(&event_fn(events)),
            cancel,
            expected_size,
            DEFAULT_TIMEOUT,
            false,
        );
        (r, http)
    }

    #[test]
    fn test_download_file_fresh_download() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let (r, http) = run_download_file(
            Box::new(|_req| Ok(resp(200, &[b'x'; 100], Some(100)))),
            &dest,
            &logs,
            &events,
            None,
            100,
            0,
        );
        r.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), vec![b'x'; 100]);
        let calls = http.calls.lock().unwrap();
        assert!(!calls[0].headers.iter().any(|(k, _)| k == "Range"));
        drop(calls);
        assert!(log_contains(&logs, "开始下载"));
        assert!(log_contains(&logs, "下载完成"));
        assert_eq!(
            events.lock().unwrap().last().unwrap().event_type(),
            "file_done"
        );
        assert!(
            events
                .lock()
                .unwrap()
                .iter()
                .any(|e| matches!(e, ProgressEvent::Progress { pct: Some(p), .. } if *p == 1.0))
        );
    }

    #[test]
    fn test_download_file_complete_file_skipped() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let (r, http) = run_download_file(
            Box::new(|_req| Ok(resp(200, &[b'x'; 100], Some(100)))),
            &dest,
            &logs,
            &events,
            None,
            100,
            100,
        );
        r.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), vec![b'A'; 100]);
        assert!(http.calls.lock().unwrap().is_empty());
        assert!(log_contains(&logs, "已是完整文件"));
        assert_eq!(events.lock().unwrap()[0].event_type(), "file_skip");
    }

    #[test]
    fn test_download_file_resume_206() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let (r, http) = run_download_file(
            Box::new(|_req| Ok(resp(206, &[b'B'; 50], Some(50)))),
            &dest,
            &logs,
            &events,
            None,
            100,
            50,
        );
        r.unwrap();
        let mut expect = vec![b'A'; 50];
        expect.extend(vec![b'B'; 50]);
        assert_eq!(std::fs::read(&dest).unwrap(), expect);
        let calls = http.calls.lock().unwrap();
        let range = calls[0]
            .headers
            .iter()
            .find(|(k, _)| k == "Range")
            .map(|(_, v)| v.as_str());
        assert_eq!(range, Some("bytes=50-"));
        drop(calls);
        assert!(log_contains(&logs, "继续下载"));
    }

    #[test]
    fn test_download_file_range_ignored_restarts() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let (r, _http) = run_download_file(
            Box::new(|_req| Ok(resp(200, &[b'C'; 100], Some(100)))),
            &dest,
            &logs,
            &events,
            None,
            100,
            50,
        );
        r.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), vec![b'C'; 100]);
    }

    #[test]
    fn test_download_file_416_complete_when_size_unknown() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let (r, _http) = run_download_file(
            Box::new(|_req| {
                Err(HttpSeamError::Http {
                    code: 416,
                    message: "Range Not Satisfiable".to_string(),
                })
            }),
            &dest,
            &logs,
            &events,
            None,
            0,
            0,
        );
        r.unwrap();
        assert!(log_contains(&logs, "已是完整文件"));
        assert!(!dest.exists());
    }

    #[test]
    fn test_download_file_416_size_mismatch_redownloads() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let n = Mutex::new(0u32);
        let (r, _http) = run_download_file(
            Box::new(move |_req| {
                let mut c = n.lock().unwrap();
                *c += 1;
                if *c == 1 {
                    Err(HttpSeamError::Http {
                        code: 416,
                        message: "Range Not Satisfiable".to_string(),
                    })
                } else {
                    Ok(resp(200, &[b'x'; 100], Some(100)))
                }
            }),
            &dest,
            &logs,
            &events,
            None,
            100,
            50,
        );
        r.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), vec![b'x'; 100]);
    }

    #[test]
    fn test_download_file_verify_fail_redownloads() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let (r, http) = run_download_file(
            seq_handler(vec![
                Ok(resp(200, &[b'x'; 90], Some(90))),
                Ok(resp(200, &[b'x'; 100], Some(100))),
            ]),
            &dest,
            &logs,
            &events,
            None,
            100,
            0,
        );
        r.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), vec![b'x'; 100]);
        assert_eq!(http.calls.lock().unwrap().len(), 2);
        assert!(log_contains(&logs, "校验失败"));
    }

    /// 半成品响应：read 依次返回 50 字节后报错（Python `_mk` 对位）。
    fn partial_resp() -> HttpResponse {
        HttpResponse {
            status: 200,
            headers: vec![("Content-Length".to_string(), "100".to_string())],
            reader: Box::new(ChunkReader::new(vec![
                Ok(vec![b'x'; 50]),
                Err("reset".to_string()),
            ])),
        }
    }

    #[test]
    fn test_download_file_failure_keeps_partial() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let (r, _http) = run_download_file(
            Box::new(|_req| Ok(partial_resp())),
            &dest,
            &logs,
            &events,
            None,
            100,
            0,
        );
        assert!(matches!(r, Err(DownloadError::Http(_))));
        assert_eq!(std::fs::read(&dest).unwrap(), vec![b'x'; 50]); // 半成品保留供续传
    }

    #[test]
    fn test_download_file_early_eof_keeps_partial_and_resumes() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let n = Mutex::new(0u32);
        let (r, http) = run_download_file(
            Box::new(move |req| {
                let mut c = n.lock().unwrap();
                *c += 1;
                if *c == 1 {
                    // 声明 200 字节但只发 100 后正常关闭
                    Ok(resp(200, &[b'x'; 100], Some(200)))
                } else {
                    assert!(
                        req.headers
                            .iter()
                            .any(|(k, v)| k == "Range" && v == "bytes=100-")
                    );
                    Ok(resp(206, &[b'y'; 100], Some(100)))
                }
            }),
            &dest,
            &logs,
            &events,
            None,
            200,
            0,
        );
        r.unwrap();
        let mut expect = vec![b'x'; 100];
        expect.extend(vec![b'y'; 100]);
        assert_eq!(std::fs::read(&dest).unwrap(), expect);
        assert_eq!(http.calls.lock().unwrap().len(), 2);
        assert!(log_contains(&logs, "连接提前关闭"));
    }

    #[test]
    fn test_download_file_cancel_midway_deletes_partial() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let cancel = Arc::new(AtomicCancel::new());

        // 伪响应：每次 read 先置取消再返回 256 字节（Python `_read` 对位）
        struct CancelRead {
            cancel: Arc<AtomicCancel>,
        }
        impl Read for CancelRead {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.cancel.cancel();
                let n = buf.len().min(256);
                buf[..n].fill(b'z');
                Ok(n)
            }
        }
        let c = Arc::clone(&cancel);
        let (r, _http) = run_download_file(
            Box::new(move |_req| {
                Ok(HttpResponse {
                    status: 200,
                    headers: vec![("Content-Length".to_string(), "1000000".to_string())],
                    reader: Box::new(CancelRead {
                        cancel: Arc::clone(&c),
                    }),
                })
            }),
            &dest,
            &logs,
            &events,
            Some(&*cancel),
            1000000,
            0,
        );
        assert!(matches!(r, Err(DownloadError::Cancelled)));
        assert!(!dest.exists());
    }

    #[test]
    fn test_download_file_give_up_after_attempts() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let (r, _http) = run_download_file(
            Box::new(|_req| Err(net_err("reset"))),
            &dest,
            &logs,
            &events,
            None,
            0,
            0,
        );
        assert!(matches!(r, Err(DownloadError::Http(_))));
        let retries = logs
            .lock()
            .unwrap()
            .iter()
            .filter(|s| s.contains("重试"))
            .count();
        assert_eq!(retries, 2);
    }

    #[test]
    fn test_download_once_connect_timeout_fails_early() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let (dl, _http) = test_dl(Box::new(|_req| {
            std::thread::sleep(Duration::from_secs(3));
            Ok(resp(200, &[b'x'; 1], Some(1)))
        }));
        let t0 = Instant::now();
        let r = dl.download_once(
            "http://x/model.gguf",
            &dest,
            "model.gguf",
            &log_fn(&logs),
            None,
            None,
            1,
            DEFAULT_TIMEOUT,
            false,
            1,
        );
        assert!(
            matches!(&r, Err(DownloadError::Net(m)) if m.contains("建连超时（1s）")),
            "{r:?}"
        );
        assert!(t0.elapsed() < Duration::from_secs(2));
    }

    // ═══ TestChunkedDownload（合并 / 段内续传 / 中断重试 / 回退 / 降级 / 取消） ═══

    /// 4 段 × 512B（阈值调小避免真实 200MB）。
    const CHUNK_SIZE: u64 = 2048;

    fn chunk_data() -> Vec<u8> {
        (0..CHUNK_SIZE).map(|i| (i % 256) as u8).collect()
    }

    /// Python setUp 对位：CHUNK_MIN_SIZE=1024 / CHUNK_SEG_SIZE=512 / CHUNK_WORKERS=3。
    fn chunk_dl(handler: Handler) -> (Downloader, Arc<MockHttp>) {
        let (mut dl, http) = test_dl(handler);
        dl.chunk_limits = ChunkLimits {
            min_size: 1024,
            seg_size: 512,
            workers: 3,
            ..ChunkLimits::default()
        };
        (dl, http)
    }

    type Calls = Arc<Mutex<Vec<(u64, u64)>>>;

    fn parse_range(v: &str) -> Option<(u64, u64)> {
        let rest = v.strip_prefix("bytes=")?;
        let (a, b) = rest.split_once('-')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    }

    /// Python 对位 `_server`：按 Range 头切片返回并记录 (start, end)；breaker 命中时截断一半。
    fn range_server(
        data: Vec<u8>,
        breaker: Option<Arc<dyn Fn(u64) -> bool + Send + Sync>>,
    ) -> (Handler, Calls) {
        let calls: Calls = Arc::new(Mutex::new(Vec::new()));
        let handler: Handler = {
            let calls = Arc::clone(&calls);
            Box::new(move |req| {
                let range = req
                    .headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("Range"))
                    .map(|(_, v)| v.clone());
                let (s, e, status, mut body) = match range.as_deref().and_then(parse_range) {
                    Some((s, e)) => (s, e, 206u16, data[s as usize..=(e as usize)].to_vec()),
                    None => (0, data.len() as u64 - 1, 200u16, data.clone()),
                };
                calls.lock().unwrap().push((s, e));
                if let Some(br) = &breaker
                    && br(s)
                {
                    let half = body.len() / 2;
                    body.truncate(half);
                }
                let cl = body.len() as u64;
                Ok(resp(status, &body, Some(cl)))
            })
        };
        (handler, calls)
    }

    fn run_chunked(
        dl: &Downloader,
        dest: &Path,
        logs: &Arc<Mutex<Vec<String>>>,
        events: &Arc<Mutex<Vec<ProgressEvent>>>,
        cancel: Option<&dyn CancelFlag>,
    ) -> Result<(), DownloadError> {
        dl.download_file_chunked(
            "http://x/model.gguf",
            dest,
            "model.gguf",
            &log_fn(logs),
            Some(&event_fn(events)),
            cancel,
            CHUNK_SIZE,
            CHUNK_TIMEOUT,
        )
    }

    fn parts(dir: &Path, stem: &str) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(&format!("{stem}.part")))
            .collect();
        v.sort();
        v
    }

    #[test]
    fn test_chunked_full_merge() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let data = chunk_data();
        let (handler, calls) = range_server(data.clone(), None);
        let (dl, _http) = chunk_dl(handler);
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        run_chunked(&dl, &dest, &logs, &events, None).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert!(parts(td.path(), "model.gguf").is_empty());
        assert_eq!(calls.lock().unwrap().len(), 4);
        assert_eq!(
            events.lock().unwrap().last().unwrap().event_type(),
            "file_done"
        );
        assert!(
            events
                .lock()
                .unwrap()
                .iter()
                .any(|e| matches!(e, ProgressEvent::Progress { pct: Some(p), .. } if *p == 1.0))
        );
        assert!(log_contains(&logs, "分片下载完成"));
    }

    #[test]
    fn test_chunked_resume_from_existing_parts() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let data = chunk_data();
        std::fs::write(td.path().join("model.gguf.part0"), &data[..256]).unwrap(); // 半段
        std::fs::write(td.path().join("model.gguf.part1"), &data[512..1024]).unwrap(); // 完整段
        let (handler, calls) = range_server(data.clone(), None);
        let (dl, _http) = chunk_dl(handler);
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        run_chunked(&dl, &dest, &logs, &events, None).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        let c = calls.lock().unwrap();
        assert!(c.contains(&(256, 511)), "半段从断点续传: {c:?}");
        assert!(!c.contains(&(0, 511)), "不整段重下: {c:?}");
        assert!(!c.contains(&(512, 1023)), "完整段跳过: {c:?}");
    }

    #[test]
    fn test_chunked_interrupted_segment_retries_from_offset() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let data = chunk_data();
        let broken = Arc::new(Mutex::new(HashSet::new()));
        let breaker: Arc<dyn Fn(u64) -> bool + Send + Sync> = {
            let broken = Arc::clone(&broken);
            Arc::new(move |s: u64| {
                if s == 1024 {
                    let mut b = broken.lock().unwrap();
                    if !b.contains(&1024) {
                        b.insert(1024);
                        return true;
                    }
                }
                false
            })
        };
        let (handler, calls) = range_server(data.clone(), Some(breaker));
        let (dl, _http) = chunk_dl(handler);
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        run_chunked(&dl, &dest, &logs, &events, None).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        let c = calls.lock().unwrap();
        assert!(c.contains(&(1024, 1535)), "首次请求（被截断 256B）: {c:?}");
        assert!(c.contains(&(1280, 1535)), "重试从 1024+256 续传: {c:?}");
    }

    #[test]
    fn test_chunked_range_ignored_raises_fallback() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let data = chunk_data();
        let (dl, _http) = chunk_dl(Box::new(move |_req| Ok(resp(200, &data, Some(CHUNK_SIZE)))));
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let r = run_chunked(&dl, &dest, &logs, &events, None);
        assert!(matches!(r, Err(DownloadError::ChunkedFallback)));
        assert!(parts(td.path(), "model.gguf").is_empty());
        assert!(!dest.exists());
    }

    #[test]
    fn test_chunked_download_files_range_ignored_falls_back() {
        let td = tempfile::tempdir().unwrap();
        let data = chunk_data();
        let (dl, _http) = chunk_dl(tree_then_files(
            hf_tree(&[("model.gguf", CHUNK_SIZE as i64)]),
            (0..8)
                .map(|_| Ok(resp(200, &data, Some(CHUNK_SIZE))))
                .collect(),
            "/tree/",
        ));
        let logs = Arc::new(Mutex::new(Vec::new()));
        let names = vec!["model.gguf".to_string()];
        let r = dl
            .download_files(
                "hf",
                "unsloth/Qwen-GGUF",
                &names,
                td.path(),
                Some(log_fn(&logs)),
                None,
                None,
                "",
                false,
            )
            .unwrap();
        assert!(r.ok);
        assert_eq!(
            std::fs::read(
                td.path()
                    .join("unsloth")
                    .join("Qwen-GGUF")
                    .join("model.gguf")
            )
            .unwrap(),
            data
        );
        assert!(log_contains(&logs, "回退单流"));
    }

    #[test]
    fn test_chunked_failure_degrades_with_prefix_merged() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let data = chunk_data();
        std::fs::write(td.path().join("model.gguf.part0"), &data[..512]).unwrap();
        // 分片段请求一律失败；单流请求返回全量 200（对位 mock _download_file）
        let data2 = data.clone();
        let (dl, http) = chunk_dl(Box::new(move |req| {
            let range = req
                .headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("Range"))
                .map(|(_, v)| v.clone());
            match range.as_deref().and_then(parse_range) {
                Some(_) => Err(net_err("reset")),
                None => Ok(resp(200, &data2, Some(data2.len() as u64))),
            }
        }));
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        run_chunked(&dl, &dest, &logs, &events, None).unwrap();
        // 对位 df.assert_called_once + expected_size
        let calls = http.calls.lock().unwrap();
        let single: Vec<&str> = calls
            .iter()
            .filter_map(|c| {
                c.headers
                    .iter()
                    .find(|(k, _)| k == "Range")
                    .map(|(_, v)| v.as_str())
                    .filter(|v| parse_range(v).is_none())
            })
            .collect();
        assert_eq!(single, ["bytes=512-"]);
        drop(calls);
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert!(parts(td.path(), "model.gguf").is_empty());
        assert!(log_contains(&logs, "降级单流"));
    }

    #[test]
    fn test_chunked_cancel_cleans_parts() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let cancel = Arc::new(AtomicCancel::new());

        // 伪响应：首读返回 256 字节并置取消，之后报错（Python `_read` 对位）
        struct CancelThenErr {
            cancel: Arc<AtomicCancel>,
            first: bool,
        }
        impl Read for CancelThenErr {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.first {
                    return Err(std::io::Error::other("closed"));
                }
                self.first = true;
                self.cancel.cancel();
                let n = buf.len().min(256);
                buf[..n].fill(b'z');
                Ok(n)
            }
        }
        let c = Arc::clone(&cancel);
        let (dl, _http) = chunk_dl(Box::new(move |_req| {
            Ok(HttpResponse {
                status: 206,
                headers: vec![("Content-Length".to_string(), "512".to_string())],
                reader: Box::new(CancelThenErr {
                    cancel: Arc::clone(&c),
                    first: false,
                }),
            })
        }));
        let r = run_chunked(&dl, &dest, &logs, &events, Some(&*cancel));
        assert!(matches!(r, Err(DownloadError::Cancelled)));
        assert!(parts(td.path(), "model.gguf").is_empty());
        assert!(!dest.exists());
    }

    #[test]
    fn test_chunked_cancel_during_urlopen_returns_quickly() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let (blocker_tx, blocker_rx) = mpsc::channel::<()>();
        let (started_tx, started_rx) = mpsc::channel::<()>();
        // Handler 要求 Sync：Sender/Receiver 用 Mutex 包一层
        let blocker_rx = Mutex::new(blocker_rx);
        let started_tx = Mutex::new(started_tx);
        let (dl, _http) = chunk_dl(Box::new(move |_req| {
            let _ = started_tx.lock().unwrap().send(());
            let _ = blocker_rx.lock().unwrap().recv();
            Err(net_err("should be cancelled before urlopen returns"))
        }));
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let cancel = Arc::new(AtomicCancel::new());
        let (res_tx, res_rx) = mpsc::channel();
        let cancel2 = Arc::clone(&cancel);
        let t = std::thread::spawn(move || {
            let r = dl.download_file_chunked(
                "http://x/model.gguf",
                &dest,
                "model.gguf",
                &log_fn(&logs),
                Some(&event_fn(&events)),
                Some(&*cancel2),
                CHUNK_SIZE,
                CHUNK_TIMEOUT,
            );
            let _ = res_tx.send(r);
        });
        started_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("urlopen 未启动");
        std::thread::sleep(Duration::from_millis(300));
        let t0 = std::time::Instant::now();
        cancel.cancel();
        let r = res_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("取消后未退出");
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(1500),
            "cancel response too slow during urlopen: {elapsed:?}"
        );
        assert!(matches!(r, Err(DownloadError::Cancelled)));
        t.join().unwrap();
        drop(blocker_tx); // 释放残留的阻塞 urlopen 线程
    }

    #[test]
    fn test_chunked_small_file_uses_single_stream() {
        let td = tempfile::tempdir().unwrap();
        let data = chunk_data();
        let (dl, _http) = chunk_dl(tree_then_files(
            hf_tree(&[("model.gguf", 512)]),
            vec![Ok(resp(200, &data[..512], Some(512)))],
            "/tree/",
        ));
        let logs = Arc::new(Mutex::new(Vec::new()));
        let names = vec!["model.gguf".to_string()];
        let r = dl
            .download_files(
                "hf",
                "unsloth/Qwen-GGUF",
                &names,
                td.path(),
                Some(log_fn(&logs)),
                None,
                None,
                "",
                false,
            )
            .unwrap();
        assert!(r.ok);
        assert_eq!(
            std::fs::read(
                td.path()
                    .join("unsloth")
                    .join("Qwen-GGUF")
                    .join("model.gguf")
            )
            .unwrap(),
            &data[..512]
        );
        assert!(!log_contains(&logs, "分片下载"));
    }

    #[test]
    fn test_chunked_oversized_part_reset_and_redownloaded() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let data = chunk_data();
        std::fs::write(td.path().join("model.gguf.part0"), vec![b'X'; 999]).unwrap();
        let (handler, calls) = range_server(data.clone(), None);
        let (dl, _http) = chunk_dl(handler);
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        run_chunked(&dl, &dest, &logs, &events, None).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert!(
            calls.lock().unwrap().contains(&(0, 511)),
            "异常段重置后从段首重下"
        );
    }

    // ═══ TestDownloadFiles（两级目录 / 失败继续 / 取消 / 非法路径） ═══

    /// Python 对位 `TestDownloadFiles._run`。
    #[allow(clippy::too_many_arguments)]
    fn run_download_files(
        files: &[&str],
        resp_files: Vec<Result<HttpResponse, HttpSeamError>>,
        root: &Path,
        logs: &Arc<Mutex<Vec<String>>>,
        cancel: Option<&dyn CancelFlag>,
        cleanup: bool,
    ) -> DownloadResult {
        let tree: Vec<(&str, i64)> = files.iter().map(|f| (*f, 10i64)).collect();
        let (dl, _http) = test_dl(tree_then_files(hf_tree(&tree), resp_files, "/tree/"));
        let names: Vec<String> = files.iter().map(|f| f.to_string()).collect();
        dl.download_files(
            "hf",
            "unsloth/Qwen-GGUF",
            &names,
            root,
            Some(log_fn(logs)),
            None,
            cancel,
            "",
            cleanup,
        )
        .unwrap()
    }

    #[test]
    fn test_download_files_two_level_layout_and_progress_order() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path().join("models");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));
        let (dl, _http) = test_dl(tree_then_files(
            hf_tree(&[("model.gguf", 10), ("mmproj-x.gguf", 10)]),
            vec![
                Ok(resp(200, &[b'a'; 10], Some(10))),
                Ok(resp(200, &[b'b'; 10], Some(10))),
            ],
            "/tree/",
        ));
        let names = vec!["model.gguf".to_string(), "mmproj-x.gguf".to_string()];
        let event_cb = event_fn(&events);
        let r = dl
            .download_files(
                "hf",
                "unsloth/Qwen-GGUF",
                &names,
                &root,
                Some(log_fn(&logs)),
                Some(event_cb),
                None,
                "",
                false,
            )
            .unwrap();
        assert!(r.ok);
        assert_eq!(r.downloaded, 2);
        assert!(r.failed.is_empty());
        assert!(!r.cancelled);
        assert_eq!(
            std::fs::read(root.join("unsloth").join("Qwen-GGUF").join("model.gguf")).unwrap(),
            vec![b'a'; 10]
        );
        assert_eq!(
            std::fs::read(root.join("unsloth").join("Qwen-GGUF").join("mmproj-x.gguf")).unwrap(),
            vec![b'b'; 10]
        );
        let dir = r.dir.as_deref().unwrap();
        assert!(Path::new(dir).ends_with(Path::new("unsloth").join("Qwen-GGUF")));
        assert!(dir.contains(root.to_str().unwrap()));
        let evs = events.lock().unwrap();
        assert_eq!(evs.first().unwrap().event_type(), "file_start");
        assert_eq!(evs.last().unwrap().event_type(), "file_done");
        let starts: Vec<&str> = evs
            .iter()
            .filter_map(|e| match e {
                ProgressEvent::FileStart { file, .. } => Some(file.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(starts, ["model.gguf", "mmproj-x.gguf"]);
    }

    #[test]
    fn test_download_files_failure_continues_next() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path().join("models");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let r = run_download_files(
            &["model.gguf", "mmproj-x.gguf"],
            vec![
                Err(net_err("reset")),
                Err(net_err("reset")),
                Err(net_err("reset")),
                Ok(resp(200, &[b'b'; 10], Some(10))),
            ],
            &root,
            &logs,
            None,
            false,
        );
        assert!(!r.ok);
        assert_eq!(r.downloaded, 1);
        assert_eq!(r.failed.len(), 1);
        assert_eq!(r.failed[0].file, "model.gguf");
        assert!(log_contains(&logs, "失败: model.gguf"));
        assert!(
            root.join("unsloth")
                .join("Qwen-GGUF")
                .join("mmproj-x.gguf")
                .exists()
        );
    }

    /// 树请求完成后置位取消（对位 Python mock `_fetch_sizes` 绕过取消检查）。
    fn cancel_after_tree_handler(files: &[&str], cancel: &Arc<AtomicCancel>) -> Handler {
        let tree: Vec<(&str, i64)> = files.iter().map(|f| (*f, 10i64)).collect();
        let tree = hf_tree(&tree);
        let c = Arc::clone(cancel);
        Box::new(move |req| {
            if req.url.contains("/tree/") {
                c.cancel();
                return Ok(json_resp(tree.clone(), vec![]));
            }
            Ok(resp(200, &[b'a'; 10], Some(10)))
        })
    }

    #[test]
    fn test_download_files_cancel_stops_remaining() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path().join("models");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let cancel = Arc::new(AtomicCancel::new());
        let (dl, _http) = test_dl(cancel_after_tree_handler(
            &["model.gguf", "mmproj-x.gguf"],
            &cancel,
        ));
        let names: Vec<String> = vec!["model.gguf".into(), "mmproj-x.gguf".into()];
        let r = dl
            .download_files(
                "hf",
                "unsloth/Qwen-GGUF",
                &names,
                &root,
                Some(log_fn(&logs)),
                None,
                Some(&*cancel),
                "",
                false,
            )
            .unwrap();
        assert!(r.cancelled);
        assert_eq!(r.downloaded, 0);
        assert!(
            !root
                .join("unsloth")
                .join("Qwen-GGUF")
                .join("model.gguf")
                .exists()
        );
        assert!(log_contains(&logs, "已取消"));
    }

    #[test]
    fn test_download_files_cancel_with_cleanup_deletes_repo_dir() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path().join("models");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let cancel = Arc::new(AtomicCancel::new());
        let (dl, _http) = test_dl(cancel_after_tree_handler(
            &["model.gguf", "mmproj-x.gguf"],
            &cancel,
        ));
        let names: Vec<String> = vec!["model.gguf".into(), "mmproj-x.gguf".into()];
        let r = dl
            .download_files(
                "hf",
                "unsloth/Qwen-GGUF",
                &names,
                &root,
                Some(log_fn(&logs)),
                None,
                Some(&*cancel),
                "",
                true,
            )
            .unwrap();
        assert!(r.cancelled);
        assert!(!root.join("unsloth").join("Qwen-GGUF").exists());
        assert!(log_contains(&logs, "已清理"), "{:?}", logs.lock().unwrap());
    }

    #[test]
    fn test_download_files_cancel_without_cleanup_removes_partial() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path().join("models");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let cancel = Arc::new(AtomicCancel::new());
        let (dl, _http) = test_dl(cancel_after_tree_handler(
            &["model.gguf", "mmproj-x.gguf"],
            &cancel,
        ));
        let names: Vec<String> = vec!["model.gguf".into(), "mmproj-x.gguf".into()];
        let r = dl
            .download_files(
                "hf",
                "unsloth/Qwen-GGUF",
                &names,
                &root,
                Some(log_fn(&logs)),
                None,
                Some(&*cancel),
                "",
                false,
            )
            .unwrap();
        assert!(r.cancelled);
        assert!(root.join("unsloth").join("Qwen-GGUF").exists());
        assert!(
            !root
                .join("unsloth")
                .join("Qwen-GGUF")
                .join("model.gguf")
                .exists()
        );
        assert!(log_contains(&logs, "已取消"), "{:?}", logs.lock().unwrap());
    }

    #[test]
    fn test_download_files_invalid_path_rejected_without_download() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path().join("models");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let r = run_download_files(
            &["../escape.gguf", "ok.gguf"],
            vec![Ok(resp(200, &[b'a'; 10], Some(10)))],
            &root,
            &logs,
            None,
            false,
        );
        assert!(!r.ok);
        assert_eq!(r.failed[0].file, "../escape.gguf");
        assert_eq!(r.failed[0].error, "路径不合法");
        assert!(
            root.join("unsloth")
                .join("Qwen-GGUF")
                .join("ok.gguf")
                .exists()
        );
    }

    // ═══ TestDownloadUrls（直连下载 / label 显示 / 取消 / 磁盘预检） ═══

    fn run_urls(
        items: Vec<Value>,
        resp_files: Vec<Result<HttpResponse, HttpSeamError>>,
        root: &Path,
        logs: &Arc<Mutex<Vec<String>>>,
        cancel: Option<&dyn CancelFlag>,
        fail_fast: bool,
    ) -> (DownloadResult, Arc<MockHttp>) {
        let (dl, http) = test_dl(seq_handler(resp_files));
        let r = dl
            .download_urls_parallel(&items, root, Some(log_fn(logs)), None, cancel, fail_fast)
            .unwrap();
        (r, http)
    }

    #[test]
    fn test_download_urls_download_with_label() {
        let td = tempfile::tempdir().unwrap();
        let logs = Arc::new(Mutex::new(Vec::new()));
        let items = vec![serde_json::json!({
            "url": "http://x/pkg.zip", "filename": "pkg.zip",
            "size": 10, "label": "预编译"
        })];
        let (r, _http) = run_urls(
            items,
            vec![Ok(resp(200, &[b'x'; 10], Some(10)))],
            td.path(),
            &logs,
            None,
            false,
        );
        assert!(r.ok);
        assert_eq!(r.downloaded, 1);
        assert_eq!(
            std::fs::read(td.path().join("pkg.zip")).unwrap(),
            vec![b'x'; 10]
        );
        assert!(log_contains(&logs, "下载完成（预编译"));
        let l = logs.lock().unwrap();
        assert!(!l.iter().any(|s| s.starts_with("  开始下载")));
        assert!(!l.iter().any(|s| s.starts_with("  下载完成")));
        drop(l);
        assert!(td.path().join("pkg.zip").exists());
    }

    #[test]
    fn test_download_urls_resume_206() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("pkg.zip");
        std::fs::write(&dest, vec![b'A'; 5]).unwrap();
        let logs = Arc::new(Mutex::new(Vec::new()));
        let items = vec![serde_json::json!({
            "url": "http://x/pkg.zip", "filename": "pkg.zip", "size": 10
        })];
        let (r, _http) = run_urls(
            items,
            vec![Ok(resp(206, &[b'y'; 5], Some(5)))],
            td.path(),
            &logs,
            None,
            false,
        );
        assert!(r.ok);
        let mut expect = vec![b'A'; 5];
        expect.extend(vec![b'y'; 5]);
        assert_eq!(std::fs::read(&dest).unwrap(), expect);
    }

    #[test]
    fn test_download_urls_cancelled_flag() {
        let td = tempfile::tempdir().unwrap();
        let logs = Arc::new(Mutex::new(Vec::new()));
        let cancel = Arc::new(AtomicCancel::new());
        cancel.cancel();
        let items = vec![serde_json::json!({
            "url": "http://x/pkg.zip", "filename": "pkg.zip", "size": 10
        })];
        let (r, _http) = run_urls(
            items,
            vec![Ok(resp(200, &[b'x'; 10], Some(10)))],
            td.path(),
            &logs,
            Some(&*cancel),
            false,
        );
        assert!(r.cancelled);
        assert!(!td.path().join("pkg.zip").exists());
    }

    #[test]
    fn test_download_urls_disk_shortage_rejected() {
        let td = tempfile::tempdir().unwrap();
        let http = Arc::new(MockHttp {
            handler: Box::new(|_req| Err(net_err("不该发请求"))),
            calls: Mutex::new(Vec::new()),
        });
        let dl = Downloader::with_http(http)
            .with_sleep(mock_sleep())
            .with_disk_free(Arc::new(|_p| Some(5)));
        let items = vec![serde_json::json!({
            "url": "http://x/a.bin", "filename": "a.bin", "size": 1_000_000_000i64
        })];
        let r = dl
            .download_urls_parallel(&items, td.path(), None, None, None, false)
            .unwrap();
        assert!(!r.ok);
        assert!(r.error.as_deref().unwrap().contains("磁盘空间不足"));
    }

    #[test]
    fn test_download_urls_invalid_filename_rejected() {
        let td = tempfile::tempdir().unwrap();
        let logs = Arc::new(Mutex::new(Vec::new()));
        let items = vec![serde_json::json!({
            "url": "http://x/a", "filename": "../a", "size": 10
        })];
        let (r, _http) = run_urls(
            items,
            vec![Ok(resp(200, &[b'x'; 10], Some(10)))],
            td.path(),
            &logs,
            None,
            false,
        );
        assert!(!r.ok);
        assert_eq!(r.failed[0].error, "文件名不合法");
    }

    #[test]
    fn test_download_urls_fail_fast_single_attempt() {
        let td = tempfile::tempdir().unwrap();
        let logs = Arc::new(Mutex::new(Vec::new()));
        let items = vec![serde_json::json!({
            "url": "http://x/pkg.zip", "filename": "pkg.zip", "size": 10
        })];
        // fail_fast：只试一次，失败交给调用方换源
        let (r, http) = run_urls(
            items.clone(),
            vec![Err(net_err("reset"))],
            td.path(),
            &logs,
            None,
            true,
        );
        assert!(!r.ok);
        assert_eq!(http.calls.lock().unwrap().len(), 1);
        assert!(
            r.failed[0]
                .error
                .starts_with("下载失败(1次尝试后): pkg.zip"),
            "{}",
            r.failed[0].error
        );
        // 默认：沿用原有 3 次重试
        let (r, http) = run_urls(
            items,
            vec![Err(net_err("reset"))],
            td.path(),
            &logs,
            None,
            false,
        );
        assert!(!r.ok);
        assert_eq!(http.calls.lock().unwrap().len(), 3);
        assert!(
            r.failed[0]
                .error
                .starts_with("下载失败(3次尝试后): pkg.zip"),
            "{}",
            r.failed[0].error
        );
    }

    // ═══ TestConcurrencyGuard（begin/end_download 占坑） ══════════════

    #[test]
    fn test_concurrency_guard_begin_twice_rejected() {
        let mgr = DownloadManager::new();
        assert!(mgr.begin_download());
        assert!(!mgr.begin_download());
        mgr.end_download();
        assert!(mgr.begin_download());
        mgr.end_download();
    }
}
