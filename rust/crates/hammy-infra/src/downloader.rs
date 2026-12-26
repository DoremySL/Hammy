//! 模型搜索与下载（Python gui_app/models_downloader.py 对位；HTTP seam 注入、
//! 取消走 CancelFlag、单任务互斥；进度事件字段序 = Python dict 构造序）。

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use hammy_engine::similarity::{AtomicCancel, CancelFlag};
use hammy_engine::utils as eng_utils;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

// ═══ 全局配置（Python 模块级常量逐项对照，数值不得漂移） ═════════════

/// Python 对位 `HF_ENDPOINT`。
pub const HF_ENDPOINT: &str = "https://hf-mirror.com";
/// Python 对位 `MS_ENDPOINT`。
pub const MS_ENDPOINT: &str = "https://modelscope.cn";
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
pub const CHUNK_WORKERS: usize = 6;
/// Python 对位 `CHUNK_SEG_SIZE`。
pub const CHUNK_SEG_SIZE: u64 = 16 * 1024 * 1024;
/// Python 对位 `CHUNK_MAX_SEGS`。
pub const CHUNK_MAX_SEGS: usize = 512;
/// Python 对位 `CHUNK_MIN_SPLIT`。
pub const CHUNK_MIN_SPLIT: u64 = 4 * 1024 * 1024;
/// Python 对位 `MIN_SPEED`/`SPEED_WINDOW`（卡速阈值与观测窗口）。
pub const MIN_SPEED: f64 = 64.0 * 1024.0;
pub const SPEED_WINDOW: f64 = 10.0;
/// 进度节流与均速/相对看门狗参数。
pub const PROGRESS_INTERVAL: f64 = 0.2;
pub const SPEED_AVG_WINDOW: f64 = 2.5;
pub const REL_SPEED_RATIO: f64 = 0.15;
pub const REL_SPEED_CAP: f64 = 512.0 * 1024.0;
const META_FLUSH_INTERVAL: f64 = 2.0;
/// Python 对位 `CHUNK_TIMEOUT`。
pub const CHUNK_TIMEOUT: u64 = 30;

// ═══ 错误类型 ═══════════════════════════════════════════════════

/// 下载层错误（Python 异常类逐一对应；重试分组与 Python except 一致）。
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DownloadError {
    /// Python 对位 `HttpError`：HTTP 请求/解析失败（重试后仍失败）。
    #[error("{0}")]
    Http(String),
    /// 不可重试 HTTP/校验错误，直接失败不降级单流。
    #[error("{0}")]
    NonRetriable(String),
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
    /// 重定向后的最终 URL。
    pub final_url: Option<String>,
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
        Self::with_connect_timeout(DEFAULT_TIMEOUT)
    }

    pub(crate) fn with_connect_timeout(connect_secs: u64) -> Self {
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(connect_secs.max(1)))
            .pool_max_idle_per_host(CHUNK_WORKERS + 2)
            .user_agent(USER_AGENT)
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
        let final_url = Some(resp.url().as_str().to_string());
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
            final_url,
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
    pub min_split: u64,
    pub workers: usize,
    pub max_segs: usize,
}

impl Default for ChunkLimits {
    fn default() -> Self {
        Self {
            min_size: CHUNK_MIN_SIZE,
            seg_size: CHUNK_SEG_SIZE,
            min_split: CHUNK_MIN_SPLIT,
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

/// 解析 `Content-Range: bytes start-end/total|*`。
fn parse_content_range(header: &str) -> Option<(u64, u64, Option<u64>)> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?i)^\s*bytes\s+(\d+)-(\d+)/(\d+|\*)\s*$").unwrap());
    let caps = re.captures(header)?;
    let start: u64 = caps.get(1)?.as_str().parse().ok()?;
    let end: u64 = caps.get(2)?.as_str().parse().ok()?;
    if start > end {
        return None;
    }
    let total = match caps.get(3)?.as_str() {
        "*" => None,
        s => Some(s.parse().ok()?),
    };
    Some((start, end, total))
}

fn chunk_temp_paths(dest_path: &Path) -> (PathBuf, PathBuf) {
    let s = dest_path.to_string_lossy();
    (
        PathBuf::from(format!("{s}.downloading")),
        PathBuf::from(format!("{s}.downloading.meta")),
    )
}

/// 删除分片临时文件（`.downloading` 与 `.downloading.meta`）。
pub fn delete_chunk_temp(dest_path: &Path) {
    let (tmp, meta) = chunk_temp_paths(dest_path);
    let meta_tmp = PathBuf::from(format!("{}.tmp", meta.to_string_lossy()));
    delete_quiet(&tmp);
    delete_quiet(&meta);
    delete_quiet(&meta_tmp);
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

    /// 文件下载地址（对 filename 做 URL 编码保留 `/`）。
    pub fn file_url(self, repo_id: &str, filename: &str, revision: &str) -> String {
        let fname = quote_path(filename.trim_start_matches('/'));
        match self {
            Source::Hf => format!(
                "{}/{}/resolve/{}/{}",
                HF_ENDPOINT,
                quote_path(repo_id),
                quote_path(revision),
                fname
            ),
            Source::Ms => format!(
                "{}/models/{}/resolve/{}/{}",
                MS_ENDPOINT,
                quote_path(repo_id),
                quote_path(revision),
                fname
            ),
        }
    }

    /// 仓库页面地址。Python 对位 `repo_page_url`。
    pub fn repo_page_url(self, repo_id: &str) -> String {
        match self {
            Source::Hf => format!("{}/{}", HF_ENDPOINT, quote_path(repo_id)),
            Source::Ms => format!("{}/models/{}", MS_ENDPOINT, quote_path(repo_id)),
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
        self.http.urlopen(req, timeout)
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
            &format!("{}/api/models", HF_ENDPOINT),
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
            HF_ENDPOINT,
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
            let lfs_size = f
                .get("lfs")
                .and_then(|l| l.get("size"))
                .filter(|s| truthy(s));
            let size_raw = lfs_size.or_else(|| f.get("size"));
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
            &format!("{}/api/v1/dolphin/models", MS_ENDPOINT),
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
        let has_next = page.saturating_mul(limit) < total;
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
            MS_ENDPOINT,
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
        if let Some(cached) = self
            .tree_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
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
    pub fn disk_error(&self, dest_dir: &Path, need: u64) -> Option<String> {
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

    /// 在后台线程发起请求，保留 HttpSeamError（供 401/403/416 精确判定）。
    #[allow(clippy::too_many_arguments)]
    fn open_raw_with_cancel(
        &self,
        req: &HttpRequest,
        timeout: u64,
        total: Duration,
        cancel: Option<&dyn CancelFlag>,
        abort: Option<&AtomicBool>,
        connect_timeout: u64,
    ) -> Result<Option<Result<HttpResponse, HttpSeamError>>, DownloadError> {
        let (rtx, rrx) = mpsc::channel();
        let http = Arc::clone(&self.http);
        let req2 = req.clone();
        std::thread::spawn(move || {
            let _ = rtx.send(http.urlopen_total(&req2, timeout, total));
        });
        let deadline =
            (connect_timeout > 0).then(|| Instant::now() + Duration::from_secs(connect_timeout));
        loop {
            match rrx.recv_timeout(Duration::from_millis(200)) {
                Ok(r) => return Ok(Some(r)),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if cancelled_now(cancel) {
                        return Err(DownloadError::Cancelled);
                    }
                    if abort.is_some_and(|a| a.load(AtomicOrdering::Relaxed)) {
                        return Ok(None);
                    }
                    if deadline.is_some_and(|d| Instant::now() >= d) {
                        match rrx.try_recv() {
                            Ok(r) => return Ok(Some(r)),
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
        }
    }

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
        let total_dur = download_total_timeout(expected_size);
        let send_result = self
            .open_raw_with_cancel(&req, timeout, total_dur, cancel, None, connect_timeout)?
            .expect("abort=None 不返回 None");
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
        let mut last_emit: Option<Instant> = None;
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
                        let should = last_emit
                            .is_none_or(|t| now.duration_since(t).as_secs_f64() >= PROGRESS_INTERVAL)
                            || downloaded >= total;
                        if should {
                            last_emit = Some(now);
                            cb(&ProgressEvent::Progress {
                                file: filename.to_string(),
                                done: downloaded,
                                total: Some(total),
                                pct: Some(downloaded as f64 / total as f64),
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
        delete_chunk_temp(dest_path);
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

    /// 首段 Range 探测：验证 206、缓存重定向后直链与 ETag。
    #[allow(clippy::too_many_arguments)]
    fn probe_chunk_source(
        &self,
        url: &str,
        expected_size: u64,
        cancel: Option<&dyn CancelFlag>,
        filename: &str,
        timeout: u64,
        connect_timeout: u64,
        retries: u32,
    ) -> Result<(String, String), DownloadError> {
        let mut last_err: Option<DownloadError> = None;
        for attempt in 1..=retries {
            if cancelled_now(cancel) {
                return Err(DownloadError::Cancelled);
            }
            let mut headers = base_headers();
            headers.push(("Range".to_string(), "bytes=0-0".to_string()));
            let req = HttpRequest {
                url: url.to_string(),
                method: "GET".to_string(),
                headers,
                body: None,
            };
            let res = self.open_raw_with_cancel(
                &req,
                timeout,
                Duration::from_secs(timeout.max(1)),
                cancel,
                None,
                connect_timeout,
            )?;
            let send_res = res.expect("abort=None 不返回 None");
            match send_res {
                Ok(mut resp) => {
                    if resp.status == 200 {
                        return Err(DownloadError::ChunkedFallback);
                    }
                    if resp.status == 416 {
                        return Err(DownloadError::NonRetriable(format!(
                            "分片探测失败: {filename}（416，文件树大小与服务器不符）"
                        )));
                    }
                    if !retriable_http(resp.status) {
                        return Err(DownloadError::NonRetriable(format!(
                            "下载失败: {filename}（HTTP {}）",
                            resp.status
                        )));
                    }
                    if resp.status != 206 {
                        if resp.status == 408 || resp.status == 429 || resp.status >= 500 {
                            last_err = Some(DownloadError::Http(format!("HTTP {}", resp.status)));
                        } else {
                            return Err(DownloadError::ChunkedFallback);
                        }
                    } else {
                        let cr = resp
                            .header("content-range")
                            .and_then(parse_content_range);
                        if let Some((_, _, Some(total))) = cr
                            && total != expected_size
                        {
                            return Err(DownloadError::NonRetriable(format!(
                                "分片探测失败: {filename}（远端大小 {total}，预期 {expected_size}）"
                            )));
                        }
                        if cr.is_none_or(|(s, _, _)| s != 0) {
                            return Err(DownloadError::ChunkedFallback);
                        }
                        let _ = resp.read_body_cancellable(
                            cancel.unwrap_or(&AtomicCancel::new()),
                        );
                        let direct_url = resp.final_url.clone().unwrap_or_else(|| url.to_string());
                        let etag = resp
                            .header("etag")
                            .or_else(|| resp.header("last-modified"))
                            .unwrap_or("")
                            .to_string();
                        return Ok((direct_url, etag));
                    }
                }
                Err(HttpSeamError::Http { code: 416, .. }) => {
                    return Err(DownloadError::NonRetriable(format!(
                        "分片探测失败: {filename}（416，文件树大小与服务器不符）"
                    )));
                }
                Err(HttpSeamError::Http { code, .. }) if !retriable_http(code) => {
                    return Err(DownloadError::NonRetriable(format!(
                        "下载失败: {filename}（HTTP {code}）"
                    )));
                }
                Err(e) => {
                    if cancelled_now(cancel) {
                        return Err(DownloadError::Cancelled);
                    }
                    last_err = Some(seam_to_dl(e));
                }
            }
            if attempt < retries {
                self.sleep(cancel, f64::from(attempt))?;
            }
        }
        Err(DownloadError::Http(format!(
            "分片探测失败: {filename}（{}）",
            last_err.map(|e| e.to_string()).unwrap_or_default()
        )))
    }

    /// 单文件多连接分片下载：首段探测、偏移直写、动态切分与单段重试。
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
        fail_fast: bool,
    ) -> Result<(), DownloadError> {
        let lim = self.chunk_limits;
        make_parent_dirs(dest_path)?;
        if expected_size == 0 || expected_size < lim.min_size {
            return Err(DownloadError::Http(format!("分片条件不足: {filename}")));
        }

        let (tmp_path, meta_path) = chunk_temp_paths(dest_path);
        let split_min = lim.min_split.min((lim.seg_size / 2).max(1));
        let n_workers = lim
            .workers
            .min(expected_size.div_ceil(split_min).max(1) as usize);
        let connect_timeout = if fail_fast { FAIL_FAST_CONNECT_TIMEOUT } else { 0 };
        let probe_retries = if fail_fast { 1 } else { DEFAULT_RETRIES };
        let seg_retries = if fail_fast { 2 } else { DEFAULT_RETRIES };

        let mut scheduler: Option<SegmentScheduler> = None;
        let etag_ref = Mutex::new(String::new());
        let meta_lock = Mutex::new(None::<Instant>);

        let flush_meta = |sched: &SegmentScheduler, force: bool| {
            let now = Instant::now();
            let mut last = meta_lock.lock().unwrap_or_else(|e| e.into_inner());
            if !force && last.is_some_and(|t| now.duration_since(t).as_secs_f64() < META_FLUSH_INTERVAL) {
                return;
            }
            *last = Some(now);
            let etag = etag_ref.lock().unwrap_or_else(|e| e.into_inner()).clone();
            save_chunk_meta(&meta_path, expected_size, &etag, sched.snapshot());
        };

        let attempt: Result<(), DownloadError> = (|| {
            let (direct_url, etag) = self.probe_chunk_source(
                url,
                expected_size,
                cancel,
                filename,
                timeout,
                connect_timeout,
                probe_retries,
            )?;
            *etag_ref.lock().unwrap_or_else(|e| e.into_inner()) = etag.clone();
            let url_state = Mutex::new((direct_url, false));

            let segs = match load_chunk_meta(&meta_path, &tmp_path, expected_size, &etag) {
                Some(s) => s,
                None => {
                    let f = open_write(&tmp_path)
                        .map_err(|e| DownloadError::Net(format!("创建临时文件失败: {e}")))?;
                    f.set_len(expected_size)
                        .map_err(|e| DownloadError::Net(format!("预分配临时文件失败: {e}")))?;
                    drop(f);
                    let init = init_chunk_segments(expected_size, lim.seg_size, lim.max_segs);
                    let snap: Vec<[u64; 3]> =
                        init.iter().map(|s| [s.start, s.end, s.committed]).collect();
                    save_chunk_meta(&meta_path, expected_size, &etag, snap);
                    init
                }
            };
            let seg_count = segs.len();
            let sched = SegmentScheduler::new(segs, split_min);
            let tracker = ProgressTracker::new(expected_size, sched.total_done());
            scheduler = Some(sched.clone());

            log(&format!(
                "  分片下载: {filename}（{}，{seg_count} 段/{n_workers} 连接）",
                eng_utils::fmt_size(expected_size as f64)
            ));

            let abort = AtomicBool::new(false);
            let first_err: Mutex<Option<DownloadError>> = Mutex::new(None);
            let record_fatal = |exc: DownloadError| {
                let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                if g.is_none() {
                    *g = Some(exc);
                }
                abort.store(true, AtomicOrdering::Relaxed);
            };

            let refresh_url = |failed_url: &str| -> Result<String, DownloadError> {
                let mut st = url_state.lock().unwrap_or_else(|e| e.into_inner());
                if st.0 != failed_url {
                    return Ok(st.0.clone());
                }
                if st.1 {
                    return Err(DownloadError::NonRetriable(format!(
                        "下载失败: {filename}（直链刷新后仍被拒绝）"
                    )));
                }
                st.1 = true;
                let (new_url, new_etag) = self.probe_chunk_source(
                    url,
                    expected_size,
                    cancel,
                    filename,
                    timeout,
                    connect_timeout,
                    probe_retries,
                )?;
                let mut cur_etag = etag_ref.lock().unwrap_or_else(|e| e.into_inner());
                if !cur_etag.is_empty() && !new_etag.is_empty() && new_etag != *cur_etag {
                    return Err(DownloadError::NonRetriable(format!(
                        "分片校验失败: {filename}（远端文件已变更）"
                    )));
                }
                if cur_etag.is_empty() {
                    *cur_etag = new_etag;
                }
                st.0 = new_url.clone();
                Ok(new_url)
            };

            let combined_cancel = CombinedCancel { cancel, abort: &abort };
            std::thread::scope(|s| {
                for _ in 0..n_workers {
                    s.spawn(|| {
                        while !abort.load(AtomicOrdering::Relaxed) {
                            if cancelled_now(cancel) {
                                record_fatal(DownloadError::Cancelled);
                                return;
                            }
                            let Some(seg_id) = sched.acquire() else {
                                return;
                            };
                            let req_url = url_state.lock().unwrap_or_else(|e| e.into_inner()).0.clone();
                            let (req_start, req_end) = sched.request_offset(seg_id);
                            if req_start >= req_end {
                                sched.finish(seg_id);
                                continue;
                            }
                            let mut headers = base_headers();
                            headers.push((
                                "Range".to_string(),
                                format!("bytes={req_start}-{}", req_end - 1),
                            ));
                            let req = HttpRequest {
                                url: req_url.clone(),
                                method: "GET".to_string(),
                                headers,
                                body: None,
                            };
                            let open_res = self.open_raw_with_cancel(
                                &req,
                                timeout,
                                download_total_timeout(req_end - req_start),
                                cancel,
                                Some(&abort),
                                connect_timeout,
                            );
                            let seg_res: Result<bool, DownloadError> = (|| {
                                let Some(raw_res) = open_res? else {
                                    return Ok(false);
                                };
                                let mut resp = match raw_res {
                                    Ok(r) => r,
                                    Err(HttpSeamError::Http { code: 401 | 403, .. })
                                        if req_url != url =>
                                    {
                                        refresh_url(&req_url)?;
                                        sched.reset_pending(seg_id);
                                        return Ok(true);
                                    }
                                    Err(HttpSeamError::Http { code: 416, .. }) => {
                                        return Err(DownloadError::NonRetriable(format!(
                                            "分片下载失败: {filename}（416，文件树大小与服务器不符）"
                                        )));
                                    }
                                    Err(HttpSeamError::Http { code, .. })
                                        if !retriable_http(code) =>
                                    {
                                        return Err(DownloadError::NonRetriable(format!(
                                            "下载失败: {filename}（HTTP {code}）"
                                        )));
                                    }
                                    Err(e) => return Err(seam_to_dl(e)),
                                };
                                if resp.status == 200 {
                                    return Err(DownloadError::ChunkedFallback);
                                }
                                if resp.status != 206 {
                                    return Err(DownloadError::Http(format!("HTTP {}", resp.status)));
                                }
                                let cr = resp
                                    .header("content-range")
                                    .and_then(parse_content_range);
                                if let Some((_, _, Some(total))) = cr
                                    && total != expected_size
                                {
                                    return Err(DownloadError::NonRetriable(format!(
                                        "分片校验失败: {filename}（远端大小 {total}，预期 {expected_size}）"
                                    )));
                                }
                                if cr.is_none_or(|(st, _, _)| st != req_start) {
                                    return Err(DownloadError::ChunkedFallback);
                                }
                                let mut fp = open_part_rw(&tmp_path).map_err(io_to_net)?;
                                let mut buf = vec![0u8; DOWNLOAD_CHUNK];
                                let mut speed_t0: Option<Instant> = None;
                                let mut speed_n0: u64 = 0;
                                let mut seg_read: u64 = 0;
                                let mut seg_speed: f64 = 0.0;
                                loop {
                                    if abort.load(AtomicOrdering::Relaxed) {
                                        return Ok(false);
                                    }
                                    if cancelled_now(cancel) {
                                        return Err(DownloadError::Cancelled);
                                    }
                                    let n = resp
                                        .read_into_cancellable(&mut buf, Some(&combined_cancel))
                                        .map_err(|e| {
                                            if cancelled_now(cancel) {
                                                DownloadError::Cancelled
                                            } else {
                                                io_to_net(e)
                                            }
                                        })?;
                                    if n == 0 {
                                        break;
                                    }
                                    let (pos, take) = sched.claim_write(seg_id, n as u64, seg_speed);
                                    if take == 0 {
                                        break;
                                    }
                                    let write_res = fp
                                        .seek(SeekFrom::Start(pos))
                                        .and_then(|_| fp.write_all(&buf[..take as usize]));
                                    if let Err(e) = write_res {
                                        sched.rollback_claim(seg_id, take);
                                        return Err(io_to_net(e));
                                    }
                                    sched.commit_write(seg_id, take);
                                    seg_read += take;
                                    if let Some((done_val, spd_val)) = tracker.add(take)
                                        && let Some(cb) = progress_cb
                                    {
                                        cb(&ProgressEvent::Progress {
                                            file: filename.to_string(),
                                            done: done_val,
                                            total: Some(expected_size),
                                            pct: Some(done_val as f64 / expected_size as f64),
                                            idx: None,
                                            count: None,
                                            batch: None,
                                            speed: spd_val,
                                        });
                                    }
                                    flush_meta(&sched, false);
                                    if sched.is_seg_done(seg_id) {
                                        break;
                                    }
                                    let now = Instant::now();
                                    match speed_t0 {
                                        None => speed_t0 = Some(now),
                                        Some(t0) => {
                                            let dt = now.duration_since(t0).as_secs_f64();
                                            if dt >= SPEED_WINDOW {
                                                seg_speed = (seg_read - speed_n0) as f64 / dt;
                                                speed_t0 = Some(now);
                                                speed_n0 = seg_read;
                                                if fail_fast || sched.retries_of(seg_id) + 1 < seg_retries {
                                                    let avg_other = sched.other_avg_speed(seg_id);
                                                    let rel_limit = (avg_other * REL_SPEED_RATIO).min(REL_SPEED_CAP);
                                                    if seg_speed < MIN_SPEED || (avg_other > 0.0 && seg_speed < rel_limit) {
                                                        return Err(DownloadError::SegmentIncomplete(format!(
                                                            "速度过低 {}/s",
                                                            eng_utils::fmt_size(seg_speed)
                                                        )));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                if !sched.is_seg_done(seg_id) {
                                    return Err(DownloadError::SegmentIncomplete("连接提前关闭".to_string()));
                                }
                                sched.finish(seg_id);
                                flush_meta(&sched, true);
                                Ok(true)
                            })();
                            match seg_res {
                                Ok(_) => {}
                                Err(e @ (DownloadError::Cancelled
                                | DownloadError::ChunkedFallback
                                | DownloadError::NonRetriable(_))) => {
                                    record_fatal(e);
                                    return;
                                }
                                Err(e) => {
                                    if cancelled_now(cancel) {
                                        record_fatal(DownloadError::Cancelled);
                                        return;
                                    }
                                    if abort.load(AtomicOrdering::Relaxed) {
                                        return;
                                    }
                                    if !retriable(&e) {
                                        record_fatal(DownloadError::NonRetriable(format!(
                                            "下载失败: {filename}\n原因: {e}"
                                        )));
                                        return;
                                    }
                                    let (ok_retry, retries) = sched.requeue(seg_id, seg_retries);
                                    flush_meta(&sched, true);
                                    if !ok_retry {
                                        let (st, en) = sched.bounds(seg_id);
                                        record_fatal(DownloadError::Http(format!(
                                            "分片下载失败: {filename}（段 {st}-{en}: {e}）"
                                        )));
                                        return;
                                    }
                                    if let Err(ce) = self.sleep(cancel, f64::from(retries)) {
                                        record_fatal(ce);
                                        return;
                                    }
                                }
                            }
                        }
                    });
                }
            });

            if let Some(e) = first_err.lock().unwrap_or_else(|e| e.into_inner()).take() {
                return Err(e);
            }
            if !sched.all_done() || file_size_or(&tmp_path, 0) != expected_size {
                return Err(DownloadError::Http(format!("分片校验失败: {filename}")));
            }
            fs::rename(eng_utils::to_long_path(&tmp_path), eng_utils::to_long_path(dest_path))
                .map_err(io_to_net)?;
            delete_quiet(&meta_path);
            delete_quiet(&PathBuf::from(format!("{}.tmp", meta_path.to_string_lossy())));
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
            Ok(())
        })();

        let err = match attempt {
            Ok(()) => return Ok(()),
            Err(e @ (DownloadError::Cancelled
            | DownloadError::ChunkedFallback
            | DownloadError::NonRetriable(_))) => {
                delete_chunk_temp(dest_path);
                return Err(e);
            }
            Err(e) => {
                if let Some(ref sched) = scheduler {
                    flush_meta(sched, true);
                }
                if fail_fast {
                    return Err(e);
                }
                e
            }
        };

        log(&format!("  分片多次失败（{err}），降级单流: {filename}"));
        if let Some(ref sched) = scheduler
            && eng_utils::path_exists(&tmp_path)
        {
            let prefix = sched.prefix_done_end();
            if prefix > 0
                && let Ok(fh) = open_part_rw(&tmp_path)
            {
                let _ = fh.set_len(prefix);
                drop(fh);
                let _ = fs::rename(eng_utils::to_long_path(&tmp_path), eng_utils::to_long_path(dest_path));
            }
        }
        delete_chunk_temp(dest_path);
        self.download_file(
            url,
            dest_path,
            filename,
            log,
            progress_cb,
            cancel,
            expected_size,
            timeout,
            false,
        )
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

    /// 逐条目下载。Python 对位 `_download_entries`。
    #[allow(clippy::too_many_arguments)]
    fn download_entries(
        &self,
        entries: &[DlEntry],
        cleanup_dir: &Path,
        log: &LogFn,
        progress_cb: Option<&ProgressFn>,
        cancel: Option<&dyn CancelFlag>,
        cleanup_on_cancel: bool,
        fail_fast: bool,
    ) -> DownloadResult {
        let lim = self.chunk_limits;
        let mut partial_files: Vec<PathBuf> = Vec::new();
        let mut ok = 0usize;
        let mut failed: Vec<FailedEntry> = Vec::new();
        let mut cancelled = false;

        let count = entries.len();
        let batch_total: u64 = entries.iter().map(|e| e.size).sum();
        let mut batch_done: u64 = 0;
        for (i, ent) in entries.iter().enumerate() {
            let idx = i + 1;
            if cancelled_now(cancel) {
                cancelled = true;
                Self::on_cancel(&partial_files, cleanup_dir, cleanup_on_cancel, log);
                break;
            }
            let file_cb: ProgressFn = {
                let display = ent.display.clone();
                let outer = progress_cb.map(Arc::clone);
                let exp = ent.size;
                let base = batch_done;
                let st = Arc::new(Mutex::new((None::<Instant>, 0u64, 0u64)));
                Arc::new(move |ev: &ProgressEvent| {
                    let Some(cb) = &outer else { return };
                    let (done, speed) = {
                        let mut g = st.lock().unwrap_or_else(|e| e.into_inner());
                        let cur = match ev {
                            ProgressEvent::Progress { done, .. } => {
                                let c = g.2.max(*done);
                                g.2 = c;
                                c
                            }
                            ProgressEvent::FileDone { size, .. }
                            | ProgressEvent::FileSkip { size, .. } => {
                                if *size > 0 { *size } else { exp }
                            }
                            ProgressEvent::FileStart { .. } => 0,
                        };
                        let existing_speed = match ev {
                            ProgressEvent::Progress { speed, .. } => *speed,
                            _ => None,
                        };
                        let spd = match ev {
                            ProgressEvent::Progress { .. } => existing_speed.or_else(|| {
                                let now = Instant::now();
                                let v = g.0.and_then(|t0| {
                                    let dt = now.duration_since(t0).as_secs_f64();
                                    if dt > 0.0 {
                                        Some((cur as f64 - g.1 as f64).max(0.0) / dt)
                                    } else {
                                        None
                                    }
                                });
                                g.0 = Some(now);
                                g.1 = cur;
                                v
                            }),
                            _ => None,
                        };
                        (base + cur, spd)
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
                    fail_fast,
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
                            fail_fast,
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
                    if fail_fast {
                        for rem in &entries[i + 1..] {
                            failed.push(FailedEntry {
                                file: rem.display.clone(),
                                error: msg.clone(),
                            });
                        }
                        break;
                    }
                }
            }
        }

        log(&format!(
            "完成：成功 {ok} / 失败 {}{}  |  保存于 {}",
            failed.len(),
            if cancelled { " / 已取消" } else { "" },
            abspath(cleanup_dir).to_string_lossy()
        ));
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

        let size_by_path = match self.fetch_sizes(s.id(), repo_id, rev, cancel) {
            Ok(m) => m,
            Err(DownloadError::Cancelled) => {
                log("已取消下载");
                return Ok(DownloadResult {
                    ok: false,
                    downloaded: 0,
                    failed: Vec::new(),
                    cancelled: true,
                    dir: Some(abspath(&repo_dir).to_string_lossy().to_string()),
                    error: None,
                });
            }
            Err(e) => return Err(e),
        };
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
        );
        if !pre_failed.is_empty() {
            let mut failed = pre_failed;
            failed.extend(r.failed);
            r.failed = failed;
            r.ok = false;
        }
        Ok(r)
    }

    /// 直连 URL 顺序下载（大文件分片），共用一份总进度。
    pub fn download_urls(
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
        let wrapped_cb: Option<ProgressFn> = progress_cb.map(|outer| {
            Arc::new(move |ev: &ProgressEvent| {
                if !matches!(ev.event_type(), "progress" | "file_done" | "file_skip") {
                    return;
                }
                let (file, batch, speed, fallback_done, fallback_total, fallback_pct) = match ev {
                    ProgressEvent::Progress {
                        file,
                        done,
                        total,
                        pct,
                        batch,
                        speed,
                        ..
                    } => (file.clone(), *batch, *speed, *done, *total, *pct),
                    ProgressEvent::FileDone {
                        file, size, batch, ..
                    }
                    | ProgressEvent::FileSkip {
                        file, size, batch, ..
                    } => (file.clone(), *batch, None, *size, None, None),
                    ProgressEvent::FileStart { .. } => return,
                };
                let (done, total, pct) = match batch {
                    Some(b) if b.batch_total > 0 => {
                        (b.batch_done, Some(b.batch_total), Some(b.batch_pct))
                    }
                    _ => (fallback_done, fallback_total, fallback_pct),
                };
                outer(&ProgressEvent::Progress {
                    file,
                    done,
                    total,
                    pct,
                    idx: None,
                    count: None,
                    batch: None,
                    speed,
                });
            }) as ProgressFn
        });
        log(&format!("正在下载 {} 个文件", entries.len()));
        let mut r = self.download_entries(
            &entries,
            dest_root,
            &log,
            wrapped_cb.as_ref(),
            cancel,
            false,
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

struct CombinedCancel<'a> {
    cancel: Option<&'a dyn CancelFlag>,
    abort: &'a AtomicBool,
}

impl CancelFlag for CombinedCancel<'_> {
    fn is_cancelled(&self) -> bool {
        self.abort.load(AtomicOrdering::Relaxed) || self.cancel.is_some_and(|c| c.is_cancelled())
    }
    fn cancel(&self) {
        self.abort.store(true, AtomicOrdering::Relaxed);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegState {
    Pending,
    Active,
    Done,
}

#[derive(Debug, Clone)]
struct Segment {
    start: u64,
    end: u64,
    done: u64,
    committed: u64,
    retries: u32,
    state: SegState,
    speed: f64,
}

impl Segment {
    fn new(start: u64, end: u64, done: u64) -> Self {
        let state = if done >= end.saturating_sub(start) {
            SegState::Done
        } else {
            SegState::Pending
        };
        Self {
            start,
            end,
            done,
            committed: done,
            retries: 0,
            state,
            speed: 0.0,
        }
    }
}

#[derive(Clone)]
struct SegmentScheduler {
    inner: Arc<Mutex<Vec<Segment>>>,
    split_min: u64,
}

impl SegmentScheduler {
    fn new(segs: Vec<Segment>, split_min: u64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(segs)),
            split_min,
        }
    }

    fn acquire(&self) -> Option<usize> {
        let mut segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((idx, _)) = segs
            .iter()
            .enumerate()
            .filter(|(_, s)| s.state == SegState::Pending)
            .min_by_key(|(_, s)| s.start)
        {
            segs[idx].state = SegState::Active;
            segs[idx].speed = 0.0;
            return Some(idx);
        }
        let mut best: Option<(usize, u64)> = None;
        for (idx, s) in segs.iter().enumerate() {
            if s.state == SegState::Active {
                let rem = s.end.saturating_sub(s.start + s.done);
                if rem >= 2 * self.split_min && best.is_none_or(|(_, br)| rem > br) {
                    best = Some((idx, rem));
                }
            }
        }
        let (bidx, rem) = best?;
        let mid = segs[bidx].start + segs[bidx].done + rem / 2;
        let old_end = segs[bidx].end;
        segs[bidx].end = mid;
        let mut child = Segment::new(mid, old_end, 0);
        child.state = SegState::Active;
        let new_idx = segs.len();
        segs.push(child);
        Some(new_idx)
    }

    fn request_offset(&self, idx: usize) -> (u64, u64) {
        let segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let s = &segs[idx];
        (s.start + s.done, s.end)
    }

    fn claim_write(&self, idx: usize, n: u64, speed: f64) -> (u64, u64) {
        let mut segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let s = &mut segs[idx];
        s.speed = speed;
        let pos = s.start + s.done;
        let rem = s.end.saturating_sub(pos);
        let take = n.min(rem);
        s.done += take;
        (pos, take)
    }

    fn commit_write(&self, idx: usize, n: u64) {
        let mut segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        segs[idx].committed += n;
    }

    fn rollback_claim(&self, idx: usize, n: u64) {
        let mut segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let s = &mut segs[idx];
        s.done = s.committed.max(s.done.saturating_sub(n));
    }

    fn other_avg_speed(&self, idx: usize) -> f64 {
        let segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let (mut sum, mut cnt) = (0.0, 0usize);
        for (i, s) in segs.iter().enumerate() {
            if i != idx && s.state == SegState::Active && s.speed > 0.0 {
                sum += s.speed;
                cnt += 1;
            }
        }
        if cnt > 0 { sum / cnt as f64 } else { 0.0 }
    }

    fn is_seg_done(&self, idx: usize) -> bool {
        let segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let s = &segs[idx];
        s.start + s.done >= s.end
    }

    fn retries_of(&self, idx: usize) -> u32 {
        let segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        segs[idx].retries
    }

    fn bounds(&self, idx: usize) -> (u64, u64) {
        let segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (segs[idx].start, segs[idx].end)
    }

    fn reset_pending(&self, idx: usize) {
        let mut segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        segs[idx].state = SegState::Pending;
        segs[idx].speed = 0.0;
    }

    fn finish(&self, idx: usize) {
        let mut segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        segs[idx].state = SegState::Done;
        segs[idx].speed = 0.0;
    }

    fn requeue(&self, idx: usize, max_retries: u32) -> (bool, u32) {
        let mut segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let s = &mut segs[idx];
        s.speed = 0.0;
        if s.start + s.done >= s.end {
            s.state = SegState::Done;
            return (true, s.retries);
        }
        s.retries += 1;
        if s.retries >= max_retries {
            return (false, s.retries);
        }
        s.state = SegState::Pending;
        (true, s.retries)
    }

    fn snapshot(&self) -> Vec<[u64; 3]> {
        let segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<[u64; 3]> = segs.iter().map(|s| [s.start, s.end, s.committed]).collect();
        out.sort_by_key(|a| a[0]);
        out
    }

    fn total_done(&self) -> u64 {
        let segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        segs.iter().map(|s| s.committed).sum()
    }

    fn all_done(&self) -> bool {
        let segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        segs.iter().all(|s| s.committed == s.end.saturating_sub(s.start))
    }

    fn prefix_done_end(&self) -> u64 {
        let segs = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut sorted: Vec<(u64, u64, u64)> =
            segs.iter().map(|s| (s.start, s.end, s.committed)).collect();
        sorted.sort_by_key(|a| a.0);
        let mut prefix = 0u64;
        for (s, e, c) in sorted {
            if s != prefix {
                break;
            }
            prefix += c;
            if c < e.saturating_sub(s) {
                break;
            }
        }
        prefix
    }
}

fn init_chunk_segments(size: u64, seg_size: u64, max_segs: usize) -> Vec<Segment> {
    let segs = size.div_ceil(seg_size).min(max_segs as u64);
    if segs == 0 {
        return Vec::new();
    }
    let seg_len = size.div_ceil(segs);
    let mut out = Vec::new();
    for i in 0..segs {
        let s = i * seg_len;
        let e = (s + seg_len).min(size);
        if e > s {
            out.push(Segment::new(s, e, 0));
        }
    }
    out
}

#[derive(Serialize, Deserialize)]
struct ChunkMeta {
    size: u64,
    etag: String,
    segments: Vec<[u64; 3]>,
}

fn load_chunk_meta(
    meta_path: &Path,
    tmp_path: &Path,
    expected_size: u64,
    etag: &str,
) -> Option<Vec<Segment>> {
    if !eng_utils::path_exists(meta_path) || !eng_utils::path_exists(tmp_path) {
        return None;
    }
    if file_size_or(tmp_path, 0) != expected_size {
        return None;
    }
    let text = fs::read_to_string(eng_utils::to_long_path(meta_path)).ok()?;
    let data: ChunkMeta = serde_json::from_str(&text).ok()?;
    if data.size != expected_size {
        return None;
    }
    if !etag.is_empty() && !data.etag.is_empty() && data.etag != etag {
        return None;
    }
    let mut segs = Vec::with_capacity(data.segments.len());
    let mut cursor = 0u64;
    for [s, e, d] in data.segments {
        if s != cursor || e <= s || d > e - s {
            return None;
        }
        segs.push(Segment::new(s, e, d));
        cursor = e;
    }
    if cursor != expected_size {
        return None;
    }
    Some(segs)
}

fn save_chunk_meta(meta_path: &Path, expected_size: u64, etag: &str, segments: Vec<[u64; 3]>) {
    let tmp = PathBuf::from(format!("{}.tmp", meta_path.to_string_lossy()));
    let data = ChunkMeta {
        size: expected_size,
        etag: etag.to_string(),
        segments,
    };
    let Ok(bytes) = serde_json::to_vec(&data) else {
        return;
    };
    if fs::write(eng_utils::to_long_path(&tmp), bytes).is_ok() {
        let _ = fs::rename(eng_utils::to_long_path(&tmp), eng_utils::to_long_path(meta_path));
    } else {
        delete_quiet(&tmp);
    }
}

struct ProgressTracker {
    state: Mutex<ProgressTrackerState>,
}

struct ProgressTrackerState {
    total: u64,
    done: u64,
    last_emit: Option<Instant>,
    samples: VecDeque<(Instant, u64)>,
}

impl ProgressTracker {
    fn new(total: u64, initial: u64) -> Self {
        Self {
            state: Mutex::new(ProgressTrackerState {
                total,
                done: initial,
                last_emit: None,
                samples: VecDeque::new(),
            }),
        }
    }

    fn add(&self, n: u64) -> Option<(u64, Option<f64>)> {
        let now = Instant::now();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.done = st.total.min(st.done + n);
        let done = st.done;
        st.samples.push_back((now, done));
        while st.samples.len() > 2
            && now.duration_since(st.samples[0].0).as_secs_f64() > SPEED_AVG_WINDOW
        {
            st.samples.pop_front();
        }
        if st.last_emit.is_some_and(|t| now.duration_since(t).as_secs_f64() < PROGRESS_INTERVAL)
            && st.done < st.total
        {
            return None;
        }
        st.last_emit = Some(now);
        let speed = if st.samples.len() >= 2 {
            let (t0, n0) = st.samples[0];
            let dt = now.duration_since(t0).as_secs_f64();
            if dt > 0.0 {
                Some((st.done as f64 - n0 as f64).max(0.0) / dt)
            } else {
                None
            }
        } else {
            None
        };
        Some((st.done, speed))
    }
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
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active {
            return false;
        }
        *active = true;
        self.cancel.reset();
        true
    }

    /// Python 对位 `end_download()`。
    pub fn end_download(&self) {
        *self.active.lock().unwrap_or_else(|e| e.into_inner()) = false;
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

/// 仓库页面地址。Python 对位 `repo_page_url`。
pub fn repo_page_url(source: &str, repo_id: &str) -> Result<String, DownloadError> {
    Ok(get_source(source)?.repo_page_url(repo_id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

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

    struct ChunkReader {
        chunks: Vec<Result<Vec<u8>, String>>,
        pos: usize,
        off: usize,
    }

    impl ChunkReader {
        fn new(chunks: Vec<Result<Vec<u8>, String>>) -> Self {
            Self { chunks, pos: 0, off: 0 }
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

    fn resp(status: u16, body: &[u8], cl: Option<u64>) -> HttpResponse {
        HttpResponse {
            status,
            headers: vec![("Content-Length".into(), cl.unwrap_or(body.len() as u64).to_string())],
            final_url: None,
            reader: Box::new(ChunkReader::new(vec![Ok(body.to_vec())])),
        }
    }

    fn json_resp(data: Value, headers: Vec<(String, String)>) -> HttpResponse {
        HttpResponse {
            status: 200,
            headers,
            final_url: None,
            reader: Box::new(ChunkReader::new(vec![Ok(serde_json::to_vec(&data).unwrap())])),
        }
    }

    fn net_err(msg: &str) -> HttpSeamError {
        HttpSeamError::Net(msg.to_string())
    }

    fn seq_handler(items: Vec<Result<HttpResponse, HttpSeamError>>) -> Handler {
        let q = Mutex::new(items);
        Box::new(move |_| {
            let mut q = q.lock().unwrap();
            if q.is_empty() { Err(net_err("mock 响应耗尽")) } else { q.remove(0) }
        })
    }

    fn tree_then_files(tree: Value, files: Vec<Result<HttpResponse, HttpSeamError>>, marker: &'static str) -> Handler {
        let q = Mutex::new(files);
        Box::new(move |req| {
            if req.url.contains(marker) {
                return Ok(json_resp(tree.clone(), vec![]));
            }
            let mut q = q.lock().unwrap();
            if q.is_empty() { Err(net_err("mock 文件响应耗尽")) } else { q.remove(0) }
        })
    }

    fn mock_sleep() -> SleepFn {
        Arc::new(|cancel, _| {
            if cancelled_now(cancel) { Err(DownloadError::Cancelled) } else { Ok(()) }
        })
    }

    fn test_dl(handler: Handler) -> (Downloader, Arc<MockHttp>) {
        let http = Arc::new(MockHttp { handler, calls: Mutex::new(Vec::new()) });
        let dl = Downloader::with_http(http.clone()).with_sleep(mock_sleep());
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

    fn hf_tree(entries: &[(&str, i64)]) -> Value {
        serde_json::json!(entries.iter().map(|(p, s)| serde_json::json!({"path": p, "size": s, "type": "blob"})).collect::<Vec<_>>())
    }

    fn ms_tree(entries: &[(&str, i64)]) -> Value {
        serde_json::json!({"Code": 200, "Data": {"Files": entries.iter().map(|(p, s)| serde_json::json!({"Path": p, "Type": "blob", "Size": s})).collect::<Vec<_>>()}})
    }

    #[test]
    fn progress_event_json_schema() {
        let ev = ProgressEvent::Progress {
            file: "m.gguf".into(),
            done: 50,
            total: Some(100),
            pct: Some(0.5),
            idx: Some(1),
            count: Some(2),
            batch: Some(BatchInfo { batch_done: 150, batch_total: 300, batch_pct: 0.5 }),
            speed: Some(1024.0),
        };
        let v = serde_json::to_value(&ev).unwrap();
        assert_eq!((&v["type"], &v["file"], &v["done"], &v["batch_total"]),
                   (&serde_json::json!("progress"), &serde_json::json!("m.gguf"), &serde_json::json!(50), &serde_json::json!(300)));

        let skip = serde_json::to_value(ProgressEvent::FileSkip {
            file: "m.gguf".into(), size: 100, idx: None, count: None, batch: None,
        }).unwrap();
        assert_eq!(skip, serde_json::json!({"type": "file_skip", "file": "m.gguf", "size": 100}));
    }

    #[test]
    fn api_layer_retry_search_cursor_and_list() {
        let (dl, http) = test_dl(seq_handler(vec![
            Err(net_err("reset")),
            Ok(json_resp(serde_json::json!([1, 2]), vec![])),
        ]));
        assert_eq!(dl.get_json("http://x/api", Some(&[("a".into(), "b".into())]), None, None).unwrap(), serde_json::json!([1, 2]));
        assert_eq!(http.calls.lock().unwrap().len(), 2);

        let (dl_fail, http_fail) = test_dl(Box::new(|_| Err(net_err("reset"))));
        assert!(matches!(dl_fail.get_json("http://x/api", None, None, None), Err(DownloadError::Http(_))));
        assert_eq!(http_fail.calls.lock().unwrap().len(), 3);

        let link = "<https://huggingface.co/api/models?search=gguf&cursor=abc%3D%3D>; rel=\"next\"".to_string();
        let (dl_s, http_s) = test_dl(Box::new(move |_| {
            Ok(json_resp(serde_json::json!([{"id": "a/gguf"}]), vec![("Link".into(), link.clone())]))
        }));
        let (data, cur) = dl_s.api_search_models("hf", "gguf", "downloads", 10, "xyz=").unwrap();
        assert_eq!((data[0]["id"].as_str(), cur.as_deref()), (Some("a/gguf"), Some("abc==")));
        let url = &http_s.calls.lock().unwrap()[0].url;
        for frag in ["/api/models", "search=gguf", "sort=downloads", "limit=10", "cursor=xyz%3D"] {
            assert!(url.contains(frag), "url={url}");
        }

        let (dl_last, _) = test_dl(Box::new(|_| {
            Ok(json_resp(serde_json::json!([]), vec![("Link".into(), "<http://x>; rel=\"prev\"".into())]))
        }));
        assert!(dl_last.api_search_models("hf", "gguf", "trendingScore", 20, "").unwrap().1.is_none());
    }

    #[test]
    fn modelscope_search_list_cache_and_download() {
        let data = serde_json::json!({"Code": 200, "Data": {"Model": {
            "TotalCount": 25,
            "Models": [
                {"Path": "unsloth", "Name": "Qwen3-GGUF", "Downloads": 111, "Stars": 7, "LastUpdatedTime": 1749401232},
                {"Path": "", "Name": "bad"}, {},
            ],
        }}});
        let (dl, http) = test_dl(Box::new(move |_| Ok(json_resp(data.clone(), vec![]))));
        let (entries, cur) = dl.api_search_models("ms", "qwen", "downloads", 20, "").unwrap();
        assert_eq!((entries.len(), entries[0]["id"].as_str(), cur.as_deref()), (1, Some("unsloth/Qwen3-GGUF"), Some("2")));
        let body: Value = serde_json::from_slice(http.calls.lock().unwrap()[0].body.as_ref().unwrap()).unwrap();
        assert_eq!(body["SortBy"], "DownloadsCount");

        // 游标非法 / 排序回退 / 错误码 / 未知源
        let empty_page = serde_json::json!({"Code": 200, "Data": {"Model": {"TotalCount": 100, "Models": []}}});
        let (dl2, http2) = test_dl(Box::new(move |_| Ok(json_resp(empty_page.clone(), vec![]))));
        let (_, cur2) = dl2.api_search_models("ms", "q", "lastModified", 20, "abc").unwrap();
        let b2: Value = serde_json::from_slice(http2.calls.lock().unwrap()[0].body.as_ref().unwrap()).unwrap();
        assert_eq!((&b2["PageNumber"], &b2["SortBy"], cur2.as_deref()), (&serde_json::json!(1), &serde_json::json!("Default"), Some("2")));

        let err_data = serde_json::json!({"Code": 10010202002i64, "Message": "参数错误", "Success": false});
        let (dl_err, _) = test_dl(Box::new(move |_| Ok(json_resp(err_data.clone(), vec![]))));
        assert!(matches!(dl_err.api_search_models("ms", "q", "trendingScore", 20, ""), Err(DownloadError::Http(_))));
        assert!(matches!(dl_err.api_search_models("xx", "q", "trendingScore", 20, ""), Err(DownloadError::Http(_))));

        // 文件列表归一化与缓存
        let files_data = serde_json::json!({"Code": 200, "Data": {"Files": [
            {"Path": "sub", "Type": "tree", "Size": 0}, {"Path": "m.gguf", "Type": "blob", "Size": 5},
        ]}});
        let (dl_f, http_f) = test_dl(Box::new(move |_| Ok(json_resp(files_data.clone(), vec![]))));
        let f1 = dl_f.api_list_files("ms", "org/repo", "", None).unwrap();
        let f2 = dl_f.api_list_files("ms", "org/repo", "", None).unwrap();
        assert_eq!((f1.len(), f1 == f2, http_f.calls.lock().unwrap().len()), (2, true, 1));

        // 魔搭下载走 master 布局
        let td = tempfile::tempdir().unwrap();
        let (dl_ms, http_ms) = test_dl(tree_then_files(
            ms_tree(&[("model.gguf", 10)]),
            vec![Ok(resp(200, &[b'x'; 10], Some(10)))],
            "/repo/files",
        ));
        let r = dl_ms.download_files("ms", "org/repo", &["model.gguf".into()], td.path(), None, None, None, "", false).unwrap();
        assert!(r.ok && std::fs::read(td.path().join("org").join("repo").join("model.gguf")).unwrap() == vec![b'x'; 10]);
        assert!(http_ms.calls.lock().unwrap().iter().any(|c| c.url.contains("/resolve/master/model.gguf")));
    }

    #[test]
    fn classify_files_including_case_insensitive_mmproj() {
        let files = vec![
            TreeFile { path: "README.md".into(), size: 100, file_type: "file".into() },
            TreeFile { path: "model-Q4_K_M.gguf".into(), size: 1 << 20, file_type: "file".into() },
            TreeFile { path: "mmproj-Qwen-VL-f16.gguf".into(), size: 500, file_type: "file".into() },
            TreeFile { path: "MMPROJ-X.gguf".into(), size: 0, file_type: "file".into() },
            TreeFile { path: "sub/dir/model.gguf".into(), size: 300, file_type: "file".into() },
            TreeFile { path: "sub".into(), size: 0, file_type: "directory".into() },
        ];
        let r = classify_files(&files);
        fn names(v: &[ClassifiedFile]) -> Vec<&str> {
            v.iter().map(|f| f.name.as_str()).collect()
        }
        assert_eq!(names(&r.gguf), ["model-Q4_K_M.gguf", "sub/dir/model.gguf"]);
        assert_eq!(names(&r.mmproj), ["MMPROJ-X.gguf", "mmproj-Qwen-VL-f16.gguf"]);
        assert_eq!(names(&r.other), ["README.md"]);
    }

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
            "http://x/model.gguf", dest, "model.gguf",
            &log_fn(logs), Some(&event_fn(events)), cancel, expected_size, DEFAULT_TIMEOUT, false,
        );
        (r, http)
    }

    #[test]
    fn download_file_fresh_skip_resume_and_restart() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));

        let (r, http) = run_download_file(Box::new(|_| Ok(resp(200, &[b'x'; 100], Some(100)))), &dest, &logs, &events, None, 100, 0);
        r.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), vec![b'x'; 100]);
        assert!(!http.calls.lock().unwrap()[0].headers.iter().any(|(k, _)| k == "Range"));
        assert_eq!(events.lock().unwrap().last().unwrap().event_type(), "file_done");

        // 已完整 → 跳过不发请求
        events.lock().unwrap().clear();
        let (r2, http2) = run_download_file(Box::new(|_| Ok(resp(200, &[b'z'; 100], Some(100)))), &dest, &logs, &events, None, 100, 100);
        r2.unwrap();
        assert!(http2.calls.lock().unwrap().is_empty());
        assert_eq!(events.lock().unwrap()[0].event_type(), "file_skip");

        // 206 续传
        let (r3, http3) = run_download_file(Box::new(|_| Ok(resp(206, &[b'B'; 50], Some(50)))), &dest, &logs, &events, None, 100, 50);
        r3.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), [vec![b'A'; 50], vec![b'B'; 50]].concat());
        assert!(http3.calls.lock().unwrap()[0].headers.iter().any(|(k, v)| k == "Range" && v == "bytes=50-"));

        // 忽略 Range 返回 200 → 从头覆盖
        let (r4, _) = run_download_file(Box::new(|_| Ok(resp(200, &[b'C'; 100], Some(100)))), &dest, &logs, &events, None, 100, 50);
        r4.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), vec![b'C'; 100]);
    }

    #[test]
    fn download_file_416_verify_fail_and_early_eof() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));

        let err416 = || Err(HttpSeamError::Http { code: 416, message: "Range Not Satisfiable".into() });
        run_download_file(Box::new(move |_| err416()), &dest, &logs, &events, None, 0, 0).0.unwrap();

        run_download_file(seq_handler(vec![err416(), Ok(resp(200, &[b'x'; 100], Some(100)))]), &dest, &logs, &events, None, 100, 50).0.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), vec![b'x'; 100]);

        // 大小校验失败重下
        let _ = std::fs::remove_file(&dest);
        let (rv, hv) = run_download_file(
            seq_handler(vec![Ok(resp(200, &[b'x'; 90], Some(90))), Ok(resp(200, &[b'x'; 100], Some(100)))]),
            &dest, &logs, &events, None, 100, 0,
        );
        rv.unwrap();
        assert_eq!((std::fs::read(&dest).unwrap().len(), hv.calls.lock().unwrap().len()), (100, 2));

        // 提前 EOF 保留断点并续传
        let _ = std::fs::remove_file(&dest);
        let n = Mutex::new(0u32);
        let (re, he) = run_download_file(
            Box::new(move |req| {
                let mut c = n.lock().unwrap();
                *c += 1;
                if *c == 1 {
                    Ok(resp(200, &[b'x'; 100], Some(200)))
                } else {
                    assert!(req.headers.iter().any(|(k, v)| k == "Range" && v == "bytes=100-"));
                    Ok(resp(206, &[b'y'; 100], Some(100)))
                }
            }),
            &dest, &logs, &events, None, 200, 0,
        );
        re.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), [vec![b'x'; 100], vec![b'y'; 100]].concat());
        assert_eq!(he.calls.lock().unwrap().len(), 2);
    }

    #[test]
    fn download_file_partial_keep_cancel_delete_and_connect_timeout() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));

        let (r, http) = run_download_file(
            Box::new(|_| Ok(HttpResponse {
                status: 200,
                headers: vec![("Content-Length".into(), "100".into())],
                final_url: None,
                reader: Box::new(ChunkReader::new(vec![Ok(vec![b'x'; 50]), Err("reset".into())])),
            })),
            &dest, &logs, &events, None, 100, 0,
        );
        assert!(matches!(r, Err(DownloadError::Http(_))));
        assert_eq!((std::fs::read(&dest).unwrap().len(), http.calls.lock().unwrap().len()), (50, 3));

        // 取消清理半成品
        let _ = std::fs::remove_file(&dest);
        let cancel = Arc::new(AtomicCancel::new());
        struct CancelRead(Arc<AtomicCancel>);
        impl Read for CancelRead {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.0.cancel();
                let n = buf.len().min(256);
                buf[..n].fill(b'z');
                Ok(n)
            }
        }
        let c = Arc::clone(&cancel);
        let (rc, _) = run_download_file(
            Box::new(move |_| Ok(HttpResponse {
                status: 200,
                headers: vec![("Content-Length".into(), "1000000".into())],
                final_url: None,
                reader: Box::new(CancelRead(Arc::clone(&c))),
            })),
            &dest, &logs, &events, Some(&*cancel), 1000000, 0,
        );
        assert!(matches!(rc, Err(DownloadError::Cancelled)) && !dest.exists());

        // 建连超时早失败
        let (dl_to, _) = test_dl(Box::new(|_| {
            std::thread::sleep(Duration::from_secs(3));
            Ok(resp(200, &[b'x'; 1], Some(1)))
        }));
        let t0 = Instant::now();
        let rto = dl_to.download_once("http://x/m", &dest, "m", &log_fn(&logs), None, None, 1, DEFAULT_TIMEOUT, false, 1);
        assert!(matches!(rto, Err(DownloadError::Net(_))) && t0.elapsed() < Duration::from_secs(2));
    }

    const CHUNK_SIZE: u64 = 2048;

    fn chunk_data() -> Vec<u8> {
        (0..CHUNK_SIZE).map(|i| (i % 256) as u8).collect()
    }

    fn chunk_dl(handler: Handler) -> (Downloader, Arc<MockHttp>) {
        let (mut dl, http) = test_dl(handler);
        dl.chunk_limits = ChunkLimits { min_size: 1024, seg_size: 512, min_split: 128, workers: 3, max_segs: 512 };
        (dl, http)
    }

    type Calls = Arc<Mutex<Vec<(u64, u64)>>>;

    fn parse_range(v: &str) -> Option<(u64, u64)> {
        let (a, b) = v.strip_prefix("bytes=")?.split_once('-')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    }

    fn range_resp(data: &[u8], s: u64, e: u64, total: u64, etag: &str, final_url: Option<String>) -> HttpResponse {
        HttpResponse {
            status: 206,
            headers: vec![
                ("Content-Range".into(), format!("bytes {s}-{e}/{total}")),
                ("Content-Length".into(), data.len().to_string()),
                ("ETag".into(), etag.to_string()),
            ],
            final_url,
            reader: Box::new(ChunkReader::new(vec![Ok(data.to_vec())])),
        }
    }

    fn range_server(data: Vec<u8>, etag: &'static str, breaker: Option<Arc<dyn Fn(u64, u64) -> bool + Send + Sync>>) -> (Handler, Calls) {
        let calls: Calls = Arc::new(Mutex::new(Vec::new()));
        let calls2 = Arc::clone(&calls);
        let total = data.len() as u64;
        let handler: Handler = Box::new(move |req| {
            let range = req.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("Range")).map(|(_, v)| v.clone());
            let (s, e) = match range.as_deref().and_then(parse_range) {
                Some(r) => r,
                None => return Ok(resp(200, &data, Some(total))),
            };
            calls2.lock().unwrap().push((s, e));
            let mut body = data[s as usize..=(e as usize)].to_vec();
            if let Some(br) = &breaker && br(s, e) {
                body.truncate(body.len() / 2);
            }
            Ok(range_resp(&body, s, e, total, etag, None))
        });
        (handler, calls)
    }

    fn run_chunked(dl: &Downloader, dest: &Path, logs: &Arc<Mutex<Vec<String>>>, events: &Arc<Mutex<Vec<ProgressEvent>>>, cancel: Option<&dyn CancelFlag>, fail_fast: bool) -> Result<(), DownloadError> {
        dl.download_file_chunked("http://x/model.gguf", dest, "model.gguf", &log_fn(logs), Some(&event_fn(events)), cancel, CHUNK_SIZE, CHUNK_TIMEOUT, fail_fast)
    }

    fn temps(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir).unwrap().flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".downloading") || n.contains(".part")).collect();
        v.sort();
        v
    }

    #[test]
    fn chunked_meta_resume_etag_reset_and_empty_etag() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let data = chunk_data();
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));

        let (h1, _) = range_server(data.clone(), "\"v1\"", None);
        run_chunked(&chunk_dl(h1).0, &dest, &logs, &events, None, false).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert!(temps(td.path()).is_empty());
        assert_eq!(events.lock().unwrap().last().unwrap().event_type(), "file_done");

        // 从 .downloading.meta 续传
        let _ = std::fs::remove_file(&dest);
        let (tmp, meta) = chunk_temp_paths(&dest);
        let mut init_buf = vec![0u8; CHUNK_SIZE as usize];
        init_buf[..768].copy_from_slice(&data[..768]);
        std::fs::write(&tmp, &init_buf).unwrap();
        save_chunk_meta(&meta, CHUNK_SIZE, "\"v1\"", vec![[0, 512, 512], [512, 1024, 256], [1024, 1536, 0], [1536, 2048, 0]]);
        let (h2, c2) = range_server(data.clone(), "\"v1\"", None);
        run_chunked(&chunk_dl(h2).0, &dest, &logs, &events, None, false).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        let calls = c2.lock().unwrap();
        assert!(calls.contains(&(768, 1023)) && !calls.contains(&(0, 511)));

        // ETag 变更重置
        let _ = std::fs::remove_file(&dest);
        std::fs::write(&tmp, vec![0xffu8; CHUNK_SIZE as usize]).unwrap();
        save_chunk_meta(&meta, CHUNK_SIZE, "\"old\"", vec![[0, 512, 512], [512, 1024, 512], [1024, 1536, 0], [1536, 2048, 0]]);
        let (h3, c3) = range_server(data.clone(), "\"new\"", None);
        run_chunked(&chunk_dl(h3).0, &dest, &logs, &events, None, false).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert!(c3.lock().unwrap().contains(&(0, 511)));

        // 保存 ETag 为空时仍可跨源续传
        std::fs::write(&tmp, vec![0u8; CHUNK_SIZE as usize]).unwrap();
        save_chunk_meta(&meta, CHUNK_SIZE, "", vec![[0, 1024, 512], [1024, CHUNK_SIZE, 0]]);
        assert!(load_chunk_meta(&meta, &tmp, CHUNK_SIZE, "\"v1\"").is_some());
        save_chunk_meta(&meta, CHUNK_SIZE, "\"v2\"", vec![[0, 1024, 512], [1024, CHUNK_SIZE, 0]]);
        assert!(load_chunk_meta(&meta, &tmp, CHUNK_SIZE, "\"v1\"").is_none());
    }

    #[test]
    fn chunked_redirect_cache_403_refresh_and_non_retriable() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let data = chunk_data();
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));

        let cdn_ver = Arc::new(Mutex::new(1u32));
        let cv = Arc::clone(&cdn_ver);
        let d = data.clone();
        let (dl, http) = chunk_dl(Box::new(move |req| {
            let rng = req.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("Range")).map(|(_, v)| v.as_str()).unwrap_or("");
            if req.url == "http://x/model.gguf" {
                let v = *cv.lock().unwrap();
                return Ok(range_resp(&d[..1], 0, 0, CHUNK_SIZE, "\"v1\"", Some(format!("http://cdn/v{v}/model.gguf"))));
            }
            if req.url == "http://cdn/v1/model.gguf" {
                *cv.lock().unwrap() = 2;
                return Err(HttpSeamError::Http { code: 403, message: "Forbidden".into() });
            }
            let (s, e) = parse_range(rng).unwrap();
            Ok(range_resp(&d[s as usize..=e as usize], s, e, CHUNK_SIZE, "\"v1\"", None))
        }));
        run_chunked(&dl, &dest, &logs, &events, None, false).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert!(http.calls.lock().unwrap().iter().any(|c| c.url == "http://cdn/v2/model.gguf"));

        // 404/416 直接 NonRetriable，不降级单流
        for code in [404u16, 416u16] {
            let _ = std::fs::remove_file(&dest);
            let (dl_nr, http_nr) = chunk_dl(Box::new(move |_| Err(HttpSeamError::Http { code, message: "err".into() })));
            let r = run_chunked(&dl_nr, &dest, &logs, &events, None, false);
            assert!(matches!(r, Err(DownloadError::NonRetriable(_))));
            assert_eq!(http_nr.calls.lock().unwrap().len(), 1);
            assert!(temps(td.path()).is_empty());
        }
    }

    #[test]
    fn chunked_interrupted_retry_range_fallback_degrade_and_fail_fast() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let data = chunk_data();
        let logs = Arc::new(Mutex::new(Vec::new()));
        let events = Arc::new(Mutex::new(Vec::new()));

        // 段中断后从偏移续传
        let broken = Arc::new(Mutex::new(HashSet::new()));
        let br = Arc::clone(&broken);
        let (h, calls) = range_server(data.clone(), "\"v1\"", Some(Arc::new(move |s, _| s == 1024 && br.lock().unwrap().insert(1024))));
        run_chunked(&chunk_dl(h).0, &dest, &logs, &events, None, false).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert!(calls.lock().unwrap().contains(&(1280, 1535)));

        // Range 被忽略（探测返回 200）→ 回退单流成功
        let d2 = data.clone();
        let (dl_fb, _) = chunk_dl(tree_then_files(
            hf_tree(&[("model.gguf", CHUNK_SIZE as i64)]),
            (0..4).map(|_| Ok(resp(200, &d2, Some(CHUNK_SIZE)))).collect(),
            "/tree/",
        ));
        let r_fb = dl_fb.download_files("hf", "u/q", &["model.gguf".into()], td.path(), Some(log_fn(&logs)), None, None, "", false).unwrap();
        assert!(r_fb.ok && std::fs::read(td.path().join("u").join("q").join("model.gguf")).unwrap() == data);

        // fail_fast 失败保留 .downloading 与 .meta，不降级单流
        let _ = std::fs::remove_file(&dest);
        let (tmp, meta) = chunk_temp_paths(&dest);
        let d_ff = data.clone();
        let (dl_ff, http_ff) = chunk_dl(Box::new(move |req| {
            let rng = req.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("Range")).map(|(_, v)| v.as_str()).unwrap_or("");
            if rng == "bytes=0-0" {
                return Ok(range_resp(&d_ff[..1], 0, 0, CHUNK_SIZE, "\"v1\"", None));
            }
            Err(HttpSeamError::Http { code: 503, message: "busy".into() })
        }));
        assert!(matches!(run_chunked(&dl_ff, &dest, &logs, &events, None, true), Err(DownloadError::Http(_))));
        assert!(tmp.exists() && meta.exists() && !dest.exists());
        assert!(!http_ff.calls.lock().unwrap().iter().any(|c| !c.headers.iter().any(|(k, _)| k == "Range")));

        // 普通模式失败 → 前缀零拷贝移交并降级单流续传
        let _ = std::fs::remove_file(&dest);
        let mut init_buf = vec![0u8; CHUNK_SIZE as usize];
        init_buf[..512].copy_from_slice(&data[..512]);
        std::fs::write(&tmp, &init_buf).unwrap();
        save_chunk_meta(&meta, CHUNK_SIZE, "\"v1\"", vec![[0, 512, 512], [512, 1024, 0], [1024, 1536, 0], [1536, 2048, 0]]);
        let d3 = data.clone();
        let (dl_deg, http_deg) = chunk_dl(Box::new(move |req| {
            let rng = req.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("Range")).map(|(_, v)| v.as_str()).unwrap_or("");
            if rng == "bytes=0-0" {
                return Ok(range_resp(&d3[..1], 0, 0, CHUNK_SIZE, "\"v1\"", None));
            }
            if rng.starts_with("bytes=512-") && rng.ends_with('-') {
                return Ok(range_resp(&d3[512..], 512, CHUNK_SIZE - 1, CHUNK_SIZE, "\"v1\"", None));
            }
            Err(net_err("reset"))
        }));
        run_chunked(&dl_deg, &dest, &logs, &events, None, false).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert!(temps(td.path()).is_empty());
        assert!(http_deg.calls.lock().unwrap().iter().any(|c| c.headers.iter().any(|(k, v)| k == "Range" && v == "bytes=512-")));
    }

    #[test]
    fn chunked_cancel_cleans_temp_and_exits_fast() {
        let td = tempfile::tempdir().unwrap();
        let dest = td.path().join("model.gguf");
        let logs = Arc::new(Mutex::new(Vec::new()));

        let (blocker_tx, blocker_rx) = mpsc::channel::<()>();
        let (started_tx, started_rx) = mpsc::channel::<()>();
        let blocker_rx = Mutex::new(blocker_rx);
        let started_tx = Mutex::new(started_tx);
        let (dl2, _) = chunk_dl(Box::new(move |_| {
            let _ = started_tx.lock().unwrap().send(());
            let _ = blocker_rx.lock().unwrap().recv();
            Err(net_err("cancelled"))
        }));
        let cancel2 = Arc::new(AtomicCancel::new());
        let c2 = Arc::clone(&cancel2);
        let dest2 = dest.clone();
        let (res_tx, res_rx) = mpsc::channel();
        let t = std::thread::spawn(move || {
            let _ = res_tx.send(dl2.download_file_chunked("http://x/m", &dest2, "m", &log_fn(&logs), None, Some(&*c2), CHUNK_SIZE, CHUNK_TIMEOUT, false));
        });
        started_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        let t0 = Instant::now();
        cancel2.cancel();
        let r = res_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        assert!(matches!(r, Err(DownloadError::Cancelled)) && t0.elapsed() < Duration::from_millis(1500));
        assert!(temps(td.path()).is_empty() && !dest.exists());
        t.join().unwrap();
        drop(blocker_tx);
    }

    #[test]
    fn download_files_layout_failure_cancel_and_path_traversal() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path().join("models");
        let events = Arc::new(Mutex::new(Vec::new()));
        let (dl, _) = test_dl(tree_then_files(
            hf_tree(&[("model.gguf", 10), ("mmproj-x.gguf", 10)]),
            vec![Ok(resp(200, &[b'a'; 10], Some(10))), Ok(resp(200, &[b'b'; 10], Some(10)))],
            "/tree/",
        ));
        let r = dl.download_files("hf", "unsloth/Qwen-GGUF", &["model.gguf".into(), "mmproj-x.gguf".into()], &root, None, Some(event_fn(&events)), None, "", false).unwrap();
        assert!(r.ok && r.downloaded == 2);
        assert_eq!(std::fs::read(root.join("unsloth").join("Qwen-GGUF").join("model.gguf")).unwrap(), vec![b'a'; 10]);
        assert_eq!(events.lock().unwrap().first().unwrap().event_type(), "file_start");
        assert_eq!(events.lock().unwrap().last().unwrap().event_type(), "file_done");

        // 单文件失败继续后续 + 拒绝 ../ 路径穿越
        let root2 = td.path().join("m2");
        let (dl2, _) = test_dl(tree_then_files(
            hf_tree(&[("../escape.gguf", 10), ("bad.gguf", 10), ("ok.gguf", 10)]),
            vec![Err(net_err("r")), Err(net_err("r")), Err(net_err("r")), Ok(resp(200, &[b'b'; 10], Some(10)))],
            "/tree/",
        ));
        let r2 = dl2.download_files("hf", "u/q", &["../escape.gguf".into(), "bad.gguf".into(), "ok.gguf".into()], &root2, None, None, None, "", false).unwrap();
        assert!(!r2.ok && r2.downloaded == 1 && r2.failed.len() == 2);
        assert_eq!((r2.failed[0].file.as_str(), r2.failed[0].error.as_str()), ("../escape.gguf", "路径不合法"));
        assert!(root2.join("u").join("q").join("ok.gguf").exists());

        // 取消（保留目录 vs cleanup 删除目录）
        for cleanup in [false, true] {
            let rdir = td.path().join(if cleanup { "mc1" } else { "mc0" });
            let cancel = Arc::new(AtomicCancel::new());
            let c = Arc::clone(&cancel);
            let tree = hf_tree(&[("model.gguf", 10)]);
            let (dlc, _) = test_dl(Box::new(move |req| {
                if req.url.contains("/tree/") {
                    c.cancel();
                    return Ok(json_resp(tree.clone(), vec![]));
                }
                Ok(resp(200, &[b'a'; 10], Some(10)))
            }));
            let rc = dlc.download_files("hf", "u/q", &["model.gguf".into()], &rdir, None, None, Some(&*cancel), "", cleanup).unwrap();
            assert!(rc.cancelled && rc.downloaded == 0);
            assert_eq!(rdir.join("u").join("q").exists(), !cleanup);
        }
    }

    #[test]
    fn download_urls_chunked_guards_and_fail_fast() {
        let td = tempfile::tempdir().unwrap();
        // 磁盘不足拒绝
        let dl_disk = Downloader::with_http(Arc::new(MockHttp {
            handler: Box::new(|_| Err(net_err("不应发请求"))),
            calls: Mutex::new(Vec::new()),
        }))
        .with_sleep(mock_sleep())
        .with_disk_free(Arc::new(|_| Some(5)));
        let r_disk = dl_disk.download_urls(
            &[serde_json::json!({"url": "http://x/a", "filename": "a.bin", "size": 1_000_000_000i64})],
            td.path(), None, None, None, false,
        ).unwrap();
        assert!(!r_disk.ok && r_disk.error.as_deref().unwrap().contains("磁盘空间不足"));

        // 非法文件名拒绝
        let (dl_bad, _) = test_dl(seq_handler(vec![]));
        let r_bad = dl_bad.download_urls(
            &[serde_json::json!({"url": "http://x/a", "filename": "../a", "size": 10})],
            td.path(), None, None, None, false,
        ).unwrap();
        assert!(!r_bad.ok && r_bad.failed[0].error == "文件名不合法");

        // fail_fast 首个失败后立即停止并把剩余文件一并记入 failed
        let items = vec![
            serde_json::json!({"url": "http://x/pre.zip", "filename": "pre.zip", "size": 10, "label": "预编译"}),
            serde_json::json!({"url": "http://x/cu.zip", "filename": "cu.zip", "size": 10, "label": "cudart"}),
        ];
        let (dl_ff, http_ff) = test_dl(Box::new(|_| Err(net_err("reset"))));
        let r_ff = dl_ff.download_urls(&items, td.path(), None, None, None, true).unwrap();
        assert!(!r_ff.ok && http_ff.calls.lock().unwrap().len() == 1);
        assert_eq!(r_ff.failed.iter().map(|f| f.file.as_str()).collect::<Vec<_>>(), vec!["预编译", "cudart"]);

        // 默认模式重试 3 次并继续后续文件
        let (dl_def, http_def) = test_dl(Box::new(|_| Err(net_err("reset"))));
        let r_def = dl_def.download_urls(&items, td.path(), None, None, None, false).unwrap();
        assert!(!r_def.ok && http_def.calls.lock().unwrap().len() == 6);

        // 大文件走分片、进度单调递增并汇总到 batch_total
        let data = chunk_data();
        let (h, _) = range_server(data.clone(), "\"v1\"", None);
        let (dl_big, http_big) = chunk_dl(h);
        let events = Arc::new(Mutex::new(Vec::new()));
        let r_big = dl_big.download_urls(
            &[serde_json::json!({"url": "http://x/big.zip", "filename": "big.zip", "size": CHUNK_SIZE, "label": "预编译"})],
            td.path(), None, Some(event_fn(&events)), None, false,
        ).unwrap();
        assert!(r_big.ok && std::fs::read(td.path().join("big.zip")).unwrap() == data);
        assert!(http_big.calls.lock().unwrap().iter().any(|c| c.headers.iter().any(|(k, v)| k == "Range" && v == "bytes=0-0")));
        let dones: Vec<u64> = events.lock().unwrap().iter().filter_map(|e| match e {
            ProgressEvent::Progress { done, .. } => Some(*done),
            _ => None,
        }).collect();
        assert!(!dones.is_empty() && *dones.last().unwrap() == CHUNK_SIZE);
        assert!(dones.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn concurrency_guard_begin_twice_rejected() {
        let mgr = DownloadManager::new();
        assert!(mgr.begin_download());
        assert!(!mgr.begin_download());
        mgr.end_download();
        assert!(mgr.begin_download());
        mgr.end_download();
    }
}
