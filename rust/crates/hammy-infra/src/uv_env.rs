//! uv 环境编排 + 安装子进程原语（Python gui_app/installer.py 的 uv 部分与子进程工具对位；
//! uv 改从多 PyPI 源并发测速选最快拉 wheel 解包，不走 pip）。

use std::collections::{HashMap, VecDeque};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use log::debug;
use serde::Serialize;
use sha2::{Digest, Sha256};

use hammy_engine::env::CREATE_NO_WINDOW;
use hammy_engine::similarity::CancelFlag;
use hammy_engine::subprocess::{register_subprocess, unregister_subprocess};
use hammy_engine::utils::force_rmtree;

/// 子进程返回码（Python `RC_TIMEOUT`/`RC_CANCEL`）。
pub const RC_TIMEOUT: i32 = -1;
pub const RC_CANCEL: i32 = -2;

/// uv 操作默认超时（Python `UV_TIMEOUT_SEC`）。
pub const UV_TIMEOUT_SEC: f64 = 120.0;

/// 下载无输出时的提示间隔（Python `IDLE_LOG_SEC`）。
pub const IDLE_LOG_SEC: f64 = 30.0;

/// uv 操作结果（B 层契约：键序 ok→message→error，error 仅失败路径存在）。
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct UvActionResult {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn action_ok(message: &str) -> UvActionResult {
    UvActionResult {
        ok: true,
        message: Some(message.to_string()),
        error: None,
    }
}

fn action_err(error: impl Into<String>) -> UvActionResult {
    UvActionResult {
        ok: false,
        message: None,
        error: Some(error.into()),
    }
}

/// uv 环境管理器（Python 模块级全局 UV_RUNTIME_DIR/UV_CACHE_DIR 的实例化对位）。
pub struct UvEnv {
    /// UV-Tool/（uv.exe + 包缓存）
    pub runtime_dir: PathBuf,
    /// UV-Tool/cache（UV_CACHE_DIR 环境注入）
    pub cache_dir: PathBuf,
    /// which("uv") 结果缓存（Python 对位 _uv_which_cached）
    which_cache: Mutex<Option<Option<PathBuf>>>,
}

impl UvEnv {
    /// Python 对位 `UV_RUNTIME_DIR = APP_ROOT / "UV-Tool"`。
    pub fn new(app_root: &Path) -> Self {
        let runtime_dir = app_root.join("UV-Tool");
        Self {
            cache_dir: runtime_dir.join("cache"),
            runtime_dir,
            which_cache: Mutex::new(None),
        }
    }

    /// uv 卸载后失效 PATH 查找缓存（Python `invalidate_uv_which`）。
    pub fn invalidate_uv_which(&self) {
        *self.which_cache.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// 查找 UV 可执行文件：UV-Tool/ → 系统 PATH（带缓存）。
    pub fn find_uv(&self) -> Option<PathBuf> {
        let uv_shared = self.runtime_dir.join("uv.exe");
        if uv_shared.exists() {
            return Some(uv_shared);
        }
        let mut cache = self.which_cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache.is_none() {
            *cache = Some(which::which("uv").ok());
        }
        cache.clone().flatten()
    }
}

// ═══ wheel 源测速 race（Python installer.py「wheel 源测速」对位） ══════

const HTTP_UA: &str = "video-rename-gui";
/// 单次连接/读超时（秒）
const HTTP_TIMEOUT_SEC: u64 = 30;
/// 索引页单次连接/读超时（秒）
const INDEX_TIMEOUT_SEC: u64 = 5;
/// 之后有一个候选就不再等（秒）
const INDEX_SOFT_SEC: f64 = 5.0;
/// 索引页等待上限（秒）
const INDEX_MAX_SEC: f64 = 60.0;
/// 测速观测窗（秒）
const RACE_WINDOW_SEC: u64 = 3;
/// 每源探测量
const RACE_PROBE_BYTES: u64 = 1 << 20;
/// NVIDIA 源测速用包
const NVIDIA_PROBE_PKG: &str = "nvidia-cudnn-cu13";

/// wheel 下载源（Python `_WheelSource` 对位）。
#[derive(Clone, Copy)]
struct WheelSource {
    name: &'static str,
    /// 索引页根
    page_base: &'static str,
    /// 供 uv pip 的索引地址
    index_url: &'static str,
}

const PYPI_SOURCES: &[WheelSource] = &[
    WheelSource {
        name: "aliyun",
        page_base: "https://mirrors.aliyun.com/pypi/simple",
        index_url: "https://mirrors.aliyun.com/pypi/simple",
    },
    WheelSource {
        name: "nju",
        page_base: "https://mirrors.nju.edu.cn/pypi/web/simple",
        index_url: "https://mirrors.nju.edu.cn/pypi/web/simple",
    },
    WheelSource {
        name: "sjtu",
        page_base: "https://mirror.sjtu.edu.cn/pypi/web/simple",
        index_url: "https://mirror.sjtu.edu.cn/pypi/web/simple",
    },
    WheelSource {
        name: "tuna",
        page_base: "https://pypi.tuna.tsinghua.edu.cn/simple",
        index_url: "https://pypi.tuna.tsinghua.edu.cn/simple",
    },
    WheelSource {
        name: "official",
        page_base: "https://pypi.org/simple",
        index_url: "https://pypi.org/simple",
    },
];

const NVIDIA_SOURCES: &[WheelSource] = &[
    WheelSource {
        name: "nvidia-cn",
        page_base: "https://pypi.nvidia.cn",
        index_url: "https://pypi.nvidia.cn",
    },
    WheelSource {
        name: "nvidia-com",
        page_base: "https://pypi.nvidia.com",
        index_url: "https://pypi.nvidia.com",
    },
];

/// (源, wheel 直链, sha256)
#[derive(Clone)]
struct Candidate {
    src: WheelSource,
    url: String,
    sha256: String,
}

/// wheel 文件名版本段 → 数值序列（版本排序）。
fn wheel_version(name: &str) -> Vec<u64> {
    let seg: Vec<&str> = name.split('-').collect();
    let ver = if seg.len() > 2 { seg[1] } else { "" };
    ver.split('.')
        .map(|p| {
            let digits: String = p.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse::<u64>().unwrap_or(0)
        })
        .collect()
}

/// wheel 版本段含 a/b/rc/dev 时视为预发布，不参与最新版选择。
fn is_pre_release(name: &str) -> bool {
    let seg: Vec<&str> = name.split('-').collect();
    let ver = if seg.len() > 2 { seg[1] } else { "" };
    ["a", "b", "rc", "dev"].iter().any(|m| ver.contains(m))
}

/// 索引页中最新 win_amd64 wheel 的 (直链, sha256)。
fn pick_win_wheel_from_page(html: &str, page_url: &str) -> Option<(String, String)> {
    use std::sync::OnceLock;
    static RES: OnceLock<(regex::Regex, regex::Regex)> = OnceLock::new();
    let (a_tag, href) = RES.get_or_init(|| {
        (
            regex::Regex::new(r#"<a\s([^>]*)>([^<]+)</a>"#).unwrap(),
            regex::Regex::new(r#"href="([^"]+)""#).unwrap(),
        )
    });
    let base = reqwest::Url::parse(page_url).ok()?;
    let mut best: Option<(Vec<u64>, String, String)> = None;
    for cap in a_tag.captures_iter(html) {
        let attrs = &cap[1];
        let name = cap[2].trim();
        let Some(link) = href.captures(attrs) else {
            continue;
        };
        if attrs.contains("data-yanked")
            || !(name.ends_with(".whl") && name.contains("win_amd64"))
            || is_pre_release(name)
        {
            continue;
        }
        let ver = wheel_version(name);
        if best.as_ref().is_some_and(|(v, ..)| ver <= *v) {
            continue;
        }
        let Ok(full) = base.join(&link[1]) else {
            continue;
        };
        let full = full.to_string();
        let (link, frag) = full.split_once('#').unwrap_or((&full, ""));
        best = Some((
            ver,
            link.to_string(),
            frag.strip_prefix("sha256=").unwrap_or(frag).to_string(),
        ));
    }
    best.map(|(_, url, sha)| (url, sha))
}

/// 单源取最新 win_amd64 wheel 直链；源不可用或已被放弃返回 None。
fn fetch_wheel_url(
    src: &WheelSource,
    package: &str,
    closed: &AtomicBool,
    client: &reqwest::blocking::Client,
) -> Option<(String, String)> {
    let page = format!("{}/{}/", src.page_base, package);
    let resp = client
        .get(&page)
        .timeout(Duration::from_secs(INDEX_TIMEOUT_SEC))
        .send()
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let mut resp = resp;
    let mut body: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
    while !closed.load(Ordering::SeqCst) {
        let got = resp.read(&mut chunk).ok()?;
        if got == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..got]);
    }
    if closed.load(Ordering::SeqCst) {
        return None;
    }
    pick_win_wheel_from_page(&String::from_utf8_lossy(&body), &page)
}

/// 并行拉取各源索引页；凑够 2 个、过 5 秒已有 1 个或 60 秒到期即收。
fn fetch_wheel_urls(
    sources: &[WheelSource],
    package: &str,
    client: &reqwest::blocking::Client,
    stop: Option<&dyn CancelFlag>,
    log_fn: Option<&dyn Fn(&str)>,
) -> Vec<Candidate> {
    let results: Arc<Mutex<Vec<Candidate>>> = Arc::default();
    let closed = Arc::new(AtomicBool::new(false));
    let alive = Arc::new(AtomicUsize::new(sources.len()));
    for &src in sources {
        let client = client.clone();
        let results = Arc::clone(&results);
        let closed = Arc::clone(&closed);
        let alive = Arc::clone(&alive);
        let package = package.to_string();
        std::thread::spawn(move || {
            if let Some((url, sha256)) = fetch_wheel_url(&src, &package, &closed, &client)
                && !closed.load(Ordering::SeqCst)
            {
                let mut r = results.lock().unwrap_or_else(|e| e.into_inner());
                if !closed.load(Ordering::SeqCst) {
                    r.push(Candidate { src, url, sha256 });
                }
            }
            alive.fetch_sub(1, Ordering::SeqCst);
        });
    }
    let start = Instant::now();
    let mut hinted = false;
    while alive.load(Ordering::SeqCst) > 0 {
        if stop.is_some_and(|s| s.is_cancelled()) {
            break;
        }
        let elapsed = start.elapsed().as_secs_f64();
        let found = results.lock().unwrap_or_else(|e| e.into_inner()).len();
        if found >= 2 || elapsed >= INDEX_MAX_SEC || (found > 0 && elapsed >= INDEX_SOFT_SEC) {
            break;
        }
        if !hinted && elapsed >= INDEX_SOFT_SEC {
            hinted = true;
            log_via(log_fn, "网络较慢，仍在等待可用下载源…");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    closed.store(true, Ordering::SeqCst);
    std::mem::take(&mut *results.lock().unwrap_or_else(|e| e.into_inner()))
}

/// 测速状态（Python 对位 state dict 条目）。
#[derive(Default, Clone)]
struct RaceState {
    n: u64,
    err: Option<String>,
    /// 测完 1 MB 的时刻（未测完按窗口结束计时）
    done_at: Option<Duration>,
}

fn update_state(
    state: &Mutex<HashMap<String, RaceState>>,
    name: &str,
    f: impl FnOnce(&mut RaceState),
) {
    let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
    f(s.entry(name.to_string()).or_default());
}

/// 单源速度（字节/秒）：测完按自身耗时，未测完按窗口结束计时。
fn race_speed(st: &RaceState, end: Duration) -> f64 {
    st.n as f64 / st.done_at.unwrap_or(end).as_secs_f64().max(0.001)
}

/// 按速度降序排名（平局保持候选序）；失败/无数据的源不参与。
fn rank_race(
    cands: &[Candidate],
    snap: &HashMap<String, RaceState>,
    end: Duration,
) -> Vec<Candidate> {
    let mut ranked: Vec<Candidate> = cands
        .iter()
        .filter(|c| {
            snap.get(c.src.name)
                .is_some_and(|st| st.err.is_none() && st.n > 0)
        })
        .cloned()
        .collect();
    ranked.sort_by(|a, b| {
        race_speed(&snap[b.src.name], end)
            .partial_cmp(&race_speed(&snap[a.src.name], end))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    ranked
}

/// 并发探测各候选 wheel 前 1 MB 的速度，返回按速度降序的候选。
fn race_probe(
    cands: &[Candidate],
    stop: Option<&dyn CancelFlag>,
    dbg_fn: Option<&dyn Fn(&str)>,
    client: &reqwest::blocking::Client,
) -> Vec<Candidate> {
    let state: Arc<Mutex<HashMap<String, RaceState>>> = Arc::new(Mutex::new(
        cands
            .iter()
            .map(|c| (c.src.name.to_string(), RaceState::default()))
            .collect(),
    ));
    let abort = Arc::new(AtomicBool::new(false)); // 全体退出（取消或收尾）
    let started = Instant::now();

    for cand in cands {
        let cand = cand.clone();
        let client = client.clone();
        let state = Arc::clone(&state);
        let abort = Arc::clone(&abort);
        std::thread::spawn(move || {
            let outcome: Result<(), String> = (|| {
                let resp = client
                    .get(&cand.url)
                    .timeout(Duration::from_secs(HTTP_TIMEOUT_SEC))
                    .send()
                    .map_err(|e| e.to_string())?;
                if !resp.status().is_success() {
                    return Err(format!("HTTP {}", resp.status().as_u16()));
                }
                let mut resp = resp;
                let mut chunk = [0u8; 64 * 1024];
                let mut n: u64 = 0;
                loop {
                    if abort.load(Ordering::SeqCst) {
                        return Ok(());
                    }
                    let got = resp.read(&mut chunk).map_err(|e| e.to_string())?;
                    if got == 0 {
                        return Err("响应提前结束".to_string());
                    }
                    if n < 4 {
                        let take = got.min((4 - n) as usize);
                        if chunk[..take] != b"PK\x03\x04"[..take] {
                            return Err("响应非 wheel（zip 魔数不符）".to_string());
                        }
                    }
                    n += got as u64;
                    update_state(&state, cand.src.name, |st| st.n = n);
                    if n >= RACE_PROBE_BYTES {
                        update_state(&state, cand.src.name, |st| {
                            st.done_at = Some(started.elapsed());
                        });
                        return Ok(());
                    }
                }
            })();
            if let Err(e) = outcome
                && !abort.load(Ordering::SeqCst)
            {
                update_state(&state, cand.src.name, |st| st.err = Some(e));
            }
        });
    }

    // 观测窗：全部源定盘或窗口到期
    let deadline = started + Duration::from_secs(RACE_WINDOW_SEC);
    while Instant::now() < deadline {
        if stop.is_some_and(|s| s.is_cancelled()) || abort.load(Ordering::SeqCst) {
            abort.store(true, Ordering::SeqCst);
            return Vec::new();
        }
        let settled = {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            s.values()
                .all(|st| st.done_at.is_some() || st.err.is_some())
        };
        if settled {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    abort.store(true, Ordering::SeqCst); // 未测完的弃管，让出带宽
    let end = started.elapsed();
    let snap: HashMap<String, RaceState> = state.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let ranked = rank_race(cands, &snap, end);
    let mut parts: Vec<String> = ranked
        .iter()
        .map(|c| {
            format!(
                "{} {:.1}MB/s",
                c.src.name,
                race_speed(&snap[c.src.name], end) / (1 << 20) as f64
            )
        })
        .collect();
    parts.extend(cands.iter().filter_map(|c| {
        snap[c.src.name]
            .err
            .as_ref()
            .map(|e| format!("{} 失败({e})", c.src.name))
    }));
    dbg_log(dbg_fn, &format!("测速: {}", parts.join(", ")));
    ranked
}

fn log_via(log_fn: Option<&dyn Fn(&str)>, msg: &str) {
    if let Some(f) = log_fn {
        f(msg);
    }
}

/// 诊断日志（Python `_debug_log` 对位：stderr 常写，GUI debug 级推送由调用方注入）。
fn dbg_log(dbg_fn: Option<&dyn Fn(&str)>, msg: &str) {
    debug!("{msg}");
    if let Some(f) = dbg_fn {
        f(msg);
    }
}

/// wheel(zip) 中提取 uv 可执行文件。
fn unpack_uv_exe(whl: &Path) -> Option<Vec<u8>> {
    let f = std::fs::File::open(to_long(whl)).ok()?;
    let mut archive = zip::ZipArchive::new(f).ok()?;
    let name = archive
        .file_names()
        .find(|n| {
            n.rsplit('/')
                .next()
                .is_some_and(|b| b.eq_ignore_ascii_case("uv.exe"))
        })?
        .to_string();
    let mut entry = archive.by_name(&name).ok()?;
    let mut buf = Vec::new();
    entry.read_to_end(&mut buf).ok()?;
    if buf.is_empty() {
        return None;
    }
    Some(buf)
}

/// wheel 整文件下载到临时文件并校验 sha256；每 5s 报进度。
fn download_wheel_to(
    client: &reqwest::blocking::Client,
    cand: &Candidate,
    tmp: &Path,
    stop: Option<&dyn CancelFlag>,
    log_fn: Option<&dyn Fn(&str)>,
) -> Result<(), String> {
    use std::io::Write;
    debug!("UV wheel URL: {}", cand.url);
    let resp = client
        .get(&cand.url)
        .timeout(Duration::from_secs(HTTP_TIMEOUT_SEC))
        .send()
        .map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status().as_u16()));
    }
    let total = resp.content_length().unwrap_or(0);
    let mut file = std::fs::File::create(to_long(tmp)).map_err(|e| e.to_string())?;
    let mut reader = resp;
    let mut buf = [0u8; 64 * 1024];
    let mut digest = Sha256::new();
    let mut n: u64 = 0;
    let mut last_log = Instant::now();
    loop {
        if stop.is_some_and(|s| s.is_cancelled()) {
            return Err("已取消".to_string());
        }
        let got = reader.read(&mut buf).map_err(|e| e.to_string())?;
        if got == 0 {
            break;
        }
        digest.update(&buf[..got]);
        file.write_all(&buf[..got]).map_err(|e| e.to_string())?;
        n += got as u64;
        if last_log.elapsed() >= Duration::from_secs(5) {
            last_log = Instant::now();
            log_via(
                log_fn,
                &format!(
                    "  下载中 {}/{} MB（{}）",
                    n >> 20,
                    total >> 20,
                    cand.src.name
                ),
            );
        }
    }
    drop(file);
    if format!("{:x}", digest.finalize()) != cand.sha256 {
        return Err(format!("sha256 不匹配（实收 {n} 字节）"));
    }
    Ok(())
}

impl UvEnv {
    /// 测速选最快 wheel 源；uv 未装时用胜者源下载安装。返回 (uv 路径, 胜出索引 URL)。
    pub fn ensure_uv_and_mirror(
        &self,
        log_fn: Option<&dyn Fn(&str)>,
        dbg_fn: Option<&dyn Fn(&str)>,
        stop: Option<&dyn CancelFlag>,
    ) -> (Option<PathBuf>, Option<String>) {
        if let Some(uv) = self.find_uv() {
            let index = self.race_wheel(PYPI_SOURCES, "uv", log_fn, dbg_fn, stop, None);
            return (Some(uv), index);
        }
        log_via(log_fn, "UV 未找到，正在下载…");
        let tmp = self.runtime_dir.join("_uv_tmp.whl");
        let result = self.install_uv_from_wheel(&tmp, log_fn, dbg_fn, stop);
        let _ = std::fs::remove_file(to_long(&tmp));
        result
    }

    /// 下载 uv wheel 到 tmp，解包后装入 UV-Tool/uv.exe。
    fn install_uv_from_wheel(
        &self,
        tmp: &Path,
        log_fn: Option<&dyn Fn(&str)>,
        dbg_fn: Option<&dyn Fn(&str)>,
        stop: Option<&dyn CancelFlag>,
    ) -> (Option<PathBuf>, Option<String>) {
        let dest = self.runtime_dir.join("uv.exe");
        let fail = |e: std::io::Error| {
            log_via(log_fn, &format!("UV 安装失败: {e}"));
            (None, None)
        };
        if let Err(e) = std::fs::create_dir_all(to_long(&self.runtime_dir)) {
            return fail(e);
        }
        let Some(index) = self.race_wheel(PYPI_SOURCES, "uv", log_fn, dbg_fn, stop, Some(tmp))
        else {
            return (None, None);
        };
        let Some(exe) = unpack_uv_exe(tmp) else {
            log_via(log_fn, "UV 安装后未找到可执行文件");
            return (None, None);
        };
        if let Err(e) = std::fs::write(to_long(&dest), exe) {
            return fail(e);
        }
        log_via(log_fn, "UV 安装完成");
        (Some(dest), Some(index))
    }

    /// 测速选最快 NVIDIA 源（CUDA 库安装用）。
    pub fn pick_nvidia_mirror(
        &self,
        log_fn: Option<&dyn Fn(&str)>,
        dbg_fn: Option<&dyn Fn(&str)>,
        stop: Option<&dyn CancelFlag>,
    ) -> Option<String> {
        self.race_wheel(NVIDIA_SOURCES, NVIDIA_PROBE_PKG, log_fn, dbg_fn, stop, None)
    }

    /// 各源并发测速选最快；finish_to 给定时按排名顺序下载完整 wheel（失败换下一候选）。
    /// 返回胜出索引 URL。
    fn race_wheel(
        &self,
        sources: &[WheelSource],
        package: &str,
        log_fn: Option<&dyn Fn(&str)>,
        dbg_fn: Option<&dyn Fn(&str)>,
        stop: Option<&dyn CancelFlag>,
        finish_to: Option<&Path>,
    ) -> Option<String> {
        let client = reqwest::blocking::Client::builder()
            .user_agent(HTTP_UA)
            .connect_timeout(Duration::from_secs(HTTP_TIMEOUT_SEC))
            .build()
            .ok()?;
        // 索引页等待节奏由 fetch_wheel_urls 控制（慢网不判死）
        let index_client = reqwest::blocking::Client::builder()
            .user_agent(HTTP_UA)
            .connect_timeout(Duration::from_secs(INDEX_TIMEOUT_SEC))
            .build()
            .ok()?;
        for attempt in 0..2 {
            if stop.is_some_and(|s| s.is_cancelled()) {
                return None;
            }
            let cands = fetch_wheel_urls(sources, package, &index_client, stop, log_fn);
            if cands.is_empty() {
                if !stop.is_some_and(|s| s.is_cancelled()) {
                    log_via(log_fn, &format!("所有源均未提供 {package} wheel 直链"));
                }
                return None;
            }
            let ranked = race_probe(&cands, stop, dbg_fn, &client);
            if stop.is_some_and(|s| s.is_cancelled()) {
                return None;
            }
            if ranked.is_empty() {
                if attempt == 0 {
                    log_via(log_fn, "换源重试…");
                }
                continue;
            }
            for cand in &ranked {
                dbg_log(dbg_fn, &format!("选用 {}", cand.src.name));
                let Some(tmp) = finish_to else {
                    return Some(cand.src.index_url.to_string());
                };
                if let Err(e) = download_wheel_to(&client, cand, tmp, stop, log_fn) {
                    if stop.is_some_and(|s| s.is_cancelled()) {
                        return None;
                    }
                    log_via(log_fn, &format!("下载失败: {e}"));
                    continue;
                }
                return Some(cand.src.index_url.to_string());
            }
            if attempt == 0 {
                log_via(log_fn, "换源重试…");
            }
        }
        None
    }
    /// 清理 UV 包缓存：`uv cache clean` 失败则直接清目录（Python 对位）。
    pub fn clean_uv_cache(&self, log_fn: Option<&dyn Fn(&str)>) -> UvActionResult {
        let log = |msg: &str| {
            if let Some(f) = log_fn {
                f(msg);
            }
        };
        if !self.cache_dir.is_dir() {
            return action_ok("缓存目录不存在，无需清理");
        }
        let mut cleaned = false;
        if let Some(uv) = self.find_uv() {
            let (rc, _, _) = run_subprocess(
                &[
                    uv.to_string_lossy().to_string(),
                    "cache".into(),
                    "clean".into(),
                ],
                UV_TIMEOUT_SEC,
                &self.cache_dir,
            );
            cleaned = rc == 0;
        }
        if !cleaned {
            let _ = force_rmtree(&self.cache_dir);
            let _ = std::fs::create_dir_all(to_long(&self.cache_dir));
        }
        log("已清理 UV 包缓存");
        action_ok("已清理 UV 包缓存")
    }

    /// 卸载 UV：删除整个 UV-Tool/（含缓存）。
    pub fn uninstall_uv(&self, log_fn: Option<&dyn Fn(&str)>) -> UvActionResult {
        let log = |msg: &str| {
            if let Some(f) = log_fn {
                f(msg);
            }
        };
        if !self.runtime_dir.exists() {
            return action_ok("UV-Tool 不存在，无需卸载");
        }
        match force_rmtree(&self.runtime_dir) {
            Ok(()) => {
                self.invalidate_uv_which();
                log("已卸载 UV（UV-Tool 已删除）");
                action_ok("已卸载 UV 并清理缓存")
            }
            Err(e) => action_err(format!("卸载失败: {e}")),
        }
    }

    /// 获取 UV 包管理工具状态（B 层契约：键序 installed→in_runtime→uv_path→runtime_dir）。
    pub fn get_uv_status(&self) -> UvStatus {
        let uv = self.find_uv();
        let in_runtime = uv
            .as_ref()
            .map(|p| {
                // Python 对位 Path(uv).resolve().is_relative_to(runtime.resolve())
                let abs = to_long(p);
                abs.starts_with(to_long(&self.runtime_dir))
            })
            .unwrap_or(false);
        UvStatus {
            installed: uv.is_some(),
            in_runtime,
            uv_path: uv
                .as_ref()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default(),
            runtime_dir: self.runtime_dir.to_string_lossy().to_string(),
        }
    }
}

/// `get_uv_status` 返回结构。
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct UvStatus {
    pub installed: bool,
    pub in_runtime: bool,
    pub uv_path: String,
    pub runtime_dir: String,
}

fn to_long(p: &Path) -> PathBuf {
    hammy_engine::utils::to_long_path(p)
}

/// Python `text=True`（universal newlines）的整段译文：`\r\n`/孤立 `\r`/`\n` 一律译为 `\n`。
fn universal_newlines(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                out.push('\n');
            }
            other => out.push(other),
        }
    }
    out
}

/// 注入 UV_CACHE_DIR 的子进程环境（Python `_subprocess_env`：继承 + 注入）。
fn subprocess_env(cmd: &mut Command, cache_dir: &Path) {
    cmd.env("UV_CACHE_DIR", cache_dir);
}

/// 终止后读取退出码（已完成取实际退出码，取不到回 -1）。
fn exit_code_after_terminate(child: &Arc<Mutex<Child>>) -> i32 {
    child
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .try_wait()
        .ok()
        .flatten()
        .and_then(|s| s.code())
        .unwrap_or(-1)
}

fn terminate_proc(child: &Arc<Mutex<Child>>, wait_sec: f64) {
    // Python `_terminate_proc` 对位：Windows 优先 taskkill /T /F 杀进程树
    //（防 uv/pip 孙进程孤儿化）；spawn 失败回退 kill 循环。
    #[cfg(windows)]
    {
        let pid = child.lock().unwrap_or_else(|e| e.into_inner()).id();
        let mut tk = Command::new("taskkill");
        tk.args(["/T", "/F", "/PID", &pid.to_string()]);
        use std::os::windows::process::CommandExt;
        tk.creation_flags(CREATE_NO_WINDOW);
        tk.stdout(Stdio::null()).stderr(Stdio::null());
        // taskkill 执行完成即返回；仅 spawn 失败才回退
        if tk.status().is_ok() {
            return;
        }
    }
    let deadline = Instant::now() + Duration::from_secs_f64(wait_sec.max(0.0));
    loop {
        let done = {
            let mut c = child.lock().unwrap_or_else(|e| e.into_inner());
            let _ = c.kill();
            matches!(c.try_wait(), Ok(Some(_)) | Err(_))
        };
        if done || Instant::now() > deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// 运行子进程并返回 (returncode, stdout, stderr)；超时/异常返回 -1，输出按 utf-8 replace 解码。
pub fn run_subprocess(cmd: &[String], timeout: f64, cache_dir: &Path) -> (i32, String, String) {
    let Some((prog, args)) = cmd.split_first() else {
        return (RC_TIMEOUT, String::new(), "empty command".into());
    };
    let mut command = Command::new(prog);
    apply_python_utf8_env(&mut command);
    command
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    subprocess_env(&mut command, cache_dir);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = match command.spawn() {
        Ok(c) => c,
        Err(e) => return (RC_TIMEOUT, String::new(), e.to_string()),
    };
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stdout_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).to_string()
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stderr_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).to_string()
    });
    let child = Arc::new(Mutex::new(child));
    let key = register_subprocess(&child);
    let deadline = Instant::now() + Duration::from_secs_f64(timeout.max(0.0));
    let mut rc: Option<i32> = None;
    let mut timed_out = false;
    loop {
        let done = child
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .try_wait()
            .ok()
            .flatten();
        match done {
            Some(code) => {
                rc = Some(code.code().unwrap_or(-1));
                break;
            }
            None => {
                if Instant::now() > deadline {
                    terminate_proc(&child, 3.0);
                    timed_out = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
    unregister_subprocess(key);
    if timed_out {
        // Python 对位 `return -1, "", "超时"`
        return (RC_TIMEOUT, String::new(), "超时".to_string());
    }
    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    // Python text=True：communicate 返回的 stdout/stderr 已做 universal newlines
    (
        rc.unwrap_or(RC_TIMEOUT),
        universal_newlines(&stdout),
        universal_newlines(&stderr),
    )
}
/// 子进程统一环境补丁：注入 PYTHONUTF8=1 + PYTHONIOENCODING=utf-8
///（中文 Windows 子进程默认按 GBK 写 stdout，Rust 读端 UTF-8 解码会乱码）。
pub fn apply_python_utf8_env(cmd: &mut Command) {
    cmd.env("PYTHONUTF8", "1");
    cmd.env("PYTHONIOENCODING", "utf-8");
}

/// 运行子进程，实时逐行推送输出（stderr 并入）到 log_fn。返回 (returncode, 全部stdout)。
/// `idle_hint`：长时间无输出时周期性提示（用于大文件下载）。
pub fn run_subprocess_streaming(
    cmd: &[String],
    timeout: f64,
    log_fn: Option<&dyn Fn(&str)>,
    stop: Option<&dyn CancelFlag>,
    cache_dir: &Path,
    idle_hint: Option<&str>,
) -> (i32, String) {
    let Some((prog, args)) = cmd.split_first() else {
        return (RC_TIMEOUT, String::new());
    };
    let mut command = Command::new(prog);
    apply_python_utf8_env(&mut command);
    command
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    subprocess_env(&mut command, cache_dir);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = match command.spawn() {
        Ok(c) => c,
        Err(e) => {
            if let Some(f) = log_fn {
                f(&format!("启动失败: {e}"));
            }
            return (RC_TIMEOUT, String::new());
        }
    };
    let stdout_pipe: Option<Box<dyn std::io::Read + Send>> =
        child.stdout.take().map(|p| Box::new(p) as _);
    let stderr_pipe: Option<Box<dyn std::io::Read + Send>> =
        child.stderr.take().map(|p| Box::new(p) as _);
    let child = Arc::new(Mutex::new(child));
    let key = register_subprocess(&child);
    let (tx, rx) = mpsc::channel::<Option<String>>();
    // Python 对位 stderr=subprocess.STDOUT：stderr 并入同一输出流（两根管道必须
    // 排空，否则子进程写满管道缓冲后永久阻塞）；EOF 哨兵由最后读完的线程发出。
    let pending = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(2));
    for pipe in [stdout_pipe, stderr_pipe] {
        let tx = tx.clone();
        let pending = std::sync::Arc::clone(&pending);
        std::thread::spawn(move || {
            if let Some(p) = pipe {
                // Python text=True 的 `for line in p.stdout` 对位
                let mut reader = LineReader::new(p);
                while let Some(line) = reader.next_line() {
                    if tx.send(Some(line)).is_err() {
                        break;
                    }
                }
            }
            if pending.fetch_sub(1, std::sync::atomic::Ordering::SeqCst) == 1 {
                let _ = tx.send(None); // 双管道 EOF 哨兵
            }
        });
    }

    let mut lines: Vec<String> = Vec::new();
    let deadline = Instant::now() + Duration::from_secs_f64(timeout.max(0.0));
    let mut last_out = Instant::now();
    let mut next_hint = last_out + Duration::from_secs_f64(IDLE_LOG_SEC);
    let mut rc: Option<i32> = None;
    loop {
        if let Some(s) = stop
            && s.is_cancelled()
        {
            terminate_proc(&child, 1.0);
            rc = Some(RC_CANCEL);
            break;
        }
        if Instant::now() > deadline {
            terminate_proc(&child, 3.0);
            if let Some(f) = log_fn {
                f("操作超时");
            }
            rc = Some(RC_TIMEOUT);
            break;
        }
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(Some(line)) => {
                last_out = Instant::now();
                next_hint = last_out + Duration::from_secs_f64(IDLE_LOG_SEC);
                if !line.trim().is_empty()
                    && let Some(f) = log_fn
                {
                    f(line.trim_end());
                }
                lines.push(line);
            }
            Ok(None) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let now = Instant::now();
                if let Some(hint) = idle_hint
                    && let Some(f) = log_fn
                    && now >= next_hint
                {
                    f(&format!(
                        "  {hint}（已等待 {} 秒）",
                        now.duration_since(last_out).as_secs()
                    ));
                    next_hint = now + Duration::from_secs_f64(IDLE_LOG_SEC);
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    if rc.is_none() {
        // 管道 EOF 后等进程收尾（Python p.wait(timeout=10) 对位）
        let grace = Instant::now() + Duration::from_secs(10);
        loop {
            let done = child
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_wait()
                .ok()
                .flatten();
            match done {
                Some(code) => {
                    rc = Some(code.code().unwrap_or(-1));
                    break;
                }
                None => {
                    if Instant::now() > grace {
                        terminate_proc(&child, 3.0);
                        rc = Some(exit_code_after_terminate(&child));
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        }
    }
    unregister_subprocess(key);
    (rc.unwrap_or(-1), lines.concat())
}

/// 测试 seam：venv 内 `python -c` 执行（params 序列化为临时 JSON 作为 argv[1]，
/// sys.argv 协议与 Python 等价；生产走 [`run_venv_script_file`]）。
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn run_venv_script(
    venv_dir: &Path,
    script: &str,
    params: &serde_json::Value,
    timeout: f64,
    stop: Option<&dyn CancelFlag>,
    on_line: Option<&dyn Fn(&str)>,
) -> (i32, String, String) {
    let py = venv_python_path(venv_dir);
    if !py.is_file() {
        return (
            RC_TIMEOUT,
            String::new(),
            format!("模块环境不存在: {}", py.display()),
        );
    }
    run_venv_core(
        &py,
        vec!["-c".to_string(), script.to_string()],
        params,
        timeout,
        stop,
        on_line,
    )
}

/// venv 内按文件路径执行脚本（Python `run_venv_script` Path 分支对位）。
#[allow(clippy::too_many_arguments)]
pub fn run_venv_script_file(
    venv_dir: &Path,
    script_path: &Path,
    params: &serde_json::Value,
    timeout: f64,
    stop: Option<&dyn CancelFlag>,
    on_line: Option<&dyn Fn(&str)>,
) -> (i32, String, String) {
    let py = venv_python_path(venv_dir);
    if !py.is_file() {
        return (
            RC_TIMEOUT,
            String::new(),
            format!("模块环境不存在: {}", py.display()),
        );
    }
    run_venv_core(
        &py,
        vec![script_path.to_string_lossy().to_string()],
        params,
        timeout,
        stop,
        on_line,
    )
}

/// venv 脚本执行公共主体（`script_args` 为 python 与 params.json 之间的参数）。
#[allow(clippy::too_many_arguments)]
fn run_venv_core(
    py: &Path,
    script_args: Vec<String>,
    params: &serde_json::Value,
    timeout: f64,
    stop: Option<&dyn CancelFlag>,
    on_line: Option<&dyn Fn(&str)>,
) -> (i32, String, String) {
    let params_path = match tempfile::Builder::new()
        .prefix("modjob_")
        .suffix(".json")
        .tempfile()
    {
        Ok(t) => t,
        Err(e) => return (RC_TIMEOUT, String::new(), format!("参数文件写入失败: {e}")),
    };
    let params_path_str = params_path.path().to_string_lossy().to_string();
    if let Err(e) = std::fs::write(
        params_path.path(),
        serde_json::to_string(params).unwrap_or_default(),
    ) {
        return (RC_TIMEOUT, String::new(), format!("参数文件写入失败: {e}"));
    }
    // NamedTempFile 守卫持有至函数返回（Python finally unlink 对位）

    let mut command = Command::new(py);
    apply_python_utf8_env(&mut command);
    command
        .args(&script_args)
        .arg(&params_path_str)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = match command.spawn() {
        Ok(c) => c,
        Err(e) => return (RC_TIMEOUT, String::new(), format!("启动失败: {e}")),
    };
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let child = Arc::new(Mutex::new(child));
    let key = register_subprocess(&child);

    let (out_tx, out_rx) = mpsc::channel::<Option<String>>();
    let err_buf: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
    std::thread::spawn(move || {
        if let Some(p) = stdout_pipe {
            let mut reader = LineReader::new(p);
            while let Some(line) = reader.next_line() {
                if out_tx.send(Some(line)).is_err() {
                    break;
                }
            }
        }
        let _ = out_tx.send(None);
    });
    {
        let err_buf = err_buf.clone();
        std::thread::spawn(move || {
            if let Some(p) = stderr_pipe {
                let mut reader = LineReader::new(p);
                while let Some(line) = reader.next_line() {
                    let mut buf = err_buf.lock().unwrap_or_else(|e| e.into_inner());
                    buf.push_back(line.trim_end().to_string());
                    if buf.len() > 200 {
                        buf.pop_front();
                    }
                }
            }
        });
    }

    let mut last_line = String::new();
    let deadline = Instant::now() + Duration::from_secs_f64(timeout.max(0.0));
    let mut rc: Option<i32> = None;
    loop {
        if let Some(s) = stop
            && s.is_cancelled()
        {
            terminate_proc(&child, 1.0);
            rc = Some(RC_CANCEL);
            break;
        }
        if Instant::now() > deadline {
            terminate_proc(&child, 3.0);
            rc = Some(RC_TIMEOUT);
            break;
        }
        match out_rx.recv_timeout(Duration::from_millis(250)) {
            Ok(Some(line)) => {
                last_line = line.trim_end_matches('\n').to_string();
                if let Some(f) = on_line {
                    f(&last_line);
                }
            }
            Ok(None) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    if rc.is_none() {
        let grace = Instant::now() + Duration::from_secs(10);
        loop {
            let done = child
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_wait()
                .ok()
                .flatten();
            match done {
                Some(code) => {
                    rc = Some(code.code().unwrap_or(-1));
                    break;
                }
                None => {
                    if Instant::now() > grace {
                        terminate_proc(&child, 3.0);
                        rc = Some(exit_code_after_terminate(&child));
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        }
    }
    unregister_subprocess(key);
    drop(params_path); // finally unlink 对位
    let err_tail: Vec<String> = {
        let buf = err_buf.lock().unwrap_or_else(|e| e.into_inner());
        buf.iter().rev().take(20).rev().cloned().collect()
    };
    (rc.unwrap_or(-1), last_line, err_tail.join("\n"))
}

/// Python 对位 `venv_python_path`。
pub fn venv_python_path(venv_dir: &Path) -> PathBuf {
    venv_dir.join("Scripts").join("python.exe")
}

/// 逐行读取器：Python `text=True`（universal newlines）管道对位；无效 UTF-8 按 replace。
struct LineReader<R: Read> {
    pipe: R,
    /// `\r` 行尾回读的下一个字节（判定 `\r\n` 与孤立 `\r`）
    pending: Option<u8>,
}

impl<R: Read> LineReader<R> {
    fn new(pipe: R) -> Self {
        Self {
            pipe,
            pending: None,
        }
    }

    fn next_byte(&mut self) -> Option<u8> {
        match self.pending.take() {
            Some(b) => Some(b),
            None => {
                let mut b = [0u8; 1];
                match self.pipe.read(&mut b) {
                    Ok(1) => Some(b[0]),
                    _ => None, // EOF / 错误均按行边界结束
                }
            }
        }
    }

    fn next_line(&mut self) -> Option<String> {
        let mut line: Vec<u8> = Vec::new();
        loop {
            match self.next_byte() {
                None => break,
                Some(b'\n') => {
                    line.push(b'\n');
                    return Some(String::from_utf8_lossy(&line).into_owned());
                }
                Some(b'\r') => {
                    // \r\n → \n；孤立 \r → \n（universal newlines）
                    match self.next_byte() {
                        Some(b'\n') => {}
                        other => self.pending = other,
                    }
                    line.push(b'\n');
                    return Some(String::from_utf8_lossy(&line).into_owned());
                }
                Some(b) => line.push(b),
            }
        }
        if line.is_empty() {
            None
        } else {
            // EOF 尾行无行尾符：Python 同样原样产出
            Some(String::from_utf8_lossy(&line).into_owned())
        }
    }
}

// ═══ 测试 ═════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    /// find_uv：runtime 目录优先，随后 PATH；invalidate 后重新扫描。
    #[test]
    fn find_uv_prefers_runtime_dir() {
        let d = tempfile::tempdir().unwrap();
        let env = UvEnv::new(d.path());
        std::fs::create_dir_all(d.path().join("UV-Tool")).unwrap();
        std::fs::write(d.path().join("UV-Tool").join("uv.exe"), b"fake").unwrap();
        let found = env.find_uv().unwrap();
        assert!(found.to_string_lossy().contains("UV-Tool"));
        assert!(env.get_uv_status().in_runtime);
        assert!(env.get_uv_status().installed);
    }

    /// get_uv_status 未安装形态。
    #[test]
    fn uv_status_not_installed() {
        let d = tempfile::tempdir().unwrap();
        let env = UvEnv::new(&d.path().join("nonexistent-app"));
        let s = env.get_uv_status();
        assert_eq!(
            s.runtime_dir,
            d.path()
                .join("nonexistent-app")
                .join("UV-Tool")
                .to_string_lossy()
        );
        // installed 取决于系统是否有 uv；in_runtime 必为 false（PATH 命中的不在本 runtime）
        assert!(!s.in_runtime);
    }

    /// wheel 版本段解析：uv 名 / 多段 post 版 / 畸形名。
    #[test]
    fn wheel_version_cases() {
        assert_eq!(
            wheel_version("uv-0.5.11-py3-none-win_amd64.whl"),
            vec![0, 5, 11]
        );
        assert_eq!(
            wheel_version("tensorrt_cu13_libs-10.13.3.9.post1-py2.py3-none-win_amd64.whl"),
            vec![10, 13, 3, 9, 0]
        );
        // post 版本排在同号 release 之后
        assert!(
            wheel_version("x-10.13.3.9.post1-py2.py3-none-win_amd64.whl")
                > wheel_version("x-10.13.3.9-py2.py3-none-win_amd64.whl")
        );
        assert_eq!(wheel_version("no-version.whl"), vec![0]);
    }

    /// 预发布版本过滤（rc/alpha/beta/dev 不参与最新版选择）。
    #[test]
    fn is_pre_release_cases() {
        assert!(is_pre_release("uv-0.14.0rc1-py3-none-win_amd64.whl"));
        assert!(is_pre_release("uv-1.0a1-py3-none-win_amd64.whl"));
        assert!(is_pre_release("uv-1.0b2-py3-none-win_amd64.whl"));
        assert!(is_pre_release("uv-1.0.dev5-py3-none-win_amd64.whl"));
        assert!(!is_pre_release("uv-0.9.5-py3-none-win_amd64.whl"));
        assert!(!is_pre_release(
            "tensorrt_cu13_libs-10.13.3.9-py2.py3-none-win_amd64.whl"
        ));
        assert!(!is_pre_release("bad-name.whl"));
    }

    /// rank_race：快者在前、平局保持候选序、失败/无数据剔除、未测完按窗口结束计时。
    #[test]
    fn rank_race_cases() {
        const END: Duration = Duration::from_secs(3);
        let mk = |name: &'static str| WheelSource {
            name,
            page_base: "",
            index_url: "",
        };
        let cand = |name: &'static str| Candidate {
            src: mk(name),
            url: String::new(),
            sha256: String::new(),
        };
        let st = |n: u64, err: Option<&str>, done_at: Option<Duration>| RaceState {
            n,
            err: err.map(str::to_string),
            done_at,
        };
        let names =
            |ranked: &[Candidate]| -> Vec<&str> { ranked.iter().map(|c| c.src.name).collect() };
        let rank = |cands: &[Candidate], snap: &HashMap<String, RaceState>| {
            names(&rank_race(cands, snap, END))
        };
        let mb = |n: u64| n << 20;

        let cands = [cand("slow"), cand("fast"), cand("bad"), cand("stalled")];
        let snap = HashMap::from([
            (
                "slow".to_string(),
                st(mb(1), None, Some(Duration::from_secs_f64(2.9))),
            ),
            (
                "fast".to_string(),
                st(mb(1), None, Some(Duration::from_secs(1))),
            ),
            ("bad".to_string(), st(0, Some("HTTP 403"), None)),
            // 未测完：512 KB 按窗口结束 3 秒计
            ("stalled".to_string(), st(mb(1) / 2, None, None)),
        ]);
        assert_eq!(rank(&cands, &snap), ["fast", "slow", "stalled"]);

        // 平局保持候选序
        let cands2 = [cand("aliyun"), cand("nju")];
        let snap2 = HashMap::from([
            (
                "nju".to_string(),
                st(mb(1), None, Some(Duration::from_secs(1))),
            ),
            (
                "aliyun".to_string(),
                st(mb(1), None, Some(Duration::from_secs(1))),
            ),
        ]);
        assert_eq!(rank(&cands2, &snap2), ["aliyun", "nju"]);

        // 全部无效
        let cands3 = [cand("bad")];
        let snap3 = HashMap::from([("bad".to_string(), st(0, Some("err"), None))]);
        assert!(rank(&cands3, &snap3).is_empty());
    }

    /// 索引页：取最新 win_amd64 wheel 的 (直链, sha256)。
    #[test]
    fn pick_win_wheel_from_page_cases() {
        let page = "https://mirror.sjtu.edu.cn/pypi/web/simple/uv/";
        let html = concat!(
            r#"<a href="../../packages/uv-0.5.9-py3-none-win_amd64.whl#sha256=abc">uv-0.5.9-py3-none-win_amd64.whl</a><br/>"#,
            r#"<a href="https://files.example.org/uv-0.5.11-py3-none-manylinux.whl">uv-0.5.11-py3-none-manylinux.whl</a><br/>"#,
            r#"<a href="../../packages/uv-0.5.11-py3-none-win_amd64.whl#sha256=def">uv-0.5.11-py3-none-win_amd64.whl</a><br/>"#,
            r#"<a href="../../packages/uv-0.5.10.tar.gz">uv-0.5.10.tar.gz</a>"#,
        );
        assert_eq!(
            pick_win_wheel_from_page(html, page),
            Some((
                "https://mirror.sjtu.edu.cn/pypi/web/packages/uv-0.5.11-py3-none-win_amd64.whl"
                    .to_string(),
                "def".to_string()
            ))
        );

        // 预发布版跳过
        let html = concat!(
            r#"<a href="h#sha256=1">uv-0.14.0rc1-py3-none-win_amd64.whl</a>"#,
            r#"<a href="g#sha256=2">uv-0.13.13-py3-none-win_amd64.whl</a>"#,
        );
        assert_eq!(
            pick_win_wheel_from_page(html, page),
            Some((
                "https://mirror.sjtu.edu.cn/pypi/web/simple/uv/g".to_string(),
                "2".to_string()
            ))
        );

        // yanked 跳过
        let html = concat!(
            r#"<a href="y#sha256=1" data-yanked="">uv-0.14.0-py3-none-win_amd64.whl</a>"#,
            r#"<a href="g#sha256=2">uv-0.13.13-py3-none-win_amd64.whl</a>"#,
        );
        assert_eq!(pick_win_wheel_from_page(html, page).unwrap().1, "2");

        // 无 sha256 片段：哈希为空；无 win wheel / 空页：None
        assert_eq!(
            pick_win_wheel_from_page(r#"<a href="w">uv-0.13.13-py3-none-win_amd64.whl</a>"#, page),
            Some((
                "https://mirror.sjtu.edu.cn/pypi/web/simple/uv/w".to_string(),
                String::new()
            ))
        );
        assert_eq!(
            pick_win_wheel_from_page(r#"<a href="x">uv-0.5.11-py3-none-manylinux.whl</a>"#, page),
            None
        );
        assert_eq!(pick_win_wheel_from_page("", page), None);
    }

    /// 【诊断·手动】真实网络链路跑 ensure_uv_and_mirror 全流程（`cargo test -p hammy-infra uv_ensure_real_network -- --ignored --nocapture`）。
    #[test]
    #[ignore]
    fn uv_ensure_real_network() {
        let d = tempfile::tempdir().unwrap();
        let env = UvEnv::new(d.path());
        let (uv, index) = env.ensure_uv_and_mirror(
            Some(&|m: &str| println!("LOG: {m}")),
            Some(&|m: &str| println!("DBG: {m}")),
            None,
        );
        println!("ensure_uv_and_mirror -> uv={uv:?} index={index:?}");
        assert!(uv.is_some(), "真实网络下 UV 安装应成功");
    }

    /// 【诊断·手动】真实网络 nvidia 双源测速（`cargo test -p hammy-infra nvidia_race_real_network -- --ignored --nocapture`）。
    #[test]
    #[ignore]
    fn nvidia_race_real_network() {
        let d = tempfile::tempdir().unwrap();
        let env = UvEnv::new(d.path());
        let r = env.pick_nvidia_mirror(
            Some(&|m: &str| println!("LOG: {m}")),
            Some(&|m: &str| println!("DBG: {m}")),
            None,
        );
        println!("pick_nvidia_mirror -> {r:?}");
        assert!(r.is_some(), "真实网络下 NVIDIA 源测速应成功");
    }

    /// run_subprocess：真实命令跑通（Windows cmd echo）。
    #[test]
    fn run_subprocess_echo() {
        let d = tempfile::tempdir().unwrap();
        let (rc, stdout, _stderr) = run_subprocess(
            &["cmd".into(), "/c".into(), "echo hello".into()],
            30.0,
            d.path(),
        );
        assert_eq!(rc, 0, "stderr: {_stderr}");
        assert!(stdout.trim().contains("hello"), "stdout: {stdout}");
    }

    /// run_subprocess 超时 → RC_TIMEOUT，stderr 为字面 "超时"（Python 对位）。
    #[test]
    fn run_subprocess_timeout() {
        let d = tempfile::tempdir().unwrap();
        let (rc, stdout, stderr) = run_subprocess(
            &["ping".into(), "-n".into(), "30".into(), "127.0.0.1".into()],
            1.0,
            d.path(),
        );
        assert_eq!(rc, RC_TIMEOUT);
        assert_eq!(stdout, "");
        assert_eq!(stderr, "超时");
    }

    /// run_subprocess_streaming：逐行推送 + 全量 stdout 拼接。
    #[test]
    fn streaming_collects_lines() {
        let d = tempfile::tempdir().unwrap();
        let lines: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let log_fn = |s: &str| lines.lock().unwrap().push(s.to_string());
        let (rc, all) = run_subprocess_streaming(
            &["cmd".into(), "/c".into(), "echo line1 & echo line2".into()],
            30.0,
            Some(&log_fn),
            None,
            d.path(),
            None,
        );
        assert_eq!(rc, 0);
        assert!(all.contains("line1") && all.contains("line2"), "all: {all}");
        let pushed = lines.lock().unwrap();
        assert!(pushed.iter().any(|l| l.contains("line1")));
        assert!(pushed.iter().any(|l| l.contains("line2")));
    }

    /// streaming 取消 → RC_CANCEL。
    #[test]
    fn streaming_cancel() {
        let d = tempfile::tempdir().unwrap();
        let flag = Arc::new(hammy_engine::similarity::AtomicCancel::new());
        let f2 = flag.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(500));
            f2.cancel();
        });
        let (rc, _) = run_subprocess_streaming(
            &["ping".into(), "-n".into(), "30".into(), "127.0.0.1".into()],
            60.0,
            None,
            Some(flag.as_ref()),
            d.path(),
            None,
        );
        assert_eq!(rc, RC_CANCEL);
    }

    /// run_venv_script：venv 不存在 → 错误文案对位。
    #[test]
    fn venv_script_missing_env() {
        let d = tempfile::tempdir().unwrap();
        let (rc, last, err) = run_venv_script(
            &d.path().join("nope"),
            "print('x')",
            &serde_json::json!({}),
            30.0,
            None,
            None,
        );
        assert_eq!(rc, -1);
        assert_eq!(last, "");
        assert!(err.starts_with("模块环境不存在:"), "err: {err}");
    }

    /// run_venv_script：真实 python -c（系统 Python 存在时执行内联脚本）。
    #[test]
    fn venv_script_real_python() {
        // 用系统 python 构造"伪 venv"：Scripts/python.exe 硬链接到系统 python
        let Ok(py) = which::which("python") else {
            eprintln!("系统无 python，跳过");
            return;
        };
        let d = tempfile::tempdir().unwrap();
        let scripts = d.path().join("Scripts");
        std::fs::create_dir_all(&scripts).unwrap();
        let py_copy = scripts.join("python.exe");
        // 硬链接而非复制（复制缺同目录 DLL 无法启动）；跨盘/权限不足则跳过
        if std::fs::hard_link(&py, &py_copy).is_err() {
            eprintln!("无法创建 python.exe 硬链接（跨盘/权限），跳过");
            return;
        }
        let params = serde_json::json!({"hello": "world"});
        let (rc, last, _err) = run_venv_script(
            d.path(),
            "import sys, json; print(json.dumps({'got': sys.argv[1]}))",
            &params,
            30.0,
            None,
            None,
        );
        assert_eq!(rc, 0, "err: {_err}");
        assert!(last.contains(r#""got""#), "last: {last}");
    }

    /// venv_python_path：Windows 布局。
    #[test]
    fn venv_python_path_layout() {
        assert_eq!(
            venv_python_path(Path::new("C:/venv")),
            Path::new("C:/venv").join("Scripts").join("python.exe")
        );
    }
}
