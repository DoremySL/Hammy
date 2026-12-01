//! stub llama-server —— hammy e2e 用的假 llama-server.exe（零依赖 std 实现）。
//!
//! 行为由「模式」决定，模式解析优先级：环境变量 HAMMY_STUB_MODE >
//! exe 同目录 stub-mode.txt > 默认 "ok"。
//! - ok    : 监听 --port，/health→200，/v1/models→列表，/v1/chat/completions→固定 AI JSON
//! - exit  : 启动即退出（码 1），stderr 输出一行，模拟秒退
//! - hang  : 永久睡眠不监听端口，健康检查永不 200
//! - flap  : 监听但 /health→503，chat→500
//!
//! e2e 测试在每次 launch_llama 前改写 stub-mode.txt 即可切换场景
//! （hammy.exe 的 api_call 在 spawn_blocking 线程里启动本进程）。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::Duration;

const AI_JSON: &str = r#"{"title":"E2E Stub Title","plot":"stub plot for e2e","tags":["e2e","stub"]}"#;

fn mode() -> String {
    if let Ok(m) = std::env::var("HAMMY_STUB_MODE") {
        if !m.is_empty() {
            return m;
        }
    }
    let exe = std::env::current_exe().ok().unwrap_or_default();
    if let Some(dir) = exe.parent() {
        let f = dir.join("stub-mode.txt");
        if let Ok(t) = std::fs::read_to_string(&f) {
            let t = t.trim().to_lowercase();
            if !t.is_empty() {
                return t;
            }
        }
    }
    "ok".to_string()
}

fn arg_value(flag: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    for (i, a) in args.iter().enumerate() {
        if a == flag {
            return args.get(i + 1).cloned();
        }
        if let Some(rest) = a.strip_prefix(&format!("{}=", flag)) {
            return Some(rest.to_string());
        }
    }
    None
}

fn main() {
    let m = mode();
    let port: u16 = arg_value("--port")
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(8080);
    let host = arg_value("--host").unwrap_or_else(|| "127.0.0.1".to_string());

    match m.as_str() {
        "exit" => {
            eprintln!("stub llama-server: exit mode, aborting immediately");
            println!("stub llama-server (exit)");
            std::process::exit(1);
        }
        "hang" => {
            println!("stub llama-server (hang) port={port} — sleeping forever");
            loop {
                std::thread::sleep(Duration::from_secs(3600));
            }
        }
        "ok" | "flap" => {
            let addr = format!("{host}:{port}");
            println!("stub llama-server (mode={m}) listening http://{addr}");
            let _ = std::io::stdout().flush();
            let listener = match TcpListener::bind(&addr) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("stub bind {addr} failed: {e}");
                    std::process::exit(2);
                }
            };
            let mode_owned = m.clone();
            for stream in listener.incoming() {
                match stream {
                    Ok(s) => {
                        let mode_owned = mode_owned.clone();
                        std::thread::spawn(move || handle(s, &mode_owned));
                    }
                    Err(_) => continue,
                }
            }
        }
        other => {
            eprintln!("stub llama-server: unknown mode '{other}', acting as hang");
            loop {
                std::thread::sleep(Duration::from_secs(3600));
            }
        }
    }
}

fn handle(mut stream: TcpStream, mode: &str) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    // 请求审计：追加到 exe 同目录 stub-requests.log（e2e 定位用）
    {
        let peer = stream.peer_addr().map(|a| a.to_string()).unwrap_or_default();
        let exe = std::env::current_exe().ok();
        if let Some(dir) = exe.as_ref().and_then(|e| e.parent()) {
            let mut line = format!(
                "{} peer={} mode={}\n",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis())
                    .unwrap_or(0),
                peer,
                mode
            );
            let _ = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("stub-requests.log"))
                .and_then(|mut f| f.write_all(line.as_bytes()));
            line.clear();
        }
    }
    // 读请求头（+\ body），单连接单请求
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut header_end = None;
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if header_end.is_none() {
                    if let Some(p) = find_header_end(&buf) {
                        header_end = Some(p);
                        // content-length
                        let clen = content_length(&buf[..p]);
                        let have = buf.len() - p;
                        if have >= clen {
                            break;
                        }
                    }
                } else {
                    let p = header_end.unwrap();
                    let clen = content_length(&buf[..p]);
                    if buf.len() - p >= clen {
                        break;
                    }
                }
                if buf.len() > 1 << 20 {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    let head = String::from_utf8_lossy(&buf).to_string();
    let first = head.lines().next().unwrap_or("").to_string();
    let parts: Vec<&str> = first.split_whitespace().collect();
    let method = parts.first().copied().unwrap_or("");
    let path_full = parts.get(1).copied().unwrap_or("");
    let path = path_full.split('?').next().unwrap_or("");

    let ok_mode = mode == "ok";
    let (code, body): (u16, String) = match (method, path) {
        ("GET", "/health") => {
            if ok_mode {
                (200, r#"{"status":"ok"}"#.to_string())
            } else {
                (503, r#"{"error":{"message":"stub flapping"}}"#.to_string())
            }
        }
        ("GET", "/v1/models") => (
            200,
            r#"{"object":"list","data":[{"id":"stub-model","object":"model","owned_by":"e2e-stub"}]}"#
                .to_string(),
        ),
        ("POST", "/v1/chat/completions") => {
            if ok_mode {
                let content = escape_json_string(AI_JSON);
                (
                    200,
                    format!(
                        r#"{{"id":"chatcmpl-stub","object":"chat.completion","model":"stub-model","choices":[{{"index":0,"message":{{"role":"assistant","content":"{content}"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":10,"completion_tokens":10,"total_tokens":20}}}}"#
                    ),
                )
            } else {
                (500, r#"{"error":{"message":"stub 500"}}"#.to_string())
            }
        }
        _ => (404, r#"{"error":{"message":"stub not found"}}"#.to_string()),
    };
    let reason = match code {
        200 => "OK",
        404 => "Not Found",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "OK",
    };
    let resp = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
    // HTTP/1.0 客户端 read_to_string 依赖 EOF 收尾
    let _ = stream.shutdown(std::net::Shutdown::Both);
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

fn content_length(head: &[u8]) -> usize {
    let s = String::from_utf8_lossy(head);
    for line in s.lines() {
        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            return v.trim().parse().unwrap_or(0);
        }
    }
    0
}

/// 把字符串变成可嵌入 JSON 双引号字面量的形态（本桩内容为固定 ASCII，无特殊字符）
fn escape_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

// 保留 PathBuf 导入的用途说明：模式文件位于 exe 同目录
#[allow(dead_code)]
fn _exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok()?.parent().map(|p| p.to_path_buf())
}
