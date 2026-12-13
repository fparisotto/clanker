//! Shared test helpers: a fake OpenAI-compatible HTTP server on a local
//! socket, so no test touches the network.
//!
//! Each integration test file declares `mod common;` and gets its own copy of
//! this module. Helpers unused in a given file are expected, so dead code is
//! allowed for the whole module.
#![allow(dead_code)]

use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

/// Serve `bodies`, one per connection. Returns the client URL and the handle
/// that resolves to the request bodies the server read.
pub async fn fake_server(
    bodies: Vec<String>,
) -> anyhow::Result<(String, JoinHandle<anyhow::Result<Vec<Value>>>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}", listener.local_addr()?);
    let handle = tokio::spawn(async move {
        let mut requests = Vec::new();
        for body in bodies {
            let (mut socket, _) = listener.accept().await?;
            requests.push(serde_json::from_slice(
                &read_request_body(&mut socket).await?,
            )?);
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\
                connection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await?;
            socket.shutdown().await?;
        }
        Ok(requests)
    });
    Ok((url, handle))
}

/// A local HTTP server that answers every request with a fixed status line
/// and body, so a client's non-2xx path can be tested.
pub async fn fake_status_server(status: &str, body: &str) -> anyhow::Result<String> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}", listener.local_addr()?);
    let status = status.to_owned();
    let body = body.to_owned();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let _ = read_request_body(&mut socket).await;
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                connection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = socket.write_all(response.as_bytes()).await;
            let _ = socket.shutdown().await;
        }
    });
    Ok(url)
}

/// A local HTTP server that answers each connection from an ordered queue of
/// `(status, body)` responses: a 2xx status serves an SSE body like
/// [`fake_server`], anything else a JSON error body. Returns the client URL
/// and the handle that resolves to the request bodies the server read.
pub async fn fake_server_with_responses(
    responses: Vec<(&'static str, String)>,
) -> anyhow::Result<(String, JoinHandle<anyhow::Result<Vec<Value>>>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}", listener.local_addr()?);
    let handle = tokio::spawn(async move {
        let mut requests = Vec::new();
        for (status, body) in responses {
            let (mut socket, _) = listener.accept().await?;
            requests.push(serde_json::from_slice(
                &read_request_body(&mut socket).await?,
            )?);
            let content_type = if status.starts_with('2') {
                "text/event-stream"
            } else {
                "application/json"
            };
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\n\
                connection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await?;
            socket.flush().await?;
            socket.shutdown().await?;
        }
        Ok(requests)
    });
    Ok((url, handle))
}

/// Server usage object. `None` reasoning means the engine does not report
/// the split, so the key is absent, not zero.
pub fn usage(prompt: u64, completion: u64, reasoning: Option<u64>, cached: u64) -> Value {
    let mut value = serde_json::json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached},
    });
    if let Some(tokens) = reasoning {
        value["completion_tokens_details"] = serde_json::json!({"reasoning_tokens": tokens});
    }
    value
}

/// A `chat_sync` body carrying a finished summary message.
pub fn summary_body(text: &str, usage: Value) -> String {
    serde_json::json!({"choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": text}}], "usage": usage})
    .to_string()
}

async fn read_request_body(socket: &mut TcpStream) -> anyhow::Result<Vec<u8>> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = socket.read(&mut chunk).await?;
        anyhow::ensure!(n > 0, "connection closed before the request ended");
        buf.extend_from_slice(&chunk[..n]);
        let Some(header_end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
            continue;
        };
        let headers = String::from_utf8_lossy(&buf[..header_end]).to_lowercase();
        let length: usize = headers
            .lines()
            .find_map(|line| line.strip_prefix("content-length:"))
            .map(|value| value.trim().parse())
            .transpose()?
            .unwrap_or(0);
        let body_start = header_end + 4;
        if buf.len() >= body_start + length {
            return Ok(buf[body_start..body_start + length].to_vec());
        }
    }
}
