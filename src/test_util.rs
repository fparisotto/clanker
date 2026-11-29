//! Test-only HTTP plumbing: a fake OpenAI-compatible server on a local socket.
//!
//! The unit tests of `agent` and `compaction` drive `LlamaCppClient` against it,
//! so no test touches the network. Each call to `fake_server` answers one
//! request per body, in order, and returns the request bodies it received.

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

/// Serve one request with a chosen status line and body. Used to test how the
/// client reports a failed request.
pub async fn fake_status_server(status: &str, body: &str) -> anyhow::Result<String> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}", listener.local_addr()?);
    let status = status.to_owned();
    let body = body.to_owned();
    tokio::spawn(async move {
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
    });
    Ok(url)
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
