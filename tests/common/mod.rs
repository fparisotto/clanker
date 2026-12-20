//! Shared test helpers: a fake OpenAI-compatible HTTP server on a local
//! socket, so no test touches the network.
//!
//! Each integration test file declares `mod common;` and gets its own copy of
//! this module. Helpers unused in a given file are expected, so dead code is
//! allowed for the whole module.
#![allow(dead_code)]

use clanker::agent::Output;
use clanker::tools::ApprovalGate;
use clanker::tools::ApprovalMode;
use clanker::tools::Decision;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

/// A gate whose answers come from `answers`, in order, with no terminal
/// involved. An exhausted list answers `Block`.
///
/// The handle resolves to the commands the gate asked, in order, once every
/// clone of the gate is dropped: a test that drops the gate it was given can
/// `await` it to learn what was asked.
pub fn gate_answering(answers: Vec<Decision>) -> (ApprovalGate, JoinHandle<Vec<String>>) {
    gate_answering_in(ApprovalMode::Ask, answers)
}

/// A yolo gate with a terminal: yolo answers do not ask, taint does. The
/// tainted-gate tests need a question that only taint triggers.
pub fn gate_answering_yolo(answers: Vec<Decision>) -> (ApprovalGate, JoinHandle<Vec<String>>) {
    gate_answering_in(ApprovalMode::Yolo, answers)
}

fn gate_answering_in(
    mode: ApprovalMode,
    answers: Vec<Decision>,
) -> (ApprovalGate, JoinHandle<Vec<String>>) {
    let (tx, mut rx) = mpsc::channel(8);
    let handle = tokio::spawn(async move {
        let mut answers = std::collections::VecDeque::from(answers);
        let mut asked = Vec::new();
        while let Some(output) = rx.recv().await {
            if let Output::Approval { command, reply, .. } = output {
                let answer = answers.pop_front().unwrap_or(Decision::Block);
                let _ = reply.send(answer);
                asked.push(command);
            }
        }
        asked
    });
    (
        ApprovalGate::new(Some(tx), mode, Default::default()),
        handle,
    )
}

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

// ---------------------------------------------------------------------------
// The web fakes: canned HTTP responses for the web tool tests, with the raw
// request text recorded so a test can assert the query and the body the tool
// sent.
// ---------------------------------------------------------------------------

/// One canned HTTP response: status line, content type, extra headers, body.
pub struct WebResponse {
    pub status: &'static str,
    pub content_type: &'static str,
    pub headers: Vec<(&'static str, String)>,
    pub body: Vec<u8>,
    /// The body written in parts, with a pause between them: a multibyte
    /// character can straddle a part, the way a network splits it. Empty:
    /// the body is written in one piece.
    pub chunks: Vec<Vec<u8>>,
}

impl WebResponse {
    /// A 200 response with a body.
    pub fn new(content_type: &'static str, body: impl Into<Vec<u8>>) -> Self {
        Self {
            status: "200 OK",
            content_type,
            headers: Vec::new(),
            body: body.into(),
            chunks: Vec::new(),
        }
    }

    /// A 200 response with a string body.
    pub fn text(content_type: &'static str, body: &str) -> Self {
        Self::new(content_type, body.as_bytes().to_vec())
    }

    /// A redirection with a `Location` header.
    pub fn redirect(location: impl Into<String>) -> Self {
        Self {
            status: "302 Found",
            content_type: "text/plain",
            headers: vec![("location", location.into())],
            body: Vec::new(),
            chunks: Vec::new(),
        }
    }

    /// Set one extra header.
    #[must_use]
    pub fn with_header(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.headers.push((name, value.into()));
        self
    }

    /// Write the body in these parts, with a pause between them.
    #[must_use]
    pub fn with_chunks(mut self, chunks: Vec<Vec<u8>>) -> Self {
        self.chunks = chunks;
        self
    }
}

/// A local HTTP server that answers each connection from an ordered queue of
/// canned responses and records the raw request text (request line, headers,
/// body). Returns the client URL and the handle that resolves to the requests
/// the server read.
pub async fn fake_web_server(
    responses: Vec<WebResponse>,
) -> anyhow::Result<(String, JoinHandle<anyhow::Result<Vec<String>>>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}", listener.local_addr()?);
    let handle = tokio::spawn(async move {
        let mut requests = Vec::new();
        for response in responses {
            let (mut socket, _) = listener.accept().await?;
            requests.push(read_web_request(&mut socket).await?);
            let mut head = format!(
                "HTTP/1.1 {}\r\ncontent-type: {}\r\ncontent-length: {}\r\nconnection: close\r\n",
                response.status,
                response.content_type,
                response.body.len()
            );
            for (name, value) in &response.headers {
                head.push_str(&format!("{name}: {value}\r\n"));
            }
            head.push_str("\r\n");
            socket.write_all(head.as_bytes()).await?;
            if response.chunks.is_empty() {
                socket.write_all(&response.body).await?;
            } else {
                for chunk in &response.chunks {
                    socket.write_all(chunk).await?;
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                }
            }
            socket.shutdown().await?;
        }
        Ok(requests)
    });
    Ok((url, handle))
}

/// Read one full HTTP request (headers and body) from a socket, as text.
async fn read_web_request(socket: &mut TcpStream) -> anyhow::Result<String> {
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
            return Ok(String::from_utf8_lossy(&buf).into_owned());
        }
    }
}
