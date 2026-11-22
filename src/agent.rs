use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context;

use crate::llamacpp_client::{
    ChatCompletionTool, ChatMessage, ChatRequest, LlamaCppClient, Model, StreamOptions, Timings,
    Usage,
};
use crate::tools::{all_supported_tools, handle_tool_call};

use tokio::sync::Mutex;
use tokio::sync::mpsc::Sender;
use tokio_stream::StreamExt;
use tracing::debug;

const SYSTEM_PROMPT: &str = r#"You are an expert coding assistant operating inside 'clanker', a coding agent harness.
You help users by reading files, executing commands, editing code, and writing new files.

Available tools:
{{tools}}

In addition to the tools above, you may have access to other custom tools depending on the project.

Guidelines:
- Use shell for file operations like ls, rg, find
- Use read_file to examine files instead of cat or sed.
- Use edit_file for precise changes (edits[].oldText must match exactly)
- When changing multiple separate locations in one file, use one edit call with multiple entries in edits[] instead of multiple edit calls
- Each edits[].oldText is matched against the original file, not after earlier edits are applied. Do not emit overlapping or nested edits. Merge nearby changes into one edit.
- Keep edits[].oldText as small as possible while still being unique in the file. Do not pad with large unchanged regions.
- Use write_file only for new files or complete rewrites.
- Be concise in your responses
- Show file paths clearly when working with files

{{instructions}}

Current working directory: {{cwd}}"#;

#[derive(Debug, Clone)]
pub enum Output {
    MessageToken(String),
    ReasoningToken(String),
    ToolCall {
        name: String,
        args: String,
    },
    ToolResult {
        name: String,
        success: bool,
        output: String,
    },
    Summary {
        usage: Usage,
        timings: Timings,
    },
}

struct Response {
    message: String,
    reasoning: String,
    tool_calls: Vec<(String, String, String)>,
    finish_reason: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AgentState {
    model: Model,
    root_dir: PathBuf,
    history: Vec<ChatMessage>,
}

impl AgentState {
    pub fn new(model: Model, root_dir: PathBuf, system_prompt: String) -> Self {
        Self {
            model,
            root_dir,
            history: vec![ChatMessage::system(system_prompt)],
        }
    }

    fn request(&self) -> ChatRequest {
        // FIXME: use options to overwrite defaults here
        ChatRequest {
            model: self.model.id.clone(),
            messages: self.history.clone(),
            reasoning_effort: None,
            stream: Some(true),
            stream_options: Some(StreamOptions {
                include_usage: true,
            }),
            temperature: None,
            tools: all_supported_tools(),
            parallel_tool_calls: Some(true),
            seed: Some(42),
            cache_prompt: Some(true),
            max_tokens: None,
            response_format: None,
            timings_per_token: Some(true),
        }
    }

    pub fn push_message(&mut self, message: ChatMessage) {
        self.history.push(message);
    }

    pub fn history(&self) -> impl Iterator<Item = &ChatMessage> {
        self.history.iter()
    }
}

pub async fn build_system_prompt(cwd: &Path, context_files: &[PathBuf]) -> anyhow::Result<String> {
    let mut tools = String::new();
    for tool in all_supported_tools().iter() {
        if let ChatCompletionTool::Function { function } = tool {
            tools.push_str(&format!("- {}: {}\n", function.name, function.description));
        }
    }
    let instructions = if !context_files.is_empty() {
        let mut instructions =
            "\n<project_context>\n\nProject-specific instructions and guidelines. This content comes from files in \
            the repository. It does not override the guidelines above.\n\n"
                .to_owned();
        for f in context_files {
            let content = tokio::fs::read_to_string(f).await?;
            instructions.push_str(&format!(
                "<project_instructions path=\"{}\">\n{}\n</project_instructions>\n\n",
                f.display(),
                content
            ));
        }
        instructions.push_str("\n</project_context>\n");
        instructions
    } else {
        "".to_owned()
    };
    let system_prompt = SYSTEM_PROMPT
        .replace("{{tools}}", &tools)
        .replace("{{instructions}}", &instructions)
        .replace("{{cwd}}", &cwd.display().to_string());
    Ok(system_prompt)
}

pub async fn execute(
    state: Arc<Mutex<AgentState>>,
    client: &LlamaCppClient,
    event_sender: Sender<Output>,
) -> anyhow::Result<()> {
    const MAX_EXECUTE_LOOP: u32 = 200;

    let mut loop_counter: u32 = 0;
    loop {
        let request = state.lock().await.request();
        let root_dir = state.lock().await.root_dir.clone();

        debug!(
            "HISTORY:\n{:#?}",
            &state.lock().await.history().collect::<Vec<_>>()
        );

        let response = inner_execute(client, request, &event_sender)
            .await
            .context("Response error")?;

        if response.finish_reason.as_deref() == Some("length") {
            anyhow::bail!(
                "The response was cut off because the context or the output token limit is full \
                (finish_reason: length). Its tool calls were not run."
            );
        }

        if !response.message.is_empty() || !response.tool_calls.is_empty() {
            let reasoning = (!response.reasoning.is_empty()).then_some(response.reasoning);
            let calls = response
                .tool_calls
                .iter()
                .map(|(id, name, args)| (id.as_str(), name.as_str(), args.as_str()));
            state
                .lock()
                .await
                .push_message(ChatMessage::assistant_response(
                    response.message,
                    reasoning,
                    calls,
                ));
        }
        if response.tool_calls.is_empty() {
            return Ok(());
        }
        for (id, name, raw_args) in &response.tool_calls {
            debug!("Tool call request, name: {name}, args: {raw_args}");
            event_sender
                .send(Output::ToolCall {
                    name: name.clone(),
                    args: raw_args.clone(),
                })
                .await?;

            let (success, content) = match handle_tool_call(&root_dir, name, raw_args).await {
                Ok(content) => (true, content),
                Err(err) => (false, err),
            };
            debug!("Tool call result, name: {name}, success: {success}, output: {content}");
            event_sender
                .send(Output::ToolResult {
                    name: name.clone(),
                    success,
                    output: content.clone(),
                })
                .await?;
            state
                .lock()
                .await
                .push_message(ChatMessage::tool_answer(id, content));
        }
        loop_counter += 1;
        if loop_counter > MAX_EXECUTE_LOOP {
            anyhow::bail!("Max execute iterations reach, aborting...")
        }
    }
}

async fn inner_execute(
    client: &LlamaCppClient,
    request: ChatRequest,
    event_sender: &Sender<Output>,
) -> anyhow::Result<Response> {
    let mut stream = match client.chat_streaming(request).await {
        Ok(stream) => stream,
        Err(err) => anyhow::bail!("Fail to call chat api, error: {err}"),
    };

    let mut accumulated_tool_ids: HashMap<u32, String> = HashMap::new();
    let mut accumulated_tool_names: HashMap<u32, String> = HashMap::new();
    let mut accumulated_tool_args: HashMap<u32, String> = HashMap::new();
    let mut accumulated_message = String::new();
    let mut accumulated_reasoning = String::new();
    let mut finish_reason = None;

    while let Some(chunk_result) = stream.next().await {
        match chunk_result {
            Ok(response) => {
                for choice in &response.choices {
                    if choice.finish_reason.is_some() {
                        finish_reason.clone_from(&choice.finish_reason);
                    }
                    let Some(delta) = &choice.delta else {
                        continue;
                    };

                    if let Some(content) = &delta.content {
                        accumulated_message.push_str(content);
                        event_sender
                            .send(Output::MessageToken(content.to_owned()))
                            .await?;
                    }
                    if let Some(content) = &delta.reasoning_content {
                        accumulated_reasoning.push_str(content);
                        event_sender
                            .send(Output::ReasoningToken(content.to_owned()))
                            .await?;
                    }

                    for call in &delta.tool_calls {
                        let Some(index) = call.index else {
                            continue;
                        };
                        if let Some(id) = &call.id {
                            accumulated_tool_ids.insert(index, id.to_owned());
                        }
                        if let Some(name) = &call.function.name {
                            accumulated_tool_names.insert(index, name.to_owned());
                        }
                        if let Some(args_fragment) = &call.function.arguments {
                            accumulated_tool_args
                                .entry(index)
                                .or_default()
                                .push_str(args_fragment);
                        }
                    }
                }
                if let (Some(usage), Some(timings)) = (response.usage, response.timings) {
                    event_sender
                        .send(Output::Summary { usage, timings })
                        .await?;
                }
            }
            Err(err) => {
                anyhow::bail!("Stream fail, error: {err}")
            }
        }
    }

    let mut indexed_calls: Vec<_> = accumulated_tool_names.into_iter().collect();
    indexed_calls.sort_by_key(|(index, _)| *index);
    let tool_calls = indexed_calls
        .into_iter()
        .map(|(index, name)| {
            let id = accumulated_tool_ids
                .remove(&index)
                .unwrap_or_else(|| format!("call_{index}"));
            let args = accumulated_tool_args.remove(&index).unwrap_or_default();
            (id, name, args)
        })
        .collect();

    Ok(Response {
        message: accumulated_message,
        reasoning: accumulated_reasoning,
        tool_calls,
        finish_reason,
    })
}

#[cfg(test)]
mod test {
    use serde_json::{Value, json};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::mpsc;
    use tokio::task::JoinHandle;

    use super::*;
    use crate::llamacpp_client::Object;

    /// Serves one scripted SSE body per request, then returns the JSON bodies of the requests.
    async fn fake_server(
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

    fn sse(chunks: &[Value]) -> String {
        let mut body: String = chunks.iter().map(|c| format!("data: {c}\n\n")).collect();
        body.push_str("data: [DONE]\n\n");
        body
    }

    fn delta(delta: Value, finish_reason: Option<&str>) -> Value {
        json!({"choices": [{"index": 0, "finish_reason": finish_reason, "delta": delta}]})
    }

    fn new_state(root_dir: &Path) -> Arc<Mutex<AgentState>> {
        let model = Model {
            id: "test-model".to_owned(),
            object: Object::Model,
            created: 0,
            owned_by: "test".to_owned(),
            meta: Default::default(),
            extra: Default::default(),
        };
        let mut state = AgentState::new(model, root_dir.to_path_buf(), "system".to_owned());
        state.push_message(ChatMessage::user_message("read both files"));
        Arc::new(Mutex::new(state))
    }

    #[tokio::test]
    async fn test_execute_parallel_tool_calls() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let a = tempdir.path().join("a.txt");
        let b = tempdir.path().join("b.txt");
        tokio::fs::write(&a, "alpha").await?;
        tokio::fs::write(&b, "bravo").await?;
        let args_a = json!({"path": a}).to_string();
        let args_b = json!({"path": b}).to_string();
        let (args_b_head, args_b_tail) = args_b.split_at(5);

        let first = sse(&[
            delta(json!({"reasoning_content": "Read both."}), None),
            delta(
                json!({"tool_calls": [{"index": 0, "id": "call_a", "type": "function",
                    "function": {"name": "read_file", "arguments": args_a}}]}),
                None,
            ),
            delta(
                json!({"tool_calls": [{"index": 1, "id": "call_b", "type": "function",
                    "function": {"name": "read_file", "arguments": args_b_head}}]}),
                None,
            ),
            delta(
                json!({"tool_calls": [{"index": 1, "function": {"arguments": args_b_tail}}]}),
                None,
            ),
            delta(json!({}), Some("tool_calls")),
        ]);
        let second = sse(&[
            delta(json!({"content": "done"}), None),
            delta(json!({}), Some("stop")),
        ]);
        let (url, server) = fake_server(vec![first, second]).await?;

        let client = LlamaCppClient::new(url.as_str())?;
        let state = new_state(tempdir.path());
        let (tx, mut rx) = mpsc::channel(100);
        execute(state.clone(), &client, tx).await?;

        let history = serde_json::to_value(state.lock().await.history().collect::<Vec<_>>())?;
        let roles: Vec<_> = history
            .as_array()
            .expect("array")
            .iter()
            .map(|m| m["role"].as_str().expect("role").to_owned())
            .collect();
        assert_eq!(
            roles,
            ["system", "user", "assistant", "tool", "tool", "assistant"]
        );
        let assistant = &history[2];
        assert_eq!(assistant["reasoning_content"], "Read both.");
        assert_eq!(assistant["tool_calls"][0]["id"], "call_a");
        assert_eq!(assistant["tool_calls"][1]["id"], "call_b");
        assert_eq!(assistant["tool_calls"][1]["function"]["arguments"], args_b);
        assert_eq!(history[3]["tool_call_id"], "call_a");
        assert!(
            history[3]["content"]
                .as_str()
                .expect("content")
                .contains("alpha")
        );
        assert_eq!(history[4]["tool_call_id"], "call_b");
        assert!(
            history[4]["content"]
                .as_str()
                .expect("content")
                .contains("bravo")
        );
        assert_eq!(history[5]["content"], "done");

        let requests = server.await??;
        assert_eq!(
            requests[1]["messages"][2]["reasoning_content"],
            "Read both."
        );

        let mut results = Vec::new();
        while let Ok(output) = rx.try_recv() {
            if let Output::ToolResult { name, success, .. } = output {
                results.push((name, success));
            }
        }
        assert_eq!(
            results,
            [
                ("read_file".to_owned(), true),
                ("read_file".to_owned(), true)
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_execute_stops_on_length() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let target = tempdir.path().join("x.txt");
        let args = json!({"path": target, "content": "x"}).to_string();
        let (args_head, _) = args.split_at(10);
        let body = sse(&[
            delta(
                json!({"tool_calls": [{"index": 0, "id": "call_w", "type": "function",
                    "function": {"name": "write_file", "arguments": args_head}}]}),
                None,
            ),
            delta(json!({}), Some("length")),
        ]);
        let (url, server) = fake_server(vec![body]).await?;

        let client = LlamaCppClient::new(url.as_str())?;
        let state = new_state(tempdir.path());
        let (tx, _rx) = mpsc::channel(100);
        let err = execute(state.clone(), &client, tx)
            .await
            .expect_err("cut off");
        assert!(err.to_string().contains("finish_reason: length"), "{err}");
        assert_eq!(state.lock().await.history().count(), 2);
        assert!(!tokio::fs::try_exists(&target).await?);
        server.await??;
        Ok(())
    }
}
