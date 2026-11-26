use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context;
use serde::Serialize;

use crate::compaction::{
    self, CompactionSettings, FileOps, estimate_tokens, find_cut_point, summary_message,
};
use crate::llamacpp_client::{
    ChatCompletionTool, ChatMessage, ChatRequest, LlamaCppClient, Model, RequestOptions,
    StreamOptions, Timings, Usage,
};
use crate::tools::{ToolPolicy, handle_tool_call};

use tokio::sync::Mutex;
use tokio::sync::mpsc::Sender;
use tokio_stream::StreamExt;
use tracing::debug;

const SYSTEM_PROMPT: &str = r#"You are an expert coding assistant operating inside 'clanker', a coding agent harness.
{{role}}{{mode_note}}

Available tools:
{{tools}}

In addition to the tools above, you may have access to other custom tools depending on the project.

Guidelines:
{{guidelines}}

{{instructions}}

Current working directory: {{cwd}}"#;

const ROLE_READ_WRITE: &str = "You help users by reading files, executing commands, editing code, \
and writing new files.";

const ROLE_READ_ONLY: &str = "You help users by investigating code: reading files, listing \
directories, and searching. You do not modify files or run commands.";

const READ_ONLY_NOTE: &str = "\nRead-only mode: you cannot create, modify, or delete files and you \
cannot run commands. Investigate with read_file, list_dir, and grep. Present proposed changes as \
diffs or instructions in your message.";

const BASE_GUIDELINES: &str = "\
- Use read_file to examine files instead of cat or sed.
- Use list_dir to explore the directory tree.
- Use grep to search file contents.
- Be concise in your responses
- Show file paths clearly when working with files";

const WRITE_GUIDELINES: &str = "\
- Use shell for file operations like ls, rg, find
- Use edit_file for precise changes (edits[].oldText must match exactly)
- When changing multiple separate locations in one file, use one edit call with multiple entries in edits[] instead of multiple edit calls
- Each edits[].oldText is matched against the original file, not after earlier edits are applied. Do not emit overlapping or nested edits. Merge nearby changes into one edit.
- Keep edits[].oldText as small as possible while still being unique in the file. Do not pad with large unchanged regions.
- Use write_file only for new files or complete rewrites.";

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
    Compaction(CompactionReport),
}

#[derive(Debug, Clone)]
pub struct CompactionReport {
    pub tokens_before: usize,
    pub tokens_after: usize,
    pub summarized_messages: usize,
    pub usage: Option<Usage>,
}

struct Response {
    message: String,
    reasoning: String,
    tool_calls: Vec<(String, String, String)>,
    finish_reason: Option<String>,
    usage: Option<Usage>,
}

struct CompactionPlan {
    model_id: String,
    options: RequestOptions,
    history_len: usize,
    start: usize,
    cut: usize,
    messages: Vec<ChatMessage>,
    previous_summary: Option<String>,
    tokens_before: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentState {
    model: Model,
    root_dir: PathBuf,
    policy: ToolPolicy,
    history: Vec<ChatMessage>,
    options: RequestOptions,
    compaction: CompactionSettings,
    last_usage: Option<(usize, usize)>,
    summary: Option<String>,
    file_ops: FileOps,
}

impl AgentState {
    pub fn new(
        model: Model,
        root_dir: PathBuf,
        policy: ToolPolicy,
        system_prompt: String,
        options: RequestOptions,
        compaction: CompactionSettings,
    ) -> Self {
        Self {
            model,
            root_dir,
            policy,
            history: vec![ChatMessage::system(system_prompt)],
            options,
            compaction,
            last_usage: None,
            summary: None,
            file_ops: FileOps::default(),
        }
    }

    pub fn context_tokens(&self) -> usize {
        let (base, from) = match self.last_usage {
            Some((tokens, len)) if len <= self.history.len() => (tokens, len),
            _ => (0, 0),
        };
        base + self.history[from..]
            .iter()
            .map(estimate_tokens)
            .sum::<usize>()
    }

    pub fn context_window(&self) -> usize {
        self.compaction.context_window
    }

    fn record_usage(&mut self, usage: &Usage) {
        let tokens = usage.prompt_tokens + usage.completion_tokens;
        self.last_usage = Some((
            usize::try_from(tokens).unwrap_or(usize::MAX),
            self.history.len(),
        ));
    }

    fn plan_compaction(&self) -> Option<CompactionPlan> {
        let start = if self.summary.is_some() { 2 } else { 1 };
        let cut = find_cut_point(&self.history, start, self.compaction.keep_recent_tokens)?;
        Some(CompactionPlan {
            model_id: self.model.id.clone(),
            options: self.options.clone(),
            history_len: self.history.len(),
            start,
            cut,
            messages: self.history[start..cut].to_vec(),
            previous_summary: self.summary.clone(),
            tokens_before: self.context_tokens(),
        })
    }

    fn apply_compaction(
        &mut self,
        plan: CompactionPlan,
        summary: compaction::Summary,
    ) -> anyhow::Result<CompactionReport> {
        anyhow::ensure!(
            self.history.len() == plan.history_len,
            "History changed during compaction"
        );
        self.file_ops.extend_from(&plan.messages);
        let kept = self.history.split_off(plan.cut);
        self.history.truncate(1);
        self.history
            .push(summary_message(&summary.text, &self.file_ops));
        self.history.extend(kept);
        self.summary = Some(summary.text);
        self.last_usage = None;
        Ok(CompactionReport {
            tokens_before: plan.tokens_before,
            tokens_after: self.context_tokens(),
            summarized_messages: plan.cut - plan.start,
            usage: summary.usage,
        })
    }

    fn request(&self) -> ChatRequest {
        ChatRequest {
            model: self.model.id.clone(),
            messages: self.history.clone(),
            options: self.options.clone(),
            stream: Some(true),
            stream_options: Some(StreamOptions {
                include_usage: true,
            }),
            tools: self.policy.schemas(),
            parallel_tool_calls: Some(true),
            cache_prompt: Some(true),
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

pub async fn build_system_prompt(
    cwd: &Path,
    context_files: &[PathBuf],
    policy: ToolPolicy,
) -> anyhow::Result<String> {
    let mut tools = String::new();
    for tool in policy.schemas().iter() {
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
    let (role, mode_note, guidelines) = match policy {
        ToolPolicy::ReadWrite => (
            ROLE_READ_WRITE,
            "",
            format!("{BASE_GUIDELINES}\n{WRITE_GUIDELINES}"),
        ),
        ToolPolicy::ReadOnly => (ROLE_READ_ONLY, READ_ONLY_NOTE, BASE_GUIDELINES.to_owned()),
    };
    let system_prompt = SYSTEM_PROMPT
        .replace("{{role}}", role)
        .replace("{{mode_note}}", mode_note)
        .replace("{{tools}}", &tools)
        .replace("{{guidelines}}", &guidelines)
        .replace("{{instructions}}", &instructions)
        .replace("{{cwd}}", &cwd.display().to_string());
    Ok(system_prompt)
}

pub async fn compact(
    state: &Mutex<AgentState>,
    client: &LlamaCppClient,
    focus: Option<&str>,
) -> anyhow::Result<Option<CompactionReport>> {
    let Some(plan) = state.lock().await.plan_compaction() else {
        return Ok(None);
    };
    let summary = compaction::summarize(
        client,
        &plan.model_id,
        &plan.options,
        &plan.messages,
        plan.previous_summary.as_deref(),
        focus,
    )
    .await
    .context("Context compaction failed")?;
    state.lock().await.apply_compaction(plan, summary).map(Some)
}

pub async fn execute(
    state: Arc<Mutex<AgentState>>,
    client: &LlamaCppClient,
    event_sender: Sender<Output>,
) -> anyhow::Result<()> {
    const MAX_EXECUTE_LOOP: u32 = 200;

    let mut loop_counter: u32 = 0;
    loop {
        let should_compact = {
            let state = state.lock().await;
            state.compaction.should_compact(state.context_tokens())
        };
        if should_compact && let Some(report) = compact(&state, client, None).await? {
            event_sender.send(Output::Compaction(report)).await?;
        }

        let request = state.lock().await.request();
        let (root_dir, policy) = {
            let state = state.lock().await;
            (state.root_dir.clone(), state.policy)
        };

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

        {
            let mut state = state.lock().await;
            if !response.message.is_empty() || !response.tool_calls.is_empty() {
                let reasoning = (!response.reasoning.is_empty()).then_some(response.reasoning);
                let calls = response
                    .tool_calls
                    .iter()
                    .map(|(id, name, args)| (id.as_str(), name.as_str(), args.as_str()));
                state.push_message(ChatMessage::assistant_response(
                    response.message,
                    reasoning,
                    calls,
                ));
            }
            if let Some(usage) = &response.usage {
                state.record_usage(usage);
            }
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

            let (success, content) = match handle_tool_call(policy, &root_dir, name, raw_args).await
            {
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
    let mut usage = None;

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
                if let Some(chunk_usage) = &response.usage {
                    usage = Some(chunk_usage.clone());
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
        usage,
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
    use crate::llamacpp_client::{Object, ReasoningEffort};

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

    fn new_state(root_dir: &Path, policy: ToolPolicy) -> Arc<Mutex<AgentState>> {
        let model = Model {
            id: "test-model".to_owned(),
            object: Object::Model,
            created: 0,
            owned_by: "test".to_owned(),
            meta: Default::default(),
            extra: Default::default(),
        };
        let mut state = AgentState::new(
            model,
            root_dir.to_path_buf(),
            policy,
            "system".to_owned(),
            RequestOptions::default(),
            CompactionSettings::for_context_window(65536),
        );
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
        let state = new_state(tempdir.path(), ToolPolicy::ReadWrite);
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
        for key in [
            "seed",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "max_tokens",
        ] {
            assert!(requests[0].get(key).is_none(), "{key}");
        }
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
        let state = new_state(tempdir.path(), ToolPolicy::ReadWrite);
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

    fn summary_body(text: &str) -> String {
        json!({"choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": text}}]})
        .to_string()
    }

    fn small_state(root_dir: &Path, policy: ToolPolicy) -> AgentState {
        let model = Model {
            id: "test-model".to_owned(),
            object: Object::Model,
            created: 0,
            owned_by: "test".to_owned(),
            meta: Default::default(),
            extra: Default::default(),
        };
        let settings = CompactionSettings {
            auto: true,
            context_window: 1000,
            reserve_tokens: 200,
            keep_recent_tokens: 100,
        };
        let options = RequestOptions {
            temperature: Some(0.5),
            seed: Some(7),
            reasoning_effort: Some(ReasoningEffort::Low),
            max_tokens: Some(100),
            ..Default::default()
        };
        AgentState::new(
            model,
            root_dir.to_path_buf(),
            policy,
            "system".to_owned(),
            options,
            settings,
        )
    }

    fn contents(messages: &Value) -> Vec<String> {
        messages
            .as_array()
            .expect("array")
            .iter()
            .map(|m| m["content"].as_str().expect("content").to_owned())
            .collect()
    }

    #[tokio::test]
    async fn test_execute_compacts_before_request() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let mut state = small_state(tempdir.path(), ToolPolicy::ReadWrite);
        // 400 + 400 + 100 estimated tokens: above 1000 - 200.
        state.push_message(ChatMessage::user_message("a".repeat(1600)));
        state.push_message(ChatMessage::assistant_response("b".repeat(1600), None, []));
        state.push_message(ChatMessage::user_message("c".repeat(400)));
        let state = Arc::new(Mutex::new(state));

        let reply = sse(&[
            delta(json!({"content": "done"}), None),
            delta(json!({}), Some("stop")),
        ]);
        let (url, server) = fake_server(vec![summary_body("## Goal\nfirst"), reply]).await?;
        let client = LlamaCppClient::new(url.as_str())?;
        let (tx, mut rx) = mpsc::channel(100);
        execute(state.clone(), &client, tx).await?;

        let requests = server.await??;
        assert_eq!(requests[0]["tools"], json!([]));
        assert_eq!(requests[0]["stream"], false);
        assert_eq!(requests[0]["seed"], 7);
        assert_eq!(requests[0]["reasoning_effort"], "low");
        assert!(requests[0].get("temperature").is_none());
        assert!(requests[0].get("max_tokens").is_none());
        assert_eq!(requests[1]["seed"], 7);
        assert_eq!(requests[1]["temperature"], 0.5);
        assert_eq!(requests[1]["max_tokens"], 100);
        assert_eq!(requests[1]["reasoning_effort"], "low");
        assert!(requests[1].get("top_k").is_none());
        let prompt = &contents(&requests[0]["messages"])[1];
        assert!(prompt.contains(&format!("[User]: {}", "a".repeat(1600))));
        assert!(prompt.contains(&format!("[Assistant]: {}", "b".repeat(1600))));
        assert!(!prompt.contains("ccc"));
        assert!(!prompt.contains("<previous-summary>"));

        let sent = contents(&requests[1]["messages"]);
        assert_eq!(sent.len(), 3);
        assert_eq!(sent[0], "system");
        assert!(sent[1].contains("<summary>\n## Goal\nfirst\n</summary>"));
        assert_eq!(sent[2], "c".repeat(400));

        let history = serde_json::to_value(state.lock().await.history().collect::<Vec<_>>())?;
        assert_eq!(contents(&history).len(), 4);

        let mut reports = Vec::new();
        while let Ok(output) = rx.try_recv() {
            if let Output::Compaction(report) = output {
                reports.push(report);
            }
        }
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].summarized_messages, 2);
        assert_eq!(reports[0].tokens_before, 902);
        assert!(reports[0].tokens_after < 300, "{}", reports[0].tokens_after);
        Ok(())
    }

    #[tokio::test]
    async fn test_compact_updates_previous_summary() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let mut state = small_state(tempdir.path(), ToolPolicy::ReadWrite);
        state.push_message(ChatMessage::user_message("first task"));
        state.push_message(ChatMessage::assistant_response(
            "",
            None,
            [("r1", "read_file", r#"{"path":"a.rs"}"#)],
        ));
        state.push_message(ChatMessage::tool_answer("r1", "fn a() {}"));
        state.push_message(ChatMessage::user_message("x".repeat(400)));
        let state = Mutex::new(state);

        let (url, server) = fake_server(vec![
            summary_body("## Goal\nfirst"),
            summary_body("## Goal\nsecond"),
        ])
        .await?;
        let client = LlamaCppClient::new(url.as_str())?;
        let report = compact(&state, &client, None).await?.expect("compacted");
        assert_eq!(report.summarized_messages, 3);

        state
            .lock()
            .await
            .push_message(ChatMessage::assistant_response("y".repeat(400), None, []));
        state
            .lock()
            .await
            .push_message(ChatMessage::user_message("z".repeat(400)));
        let report = compact(&state, &client, Some("tests"))
            .await?
            .expect("compacted");
        assert_eq!(report.summarized_messages, 2);

        let requests = server.await??;
        let prompt = &contents(&requests[1]["messages"])[1];
        assert!(prompt.contains("<previous-summary>\n## Goal\nfirst\n</previous-summary>"));
        assert!(!prompt.contains("<summary>"));
        assert!(prompt.contains(&format!("[User]: {}", "x".repeat(400))));
        assert!(!prompt.contains("first task"));
        assert!(prompt.ends_with("Additional focus: tests"));

        let history = serde_json::to_value(state.lock().await.history().collect::<Vec<_>>())?;
        let history = contents(&history);
        assert_eq!(history.len(), 3);
        assert!(history[1].contains("## Goal\nsecond"));
        assert!(history[1].contains("<read-files>\na.rs\n</read-files>"));
        assert_eq!(history[2], "z".repeat(400));
        Ok(())
    }

    #[test]
    fn test_context_tokens_uses_server_usage() {
        let tempdir = Path::new("/");
        let mut state = small_state(tempdir, ToolPolicy::ReadWrite);
        state.push_message(ChatMessage::user_message("hello"));
        assert_eq!(state.context_tokens(), 2 + 2);
        state.record_usage(&Usage {
            completion_tokens: 10,
            prompt_tokens: 90,
            total_tokens: 100,
            prompt_tokens_details: Default::default(),
            extra: Default::default(),
        });
        state.push_message(ChatMessage::tool_answer("id", "x".repeat(40)));
        assert_eq!(state.context_tokens(), 100 + 10);
    }

    #[tokio::test]
    async fn test_read_only_request_advertises_read_tools() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let reply = sse(&[
            delta(json!({"content": "done"}), None),
            delta(json!({}), Some("stop")),
        ]);
        let (url, server) = fake_server(vec![reply]).await?;
        let client = LlamaCppClient::new(url.as_str())?;
        let state = new_state(tempdir.path(), ToolPolicy::ReadOnly);
        let (tx, _rx) = mpsc::channel(100);
        execute(state, &client, tx).await?;

        let requests = server.await??;
        let names: Vec<_> = requests[0]["tools"]
            .as_array()
            .expect("tools")
            .iter()
            .map(|tool| tool["function"]["name"].as_str().expect("name").to_owned())
            .collect();
        assert_eq!(names, ["read_file", "list_dir", "grep"]);
        Ok(())
    }

    #[tokio::test]
    async fn test_read_only_refuses_write_tool_calls() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let target = tempdir.path().join("x.txt");
        let args = json!({"path": target, "content": "x"}).to_string();
        let first = sse(&[
            delta(
                json!({"tool_calls": [{"index": 0, "id": "call_w", "type": "function",
                    "function": {"name": "write_file", "arguments": args}}]}),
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
        let state = new_state(tempdir.path(), ToolPolicy::ReadOnly);
        let (tx, mut rx) = mpsc::channel(100);
        execute(state.clone(), &client, tx).await?;

        let mut refused = None;
        while let Ok(output) = rx.try_recv() {
            if let Output::ToolResult {
                name,
                success,
                output,
            } = output
            {
                assert_eq!(name, "write_file");
                refused = Some((success, output));
            }
        }
        let (success, content) = refused.expect("tool result");
        assert!(!success);
        assert!(content.contains("not permitted"), "{content}");
        assert!(!tokio::fs::try_exists(&target).await?);

        let history = serde_json::to_value(state.lock().await.history().collect::<Vec<_>>())?;
        let roles: Vec<_> = history
            .as_array()
            .expect("array")
            .iter()
            .map(|m| m["role"].as_str().expect("role").to_owned())
            .collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool", "assistant"]);
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn test_build_system_prompt_per_policy() -> anyhow::Result<()> {
        let read_only = build_system_prompt(Path::new("/repo"), &[], ToolPolicy::ReadOnly).await?;
        assert!(read_only.contains("You do not modify files or run commands"));
        assert!(read_only.contains("Read-only mode:"));
        assert!(!read_only.contains("shell"));
        assert!(!read_only.contains("edit_file"));
        assert!(!read_only.contains("write_file"));
        assert!(!read_only.contains("executing commands"));

        let read_write =
            build_system_prompt(Path::new("/repo"), &[], ToolPolicy::ReadWrite).await?;
        assert!(read_write.contains("executing commands, editing code"));
        assert!(read_write.contains("- Use shell for file operations"));
        assert!(read_write.contains("- Use write_file only for new files"));
        assert!(!read_write.contains("Read-only mode"));
        Ok(())
    }
}
