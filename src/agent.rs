//! The agent loop: build the system prompt, stream model calls, dispatch
//! their tool calls, feed the results back, and keep the session state
//! (history, compaction, token ledger).

use std::collections::{BTreeMap, HashMap};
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

/// Events of one turn, streamed from the agent to the UI renderer.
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
    Summary(LastCall),
    Compaction(CompactionReport),
}

/// One finished model call, with the numbers the server reported.
#[derive(Debug, Clone, Serialize)]
pub struct LastCall {
    pub reason: TokenReason,
    pub usage: Usage,
    /// `None` for calls that do not stream: the summarizer uses `chat_sync`.
    pub timings: Option<Timings>,
    pub finish_reason: Option<String>,
}

/// Why the tokens were spent. One variant per model call site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum TokenReason {
    Agent,
    Compaction,
}

/// Sum of the server-reported usage of every call of one reason.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct TokenRow {
    pub calls: u32,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub cached_tokens: u64,
    /// `None` when any call in this row came from an engine that does not
    /// report the split. Never an estimate.
    pub reasoning_tokens: Option<u64>,
}

/// Session token accounting: one row per reason, summed from server-reported
/// usage.
#[derive(Debug, Clone, Default, Serialize)]
pub struct TokenLedger {
    rows: BTreeMap<TokenReason, TokenRow>,
}

impl TokenLedger {
    /// Add one finished call. Numbers come from the server, this only sums.
    pub fn record(&mut self, reason: TokenReason, usage: &Usage) {
        let row = self.rows.entry(reason).or_default();
        row.calls += 1;
        row.prompt_tokens += usage.prompt_tokens;
        row.completion_tokens += usage.completion_tokens;
        row.total_tokens += usage
            .total_tokens
            .max(usage.prompt_tokens + usage.completion_tokens);
        row.cached_tokens += usage.cached_tokens().unwrap_or_default();
        row.reasoning_tokens = match (row.reasoning_tokens, usage.reasoning_tokens()) {
            (Some(sum), Some(tokens)) => Some(sum + tokens),
            // The first call of the row decides whether the row has a split.
            (None, tokens) if row.calls == 1 => tokens,
            _ => None,
        };
    }

    /// The row of one reason, default when that reason never ran.
    pub fn row(&self, reason: TokenReason) -> TokenRow {
        self.rows.get(&reason).copied().unwrap_or_default()
    }

    /// The sum over all rows.
    pub fn totals(&self) -> TokenRow {
        let mut total = TokenRow::default();
        for row in self.rows.values() {
            total.calls += row.calls;
            total.prompt_tokens += row.prompt_tokens;
            total.completion_tokens += row.completion_tokens;
            total.total_tokens += row.total_tokens;
            total.cached_tokens += row.cached_tokens;
            total.reasoning_tokens = match (total.reasoning_tokens, row.reasoning_tokens) {
                (Some(sum), Some(tokens)) => Some(sum + tokens),
                (None, tokens) if total.calls == row.calls => tokens,
                _ => None,
            };
        }
        total
    }
}

/// What one compaction did, for the UI line.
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

/// The session: model, tool policy, chat history, and the numbers that drive
/// compaction and the token report.
#[derive(Debug, Clone, Serialize)]
pub struct AgentState {
    model: Model,
    root_dir: PathBuf,
    policy: ToolPolicy,
    history: Vec<ChatMessage>,
    options: RequestOptions,
    compaction: CompactionSettings,
    last_usage: Option<(usize, usize)>,
    tokens: TokenLedger,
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
            tokens: TokenLedger::default(),
            summary: None,
            file_ops: FileOps::default(),
        }
    }

    /// Current context size: the last server-reported prompt size plus the
    /// estimated size of the messages added since.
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

    /// The context window the compaction settings target.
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

    /// Session token accounting, separate from `record_usage`, which only
    /// sizes the context for compaction.
    fn record_tokens(&mut self, reason: TokenReason, usage: &Usage) {
        self.tokens.record(reason, usage);
    }

    /// A copy of the session token ledger.
    pub fn tokens(&self) -> TokenLedger {
        self.tokens.clone()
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
        if let Some(usage) = &summary.usage {
            self.record_tokens(TokenReason::Compaction, usage);
        }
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

    /// Append one message to the history.
    pub fn push_message(&mut self, message: ChatMessage) {
        self.history.push(message);
    }

    /// The chat history, oldest first.
    pub fn history(&self) -> impl Iterator<Item = &ChatMessage> {
        self.history.iter()
    }
}

/// Fill the system prompt template: role, tool list, guidelines, project
/// context files and the working directory.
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

/// Summarize the oldest messages into a single summary message. `focus`
/// steers the summary. Returns `None` when there is nothing to compact.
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

/// Run turns until the model stops calling tools: stream the response,
/// dispatch its tool calls, feed the results back, and compact the history
/// when the context is full. Events go to `event_sender` for the UI.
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

        let response = inner_execute(client, request, TokenReason::Agent, &event_sender)
            .await
            .context("Response error")?;

        // Record before the bail below: a turn cut off by the token limit
        // still spent the tokens it is charged for.
        if let Some(usage) = &response.usage {
            state.lock().await.record_tokens(TokenReason::Agent, usage);
        }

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
    reason: TokenReason,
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
    let mut timings = None;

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
                if let Some(chunk_timings) = &response.timings {
                    timings = Some(chunk_timings.clone());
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

    // One report per call, sent after the stream ends so it carries the final
    // usage, timings and finish reason.
    if let Some(usage) = &usage {
        event_sender
            .send(Output::Summary(LastCall {
                reason,
                usage: usage.clone(),
                timings: timings.clone(),
                finish_reason: finish_reason.clone(),
            }))
            .await?;
    }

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
    use tokio::sync::mpsc;

    use super::*;
    use crate::llamacpp_client::{Object, ReasoningEffort};
    use crate::test_util::{fake_server, fake_status_server, summary_body, usage};

    fn sse(chunks: &[Value]) -> String {
        let mut body: String = chunks.iter().map(|c| format!("data: {c}\n\n")).collect();
        body.push_str("data: [DONE]\n\n");
        body
    }

    fn delta(delta: Value, finish_reason: Option<&str>) -> Value {
        json!({"choices": [{"index": 0, "finish_reason": finish_reason, "delta": delta}]})
    }

    /// Server usage object. `None` reasoning means the engine does not report
    /// the split, so the key is absent, not zero.
    fn usage_chunk(prompt: u64, completion: u64, reasoning: Option<u64>, cached: u64) -> Value {
        json!({
            "choices": [],
            "usage": usage(prompt, completion, reasoning, cached),
            "timings": {
                "cache_n": cached,
                "prompt_n": prompt - cached,
                "prompt_ms": 100.0,
                "prompt_per_token_ms": 1.0,
                "prompt_per_second": 1000.0,
                "predicted_n": completion,
                "predicted_ms": 100.0,
                "predicted_per_token_ms": 1.0,
                "predicted_per_second": 1000.0,
            },
        })
    }

    fn new_state(root_dir: &Path, policy: ToolPolicy) -> Arc<Mutex<AgentState>> {
        let model = Model {
            id: "test-model".to_owned(),
            object: Some(Object::Model),
            created: 0,
            owned_by: Some("test".to_owned()),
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
            usage_chunk(500, 30, Some(10), 100),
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
        let agent = state.lock().await.tokens().row(TokenReason::Agent);
        assert_eq!(
            (agent.calls, agent.prompt_tokens, agent.completion_tokens),
            (1, 500, 30)
        );
        assert!(!tokio::fs::try_exists(&target).await?);
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn test_execute_stops_at_max_loop() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        // The model asks for the same tool call every turn, so the loop only
        // ends on its own cap: 201 turns is one past MAX_EXECUTE_LOOP.
        let args = json!({"path": tempdir.path()}).to_string();
        let body = sse(&[
            delta(
                json!({"tool_calls": [{"index": 0, "id": "call_l", "type": "function",
                    "function": {"name": "list_dir", "arguments": args}}]}),
                None,
            ),
            usage_chunk(10, 5, None, 0),
        ]);
        let (url, server) = fake_server(vec![body; 201]).await?;

        let client = LlamaCppClient::new(url.as_str())?;
        let state = new_state(tempdir.path(), ToolPolicy::ReadWrite);
        let (tx, mut rx) = mpsc::channel(100);
        // Two events per turn, more than the channel holds, so they have to be
        // drained while the loop runs.
        let drain = tokio::spawn(async move {
            let mut events = 0;
            while rx.recv().await.is_some() {
                events += 1;
            }
            events
        });
        let err = execute(state.clone(), &client, tx)
            .await
            .expect_err("max loop");
        assert_eq!(err.to_string(), "Max execute iterations reach, aborting...");
        // One turn is a tool call, its result and the summary of the response.
        assert_eq!(drain.await?, 3 * 201);
        // The system prompt and the user message, then 201 turns of
        // (assistant, tool result).
        assert_eq!(state.lock().await.history().count(), 2 + 2 * 201);
        assert_eq!(
            state.lock().await.tokens().row(TokenReason::Agent).calls,
            201
        );
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn test_execute_synthesizes_missing_tool_call_id() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let args = json!({"path": tempdir.path()}).to_string();
        // Servers do send a tool call delta with no id. The assistant message and
        // its tool answers still have to pair up, so the id is synthesized.
        let body = sse(&[
            delta(
                json!({"tool_calls": [{"index": 0, "id": "call_w", "type": "function",
                    "function": {"name": "list_dir", "arguments": args}}]}),
                None,
            ),
            delta(
                json!({"tool_calls": [{"index": 1, "type": "function",
                    "function": {"name": "list_dir", "arguments": args}}]}),
                None,
            ),
            delta(json!({}), Some("stop")),
            usage_chunk(20, 5, None, 0),
        ]);
        let done = sse(&[
            delta(json!({"content": "done"}), Some("stop")),
            usage_chunk(22, 2, None, 0),
        ]);
        let (url, server) = fake_server(vec![body, done]).await?;

        let client = LlamaCppClient::new(url.as_str())?;
        let state = new_state(tempdir.path(), ToolPolicy::ReadWrite);
        let (tx, mut rx) = mpsc::channel(100);
        execute(state.clone(), &client, tx).await?;

        let mut results = Vec::new();
        while let Ok(output) = rx.try_recv() {
            if let Output::ToolResult { name, success, .. } = output {
                results.push((name, success));
            }
        }
        assert_eq!(
            results,
            [("list_dir".to_owned(), true), ("list_dir".to_owned(), true)]
        );

        let state = state.lock().await;
        let history = state.history().collect::<Vec<_>>();
        let calls: Vec<_> = history
            .iter()
            .flat_map(|message| message.tool_calls.iter().flatten())
            .map(|call| call.id.as_deref())
            .collect();
        assert_eq!(calls, [Some("call_w"), Some("call_1")]);
        let answers: Vec<_> = history
            .iter()
            .filter_map(|message| message.tool_call_id.as_deref())
            .collect();
        assert_eq!(answers, ["call_w", "call_1"]);
        drop(state);
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn test_execute_ignores_tool_call_delta_without_index() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        // A delta with no index cannot be placed in the accumulating call list,
        // so it is dropped and the turn ends as a plain message.
        let body = sse(&[
            delta(
                json!({"content": "done", "tool_calls": [{"id": "no-index", "type": "function",
                    "function": {"name": "list_dir", "arguments": "{}"}}]}),
                Some("stop"),
            ),
            usage_chunk(20, 3, None, 0),
        ]);
        let (url, server) = fake_server(vec![body]).await?;

        let client = LlamaCppClient::new(url.as_str())?;
        let state = new_state(tempdir.path(), ToolPolicy::ReadWrite);
        let (tx, mut rx) = mpsc::channel(100);
        execute(state.clone(), &client, tx).await?;

        let mut tool_results = 0;
        while let Ok(output) = rx.try_recv() {
            if matches!(output, Output::ToolResult { .. }) {
                tool_results += 1;
            }
        }
        assert_eq!(tool_results, 0);
        let state = state.lock().await;
        let history = state.history().collect::<Vec<_>>();
        // System prompt, user message, the assistant answer. No tool messages.
        assert_eq!(history.len(), 3);
        assert_eq!(history[2].content, "done");
        assert!(history[2].tool_calls.is_none());
        assert_eq!(state.tokens().row(TokenReason::Agent).calls, 1);
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn test_execute_reports_chat_request_failure() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let url =
            fake_status_server("500 Internal Server Error", r#"{"error":"no slots"}"#).await?;
        let client = LlamaCppClient::new(url.as_str())?;
        let state = new_state(tempdir.path(), ToolPolicy::ReadWrite);
        let (tx, _rx) = mpsc::channel(100);
        let err = execute(state.clone(), &client, tx)
            .await
            .expect_err("request failed");
        // The server body has to reach the user, it is the whole explanation.
        let msg = format!("{err:#}");
        assert!(
            msg.starts_with("Response error: Fail to call chat api, error: HTTP 500"),
            "{msg}"
        );
        assert!(msg.contains("no slots"), "{msg}");
        // The system prompt and the user message, nothing added by the turn.
        assert_eq!(state.lock().await.history().count(), 2);
        assert_eq!(state.lock().await.tokens().row(TokenReason::Agent).calls, 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_execute_reports_stream_failure() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        // llama.cpp reports a mid-stream failure as an in-band error chunk.
        let body = sse(&[json!({"error": {"message": "slot is busy"}})]);
        let (url, server) = fake_server(vec![body]).await?;
        let client = LlamaCppClient::new(url.as_str())?;
        let state = new_state(tempdir.path(), ToolPolicy::ReadWrite);
        let (tx, _rx) = mpsc::channel(100);
        let err = execute(state.clone(), &client, tx)
            .await
            .expect_err("stream failed");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("Stream fail, error: Server error: slot is busy"),
            "{msg}"
        );
        assert_eq!(state.lock().await.history().count(), 2);
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn test_execute_sends_summary_event() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let reply = sse(&[
            delta(json!({"content": "done"}), Some("stop")),
            usage_chunk(100, 20, Some(5), 40),
        ]);
        let (url, server) = fake_server(vec![reply]).await?;
        let client = LlamaCppClient::new(url.as_str())?;
        let state = new_state(tempdir.path(), ToolPolicy::ReadWrite);
        let (tx, mut rx) = mpsc::channel(100);
        execute(state.clone(), &client, tx).await?;

        let mut summaries = Vec::new();
        while let Ok(output) = rx.try_recv() {
            if let Output::Summary(call) = output {
                summaries.push(call);
            }
        }
        assert_eq!(summaries.len(), 1);
        let call = &summaries[0];
        assert_eq!(call.reason, TokenReason::Agent);
        assert_eq!(
            (call.usage.prompt_tokens, call.usage.completion_tokens),
            (100, 20)
        );
        assert_eq!(call.usage.reasoning_tokens(), Some(5));
        assert_eq!(call.finish_reason.as_deref(), Some("stop"));
        // A streamed call carries the server timings.
        assert_eq!(call.timings.as_ref().expect("timings").predicted_n, 20);
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn test_execute_without_usage_sends_no_summary() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        // A stream that reports no usage produces no token report.
        let reply = sse(&[delta(json!({"content": "done"}), Some("stop"))]);
        let (url, server) = fake_server(vec![reply]).await?;
        let client = LlamaCppClient::new(url.as_str())?;
        let state = new_state(tempdir.path(), ToolPolicy::ReadWrite);
        let (tx, mut rx) = mpsc::channel(100);
        execute(state.clone(), &client, tx).await?;

        let mut summaries = 0;
        while let Ok(output) = rx.try_recv() {
            if matches!(output, Output::Summary(_)) {
                summaries += 1;
            }
        }
        assert_eq!(summaries, 0);
        assert_eq!(state.lock().await.tokens().row(TokenReason::Agent).calls, 0);
        server.await??;
        Ok(())
    }

    fn small_state(root_dir: &Path, policy: ToolPolicy) -> AgentState {
        let model = Model {
            id: "test-model".to_owned(),
            object: Some(Object::Model),
            created: 0,
            owned_by: Some("test".to_owned()),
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
            usage_chunk(1200, 40, Some(15), 1000),
        ]);
        let (url, server) = fake_server(vec![
            summary_body("## Goal\nfirst", usage(900, 60, Some(20), 0)),
            reply,
        ])
        .await?;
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

        let tokens = state.lock().await.tokens();
        let agent = tokens.row(TokenReason::Agent);
        assert_eq!(
            (
                agent.calls,
                agent.prompt_tokens,
                agent.completion_tokens,
                agent.cached_tokens,
                agent.reasoning_tokens
            ),
            (1, 1200, 40, 1000, Some(15))
        );
        let compaction = tokens.row(TokenReason::Compaction);
        assert_eq!(
            (
                compaction.calls,
                compaction.prompt_tokens,
                compaction.completion_tokens,
                compaction.reasoning_tokens
            ),
            (1, 900, 60, Some(20))
        );
        let totals = tokens.totals();
        assert_eq!(
            (
                totals.calls,
                totals.prompt_tokens,
                totals.completion_tokens,
                totals.total_tokens,
                totals.reasoning_tokens
            ),
            (2, 2100, 100, 2200, Some(35))
        );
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
            summary_body("## Goal\nfirst", usage(100, 10, Some(4), 0)),
            summary_body("## Goal\nsecond", usage(120, 12, Some(6), 0)),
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

    #[tokio::test]
    async fn test_compact_returns_none_when_history_is_small() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let state = Arc::new(Mutex::new(small_state(
            tempdir.path(),
            ToolPolicy::ReadWrite,
        )));
        // The fake server has no body queued, a request would hang the test.
        let (url, server) = fake_server(vec![]).await?;
        let client = LlamaCppClient::new(url.as_str())?;
        assert!(compact(&state, &client, None).await?.is_none());
        assert_eq!(server.await??.len(), 0);
        // The system prompt is the only message, nothing to cut.
        assert_eq!(state.lock().await.history().count(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn test_compact_runs_when_auto_is_off() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let mut state = small_state(tempdir.path(), ToolPolicy::ReadWrite);
        state.compaction.auto = false;
        state.push_message(ChatMessage::user_message("a".repeat(1600)));
        state.push_message(ChatMessage::assistant_response("b".repeat(1600), None, []));
        let state = Arc::new(Mutex::new(state));

        let (url, server) = fake_server(vec![summary_body(
            "## Goal\nmanual",
            usage(900, 60, None, 0),
        )])
        .await?;
        let client = LlamaCppClient::new(url.as_str())?;
        // auto: false only stops the automatic path, /compact is explicit.
        let report = compact(&state, &client, None)
            .await?
            .expect("manual compaction");
        // The newest assistant reply stays inside keep_recent_tokens.
        assert_eq!(report.summarized_messages, 1);
        assert_eq!(server.await??.len(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn test_execute_skips_compaction_when_auto_is_off() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let mut state = small_state(tempdir.path(), ToolPolicy::ReadWrite);
        state.compaction.auto = false;
        // Same size as test_execute_compacts_before_request: over the threshold.
        state.push_message(ChatMessage::user_message("a".repeat(1600)));
        state.push_message(ChatMessage::assistant_response("b".repeat(1600), None, []));
        let state = Arc::new(Mutex::new(state));

        let reply = sse(&[
            delta(json!({"content": "done"}), None),
            delta(json!({}), Some("stop")),
            usage_chunk(1200, 40, Some(15), 1000),
        ]);
        let (url, server) = fake_server(vec![reply]).await?;
        let client = LlamaCppClient::new(url.as_str())?;
        let (tx, mut rx) = mpsc::channel(100);
        execute(state.clone(), &client, tx).await?;

        // One request: the summarizer is never called.
        let requests = server.await??;
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0]["stream"], true);
        // The full history goes to the model, nothing is folded into a summary.
        let sent = contents(&requests[0]["messages"]);
        assert_eq!(sent, ["system", &"a".repeat(1600), &"b".repeat(1600)]);
        let mut compactions = 0;
        while let Ok(output) = rx.try_recv() {
            if matches!(output, Output::Compaction(_)) {
                compactions += 1;
            }
        }
        assert_eq!(compactions, 0);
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
            completion_tokens_details: Default::default(),
            extra: Default::default(),
        });
        state.push_message(ChatMessage::tool_answer("id", "x".repeat(40)));
        assert_eq!(state.context_tokens(), 100 + 10);
    }

    /// The same server numbers as a parsed `Usage`, so the ledger tests read
    /// the deserialization path.
    fn server_usage(prompt: u64, completion: u64, reasoning: Option<u64>, cached: u64) -> Usage {
        serde_json::from_value(usage(prompt, completion, reasoning, cached)).expect("usage")
    }

    #[test]
    fn test_token_ledger_record_and_totals() {
        let mut ledger = TokenLedger::default();
        ledger.record(TokenReason::Agent, &server_usage(100, 20, Some(15), 80));
        ledger.record(TokenReason::Agent, &server_usage(200, 30, Some(25), 150));
        ledger.record(TokenReason::Compaction, &server_usage(50, 5, Some(2), 0));

        let agent = ledger.row(TokenReason::Agent);
        assert_eq!(
            (
                agent.calls,
                agent.prompt_tokens,
                agent.completion_tokens,
                agent.cached_tokens,
                agent.reasoning_tokens
            ),
            (2, 300, 50, 230, Some(40))
        );
        assert_eq!(agent.total_tokens, 350);
        assert_eq!(ledger.row(TokenReason::Compaction).calls, 1);

        let totals = ledger.totals();
        assert_eq!(
            (
                totals.calls,
                totals.prompt_tokens,
                totals.completion_tokens,
                totals.total_tokens,
                totals.cached_tokens,
                totals.reasoning_tokens
            ),
            (3, 350, 55, 405, 230, Some(42))
        );
        assert_eq!(TokenLedger::default().totals(), TokenRow::default());
    }

    #[test]
    fn test_token_ledger_reasoning_stays_none_without_the_split() {
        // A row that has seen a call without the split never reports one.
        let mut ledger = TokenLedger::default();
        ledger.record(TokenReason::Agent, &server_usage(100, 20, Some(15), 0));
        ledger.record(TokenReason::Agent, &server_usage(100, 20, None, 0));
        assert_eq!(ledger.row(TokenReason::Agent).reasoning_tokens, None);

        let mut ledger = TokenLedger::default();
        ledger.record(TokenReason::Agent, &server_usage(100, 20, None, 0));
        ledger.record(TokenReason::Agent, &server_usage(100, 20, Some(15), 0));
        assert_eq!(ledger.row(TokenReason::Agent).reasoning_tokens, None);
        assert_eq!(ledger.totals().reasoning_tokens, None);
        // The sums of the numbers the server did report are unaffected.
        assert_eq!(ledger.row(TokenReason::Agent).completion_tokens, 40);
    }

    #[test]
    fn test_token_ledger_total_tokens_fallback() {
        let mut ledger = TokenLedger::default();
        ledger.record(
            TokenReason::Agent,
            &Usage {
                completion_tokens: 7,
                prompt_tokens: 11,
                total_tokens: 0,
                prompt_tokens_details: Default::default(),
                completion_tokens_details: Default::default(),
                extra: Default::default(),
            },
        );
        let row = ledger.row(TokenReason::Agent);
        assert_eq!(
            (row.total_tokens, row.cached_tokens, row.reasoning_tokens),
            (18, 0, None)
        );
    }

    #[test]
    fn test_state_serializes_token_ledger() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let mut state = small_state(tempdir.path(), ToolPolicy::ReadWrite);
        state.record_tokens(TokenReason::Agent, &server_usage(100, 20, Some(15), 80));
        state.record_tokens(TokenReason::Compaction, &server_usage(50, 5, Some(2), 0));
        let dump = serde_json::to_value(&state)?;
        let rows = dump
            .get("tokens")
            .and_then(|tokens| tokens.get("rows"))
            .expect("tokens.rows");
        assert_eq!(rows["agent"]["calls"], json!(1));
        assert_eq!(rows["agent"]["reasoning_tokens"], json!(15));
        assert_eq!(rows["compaction"]["prompt_tokens"], json!(50));
        Ok(())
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
