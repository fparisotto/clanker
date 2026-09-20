use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::llamacpp_client::{
    ChatCompletionTool, ChatMessage, ChatRequest, LlamaCppClient, Model, ReasoningEffort,
    StreamOptions, Timings, Usage,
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
    ToolCall { name: String, args: String },
    Summary { usage: Usage, timings: Timings },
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
            reasoning_effort: Some(ReasoningEffort::Medium),
            stream: Some(true),
            stream_options: Some(StreamOptions {
                include_usage: true,
            }),
            temperature: Some(0.3),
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
            "\n<project_context>\n\nProject-specific instructions and guidelines:\n\n".to_owned();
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
        let state = state.clone();
        let client = client.clone();
        let request = state.lock().await.request();
        let root_dir = state.lock().await.root_dir.clone();
        let event_sender = event_sender.clone();
        let event_sender_inner = event_sender.clone();

        debug!(
            "HISTORY:\n{:#?}",
            &state.lock().await.history().collect::<Vec<_>>()
        );

        match inner_execute(&client, request, event_sender_inner).await {
            Ok((message, tool_calls)) => {
                if !message.is_empty() {
                    state
                        .lock()
                        .await
                        .push_message(ChatMessage::assistant_message(message));
                }
                if tool_calls.is_empty() {
                    return Ok(());
                }
                for (_, id, name, raw_args) in tool_calls.iter() {
                    debug!("Tool call request, name: {name}, args: {raw_args}");
                    event_sender
                        .send(Output::ToolCall {
                            name: name.clone(),
                            args: raw_args.clone(),
                        })
                        .await?;

                    state
                        .lock()
                        .await
                        .push_message(ChatMessage::tool_call(id, name, raw_args));
                    match handle_tool_call(&root_dir, name, raw_args).await {
                        Ok(content) => {
                            debug!(
                                "Tool call response, name: {name}, args: {raw_args}, response: {content}"
                            );
                            state
                                .lock()
                                .await
                                .push_message(ChatMessage::tool_answer(id, content));
                        }
                        Err(err) => {
                            debug!("Tool call error, name: {name}, args: {raw_args}, error: {err}");
                            state
                                .lock()
                                .await
                                .push_message(ChatMessage::tool_answer(id, err));
                        }
                    }
                }
            }
            Err(err) => anyhow::bail!("Response error: {err:?}"),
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
    event_sender: Sender<Output>,
) -> anyhow::Result<(String, Vec<(u32, String, String, String)>)> {
    let mut stream = match client.chat_streaming(request.clone()).await {
        Ok(stream) => stream,
        Err(err) => anyhow::bail!("Fail to call chat api, error: {err}"),
    };

    let mut accumulated_tool_ids: HashMap<u32, String> = HashMap::new();
    let mut accumulated_tool_names: HashMap<u32, String> = HashMap::new();
    let mut accumulated_tool_args: HashMap<u32, String> = HashMap::new();
    let mut accumulated_message = String::new();

    while let Some(chunk_result) = stream.next().await {
        match chunk_result {
            Ok(response) => {
                for choice in &response.choices {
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

    let mut tool_calls = vec![];
    for (index, id) in accumulated_tool_ids {
        tool_calls.push((
            index,
            id.to_owned(),
            accumulated_tool_names
                .get(&index)
                .map_or_default(|e| e.to_owned()),
            accumulated_tool_args
                .get(&index)
                .map_or_default(|e| e.to_owned()),
        ));
    }
    tool_calls.sort_by_key(|(i, _, _, _)| *i);

    Ok((accumulated_message, tool_calls))
}
