//! Summarize old chat history into a structured checkpoint so a long session
//! fits back into the model context window.

use std::collections::BTreeSet;

use crate::llamacpp_client::{
    ChatMessage, ChatRequest, ChatRole, LlamaCppClient, RequestOptions, Usage,
};
use crate::text::{clip_chars, escape_xml};
use crate::tools::{TOOL_EDIT_FILE, TOOL_READ_FILE, TOOL_WRITE_FILE};

use serde::{Deserialize, Serialize};
use serde_json::Value;
const SUMMARY_TOOL_TEXT_MAX_CHARS: usize = 2000;

const MIN_RESERVE_TOKENS: usize = 4096;

const SUMMARY_PREFIX: &str = "The conversation history before this point was compacted into the following summary:\n\n<summary>\n";

const SUMMARY_SUFFIX: &str = "\n</summary>";

const SUMMARIZATION_SYSTEM_PROMPT: &str = "You are a context summarization assistant. Your task is to \
read a conversation between a user and an AI assistant, then produce a structured summary following \
the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output \
the structured summary.";

const SUMMARY_FORMAT: &str = "## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or \"(none)\" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or \"(none)\" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages.";

const SUMMARIZATION_PROMPT: &str = "The messages above are a conversation to summarize. Create a \
structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

";

const UPDATE_SUMMARIZATION_PROMPT: &str = "The messages above are NEW conversation messages to \
incorporate into the existing summary provided in <previous-summary> tags.

Update the existing structured summary with new information. RULES:
- PRESERVE all existing information from the previous summary
- ADD new progress, decisions, and context from the new messages
- UPDATE the Progress section: move items from \"In Progress\" to \"Done\" when completed
- UPDATE \"Next Steps\" based on what was accomplished
- PRESERVE exact file paths, function names, and error messages
- If something is no longer relevant, you may remove it

Use this EXACT format:

";

/// When to compact and how much of the recent history to keep.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CompactionSettings {
    /// Whether the session compacts on its own when the context fills.
    pub auto: bool,
    /// The token budget the history is measured against.
    pub context_window: usize,
    /// Headroom kept for the response: compaction fires this far below the window.
    pub reserve_tokens: usize,
    /// The recent history kept verbatim when compacting.
    pub keep_recent_tokens: usize,
}

/// Files touched by tool calls. Accumulated across compactions so the
/// summary always lists them.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileOps {
    /// Every path a `read_file` call touched.
    pub read: BTreeSet<String>,
    /// Every path a `write_file` or `edit_file` call touched.
    pub modified: BTreeSet<String>,
}

/// A generated summary and the usage of the call that produced it.
#[derive(Debug)]
pub struct Summary {
    /// The summarized history, as text.
    pub text: String,
    /// The usage of the call that produced it, `None` when the engine reported none.
    pub usage: Option<Usage>,
}

impl CompactionSettings {
    /// Defaults scaled to a context window.
    pub fn for_context_window(context_window: usize) -> Self {
        Self {
            auto: true,
            context_window,
            reserve_tokens: MIN_RESERVE_TOKENS
                .max(context_window / 8)
                .min(context_window / 2),
            keep_recent_tokens: context_window / 4,
        }
    }

    /// True when the context passed the window minus the reserve.
    pub fn should_compact(&self, context_tokens: usize) -> bool {
        self.auto && context_tokens > self.context_window.saturating_sub(self.reserve_tokens)
    }
}

impl FileOps {
    /// Record the paths of read/write/edit tool calls found in these messages.
    pub fn extend_from(&mut self, messages: &[ChatMessage]) {
        let calls = messages
            .iter()
            .filter_map(|m| m.tool_calls.as_deref())
            .flatten();
        for call in calls {
            let (Some(name), Some(args)) = (&call.function.name, &call.function.arguments) else {
                continue;
            };
            let Ok(args) = serde_json::from_str::<Value>(args) else {
                continue;
            };
            let Some(path) = args.get("path").and_then(Value::as_str) else {
                continue;
            };
            match name.as_str() {
                TOOL_READ_FILE => {
                    self.read.insert(path.to_owned());
                }
                TOOL_WRITE_FILE | TOOL_EDIT_FILE => {
                    self.modified.insert(path.to_owned());
                }
                _ => {}
            }
        }
    }

    /// The file lists as the lines of the summary message.
    pub fn render(&self) -> String {
        let mut out = String::new();
        let read_only: Vec<String> = self
            .read
            .difference(&self.modified)
            .map(|path| escape_xml(path))
            .collect();
        if !read_only.is_empty() {
            out.push_str(&format!(
                "\n\n<read-files>\n{}\n</read-files>",
                read_only.join("\n")
            ));
        }
        if !self.modified.is_empty() {
            let modified: Vec<String> = self.modified.iter().map(|path| escape_xml(path)).collect();
            out.push_str(&format!(
                "\n\n<modified-files>\n{}\n</modified-files>",
                modified.join("\n")
            ));
        }
        out
    }
}

/// Rough token count of a message: characters / 4. Used only to size
/// compaction, never reported as usage.
pub fn estimate_tokens(message: &ChatMessage) -> usize {
    let mut chars = message.content.len();
    chars += message.reasoning_content.as_deref().map_or(0, str::len);
    for call in message.tool_calls.iter().flatten() {
        chars += call.function.name.as_deref().map_or(0, str::len);
        chars += call.function.arguments.as_deref().map_or(0, str::len);
    }
    chars.div_ceil(4)
}

/// Index where `messages[start..cut]` can be summarized while keeping at
/// least `keep_recent_tokens` of the newest messages. Never cuts between a
/// tool call and its result. `None` only when no cut point exists above
/// `start`.
pub fn find_cut_point(
    messages: &[ChatMessage],
    start: usize,
    keep_recent_tokens: usize,
) -> Option<usize> {
    let is_cut_point = |i: usize| !matches!(messages[i].role, ChatRole::Tool);
    // The fallback when the budget is blown by a recent message: compaction
    // must always be able to shrink the context.
    let earliest_cut = (start + 1..messages.len()).find(|&c| is_cut_point(c));
    let mut accumulated = 0;
    for i in (start..messages.len()).rev() {
        accumulated += estimate_tokens(&messages[i]);
        if accumulated >= keep_recent_tokens {
            let cut = (i..messages.len())
                .find(|&c| is_cut_point(c))
                .or(earliest_cut)?;
            return (cut > start).then_some(cut);
        }
    }
    None
}

/// Render messages as plain text for the summarizer prompt, truncating long
/// tool text.
pub fn serialize_for_summary(messages: &[ChatMessage]) -> String {
    let mut parts = Vec::new();
    for message in messages {
        match message.role {
            ChatRole::User if !message.content.is_empty() => {
                parts.push(format!("[User]: {}", message.content));
            }
            ChatRole::Assistant => {
                if !message.content.is_empty() {
                    parts.push(format!("[Assistant]: {}", message.content));
                }
                let calls: Vec<String> = message
                    .tool_calls
                    .iter()
                    .flatten()
                    .map(|call| {
                        format!(
                            "{}({})",
                            call.function.name.as_deref().unwrap_or_default(),
                            truncate_chars(
                                call.function.arguments.as_deref().unwrap_or_default(),
                                SUMMARY_TOOL_TEXT_MAX_CHARS
                            )
                        )
                    })
                    .collect();
                if !calls.is_empty() {
                    parts.push(format!("[Assistant tool calls]: {}", calls.join("; ")));
                }
            }
            ChatRole::Tool if !message.content.is_empty() => {
                parts.push(format!(
                    "[Tool result]: {}",
                    truncate_chars(&message.content, SUMMARY_TOOL_TEXT_MAX_CHARS)
                ));
            }
            _ => {}
        }
    }
    parts.join("\n\n")
}

/// The history message that carries a summary and the file lists.
pub fn summary_message(summary: &str, file_ops: &FileOps) -> ChatMessage {
    ChatMessage::user_message(format!(
        "{SUMMARY_PREFIX}{}{}{SUMMARY_SUFFIX}",
        escape_xml(summary),
        file_ops.render()
    ))
}

/// Ask the model to summarize `messages`, merging `previous_summary` when
/// present and steering the result with `focus`.
pub async fn summarize(
    client: &LlamaCppClient,
    model_id: &str,
    options: &RequestOptions,
    messages: &[ChatMessage],
    previous_summary: Option<&str>,
    focus: Option<&str>,
) -> anyhow::Result<Summary> {
    let request = ChatRequest {
        model: model_id.to_owned(),
        messages: vec![
            ChatMessage::system(SUMMARIZATION_SYSTEM_PROMPT),
            ChatMessage::user_message(summary_prompt(messages, previous_summary, focus)),
        ],
        tools: vec![],
        options: RequestOptions {
            seed: options.seed,
            reasoning_effort: options.reasoning_effort,
            ..Default::default()
        },
        response_format: None,
        stream: Some(false),
        stream_options: None,
        parallel_tool_calls: None,
        cache_prompt: Some(false),
        timings_per_token: None,
    };
    let response = client.chat_sync(request).await?;
    let choice = response
        .choices
        .first()
        .ok_or_else(|| anyhow::anyhow!("Summary response has no choices"))?;
    if choice.finish_reason.as_deref() == Some("length") {
        anyhow::bail!("Summary was cut off by the token limit (finish_reason: length)");
    }
    let message = choice
        .message
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Summary response has no message"))?;
    if !message.tool_calls.is_empty() {
        anyhow::bail!("Summarizer attempted to call a tool");
    }
    let text = message.content.as_deref().unwrap_or_default().trim();
    if text.is_empty() {
        anyhow::bail!("Summary is empty");
    }
    Ok(Summary {
        text: text.to_owned(),
        usage: response.usage,
    })
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let head = clip_chars(text, max_chars);
    if head.len() == text.len() {
        return text.to_owned();
    }
    let rest = text[head.len()..].chars().count();
    format!("{head}\n\n[... {rest} more characters truncated]")
}

fn summary_prompt(
    messages: &[ChatMessage],
    previous_summary: Option<&str>,
    focus: Option<&str>,
) -> String {
    // The conversation and the previous summary are data, and either can
    // carry a closing tag: escaped so neither closes the wrapper.
    let mut prompt = format!(
        "<conversation>\n{}\n</conversation>\n\n",
        escape_xml(&serialize_for_summary(messages))
    );
    match previous_summary {
        Some(previous) => {
            prompt.push_str(&format!(
                "<previous-summary>\n{}\n</previous-summary>\n\n",
                escape_xml(previous)
            ));
            prompt.push_str(UPDATE_SUMMARIZATION_PROMPT);
        }
        None => prompt.push_str(SUMMARIZATION_PROMPT),
    }
    prompt.push_str(SUMMARY_FORMAT);
    if let Some(focus) = focus {
        prompt.push_str(&format!("\n\nAdditional focus: {focus}"));
    }
    prompt
}
