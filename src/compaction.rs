//! Summarize old chat history into a structured checkpoint so a long session
//! fits back into the model context window.

use std::borrow::Cow;
use std::collections::BTreeSet;

use serde::Serialize;
use serde_json::Value;

use crate::llamacpp_client::{
    ChatMessage, ChatRequest, ChatRole, LlamaCppClient, RequestOptions, Usage,
};
use crate::tools::{TOOL_EDIT_FILE, TOOL_READ_FILE, TOOL_WRITE_FILE};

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
    pub auto: bool,
    pub context_window: usize,
    pub reserve_tokens: usize,
    pub keep_recent_tokens: usize,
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

/// Files touched by tool calls. Accumulated across compactions so the
/// summary always lists them.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct FileOps {
    pub read: BTreeSet<String>,
    pub modified: BTreeSet<String>,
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

    fn render(&self) -> String {
        let mut out = String::new();
        let read_only: Vec<&str> = self
            .read
            .difference(&self.modified)
            .map(String::as_str)
            .collect();
        if !read_only.is_empty() {
            out.push_str(&format!(
                "\n\n<read-files>\n{}\n</read-files>",
                read_only.join("\n")
            ));
        }
        if !self.modified.is_empty() {
            let modified: Vec<&str> = self.modified.iter().map(String::as_str).collect();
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
/// tool call and its result. `None` when nothing can be summarized.
pub fn find_cut_point(
    messages: &[ChatMessage],
    start: usize,
    keep_recent_tokens: usize,
) -> Option<usize> {
    let is_cut_point = |i: usize| !matches!(messages[i].role, ChatRole::Tool);
    let mut accumulated = 0;
    for i in (start..messages.len()).rev() {
        accumulated += estimate_tokens(&messages[i]);
        if accumulated >= keep_recent_tokens {
            let cut = (i..messages.len())
                .find(|&c| is_cut_point(c))
                .or_else(|| (start..i).rev().find(|&c| is_cut_point(c)))?;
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

fn truncate_chars(text: &str, max_chars: usize) -> Cow<'_, str> {
    match text.char_indices().nth(max_chars) {
        None => Cow::Borrowed(text),
        Some((idx, _)) => {
            let rest = text[idx..].chars().count();
            Cow::Owned(format!(
                "{}\n\n[... {rest} more characters truncated]",
                &text[..idx]
            ))
        }
    }
}

/// The history message that carries a summary and the file lists.
pub fn summary_message(summary: &str, file_ops: &FileOps) -> ChatMessage {
    ChatMessage::user_message(format!(
        "{SUMMARY_PREFIX}{summary}{}{SUMMARY_SUFFIX}",
        file_ops.render()
    ))
}

fn summary_prompt(
    messages: &[ChatMessage],
    previous_summary: Option<&str>,
    focus: Option<&str>,
) -> String {
    let mut prompt = format!(
        "<conversation>\n{}\n</conversation>\n\n",
        serialize_for_summary(messages)
    );
    match previous_summary {
        Some(previous) => {
            prompt.push_str(&format!(
                "<previous-summary>\n{previous}\n</previous-summary>\n\n"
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

/// A generated summary and the usage of the call that produced it.
#[derive(Debug)]
pub struct Summary {
    pub text: String,
    pub usage: Option<Usage>,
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

#[cfg(test)]
mod test {
    use pretty_assertions::assert_eq;

    use super::*;
    use crate::test_util::{fake_server, summary_body, usage};

    fn user(text: &str) -> ChatMessage {
        ChatMessage::user_message(text)
    }

    fn call(id: &str, name: &str, args: &str) -> ChatMessage {
        ChatMessage::assistant_response("", None, [(id, name, args)])
    }

    fn tool(id: &str, text: &str) -> ChatMessage {
        ChatMessage::tool_answer(id, text)
    }

    #[test]
    fn test_settings_for_context_window() {
        let s = CompactionSettings::for_context_window(65536);
        assert_eq!((s.reserve_tokens, s.keep_recent_tokens), (8192, 16384));
        let s = CompactionSettings::for_context_window(8192);
        assert_eq!((s.reserve_tokens, s.keep_recent_tokens), (4096, 2048));
        assert!(!s.should_compact(4096));
        assert!(s.should_compact(4097));
    }

    #[test]
    fn test_cut_point_skips_tool_results() {
        let big = "x".repeat(400); // 100 tokens
        let messages = vec![
            ChatMessage::system("sys"),
            user(&big),
            call("a", "read_file", "{}"),
            tool("a", &big),
            tool("a", &big),
        ];
        // The budget is reached at a tool result; the cut moves back to its tool call.
        assert_eq!(find_cut_point(&messages, 1, 150), Some(2));
        // The budget is reached at the first candidate: nothing to summarize.
        assert_eq!(find_cut_point(&messages, 1, 10_000), None);
        assert_eq!(find_cut_point(&messages, 1, 301), None);
    }

    #[test]
    fn test_cut_point_at_user_message() {
        let big = "x".repeat(400);
        let messages = vec![
            ChatMessage::system("sys"),
            user(&big),
            ChatMessage::assistant_response(big.clone(), None, []),
            user(&big),
            ChatMessage::assistant_response(big.clone(), None, []),
        ];
        assert_eq!(find_cut_point(&messages, 1, 200), Some(3));
        assert_eq!(find_cut_point(&messages, 1, 50), Some(4));
    }

    #[test]
    fn test_file_ops() {
        let messages = vec![
            call("1", TOOL_READ_FILE, r#"{"path":"a.rs"}"#),
            call("2", TOOL_READ_FILE, r#"{"path":"b.rs"}"#),
            call("3", TOOL_EDIT_FILE, r#"{"path":"b.rs","edits":[]}"#),
            call("4", TOOL_WRITE_FILE, r#"{"path":"c.rs","content":""}"#),
            call("5", "shell", r#"{"command":"ls"}"#),
            call("6", TOOL_READ_FILE, "not json"),
        ];
        let mut ops = FileOps::default();
        ops.extend_from(&messages);
        assert_eq!(
            ops.render(),
            "\n\n<read-files>\na.rs\n</read-files>\n\n<modified-files>\nb.rs\nc.rs\n</modified-files>"
        );
    }

    #[test]
    fn test_serialize_for_summary() {
        let long = "é".repeat(SUMMARY_TOOL_TEXT_MAX_CHARS + 3);
        let mut assistant = call("1", "read_file", r#"{"path":"a.rs"}"#);
        assistant.content = "Reading.".to_owned();
        assistant.reasoning_content = Some("hidden".to_owned());
        let messages = vec![
            ChatMessage::system("sys"),
            user("fix it"),
            assistant,
            tool("1", &long),
        ];
        let text = serialize_for_summary(&messages);
        let expected = format!(
            "[User]: fix it\n\n[Assistant]: Reading.\n\n\
            [Assistant tool calls]: read_file({{\"path\":\"a.rs\"}})\n\n\
            [Tool result]: {}\n\n[... 3 more characters truncated]",
            "é".repeat(SUMMARY_TOOL_TEXT_MAX_CHARS)
        );
        assert_eq!(text, expected);
    }

    #[tokio::test]
    async fn test_summarize_returns_text_and_usage() -> anyhow::Result<()> {
        let (url, server) = fake_server(vec![summary_body(
            "## Goal\nfix it",
            usage(10, 4, Some(2), 1),
        )])
        .await?;
        let client = LlamaCppClient::new(url.as_str())?;
        let summary = summarize(
            &client,
            "test-model",
            &RequestOptions::default(),
            &[user("fix it")],
            Some("previous summary"),
            Some("focus on tests"),
        )
        .await?;
        assert_eq!(summary.text, "## Goal\nfix it");
        let usage = summary.usage.expect("usage");
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (10, 4));

        let requests = server.await??;
        // The summarizer is a plain completion: no tools, no stream.
        assert_eq!(requests[0]["stream"], serde_json::json!(false));
        assert_eq!(requests[0]["tools"].as_array().expect("tools").len(), 0);
        let prompt = requests[0]["messages"][1]["content"]
            .as_str()
            .expect("prompt");
        assert!(prompt.contains("previous summary"), "{prompt}");
        assert!(prompt.contains("focus on tests"), "{prompt}");
        assert!(prompt.contains("[User]: fix it"), "{prompt}");
        Ok(())
    }

    #[tokio::test]
    async fn test_summarize_rejects_bad_responses() -> anyhow::Result<()> {
        // Every one of these ends a compaction with no summary, so the message
        // the user sees has to name the failure.
        let cases = [
            (serde_json::json!({"choices": []}), "no choices"),
            (
                serde_json::json!({"choices": [{"index": 0, "finish_reason": "length",
                    "message": {"role": "assistant", "content": "## Goal"}}]}),
                "cut off by the token limit",
            ),
            (
                serde_json::json!({"choices": [{"index": 0, "finish_reason": "stop"}]}),
                "no message",
            ),
            (
                serde_json::json!({"choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "x", "tool_calls":
                        [{"id": "c1", "type": "function",
                          "function": {"name": "read_file", "arguments": "{}"}}]}}]}),
                "attempted to call a tool",
            ),
            (
                serde_json::json!({"choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "   "}}]}),
                "Summary is empty",
            ),
        ];
        for (body, expected) in cases {
            let (url, server) = fake_server(vec![body.to_string()]).await?;
            let client = LlamaCppClient::new(url.as_str())?;
            let err = summarize(
                &client,
                "test-model",
                &RequestOptions::default(),
                &[user("fix it")],
                None,
                None,
            )
            .await
            .expect_err("bad summary");
            assert!(err.to_string().contains(expected), "{expected}: {err}");
            server.await??;
        }
        Ok(())
    }
}
