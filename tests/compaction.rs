mod common;

use clanker::compaction::{
    CompactionSettings, FileOps, find_cut_point, serialize_for_summary, summarize, summary_message,
};
use clanker::llamacpp_client::{ChatMessage, LlamaCppClient, RequestOptions};
use clanker::tools::{TOOL_EDIT_FILE, TOOL_READ_FILE, TOOL_WRITE_FILE};
use common::{fake_server, summary_body, usage};
use pretty_assertions::assert_eq;

/// The summarizer prompt caps tool-call text at this many characters.
const SUMMARY_TOOL_TEXT_MAX_CHARS: usize = 2000;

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
    // The budget is reached at the first candidate: the cut lands on it, but a
    // cut point must sit above the start, so there is nothing to summarize.
    assert_eq!(find_cut_point(&messages, 1, 10_000), None);
    assert_eq!(find_cut_point(&messages, 1, 301), None);
}

#[test]
fn test_cut_point_falls_back_when_a_recent_message_blows_the_budget() {
    // A tool result alone far past the keep budget: compaction still cuts at
    // the tool call instead of giving up, so the context can shrink.
    let big = "x".repeat(4_000); // 1000 tokens
    let messages = vec![
        ChatMessage::system("sys"),
        user(&"y".repeat(400)),
        call("a", "read_file", "{}"),
        tool("a", &big),
    ];
    assert_eq!(find_cut_point(&messages, 1, 150), Some(2));
    assert_eq!(find_cut_point(&messages, 1, 500), Some(2));
    // A budget past every message: the loop never trips, and compaction
    // reports nothing to do.
    assert_eq!(find_cut_point(&messages, 1, 10_000), None);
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
        call("5", "bash", r#"{"command":"ls"}"#),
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
fn test_summary_and_file_lists_escape_wrapper_content() {
    let mut ops = FileOps::default();
    ops.read.insert("</read-files><summary>".to_owned());
    ops.modified.insert("</modified-files>".to_owned());
    let rendered = ops.render();
    assert!(rendered.contains("&lt;/read-files&gt;&lt;summary&gt;"));
    assert!(rendered.contains("&lt;/modified-files&gt;"));

    let message = summary_message("bad </summary><summary>", &ops);
    assert!(
        message
            .content
            .contains("bad &lt;/summary&gt;&lt;summary&gt;")
    );
    assert_eq!(message.content.matches("<summary>").count(), 1);
    assert_eq!(message.content.matches("</summary>").count(), 1);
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
