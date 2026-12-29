//! Session persistence: the JSONL file a session writes, the history a file
//! restores, and the slash commands that open, name, list and copy sessions.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use clanker::agent::{AgentState, Slash, Startup, TokenReason, compact, parse_slash_command};
use clanker::compaction::{CompactionSettings, FileOps, summary_message};
use clanker::config::{Configuration, Overrides};
use clanker::llamacpp_client::{
    ChatMessage, ChatRole, LlamaCppClient, Model, Object, RequestOptions, Usage,
};
use clanker::mcp::McpRegistry;
use clanker::session::{self, Request, SessionLog};
use clanker::skills::SkillRegistry;
use clanker::tools::{ApprovalMode, Decision, SchemaMode, Taint, ToolPolicy};
use common::{gate_answering_yolo, summary_body, usage};
use serde_json::{Value, json};
use tokio::sync::Mutex;

/// The session directory of `root` when the working directory is also `root`:
/// the tests pass the same directory as both, so every file lands in one place.
fn log_dir(root: &Path) -> PathBuf {
    session::dir(root, root)
}

/// A state with a log writing into the directory of `root`.
fn state_in(root: &Path) -> anyhow::Result<AgentState> {
    state_with(root, CompactionSettings::for_context_window(65_536))
}

/// A state with a log writing into the directory of `root`, and the given
/// compaction settings.
fn state_with(root: &Path, compaction: CompactionSettings) -> anyhow::Result<AgentState> {
    let mut state = bare_with(compaction)?;
    state.open(session::Opened::fresh(&log_dir(root), root, None))?;
    Ok(state)
}

/// A state with no log: the `--no-session` shape.
fn bare() -> anyhow::Result<AgentState> {
    bare_with(CompactionSettings::for_context_window(65_536))
}

fn bare_with(compaction: CompactionSettings) -> anyhow::Result<AgentState> {
    Ok(AgentState::new(
        model(),
        Startup {
            root_dir: PathBuf::from("/tmp"),
            system_prompt: "system".to_owned(),
        },
        ToolPolicy::Full,
        SchemaMode::Standard,
        RequestOptions::default(),
        compaction,
        SkillRegistry::default(),
        Arc::new(McpRegistry::default()),
    ))
}

/// A state booted with `root` as its session root and a session already open,
/// which is the shape `/new` and `/copy` need: a root to write into and a log to
/// replace or copy. `boot` keys the directory by the canonicalized working
/// directory, so the session is opened in the same place.
async fn booted(root: &Path) -> anyhow::Result<Arc<Mutex<AgentState>>> {
    let configuration = Configuration {
        no_skills: true,
        session_dir: Some(root.to_path_buf()),
        ..configuration()
    };
    // `boot` keys the directory by the process's canonicalized working
    // directory, not by `root`, so the session is opened in the same place.
    let cwd = tokio::fs::canonicalize(".").await?;
    let opened = session::Opened::fresh(&session::dir(root, &cwd), &cwd, None);
    AgentState::boot(
        model(),
        &configuration,
        CompactionSettings::for_context_window(65_536),
        ApprovalMode::Yolo,
        true,
        Some(opened),
    )
    .await
}

fn configuration() -> Configuration {
    Overrides::default()
        .resolve()
        .expect("the default provider URL is valid")
}

fn model() -> Model {
    Model {
        id: "test-model".to_owned(),
        object: Some(Object::Model),
        created: 0,
        owned_by: Some("test".to_owned()),
        meta: Default::default(),
        capabilities: None,
        extra: Default::default(),
    }
}

/// Compaction settings small enough that eight messages of 4000 characters
/// cross the cut point.
fn small() -> CompactionSettings {
    CompactionSettings {
        auto: true,
        context_window: 8_192,
        reserve_tokens: 1_024,
        keep_recent_tokens: 1_024,
    }
}

/// The session files of `root`, oldest first: the name is a UUIDv7, so it sorts
/// by creation.
fn files(root: &Path) -> anyhow::Result<Vec<PathBuf>> {
    listed(&log_dir(root))
}

/// The session files of `dir`, oldest first. A directory that was never written
/// holds no sessions.
fn listed(dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(Vec::new());
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
        .collect();
    paths.sort();
    Ok(paths)
}

/// The `type` of every line of a session file, in order.
fn types(path: &Path) -> anyhow::Result<Vec<String>> {
    let mut out = Vec::new();
    for line in std::fs::read_to_string(path)?.lines() {
        let entry = serde_json::from_str::<Value>(line)?;
        out.push(
            entry
                .get("type")
                .and_then(Value::as_str)
                .expect("every line carries a type")
                .to_owned(),
        );
    }
    Ok(out)
}

/// The first line of a session file as JSON.
fn header(path: &Path) -> anyhow::Result<Value> {
    Ok(serde_json::from_str::<Value>(
        std::fs::read_to_string(path)?
            .lines()
            .next()
            .expect("a header"),
    )?)
}

/// The file appears with the first message, not with the open: `chat`,
/// `--session` and `prompt` all construct a log, and a run that sends nothing
/// must leave no file behind.
#[test]
fn test_the_file_appears_with_the_first_message() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    assert!(files(dir.path())?.is_empty());
    state.push_message(ChatMessage::user_message("hi"));
    assert_eq!(files(dir.path())?.len(), 1);
    Ok(())
}

/// The header is the first line and carries the version, the id, the creation
/// time and the working directory: a reader needs all four to decide whether it
/// can use the file.
#[test]
fn test_the_header_names_the_version_and_directory() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("hi"));
    let entry = header(&files(dir.path())?[0])?;
    assert_eq!(entry["type"], "session");
    assert_eq!(entry["version"], session::VERSION);
    assert!(entry["id"].is_string());
    assert!(entry["created"].is_string());
    assert_eq!(entry["cwd"], json!(dir.path()));
    Ok(())
}

/// A `--name` names the session before any message exists, so the name lands
/// with the header rather than being lost.
#[test]
fn test_a_name_written_before_the_first_message_is_kept() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = bare()?;
    state.open(session::Opened::fresh(
        &log_dir(dir.path()),
        dir.path(),
        Some("first".to_owned()),
    ))?;
    assert!(files(dir.path())?.is_empty());
    state.log_mut().expect("the log").set_name("renamed");
    state.push_message(ChatMessage::user_message("hi"));
    let restored = session::load(&files(dir.path())?[0])?;
    assert_eq!(restored.name.as_deref(), Some("renamed"));
    Ok(())
}

/// Every message a session pushes reaches the file, in order: the file is the
/// history, so a restore that misses one is a different conversation.
#[test]
fn test_every_message_reaches_the_file() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("one"));
    state.push_message(ChatMessage::assistant_response("two", None, []));
    let path = files(dir.path())?[0].clone();
    assert_eq!(types(&path)?, ["session", "message", "message"]);
    let restored = session::load(&path)?;
    assert_eq!(
        restored
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>(),
        ["one", "two"]
    );
    Ok(())
}

/// A stored message is the wire object the provider receives, so the round trip
/// has to be field for field: `tool_calls`, `tool_call_id`, `reasoning_content`
/// and the flattened `extra` map all survive, and nothing is invented.
#[test]
fn test_a_message_round_trips_field_for_field() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    let mut assistant =
        ChatMessage::assistant_response("thinking", None, [("call_1", "read_file", "{}")]);
    assistant.reasoning_content = Some("why".to_owned());
    assistant.extra.insert("extra_field".to_owned(), json!(1));
    state.push_message(ChatMessage::user_message("one"));
    state.push_message(assistant);
    state.push_message(ChatMessage::tool_answer("call_1", "text"));
    let stored = session::load(&files(dir.path())?[0])?.messages;
    assert!(matches!(stored[0].role, ChatRole::User));
    assert!(matches!(stored[1].role, ChatRole::Assistant));
    assert_eq!(stored[1].reasoning_content.as_deref(), Some("why"));
    assert_eq!(stored[1].extra["extra_field"], json!(1));
    let calls = stored[1].tool_calls.as_ref().expect("the tool calls");
    assert_eq!(calls[0].id.as_deref(), Some("call_1"));
    assert_eq!(calls[0].function.name.as_deref(), Some("read_file"));
    assert!(matches!(stored[2].role, ChatRole::Tool));
    assert_eq!(stored[2].tool_call_id.as_deref(), Some("call_1"));
    assert_eq!(stored[2].content, "text");
    Ok(())
}

/// A tool call and its answer are written together. Restoring one without the
/// other leaves a tool call with no answer, which a chat template rejects.
#[test]
fn test_a_tool_call_and_its_answer_are_written_together() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::assistant_response(
        "",
        None,
        [("call_1", "read_file", "{}")],
    ));
    state.push_message(ChatMessage::tool_answer("call_1", "text"));
    let restored = session::load(&files(dir.path())?[0])?;
    let calls = restored
        .messages
        .iter()
        .filter_map(|message| message.tool_calls.as_ref())
        .flatten()
        .count();
    assert_eq!(calls, 1);
    assert_eq!(restored.messages[1].tool_call_id.as_deref(), Some("call_1"));
    Ok(())
}

/// The answers `fill_unanswered_tool_calls` writes after an interrupted turn are
/// persisted too: they are messages the model sees on the next turn.
#[test]
fn test_an_interrupted_turns_answers_are_persisted() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::assistant_response(
        "",
        None,
        [("call_1", "read_file", "{}")],
    ));
    assert_eq!(state.fill_unanswered_tool_calls("interrupted"), 1);
    let restored = session::load(&files(dir.path())?[0])?;
    assert_eq!(restored.messages.len(), 2);
    assert_eq!(restored.messages[1].content, "interrupted");
    Ok(())
}

/// A restore keeps only the tail after the last summary. The file still holds
/// the summarized prefix, because the file is append-only and is the record of
/// what was summarized; the model context does not.
#[test]
fn test_a_restore_keeps_the_tail_after_the_last_summary() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("old one"));
    state.push_message(ChatMessage::user_message("old two"));
    let path = files(dir.path())?[0].clone();
    append_to(&path, dir.path()).append_summary(
        1_800,
        "the summary",
        &FileOps::default(),
        &ChatMessage::user_message("kept tail"),
    );
    let restored = session::load(&path)?;
    assert_eq!(restored.messages.len(), 1);
    assert_eq!(restored.messages[0].content, "kept tail");
    assert_eq!(restored.summary.as_deref(), Some("the summary"));
    Ok(())
}

/// The next compaction merges into the restored summary instead of summarizing
/// the summary message, so the raw text has to survive the round trip next to
/// the rendered message it produced.
#[test]
fn test_the_summary_text_and_the_file_lists_survive_the_round_trip() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("one"));
    let path = files(dir.path())?[0].clone();
    let mut ops = FileOps::default();
    ops.read.insert("/a.txt".to_owned());
    let message = summary_message("the summary", &ops);
    append_to(&path, dir.path()).append_summary(10, "the summary", &ops, &message);
    let restored = session::load(&path)?;
    assert_eq!(restored.summary.as_deref(), Some("the summary"));
    assert_eq!(restored.file_ops, ops);
    // The rendered message keeps the file list the next summary must repeat.
    assert_eq!(restored.messages[0].content, message.content);
    Ok(())
}

/// A `history[0]` system prompt is rebuilt from the current directory, never
/// read back: restoring a stored one would run the session on a stale prompt
/// and a stale tool list.
#[test]
fn test_a_restore_rebuilds_the_system_prompt() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("one"));
    let path = files(dir.path())?[0].clone();
    let mut resumed = bare()?;
    resumed.open(session::Opened::resumed(&path, dir.path())?)?;
    assert_eq!(
        resumed.history().next().expect("the prompt").content,
        "system"
    );
    assert_eq!(resumed.history().count(), 2);
    Ok(())
}

#[test]
fn test_open_resets_previous_accounting_and_compaction_state() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut first = state_in(dir.path())?;
    first.push_message(ChatMessage::user_message("one"));
    let path = files(dir.path())?[0].clone();
    let mut ops = FileOps::default();
    ops.read.insert("old.txt".to_owned());
    let summary = summary_message("old summary", &ops);
    append_to(&path, dir.path()).append_summary(10, "old summary", &ops, &summary);

    let usage: Usage = serde_json::from_value(usage(10, 5, None, 0))?;
    let mut state = bare()?;
    state.record_tokens(TokenReason::Agent, &usage);
    state.record_usage(&usage);
    state.open(session::Opened::resumed(&path, dir.path())?)?;
    let resumed = serde_json::to_value(&state)?;
    assert!(
        resumed["tokens"]["rows"]
            .as_object()
            .expect("rows")
            .is_empty()
    );
    assert!(resumed["last_usage"].is_null());
    assert_eq!(resumed["summary"], json!("old summary"));
    assert_eq!(resumed["file_ops"]["read"], json!(["old.txt"]));

    state.record_tokens(TokenReason::Agent, &usage);
    state.record_usage(&usage);
    state.open(session::Opened::fresh(dir.path(), dir.path(), None))?;
    let fresh = serde_json::to_value(&state)?;
    assert!(
        fresh["tokens"]["rows"]
            .as_object()
            .expect("rows")
            .is_empty()
    );
    assert!(fresh["last_usage"].is_null());
    assert!(fresh["summary"].is_null());
    assert!(
        fresh["file_ops"]["read"]
            .as_array()
            .expect("read")
            .is_empty()
    );
    Ok(())
}

/// `--continue` with no files starts a new session instead of failing: the
/// first run in a directory has nothing to continue.
#[test]
fn test_continue_with_no_files_starts_a_new_session() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let opened = session::open(&Request::Continue, dir.path(), dir.path())?
        .expect("a request always opens something");
    assert!(opened.restored.is_none());
    Ok(())
}

/// `--continue` across three runs: each one appends to the file the previous one
/// wrote, and each one restores the whole history. This is the story the feature
/// exists for, so it is pinned as one test rather than left to the parts.
#[test]
fn test_continue_appends_and_restores_across_runs() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut first = state_in(dir.path())?;
    first.push_message(ChatMessage::user_message("one"));
    first.push_message(ChatMessage::assistant_response("two", None, []));
    let id = first.log().expect("the log").id();

    let mut second = bare()?;
    second.open(session::open(&Request::Continue, dir.path(), dir.path())?.expect("a session"))?;
    assert_eq!(second.log().expect("the log").id(), id);
    second.push_message(ChatMessage::user_message("three"));

    let mut third = bare()?;
    third.open(session::open(&Request::Continue, dir.path(), dir.path())?.expect("a session"))?;
    assert_eq!(third.log().expect("the log").id(), id);
    let history = third
        .history()
        .map(|message| message.content.as_str())
        .collect::<Vec<_>>();
    assert_eq!(history, ["system", "one", "two", "three"]);

    // One file, not three: continuing appends rather than starting over.
    assert_eq!(files(dir.path())?.len(), 1);
    Ok(())
}

/// `/resume <id>` opens the file the id names, and the id is the file's name.
#[test]
fn test_resume_opens_the_file_the_id_names() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut first = state_in(dir.path())?;
    first.push_message(ChatMessage::user_message("one"));
    let id = first.log().expect("the log").id().to_string();
    let mut resumed = bare()?;
    resumed.open(
        session::open(&Request::Resume(id.clone()), dir.path(), dir.path())?.expect("a session"),
    )?;
    assert_eq!(resumed.history().count(), 2);
    assert_eq!(files(dir.path())?.len(), 1);
    Ok(())
}

/// `--continue` picks the newest file, not the one that happens to sort first.
#[test]
fn test_continue_picks_the_newest_file() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut first = state_in(dir.path())?;
    first.push_message(ChatMessage::user_message("the first"));
    let mut second = state_in(dir.path())?;
    second.push_message(ChatMessage::user_message("the second"));
    let opened = session::open(&Request::Continue, dir.path(), dir.path())?.expect("a session");
    assert_eq!(
        opened.restored.expect("a restored history").messages[0].content,
        "the second"
    );
    Ok(())
}

/// A session id is a prefix, so typing eight characters of a UUID opens the
/// file.
#[test]
fn test_a_session_id_is_matched_by_prefix() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("one"));
    let id = state.log().expect("the log").id().to_string();
    let log = log_dir(dir.path());
    let only = files(dir.path())?[0].clone();
    assert_eq!(session::resolve(&log, &id)?, only);
    assert_eq!(session::resolve(&log, &id[..8])?, only);
    Ok(())
}

/// Two files sharing the prefix are an error naming both, not a guess: picking
/// one silently could restore the wrong conversation.
#[test]
fn test_an_ambiguous_prefix_is_an_error() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("one"));
    let id = state.log().expect("the log").id().to_string();
    let prefix = &id[..8];
    // Two files that share the prefix and neither is exactly it, so the exact
    // match cannot settle it.
    std::fs::write(log_dir(dir.path()).join(format!("{prefix}aaaa.jsonl")), "")?;
    std::fs::write(log_dir(dir.path()).join(format!("{prefix}bbbb.jsonl")), "")?;
    let err = match session::resolve(dir.path(), prefix) {
        Ok(_) => panic!("an ambiguous prefix is refused"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains(prefix), "{err}");
    Ok(())
}

/// A session that does not exist is an error naming the directory, not a
/// silently empty history.
#[test]
fn test_a_missing_session_is_an_error() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let err = match session::resolve(&log_dir(dir.path()), "00000000") {
        Ok(_) => panic!("a missing id is refused"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains(&dir.path().display().to_string()), "{err}");
    Ok(())
}

/// The newest file that cannot be read is an error naming the path. Falling
/// through to an older one would restore a history the user did not choose.
#[test]
fn test_a_corrupt_newest_file_is_an_error() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("one"));
    let newest = files(dir.path())?[0].clone();
    std::fs::write(&newest, "not a session\n")?;
    let err = match session::open(&Request::Continue, dir.path(), dir.path()) {
        Ok(_) => panic!("a corrupt newest file is refused"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains(&newest.display().to_string()), "{err}");
    Ok(())
}

/// A process killed mid-write leaves a truncated last line. The session is still
/// good, so the torn line is skipped and the rest is restored.
#[test]
fn test_a_torn_last_line_is_skipped() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("one"));
    let path = files(dir.path())?[0].clone();
    std::fs::write(
        &path,
        format!("{}{{\"type\":\"mess", std::fs::read_to_string(&path)?),
    )?;
    assert_eq!(session::load(&path)?.messages.len(), 1);
    assert_eq!(
        session::load(&path)?.messages.len(),
        1,
        "repair must not turn the skipped tail into a later corruption"
    );
    Ok(())
}

#[test]
fn test_a_complete_malformed_last_line_is_an_error() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("one"));
    let path = files(dir.path())?[0].clone();
    std::fs::write(
        &path,
        format!("{}{{not json}}\n", std::fs::read_to_string(&path)?),
    )?;
    let err = match session::load(&path) {
        Ok(_) => panic!("a malformed newline-terminated final line is refused"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("line 3"), "{err}");
    Ok(())
}

/// A corrupted line that is not the last one is corruption, not a torn write:
/// the load fails naming the path and line instead of dropping the entry
/// silently.
#[test]
fn test_a_corrupted_middle_line_is_an_error() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("one"));
    state.push_message(ChatMessage::user_message("two"));
    let path = files(dir.path())?[0].clone();
    let mut lines: Vec<String> = std::fs::read_to_string(&path)?
        .lines()
        .map(str::to_owned)
        .collect();
    lines[1] = "{\"type\":\"mess".to_owned();
    std::fs::write(&path, lines.join("\n") + "\n")?;
    let err = match session::load(&path) {
        Ok(_) => panic!("a corrupted middle line is refused"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("line 2"), "{err}");
    assert!(err.contains(&path.display().to_string()), "{err}");
    Ok(())
}

/// The finding's harmful case: a malformed summary silently left the
/// pre-compaction messages in place, restoring an oversized history. It is
/// corruption now, not a skip.
#[test]
fn test_a_corrupted_summary_entry_is_an_error() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("corrupt.jsonl");
    std::fs::write(
        &path,
        "{\"type\":\"session\",\"version\":1,\"id\":\"00000000-0000-0000-0000-000000000000\", \"created\":\"2026-01-02T15:04:05Z\",\"cwd\":\"/tmp\"}\n\
         {\"type\":\"summary\",\"tokens_before\":\n\
         {\"type\":\"message\",\"timestamp\":\"2026-01-02T15:04:05Z\",\"message\":{\"role\":\"user\",\"content\":\"hi\"}}\n",
    )?;
    let err = match session::load(&path) {
        Ok(_) => panic!("a corrupted summary is refused"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("line 2"), "{err}");
    Ok(())
}

/// The listing is a browse: a corrupted file leaves it instead of showing a
/// partial label.
#[test]
fn test_the_listing_skips_a_corrupted_file() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("one"));
    state.push_message(ChatMessage::user_message("two"));
    let path = files(dir.path())?[0].clone();
    let mut lines: Vec<String> = std::fs::read_to_string(&path)?
        .lines()
        .map(str::to_owned)
        .collect();
    lines[1] = "{\"type\":\"mess".to_owned();
    std::fs::write(&path, lines.join("\n") + "\n")?;
    assert!(session::list(&log_dir(dir.path()))?.is_empty());
    Ok(())
}

/// A file whose last line has no newline would take the next append onto that
/// line and corrupt it. One `write` repairs it.
#[test]
fn test_a_missing_trailing_newline_is_repaired() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("one"));
    let path = files(dir.path())?[0].clone();
    std::fs::write(
        &path,
        std::fs::read_to_string(&path)?.trim_end_matches('\n'),
    )?;
    assert_eq!(session::load(&path)?.messages.len(), 1);
    assert!(std::fs::read_to_string(&path)?.ends_with('\n'));
    Ok(())
}

/// A version this reader does not know is an error: guessing at a format it was
/// never written for is worse than saying so.
#[test]
fn test_an_unknown_version_is_an_error() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("future.jsonl");
    std::fs::write(
        &path,
        format!(
            "{{\"type\":\"session\",\"version\":{},\"id\":\"00000000-0000-0000-0000-000000000000\", \
             \"created\":\"2026-01-02T15:04:05Z\",\"cwd\":\"/tmp\"}}\n",
            session::VERSION + 1
        ),
    )?;
    let err = match session::load(&path) {
        Ok(_) => panic!("a future version is refused"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("newer clanker"), "{err}");
    Ok(())
}

/// A file whose first line is not a session header is not a session, and the
/// error names the path.
#[test]
fn test_a_file_that_is_not_a_session_is_an_error() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("notes.jsonl");
    std::fs::write(&path, "just some notes\n")?;
    let err = match session::load(&path) {
        Ok(_) => panic!("notes are not a session"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("not a session"), "{err}");
    Ok(())
}

/// The directory is keyed by the working directory, so two projects do not see
/// each other's sessions.
#[test]
fn test_the_directory_is_keyed_by_the_working_directory() {
    assert_eq!(
        session::encode_cwd(Path::new("/home/dev/app")),
        "--%2Fhome%2Fdev%2Fapp--"
    );
    assert_eq!(
        session::dir(Path::new("/root"), Path::new("/home/dev/app")),
        Path::new("/root/--%2Fhome%2Fdev%2Fapp--")
    );
}

/// Raw path bytes are percent-encoded, so separators, literal escape
/// characters, and invalid UTF-8 cannot make distinct working directories
/// share a session directory.
#[test]
fn test_distinct_working_directories_never_share_a_directory() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    assert_ne!(
        session::encode_cwd(Path::new("/repo/app")),
        session::encode_cwd(Path::new("/repo-app"))
    );
    assert_ne!(
        session::encode_cwd(Path::new("/repo/app")),
        session::encode_cwd(Path::new("/repo\\app"))
    );
    assert_ne!(
        session::encode_cwd(Path::new("/repo/app")),
        session::encode_cwd(Path::new("/repo:app"))
    );
    assert_eq!(
        session::encode_cwd(Path::new("/repo-app")),
        "--%2Frepo%2Dapp--"
    );

    // A literal `%2D` must not read as the escape of `-`.
    assert_ne!(
        session::encode_cwd(Path::new("/repo/a%2Db")),
        session::encode_cwd(Path::new("/repo/a-b"))
    );

    // Invalid UTF-8: the display text maps both byte sequences below to the
    // same replacement character, the bytes do not.
    let invalid = Path::new(OsStr::from_bytes(b"/repo/\xFF"));
    assert_ne!(
        session::encode_cwd(invalid),
        session::encode_cwd(Path::new("/repo/\u{FFFD}"))
    );
}

/// `/sessions` lists newest first and reads the first user message as the label
/// for a session that has no name.
#[test]
fn test_the_listing_is_newest_first() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut first = state_in(dir.path())?;
    first.push_message(ChatMessage::user_message("the first"));
    let mut second = state_in(dir.path())?;
    second.push_message(ChatMessage::user_message("the second"));
    let sessions = session::list(&log_dir(dir.path()))?;
    assert_eq!(sessions.len(), 2);
    assert_eq!(sessions[0].preview.as_deref(), Some("the second"));
    assert_eq!(sessions[1].preview.as_deref(), Some("the first"));
    Ok(())
}

/// The label is the first line of the first user message: a multi-line prompt
/// would push the rest of the listing off the screen.
#[test]
fn test_a_label_is_one_line() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("first line\nsecond line"));
    assert_eq!(
        session::list(&log_dir(dir.path()))?[0].preview.as_deref(),
        Some("first line")
    );
    Ok(())
}

/// A name is the label, and the last name wins.
#[test]
fn test_a_name_is_the_label() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("the first"));
    state.log_mut().expect("the log").set_name("named");
    let sessions = session::list(&log_dir(dir.path()))?;
    assert_eq!(sessions[0].name.as_deref(), Some("named"));
    assert_eq!(sessions[0].preview.as_deref(), Some("the first"));
    Ok(())
}

/// A file that is not a session is skipped by the listing: one broken file must
/// not hide the rest.
#[test]
fn test_the_listing_skips_a_file_that_is_not_a_session() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.push_message(ChatMessage::user_message("one"));
    std::fs::write(log_dir(dir.path()).join("zzz.jsonl"), "notes\n")?;
    assert_eq!(session::list(&log_dir(dir.path()))?.len(), 1);
    Ok(())
}

/// Compaction appends a `summary` entry. Without it a restore could not rebuild
/// the compacted view, and the next compaction would summarize the summary.
#[tokio::test]
async fn test_compaction_appends_a_summary_entry() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_with(dir.path(), small())?;
    for i in 0..8 {
        state.push_message(ChatMessage::user_message("x".repeat(4_000 + i).as_str()));
    }
    let path = files(dir.path())?[0].clone();
    let (url, _server) =
        common::fake_server(vec![summary_body("the summary", usage(50, 20, None, 0))]).await?;
    let client = LlamaCppClient::new(&url)?;
    let state = Arc::new(Mutex::new(state));
    assert!(compact(&state, &client, None).await?.is_some());
    assert_eq!(
        types(&path)?,
        [
            "session", "message", "message", "message", "message", "message", "message", "message",
            "message", "summary"
        ]
    );
    Ok(())
}

/// A compaction entry carries the summary text and the file lists, so the
/// restore rebuilds both.
#[tokio::test]
async fn test_a_compaction_entry_carries_what_the_next_one_needs() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_with(dir.path(), small())?;
    for i in 0..8 {
        state.push_message(ChatMessage::user_message("x".repeat(4_000 + i).as_str()));
    }
    let path = files(dir.path())?[0].clone();
    let (url, _server) =
        common::fake_server(vec![summary_body("the summary", usage(50, 20, None, 0))]).await?;
    let client = LlamaCppClient::new(&url)?;
    let state = Arc::new(Mutex::new(state));
    compact(&state, &client, None).await?;
    let entry = std::fs::read_to_string(&path)?
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|entry| entry["type"] == "summary")
        .expect("a summary entry");
    assert_eq!(entry["summary"], "the summary");
    assert!(entry["file_ops"].is_object());
    assert!(entry["tokens_before"].as_u64().expect("a token count") > 0);
    Ok(())
}

/// `/new` starts a fresh session and leaves the old file untouched: the old one
/// is the record of the conversation that just ended.
#[tokio::test]
async fn test_new_leaves_the_old_file_untouched() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let state = booted(dir.path()).await?;
    {
        let mut guard = state.lock().await;
        guard.taint().set();
        guard.push_message(ChatMessage::user_message("one"));
    }
    let log = state.lock().await.session_dir()?;
    let first = listed(&log)?[0].clone();
    let before = std::fs::read_to_string(&first)?;
    state.lock().await.reset()?;
    assert!(!state.lock().await.taint().tainted());
    assert_eq!(std::fs::read_to_string(&first)?, before);
    state
        .lock()
        .await
        .push_message(ChatMessage::user_message("two"));
    assert_eq!(listed(&log)?.len(), 2);
    let newest = listed(&log)?
        .last()
        .expect("the fresh session file")
        .clone();
    assert!(!session::load(&newest)?.tainted);
    Ok(())
}

/// `/copy` writes the whole entry list under a fresh id and does not switch:
/// the original keeps running, so the copy is for another terminal.
#[tokio::test]
async fn test_copy_writes_a_fresh_file_and_keeps_running() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let state = booted(dir.path()).await?;
    let (original, log_dir, copy) = {
        let mut guard = state.lock().await;
        guard.push_message(ChatMessage::user_message("one"));
        let log_dir = guard.session_dir()?;
        let log = guard.log().expect("the log");
        (log.id(), log_dir.clone(), log.copy_to(&log_dir)?)
    };
    assert_ne!(copy.id(), original);
    let copied = session::load(copy.path())?;
    assert_eq!(copied.messages.len(), 1);
    assert_eq!(copied.messages[0].content, "one");
    // The copy's header is its own: the id is not the source's, or two files
    // would claim one session.
    assert_eq!(header(copy.path())?["id"], json!(copy.id().to_string()));
    // The source keeps running: its file still holds one message, not two.
    let sources = listed(&log_dir)?;
    assert_eq!(sources.len(), 2);
    assert_eq!(types(&sources[0])?, ["session", "message"]);
    Ok(())
}

/// A copy carries the name entries too, so the copy is labelled the same.
#[test]
fn test_copy_carries_the_name() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = state_in(dir.path())?;
    state.log_mut().expect("the log").set_name("named");
    state.push_message(ChatMessage::user_message("one"));
    let copy = state.log().expect("the log").copy_to(dir.path())?;
    assert_eq!(session::load(copy.path())?.name.as_deref(), Some("named"));
    Ok(())
}

/// A copy of a session with no file yet is an error, not an empty copy: the
/// user asked for the session, and there is nothing to copy.
#[test]
fn test_copy_without_a_file_is_an_error() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let state = state_in(dir.path())?;
    assert!(state.log().expect("the log").copy_to(dir.path()).is_err());
    Ok(())
}

/// A write failure does not kill the turn: the session keeps running, and the
/// history stays whole even though nothing more is written.
#[test]
fn test_a_write_failure_does_not_kill_the_session() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    // A file where the session directory belongs: every open fails.
    let blocker = dir.path().join("blocker");
    std::fs::write(&blocker, "not a directory")?;
    let mut state = bare()?;
    state.open(session::Opened {
        log: SessionLog::new(&blocker, dir.path(), None),
        restored: None,
    })?;
    state.push_message(ChatMessage::user_message("one"));
    state.push_message(ChatMessage::user_message("two"));
    assert!(state.log().expect("the log").failed());
    assert_eq!(state.history().count(), 3);
    Ok(())
}

/// `--no-session` writes nothing: the log is `None` and the conversation lives
/// in the process only.
#[test]
fn test_no_session_writes_nothing() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut state = bare()?;
    state.push_message(ChatMessage::user_message("one"));
    assert!(state.log().is_none());
    assert!(files(dir.path())?.is_empty());
    Ok(())
}

/// `--session-dir` overrides the root, so a second machine or a test can keep
/// its sessions apart.
#[test]
fn test_session_dir_overrides_the_root() {
    let dir = tempfile::tempdir().expect("a temp dir");
    assert_eq!(
        session::root(Some(dir.path())),
        Some(dir.path().to_path_buf())
    );
}

/// The session slash commands parse the way the existing ones do: an exact word
/// is the command, a word with a tail is not.
#[test]
fn test_parse_session_slash_commands() {
    assert_eq!(parse_slash_command("/continue"), Some(Slash::Continue));
    assert_eq!(parse_slash_command("/continue now"), None);
    assert_eq!(parse_slash_command("/new"), Some(Slash::New));
    assert_eq!(parse_slash_command("/new now"), None);
    assert_eq!(parse_slash_command("/session"), Some(Slash::Session));
    assert_eq!(parse_slash_command("/sessions"), Some(Slash::Sessions));
    // The near-miss quirk, pinned for the session family.
    assert_eq!(parse_slash_command("/sessions extra"), None);
    assert_eq!(parse_slash_command("/session x"), None);
    assert_eq!(parse_slash_command("/copy"), Some(Slash::Copy));
    assert_eq!(parse_slash_command("/copy that"), None);
    assert_eq!(
        parse_slash_command("/resume 019b2f4e"),
        Some(Slash::Resume("019b2f4e".to_owned()))
    );
    assert_eq!(parse_slash_command("/resume"), None);
    assert_eq!(parse_slash_command("/name"), Some(Slash::Name(None)));
    assert_eq!(
        parse_slash_command("/name the plan"),
        Some(Slash::Name(Some("the plan".to_owned())))
    );
    assert_eq!(parse_slash_command("/nameless"), None);
}

/// The log that appends to a file that already exists: no header is written,
/// and the id and the name come from the file.
fn append_to(path: &Path, cwd: &Path) -> SessionLog {
    session::Opened::resumed(path, cwd)
        .expect("the file is a session")
        .log
}

// ---------------------------------------------------------------------------
// Web-taint persistence: the flag is session data, so a restored or copied
// session keeps the provenance question until the user clears it.
// ---------------------------------------------------------------------------

#[test]
fn test_a_taint_entry_round_trips() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let mut state = state_in(root.path())?;
    state.taint().set();
    state.push_message(ChatMessage::user_message("hi"));
    let path = files(root.path())?.remove(0);
    assert_eq!(
        types(&path)?,
        ["session", "taint", "message"],
        "taint must be persisted before the web-bearing message"
    );
    let restored = session::load(&path)?;
    assert!(restored.tainted, "the taint entry restores as tainted");
    Ok(())
}

#[test]
fn test_an_untainted_session_restores_untainted() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let mut state = state_in(root.path())?;
    state.push_message(ChatMessage::user_message("hi"));
    let path = files(root.path())?.remove(0);
    let restored = session::load(&path)?;
    assert!(
        !restored.tainted,
        "a file without a taint entry restores untainted"
    );
    Ok(())
}

#[test]
fn test_the_last_taint_entry_wins() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let mut state = state_in(root.path())?;
    state.taint().set();
    state.push_message(ChatMessage::user_message("web happened"));
    state.taint().clear();
    state.push_message(ChatMessage::user_message("and was cleared"));
    let path = files(root.path())?.remove(0);
    let restored = session::load(&path)?;
    assert!(!restored.tainted, "the last taint entry wins");
    Ok(())
}

#[test]
fn test_a_copy_keeps_the_taint() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let mut state = state_in(root.path())?;
    state.taint().set();
    state.push_message(ChatMessage::user_message("hi"));
    let dir = tempfile::tempdir()?;
    let copy = state.log().expect("the log").copy_to(dir.path())?;
    let path = listed(dir.path())?.remove(0);
    let restored = session::load(&path)?;
    assert!(restored.tainted, "the copy restores tainted");
    drop(copy);
    Ok(())
}

#[tokio::test]
async fn test_a_restored_session_regains_its_taint() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let mut state = state_in(root.path())?;
    state.taint().set();
    state.push_message(ChatMessage::user_message("hi"));
    let path = files(root.path())?.remove(0);

    let mut resumed = state_in(root.path())?;
    resumed.open(session::Opened::resumed(&path, root.path())?)?;
    assert!(
        resumed.taint().tainted(),
        "a restored session that fetched web content stays tainted"
    );

    // Under --yolo the restored taint still asks: an empty answer queue turns
    // the question into a Block, and an untainted yolo session never asks.
    let (gate, _handle) = gate_answering_yolo(vec![]);
    assert_eq!(gate.check("ls", resumed.taint()).await, Decision::Block);
    let (gate, _handle) = gate_answering_yolo(vec![]);
    assert_eq!(gate.check("ls", &Taint::default()).await, Decision::Allow);
    Ok(())
}
