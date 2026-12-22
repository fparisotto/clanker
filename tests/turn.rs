//! Integration tests of `run_turn`: the turn orchestration in the library, so
//! the cleanup contract — the agent task never outlives the turn — is testable
//! without the binary.

mod common;

use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use clanker::agent::{AgentState, Startup};
use clanker::codemode::CodemodeStore;
use clanker::compaction::CompactionSettings;
use clanker::config::WebConfig;
use clanker::llamacpp_client::{ChatMessage, LlamaCppClient, Model, Object, RequestOptions};
use clanker::mcp::McpRegistry;
use clanker::session::{self, Opened};
use clanker::skills::SkillRegistry;
use clanker::tools::{ApprovalMode, SchemaMode, TOOL_CALL_ABORTED, ToolPolicy};
use clanker::turn::{Turn, run_turn};
use clanker::ui::{Terminal, Ui};
use common::fake_server;
use serde_json::{Value, json};
use tokio::io::BufReader;
use tokio::sync::Mutex;

fn plain() -> Ui {
    Ui::new(false, false, ToolPolicy::Full).with_ansi(false)
}

fn new_state(root_dir: &Path) -> Arc<Mutex<AgentState>> {
    let model = Model {
        id: "test-model".to_owned(),
        object: Some(Object::Model),
        created: 0,
        owned_by: Some("test".to_owned()),
        meta: Default::default(),
        capabilities: None,
        extra: Default::default(),
    };
    let state = AgentState::new(
        model,
        Startup {
            root_dir: root_dir.to_path_buf(),
            system_prompt: "system".to_owned(),
        },
        ToolPolicy::Full,
        SchemaMode::Standard,
        RequestOptions::default(),
        CompactionSettings::for_context_window(65536),
        SkillRegistry::default(),
        Arc::new(McpRegistry::default()),
    );
    let mut state = state;
    state
        .open(Opened::fresh(root_dir, root_dir, None))
        .expect("open a fresh session");
    state.push_message(ChatMessage::user_message("run it"));
    Arc::new(Mutex::new(state))
}

fn sse(chunks: &[Value]) -> String {
    let mut body: String = chunks.iter().map(|c| format!("data: {c}\n\n")).collect();
    body.push_str("data: [DONE]\n\n");
    body
}

fn delta(delta: Value, finish_reason: Option<&str>) -> Value {
    json!({"choices": [{"index": 0, "finish_reason": finish_reason, "delta": delta}]})
}

/// A writer that fails every write: the renderer's first draw fails, the way
/// a broken stdout would.
struct FailingWriter;

impl io::Write for FailingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let _ = buf;
        Err(io::Error::other("the writer fails"))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn a_render_failure_leaves_no_detached_agent_task() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    let state = new_state(tempdir.path());
    let marker = std::env::temp_dir().join(format!("clanker-turn-{}", std::process::id()));
    let _ = std::fs::remove_file(&marker);
    // The model response asks for a slow command: if the agent task outlived
    // the failed UI, the command would run on and leave its marker.
    let command = format!("sleep 2 && touch '{}'", marker.display());
    let body = sse(&[delta(
        json!({"tool_calls": [{"index": 0, "id": "call_r", "type": "function",
                    "function": {"name": "bash", "arguments": json!({"command": command}).to_string()}}]}),
        Some("tool_calls"),
    )]);
    let (url, _server) = fake_server(vec![body]).await?;
    let client = LlamaCppClient::new(url.as_str())?;
    let session = Arc::new(AtomicBool::new(false));
    let store = CodemodeStore::default();
    let web = WebConfig::default();
    let turn = Turn {
        approval: ApprovalMode::Yolo,
        session: &session,
        store: &store,
        web: &web,
        interactive: false,
    };
    let (reader, _no_input) = tokio::io::duplex(16);
    let mut term = Terminal::from_reader(BufReader::new(reader));
    let mut out = FailingWriter;

    let err = run_turn(&client, &state, plain(), &turn, &mut term, &mut out)
        .await
        .expect_err("the renderer fails");
    // The turn is over: whatever the agent task was doing, it is dead by now.
    // Give a detached task the command's full runtime, then check it never
    // touched the marker.
    tokio::time::sleep(Duration::from_millis(2500)).await;
    assert!(
        !marker.exists(),
        "the agent task outlived the failed turn: {err:#}"
    );
    let _ = std::fs::remove_file(&marker);
    let state = state.lock().await;
    let answer = state
        .history()
        .find(|message| message.tool_call_id.as_deref() == Some("call_r"))
        .expect("the failed render must still reconcile the tool call");
    assert!(answer.content.contains(TOOL_CALL_ABORTED), "{answer:?}");
    let log_path = state.log().expect("session log").path().to_owned();
    drop(state);
    let restored = session::load(&log_path)?;
    assert!(
        restored
            .messages
            .iter()
            .any(|message| message.tool_call_id.as_deref() == Some("call_r")),
        "the reconciled answer must be persisted"
    );
    Ok(())
}
