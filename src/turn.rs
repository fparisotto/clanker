//! One interactive turn: the approval gate, the Ctrl-C watcher, the agent
//! task, and the renderer, with the cleanup that keeps the turn from leaving
//! a detached agent task behind.
//!
//! The agent task runs on a spawned task because the renderer owns the
//! terminal while the turn runs. Every exit path aborts that task and awaits
//! its termination before reconciling history or returning: dropping the
//! handle alone would detach the task, and a running tool or model request
//! would outlive the UI.

use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::agent::{self, AgentState, Interrupt};
use crate::codemode::CodemodeStore;
use crate::config::WebConfig;
use crate::llamacpp_client::LlamaCppClient;
use crate::tools::{ApprovalGate, ApprovalMode, INTERRUPTED, TOOL_CALL_ABORTED};
use crate::ui::{Terminal, Ui, render};

use anyhow::Context;
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::Mutex;
use tokio::sync::mpsc;
use tracing::debug;

/// One turn's configuration: what the gate and the agent need.
pub struct Turn<'a> {
    /// The approval mode of the turn.
    pub approval: ApprovalMode,
    /// The session's taint flag: the yolo gate asks while it is set.
    pub session: &'a Arc<AtomicBool>,
    /// The codemode store of the turn.
    pub store: &'a CodemodeStore,
    /// The web configuration of the turn.
    pub web: &'a WebConfig,
    /// Whether the turn runs with a terminal, so approval questions have
    /// somewhere to go.
    pub interactive: bool,
}

/// Run one turn: build the gate, watch Ctrl-C, run the agent and render its
/// output. The agent task never outlives the turn: every exit aborts it and
/// awaits its termination, so no tool or model request runs after the UI is
/// gone and history is not mutated by a live task.
pub async fn run_turn<W: Write>(
    client: &LlamaCppClient,
    state: &Arc<Mutex<AgentState>>,
    ui: Ui,
    turn: &Turn<'_>,
    term: &mut Terminal,
    out: &mut W,
) -> anyhow::Result<()> {
    let (tx, rx) = mpsc::channel(100);
    // The gate of a turn with a terminal always carries the event channel: a
    // tainted session asks even under yolo, and the question needs somewhere
    // to go. The gate without one is the no-terminal path: yolo runs
    // everything without asking, taint included; ask blocks, and the agent
    // loop fails the turn on the block.
    let gate = match (turn.interactive, turn.approval) {
        (true, ApprovalMode::Yolo) => ApprovalGate::yolo_asking(tx.clone(), turn.session.clone()),
        (true, ApprovalMode::Ask) => ApprovalGate::ask(tx.clone(), turn.session.clone()),
        (false, ApprovalMode::Yolo) => ApprovalGate::yolo(),
        (false, ApprovalMode::Ask) => ApprovalGate::ask_no_terminal(),
    };
    let interrupt = Interrupt::new();
    let watcher = tokio::spawn(watch_ctrl_c(interrupt.clone()));
    let response = tokio::spawn({
        let client = client.clone();
        let state = state.clone();
        let store = turn.store.clone();
        let web = turn.web.clone();
        async move { agent::execute(state, &client, tx, gate, &store, &web).await }
    });
    let rendered = render(rx, ui, term, interrupt.clone(), out).await;
    watcher.abort();
    let turn = match rendered {
        Ok(turn) => turn,
        Err(err) => {
            // The UI failed: abort the agent task and await its termination,
            // so it does not run on after the turn. A `Drop` guard cannot
            // await, and the handle is consumed by the await, so the abort
            // lives on the exit path itself.
            response.abort();
            let _ = response.await;
            reconcile_missing(state, TOOL_CALL_ABORTED).await;
            return Err(err);
        }
    };
    if turn.is_interrupted() {
        // Dropping the future closes the response stream and kills the running
        // command's process group; awaiting the task keeps it from racing the
        // reconciliation of the interrupted turn's history.
        response.abort();
        let _ = response.await;
        reconcile_missing(state, INTERRUPTED).await;
        return Ok(());
    }
    let result = match response.await {
        Ok(result) => result,
        Err(err) => {
            reconcile_missing(state, TOOL_CALL_ABORTED).await;
            anyhow::bail!("Join error: {err:?}");
        }
    };
    reconcile_missing(state, TOOL_CALL_ABORTED).await;
    result.context("Fail to execute agent call")?;
    if ui.show_summary()
        && let Some(call) = turn.last()
    {
        let ledger = state.lock().await.tokens();
        println!("{}", ui.token_report(&ledger, Some(call)));
    }
    Ok(())
}

async fn reconcile_missing(state: &Arc<Mutex<AgentState>>, text: &str) {
    let filled = state.lock().await.fill_unanswered_tool_calls(text);
    if filled > 0 {
        debug!("turn ended, {filled} tool calls answered as incomplete");
    }
}

/// Hear Ctrl-C for the duration of one turn; when the watcher is dropped,
/// Ctrl-C returns to killing the process. Ctrl-C reaches the whole foreground
/// process group, so a running command dies with the turn.
async fn watch_ctrl_c(interrupt: Interrupt) {
    match signal(SignalKind::interrupt()) {
        Ok(mut ctrl_c) => loop {
            if ctrl_c.recv().await.is_none() {
                return;
            }
            interrupt.trigger();
        },
        Err(err) => debug!("Ctrl-C cannot be watched, a turn cannot be stopped: {err}"),
    }
}
