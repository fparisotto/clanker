use std::collections::BTreeMap;

use anyhow::anyhow;
use clanker::agent::{CompactionReport, Interrupt, LastCall, Output, TokenLedger, TokenReason};
use clanker::llamacpp_client::{Timings, Usage};
use clanker::tools::{ApprovalMode, Decision};
use clanker::ui::render;
use clanker::ui::{Terminal, Ui, clip};
use pretty_assertions::assert_eq;
use serde_json::json;
use std::io::Cursor;
use std::time::Duration;
use tokio::io::BufReader;
use tokio::sync::{mpsc, oneshot};

/// Colors pinned off: `Ui::new` reads the terminal state of stdout, which is
/// true when `cargo test` runs on a tty, so the fixture overrides it.
fn plain() -> Ui {
    Ui::new(false, false, false).with_ansi(false)
}

fn usage(prompt: u64, completion: u64, reasoning: Option<u64>, cached: Option<u64>) -> Usage {
    let mut prompt_details = BTreeMap::new();
    if let Some(cached) = cached {
        prompt_details.insert("cached_tokens".to_string(), json!(cached));
    }
    let mut completion_details = BTreeMap::new();
    if let Some(reasoning) = reasoning {
        completion_details.insert("reasoning_tokens".to_string(), json!(reasoning));
    }
    Usage {
        completion_tokens: completion,
        prompt_tokens: prompt,
        total_tokens: prompt + completion,
        prompt_tokens_details: prompt_details,
        completion_tokens_details: completion_details,
        extra: Default::default(),
    }
}

fn call(
    reason: TokenReason,
    usage: Usage,
    timings: Option<Timings>,
    finish_reason: Option<&str>,
) -> LastCall {
    LastCall {
        reason,
        usage,
        timings,
        finish_reason: finish_reason.map(str::to_string),
    }
}

fn timings() -> Timings {
    Timings {
        cache_n: 42_900,
        predicted_ms: 100.0,
        predicted_n: 149,
        predicted_per_second: Some(63.2),
        predicted_per_token_ms: Some(15.8),
        prompt_ms: 1300.0,
        prompt_n: 800,
        prompt_per_second: Some(18_800.0),
        prompt_per_token_ms: Some(1.6),
        draft_n: Some(6),
        draft_n_accepted: Some(5),
        extra: Default::default(),
    }
}

#[test]
fn test_compaction_start_line() {
    let ui = plain();
    assert_eq!(
        ui.compaction_start(62_300, 128_000),
        "◆ compacting · ~62.3k/128.0k 48% · summarizing…"
    );
    // A zero window must not divide by zero.
    assert_eq!(
        ui.compaction_start(10, 0),
        "◆ compacting · ~0.0k/0.0k 0% · summarizing…"
    );
}

#[test]
fn test_compaction_line() {
    let ui = plain();
    let report = CompactionReport {
        tokens_before: 60_000,
        tokens_after: 12_000,
        summarized_messages: 14,
        usage: None,
    };
    assert_eq!(
        ui.compaction(&report),
        "◆ compacted 14 messages · ~60.0k → ~12.0k tokens"
    );
    let report = CompactionReport {
        usage: Some(usage(50_000, 210, None, None)),
        ..report
    };
    assert_eq!(
        ui.compaction(&report),
        "◆ compacted 14 messages · ~60.0k → ~12.0k tokens · summarizer in 50.0k out 210"
    );
}

#[test]
fn test_token_call() {
    let ui = plain();
    let call = call(
        TokenReason::Agent,
        usage(43_700, 149, Some(96), Some(42_900)),
        Some(timings()),
        Some("tool_calls"),
    );
    assert_eq!(
        ui.token_call(&call),
        "● agent · in 43.7k (cache 42.9k 98%) · out 149 (reason 96 · text 53) · prefill 18.8k tok/s · decode 63.2 tok/s · draft 5/6 · tool_calls · 1.4s"
    );
}

#[test]
fn test_token_call_without_split_or_timings() {
    let ui = plain();
    let call = call(
        TokenReason::Compaction,
        usage(500, 50, None, None),
        None,
        Some("stop"),
    );
    assert_eq!(
        ui.token_call(&call),
        "◆ compact · in 500 · out 50 (reason n/a) · stop"
    );
}

#[test]
fn test_token_report() {
    let ui = plain();
    let mut ledger = TokenLedger::default();
    ledger.record(TokenReason::Agent, &usage(1000, 100, Some(60), Some(800)));
    ledger.record(TokenReason::Agent, &usage(2000, 200, Some(140), Some(1600)));
    ledger.record(TokenReason::Compaction, &usage(500, 50, Some(20), None));
    let last = call(
        TokenReason::Agent,
        usage(47_700, 822, Some(600), Some(46_700)),
        Some(Timings {
            prompt_per_second: None,
            draft_n: None,
            draft_n_accepted: None,
            prompt_ms: 12_000.0,
            ..timings()
        }),
        Some("stop"),
    );
    assert_eq!(
            ui.token_report(&ledger, Some(&last)),
            [
                "◆ session · in 3.5k · out 350 · total 3.9k",
                "  agent      2 calls · in 3.0k (cache 2.4k 80%) · out 300 (reason 200 · text 100)",
                "  compaction 1 call · in 500 (cache 0 0%) · out 50 (reason 20 · text 30)",
                "◆ last · in 47.7k (cache 46.7k 97%) · out 822 (reason 600 · text 222) · decode 63.2 tok/s · stop · 12.1s",
            ]
            .join("\n")
        );
}

#[test]
fn test_token_report_empty_ledger() {
    let ui = plain();
    assert_eq!(
        ui.token_report(&TokenLedger::default(), None),
        "◆ session · in 0 · out 0 · total 0"
    );
}

#[test]
fn test_prompt() {
    let ui = plain();
    assert_eq!(ui.prompt(12_345, 65_536), "[12.3k/65.5k 18%] ❯ ");
    assert_eq!(ui.prompt(10, 0), "[0.0k/0.0k 0%] ❯ ");
    let ui = ui.with_ansi(true);
    assert!(
        ui.prompt(60_000, 65_536)
            .starts_with("\x1b[31m[60.0k/65.5k 91%]")
    );
    assert!(ui.prompt(40_000, 65_536).starts_with("\x1b[33m"));
}

#[test]
fn test_prompt_read_only_badge() {
    let ui = Ui::new(false, false, true).with_ansi(false);
    assert_eq!(ui.prompt(10, 0), "[0.0k/0.0k 0%] read-only ❯ ");
}

#[test]
fn test_tool_lines() {
    let ui = plain();
    let args = json!({"command": "cargo test\necho done"}).to_string();
    assert_eq!(ui.tool_call("bash", &args), "● bash cargo test");
    assert_eq!(ui.tool_call("other", "not json"), "● other ");
    assert_eq!(ui.tool_result(true, "a\nb\n"), "  └ ok · 2 lines");
    assert_eq!(
        ui.tool_result(false, "\n--- FAILED (Status: exit status: 3) ---\n"),
        "  └ --- FAILED (Status: exit status: 3) ---"
    );
}

#[test]
fn test_notice_and_error() {
    let ui = plain();
    assert_eq!(ui.notice("Nothing to compact"), "Nothing to compact");
    // The error line carries the full chain: contexts joined with ': '.
    let err = anyhow!("connection refused").context("Fail to call chat api");
    assert_eq!(
        ui.error(&err),
        "✗ Fail to call chat api: connection refused"
    );

    let ui = ui.with_ansi(true);
    assert_eq!(
        ui.notice("Nothing to compact"),
        "\x1b[2mNothing to compact\x1b[0m"
    );
}

#[test]
fn test_clip() {
    assert_eq!(clip(&"é".repeat(5), 3), "ééé…");
    assert_eq!(clip("abc", 3), "abc");
}

#[test]
fn test_approval_lines() {
    let ui = plain();
    assert_eq!(
        ui.approval_request("cargo test --all", None),
        "◆ bash · cargo test --all"
    );
    // A multi-line command is shown by its first line, the same rule as the tool
    // call line.
    assert_eq!(
        ui.approval_request("for i in 1 2\ndo echo $i\ndone", None),
        "◆ bash · for i in 1 2"
    );
    assert_eq!(
        ui.approval_choices(false),
        "  allow once [a] · block [b] · allow all this session [s]"
    );
    assert_eq!(
        ui.approval_request(
            "cargo test --all",
            Some("requested after web content was fetched; the command may originate from fetched content")
        ),
        "◆ bash · cargo test --all\n  requested after web content was fetched; the command may originate from fetched content"
    );
    assert_eq!(ui.approval_choices(true), "  allow once [a] · block [b]");
    assert_eq!(ui.approval_decision(Decision::Allow), "  └ allowed");
    assert_eq!(
        ui.approval_decision(Decision::AllowSession),
        "  └ allowed, every command this session"
    );
    assert_eq!(ui.approval_decision(Decision::Block), "  └ blocked");

    let ui = ui.with_ansi(true);
    assert_eq!(
        ui.approval_decision(Decision::Block),
        "\x1b[31m  └ blocked\x1b[0m"
    );
}

#[test]
fn test_prompt_yolo_badge() {
    let ui = plain().with_approval(ApprovalMode::Yolo);
    assert_eq!(ui.prompt(10, 0), "[0.0k/0.0k 0%] yolo ❯ ");
    // Ask mode, the default, adds no badge: the prompt reads like a normal prompt
    // and the question comes with the first command.
    assert_eq!(plain().prompt(10, 0), "[0.0k/0.0k 0%] ❯ ");
}

/// One approval question through the renderer, answered by `input`: the shape of
/// a real turn, events and question on the one event channel, the answer back on
/// a oneshot.
async fn render_one_approval(input: &str) -> Decision {
    let (tx, rx) = mpsc::channel(10);
    let (reply, answer) = oneshot::channel();

    tx.send(Output::ToolCall {
        name: "bash".to_owned(),
        args: json!({"command": "cargo test"}).to_string(),
    })
    .await
    .expect("event");
    tx.send(Output::Approval {
        command: "cargo test".to_owned(),
        reason: None,
        reply,
    })
    .await
    .expect("question");
    tx.send(Output::ToolResult {
        name: "bash".to_owned(),
        success: true,
        output: "ok".to_owned(),
    })
    .await
    .expect("event");
    drop(tx);

    let mut term = Terminal::from_reader(BufReader::new(Cursor::new(input.as_bytes().to_vec())));
    let turn = render(rx, plain(), &mut term, Interrupt::new())
        .await
        .expect("render");
    assert!(turn.last().is_none(), "the stream carried no model call");
    answer.await.expect("answer")
}

#[tokio::test]
async fn test_render_answers_the_approval_question() -> anyhow::Result<()> {
    assert_eq!(render_one_approval("a\n").await, Decision::Allow);
    assert_eq!(render_one_approval("s\n").await, Decision::AllowSession);
    assert_eq!(render_one_approval("b\n").await, Decision::Block);
    // End of input answers the safe decision: the command does not run.
    assert_eq!(render_one_approval("").await, Decision::Block);
    Ok(())
}

#[test]
fn test_interrupted_line() {
    let ui = plain();
    assert_eq!(ui.interrupted(), "◆ interrupted by the user · Ctrl-C");
    assert_eq!(
        ui.with_ansi(true).interrupted(),
        "\x1b[33m◆ interrupted by the user · Ctrl-C\x1b[0m"
    );
}

#[tokio::test]
async fn test_render_stops_at_the_interrupt() -> anyhow::Result<()> {
    let (tx, rx) = mpsc::channel(4);
    tx.send(Output::MessageToken("hello".to_owned()))
        .await
        .expect("event");
    // The channel stays open, no send and no drop: by the time the key is
    // pressed the renderer is waiting on the empty channel, so the interrupt is
    // the only ready arm of its select, and the test has no racing arms.
    let keeper = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(60)).await;
        drop(tx);
    });
    // A terminal with no input to read: the reader side of a duplex pair, which
    // waits for a writer that never writes.
    let (reader, _no_input) = tokio::io::duplex(16);
    let mut term = Terminal::from_reader(BufReader::new(reader));

    let interrupt = Interrupt::new();
    let press = {
        let pressed = interrupt.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            pressed.trigger();
        })
    };

    let turn = render(rx, plain(), &mut term, interrupt).await?;
    assert!(turn.is_interrupted(), "Ctrl-C ends the turn");
    assert!(turn.last().is_none(), "no model call was reported");
    keeper.abort();
    press.await?;
    Ok(())
}

/// Ctrl-C while a question is waiting: the command does not run, and the turn
/// ends. The question is answered by the interrupt alone, so the terminal input
/// has to stay unread.
#[tokio::test]
async fn test_interrupt_blocks_a_pending_question() -> anyhow::Result<()> {
    let (tx, rx) = mpsc::channel(10);
    let (reply, answer) = oneshot::channel();
    tx.send(Output::ToolCall {
        name: "bash".to_owned(),
        args: json!({"command": "cargo test"}).to_string(),
    })
    .await
    .expect("event");
    tx.send(Output::Approval {
        command: "cargo test".to_owned(),
        reason: None,
        reply,
    })
    .await
    .expect("question");

    let (reader, _no_input) = tokio::io::duplex(16);
    let mut term = Terminal::from_reader(BufReader::new(reader));
    let interrupt = Interrupt::new();
    // The press comes after the renderer has read the two events and is waiting
    // on the question: the terminal has nothing to read, so the interrupt is the
    // only arm of that select that can resolve.
    let press = {
        let pressed = interrupt.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            pressed.trigger();
        })
    };

    let turn = render(rx, plain(), &mut term, interrupt)
        .await
        .expect("render");
    drop(tx);
    press.await?;
    assert!(turn.is_interrupted(), "Ctrl-C ends the turn");
    assert_eq!(
        answer.await.expect("answer"),
        Decision::Block,
        "an interrupted command does not run"
    );
    Ok(())
}
