use std::collections::BTreeMap;

use anyhow::anyhow;
use clanker::agent::{CompactionReport, Interrupt, LastCall, Output, TokenLedger, TokenReason};
use clanker::llamacpp_client::{ChatMessage, ChatRole, Timings, Usage};
use clanker::tools::{ApprovalMode, Decision, ToolPolicy};
use clanker::ui::render;
use clanker::ui::{
    MessageView, PromptView, TRANSCRIPT_CHARS, TRANSCRIPT_MESSAGES, Terminal, Ui, clip, replay,
};
use pretty_assertions::assert_eq;
use serde_json::json;
use std::io::Cursor;
use std::time::Duration;
use tokio::io::BufReader;
use tokio::sync::{mpsc, oneshot};

/// Colors pinned off: `Ui::new` reads the terminal state of stdout, which is
/// true when `cargo test` runs on a tty, so the fixture overrides it.
fn plain() -> Ui {
    Ui::new(false, false, ToolPolicy::Full).with_ansi(false)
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
    assert_eq!(ui.prompt(12_345, 65_536), "[12.3k/65.5k 18%]");
    assert_eq!(ui.prompt(10, 0), "[0.0k/0.0k 0%]");
    let ui = ui.with_ansi(true);
    assert!(
        ui.prompt(60_000, 65_536)
            .starts_with("\x1b[31m[60.0k/65.5k 91%]")
    );
    assert!(ui.prompt(40_000, 65_536).starts_with("\x1b[33m"));
}

// The cursor marker heads the input line below the prompt badge.
#[test]
fn test_input_marker() {
    assert_eq!(plain().input_marker(), "❯ ");
    assert_eq!(
        plain().with_ansi(true).input_marker(),
        "\x1b[1;35m❯\x1b[0m "
    );
}

#[test]
fn test_prompt_read_only_badge() {
    let ui = Ui::new(false, false, ToolPolicy::ReadOnly).with_ansi(false);
    assert_eq!(ui.prompt(10, 0), "[0.0k/0.0k 0%] read-only");
}

#[test]
fn test_prompt_offline_badge() {
    let ui = Ui::new(false, false, ToolPolicy::Offline).with_ansi(false);
    assert_eq!(ui.prompt(10, 0), "[0.0k/0.0k 0%] offline");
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
    assert_eq!(ui.error(&anyhow!("bad\x1b[2J")), "✗ bad\\x1b[2J");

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
fn test_terminal_controls_are_visible() {
    assert_eq!(
        clanker::text::escape_terminal("a\x1b[2J\r\t\n"),
        "a\\x1b[2J\\x0d\\x09\n"
    );
}

#[test]
fn test_approval_lines() {
    let ui = plain();
    assert_eq!(
        ui.approval_request("cargo test --all", None),
        "◆ bash · cargo test --all"
    );
    // The question shows the full command: every line and every character,
    // unclipped, because the approval decides on all of it.
    assert_eq!(
        ui.approval_request("for i in 1 2\ndo echo $i\ndone", None),
        "◆ bash · for i in 1 2\ndo echo $i\ndone"
    );
    let long = "cargo test --all".repeat(10);
    assert_eq!(ui.approval_request(&long, None), format!("◆ bash · {long}"));
    assert_eq!(
        ui.approval_request("echo ok\x1b[2J\r\t", None),
        "◆ bash · echo ok\\x1b[2J\\x0d\\x09"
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
    assert_eq!(
        ui.approval_choices(true),
        "  allow once [a] · allow and untaint [t] · block [b]"
    );
    assert_eq!(ui.approval_decision(Decision::Allow), "  └ allowed");
    assert_eq!(
        ui.approval_decision(Decision::AllowSession),
        "  └ allowed, every command this session"
    );
    assert_eq!(
        ui.approval_decision(Decision::AllowUntaint),
        "  └ allowed, web taint cleared"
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
    assert_eq!(ui.prompt(10, 0), "[0.0k/0.0k 0%] yolo");
    // Ask mode, the default, adds no badge: the prompt reads like a normal prompt
    // and the question comes with the first command.
    assert_eq!(plain().prompt(10, 0), "[0.0k/0.0k 0%]");
}

/// Every event of one turn through the renderer: the events arrive in order,
/// the channel closes, and the turn ends. The terminal has no input, which is
/// fine because none of these events asks a question.
async fn render_events(ui: Ui, outputs: Vec<Output>) -> anyhow::Result<String> {
    let (tx, rx) = mpsc::channel(outputs.len().max(1));
    for output in outputs {
        tx.send(output).await.expect("event");
    }
    drop(tx);
    let (reader, _no_input) = tokio::io::duplex(16);
    let mut term = Terminal::from_reader(BufReader::new(reader));
    let mut out = Vec::new();
    render(rx, ui, &mut term, Interrupt::new(), &mut out).await?;
    Ok(String::from_utf8(out).expect("utf8"))
}

/// The reasoning stream is gated on `--show-reasoning`: with it off nothing is
/// written, and with it on the tokens go out verbatim, unthrottled.
#[tokio::test]
async fn test_render_gates_reasoning_on_the_flag() -> anyhow::Result<()> {
    let events = || vec![Output::ReasoningToken("thinking\u{2026}".to_owned())];
    assert_eq!(
        render_events(plain(), events()).await?.as_str(),
        "",
        "no flag, no reasoning"
    );
    assert_eq!(
        render_events(
            Ui::new(true, false, ToolPolicy::Full).with_ansi(false),
            events()
        )
        .await?
        .as_str(),
        "thinking\u{2026}\n"
    );
    Ok(())
}

/// The two compaction lines and the token footer are written by the renderer,
/// not only formatted by `Ui`: the wiring is what has never been exercised.
#[tokio::test]
async fn test_render_writes_the_compaction_lines() -> anyhow::Result<()> {
    assert_eq!(
        render_events(
            plain(),
            vec![Output::CompactionStart {
                context_tokens: 62_300,
                context_window: 128_000,
            }],
        )
        .await?
        .as_str(),
        "\u{25c6} compacting \u{b7} ~62.3k/128.0k 48% \u{b7} summarizing\u{2026}\n"
    );
    assert_eq!(
        render_events(
            plain(),
            vec![Output::Compaction(CompactionReport {
                tokens_before: 60_000,
                tokens_after: 12_000,
                summarized_messages: 14,
                usage: None,
            })],
        )
        .await?
        .as_str(),
        "\u{25c6} compacted 14 messages \u{b7} ~60.0k \u{2192} ~12.0k tokens\n"
    );
    Ok(())
}

/// The token report is gated on `--show-summary`; the speed footer is not. The
/// footer comes from the timings of the last call and is written even when the
/// summary is off, so a test that expected silence there would be wrong.
#[tokio::test]
async fn test_render_gates_only_the_token_report() -> anyhow::Result<()> {
    let call = LastCall {
        reason: TokenReason::Agent,
        usage: usage(100, 10, None, None),
        timings: Some(Timings {
            prompt_per_second: None,
            draft_n: None,
            draft_n_accepted: None,
            prompt_ms: 1_300.0,
            predicted_n: 149,
            ..timings()
        }),
        finish_reason: Some("stop".to_owned()),
    };
    let events = || vec![Output::Summary(call.clone())];

    assert_eq!(
        render_events(plain(), events()).await?.as_str(),
        "\n\u{23af} 149 tokens \u{b7} 63.2 tok/s\n",
        "the footer prints without --show-summary"
    );
    let with_summary = render_events(
        Ui::new(false, true, ToolPolicy::Full).with_ansi(false),
        events(),
    )
    .await?;
    assert!(
        with_summary.starts_with("\u{25cf} agent \u{b7} in 100 \u{b7} out 10"),
        "{with_summary}"
    );
    assert!(
        with_summary.ends_with("\n\u{23af} 149 tokens \u{b7} 63.2 tok/s\n"),
        "{with_summary}"
    );
    Ok(())
}

/// The startup and skill-injection lines: the summary of a scan and the line
/// naming an expanded `/skill:name`.
#[test]
fn test_skills_startup_lines() {
    let ui = plain();
    assert_eq!(
        ui.skills_summary(3, 1),
        "\u{25c6} skills: 3 loaded \u{b7} 1 warnings"
    );
    assert_eq!(
        ui.skill_invocation("pdf", 4_812),
        "\u{25c6} skill pdf \u{b7} 4812 chars of instructions"
    );
}

/// The startup trust question: the directory and what it holds above the keys,
/// and a hostile directory name cannot carry escape sequences into it.
#[test]
fn test_trust_question() {
    let ui = plain();
    assert_eq!(
        ui.trust_question("/repo", ".mcp.json"),
        concat!(
            "◆ trust this project? /repo\n\n",
            "  it holds .mcp.json: trusting loads them, and they can run code and steer the model.\n\n",
            "  trust [t]           load them and save the decision\n\n",
            "  trust parent [p]    load them and save the decision at the parent directory\n\n",
            "  trust session [s]   load them and save nothing\n\n",
            "  no [n]              skip them and save the decision\n\n",
            "  no session [x]      skip them and save nothing",
        )
    );
    let colored = Ui::new(false, false, ToolPolicy::Full).with_ansi(true);
    let question = colored.trust_question("/repo\u{1b}[31m", ".mcp.json");
    assert!(
        question.contains("\\x1b"),
        "the escape renders visibly: {question}"
    );
}

/// One approval question through the renderer, answered by `input`: the shape of
/// a real turn, events and question on the one event channel, the answer back on
/// a oneshot. `reason` names the taint provenance when the question is a
/// tainted one.
async fn render_one_approval(input: &str, reason: Option<&str>) -> Decision {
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
        reason: reason.map(str::to_owned),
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
    let mut out = Vec::new();
    let turn = render(rx, plain(), &mut term, Interrupt::new(), &mut out)
        .await
        .expect("render");
    assert!(turn.last().is_none(), "the stream carried no model call");
    answer.await.expect("answer")
}

#[tokio::test]
async fn test_render_answers_the_approval_question() -> anyhow::Result<()> {
    assert_eq!(render_one_approval("a\n", None).await, Decision::Allow);
    assert_eq!(
        render_one_approval("s\n", None).await,
        Decision::AllowSession
    );
    assert_eq!(render_one_approval("b\n", None).await, Decision::Block);
    // End of input answers the safe decision: the command does not run.
    assert_eq!(render_one_approval("", None).await, Decision::Block);
    Ok(())
}

#[tokio::test]
async fn test_render_answers_a_tainted_question_with_the_untaint_key() -> anyhow::Result<()> {
    let reason = Some("requested after web content was fetched");
    assert_eq!(
        render_one_approval("t\n", reason).await,
        Decision::AllowUntaint
    );
    // On an untainted question `t` is not an answer: the command does not run.
    assert_eq!(render_one_approval("t\n", None).await, Decision::Block);
    Ok(())
}

// The prompt is drawn while raw mode is on, where the tty does not translate
// `\n`: every newline in the draw must carry its own carriage return, or the
// input lands shifted right by the prompt's width and wraps in the wrong place.
#[test]
fn test_prompt_view_writes_carriage_return_before_every_newline() {
    let mut view = PromptView::new();
    let mut out = Vec::new();
    // Width 10, indent 2: the wrapped line holds 8 characters.
    // The buffer holds `\n` only: paste normalizes `\r\n`, Alt+Enter inserts
    // `\n`.
    view.draw(&mut out, "PROMPT", "❯ ", "abcdefghij\nz", 12, 10)
        .expect("draw");
    let drawn = String::from_utf8(out).expect("utf8");
    assert_eq!(drawn, "PROMPT\r\n❯ abcdefgh\r\n  ij\r\n  z");
}

// An empty buffer still puts the cursor on the input line, and a redraw never
// moves up by 0: xterm-compatible terminals read a 0 parameter as 1, which
// would climb into the transcript line above and erase it with the clear.
#[test]
fn test_empty_buffer_keeps_the_cursor_on_the_input_line() {
    let mut view = PromptView::new();
    let mut out = Vec::new();
    view.draw(&mut out, "P", "❯ ", "", 0, 80).expect("draw");
    let first = String::from_utf8(out.clone()).expect("utf8");
    assert_eq!(first, "P\r\n❯ ");

    out.clear();
    view.draw(&mut out, "P", "❯ ", "", 0, 80).expect("redraw");
    let redraw = String::from_utf8(out).expect("utf8");
    assert_eq!(redraw, "\x1b[1A\r\x1b[JP\r\n❯ ");
}

// Redraw clears the previously drawn region before repainting.
#[test]
fn test_prompt_view_repaint_clears_the_previous_region() {
    let mut view = PromptView::new();
    let mut out = Vec::new();
    view.draw(&mut out, "P", "❯ ", "ab", 2, 80).expect("draw");
    out.clear();
    view.draw(&mut out, "P", "❯ ", "abc", 3, 80)
        .expect("redraw");
    let drawn = String::from_utf8(out).expect("utf8");
    assert_eq!(drawn, "\x1b[1A\r\x1b[JP\r\n❯ abc");
}

// The caret moves with the editor cursor: the draw places the terminal caret
// on `cursor`, and the next redraw clears from the caret's row, not the region
// end, so it never climbs into the transcript above the prompt.
#[test]
fn test_prompt_view_places_the_caret_and_clears_from_its_row() {
    let mut view = PromptView::new();
    let mut out = Vec::new();
    // Width 4, indent 2: "abcdef" wraps as "❯ ab" / "  cd" / "  ef".
    // Cursor 1 sits between "a" and "b": column 3 (marker "❯ " is 2 wide).
    view.draw(&mut out, "P", "❯ ", "abcdef", 1, 4)
        .expect("draw");
    let drawn = String::from_utf8(out.clone()).expect("utf8");
    assert_eq!(drawn, "P\r\n❯ ab\r\n  cd\r\n  ef\x1b[2A\r\x1b[3C");

    // Redraw from the caret's row: up 1 to the prompt line, not up 3.
    out.clear();
    view.draw(&mut out, "P", "❯ ", "abcdefg", 0, 4)
        .expect("redraw");
    let redraw = String::from_utf8(out).expect("utf8");
    assert_eq!(
        redraw,
        "\x1b[1A\r\x1b[JP\r\n❯ ab\r\n  cd\r\n  ef\r\n  g\x1b[3A\r\x1b[2C"
    );
}

// The answer is a single keypress: no Enter, and keys that are not answers are
// ignored until one arrives.
#[tokio::test]
async fn test_render_answers_the_approval_question_without_enter() -> anyhow::Result<()> {
    assert_eq!(render_one_approval("a", None).await, Decision::Allow);
    assert_eq!(render_one_approval("s", None).await, Decision::AllowSession);
    assert_eq!(render_one_approval("b", None).await, Decision::Block);
    assert_eq!(render_one_approval("xyzab", None).await, Decision::Allow);
    Ok(())
}

// In raw mode Ctrl-C is the byte 0x03, not a signal: it blocks the command and
// ends the turn.
#[tokio::test]
async fn test_render_ctrl_c_byte_blocks_the_question() -> anyhow::Result<()> {
    let (tx, rx) = mpsc::channel(10);
    let (reply, answer) = oneshot::channel();
    tx.send(Output::Approval {
        command: "cargo test".to_owned(),
        reason: None,
        reply,
    })
    .await
    .expect("question");
    drop(tx);

    let mut term = Terminal::from_reader(BufReader::new(Cursor::new(b"\x03".to_vec())));
    let mut out = Vec::new();
    let turn = render(rx, plain(), &mut term, Interrupt::new(), &mut out)
        .await
        .expect("render");
    assert!(turn.is_interrupted(), "Ctrl-C ends the turn");
    assert_eq!(
        answer.await.expect("answer"),
        Decision::Block,
        "an interrupted command does not run"
    );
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

    let turn = render(rx, plain(), &mut term, interrupt, &mut Vec::new()).await?;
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

    let mut out = Vec::new();
    let turn = render(rx, plain(), &mut term, interrupt, &mut out)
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

// The caret may sit mid-region when a draw places it on the editor cursor.
// settle moves it to the region bottom before the submitted newline, or the
// transcript would overwrite stale input lines.
#[test]
fn test_settle_moves_the_caret_below_the_region() {
    let mut view = PromptView::new();
    let mut out = Vec::new();
    // Cursor 5 is the `\n`: caret at the end of "first", one row above the
    // region bottom.
    view.draw(&mut out, "P", "❯ ", "first\nsecond", 5, 80)
        .expect("draw");
    let drawn = String::from_utf8(out.clone()).expect("utf8");
    assert_eq!(drawn, "P\r\n❯ first\r\n  second\x1b[1A\r\x1b[7C");

    out.clear();
    view.settle(&mut out).expect("settle");
    let settled = String::from_utf8(out).expect("utf8");
    assert_eq!(settled, "\x1b[1B\r");
}

// The input marker is style-painted: its escape sequences consume no columns.
// Counting its characters instead of its visible width would place the caret
// 11 columns right of where it belongs and wrap the input 11 columns early.
#[test]
fn test_styled_marker_counts_visible_columns_only() {
    let mut view = PromptView::new();
    let mut out = Vec::new();
    let marker = "\x1b[1;95m❯\x1b[0m ";
    // Cursor 0: the caret lands on column 2, the marker's visible width.
    view.draw(&mut out, "P", marker, "abc", 0, 80)
        .expect("draw");
    let drawn = String::from_utf8(out).expect("utf8");
    assert_eq!(drawn, format!("P\r\n{marker}abc\r\x1b[2C"));
}

// ---- markdown rendering of message tokens ----

/// Run one turn from `outputs` with `ui` and return everything it wrote.
async fn render_outputs(ui: Ui, outputs: Vec<Output>) -> Vec<u8> {
    let (tx, rx) = mpsc::channel(10);
    for output in outputs {
        tx.send(output).await.expect("event");
    }
    drop(tx);
    // A terminal with no input: nothing in a turn reads it unless a question
    // arrives.
    let (reader, _no_input) = tokio::io::duplex(16);
    let mut term = Terminal::from_reader(BufReader::new(reader));
    let mut out = Vec::new();
    render(rx, ui, &mut term, Interrupt::new(), &mut out)
        .await
        .expect("render");
    out
}

fn text(s: &str) -> Output {
    Output::MessageToken(s.to_owned())
}

// Colors off: the message passes through verbatim, raw source and all, so a
// pipe or NO_COLOR keeps the model's markdown source readable.
#[tokio::test]
async fn test_message_passthrough_without_ansi() {
    let out = render_outputs(plain(), vec![text("# Title\n\n**bold**")]).await;
    let drawn = String::from_utf8(out).expect("utf8");
    assert!(
        drawn.contains("# Title\n\n**bold**"),
        "verbatim source expected, got {drawn:?}"
    );
}

// Colors on: the message renders as markdown. The heading marker and the
// emphasis markers are gone; the text and the bold styling remain. The tokens
// arrive faster than the repaint throttle, so exactly one draw happens, at the
// flush when the channel closes.
#[tokio::test]
async fn test_message_rendered_with_ansi() {
    let ui = plain().with_ansi(true);
    let out = render_outputs(ui, vec![text("# Title\n\nsome **bold** text")]).await;
    let drawn = String::from_utf8(out).expect("utf8");
    assert!(drawn.contains("Title"), "heading text: {drawn:?}");
    assert!(!drawn.contains('#'), "no raw heading marker: {drawn:?}");
    assert!(!drawn.contains("**"), "no raw emphasis markers: {drawn:?}");
    assert!(drawn.contains("\x1b[1m"), "bold styled: {drawn:?}");
}

// A fenced code block renders without its fence markers; the code itself stays.
#[tokio::test]
async fn test_message_fenced_code_renders() {
    let ui = plain().with_ansi(true);
    let out = render_outputs(ui, vec![text("before\n```rust\nfn main() {}\n```\nafter")]).await;
    let drawn = String::from_utf8(out).expect("utf8");
    assert!(!drawn.contains("```"), "no raw fence markers: {drawn:?}");
    assert!(drawn.contains("fn main()"), "code kept: {drawn:?}");
}

// A tool call after a message flushes the message first: the full rendered
// block is in the transcript before the tool line.
#[tokio::test]
async fn test_message_flushes_before_a_tool_line() {
    let ui = plain().with_ansi(true);
    let out = render_outputs(
        ui,
        vec![
            text("# Title\n\nbody"),
            Output::ToolCall {
                name: "bash".to_owned(),
                args: json!({"command": "cargo test"}).to_string(),
            },
        ],
    )
    .await;
    let drawn = String::from_utf8(out).expect("utf8");
    let message = drawn.find("Title").expect("rendered message");
    let tool = drawn.find("bash").expect("tool line");
    assert!(
        message < tool,
        "message flushed before the tool line: {drawn:?}"
    );
    assert!(!drawn.contains('#'), "no raw heading marker: {drawn:?}");
}

// The repaint clears the previous region before redrawing: the move-up
// parameter is the region's row count, never 0, and the clear erases every
// row below, so a shrinking re-render leaves no stale rows.
#[test]
fn test_message_view_repaint_moves_up_and_clears() {
    let mut view = MessageView::new();
    let mut out = Vec::new();
    view.draw(&mut out, "one\ntwo\n").expect("draw");
    let drawn = String::from_utf8(out.clone()).expect("utf8");
    assert_eq!(drawn, "one\ntwo\n");

    // The rendering ends with a newline: the cursor sits two rows below the
    // region's first row, so the repaint moves up by the row count.
    out.clear();
    view.draw(&mut out, "one\n").expect("redraw");
    let redraw = String::from_utf8(out.clone()).expect("utf8");
    assert_eq!(redraw, "\x1b[2A\r\x1b[Jone\n");

    // reset forgets the region: the final rendering stays in the transcript
    // and the next message draws a fresh region.
    view.reset();
    out.clear();
    view.draw(&mut out, "three\n").expect("draw after reset");
    assert_eq!(String::from_utf8(out).expect("utf8"), "three\n");
}

// ---- replay of a restored session ----

/// A replay prints the model side through the live renderer: the assistant
/// text renders as a turn renders it, tool calls and results as tool lines,
/// and the user message as a dim notice, because the live UI echoes user
/// input through the editor, not the renderer. A system message never
/// prints: the prompt is rebuilt from the current directory.
#[tokio::test]
async fn test_replay_renders_like_a_turn() -> anyhow::Result<()> {
    let mut system = ChatMessage::user_message("sys");
    system.role = ChatRole::System;
    let messages = [
        system,
        ChatMessage::user_message("fix it"),
        ChatMessage::assistant_response(
            "reading the file",
            None,
            [("call_1", "read_file", r#"{"path": "src/main.rs"}"#)],
        ),
        ChatMessage::tool_answer("call_1", "line one\nline two"),
    ];
    let (reader, _no_input) = tokio::io::duplex(16);
    let mut term = Terminal::from_reader(BufReader::new(reader));
    let mut out = Vec::new();
    replay(&messages, plain(), &mut term, &mut out).await?;
    let drawn = String::from_utf8(out).expect("utf8");
    assert!(drawn.contains("user · fix it"), "{drawn:?}");
    assert!(drawn.contains("reading the file"), "{drawn:?}");
    assert!(drawn.contains("● read_file src/main.rs"), "{drawn:?}");
    assert!(drawn.contains("└ result · 2 lines"), "{drawn:?}");
    assert!(!drawn.contains("└ ok · 2 lines"), "{drawn:?}");
    assert!(!drawn.contains("sys"), "{drawn:?}");
    Ok(())
}

/// The replay caps at the last [`TRANSCRIPT_MESSAGES`] and names the rest.
#[tokio::test]
async fn test_replay_caps_at_the_last_messages() -> anyhow::Result<()> {
    let messages: Vec<ChatMessage> = (0..TRANSCRIPT_MESSAGES + 5)
        .map(|i| ChatMessage::user_message(format!("m{i}")))
        .collect();
    let (reader, _no_input) = tokio::io::duplex(16);
    let mut term = Terminal::from_reader(BufReader::new(reader));
    let mut out = Vec::new();
    replay(&messages, plain(), &mut term, &mut out).await?;
    let drawn = String::from_utf8(out).expect("utf8");
    assert!(
        drawn.contains("… 5 earlier messages not shown"),
        "{drawn:?}"
    );
    assert!(drawn.contains("user · m24"), "{drawn:?}");
    assert!(!drawn.contains("user · m4"), "{drawn:?}");
    Ok(())
}

/// The user line is one line, clipped like the listing's labels.
#[tokio::test]
async fn test_replay_clips_the_user_line() -> anyhow::Result<()> {
    let long = "a".repeat(TRANSCRIPT_CHARS * 2);
    let messages = [ChatMessage::user_message(format!("{long}\nsecond line"))];
    let (reader, _no_input) = tokio::io::duplex(16);
    let mut term = Terminal::from_reader(BufReader::new(reader));
    let mut out = Vec::new();
    replay(&messages, plain(), &mut term, &mut out).await?;
    assert_eq!(
        String::from_utf8(out).expect("utf8"),
        format!("user · {}…\n", "a".repeat(TRANSCRIPT_CHARS))
    );
    Ok(())
}

/// Reasoning is gated on the flag in a replay, as in a live turn.
#[tokio::test]
async fn test_replay_gates_reasoning() -> anyhow::Result<()> {
    let mut assistant = ChatMessage::assistant_response("the answer", None, []);
    assistant.reasoning_content = Some("the thinking".to_owned());
    let messages = [assistant];
    let (reader, _no_input) = tokio::io::duplex(16);
    let mut term = Terminal::from_reader(BufReader::new(reader));

    let mut out = Vec::new();
    replay(&messages, plain(), &mut term, &mut out).await?;
    let drawn = String::from_utf8(out).expect("utf8");
    assert!(drawn.contains("the answer"), "{drawn:?}");
    assert!(!drawn.contains("the thinking"), "{drawn:?}");

    let mut out = Vec::new();
    replay(
        &messages,
        Ui::new(true, false, ToolPolicy::Full).with_ansi(false),
        &mut term,
        &mut out,
    )
    .await?;
    let drawn = String::from_utf8(out).expect("utf8");
    assert!(drawn.contains("the thinking"), "{drawn:?}");
    assert!(drawn.contains("the answer"), "{drawn:?}");
    Ok(())
}

/// Nothing restored prints nothing: a fresh session has no history to replay.
#[tokio::test]
async fn test_replay_of_nothing_prints_nothing() -> anyhow::Result<()> {
    let messages: [ChatMessage; 0] = [];
    let (reader, _no_input) = tokio::io::duplex(16);
    let mut term = Terminal::from_reader(BufReader::new(reader));
    let mut out = Vec::new();
    replay(&messages, plain(), &mut term, &mut out).await?;
    assert!(out.is_empty());
    Ok(())
}
