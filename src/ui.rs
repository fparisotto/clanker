//! Terminal renderer for agent events: streamed text, tool lines, compaction
//! reports, token summaries and the chat prompt. Colors are off when stdout
//! is not a terminal or `NO_COLOR` is set.

use std::io::{self, IsTerminal, Write};

use serde_json::Value;
use tokio::sync::mpsc::Receiver;
use tracing::debug;

use crate::agent::{CompactionReport, LastCall, Output, TokenLedger, TokenReason, TokenRow};

const RESET: &str = "\x1b[0m";
const CLEAR_LINE: &str = "\r\x1b[2K";
const BOLD: &str = "1";
const DIM: &str = "2";
const DIM_ITALIC: &str = "2;3";
const RED: &str = "31";
const GREEN: &str = "32";
const YELLOW: &str = "33";
const CYAN: &str = "36";
const BOLD_MAGENTA: &str = "1;35";

const MAX_TITLE_CHARS: usize = 100;

/// Render settings shared by every line the UI produces.
#[derive(Debug, Clone, Copy)]
pub struct Ui {
    ansi: bool,
    show_reasoning: bool,
    show_summary: bool,
    read_only: bool,
}

impl Ui {
    /// Colors are on when stdout is a terminal and `NO_COLOR` is unset.
    pub fn new(show_reasoning: bool, show_summary: bool, read_only: bool) -> Self {
        let ansi = io::stdout().is_terminal()
            && std::env::var_os("NO_COLOR").is_none_or(|value| value.is_empty());
        Self {
            ansi,
            show_reasoning,
            show_summary,
            read_only,
        }
    }

    fn paint(&self, style: &str, text: &str) -> String {
        paint(self.ansi, style, text)
    }

    /// The chat prompt line: context usage badge, read-only badge, cursor.
    pub fn prompt(&self, tokens: usize, window: usize) -> String {
        let percent = (tokens * 100).checked_div(window).unwrap_or(0);
        let usage = format!(
            "[{:.1}k/{:.1}k {percent}%]",
            tokens as f64 / 1000.0,
            window as f64 / 1000.0
        );
        let color = match percent {
            0..50 => GREEN,
            50..80 => YELLOW,
            _ => RED,
        };
        let badge = if self.read_only {
            format!("{} ", self.paint(DIM, "read-only"))
        } else {
            String::new()
        };
        format!(
            "{} {}{} ",
            self.paint(color, &usage),
            badge,
            self.paint(BOLD_MAGENTA, "❯")
        )
    }

    /// One line describing a compaction report.
    pub fn compaction(&self, report: &CompactionReport) -> String {
        let usage = report
            .usage
            .as_ref()
            .map(|usage| {
                format!(
                    " · summarizer in {} out {}",
                    fmt_tokens(usage.prompt_tokens),
                    fmt_tokens(usage.completion_tokens)
                )
            })
            .unwrap_or_default();
        self.paint(
            YELLOW,
            &format!(
                "◆ compacted {} messages · ~{:.1}k → ~{:.1}k tokens{usage}",
                report.summarized_messages,
                report.tokens_before as f64 / 1000.0,
                report.tokens_after as f64 / 1000.0
            ),
        )
    }

    /// One model call, with the numbers the server reported for it.
    pub fn token_call(&self, call: &LastCall) -> String {
        let (marker, label) = match call.reason {
            TokenReason::Agent => (paint(self.ansi, CYAN, "●"), "agent"),
            TokenReason::Compaction => (paint(self.ansi, YELLOW, "◆"), "compact"),
        };
        format!("{marker} {label} · {}", self.call_parts(call).join(" · "))
    }

    /// Session totals and the last call. `AgentState` owns the numbers, this
    /// only formats them.
    pub fn token_report(&self, ledger: &TokenLedger, last: Option<&LastCall>) -> String {
        let totals = ledger.totals();
        let mut lines = vec![format!(
            "{} session · in {} · out {} · total {}",
            paint(self.ansi, DIM, "◆"),
            fmt_tokens(totals.prompt_tokens),
            fmt_tokens(totals.completion_tokens),
            fmt_tokens(totals.total_tokens),
        )];
        for (reason, label) in [
            (TokenReason::Agent, "agent"),
            (TokenReason::Compaction, "compaction"),
        ] {
            let row = ledger.row(reason);
            if row.calls == 0 {
                continue;
            }
            lines.push(format!("  {:<11}{}", label, row_parts(row).join(" · ")));
        }
        if let Some(call) = last {
            lines.push(format!(
                "{} last · {}",
                paint(self.ansi, DIM, "◆"),
                self.call_parts(call).join(" · ")
            ));
        }
        lines.join("\n")
    }

    fn call_parts(&self, call: &LastCall) -> Vec<String> {
        let usage = &call.usage;
        let mut parts = vec![
            in_part(usage.prompt_tokens, usage.cached_tokens()),
            out_part(usage.completion_tokens, usage.reasoning_tokens()),
        ];
        match &call.timings {
            Some(timings) => {
                if let Some(rate) = timings.prompt_per_second {
                    parts.push(format!("prefill {} tok/s", fmt_tokens(rate as u64)));
                }
                if let Some(rate) = timings.predicted_per_second {
                    parts.push(format!("decode {:.1} tok/s", rate));
                }
                if let (Some(draft), Some(accepted)) = (timings.draft_n, timings.draft_n_accepted) {
                    parts.push(format!("draft {accepted}/{draft}"));
                }
                if let Some(reason) = &call.finish_reason {
                    parts.push(reason.clone());
                }
                parts.push(format!(
                    "{:.1}s",
                    (timings.prompt_ms + timings.predicted_ms) / 1000.0
                ));
            }
            None => {
                if let Some(reason) = &call.finish_reason {
                    parts.push(reason.clone());
                }
            }
        }
        parts
    }

    /// True when token summaries are printed.
    pub fn show_summary(&self) -> bool {
        self.show_summary
    }

    /// Dim informational line.
    pub fn notice(&self, text: &str) -> String {
        self.paint(DIM, text)
    }

    /// Red error line carrying the full chain of the error.
    pub fn error(&self, err: &anyhow::Error) -> String {
        self.paint(RED, &format!("✗ {err:#}"))
    }

    fn tool_call(&self, name: &str, args: &str) -> String {
        format!(
            "{} {} {}",
            self.paint(CYAN, "●"),
            self.paint(BOLD, name),
            self.paint(DIM, &tool_title(args))
        )
    }

    fn tool_result(&self, success: bool, output: &str) -> String {
        let lines = output.lines().count();
        let text = if success {
            self.paint(GREEN, &format!("ok · {lines} lines"))
        } else {
            let first = output.lines().find(|line| !line.trim().is_empty());
            self.paint(RED, &clip(first.unwrap_or("error"), MAX_TITLE_CHARS))
        };
        format!("  {} {text}", self.paint(DIM, "└"))
    }
}

fn tool_title(args: &str) -> String {
    let args: Value = serde_json::from_str(args).unwrap_or(Value::Null);
    let title = ["path", "command", "regex"]
        .iter()
        .find_map(|key| args.get(key).and_then(Value::as_str))
        .and_then(|value| value.lines().next())
        .unwrap_or_default();
    clip(title, MAX_TITLE_CHARS)
}

fn clip(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}…", &text[..idx]),
        None => text.to_owned(),
    }
}

fn paint(ansi: bool, style: &str, text: &str) -> String {
    if ansi {
        format!("\x1b[{style}m{text}{RESET}")
    } else {
        text.to_owned()
    }
}

/// Token counts read as thousands above 1000, like the prompt badge.
fn fmt_tokens(tokens: u64) -> String {
    if tokens < 1000 {
        tokens.to_string()
    } else {
        format!("{:.1}k", tokens as f64 / 1000.0)
    }
}

fn in_part(prompt_tokens: u64, cached_tokens: Option<u64>) -> String {
    match cached_tokens {
        Some(cached_tokens) => {
            let percent = cached_tokens
                .checked_mul(100)
                .and_then(|tokens| tokens.checked_div(prompt_tokens))
                .unwrap_or(0);
            format!(
                "in {} (cache {} {percent}%)",
                fmt_tokens(prompt_tokens),
                fmt_tokens(cached_tokens)
            )
        }
        None => format!("in {}", fmt_tokens(prompt_tokens)),
    }
}

fn out_part(completion_tokens: u64, reasoning_tokens: Option<u64>) -> String {
    match reasoning_tokens {
        Some(reasoning_tokens) => format!(
            "out {} (reason {} · text {})",
            fmt_tokens(completion_tokens),
            fmt_tokens(reasoning_tokens),
            fmt_tokens(completion_tokens.saturating_sub(reasoning_tokens))
        ),
        None => format!("out {} (reason n/a)", fmt_tokens(completion_tokens)),
    }
}

fn row_parts(row: TokenRow) -> Vec<String> {
    let calls = match row.calls {
        1 => "1 call".to_string(),
        calls => format!("{calls} calls"),
    };
    vec![
        calls,
        in_part(row.prompt_tokens, Some(row.cached_tokens)),
        out_part(row.completion_tokens, row.reasoning_tokens),
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Block {
    None,
    Message,
    Reasoning,
    Tool,
}

struct Renderer {
    ui: Ui,
    out: io::Stdout,
    block: Block,
    at_line_start: bool,
    wait: Option<&'static str>,
    last: Option<LastCall>,
}

impl Renderer {
    fn write(&mut self, text: &str) -> io::Result<()> {
        if let Some(last) = text.chars().last() {
            self.at_line_start = last == '\n';
        }
        self.out.write_all(text.as_bytes())
    }

    fn set_wait(&mut self, label: &'static str) -> io::Result<()> {
        if !self.ui.ansi || self.wait == Some(label) {
            return Ok(());
        }
        self.wait = Some(label);
        let line = format!("{CLEAR_LINE}{}", self.ui.paint(DIM, &format!("⋯ {label}")));
        self.out.write_all(line.as_bytes())
    }

    fn clear_wait(&mut self) -> io::Result<()> {
        if self.wait.take().is_some() {
            self.out.write_all(CLEAR_LINE.as_bytes())?;
        }
        Ok(())
    }

    fn begin(&mut self, block: Block) -> io::Result<()> {
        self.clear_wait()?;
        if self.block == block {
            return Ok(());
        }
        if !self.at_line_start {
            self.write("\n")?;
        }
        if self.block != Block::None {
            self.write("\n")?;
        }
        self.block = block;
        Ok(())
    }

    fn handle(&mut self, output: Output) -> anyhow::Result<()> {
        match output {
            Output::MessageToken(text) => {
                self.begin(Block::Message)?;
                self.write(&text)?;
            }
            Output::ReasoningToken(text) if self.ui.show_reasoning => {
                self.begin(Block::Reasoning)?;
                let text = self.ui.paint(DIM_ITALIC, &text);
                self.write(&text)?;
            }
            Output::ReasoningToken(_) => self.set_wait("thinking")?,
            Output::ToolCall { name, args } => {
                self.begin(Block::Tool)?;
                let line = self.ui.tool_call(&name, &args);
                self.write(&format!("{line}\n"))?;
                self.set_wait("running")?;
            }
            Output::ToolResult {
                success, output, ..
            } => {
                self.begin(Block::Tool)?;
                let line = self.ui.tool_result(success, &output);
                self.write(&format!("{line}\n"))?;
                self.set_wait("waiting for model")?;
            }
            Output::Compaction(report) => {
                self.begin(Block::Tool)?;
                let line = self.ui.compaction(&report);
                self.write(&format!("{line}\n"))?;
                self.set_wait("waiting for model")?;
            }
            Output::Summary(call) => {
                self.last = Some(call.clone());
                debug!("model call: {}", serde_json::to_string(&call)?);
                if self.ui.show_summary {
                    let wait = self.wait;
                    self.begin(Block::Tool)?;
                    let line = self.ui.token_call(&call);
                    self.write(&format!("{line}\n"))?;
                    if let Some(label) = wait {
                        self.set_wait(label)?;
                    }
                }
            }
        }
        self.out.flush()?;
        Ok(())
    }
}

/// Print agent events until the sender closes. Returns the last model call
/// seen, `None` when the stream carried none.
pub async fn render(mut rx: Receiver<Output>, ui: Ui) -> anyhow::Result<Option<LastCall>> {
    let mut renderer = Renderer {
        ui,
        out: io::stdout(),
        block: Block::None,
        at_line_start: true,
        wait: None,
        last: None,
    };
    renderer.set_wait("waiting for model")?;
    renderer.out.flush()?;
    let mut footer = None;
    while let Some(output) = rx.recv().await {
        if let Output::Summary(call) = &output
            && let Some(timings) = &call.timings
        {
            footer = Some(match timings.predicted_per_second {
                Some(rate) => format!("⎯ {} tokens · {rate:.1} tok/s", timings.predicted_n),
                None => format!("⎯ {} tokens", timings.predicted_n),
            });
        }
        renderer.handle(output)?;
    }
    renderer.clear_wait()?;
    if !renderer.at_line_start {
        renderer.write("\n")?;
    }
    if let Some(footer) = footer {
        let footer = ui.paint(DIM, &footer);
        renderer.write(&format!("\n{footer}\n"))?;
    }
    renderer.out.flush()?;
    Ok(renderer.last)
}

#[cfg(test)]
mod test {
    use std::collections::BTreeMap;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use super::*;
    use crate::llamacpp_client::{Timings, Usage};

    fn plain() -> Ui {
        Ui {
            ansi: false,
            show_reasoning: false,
            show_summary: false,
            read_only: false,
        }
    }

    #[test]
    fn test_prompt() {
        let ui = plain();
        assert_eq!(ui.prompt(12_345, 65_536), "[12.3k/65.5k 18%] ❯ ");
        assert_eq!(ui.prompt(10, 0), "[0.0k/0.0k 0%] ❯ ");
        let ui = Ui { ansi: true, ..ui };
        assert!(
            ui.prompt(60_000, 65_536)
                .starts_with("\x1b[31m[60.0k/65.5k 91%]")
        );
        assert!(ui.prompt(40_000, 65_536).starts_with("\x1b[33m"));
    }

    #[test]
    fn test_prompt_read_only_badge() {
        let ui = Ui {
            read_only: true,
            ..plain()
        };
        assert_eq!(ui.prompt(10, 0), "[0.0k/0.0k 0%] read-only ❯ ");
    }

    #[test]
    fn test_tool_lines() {
        let ui = plain();
        let args = json!({"command": "cargo test\necho done"}).to_string();
        assert_eq!(ui.tool_call("shell", &args), "● shell cargo test");
        assert_eq!(ui.tool_call("other", "not json"), "● other ");
        assert_eq!(ui.tool_result(true, "a\nb\n"), "  └ ok · 2 lines");
        assert_eq!(
            ui.tool_result(false, "\n--- FAILED (Status: exit status: 3) ---\n"),
            "  └ --- FAILED (Status: exit status: 3) ---"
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
    fn test_notice_and_error() {
        let ui = plain();
        assert_eq!(ui.notice("Nothing to compact"), "Nothing to compact");
        // The error line carries the full chain: contexts joined with ': '.
        let err = anyhow::anyhow!("connection refused").context("Fail to call chat api");
        assert_eq!(
            ui.error(&err),
            "✗ Fail to call chat api: connection refused"
        );

        let ui = Ui { ansi: true, ..ui };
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
}
