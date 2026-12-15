//! Terminal renderer for agent events: streamed text, tool lines, compaction
//! reports, token summaries and the chat prompt. Colors are off when stdout
//! is not a terminal or `NO_COLOR` is set. A turn ends when the event channel
//! closes, or when the user presses Ctrl-C.

use std::io::{self, IsTerminal, Write};

use serde_json::Value;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, BufReader};
use tokio::sync::mpsc::Receiver;
use tokio::sync::oneshot;
use tracing::debug;

use crate::agent::{
    CompactionReport, Interrupt, LastCall, Output, TokenLedger, TokenReason, TokenRow,
};
use crate::tools::{ApprovalMode, Decision, TOOL_BASH, clip_chars};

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
    approval: ApprovalMode,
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
            approval: ApprovalMode::Ask,
        }
    }

    /// Override the color decision from `new`. Tests pin `ansi` with it, so
    /// formatting assertions do not depend on whether stdout is a terminal.
    #[must_use]
    pub fn with_ansi(mut self, ansi: bool) -> Self {
        self.ansi = ansi;
        self
    }

    /// Override the approval mode, which decides the badge in the chat prompt.
    #[must_use]
    pub fn with_approval(mut self, approval: ApprovalMode) -> Self {
        self.approval = approval;
        self
    }

    fn paint(&self, style: &str, text: &str) -> String {
        paint(self.ansi, style, text)
    }

    /// The chat prompt line: context usage badge, read-only badge, yolo badge,
    /// cursor.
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
        let mut badge = String::new();
        if self.read_only {
            badge.push_str(&format!("{} ", self.paint(DIM, "read-only")));
        }
        if self.approval == ApprovalMode::Yolo {
            badge.push_str(&format!("{} ", self.paint(DIM, "yolo")));
        }
        format!(
            "{} {}{} ",
            self.paint(color, &usage),
            badge,
            self.paint(BOLD_MAGENTA, "❯")
        )
    }

    /// One line announcing a compaction call about to run: the context it
    /// will summarize, in the shape of the prompt badge.
    pub fn compaction_start(&self, tokens: usize, window: usize) -> String {
        let percent = (tokens * 100).checked_div(window).unwrap_or(0);
        self.paint(
            YELLOW,
            &format!(
                "◆ compacting · ~{:.1}k/{:.1}k {percent}% · summarizing…",
                tokens as f64 / 1000.0,
                window as f64 / 1000.0,
            ),
        )
    }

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

    pub fn show_summary(&self) -> bool {
        self.show_summary
    }

    /// One line naming the skills the scan loaded and the warnings it
    /// recorded.
    pub fn skills_summary(&self, loaded: usize, warnings: usize) -> String {
        self.paint(
            DIM,
            &format!("◆ skills: {loaded} loaded · {warnings} warnings"),
        )
    }

    /// The line that tells the user project-scoped skills come from
    /// directories they did not write: visibility is the only mitigation for
    /// untrusted skill instructions.
    pub fn skills_untrusted(&self, count: usize) -> String {
        let skills = if count == 1 { "skill" } else { "skills" };
        self.paint(
            DIM,
            &format!("◆ {count} project {skills} from untrusted directories; review with /skills"),
        )
    }

    /// One line for an expanded `/skill:name args`: the transcript keeps the
    /// full instructions in the history, this names what was injected.
    pub fn skill_invocation(&self, name: &str, args_len: usize) -> String {
        self.paint(
            DIM,
            &format!("◆ skill {name} · {args_len} chars of instructions"),
        )
    }

    /// Dim informational line.
    pub fn notice(&self, text: &str) -> String {
        self.paint(DIM, text)
    }

    /// Red error line carrying the full chain of the error.
    pub fn error(&self, err: &anyhow::Error) -> String {
        self.paint(RED, &format!("✗ {err:#}"))
    }

    /// The approval question of one command. The bash tool is the only tool with
    /// a question. A multi-line command shows its first line, clipped the way the
    /// tool lines clip: the full arguments stay in the transcript line above it.
    /// `reason` is set when the session fetched web content: the question
    /// carries the provenance, and the choices drop the session-wide allow.
    pub fn approval_request(&self, command: &str, reason: Option<&str>) -> String {
        let title = clip(command.lines().next().unwrap_or_default(), MAX_TITLE_CHARS);
        let mut question = self.paint(YELLOW, &format!("◆ {TOOL_BASH} · {title}"));
        if let Some(reason) = reason {
            question.push_str(&format!("\n{}", self.paint(YELLOW, &format!("  {reason}"))));
        }
        question
    }

    /// The keys that answer an approval question. A tainted question offers no
    /// session-wide allow: a session-wide allow of one command is not a
    /// statement about untrusted content.
    pub fn approval_choices(&self, tainted: bool) -> String {
        let choices = if tainted {
            "  allow once [a] · block [b]"
        } else {
            "  allow once [a] · block [b] · allow all this session [s]"
        };
        self.paint(DIM, choices)
    }

    /// The answer, in the shape of a tool result line.
    pub fn approval_decision(&self, decision: Decision) -> String {
        let (style, text) = match decision {
            Decision::Allow => (GREEN, "  └ allowed"),
            Decision::AllowSession => (GREEN, "  └ allowed, every command this session"),
            Decision::Block => (RED, "  └ blocked"),
        };
        self.paint(style, text)
    }

    /// The line that closes a turn the user cut off with Ctrl-C.
    pub fn interrupted(&self) -> String {
        self.paint(YELLOW, "◆ interrupted by the user · Ctrl-C")
    }

    /// One tool call line: marker, tool name, one-line title of the arguments.
    pub fn tool_call(&self, name: &str, args: &str) -> String {
        format!(
            "{} {} {}",
            self.paint(CYAN, "●"),
            self.paint(BOLD, name),
            self.paint(DIM, &tool_title(args))
        )
    }

    /// One tool result line: `ok · N lines`, or the first line of the failure.
    pub fn tool_result(&self, success: bool, output: &str) -> String {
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

/// One line of tool arguments, cut at `max_chars` with an ellipsis.
pub fn clip(text: &str, max_chars: usize) -> String {
    let head = clip_chars(text, max_chars);
    if head.len() == text.len() {
        text.to_owned()
    } else {
        format!("{head}…")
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

struct Renderer<'a> {
    ui: Ui,
    out: io::Stdout,
    term: &'a mut Terminal,
    interrupt: Interrupt,
    block: Block,
    at_line_start: bool,
    wait: Option<&'static str>,
    last: Option<LastCall>,
    /// Set when Ctrl-C answered an approval question: the turn is over.
    interrupted: bool,
}

impl Renderer<'_> {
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

    async fn handle(&mut self, output: Output) -> anyhow::Result<()> {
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
            Output::Approval {
                command,
                reason,
                reply,
            } => self.answer(&command, reason.as_deref(), reply).await?,
            Output::ToolResult {
                success, output, ..
            } => {
                self.begin(Block::Tool)?;
                let line = self.ui.tool_result(success, &output);
                self.write(&format!("{line}\n"))?;
                self.set_wait("waiting for model")?;
            }
            Output::CompactionStart {
                context_tokens,
                context_window,
            } => {
                self.begin(Block::Tool)?;
                let line = self.ui.compaction_start(context_tokens, context_window);
                self.write(&format!("{line}\n"))?;
                self.set_wait("compacting")?;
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

    /// Ask the user about one command and send the answer back. This renderer is
    /// the only writer of stdout and the only reader of the terminal while a turn
    /// runs, so the question cannot interleave with the transcript.
    ///
    /// Ctrl-C answers a question that is still waiting: the command does not run,
    /// and the turn ends with the interrupt.
    async fn answer(
        &mut self,
        command: &str,
        reason: Option<&str>,
        reply: oneshot::Sender<Decision>,
    ) -> anyhow::Result<()> {
        self.clear_wait()?;
        if self.block == Block::None && !self.at_line_start {
            self.write("\n")?;
        }
        self.block = Block::Tool;
        let question = format!(
            "{}\n{}\n",
            self.ui.approval_request(command, reason),
            self.ui.approval_choices(reason.is_some())
        );
        self.write(&question)?;
        self.out.flush()?;

        let decision = tokio::select! {
            line = self.term.read_line() => match line? {
                Some(line) => Decision::from_input(&line),
                // End of input: nobody answered, the command does not run.
                None => Decision::Block,
            },
            _ = self.interrupt.wait() => {
                self.interrupted = true;
                Decision::Block
            }
        };
        self.write(&format!("{}\n", self.ui.approval_decision(decision)))?;
        self.out.flush()?;
        if self.interrupted {
            let _ = reply.send(decision);
            return Ok(());
        }
        self.set_wait("waiting for model")?;
        let _ = reply.send(decision);
        Ok(())
    }
}

/// The terminal input, shared by the chat loop and the renderer so exactly one
/// reader owns `stdin`: `chat` reads it while no turn runs, the renderer reads it
/// while the agent waits for an answer.
pub struct Terminal {
    lines: Box<dyn AsyncBufRead + Unpin>,
}

impl Terminal {
    pub fn new() -> Self {
        Self {
            lines: Box::new(BufReader::new(tokio::io::stdin())),
        }
    }

    /// A terminal that reads `reader` instead of the keyboard: a test answers the
    /// approval questions.
    #[doc(hidden)]
    pub fn from_reader(reader: impl AsyncBufRead + Unpin + 'static) -> Self {
        Self {
            lines: Box::new(reader),
        }
    }

    /// One input line, `None` at end of input.
    pub async fn read_line(&mut self) -> io::Result<Option<String>> {
        let mut line = String::new();
        if self.lines.read_line(&mut line).await? == 0 {
            return Ok(None);
        }
        Ok(Some(line))
    }
}

impl Default for Terminal {
    fn default() -> Self {
        Self::new()
    }
}

/// How a turn ended.
pub enum TurnEnd {
    /// The agent finished its last call and closed the event channel.
    Finished { last: Option<LastCall> },
    /// The user pressed Ctrl-C. The renderer stopped, the agent task is cut off.
    Interrupted { last: Option<LastCall> },
}

impl TurnEnd {
    pub fn is_interrupted(&self) -> bool {
        matches!(self, Self::Interrupted { .. })
    }

    /// The last model call the stream reported, `None` when it carried none.
    pub fn last(&self) -> Option<&LastCall> {
        match self {
            Self::Finished { last } | Self::Interrupted { last } => last.as_ref(),
        }
    }
}

/// Print agent events until the sender closes, or until `interrupt` fires. The
/// interrupt is the user's Ctrl-C: the renderer stops where it is, prints its
/// line, and returns, which drops `rx`: every event send of the agent task then
/// fails, so the task ends with the turn.
///
/// An `Output::Approval` event is a question for the user: it is printed, the
/// answer is read from `term`, the decision goes back to the agent.
pub async fn render(
    mut rx: Receiver<Output>,
    ui: Ui,
    term: &mut Terminal,
    mut interrupt: Interrupt,
) -> anyhow::Result<TurnEnd> {
    let mut renderer = Renderer {
        ui,
        out: io::stdout(),
        term,
        interrupt: interrupt.clone(),
        block: Block::None,
        at_line_start: true,
        wait: None,
        last: None,
        interrupted: false,
    };
    renderer.set_wait("waiting for model")?;
    renderer.out.flush()?;
    let mut footer = None;
    let mut interrupted = false;
    loop {
        let output = tokio::select! {
            output = rx.recv() => output,
            _ = interrupt.wait() => {
                interrupted = true;
                break;
            }
        };
        let Some(output) = output else { break };
        if let Output::Summary(call) = &output
            && let Some(timings) = &call.timings
        {
            footer = Some(match timings.predicted_per_second {
                Some(rate) => format!("⎯ {} tokens · {rate:.1} tok/s", timings.predicted_n),
                None => format!("⎯ {} tokens", timings.predicted_n),
            });
        }
        renderer.handle(output).await?;
        // The loop above blocks on `handle` while an approval question waits, so
        // a Ctrl-C that answered it surfaces here.
        if renderer.interrupted {
            interrupted = true;
            break;
        }
    }
    renderer.clear_wait()?;
    if !renderer.at_line_start {
        renderer.write("\n")?;
    }
    let last = renderer.last.take();
    if interrupted {
        let line = ui.interrupted();
        renderer.write(&format!("{line}\n"))?;
        renderer.out.flush()?;
        return Ok(TurnEnd::Interrupted { last });
    }
    if let Some(footer) = footer {
        let footer = ui.paint(DIM, &footer);
        renderer.write(&format!("\n{footer}\n"))?;
    }
    renderer.out.flush()?;
    Ok(TurnEnd::Finished { last })
}
