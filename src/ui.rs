//! Terminal renderer for agent events: streamed text, tool lines, compaction
//! reports, token summaries and the chat prompt. Colors are off when stdout
//! is not a terminal or `NO_COLOR` is set. A turn ends when the event channel
//! closes, or when the user presses Ctrl-C.

use std::collections::HashMap;
use std::io::{self, IsTerminal, Write};
use std::time::{Duration, Instant};

use crate::agent::{
    CompactionReport, Interrupt, LastCall, Output, TokenLedger, TokenReason, TokenRow,
};
use crate::editor::{Event, LineEditor};
use crate::llamacpp_client::{ChatMessage, ChatRole};
use crate::text::{clip_chars, error_line, escape_terminal, terminal_ansi};
use crate::tools::{ApprovalMode, Decision, TOOL_BASH, ToolPolicy};

use serde_json::Value;
use termimad::MadSkin;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, BufReader};
use tokio::sync::mpsc::{self, Receiver};
use tokio::sync::oneshot;
use tracing::debug;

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

/// How many of the restored messages a replay prints, counted from the end:
/// enough to see where a resumed session left off.
pub const TRANSCRIPT_MESSAGES: usize = 20;

/// One replayed user line clips its content to this many characters.
pub const TRANSCRIPT_CHARS: usize = 80;

/// Minimum interval between two repaints of a streaming message: tokens
/// arrive far faster than a human reads, and every repaint re-renders the
/// whole message.
const MESSAGE_THROTTLE: Duration = Duration::from_millis(100);

/// The indent of the input lines below the prompt.
const INDENT: &str = "  ";

/// Render settings shared by every line the UI produces.
#[derive(Debug, Clone, Copy)]
pub struct Ui {
    ansi: bool,
    show_reasoning: bool,
    show_summary: bool,
    profile: ToolPolicy,
    approval: ApprovalMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Block {
    None,
    Message,
    Reasoning,
    Tool,
}

struct Renderer<'a, W: Write> {
    ui: Ui,
    out: &'a mut W,
    term: &'a mut Terminal,
    interrupt: Interrupt,
    block: Block,
    at_line_start: bool,
    wait: Option<&'static str>,
    last: Option<LastCall>,

    /// Set when Ctrl-C answered an approval question: the turn is over.
    interrupted: bool,

    /// Markdown rendering of message tokens, `None` when colors are off: the
    /// verbatim passthrough then applies, so pipes and `NO_COLOR` keep the
    /// raw source.
    skin: Option<MadSkin>,

    /// The message tokens buffered since the last flush, rendered as markdown
    /// on every repaint. Empty when the skin is `None`: nothing is buffered
    /// on the passthrough path.
    message: String,
    view: MessageView,
    last_draw: Instant,
}

/// The terminal input, shared by the chat loop and the renderer so exactly one
/// reader owns `stdin`: `chat` reads it while no turn runs, the renderer reads it
/// while the agent waits for an answer.
pub struct Terminal {
    lines: Box<dyn AsyncBufRead + Unpin>,

    /// Whether this terminal is the process's stdin terminal: raw mode is only
    /// ever turned on for a real terminal, never for the reader a test injects.
    tty: bool,
}

/// Raw mode for the duration of one interactive read: keys arrive as bytes, the
/// terminal stops echoing, and `ISIG` turns off, so Ctrl-C is the byte `\x03`
/// instead of a signal. Restored on every exit path, including panic. A
/// terminal that is not a real tty gets a no-op guard.
pub struct RawGuard {
    active: bool,
}

/// Bracketed paste mode (`DECSET 2004`) for the duration of one interactive
/// read: the terminal wraps a paste in `\x1b[200~ ... \x1b[201~`, so pasted
/// newlines insert into the buffer instead of submitting. A write that fails is
/// ignored: the worst case is the pre-bracketed-paste behaviour.
pub struct PasteGuard {
    active: bool,
}

/// The repaintable region of the chat prompt: the badge line and the input
/// below it. Every draw clears the region it drew last and repaints, so the
/// input can grow, wrap, and shrink without leaving stale characters.
pub struct PromptView {
    rows: usize,

    /// Region row the caret was placed on by the last draw.
    cursor_row: usize,
}

/// The repaintable region of one message block: the rendered markdown. Every
/// draw clears the rows of the previous rendering and repaints, so a message
/// that grows, re-wraps, or renders differently mid-stream (a fence closing)
/// leaves no stale rows.
pub struct MessageView {
    /// Rows the previous rendering occupied, 0 before the first draw or after
    /// [`MessageView::reset`].
    rows: usize,
}

/// How a turn ended.
pub enum TurnEnd {
    /// The agent finished its last call and closed the event channel.
    Finished { last: Option<LastCall> },

    /// The user pressed Ctrl-C. The renderer stopped, the agent task is cut off.
    Interrupted { last: Option<LastCall> },
}

impl Ui {
    /// Colors are on when stdout is a terminal and `NO_COLOR` is unset.
    pub fn new(show_reasoning: bool, show_summary: bool, profile: ToolPolicy) -> Self {
        let ansi = terminal_ansi();
        Self {
            ansi,
            show_reasoning,
            show_summary,
            profile,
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

    /// The chat prompt line: context usage badge, profile badge, yolo badge.
    /// The cursor marker lives on the input line below, see [`Ui::input_marker`].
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
        if self.profile != ToolPolicy::Full {
            badge.push_str(&format!(" {}", self.paint(DIM, self.profile.label())));
        }
        if self.approval == ApprovalMode::Yolo {
            badge.push_str(&format!(" {}", self.paint(DIM, "yolo")));
        }
        format!("{}{}", self.paint(color, &usage), badge)
    }

    /// The marker at the head of the input line, right before the text: the
    /// cursor character. Its width should match [`INDENT`] so wrapped
    /// continuation lines align under the first.
    pub fn input_marker(&self) -> String {
        format!("{} ", self.paint(BOLD_MAGENTA, "❯"))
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

    /// The line reporting one finished compaction.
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

    /// Whether the token summary prints at the end of a turn.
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

    /// One line naming the MCP servers that connected, the tools they offer
    /// and the warnings of the servers that failed.
    pub fn mcp_summary(&self, servers: usize, tools: usize, warnings: usize) -> String {
        self.paint(
            DIM,
            &format!("◆ mcp: {servers} servers, {tools} tools · {warnings} warnings"),
        )
    }

    /// One line for an expanded `/skill:name args`: the transcript keeps the
    /// full instructions in the history, this names what was injected.
    pub fn skill_invocation(&self, name: &str, args_len: usize) -> String {
        let name = escape_terminal(name);
        self.paint(
            DIM,
            &format!("◆ skill {name} · {args_len} chars of instructions"),
        )
    }

    /// Dim informational line.
    pub fn notice(&self, text: &str) -> String {
        self.paint(DIM, &escape_terminal(text))
    }

    /// Red error line carrying the full chain of the error.
    pub fn error(&self, err: &anyhow::Error) -> String {
        error_line(err, self.ansi)
    }

    /// The approval question of one command: the full command, every line and
    /// character unclipped — the approval decides on all of it. `reason` is
    /// set when the session fetched web content: the question carries the
    /// provenance, and the choices drop the session-wide allow and offer the
    /// untaint instead.
    pub fn approval_request(&self, command: &str, reason: Option<&str>) -> String {
        let command = escape_terminal(command);
        let mut question = self.paint(YELLOW, &format!("◆ {TOOL_BASH} · {command}"));
        if let Some(reason) = reason {
            let reason = escape_terminal(reason);
            question.push_str(&format!("\n{}", self.paint(YELLOW, &format!("  {reason}"))));
        }
        question
    }

    /// The keys that answer an approval question. A tainted question offers no
    /// session-wide allow: a session-wide allow of one command is not a
    /// statement about untrusted content. It offers the untaint instead: the
    /// user vouches for the session and the flag goes down.
    pub fn approval_choices(&self, tainted: bool) -> String {
        let choices = if tainted {
            "  allow once [a] · allow and untaint [t] · block [b]"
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
            Decision::AllowUntaint => (GREEN, "  └ allowed, web taint cleared"),
            Decision::Block => (RED, "  └ blocked"),
        };
        self.paint(style, text)
    }

    /// The startup trust question: the directory, what it holds and what
    /// trusting allows, and the keys that answer. Shaped like an approval
    /// question: the request in yellow, the keys in dim.
    pub fn trust_question(&self, cwd: &str, resources: &str) -> String {
        let mut question = self.paint(
            YELLOW,
            &format!("◆ trust this project? {}", escape_terminal(cwd)),
        );
        question.push_str(&format!(
            "\n\n{}",
            self.paint(
                YELLOW,
                &format!(
                    "  it holds {resources}: trusting loads them, and they can run code and steer the model."
                ),
            )
        ));
        question.push_str(&format!(
            "\n\n{}",
            self.paint(
                DIM,
                "  trust [t]           load them and save the decision\n\
                 \n  trust parent [p]    load them and save the decision at the parent directory\n\
                 \n  trust session [s]   load them and save nothing\n\
                 \n  no [n]              skip them and save the decision\n\
                 \n  no session [x]      skip them and save nothing"
            )
        ));
        question
    }

    /// The line that closes a turn the user cut off with Ctrl-C.
    pub fn interrupted(&self) -> String {
        self.paint(YELLOW, "◆ interrupted by the user · Ctrl-C")
    }

    /// One tool call line: marker, tool name, one-line title of the arguments.
    pub fn tool_call(&self, name: &str, args: &str) -> String {
        let name = escape_terminal(name);
        format!(
            "{} {} {}",
            self.paint(CYAN, "●"),
            self.paint(BOLD, &name),
            self.paint(DIM, &tool_title(args))
        )
    }

    /// One tool result line: `ok · N lines`, or the first line of the failure.
    pub fn tool_result(&self, success: bool, output: &str) -> String {
        let lines = output.lines().count();
        let text = if success {
            self.paint(GREEN, &format!("ok · {lines} lines"))
        } else {
            let first = output
                .lines()
                .find(|line| !line.trim().is_empty())
                .map(escape_terminal);
            self.paint(
                RED,
                &clip(first.as_deref().unwrap_or("error"), MAX_TITLE_CHARS),
            )
        };
        format!("  {} {text}", self.paint(DIM, "└"))
    }

    /// A restored tool result, whose original success status was not stored.
    pub fn replay_tool_result(&self, output: &str) -> String {
        let lines = output.lines().count();
        let text = self.paint(DIM, &format!("result · {lines} lines"));
        format!("  {} {text}", self.paint(DIM, "└"))
    }
}

impl<W: Write> Renderer<'_, W> {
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
        // Leaving a message block: the final rendering replaces the throttled
        // ones and stays in the transcript.
        self.flush_message()?;
        if !self.at_line_start {
            self.write("\n")?;
        }
        if self.block != Block::None {
            self.write("\n")?;
        }
        self.block = block;
        Ok(())
    }

    /// Repaint the buffered message as markdown, at most every
    /// [`MESSAGE_THROTTLE`]. The cursor ends at the column-0 line below the
    /// rendered block: the rendering's last character is a newline.
    fn draw_message(&mut self) -> io::Result<()> {
        self.last_draw = Instant::now();
        let Some(skin) = &self.skin else {
            return Ok(());
        };
        if self.message.is_empty() {
            return Ok(());
        }
        let rendered = skin
            .text(&self.message, Some(terminal_width(self.term)))
            .to_string();
        self.view.draw(self.out, &rendered)?;
        self.at_line_start = true;
        Ok(())
    }

    /// The final draw of the message buffer at a flush point: block change,
    /// approval question, interrupt, turn end. The buffer and the region
    /// tracker reset: the rendered block belongs to the transcript now, and
    /// the next message starts a fresh region.
    fn flush_message(&mut self) -> io::Result<()> {
        self.draw_message()?;
        self.message.clear();
        self.view.reset();
        Ok(())
    }

    async fn handle(&mut self, output: Output) -> anyhow::Result<()> {
        match output {
            Output::MessageToken(text) => {
                let text = escape_terminal(&text);
                self.begin(Block::Message)?;
                if self.skin.is_none() {
                    self.write(&text)?;
                } else {
                    self.message.push_str(&text);
                    if self.last_draw.elapsed() >= MESSAGE_THROTTLE {
                        self.draw_message()?;
                    }
                }
            }
            Output::ReasoningToken(text) if self.ui.show_reasoning => {
                let text = escape_terminal(&text);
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
            Output::ReplayToolResult { output, .. } => {
                self.begin(Block::Tool)?;
                let line = self.ui.replay_tool_result(&output);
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
    /// The answer is a single keypress, read in raw mode: `a`/`y` allow, `s`
    /// allows the session (the gate downgrades it on a tainted question), `t`
    /// allows and untaints (tainted questions only), `b`/`n` block. Any other
    /// key is ignored. Ctrl-C arrives as the byte `\x03` while raw mode is on,
    /// because `ISIG` is off: it blocks the command and ends the turn, the same
    /// as the interrupt signal path.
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
        // A message may still be buffered when the question arrives: flush it
        // so the question does not land inside the message region.
        self.flush_message()?;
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

        // Raw mode lives only for the question: the guard is dropped before the
        // turn continues, so SIGINT works again for the rest of it.
        let decision = {
            let _raw = RawGuard::enable(self.term.is_tty())?;
            loop {
                let byte = tokio::select! {
                    byte = self.term.read_byte() => byte?,
                    _ = self.interrupt.wait() => {
                        self.interrupted = true;
                        break Decision::Block;
                    }
                };
                match byte {
                    Some(b'a') | Some(b'y') => break Decision::Allow,
                    Some(b's') => break Decision::AllowSession,
                    Some(b't') if reason.is_some() => break Decision::AllowUntaint,
                    Some(b'b') | Some(b'n') => break Decision::Block,
                    Some(0x03) => {
                        self.interrupted = true;
                        break Decision::Block;
                    }
                    // End of input: nobody answered, the command does not run.
                    None => break Decision::Block,
                    // A key that is not an answer: keep waiting.
                    Some(_) => continue,
                }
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

impl Terminal {
    /// The process's own terminal.
    pub fn new() -> Self {
        Self {
            lines: Box::new(BufReader::new(tokio::io::stdin())),
            tty: io::stdin().is_terminal(),
        }
    }

    /// A terminal that reads `reader` instead of the keyboard: a test answers the
    /// approval questions.
    #[doc(hidden)]
    pub fn from_reader(reader: impl AsyncBufRead + Unpin + 'static) -> Self {
        Self {
            lines: Box::new(reader),
            tty: false,
        }
    }

    /// Whether the input is a real terminal.
    pub fn is_tty(&self) -> bool {
        self.tty
    }

    /// One input byte, `None` at end of input. The prompt editor and the approval
    /// reader read bytes: in raw mode keys arrive without line buffering.
    pub async fn read_byte(&mut self) -> io::Result<Option<u8>> {
        let buf = self.lines.fill_buf().await?;
        if buf.is_empty() {
            return Ok(None);
        }
        let byte = buf[0];
        self.lines.consume(1);
        Ok(Some(byte))
    }
}

impl Default for Terminal {
    fn default() -> Self {
        Self::new()
    }
}

impl RawGuard {
    /// Turn raw mode on when `tty`, a no-op guard otherwise.
    pub fn enable(tty: bool) -> io::Result<Self> {
        if tty {
            crossterm::terminal::enable_raw_mode()?;
        }
        Ok(Self { active: tty })
    }
}

impl Drop for RawGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = crossterm::terminal::disable_raw_mode();
        }
    }
}

impl PasteGuard {
    /// Turn bracketed paste on when `tty`.
    pub fn enable(tty: bool) -> Self {
        let active = tty;
        if active {
            let _ = io::stdout().write_all(b"\x1b[?2004h");
        }
        Self { active }
    }
}

impl Drop for PasteGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = io::stdout().write_all(b"\x1b[?2004l");
        }
    }
}

impl PromptView {
    /// A view with no rows drawn yet.
    pub fn new() -> Self {
        Self {
            rows: 0,
            cursor_row: 0,
        }
    }

    /// Repaint the prompt, the input line and `text`, then place the terminal
    /// caret on `text`'s char index `cursor`. `width` is the terminal width in
    /// columns; lines wrap at it. The input line is always drawn, even
    /// when the buffer is empty, so the cursor (after `marker`) always blinks
    /// on its own line below the prompt.
    ///
    /// Newlines are written as `\r\n`: drawing runs in raw mode, where the tty
    /// does not translate `\n` to a carriage return plus line feed.
    ///
    /// Wrapping counts characters, not display columns: a wide character
    /// (CJK) can push its line one column past the edge.
    pub fn draw(
        &mut self,
        out: &mut impl Write,
        prompt: &str,
        marker: &str,
        text: &str,
        cursor: usize,
        width: usize,
    ) -> io::Result<()> {
        // The move-up parameter must never be 0: xterm-compatible terminals
        // read 0 as 1 and would climb into the transcript line above, which
        // the clear below then erases. The caret is never on the prompt line,
        // so `cursor_row - 1` is at least 1 once something was drawn. With
        // the input line always drawn the region is at least two rows, so the
        // guard only covers the first draw, where there is nothing to move
        // over. The move-up counts from the caret's row, not the region end:
        // the last draw may have left the caret mid-region.
        if self.rows > 1 {
            write!(out, "\x1b[{}A\r\x1b[J", self.cursor_row - 1)?;
        }
        write!(out, "{prompt}")?;
        write!(out, "\r\n{marker}")?;
        let mut rows = 2;
        let mut col = visible_len(marker);
        let mut caret_row = rows;
        let mut caret_col = col;
        let mut index = 0;
        for ch in text.chars() {
            if index == cursor {
                caret_row = rows;
                caret_col = col;
            }
            index += 1;
            if ch == '\n' || col >= width {
                write!(out, "\r\n{INDENT}")?;
                rows += 1;
                col = INDENT.chars().count();
                if ch == '\n' {
                    continue;
                }
            }
            write!(out, "{ch}")?;
            col += 1;
        }
        if cursor >= index {
            caret_row = rows;
            caret_col = col;
        }
        self.rows = rows;
        self.cursor_row = caret_row;
        // Place the terminal caret on the editor cursor. Skip the movement
        // when it is already where the text left it, at the end of the draw.
        if caret_row != rows || caret_col != col {
            let up = rows - caret_row;
            if up > 0 {
                write!(out, "\x1b[{up}A")?;
            }
            write!(out, "\r")?;
            if caret_col > 0 {
                write!(out, "\x1b[{caret_col}C")?;
            }
        }
        out.flush()
    }

    /// Move the terminal caret to the row right below the last drawn line and
    /// return it to column 0. The caret may sit mid-region after a draw
    /// placed it on the editor cursor; a newline written from there would
    /// leave stale input lines behind for the transcript to overwrite.
    pub fn settle(&self, out: &mut impl Write) -> io::Result<()> {
        let down = self.rows.saturating_sub(self.cursor_row);
        if down > 0 {
            write!(out, "\x1b[{down}B")?;
        }
        write!(out, "\r")?;
        out.flush()
    }
}

impl Default for PromptView {
    fn default() -> Self {
        Self::new()
    }
}

impl MessageView {
    /// A view with no rows drawn yet.
    pub fn new() -> Self {
        Self { rows: 0 }
    }

    /// Repaint `rendered` over the previous rendering. After a draw the cursor
    /// sits at the column-0 line below the region, so the repaint moves up by
    /// exactly `rows`.
    pub fn draw(&mut self, out: &mut impl Write, rendered: &str) -> io::Result<()> {
        if self.rows > 0 {
            write!(out, "\x1b[{}A\r\x1b[J", self.rows)?;
        }
        out.write_all(rendered.as_bytes())?;
        self.rows = rendered.lines().count();
        out.flush()
    }

    /// Forget the region without repainting: the final rendering of a message
    /// stays in the transcript, and the next message draws a fresh region.
    pub fn reset(&mut self) {
        self.rows = 0;
    }
}

impl Default for MessageView {
    fn default() -> Self {
        Self::new()
    }
}

impl TurnEnd {
    /// True when the turn ended on the Ctrl-C flag.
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

/// One line of tool arguments, cut at `max_chars` with an ellipsis.
pub fn clip(text: &str, max_chars: usize) -> String {
    let head = clip_chars(text, max_chars);
    if head.len() == text.len() {
        text.to_owned()
    } else {
        format!("{head}…")
    }
}

/// Read one prompt submission from `term` with `editor` (which keeps the
/// history across calls): raw mode and bracketed paste while it is read, the
/// prompt and the input repainted on every edit. `marker` heads the input
/// line. Ctrl-C cancels the input line and reads on; Ctrl-D on an empty
/// buffer, and end of input, return `None`.
///
/// The submitted text ends with a newline on stdout, so the turn that follows
/// starts at the beginning of a line.
pub async fn read_input(
    term: &mut Terminal,
    editor: &mut LineEditor,
    prompt: &str,
    marker: &str,
) -> io::Result<Option<String>> {
    let _raw = RawGuard::enable(term.is_tty())?;
    let _paste = PasteGuard::enable(term.is_tty());
    let mut view = PromptView::new();
    let mut out = io::stdout();
    view.draw(&mut out, prompt, marker, "", 0, terminal_width(term))?;
    loop {
        let Some(byte) = term.read_byte().await? else {
            return Ok(None);
        };
        let width = terminal_width(term);
        for event in editor.feed(&[byte]) {
            match event {
                Event::Changed | Event::Cancelled => view.draw(
                    &mut out,
                    prompt,
                    marker,
                    &editor.buffer(),
                    editor.cursor(),
                    width,
                )?,
                Event::Submitted(text) => {
                    // Still in raw mode here: the newline needs its carriage
                    // return so the next turn starts at column 0. Settle the
                    // caret at the region bottom first: the last draw may
                    // have left it mid-region.
                    view.settle(&mut out)?;
                    out.write_all(b"\r\n")?;
                    out.flush()?;
                    return Ok(Some(text));
                }
                Event::Eof => return Ok(None),
            }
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
///
/// Output goes to `out`, not to stdout directly, so tests capture what a turn
/// prints.
pub async fn render<W: Write>(
    mut rx: Receiver<Output>,
    ui: Ui,
    term: &mut Terminal,
    mut interrupt: Interrupt,
    out: &mut W,
) -> anyhow::Result<TurnEnd> {
    let mut renderer = Renderer {
        ui,
        out,
        term,
        interrupt: interrupt.clone(),
        block: Block::None,
        at_line_start: true,
        wait: None,
        last: None,
        interrupted: false,
        skin: ui.ansi.then(MadSkin::default),
        message: String::new(),
        view: MessageView::new(),
        last_draw: Instant::now(),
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
    renderer.flush_message()?;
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

/// Print a restored history through the same renderer a live turn uses: model
/// messages and tool traffic go through [`render`] as the events the turn
/// produced, and user messages are dim one-line notices, because the live UI
/// echoes them through the editor, not the renderer. Only the last
/// [`TRANSCRIPT_MESSAGES`]: a replay of a long session scrolls away.
pub async fn replay<W: Write>(
    messages: &[ChatMessage],
    ui: Ui,
    term: &mut Terminal,
    out: &mut W,
) -> anyhow::Result<()> {
    let start = messages.len().saturating_sub(TRANSCRIPT_MESSAGES);
    if start > 0 {
        writeln!(
            out,
            "{}",
            ui.notice(&format!("… {start} earlier messages not shown"))
        )?;
    }
    // A tool result carries no tool name in the stored message, only the id of
    // the call it answers, so the replay pairs them as it walks.
    let mut names: HashMap<String, String> = HashMap::new();
    let mut events: Vec<Output> = Vec::new();
    for message in &messages[start..] {
        match message.role {
            ChatRole::User => {
                replay_events(&mut events, ui, term, out).await?;
                let first = clip(
                    message.content.lines().next().unwrap_or_default(),
                    TRANSCRIPT_CHARS,
                );
                writeln!(out, "{}", ui.notice(&format!("user · {first}")))?;
            }
            ChatRole::Assistant => {
                if let Some(reasoning) = &message.reasoning_content {
                    events.push(Output::ReasoningToken(reasoning.clone()));
                }
                if !message.content.is_empty() {
                    events.push(Output::MessageToken(message.content.clone()));
                }
                if let Some(calls) = &message.tool_calls {
                    for call in calls {
                        let name = call.function.name.clone().unwrap_or_default();
                        if let Some(id) = &call.id {
                            names.insert(id.clone(), name.clone());
                        }
                        events.push(Output::ToolCall {
                            name: name.clone(),
                            args: call
                                .function
                                .arguments
                                .clone()
                                .unwrap_or_else(|| "{}".to_owned()),
                        });
                    }
                }
            }
            // The stored message carries no success flag; keep it unknown.
            ChatRole::Tool => {
                let name = message
                    .tool_call_id
                    .as_deref()
                    .and_then(|id| names.get(id))
                    .cloned()
                    .unwrap_or_default();
                events.push(Output::ReplayToolResult {
                    name,
                    output: message.content.clone(),
                });
            }
            ChatRole::System | ChatRole::Developer => {}
        }
    }
    replay_events(&mut events, ui, term, out).await
}

fn tool_title(args: &str) -> String {
    let args: Value = serde_json::from_str(args).unwrap_or(Value::Null);
    let title = ["path", "command", "regex"]
        .iter()
        .find_map(|key| args.get(key).and_then(Value::as_str))
        .and_then(|value| value.lines().next())
        .unwrap_or_default();
    clip(&escape_terminal(title), MAX_TITLE_CHARS)
}

fn paint(ansi: bool, style: &str, text: &str) -> String {
    if ansi {
        format!("\x1b[{style}m{text}{RESET}")
    } else {
        text.to_owned()
    }
}

/// Render one accumulated segment of a replay: the events go through the
/// channel [`render`] reads, and the channel closes with the segment.
async fn replay_events<W: Write>(
    events: &mut Vec<Output>,
    ui: Ui,
    term: &mut Terminal,
    out: &mut W,
) -> anyhow::Result<()> {
    if events.is_empty() {
        return Ok(());
    }
    let (tx, rx) = mpsc::channel(events.len());
    for event in std::mem::take(events) {
        // The receiver stays alive until the channel closes, and the capacity
        // is the event count, so the send cannot fail.
        tx.send(event).await.ok();
    }
    drop(tx);
    render(rx, ui, term, Interrupt::new(), out).await?;
    Ok(())
}

/// The characters `s` adds to the screen: CSI escape sequences consume no
/// columns. The input marker is style-painted, and the caret column and the
/// wrap point are counted from this, not from `s.chars().count()`.
///
/// Counts characters, not wide-character columns: an emoji or CJK glyph in
/// `s` overcounts by one per wide character.
fn visible_len(s: &str) -> usize {
    let mut cols = 0;
    let mut rest = s;
    while let Some(i) = rest.find('\x1b') {
        cols += rest[..i].chars().count();
        rest = &rest[i..];
        // A CSI sequence ends at its final byte, 0x40..=0x7e, and the final
        // byte is part of the sequence, not of the visible text.
        if let Some(after) = rest.strip_prefix("\x1b[") {
            match after.find(|c: char| ('@'..='~').contains(&c)) {
                Some(end) => rest = &after[end + 1..],
                // Unterminated: the rest of the string is the sequence.
                None => rest = "",
            }
        } else {
            // A lone or non-CSI escape: skip the ESC byte itself.
            rest = &rest[1..];
        }
    }
    cols + rest.chars().count()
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

/// The terminal width in columns: queried fresh on every draw, 80 when the
/// input is not a tty or the query fails.
fn terminal_width(term: &Terminal) -> usize {
    if term.is_tty() {
        crossterm::terminal::size()
            .map(|(cols, _)| cols as usize)
            .unwrap_or(80)
    } else {
        80
    }
}
