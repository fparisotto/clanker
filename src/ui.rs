use std::io::{self, IsTerminal, Write};

use serde_json::Value;
use tokio::sync::mpsc::Receiver;

use crate::agent::{CompactionReport, Output};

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

#[derive(Debug, Clone, Copy)]
pub struct Ui {
    ansi: bool,
    show_reasoning: bool,
    show_summary: bool,
    read_only: bool,
}

impl Ui {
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
        if self.ansi {
            format!("\x1b[{style}m{text}{RESET}")
        } else {
            text.to_owned()
        }
    }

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

    pub fn compaction(&self, report: &CompactionReport) -> String {
        self.paint(
            YELLOW,
            &format!(
                "◆ compacted {} messages · {:.1}k → {:.1}k tokens",
                report.summarized_messages,
                report.tokens_before as f64 / 1000.0,
                report.tokens_after as f64 / 1000.0
            ),
        )
    }

    pub fn notice(&self, text: &str) -> String {
        self.paint(DIM, text)
    }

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
            Output::Summary { usage, timings } => {
                if self.ui.show_summary {
                    let wait = self.wait;
                    self.begin(Block::Tool)?;
                    let text = format!(
                        "usage {}\ntimings {}\n",
                        serde_json::to_string(&usage)?,
                        serde_json::to_string(&timings)?
                    );
                    let text = self.ui.paint(DIM, &text);
                    self.write(&text)?;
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

pub async fn render(mut rx: Receiver<Output>, ui: Ui) -> anyhow::Result<()> {
    let mut renderer = Renderer {
        ui,
        out: io::stdout(),
        block: Block::None,
        at_line_start: true,
        wait: None,
    };
    renderer.set_wait("waiting for model")?;
    renderer.out.flush()?;
    let mut footer = None;
    while let Some(output) = rx.recv().await {
        if let Output::Summary { timings, .. } = &output {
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
    Ok(())
}

#[cfg(test)]
mod test {
    use pretty_assertions::assert_eq;
    use serde_json::json;

    use super::*;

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
    fn test_clip() {
        assert_eq!(clip(&"é".repeat(5), 3), "ééé…");
        assert_eq!(clip("abc", 3), "abc");
    }
}
