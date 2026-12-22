//! Shared text escaping, terminal formatting, and character-boundary truncation.

use std::io::{self, IsTerminal};

use anyhow::Error;

/// Render terminal controls visibly, preserving newlines for multiline commands.
/// Color sequences added by the UI are applied after this escaping.
pub fn escape_terminal(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for c in text.chars() {
        if c == '\n' {
            escaped.push(c);
        } else if c.is_control() {
            let code = c as u32;
            if code <= 0xff {
                escaped.push_str(&format!("\\x{code:02x}"));
            } else {
                escaped.push_str(&format!("\\u{{{code:x}}}"));
            }
        } else {
            escaped.push(c);
        }
    }
    escaped
}

/// Escape the XML markup characters of text. The web tools reuse it for their
/// provenance wrapper.
pub fn escape_xml(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Escape the attribute value of an XML tag.
pub fn escape_attr(text: &str) -> String {
    escape_xml(text).replace('"', "&quot;")
}

/// The head of `text` up to `max_chars` characters, at a character boundary.
pub fn clip_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((index, _)) => &text[..index],
        None => text,
    }
}

/// Truncate an owned string to `max_bytes` without splitting a UTF-8 character.
pub(crate) fn truncate_utf8(mut text: String, max_bytes: usize) -> String {
    if text.len() > max_bytes {
        let end = previous_char_boundary(&text, max_bytes);
        text.truncate(end);
    }
    text
}

/// The nearest character boundary at or before `index`.
pub(crate) fn previous_char_boundary(text: &str, index: usize) -> usize {
    let mut index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// The nearest character boundary at or after `index`.
pub(crate) fn next_char_boundary(text: &str, index: usize) -> usize {
    let mut index = index.min(text.len());
    while index < text.len() && !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

/// Whether terminal output should use color under the process environment.
pub(crate) fn terminal_ansi() -> bool {
    io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none_or(|value| value.is_empty())
}

/// Format an error line with the same escaping and optional red styling as the UI.
pub(crate) fn error_line(err: &Error, ansi: bool) -> String {
    let err = escape_terminal(&format!("{err:#}"));
    let line = format!("✗ {err}");
    if ansi {
        format!("\x1b[31m{line}\x1b[0m")
    } else {
        line
    }
}
