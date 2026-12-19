//! The prompt line editor: a pure state machine over terminal bytes.
//!
//! [`LineEditor`] owns the input buffer, the cursor and the in-memory history,
//! and turns the bytes the terminal delivers in raw mode into [`Event`]s. It
//! performs no I/O and knows nothing about terminals, so every key behaviour —
//! escape sequences, bracketed paste, history navigation — is testable without
//! a tty.
const PASTE_END: &[u8] = b"\x1b[201~";

/// What one batch of bytes produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// The buffer or the cursor changed: repaint the prompt.
    Changed,

    /// Enter on the buffer: the input is complete, whitespace included.
    Submitted(String),

    /// Ctrl-C: the buffer was discarded.
    Cancelled,

    /// Ctrl-D on an empty buffer: end of input.
    Eof,
}

/// Where the byte parser is: ordinary text, or inside an escape sequence.
#[derive(Debug, Clone, PartialEq, Default)]
enum State {
    #[default]
    Text,

    /// One `ESC` byte read, the next byte decides.
    Esc,

    /// A CSI sequence, collecting its parameter bytes.
    Csi(Vec<u8>),

    /// Inside a bracketed paste, until the `\x1b[201~` end marker.
    Paste,
}

/// The line editor of one chat prompt. History lives here and in memory only:
/// it is gone when the session ends.
#[derive(Debug, Clone, Default)]
pub struct LineEditor {
    buffer: Vec<char>,
    cursor: usize,
    history: Vec<String>,

    /// `None` while typing the new entry, `Some(i)` while browsing
    /// `history[i]`.
    browse: Option<usize>,

    /// The new entry, kept while browsing history.
    draft: String,
    state: State,

    /// Bytes of an incomplete UTF-8 character.
    pending: Vec<u8>,

    /// Bytes of an unfinished bracketed paste.
    paste: Vec<u8>,
}

impl LineEditor {
    /// An editor with an empty buffer and no history.
    pub fn new() -> Self {
        Self::default()
    }

    /// The bytes read so far, interpreted as one (possibly multi-line) input.
    pub fn buffer(&self) -> String {
        self.buffer.iter().collect()
    }

    /// The cursor, as a char index into [`LineEditor::buffer`].
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// The history, oldest first.
    pub fn history(&self) -> &[String] {
        &self.history
    }

    /// Feed the bytes the terminal delivered; each returned event asks the
    /// caller to act (repaint, submit, cancel, exit).
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<Event> {
        let mut events = Vec::new();
        for &byte in bytes {
            let event = match self.state {
                State::Text => self.text_byte(byte),
                State::Esc => self.esc_byte(byte),
                State::Csi(_) => self.csi_byte(byte),
                State::Paste => self.paste_byte(byte),
            };
            events.extend(event);
        }
        events
    }

    /// One byte in text state. `None`: nothing to report.
    fn text_byte(&mut self, byte: u8) -> Option<Event> {
        match byte {
            0x1b => {
                self.state = State::Esc;
                None
            }
            0x03 => {
                self.reset();
                Some(Event::Cancelled)
            }
            0x04 => {
                // Ctrl-D ends the input only on an empty buffer; the terminal
                // itself would deliver EOF instead.
                if self.buffer.is_empty() && self.pending.is_empty() {
                    Some(Event::Eof)
                } else {
                    None
                }
            }
            b'\r' | b'\n' => self.submit(),
            0x7f | 0x08 => Self::changed_if(self.backspace()),
            0x09 => {
                self.insert('\t');
                Some(Event::Changed)
            }
            // readline / bash bindings.
            0x01 => Self::changed_if(self.home()), // Ctrl-A: start of line
            0x05 => Self::changed_if(self.end()),  // Ctrl-E: end of line
            0x0b => Self::changed_if(self.kill_to_end()), // Ctrl-K
            0x15 => Self::changed_if(self.kill_to_start()), // Ctrl-U
            0x17 => Self::changed_if(self.delete_word_back()), // Ctrl-W
            byte if byte < 0x20 => None,
            byte if byte < 0x80 => {
                self.insert(byte as char);
                Some(Event::Changed)
            }
            _ => self.pending_byte(byte),
        }
    }

    /// One byte of an unfinished UTF-8 character: keep it until the character
    /// is complete, drop it when it can never complete.
    fn pending_byte(&mut self, byte: u8) -> Option<Event> {
        self.pending.push(byte);
        match std::str::from_utf8(&self.pending) {
            Ok(text) => {
                let text = text.to_owned();
                self.pending.clear();
                for ch in text.chars() {
                    self.insert(ch);
                }
                Some(Event::Changed)
            }
            // Incomplete: wait for the rest in a later read.
            Err(err) if err.error_len().is_none() => None,
            // Invalid: drop what was collected.
            Err(_) => {
                self.pending.clear();
                None
            }
        }
    }

    /// The byte after `ESC`: `[` opens a CSI sequence, `\r` is Alt+Enter.
    fn esc_byte(&mut self, byte: u8) -> Option<Event> {
        self.state = State::Text;
        match byte {
            b'[' => {
                self.state = State::Csi(Vec::new());
                None
            }
            b'\r' => {
                self.insert('\n');
                Some(Event::Changed)
            }
            // An unknown Alt combination, or a lone Escape: drop it.
            _ => None,
        }
    }

    /// One byte of a CSI sequence: parameters accumulate until the final byte.
    fn csi_byte(&mut self, byte: u8) -> Option<Event> {
        if (0x20..=0x3f).contains(&byte) {
            let State::Csi(params) = &mut self.state else {
                return None;
            };
            params.push(byte);
            return None;
        }
        // The final byte (or a malformed one): leave CSI either way, but keep
        // the parameters to dispatch on.
        let State::Csi(params) = std::mem::replace(&mut self.state, State::Text) else {
            return None;
        };
        if !(0x40..=0x7e).contains(&byte) {
            return None;
        }
        let params = String::from_utf8_lossy(&params).into_owned();
        self.csi_final(byte, &params)
    }

    /// The final byte of a CSI sequence and the parameters before it.
    fn csi_final(&mut self, final_byte: u8, params: &str) -> Option<Event> {
        match (final_byte, params) {
            (b'A', _) => self.history_up(),
            (b'B', _) => self.history_down(),
            (b'C', _) => Self::changed_if(self.move_right()),
            (b'D', _) => Self::changed_if(self.move_left()),
            (b'H', _) | (b'~', "1" | "7") => Self::changed_if(self.home()),
            (b'F', _) | (b'~', "4" | "8") => Self::changed_if(self.end()),
            (b'~', "3") => Self::changed_if(self.delete()),
            (b'~', "200") => {
                self.state = State::Paste;
                self.paste.clear();
                None
            }
            (b'~', "201") => self.end_paste(),
            _ => None,
        }
    }

    /// One byte inside a bracketed paste: accumulate until the end marker.
    fn paste_byte(&mut self, byte: u8) -> Option<Event> {
        self.paste.push(byte);
        if self.paste.ends_with(PASTE_END) {
            self.paste.truncate(self.paste.len() - PASTE_END.len());
            self.state = State::Text;
            self.end_paste()
        } else {
            None
        }
    }

    /// Insert everything pasted so far at the cursor. Terminals send paste
    /// lines as `\r\n`; the buffer holds `\n`.
    fn end_paste(&mut self) -> Option<Event> {
        let bytes = std::mem::take(&mut self.paste);
        if bytes.is_empty() {
            return None;
        }
        let text = String::from_utf8_lossy(&bytes)
            .replace("\r\n", "\n")
            .replace('\r', "\n");
        for ch in text.chars() {
            self.insert(ch);
        }
        Some(Event::Changed)
    }

    /// Enter: the buffer becomes the submitted input and, when it is not
    /// already the newest entry, a history entry.
    fn submit(&mut self) -> Option<Event> {
        let text: String = self.buffer.drain(..).collect();
        self.cursor = 0;
        self.browse = None;
        self.draft.clear();
        if !text.is_empty() && self.history.last() != Some(&text) {
            self.history.push(text.clone());
        }
        Some(Event::Submitted(text))
    }

    /// Forget the buffer and every half-read sequence.
    fn reset(&mut self) {
        self.buffer.clear();
        self.cursor = 0;
        self.browse = None;
        self.draft.clear();
        self.pending.clear();
        self.paste.clear();
        self.state = State::Text;
    }

    fn insert(&mut self, ch: char) {
        self.buffer.insert(self.cursor, ch);
        self.cursor += 1;
    }

    fn backspace(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        self.cursor -= 1;
        self.buffer.remove(self.cursor);
        true
    }

    fn delete(&mut self) -> bool {
        if self.cursor >= self.buffer.len() {
            return false;
        }
        self.buffer.remove(self.cursor);
        true
    }

    /// Ctrl-K: delete from the cursor to the end of the current line. Later
    /// lines stay.
    fn kill_to_end(&mut self) -> bool {
        let end = self.line_end();
        if end == self.cursor {
            return false;
        }
        self.buffer.drain(self.cursor..end);
        true
    }

    /// Ctrl-U: delete from the start of the current line to the cursor. The
    /// cursor lands at the line start.
    fn kill_to_start(&mut self) -> bool {
        let start = self.line_start();
        if start == self.cursor {
            return false;
        }
        self.buffer.drain(start..self.cursor);
        self.cursor = start;
        true
    }

    /// Ctrl-W (`unix-word-rubout`): delete the word before the cursor, with
    /// the whitespace in front of it. A word is a run of non-whitespace;
    /// newlines count as whitespace, so the deletion can span lines.
    fn delete_word_back(&mut self) -> bool {
        let before = self.cursor;
        while self.cursor > 0 && self.buffer[self.cursor - 1].is_whitespace() {
            self.cursor -= 1;
            self.buffer.remove(self.cursor);
        }
        while self.cursor > 0 && !self.buffer[self.cursor - 1].is_whitespace() {
            self.cursor -= 1;
            self.buffer.remove(self.cursor);
        }
        self.cursor < before
    }

    fn move_left(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        self.cursor -= 1;
        true
    }

    fn move_right(&mut self) -> bool {
        if self.cursor >= self.buffer.len() {
            return false;
        }
        self.cursor += 1;
        true
    }

    /// To the start of the current line: the buffer is multi-line, so "home"
    /// is line-relative, not buffer-relative.
    fn home(&mut self) -> bool {
        let start = self.line_start();
        if start == self.cursor {
            return false;
        }
        self.cursor = start;
        true
    }

    /// To the end of the current line.
    fn end(&mut self) -> bool {
        let end = self.line_end();
        if end == self.cursor {
            return false;
        }
        self.cursor = end;
        true
    }

    /// Index of the first char of the current line.
    fn line_start(&self) -> usize {
        self.buffer[..self.cursor]
            .iter()
            .rposition(|&ch| ch == '\n')
            .map_or(0, |index| index + 1)
    }

    /// Index of the newline that ends the current line, or the buffer end.
    fn line_end(&self) -> usize {
        self.buffer[self.cursor..]
            .iter()
            .position(|&ch| ch == '\n')
            .map_or(self.buffer.len(), |index| self.cursor + index)
    }

    /// Up: recall an older entry, keeping the current buffer as the draft.
    fn history_up(&mut self) -> Option<Event> {
        match self.browse {
            None => {
                let last = self.history.len().checked_sub(1)?;
                self.draft = self.buffer_text();
                self.browse = Some(last);
                self.recall(last);
                Some(Event::Changed)
            }
            Some(index) if index > 0 => {
                self.browse = Some(index - 1);
                self.recall(index - 1);
                Some(Event::Changed)
            }
            Some(_) => None,
        }
    }

    /// Down: a newer entry, and past the newest, the draft again.
    fn history_down(&mut self) -> Option<Event> {
        let index = self.browse?;
        if index + 1 < self.history.len() {
            self.browse = Some(index + 1);
            self.recall(index + 1);
            Some(Event::Changed)
        } else {
            self.browse = None;
            let draft = self.draft.clone();
            self.set_buffer(&draft);
            Some(Event::Changed)
        }
    }

    fn recall(&mut self, index: usize) {
        let entry = self.history[index].clone();
        self.set_buffer(&entry);
    }

    fn set_buffer(&mut self, text: &str) {
        self.buffer.clear();
        self.buffer.extend(text.chars());
        self.cursor = self.buffer.len();
    }

    fn buffer_text(&self) -> String {
        self.buffer.iter().collect()
    }

    /// Report a mutation only when it changed something.
    fn changed_if(changed: bool) -> Option<Event> {
        changed.then_some(Event::Changed)
    }
}
