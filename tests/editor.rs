use clanker::editor::{Event, LineEditor};
use pretty_assertions::assert_eq;

fn type_keys(editor: &mut LineEditor, text: &str) -> Vec<Event> {
    editor.feed(text.as_bytes())
}

#[test]
fn test_plain_text_inserts_at_the_cursor() {
    let mut editor = LineEditor::new();
    let events = type_keys(&mut editor, "hello");
    assert_eq!(editor.buffer(), "hello");
    assert_eq!(editor.cursor(), 5);
    assert_eq!(events, vec![Event::Changed; 5]);
}

#[test]
fn test_enter_submits_and_clears() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "hello");
    let events = editor.feed(b"\r");
    assert_eq!(events, vec![Event::Submitted("hello".to_owned())]);
    assert_eq!(editor.buffer(), "");
    assert_eq!(editor.cursor(), 0);
}

#[test]
fn test_empty_enter_submits_the_empty_input() {
    let mut editor = LineEditor::new();
    let events = editor.feed(b"\r");
    assert_eq!(events, vec![Event::Submitted(String::new())]);
}

#[test]
fn test_alt_enter_inserts_a_newline() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "first");
    editor.feed(b"\x1b\r");
    type_keys(&mut editor, "second\r");
    assert_eq!(editor.history(), ["first\nsecond"]);
}

#[test]
fn test_arrows_move_the_cursor() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "ab");
    editor.feed(b"\x1b[D"); // left
    assert_eq!(editor.cursor(), 1);
    editor.feed(b"\x1b[C"); // right
    assert_eq!(editor.cursor(), 2);
    editor.feed(b"\x1b[D\x1b[D"); // left twice: clamped at the start
    assert_eq!(editor.cursor(), 0);
    editor.feed(b"\x1b[C\x1b[C"); // right twice: clamped at the end
    assert_eq!(editor.cursor(), 2);
}

#[test]
fn test_home_and_end_are_line_relative() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "ab");
    editor.feed(b"\x1b\r"); // Alt+Enter: the buffer is now multi-line
    type_keys(&mut editor, "cd");
    editor.feed(b"\x1b[H"); // home: start of the second line
    assert_eq!(editor.cursor(), 3);
    editor.feed(b"\x1b[F"); // end: end of the second line
    assert_eq!(editor.cursor(), 5);
    // Left over the newline, then home: the start of the first line.
    editor.feed(b"\x1b[D\x1b[D\x1b[D\x1b[H");
    assert_eq!(editor.cursor(), 0);
    // The `4~` form does the same on terminals that send it.
    editor.feed(b"\x1b[4~");
    assert_eq!(editor.cursor(), 2);
}

#[test]
fn test_backspace_and_delete() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "abc");
    editor.feed(b"\x7f"); // backspace: "ab", cursor 2
    assert_eq!(editor.buffer(), "ab");
    assert_eq!(editor.cursor(), 2);
    editor.feed(b"\x1b[D\x1b[D"); // to the start
    assert_eq!(editor.cursor(), 0);
    editor.feed(b"\x1b[3~"); // delete at the cursor: "b"
    assert_eq!(editor.buffer(), "b");
    assert_eq!(editor.cursor(), 0);
    // Delete at the end does nothing and reports no change.
    editor.feed(b"\x1b[C");
    let events = editor.feed(b"\x1b[3~");
    assert_eq!(events, []);
    assert_eq!(editor.buffer(), "b");

    // Backspace at the start is a no-op too: there is nothing before the cursor.
    editor.feed(b"\x01"); // Ctrl-A: back to column 0
    let events = editor.feed(b"\x7f");
    assert_eq!(events, []);
    assert_eq!(editor.buffer(), "b");
}

/// Tab inserts a literal tab rather than moving the cursor: the input is a
/// prompt, not a field the terminal completes.
#[test]
fn test_tab_inserts_a_tab() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "ab");
    let events = editor.feed(b"\x09");
    assert_eq!(events, [Event::Changed]);
    assert_eq!(editor.buffer(), "ab\t");
    assert_eq!(editor.cursor(), 3);
}

#[test]
fn test_ctrl_c_cancels_the_line() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "abc");
    let events = editor.feed(b"\x03");
    assert_eq!(events.last(), Some(&Event::Cancelled));
    assert_eq!(editor.buffer(), "");
}

#[test]
fn test_ctrl_d_ends_only_an_empty_buffer() {
    let mut editor = LineEditor::new();
    let events = editor.feed(b"\x04");
    assert_eq!(events, vec![Event::Eof]);

    let mut editor = LineEditor::new();
    type_keys(&mut editor, "abc");
    let events = editor.feed(b"\x04");
    assert_eq!(events, []);
    assert_eq!(editor.buffer(), "abc");
}

#[test]
fn test_history_recalls_and_restores_the_draft() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "one\r");
    type_keys(&mut editor, "two\r");
    assert_eq!(editor.history(), ["one", "two"]);

    type_keys(&mut editor, "draft");
    editor.feed(b"\x1b[A"); // up: the newest entry
    assert_eq!(editor.buffer(), "two");
    editor.feed(b"\x1b[A"); // up: the older entry
    assert_eq!(editor.buffer(), "one");
    editor.feed(b"\x1b[A"); // up at the oldest: stays
    assert_eq!(editor.buffer(), "one");
    editor.feed(b"\x1b[B"); // down
    assert_eq!(editor.buffer(), "two");
    editor.feed(b"\x1b[B"); // down past the newest: the draft
    assert_eq!(editor.buffer(), "draft");
    assert_eq!(editor.cursor(), 5);
}

#[test]
fn test_history_drops_consecutive_duplicates() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "same\r");
    type_keys(&mut editor, "same\r");
    type_keys(&mut editor, "other\r");
    assert_eq!(editor.history(), ["same", "other"]);
}

#[test]
fn test_up_with_no_history_does_nothing() {
    let mut editor = LineEditor::new();
    let events = editor.feed(b"\x1b[A");
    assert_eq!(events, []);
    assert_eq!(editor.buffer(), "");
}

#[test]
fn test_pasted_text_inserts_without_submitting() {
    let mut editor = LineEditor::new();
    let events = editor.feed(b"\x1b[200~line one\r\nline two\x1b[201~");
    assert_eq!(events, vec![Event::Changed]);
    assert_eq!(editor.buffer(), "line one\nline two");
    // A later Enter submits the whole pasted block as one input.
    let events = editor.feed(b"\r");
    assert_eq!(
        events,
        vec![Event::Submitted("line one\nline two".to_owned())]
    );
}

#[test]
fn test_paste_split_across_reads() {
    let mut editor = LineEditor::new();
    editor.feed(b"\x1b[20");
    editor.feed(b"0~first\r\nse");
    editor.feed(b"cond\x1b[2");
    editor.feed(b"01~");
    assert_eq!(editor.buffer(), "first\nsecond");
}

#[test]
fn test_paste_inserts_at_the_cursor() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "AB");
    editor.feed(b"\x1b[D"); // between A and B
    editor.feed(b"\x1b[200~x\x1b[201~");
    assert_eq!(editor.buffer(), "AxB");
    assert_eq!(editor.cursor(), 2);
}

#[test]
fn test_utf8_split_across_reads() {
    let mut editor = LineEditor::new();
    // "é" is two bytes (0xC3 0xA9): the first read leaves an incomplete
    // character pending.
    let events = editor.feed(&[0xc3]);
    assert_eq!(events, []);
    assert_eq!(editor.buffer(), "");
    let events = editor.feed(&[0xa9]);
    assert_eq!(events, vec![Event::Changed]);
    assert_eq!(editor.buffer(), "é");
}

#[test]
fn test_multibyte_characters_move_the_cursor_by_char() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "aé");
    assert_eq!(editor.cursor(), 2);
    editor.feed(b"\x1b[D"); // left: between 'a' and 'é', not on a byte edge
    assert_eq!(editor.cursor(), 1);
    editor.feed(b"\x1b[C"); // right again
    editor.feed(b"\x7f"); // backspace deletes 'é'
    assert_eq!(editor.buffer(), "a");
}

#[test]
fn test_ctrl_w_deletes_the_word_before_the_cursor() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "cargo test --all");
    editor.feed(b"\x17"); // delete "--all"
    assert_eq!(editor.buffer(), "cargo test ");
    assert_eq!(editor.cursor(), 11);
    editor.feed(b"\x17"); // delete the space and "test"
    assert_eq!(editor.buffer(), "cargo ");
    editor.feed(b"\x17");
    assert_eq!(editor.buffer(), "");
    // At the start: nothing to delete, no event.
    let events = editor.feed(b"\x17");
    assert_eq!(events, []);
}

#[test]
fn test_ctrl_w_deletes_at_the_cursor_position() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "one two three");
    // Cursor after "one two": Ctrl-W deletes the word before it, the space
    // included, and the words after the cursor stay.
    editor.feed(b"\x1b[D\x1b[D\x1b[D\x1b[D\x1b[D\x1b[D"); // 13 -> 7
    editor.feed(b"\x17");
    assert_eq!(editor.buffer(), "one  three");
    assert_eq!(editor.cursor(), 4);
}

#[test]
fn test_ctrl_k_kills_to_end_of_line() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "first");
    editor.feed(b"\x1b\r"); // Alt+Enter: multi-line buffer
    type_keys(&mut editor, "second");
    editor.feed(b"\x1b[D\x1b[D\x1b[D"); // into "second"
    editor.feed(b"\x0b"); // Ctrl-K
    assert_eq!(editor.buffer(), "first\nsec");
    assert_eq!(editor.cursor(), 9);
    // At the end of the buffer: no change, no event.
    let events = editor.feed(b"\x0b");
    assert_eq!(events, []);
}

#[test]
fn test_ctrl_u_kills_to_start_of_line() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "first");
    editor.feed(b"\x1b\r");
    type_keys(&mut editor, "second");
    editor.feed(b"\x15"); // Ctrl-U kills the current line only
    assert_eq!(editor.buffer(), "first\n");
    assert_eq!(editor.cursor(), 6);
}

#[test]
fn test_ctrl_a_and_ctrl_e_move_within_the_line() {
    let mut editor = LineEditor::new();
    type_keys(&mut editor, "ab");
    editor.feed(b"\x1b\r"); // Alt+Enter: multi-line buffer
    type_keys(&mut editor, "cd");
    editor.feed(b"\x01"); // Ctrl-A: start of the second line, not the buffer
    assert_eq!(editor.cursor(), 3);
    editor.feed(b"\x05"); // Ctrl-E: end of the second line
    assert_eq!(editor.cursor(), 5);
    // Already at both ends: the moves are no-ops and report no change.
    assert_eq!(editor.feed(b"\x05"), []);
    editor.feed(b"\x01");
    assert_eq!(editor.feed(b"\x01"), []);
    assert_eq!(editor.cursor(), 3);
}

#[test]
fn test_unknown_sequences_are_dropped() {
    let mut editor = LineEditor::new();
    let events = editor.feed(b"\x1bO"); // unknown Alt combination
    assert_eq!(events, []);
    let events = editor.feed(b"\x1b[99Z"); // unknown final byte
    assert_eq!(events, []);
    let events = editor.feed(b"\x02"); // unknown control byte
    assert_eq!(events, []);
    assert_eq!(editor.buffer(), "");
}

#[test]
fn test_escape_followed_by_a_key_is_an_alt_combination() {
    let mut editor = LineEditor::new();
    // Without a timeout the parser cannot tell a lone Escape from Alt+x: the
    // pair is dropped, and the next bytes are plain again.
    let events = editor.feed(b"\x1bx");
    assert_eq!(events, []);
    assert_eq!(editor.buffer(), "");
    let events = editor.feed(b"y");
    assert_eq!(events, vec![Event::Changed]);
    assert_eq!(editor.buffer(), "y");
}
