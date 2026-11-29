# Scope

## Test coverage work — status

Branch `test-coverage-p0`, 22 commits. Tests 54 → 90.

### P0 — model-facing contract and sandbox — DONE

- [x] 1. `handle_tool_call` dispatch errors: invalid JSON args, unknown tool name → `9b6577b`
- [x] 2. `edit_file` errors: bad `edits` shape, no match, ambiguous match, no-op, missing path → `cbfc794`
- [x] 3. `is_inside_root`: symlink out/in of the root, `..` through an existing dir → `4d22db7`
- [x] 4. `shell` timeout kill, non-number timeout, missing/non-string command → `316bb89`
- [x] 5. `read_file` edges: empty file, offset past EOF, last line, `offset: 0`, `limit: 0` → `0ad845f`
- [x] 6. `list_dir` / `grep` argument errors: not a dir, missing path, bad regex, bad glob, missing keys, no match, missing root → `ba599b4`

### P1 — agent loop and provider client — DONE

- [x] 7. `compaction::summarize`: 5 bail branches + happy path → `1925a41`
- [x] 8. `check_status` non-2xx (500, 404), server body kept → `8026100`
- [x] 9. `props()` and `chat_sync()`: request serialization, response shape → `95b89c7`
- [x] 10. `MAX_EXECUTE_LOOP` bail, 201 turns → `4018f25`
- [x] 11. tool-call delta with no `id` → `call_{index}`; no `index` → dropped → `06c9ac6`
- [x] 12. `compact()` → `None`; `auto: false` in `execute`; manual `/compact` works → `1d238a3`
- [x] 13. `Fail to call chat api` and `Stream fail` bails → `406efe2`
- [x] 14. `ReasoningEffort` wire and CLI names (`xhigh`) → `828a6dd`
- [x] 15. `Output::Summary` content; no usage → no report → `c292fc1`
- [x] supporting: fake server moved to `src/test_util.rs` → `b0e875b`

### P2 — DONE (scoped down: no UI state-machine tests, your call)

- [x] 16. `ui::Renderer` / `render` state machine — SKIPPED, over-testing the UI, needs a `Renderer<W: Write>` seam for little value.
- [x] 17. `Ui::new` color logic — SKIPPED, untestable without a seam (stdout is never a terminal under `cargo test`), two-line env check.
- [x] 18. `main.rs` seams: `parse_slash_command` (pins the `/compactor` quirk), `pick_model`, `resolve_settings`, tests in the bin target → `e1f4902`
- [x] free UI tests, no src change: `compaction()` line, `notice()`, `error()` chain format → `247467c`
- [x] tool argument errors, no src change: `write_file` path/content, `read_file` path → `9e0090f`

### Rough edges — FIXED (23 skipped: compaction Summary event, UI-side plumbing)

- [x] 19. `read_file limit: 0` clamped to one line → `d4478fd`
- [x] 20. `edit_file edits: []` rejected with `Missing or invalid 'edits' argument (must be a non-empty array)` → `babad59`
- [x] 21. `edit_file` message now says `must be an array of {oldText, newText}` → `babad59`
- [x] 22. `shell timeout` as numeric string accepted (`"120"` → 120s), non-numeric string is an argument error → `bc417ba`
- [ ] 23. `Output::Summary` is only ever sent with `reason: Agent`. The compaction call records tokens in the ledger but emits no Summary event, so its cost never shows in a per-call token line. SKIPPED: needs an event-sender parameter on `compact()` (public API change).

### Notes, no action

- `schemars` in `Cargo.toml:17` is unused in `src/`.
- `apply_compaction`'s `history.len()` guard is unreachable single-threaded.
- No `tests/` integration target; the fake server lives in `src/test_util.rs`.
- The fake server serves one body per connection: queue exactly as many bodies as requests, or the test hangs.

---

All of 16-23 resolved above. 16, 17 and 23 skipped by your call: no UI state-machine tests.

## User decisions

on the UI side, maybe we're over testing it, what you can do without changing the src code?
