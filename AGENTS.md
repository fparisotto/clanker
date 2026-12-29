# Development Rules

## Conversational Style

- Keep answers short and concise.
- No emojis in commits, issues, PR comments, or code.
- Technical prose only. No fluff or cheerful filler text.
- Use clear, simple language. Define unavoidable jargon before you use it.
- Explain non-trivial designs and problems as: problem, concrete example or short trace, then solution. State why the solution is necessary and separate it from optional complexity.
- Prefer concrete behavior and small illustrations over abstract summaries or unexplained lists of changes.
- When the user asks a question, answer it first, before you make edits or run implementation commands.
- When you respond to user feedback or an analysis, say whether you agree or disagree before you say what you changed.

## Code Quality

- Read files in full before wide-ranging changes, before editing files you have not fully inspected, and when asked to investigate or audit. Do not rely on search snippets for broad changes.
- No `unsafe` unless there is no safe alternative. If you use it, document the invariants that make it sound.
- No `unwrap()` or `expect()` outside tests, build scripts, and `main`. Return `Result` and propagate with `?`.
- Do not silence a compiler or clippy diagnostic to avoid the fix. If an `#[allow(...)]` is genuinely necessary, scope it to the smallest item.
- Inline single-call-site helpers by default; one level of indirection costs a jump and buys nothing. Keep one only when inlining would be worse: recursion, naming a multi-step sub-expression, isolating a fallible (`?`) or side-effecting step, or when the item must be `pub` for visibility reasons.
- Keep comments sparse and short. Document public interfaces and subtle nuances only; no commentary that narrates changes or tracks history.
- Read the crate source or `cargo doc` for external API types; do not guess.
- All `use` statements at the top of the module. No `use` inside function bodies.
- Never remove or downgrade code to fix compile errors from outdated deps; upgrade the dep instead.
- Stay inside the edition and the MSRV declared in `Cargo.toml`. Do not use nightly-only features in a stable crate.
- Prefer borrowed parameters (`&str`, `&[T]`) over owned ones.
- Never edit generated files directly. Update the generator, then regenerate.
- All tests live in a crate's `tests/` directory as integration test files. No `#[cfg(test)] mod tests` blocks and no `#[test]` functions in `src/`.
- Always ask before you remove functionality or code that appears intentional.
- Do not preserve backward compatibility unless the user asks for it.

## Code Organization

Every `src/` file follows this layout, top to bottom:

1. Module doc (`//!`): what the file owns and the non-obvious design choices.
2. Imports, three groups separated by a blank line, each sorted alphabetically:
   - stdlib (`std::`, `core::`),
   - inner modules (`crate::`, `super::`, `self::`),
   - external crates.
3. Constants, then types (structs, enums, type aliases), then `impl` blocks.
4. Public functions, then private functions. Public items first within each group; `pub(crate)` and `#[doc(hidden)]` items count as public.
5. Use a `// ---...` banner comment only to separate large sections of a file (for example the tool schemas, the validation, and the dispatch in `tools.rs`).

Comment and doc rules:

- Every public item (struct, enum, function, constant, field that is part of the API) has a doc comment. Say what it is and any invariant a caller must know; do not restate the signature.
- Private items get no descriptive comments. The code is the documentation.
- Comments state why, not what: a constraint, a bug being avoided, a protocol quirk. Delete a comment that only paraphrases the code below it.
- No comments that track history ("renamed from", "was X before") or narrate a change.
- Load-bearing comments stay: for example, the note on `CliOptions` explaining why it has no doc comment (clap uses a flattened `Args` doc comment as the parent command's about) and why boolean flags use `Option<bool>` with `require_equals`.

## Commands

- After code changes (not docs): `cargo fmt --all`, then `cargo clippy --all-targets --all-features` (full output, no tail). Fix all errors and warnings before you commit.
- Never run `cargo build --release` or the full test suite unless the user asks.
- Run specific tests from the workspace root:
  - `cargo test -p <crate> <test_name>`
  - `cargo test -p <crate> --test <integration_test_file>`
  - Add `-- --nocapture` to see test output.
- If you create or modify a test, run it and iterate on the test or the implementation until it passes.
- Tests must not use the network or paid APIs. Use fixtures or a local fake.
- For ad-hoc scripts, write them to a temp file (for example `/tmp`), run them, edit if necessary, and remove them when done. Do not embed multi-line scripts in `bash` commands.
- Never commit unless the user asks.

## Dependency Security

- Treat `Cargo.toml` and `Cargo.lock` changes as reviewed code.
- Before you add a dep, check whether the standard library or an existing dep supplies the function.
- When you update a dep that parses untrusted input (HTTP, TLS, serialization, compression) or the async runtime, you MUST read its changelog for the target version and evaluate the effect on this crate before you apply the update.
- A new dep with a `build.rs` or a proc macro runs code at build time. It requires explicit review; never add one silently.
- Update one dep at a time: `cargo update -p <crate> --precise <version>`. Do not run a bare `cargo update` unless the user asks.
- Verify the lockfile is current with `cargo build --locked` or `cargo test --locked`.
- Run `cargo deny check` or `cargo audit` after any dependency change, when the repo configures them.

## Git

Multiple agent sessions can run in this working directory at the same time, each one modifying different files. Git operations that touch unstaged, staged, or untracked files outside your own changes destroy the work of the other sessions. Follow these rules:

Committing:

- Only commit files YOU changed in THIS session.
- Stage explicit paths (`git add <path1> <path2>`); never `git add -A` or `git add .`.
- Before you commit, run `git status` and make sure you stage only your files.
- Message format: `{feat,fix,docs}[(<crate>)]: <commit message> (optionally multiple lines)`. The message is informative and concise.

Never run (destroys the work of other agents or bypasses checks):

- `git reset --hard`, `git checkout .`, `git clean -fd`, `git stash`, `git add -A`, `git add .`, `git commit --no-verify`.

If rebase conflicts occur:

- Resolve conflicts only in files you modified.
- If a conflict is in a file you did not modify, abort and ask the user.
- Never force push.

## User Override

If the user's instructions conflict with a rule in this document, ask for explicit confirmation before you override it. Only then execute their instructions.
