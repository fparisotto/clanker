//! Integration tests for the `codemode` tool, driven through
//! `handle_tool_call`. The first two tests drive Monty directly: the wiring
//! spike, kept as a regression floor. The limit tests lower `RunLimits` so
//! the limit paths run fast.

use std::path::Path;
use std::time::Duration;

use clanker::codemode::RunLimits;
use clanker::codemode::run;
use clanker::tools::ApprovalGate;
use clanker::tools::Decision;
use clanker::tools::SchemaMode;
use clanker::tools::TOOL_CODEMODE;
use clanker::tools::ToolPolicy;
use clanker::tools::handle_tool_call;
use monty::MontyRun;
use monty::RunProgress;
use monty_types::CollectedStreams;
use monty_types::CompileOptions;
use monty_types::ExtFunctionResult;
use monty_types::MontyObject;
use monty_types::PrintWriter;
use monty_types::ResourceTracker;
use serde_json::json;

/// One codemode call through the public dispatch, yolo gate, standard mode.
async fn codemode(policy: ToolPolicy, root: &Path, code: &str) -> Result<String, String> {
    handle_tool_call(
        policy,
        SchemaMode::Standard,
        root,
        TOOL_CODEMODE,
        &json!({ "code": code }).to_string(),
        &ApprovalGate::yolo(),
    )
    .await
    .map(|output| output.text)
}

/// A fixture file in the root directory.
fn fixture(root: &Path, name: &str, content: &str) {
    std::fs::write(root.join(name), content).unwrap();
}

/// A path as a Python string literal. Nested tools resolve relative paths
/// against the process working directory, so the scripts use absolute paths.
fn py_path(path: &Path) -> String {
    format!("'{}'", path.display())
}

// ---------------------------------------------------------------------------
// The wiring spike: Monty bindings, kept as a regression floor.
// ---------------------------------------------------------------------------

fn start(
    code: &str,
    names: Vec<&str>,
    inputs: Vec<MontyObject>,
) -> (RunProgress, CollectedStreams) {
    let runner = MontyRun::new(
        code.to_owned(),
        "codemode.py",
        names.iter().map(|s| (*s).to_owned()).collect(),
        CompileOptions::default(),
    )
    .expect("script must parse");
    let mut buf = CollectedStreams::default();
    let progress = runner
        .start(
            inputs,
            ResourceTracker::default(),
            PrintWriter::collect_streams(&mut buf),
        )
        .expect("run must start");
    (progress, buf)
}

/// An input-bound `async_function` suspends as a `FunctionCall` without any
/// prelude source, and `resume_eager` settles it.
#[test]
fn input_bound_function_suspends_and_eager_resume_completes() {
    let (progress, _buf) = start(
        "x = await read_file('README.md')\nx.upper()",
        vec!["read_file"],
        vec![MontyObject::async_function("read_file", None)],
    );
    let call = match progress {
        RunProgress::FunctionCall(call) => call,
        other => panic!("expected FunctionCall, got {other:?}"),
    };
    assert_eq!(call.function_name, "read_file");
    assert!(
        call.allow_eager_await,
        "a plain `await tool(...)` must allow eager resolution"
    );
    let args: Vec<String> = call
        .args
        .args()
        .map(|a| a.as_str().unwrap_or_default().to_owned())
        .collect();
    assert_eq!(args, ["README.md"]);

    let done = call
        .resume_eager(Ok(MontyObject::string("hello")), PrintWriter::Disabled)
        .expect("eager resume");
    match done {
        RunProgress::Complete(value) => {
            assert_eq!(value.as_ref().as_str(), Some("HELLO"));
        }
        other => panic!("expected Complete, got {other:?}"),
    }
}

/// `await asyncio.gather(...)` delivers two calls via `resume_pending`, then
/// `ResolveFutures` with both ids pending, then `Complete` after settling.
#[test]
fn gather_suspends_two_calls_and_settles_via_resolve_futures() {
    let (progress, _buf) = start(
        "import asyncio\nresult = await asyncio.gather(read_file('a'), read_file('b'))\nresult",
        vec!["read_file"],
        vec![MontyObject::async_function("read_file", None)],
    );

    let mut call_ids = Vec::new();
    let mut progress = progress;
    for _ in 0..2 {
        progress = match progress {
            RunProgress::FunctionCall(call) => {
                assert_eq!(call.function_name, "read_file");
                call_ids.push(call.call_id);
                call.resume_pending(PrintWriter::Disabled)
                    .expect("resume_pending")
            }
            other => panic!("expected FunctionCall, got {other:?}"),
        };
    }
    assert_eq!(call_ids.len(), 2);

    let waiting = match progress {
        RunProgress::ResolveFutures(state) => state,
        other => panic!("expected ResolveFutures, got {other:?}"),
    };
    let mut pending: Vec<u32> = waiting.pending_call_ids().to_vec();
    pending.sort_unstable();
    let mut recorded: Vec<u32> = call_ids.clone();
    recorded.sort_unstable();
    assert_eq!(pending, recorded, "both calls must be pending");

    let done = waiting
        .resume(
            vec![
                (
                    call_ids[0],
                    ExtFunctionResult::Return(MontyObject::string("A")),
                ),
                (
                    call_ids[1],
                    ExtFunctionResult::Return(MontyObject::string("B")),
                ),
            ],
            PrintWriter::Disabled,
        )
        .expect("settle futures");
    match done {
        RunProgress::Complete(value) => {
            let items = value.as_ref().items().expect("result is a list");
            let texts: Vec<Option<&str>> = items.iter().map(|i| i.as_str()).collect();
            assert_eq!(texts, [Some("A"), Some("B")]);
        }
        other => panic!("expected Complete, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Model-facing tests, through `handle_tool_call`.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn script_calls_read_file_and_prints_a_slice() {
    let root = tempfile::tempdir().unwrap();
    fixture(root.path(), "fixture.txt", "alpha\nbeta\ngamma\n");

    // kwargs reach the tool by name; `limit` keeps the file short.
    let code = format!(
        "text = await read_file(path={}, limit=2)\nprint(text)",
        py_path(&root.path().join("fixture.txt"))
    );
    let result = codemode(ToolPolicy::ReadWrite, root.path(), &code)
        .await
        .expect("script must complete");
    assert!(result.contains("Script completed"), "{result}");
    assert!(result.contains("beta"), "{result}");
    assert!(!result.contains("gamma"), "{result}");
}

#[tokio::test]
async fn script_batches_two_list_dir_calls() {
    let root = tempfile::tempdir().unwrap();
    fixture(root.path(), "one.txt", "1");

    let dir = py_path(root.path());
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        &format!(
            "import asyncio\na, b = await asyncio.gather(list_dir({dir}), list_dir({dir}))\n\
             print(len(a['entries']), len(b['entries']))"
        ),
    )
    .await
    .expect("script must complete");
    assert!(result.contains("Script completed"), "{result}");
    assert!(result.contains("1 1"), "{result}");
}

#[tokio::test]
async fn gathered_read_file_calls_settle_and_return_both_results() {
    let root = tempfile::tempdir().unwrap();
    fixture(root.path(), "one.txt", "content-one");
    fixture(root.path(), "two.txt", "content-two");

    let one = py_path(&root.path().join("one.txt"));
    let two = py_path(&root.path().join("two.txt"));
    // read_file resolves to a dict; the gathered results keep their shape.
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        &format!(
            "import asyncio\na, b = await asyncio.gather(read_file({one}), read_file({two}))\n\
             print(a['lines'][0]['text'], b['lines'][0]['text'])"
        ),
    )
    .await
    .expect("script must complete");
    assert!(result.contains("content-one content-two"), "{result}");
}

#[tokio::test]
async fn read_file_returns_a_structured_dict() {
    let root = tempfile::tempdir().unwrap();
    fixture(root.path(), "fixture.txt", "alpha\nbeta\n");
    let file = py_path(&root.path().join("fixture.txt"));
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        &format!(
            "r = await read_file({file})\nprint(r['total_lines'], len(r['lines']), \
             r['lines'][1]['text'], r['at_eof'], r['total_exact'])"
        ),
    )
    .await
    .expect("script must complete");
    assert!(result.contains("2 2 beta True True"), "{result}");
}

#[tokio::test]
async fn list_dir_returns_a_structured_dict() {
    let root = tempfile::tempdir().unwrap();
    fixture(root.path(), "one.txt", "1");
    std::fs::create_dir(root.path().join("sub")).unwrap();
    let dir = py_path(root.path());
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        &format!("r = await list_dir({dir})\nprint(sorted(e['name'] for e in r['entries']))"),
    )
    .await
    .expect("script must complete");
    assert!(result.contains("['one.txt', 'sub']"), "{result}");
}

#[tokio::test]
async fn bash_inside_a_read_only_script_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let result = codemode(
        ToolPolicy::ReadOnly,
        root.path(),
        "try:\n    await bash('ls')\nexcept RuntimeError as e:\n    print(str(e))",
    )
    .await
    .expect("script must complete");
    assert!(
        result.contains("bash is not available inside a codemode script or in a read-only session"),
        "{result}"
    );
}

#[tokio::test]
async fn nested_bash_runs_and_returns_a_structured_dict() {
    let root = tempfile::tempdir().unwrap();
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        "r = await bash('echo hi')\nprint(r['exit_code'], r['stdout'].strip())",
    )
    .await
    .expect("script must complete");
    assert!(result.contains("0 hi"), "{result}");
}

#[tokio::test]
async fn nested_bash_failure_is_a_value_not_an_exception() {
    let root = tempfile::tempdir().unwrap();
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        "r = await bash('echo out; exit 3')\nprint(r['exit_code'], r['stdout'].strip())",
    )
    .await
    .expect("a failed command is a result, not an exception");
    assert!(result.contains("3 out"), "{result}");
}

#[tokio::test]
async fn nested_bash_blocked_by_the_gate_is_a_catchable_error() {
    let root = tempfile::tempdir().unwrap();
    // The gate answers Block: the command never runs, the script sees the
    // BLOCKED text as an exception.
    let (gate, _asked) = clanker::tools::test_support::gate_answering(vec![Decision::Block]);
    let result = handle_tool_call(
        ToolPolicy::ReadWrite,
        SchemaMode::Standard,
        root.path(),
        TOOL_CODEMODE,
        &json!({ "code": "try:\n    await bash('touch blocked')\nexcept RuntimeError as e:\n    print(str(e))" }).to_string(),
        &gate,
    )
    .await
    .expect("script must complete");
    assert!(
        result.text.contains("Command blocked by the user"),
        "{result:?}"
    );
    assert!(
        !root.path().join("blocked").exists(),
        "the blocked command never runs"
    );
}

#[tokio::test]
async fn write_file_nested_call_returns_a_structured_dict() {
    let root = tempfile::tempdir().unwrap();
    // Nested tools resolve relative paths against the process working
    // directory, so the script uses an absolute path.
    let target = py_path(&root.path().join("out.txt"));
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        &format!("r = await write_file({target}, 'hello')\nprint(r['bytes_written'])"),
    )
    .await
    .expect("script must complete");
    assert!(result.contains("5"), "{result}");
    assert_eq!(
        std::fs::read_to_string(root.path().join("out.txt")).unwrap(),
        "hello"
    );
}

#[tokio::test]
async fn static_bash_commands_are_previewed() {
    // The previewer is a source scan; the agent loop shows its output before
    // the script runs. Dynamic commands are not previewed, the gate checks them.
    let commands = clanker::codemode::preview_bash_commands(
        "a = await bash('echo one')\nb = await bash(\"echo two\")\nc = await bash(variable)\n",
    );
    assert_eq!(commands, ["echo one", "echo two"]);
}

#[tokio::test]
async fn codemode_cannot_nest_itself() {
    let root = tempfile::tempdir().unwrap();
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        "try:\n    await codemode('x = 1')\nexcept RuntimeError as e:\n    print(str(e))",
    )
    .await
    .expect("script must complete");
    assert!(result.contains("codemode cannot call itself"), "{result}");
}

#[tokio::test]
async fn unknown_module_import_raises_inside_the_sandbox() {
    let root = tempfile::tempdir().unwrap();
    let result = codemode(ToolPolicy::ReadWrite, root.path(), "import numpy").await;
    let err = result.expect_err("import must fail");
    assert!(err.contains("Script failed"), "{err}");
    assert!(err.contains("ModuleNotFoundError"), "{err}");
}

#[tokio::test]
async fn filesystem_access_inside_the_sandbox_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        "open('/etc/passwd').read()",
    )
    .await;
    let err = result.expect_err("open must fail");
    assert!(err.contains("Script failed"), "{err}");
    assert!(
        err.contains("not available in the codemode sandbox"),
        "{err}"
    );
}

#[tokio::test]
async fn infinite_loop_hits_the_feed_duration_limit() {
    let root = tempfile::tempdir().unwrap();
    // One second of feed time instead of the production 60, so the limit
    // path runs fast.
    let limits = RunLimits {
        max_feed_duration: Duration::from_secs(1),
        ..RunLimits::default()
    };
    let result = run(
        "while True:\n    pass",
        ToolPolicy::ReadWrite,
        SchemaMode::Standard,
        root.path(),
        &ApprovalGate::yolo(),
        &limits,
    )
    .await;
    let err = result.expect_err("the loop must hit the limit");
    assert!(err.contains("Script failed"), "{err}");
    assert!(err.contains("time limit"), "{err}");
}

#[tokio::test]
async fn runaway_allocation_raises_memory_error_not_a_crash() {
    let root = tempfile::tempdir().unwrap();
    // A terabyte of characters: the soft limit pre-checks the repeat and
    // raises `MemoryError`; the run fails, the process lives.
    let result = codemode(ToolPolicy::ReadWrite, root.path(), "x = 'a' * (10**12)").await;
    let err = result.expect_err("the allocation must fail");
    assert!(err.contains("Script failed"), "{err}");
    assert!(err.contains("MemoryError"), "{err}");
}

#[tokio::test]
async fn suspension_cap_aborts_the_script() {
    let root = tempfile::tempdir().unwrap();
    fixture(root.path(), "fixture.txt", "alpha\n");
    // 250 awaited calls, the cap is 200: the run aborts at the 201st.
    let file = py_path(&root.path().join("fixture.txt"));
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        &format!(
            "total = 0\nfor i in range(250):\n    total += len(await read_file({file}))\nprint(total)"
        ),
    )
    .await;
    let err = result.expect_err("the script must abort at the cap");
    assert!(err.contains("Script failed"), "{err}");
    assert!(
        err.contains("suspension limit reached (200 host calls)"),
        "{err}"
    );
}

#[tokio::test]
async fn output_overflow_spills_to_a_temp_file() {
    let root = tempfile::tempdir().unwrap();
    let result = codemode(ToolPolicy::ReadWrite, root.path(), "print('x' * 2_000_000)")
        .await
        .expect("script must complete");
    assert!(result.contains("[output truncated,"), "{result}");
    // The inline text stays at the output cap, not the full 2 MB: the tool
    // result enters the chat history, so an oversized one overflows the next
    // request. 40 KiB chars plus the head/tail markers and wrapper.
    assert!(result.len() < 100 * 1024, "{}", result.len());
    let marker = result
        .find("full output at ")
        .expect("the result names the spill path");
    let path_text: String = result[marker + "full output at ".len()..]
        .trim_end_matches(']')
        .trim_end()
        .trim_end_matches('\n')
        .chars()
        .take_while(|c| *c != '\n')
        .collect();
    let path = Path::new(&path_text);
    let spilled = std::fs::read_to_string(path).expect("the spill file exists");
    assert!(spilled.len() >= 2_000_000, "{}", spilled.len());
    assert!(spilled.contains("<console_output>"), "{spilled:?}");
    std::fs::remove_file(path).unwrap();
}

#[tokio::test]
async fn failed_script_keeps_partial_output_and_the_call_summary() {
    let root = tempfile::tempdir().unwrap();
    fixture(root.path(), "one.txt", "1");
    let dir = py_path(root.path());
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        &format!("print('before')\nawait list_dir({dir})\nraise ValueError('boom')"),
    )
    .await;
    let err = result.expect_err("the script must fail");
    assert!(err.contains("Script failed"), "{err}");
    assert!(err.contains("ValueError: boom"), "{err}");
    assert!(err.contains("<console_output>\nbefore"), "{err}");
    assert!(
        err.contains("Tool calls made before the failure: list_dir(1 args)"),
        "{err}"
    );
}

#[tokio::test]
async fn write_file_nested_call_is_refused_under_read_only() {
    let root = tempfile::tempdir().unwrap();
    let result = codemode(
        ToolPolicy::ReadOnly,
        root.path(),
        "try:\n    await write_file('out.txt', 'x')\nexcept RuntimeError as e:\n    print(str(e))",
    )
    .await
    .expect("script must complete");
    assert!(
        result.contains("not permitted in this session (read-only mode)"),
        "{result}"
    );
    assert!(
        !root.path().join("out.txt").exists(),
        "the file must not be written"
    );
}

#[tokio::test]
async fn schema_errors_from_nested_calls_are_catchable_exceptions() {
    let root = tempfile::tempdir().unwrap();
    fixture(root.path(), "fixture.txt", "alpha\n");
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        "try:\n    await read_file()\nexcept RuntimeError as e:\n    print(str(e))",
    )
    .await
    .expect("script must complete");
    assert!(
        result.contains("Invalid arguments for tool 'read_file'"),
        "{result}"
    );
}

#[tokio::test]
async fn edit_file_accepts_tuples_and_converts_them() {
    let root = tempfile::tempdir().unwrap();
    fixture(root.path(), "fixture.txt", "hello world\n");
    let file = py_path(&root.path().join("fixture.txt"));
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        &format!(
            "r = await edit_file({file}, [('hello', 'hello there')])\nprint(r['blocks_replaced'])\n\
             print(await read_file({file}))"
        ),
    )
    .await
    .expect("script must complete");
    assert!(result.contains("1"), "{result}");
    assert!(result.contains("hello there"), "{result}");
}

#[tokio::test]
async fn edit_file_rejects_non_tuple_edits_before_dispatch() {
    let root = tempfile::tempdir().unwrap();
    fixture(root.path(), "fixture.txt", "alpha\n");
    let file = py_path(&root.path().join("fixture.txt"));
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        &format!(
            "try:\n    await edit_file({file}, ['nope'])\nexcept TypeError as e:\n    print(str(e))"
        ),
    )
    .await
    .expect("script must complete");
    assert!(
        result.contains("edits[0] is not a (oldText, newText) tuple"),
        "{result}"
    );
}

#[tokio::test]
async fn all_tools_lists_the_advertised_tools() {
    let root = tempfile::tempdir().unwrap();
    let result = codemode(
        ToolPolicy::ReadWrite,
        root.path(),
        "print(len(ALL_TOOLS))\nprint([t['name'] for t in ALL_TOOLS])",
    )
    .await
    .expect("script must complete");
    assert!(result.contains("7"), "{result}");
    for name in [
        "read_file",
        "list_dir",
        "grep",
        "write_file",
        "edit_file",
        "bash",
        "codemode",
    ] {
        assert!(result.contains(name), "{result}");
    }
}

#[tokio::test]
async fn final_value_comes_back_when_the_script_returns_one() {
    let root = tempfile::tempdir().unwrap();
    let result = codemode(ToolPolicy::ReadWrite, root.path(), "40 + 2").await;
    let output = result.expect("script must complete");
    assert!(output.contains("42"), "{output}");

    // A script that ends without a value has no result section.
    let result = codemode(ToolPolicy::ReadWrite, root.path(), "x = 1").await;
    let output = result.expect("script must complete");
    assert!(output.ends_with("Output:\n"), "{output:?}");
}
