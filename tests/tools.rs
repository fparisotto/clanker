use clanker::llamacpp_client::ChatCompletionTool;
use clanker::tools::{
    TOOL_EDIT_FILE, TOOL_GREP, TOOL_LIST_DIR, TOOL_READ_FILE, TOOL_SHELL, TOOL_WRITE_FILE,
    ToolCallResult, ToolPolicy, handle_tool_call,
};
use pretty_assertions::assert_eq;
use serde_json::{Value, json};
use std::path::Path;
use std::time::{Duration, Instant};

/// Every tool call goes through the public dispatch, the same entry point the
/// agent uses.
async fn call(policy: ToolPolicy, root: &Path, name: &str, args: Value) -> ToolCallResult {
    handle_tool_call(policy, root, name, &args.to_string()).await
}

async fn read_file(path: &Path, limit: Option<u32>, offset: Option<u32>) -> String {
    let mut args = json!({"path": path});
    let obj = args.as_object_mut().expect("object");
    if let Some(limit) = limit {
        obj.insert("limit".to_owned(), json!(limit));
    }
    if let Some(offset) = offset {
        obj.insert("offset".to_owned(), json!(offset));
    }
    call(ToolPolicy::ReadWrite, Path::new("/"), TOOL_READ_FILE, args)
        .await
        .expect("read file")
}

fn grep_args(root: &Path) -> Value {
    json!({"root": root.display().to_string(), "glob": "**/*.txt", "regex": "needle"})
}

#[tokio::test]
async fn test_tool_call_edit_file() -> anyhow::Result<()> {
    let content = r#"
for i in range(1, 101):
    if i % 3 == 0 and i % 5 == 0:
        print("FizBuz")
    elif i % 3 == 0:
        print("Fizz")
    elif i % 5 == 0:
        print("Buzz")
    else:
        print(i)
"#;
    let tempdir = tempfile::tempdir()?;
    let target = tempdir.path().join("target.txt");
    tokio::fs::write(&target, content).await?;

    let args = json!({"path": target, "edits": [{"oldText": "FizBuz", "newText": "FizzBuzz"}]});
    let result = call(ToolPolicy::ReadWrite, tempdir.path(), TOOL_EDIT_FILE, args)
        .await
        .expect("edit");
    assert_eq!(
        result,
        format!("Successfully replaced 1 block(s) in {}", target.display())
    );

    let expected = r#"
for i in range(1, 101):
    if i % 3 == 0 and i % 5 == 0:
        print("FizzBuzz")
    elif i % 3 == 0:
        print("Fizz")
    elif i % 5 == 0:
        print("Buzz")
    else:
        print(i)
"#;
    let content = tokio::fs::read_to_string(target).await?;
    assert_eq!(expected, content);

    Ok(())
}

#[tokio::test]
async fn test_tool_call_list_dir() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    tokio::fs::write(tempdir.path().join("file1.txt"), "echo").await?;
    tokio::fs::write(tempdir.path().join("file2.txt"), "echo").await?;

    let args = json!({"path": tempdir.path()});
    let result = call(ToolPolicy::ReadWrite, tempdir.path(), TOOL_LIST_DIR, args)
        .await
        .expect("list dir");
    let mut lines: Vec<_> = result.lines().collect();
    lines.sort();
    assert!(lines.len() == 2);
    assert!(lines[0].ends_with("file1.txt"));
    assert!(lines[1].ends_with("file2.txt"));
    Ok(())
}

#[tokio::test]
async fn test_tool_call_read_file() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    let mut content = String::new();
    for i in 0..50 {
        content.push_str(&format!("Line {i}\n"));
    }
    tokio::fs::write(tempdir.path().join("file1.txt"), &content).await?;

    let result = read_file(&tempdir.path().join("file1.txt"), None, None).await;
    let mut lines = result.lines();
    assert_eq!(
        lines.next().unwrap(),
        "[Showing lines 1 - 50 of 50 (End of file)]"
    );
    for i in 0..50 {
        assert_eq!(lines.next().unwrap(), format!("{:4} | Line {i}", i + 1));
    }
    assert_eq!(lines.next(), None);

    let result = read_file(&tempdir.path().join("file1.txt"), Some(10), None).await;
    let mut lines = result.lines();
    assert_eq!(
        lines.next().unwrap(),
        "[Showing lines 1 - 10 of 50 (limit 10). Use offset=11 to continue.]"
    );
    for i in 0..10 {
        assert_eq!(lines.next().unwrap(), format!("{:4} | Line {i}", i + 1));
    }

    let result = read_file(&tempdir.path().join("file1.txt"), None, Some(40)).await;
    let mut lines = result.lines();
    assert_eq!(
        lines.next().unwrap(),
        "[Showing lines 40 - 50 of 50 (End of file)]"
    );
    for i in 39..50 {
        assert_eq!(lines.next().unwrap(), format!("{:4} | Line {i}", i + 1));
    }

    Ok(())
}

#[tokio::test]
async fn test_tool_call_grep() -> anyhow::Result<()> {
    let needle = "needle".to_owned();
    let hay = "hay".to_owned();
    let tempdir = tempfile::tempdir()?;
    tokio::fs::write(tempdir.path().join("root_file.txt"), &needle).await?;
    let dir1 = {
        let path = tempdir.path().join("dir1");
        tokio::fs::create_dir(&path).await?;
        path
    };
    tokio::fs::write(
        dir1.as_path().join("sub_dir.txt"),
        format!("{hay}\n{needle}"),
    )
    .await?;
    let dir12 = {
        let path = dir1.as_path().join("dir12");
        tokio::fs::create_dir(&path).await?;
        path
    };
    tokio::fs::write(dir12.as_path().join("subsub_dir.txt"), &needle).await?;
    let dir2 = {
        let path = tempdir.path().join("dir2");
        tokio::fs::create_dir(&path).await?;
        path
    };
    tokio::fs::write(dir2.as_path().join("other_dir.txt"), &needle).await?;
    tokio::fs::write(dir2.as_path().join("other_file.txt"), &hay).await?;
    let big_file: String = (1..=50)
        .map(|i| {
            if i % 3 == 0 {
                format!("{needle}\n")
            } else {
                format!("{hay}\n")
            }
        })
        .collect();
    tokio::fs::write(tempdir.path().join("big_file.txt"), &big_file).await?;
    tokio::fs::write(tempdir.path().join("non_glob_target.md"), &needle).await?;

    let base_path = tempdir.path().to_str().expect("valid path").to_owned();

    let args = json!({"root": tempdir.path(), "glob": "**/*.txt", "regex": needle});
    let result = call(ToolPolicy::ReadWrite, tempdir.path(), TOOL_GREP, args)
        .await
        .expect("grep");
    // The walker order depends on the file system, so compare the per-file blocks sorted.
    let mut blocks: Vec<&str> = result.split("\n\n").filter(|b| !b.is_empty()).collect();
    blocks.sort();

    let big_file_matches: Vec<String> =
        (3..=48).step_by(3).map(|i| format!("{i}:needle")).collect();
    let mut expected = vec![
        format!("{base_path}/big_file.txt\n{}", big_file_matches.join("\n")),
        format!("{base_path}/dir2/other_dir.txt\n1:needle"),
        format!("{base_path}/dir1/dir12/subsub_dir.txt\n1:needle"),
        format!("{base_path}/dir1/sub_dir.txt\n2:needle"),
        format!("{base_path}/root_file.txt\n1:needle"),
    ];
    expected.sort();
    assert_eq!(blocks, expected);
    Ok(())
}

#[tokio::test]
async fn test_tool_call_grep_reports_read_errors() -> anyhow::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let tempdir = tempfile::tempdir()?;
    let locked = tempdir.path().join("locked.txt");
    tokio::fs::write(&locked, "needle").await?;
    tokio::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).await?;

    let result = call(
        ToolPolicy::ReadWrite,
        tempdir.path(),
        TOOL_GREP,
        grep_args(tempdir.path()),
    )
    .await
    .expect("grep");
    assert!(
        result.starts_with(&format!("Errors:\n{}: ", locked.display())),
        "{result}"
    );
    Ok(())
}

async fn run_edit_file_value(
    content: &str,
    edits: &Value,
) -> anyhow::Result<(ToolCallResult, String)> {
    let tempdir = tempfile::tempdir()?;
    let target = tempdir.path().join("target.txt");
    tokio::fs::write(&target, content).await?;

    let args = json!({"path": target, "edits": edits});
    let result = call(ToolPolicy::ReadWrite, tempdir.path(), TOOL_EDIT_FILE, args).await;
    let new_content = tokio::fs::read_to_string(&target).await?;
    Ok((result, new_content))
}

async fn run_edit_file(
    content: &str,
    edits: &[(&str, &str)],
) -> anyhow::Result<(ToolCallResult, String)> {
    let edits = edits
        .iter()
        .map(|(old, new)| json!({"oldText": old, "newText": new}))
        .collect();
    run_edit_file_value(content, &Value::Array(edits)).await
}

/// Original content, edits as `(oldText, newText)`, expected content.
type EditCase<'a> = (&'a str, &'a [(&'a str, &'a str)], &'a str);

#[tokio::test]
async fn test_tool_call_edit_file_multiple_edits() -> anyhow::Result<()> {
    let cases: [EditCase; 4] = [
        (
            "alpha\nbravo\ncharlie\n",
            &[("alpha", "a"), ("charlie", "c")],
            "a\nbravo\nc\n",
        ),
        (
            "one\ntwo\nthree\n",
            &[("one", "ONE_LONGER"), ("three", "3")],
            "ONE_LONGER\ntwo\n3\n",
        ),
        (
            "héllo world\nfoo bar\n",
            &[("héllo", "x"), ("bar", "baz")],
            "x world\nfoo baz\n",
        ),
        (
            "alpha\nbravo\ncharlie\n",
            &[("charlie", "c"), ("alpha", "a")],
            "a\nbravo\nc\n",
        ),
    ];
    for (content, edits, expected) in cases {
        let (result, new_content) = run_edit_file(content, edits).await?;
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(new_content, expected);
    }
    Ok(())
}

#[tokio::test]
async fn test_tool_call_edit_file_overlap() -> anyhow::Result<()> {
    let content = "aaa bbb ccc\n";
    let (result, new_content) =
        run_edit_file(content, &[("bbb ccc", "Y"), ("aaa bbb", "X")]).await?;
    let err = result.expect_err("overlap");
    assert!(err.contains("edits[1] and edits[0] overlap"), "{err}");
    assert_eq!(new_content, content);
    Ok(())
}

#[tokio::test]
async fn test_tool_call_edit_file_rejects_bad_edits() -> anyhow::Result<()> {
    // Shapes the model sends that must come back as an actionable message.
    let cases = [
        (json!("alpha"), "Missing or invalid 'edits'"),
        (json!([{"oldText": "alpha"}]), "Missing or invalid 'edits'"),
        (
            json!([]),
            "Missing or invalid 'edits' argument (must be a non-empty array)",
        ),
        (
            json!([{"oldText": "zzz", "newText": "x"}]),
            "No match found in file content for target zzz",
        ),
        (
            json!([{"oldText": "alpha", "newText": "alpha"}]),
            "No changes after edits",
        ),
    ];
    for (edits, expected) in cases {
        let (result, new_content) = run_edit_file_value("alpha\nbravo\n", &edits).await?;
        let err = result.expect_err("bad edits");
        assert!(err.starts_with(expected), "{edits}: {err}");
        assert_eq!(new_content, "alpha\nbravo\n");
    }
    Ok(())
}

#[tokio::test]
async fn test_tool_call_edit_file_ambiguous_match() -> anyhow::Result<()> {
    let (result, new_content) = run_edit_file("alpha\nalpha\n", &[("alpha", "a")]).await?;
    let err = result.expect_err("ambiguous");
    assert_eq!(
        err,
        "More than one match for text 'alpha', refine your 'oldText' target"
    );
    assert_eq!(new_content, "alpha\nalpha\n");
    Ok(())
}

#[tokio::test]
async fn test_tool_call_edit_file_requires_path() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let args = json!({"edits": [{"oldText": "a", "newText": "b"}]});
    let err = call(ToolPolicy::ReadWrite, root.path(), TOOL_EDIT_FILE, args)
        .await
        .expect_err("missing path");
    assert_eq!(err, "Missing or invalid 'path' argument (must be a string)");
    Ok(())
}

#[test]
fn test_shell_tool_default_timeout() {
    let shell = ToolPolicy::ReadWrite
        .schemas()
        .into_iter()
        .find(|tool| {
            matches!(tool, ChatCompletionTool::Function { function } if function.name == TOOL_SHELL)
        })
        .expect("shell tool");
    let ChatCompletionTool::Function { function } = shell else {
        unreachable!("the shell tool is a function tool")
    };
    assert!(function.description.contains("killed after 120 seconds"));
    assert!(!function.description.contains("${"));
}

#[tokio::test]
async fn test_tool_call_write_file_new_path() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    let target = tempdir.path().join("new_dir").join("new_file.txt");

    let args = json!({"path": target, "content": "hello"});
    let result = call(ToolPolicy::ReadWrite, tempdir.path(), TOOL_WRITE_FILE, args)
        .await
        .expect("write file");
    assert_eq!(
        result,
        format!("Successfully wrote 5 bytes to {}", target.display())
    );
    assert_eq!(tokio::fs::read_to_string(&target).await?, "hello");

    let outside = tempfile::tempdir()?;
    let outside_target = outside.path().join("outside.txt");
    let args = json!({"path": outside_target, "content": "hello"});
    assert!(
        call(ToolPolicy::ReadWrite, tempdir.path(), TOOL_WRITE_FILE, args)
            .await
            .is_err()
    );
    assert!(!tokio::fs::try_exists(&outside_target).await?);

    let escape = tempdir.path().join("missing/../../escape.txt");
    let args = json!({"path": escape, "content": "hello"});
    // The ancestor `missing` does not exist, so the write itself fails here. The resolved
    // check is covered by test_tool_call_write_file_refuses_parent_escape.
    assert!(
        call(ToolPolicy::ReadWrite, tempdir.path(), TOOL_WRITE_FILE, args)
            .await
            .is_err()
    );
    Ok(())
}

#[tokio::test]
async fn test_tool_call_write_file_refuses_parent_escape() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let inner = root.path().join("a");
    tokio::fs::create_dir(&inner).await?;

    // An existing intermediate directory: the '..' tail resolves outside the root.
    let escape = root.path().join("a/../../escape.txt");
    let args = json!({"path": escape, "content": "x"});
    let err = call(ToolPolicy::ReadWrite, root.path(), TOOL_WRITE_FILE, args)
        .await
        .expect_err("parent escape");
    assert!(err.contains("is not a child of root dir"), "{err}");
    let resolved = tokio::fs::canonicalize(root.path())
        .await?
        .parent()
        .expect("root parent")
        .join("escape.txt");
    assert!(!tokio::fs::try_exists(&resolved).await?);

    // The same shape, staying inside the root, is the normal case.
    let args = json!({"path": inner.join("../b/ok.txt"), "content": "x"});
    call(ToolPolicy::ReadWrite, root.path(), TOOL_WRITE_FILE, args)
        .await
        .expect("inside root");
    assert_eq!(
        tokio::fs::read_to_string(root.path().join("b/ok.txt")).await?,
        "x"
    );
    Ok(())
}

#[tokio::test]
async fn test_tool_call_write_file_refuses_symlink_escape() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let outside = tempfile::tempdir()?;
    let inner = root.path().join("inner");
    tokio::fs::create_dir(&inner).await?;
    std::os::unix::fs::symlink(outside.path(), root.path().join("link"))?;
    std::os::unix::fs::symlink(&inner, root.path().join("inner_link"))?;

    // `root/link` points outside: canonicalize follows it, so the write is refused.
    let args = json!({"path": root.path().join("link/x.txt"), "content": "x"});
    let err = call(ToolPolicy::ReadWrite, root.path(), TOOL_WRITE_FILE, args)
        .await
        .expect_err("symlink escape");
    assert!(err.contains("is not a child of root dir"), "{err}");
    assert!(!tokio::fs::try_exists(outside.path().join("x.txt")).await?);

    // A link that stays inside the root is a normal write.
    let args = json!({"path": root.path().join("inner_link/ok.txt"), "content": "x"});
    call(ToolPolicy::ReadWrite, root.path(), TOOL_WRITE_FILE, args)
        .await
        .expect("inside link");
    assert_eq!(tokio::fs::read_to_string(inner.join("ok.txt")).await?, "x");
    Ok(())
}

#[tokio::test]
async fn test_tool_call_read_file_over_byte_limit() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    let path = tempdir.path().join("big.txt");
    let line = "x".repeat(99);
    tokio::fs::write(&path, format!("{line}\n").repeat(1000)).await?;

    let result = read_file(&path, None, None).await;
    let mut lines = result.lines();
    // 99 bytes per line: the 50 KiB limit is crossed on line 518.
    assert_eq!(
        lines.next().unwrap(),
        "[Showing lines 1 - 518 of 1000 (limit 518). Use offset=519 to continue.]"
    );
    for i in 1..=518 {
        assert_eq!(lines.next().unwrap(), format!("{i:4} | {line}"));
    }
    assert_eq!(lines.next(), None);
    Ok(())
}

#[tokio::test]
async fn test_tool_call_read_file_empty_and_out_of_range() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    let empty = tempdir.path().join("empty.txt");
    tokio::fs::write(&empty, "").await?;
    assert_eq!(read_file(&empty, None, None).await, "(File is empty)");

    let file = tempdir.path().join("file.txt");
    tokio::fs::write(&file, "one\ntwo\nthree\n").await?;
    assert_eq!(
        read_file(&file, None, Some(4)).await,
        "(Offset 4 is beyond end of file. Total lines: 3)"
    );
    // The last line is a valid offset.
    assert_eq!(
        read_file(&file, None, Some(3)).await,
        "[Showing lines 3 - 3 of 3 (End of file)]\n   3 | three\n"
    );
    // offset 0 is clamped to the first line.
    assert_eq!(
        read_file(&file, Some(1), Some(0)).await,
        "[Showing lines 1 - 1 of 3 (limit 1). Use offset=2 to continue.]\n   1 | one\n"
    );
    // limit 0 is clamped to one line.
    assert_eq!(
        read_file(&file, Some(0), None).await,
        "[Showing lines 1 - 1 of 3 (limit 1). Use offset=2 to continue.]\n   1 | one\n"
    );
    Ok(())
}

#[tokio::test]
async fn test_tool_call_write_file_argument_errors() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;

    let err = call(
        ToolPolicy::ReadWrite,
        root.path(),
        TOOL_WRITE_FILE,
        json!({}),
    )
    .await
    .expect_err("missing path");
    assert_eq!(err, "Missing or invalid 'path' argument (must be a string)");

    let path = root.path().join("f.txt");
    let err = call(
        ToolPolicy::ReadWrite,
        root.path(),
        TOOL_WRITE_FILE,
        json!({"path": path}),
    )
    .await
    .expect_err("missing content");
    assert_eq!(
        err,
        "Missing or invalid 'content' argument (must be a string)"
    );

    // A content the model sent as a number is the same error.
    let err = call(
        ToolPolicy::ReadWrite,
        root.path(),
        TOOL_WRITE_FILE,
        json!({"path": path, "content": 7}),
    )
    .await
    .expect_err("content not a string");
    assert_eq!(
        err,
        "Missing or invalid 'content' argument (must be a string)"
    );
    assert!(!tokio::fs::try_exists(root.path().join("f.txt")).await?);
    Ok(())
}

#[tokio::test]
async fn test_tool_call_read_file_requires_path() -> anyhow::Result<()> {
    let err = call(
        ToolPolicy::ReadWrite,
        Path::new("/"),
        TOOL_READ_FILE,
        json!({}),
    )
    .await
    .expect_err("missing path");
    assert_eq!(err, "Missing or invalid 'path' argument (must be a string)");

    let err = call(
        ToolPolicy::ReadWrite,
        Path::new("/"),
        TOOL_READ_FILE,
        json!({"path": 7}),
    )
    .await
    .expect_err("path not a string");
    assert_eq!(err, "Missing or invalid 'path' argument (must be a string)");
    Ok(())
}

#[tokio::test]
async fn test_tool_call_shell_failure_output() -> anyhow::Result<()> {
    let args = json!({"command": "echo out; echo err >&2; exit 3"});
    let err = call(ToolPolicy::ReadWrite, Path::new("/"), TOOL_SHELL, args)
        .await
        .expect_err("command fails");
    assert!(err.contains("exit status: 3"), "{err}");
    assert!(err.contains("STDOUT:\nout\n"), "{err}");
    assert!(err.contains("STDERR:\nerr\n"), "{err}");
    Ok(())
}

#[tokio::test]
async fn test_tool_call_shell_truncates_output() -> anyhow::Result<()> {
    let args = json!({"command": "seq 1 1000"});
    let output = call(ToolPolicy::ReadWrite, Path::new("/"), TOOL_SHELL, args)
        .await
        .expect("command succeeds");
    assert!(
        output.contains("[Output truncated: showing the last 500 of 1000 lines]\n501\n"),
        "{output}"
    );
    assert!(output.contains("\n1000\n"), "{output}");
    assert!(!output.contains("\n500\n"), "{output}");
    Ok(())
}

#[tokio::test]
async fn test_tool_call_shell_timeout_kills_command() -> anyhow::Result<()> {
    let args = json!({"command": "sleep 5", "timeout": 1});
    let start = Instant::now();
    let err = call(ToolPolicy::ReadWrite, Path::new("/"), TOOL_SHELL, args)
        .await
        .expect_err("timeout");
    assert!(err.contains("and was killed"), "{err}");
    // The child is killed on the timeout, it is not waited out.
    assert!(
        start.elapsed() < Duration::from_secs(4),
        "{:?}",
        start.elapsed()
    );
    Ok(())
}

#[tokio::test]
async fn test_tool_call_shell_timeout_string() -> anyhow::Result<()> {
    // A timeout the model sent as a numeric string is accepted.
    let args = json!({"command": "sleep 0.2", "timeout": "5"});
    call(ToolPolicy::ReadWrite, Path::new("/"), TOOL_SHELL, args)
        .await
        .expect("numeric string timeout");

    // A non-numeric string is an argument error, not a silent default.
    let args = json!({"command": "sleep 1", "timeout": "soon"});
    let err = call(ToolPolicy::ReadWrite, Path::new("/"), TOOL_SHELL, args)
        .await
        .expect_err("bad timeout");
    assert_eq!(
        err,
        "Missing or invalid 'timeout' argument (must be a number of seconds), got \"soon\""
    );
    Ok(())
}

#[tokio::test]
async fn test_tool_call_shell_requires_command() -> anyhow::Result<()> {
    for command in [Value::Null, Value::Number(7.into())] {
        let args = json!({"command": command});
        let err = call(ToolPolicy::ReadWrite, Path::new("/"), TOOL_SHELL, args)
            .await
            .expect_err("no command");
        assert_eq!(
            err,
            "Missing or invalid 'command' argument (must be a string)"
        );
    }
    let err = call(ToolPolicy::ReadWrite, Path::new("/"), TOOL_SHELL, json!({}))
        .await
        .expect_err("missing command");
    assert_eq!(
        err,
        "Missing or invalid 'command' argument (must be a string)"
    );
    Ok(())
}

#[tokio::test]
async fn test_tool_call_list_dir_errors() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    let root = tempdir.path();
    let file = root.join("file.txt");
    tokio::fs::write(&file, "x").await?;

    let err = call(
        ToolPolicy::ReadWrite,
        root,
        TOOL_LIST_DIR,
        json!({"path": file}),
    )
    .await
    .expect_err("not a dir");
    assert_eq!(err, format!("Not a directory: {}", file.display()));

    let missing = root.join("missing");
    let err = call(
        ToolPolicy::ReadWrite,
        root,
        TOOL_LIST_DIR,
        json!({"path": missing}),
    )
    .await
    .expect_err("missing dir");
    assert!(
        err.starts_with(&format!(
            "Unable to list dir, path: {}, error: ",
            missing.display()
        )),
        "{err}"
    );

    let err = call(ToolPolicy::ReadWrite, root, TOOL_LIST_DIR, json!({}))
        .await
        .expect_err("no path");
    assert_eq!(err, "Missing or invalid 'path' argument (must be a string)");

    // An empty directory is a result, not an error.
    let empty = root.join("empty");
    tokio::fs::create_dir(&empty).await?;
    assert_eq!(
        call(
            ToolPolicy::ReadWrite,
            root,
            TOOL_LIST_DIR,
            json!({"path": empty})
        )
        .await
        .expect("empty dir"),
        "(Directory is empty)\n"
    );
    Ok(())
}

#[tokio::test]
async fn test_tool_call_grep_argument_errors() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    let root = tempdir.path();

    let mut args = grep_args(root).as_object_mut().expect("object").clone();
    args.insert("regex".to_owned(), json!("("));
    let err = call(ToolPolicy::ReadWrite, root, TOOL_GREP, Value::Object(args))
        .await
        .expect_err("bad regex");
    assert!(err.starts_with("Invalid regex, error: "), "{err}");

    let mut args = grep_args(root).as_object_mut().expect("object").clone();
    args.insert("glob".to_owned(), json!("**/[a-z"));
    let err = call(ToolPolicy::ReadWrite, root, TOOL_GREP, Value::Object(args))
        .await
        .expect_err("bad glob");
    assert!(err.starts_with("Invalid glob, error: "), "{err}");

    for key in ["root", "glob", "regex"] {
        let mut args = grep_args(root).as_object_mut().expect("object").clone();
        args.remove(key);
        let err = call(ToolPolicy::ReadWrite, root, TOOL_GREP, Value::Object(args))
            .await
            .expect_err("missing arg");
        assert_eq!(
            err,
            format!("Missing or invalid '{key}' argument (must be a string)")
        );
    }

    // No match is an empty result, not an error.
    let mut args = grep_args(root).as_object_mut().expect("object").clone();
    args.insert("regex".to_owned(), json!("nothing-here"));
    assert_eq!(
        call(ToolPolicy::ReadWrite, root, TOOL_GREP, Value::Object(args))
            .await
            .expect("grep"),
        ""
    );

    // A root that does not exist is reported in the result, the call succeeds.
    let missing = root.join("missing");
    let result = call(ToolPolicy::ReadWrite, root, TOOL_GREP, grep_args(&missing))
        .await
        .expect("grep");
    assert!(result.starts_with("Errors:\n"), "{result}");
    Ok(())
}

#[tokio::test]
async fn test_tool_call_grep_match_limit() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    let many: String = (0..300).map(|_| "needle\n").collect();
    tokio::fs::write(tempdir.path().join("many.txt"), many).await?;

    let result = call(
        ToolPolicy::ReadWrite,
        tempdir.path(),
        TOOL_GREP,
        grep_args(tempdir.path()),
    )
    .await
    .expect("grep");
    assert_eq!(
        result.lines().filter(|l| l.ends_with(":needle")).count(),
        200
    );
    assert!(
        result.ends_with("[Search stopped after 200 matches. Refine the regex or the glob.]\n"),
        "{result}"
    );
    Ok(())
}

#[tokio::test]
async fn test_tool_call_grep_cuts_long_lines() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    let long = format!("needle{}", "é".repeat(1000));
    tokio::fs::write(tempdir.path().join("long.txt"), &long).await?;

    let result = call(
        ToolPolicy::ReadWrite,
        tempdir.path(),
        TOOL_GREP,
        grep_args(tempdir.path()),
    )
    .await
    .expect("grep");
    let expected: String = long.chars().take(500).collect();
    assert!(
        result.contains(&format!("1:{expected} [line cut]\n")),
        "{result}"
    );
    Ok(())
}

#[tokio::test]
async fn test_tool_call_list_dir_filters() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    let root = tempdir.path();
    tokio::fs::write(root.join(".gitignore"), "target/\n").await?;
    tokio::fs::write(root.join(".envrc"), "").await?;
    tokio::fs::write(root.join("b.txt"), "").await?;
    tokio::fs::write(root.join("a.txt"), "").await?;
    for dir in [".git", "target", "src"] {
        tokio::fs::create_dir(root.join(dir)).await?;
    }

    let result = call(
        ToolPolicy::ReadWrite,
        root,
        TOOL_LIST_DIR,
        json!({"path": root}),
    )
    .await
    .expect("list dir");
    let prefix = format!("{}/", root.display());
    let names: Vec<_> = result
        .lines()
        .map(|l| l.strip_prefix(&prefix).unwrap_or(l))
        .collect();
    assert_eq!(names, [".envrc", ".gitignore", "a.txt", "b.txt", "src/"]);
    Ok(())
}

#[tokio::test]
async fn test_tool_call_read_file_binary() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    for (name, bytes) in [
        ("nul.bin", b"abc\0def".as_slice()),
        ("latin1.txt", b"caf\xe9".as_slice()),
    ] {
        let path = tempdir.path().join(name);
        tokio::fs::write(&path, bytes).await?;
        let err = call(
            ToolPolicy::ReadWrite,
            Path::new("/"),
            TOOL_READ_FILE,
            json!({"path": path}),
        )
        .await
        .expect_err("binary");
        assert!(err.starts_with("File is not UTF-8 text"), "{err}");
    }
    Ok(())
}

fn tool_names(policy: ToolPolicy) -> Vec<String> {
    policy
        .schemas()
        .iter()
        .map(|tool| match tool {
            ChatCompletionTool::Function { function } => function.name.clone(),
            ChatCompletionTool::Custom { name, .. } => name.clone(),
        })
        .collect()
}

#[test]
fn test_tool_policy_schemas() {
    assert_eq!(
        tool_names(ToolPolicy::ReadOnly),
        [TOOL_READ_FILE, TOOL_LIST_DIR, TOOL_GREP]
    );
    assert_eq!(
        tool_names(ToolPolicy::ReadWrite),
        [
            TOOL_READ_FILE,
            TOOL_LIST_DIR,
            TOOL_GREP,
            TOOL_WRITE_FILE,
            TOOL_EDIT_FILE,
            TOOL_SHELL
        ]
    );
    assert!(ToolPolicy::ReadOnly.allows(TOOL_READ_FILE));
    assert!(ToolPolicy::ReadOnly.allows(TOOL_LIST_DIR));
    assert!(ToolPolicy::ReadOnly.allows(TOOL_GREP));
    assert!(!ToolPolicy::ReadOnly.allows(TOOL_SHELL));
    assert!(!ToolPolicy::ReadOnly.allows(TOOL_WRITE_FILE));
    assert!(!ToolPolicy::ReadOnly.allows(TOOL_EDIT_FILE));
    assert!(ToolPolicy::ReadWrite.allows(TOOL_SHELL));
}

#[tokio::test]
async fn test_read_only_dispatch_refuses_write_tools() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let target = root.path().join("target.txt");
    let cases = [
        (TOOL_SHELL, r#"{"command":"echo hi"}"#.to_owned()),
        (
            TOOL_WRITE_FILE,
            json!({"path": target, "content": "x"}).to_string(),
        ),
        (
            TOOL_EDIT_FILE,
            json!({
                "path": target,
                "edits": [{"oldText": "a", "newText": "b"}]
            })
            .to_string(),
        ),
    ];
    for (name, args) in cases {
        let err = handle_tool_call(ToolPolicy::ReadOnly, root.path(), name, &args)
            .await
            .expect_err("refused");
        assert!(err.contains("not permitted"), "{err}");
    }
    assert!(!tokio::fs::try_exists(&target).await?);
    Ok(())
}

#[tokio::test]
async fn test_handle_tool_call_rejects_invalid_args() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    // The model reads the parse error as the tool result, so it must name the tool.
    for args in ["", "not json", "\"echo hi\"", "[1,2]", r#"{"command":}"#] {
        let err = handle_tool_call(ToolPolicy::ReadWrite, root.path(), TOOL_SHELL, args)
            .await
            .expect_err("invalid args");
        assert!(
            err.starts_with("Invalid args for 'shell' tool, error: "),
            "{args}: {err}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_handle_tool_call_rejects_unknown_tool() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    // A name outside the tool list passes the policy check and reaches the dispatch fallback.
    let err = handle_tool_call(ToolPolicy::ReadWrite, root.path(), "drop_table", "{}")
        .await
        .expect_err("unknown tool");
    assert_eq!(err, "Tool unsupported: drop_table");
    Ok(())
}

#[tokio::test]
async fn test_read_only_reads_outside_root() -> anyhow::Result<()> {
    let outside = tempfile::tempdir()?;
    let outside_file = outside.path().join("needle.txt");
    tokio::fs::write(&outside_file, "needle").await?;

    // Read-only mode restricts writes and commands, not reads: the read tools reach any path.
    let ok = call(
        ToolPolicy::ReadOnly,
        Path::new("/"),
        TOOL_READ_FILE,
        json!({"path": outside_file}),
    )
    .await
    .expect("read file");
    assert!(ok.contains("needle"), "{ok}");

    let ok = call(
        ToolPolicy::ReadOnly,
        Path::new("/"),
        TOOL_LIST_DIR,
        json!({"path": outside.path()}),
    )
    .await
    .expect("list dir");
    assert!(ok.contains("needle.txt"), "{ok}");

    let ok = call(
        ToolPolicy::ReadOnly,
        Path::new("/"),
        TOOL_GREP,
        grep_args(outside.path()),
    )
    .await
    .expect("grep");
    assert!(ok.contains("needle"), "{ok}");
    Ok(())
}
