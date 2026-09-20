use anyhow::Context;
use grep_regex::RegexMatcher;
use grep_searcher::Searcher;
use grep_searcher::sinks::UTF8;
use ignore::WalkBuilder;
use ignore::overrides::OverrideBuilder;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;
use tokio::time::timeout;

use crate::llamacpp_client::{ChatCompletionTool, FunctionTool};

const TOOL_READ_FILE: &str = "read_file";
const TOOL_WRITE_FILE: &str = "write_file";
const TOOL_EDIT_FILE: &str = "edit_file";
const TOOL_LIST_DIR: &str = "list_dir";
const TOOL_GREP: &str = "grep";
const TOOL_SHELL: &str = "shell";

const READ_FILE_MAX_BYTES: usize = 50 * 1024;

pub type ToolCallResult = Result<String, String>;

pub fn all_supported_tools() -> Vec<ChatCompletionTool> {
    vec![
        ChatCompletionTool::Function {
            function: read_file_tool(),
        },
        ChatCompletionTool::Function {
            function: list_dir_tool(),
        },
        ChatCompletionTool::Function {
            function: grep_tool(),
        },
        ChatCompletionTool::Function {
            function: write_file_tool(),
        },
        ChatCompletionTool::Function {
            function: edit_file_tool(),
        },
        ChatCompletionTool::Function {
            function: shell_tool(),
        },
    ]
}

pub async fn handle_tool_call(root_dir: &Path, name: &str, raw_args: &str) -> ToolCallResult {
    let args: HashMap<String, Value> =
        match serde_json::from_str::<HashMap<String, Value>>(raw_args) {
            Ok(args) => args,
            Err(err) => {
                return Err(format!("Invalid args for '{name}' tool, error: {err}"));
            }
        };

    match name {
        TOOL_GREP => tool_call_grep(root_dir, &args).await,
        TOOL_WRITE_FILE => tool_call_write_file(root_dir, &args).await,
        TOOL_LIST_DIR => tool_call_list_dir(root_dir, &args).await,
        TOOL_READ_FILE => tool_call_read_file(root_dir, &args).await,
        TOOL_EDIT_FILE => tool_call_edit_file(root_dir, &args).await,
        TOOL_SHELL => tool_call_shell(&args).await,
        _ => Err(format!("Tool unsupported: {name}")),
    }
}

fn read_file_tool() -> FunctionTool {
    FunctionTool {
        name: TOOL_READ_FILE.to_owned(),
        description: format!(
            "Read the contents of a file. Supports text files. Output is truncated to \
            {READ_FILE_MAX_BYTES} bytes.  Use offset/limit for large files. When you need the full file, continue \
            with offset until complete."
        ),
        parameters: Some(serde_json::json!({
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {
                  "type": "string",
                  "description": "The relative file path from the repository root."
                },
                "offset": {
                  "type": "integer",
                  "description": "The 1-based line number to start reading from. Defaults to 1 if omitted."
                },
                "limit": {
                  "type": "integer",
                  "description": "The maximum number of lines to read. Use to avoid overflowing context on large files."
                }
            }
        })),
        strict: None,
    }
}

fn edit_file_tool() -> FunctionTool {
    FunctionTool {
        name: TOOL_EDIT_FILE.to_owned(),
        description: "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, \
            non-overlapping region of the original file. If two changes affect the same block or nearby lines, merge \
            them into one  edit instead of emitting overlapping edits. Do not include large unchanged regions just to \
            connect distant changes.".to_owned(),
        parameters: Some(serde_json::json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to edit (relative or absolute)"
                },
                "edits": {
                    "type": "array",
                    "description": "One or more targeted replacements. Each edit is matched against the original file, \
                        not incrementally. Do not include overlapping or nested edits. If two changes touch the same \
                        block or nearby lines, merge them into one edit instead.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "oldText": {
                                "type": "string",
                                "description": "Exact text for one targeted replacement. It must be unique in the \
                                    original file and must not overlap with any other edits[].oldText in the same call."
                            },
                            "newText": {
                                "type": "string",
                                "description": "Replacement text for this targeted edit."
                            }
                        },
                        "required": ["oldText", "newText"]
                    }
                }
            },
            "required": ["path", "edits"]
        })),
        strict: None,
    }
}

fn write_file_tool() -> FunctionTool {
    FunctionTool {
        name: TOOL_WRITE_FILE.to_owned(),
        description:
            "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically \
            creates parent directories.".to_owned(),
        parameters: Some(serde_json::json!({
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {
                  "type": "string",
                  "description": "Path to the file to write (relative or absolute)"
                },
                "content": {
                  "type": "string",
                  "description": "Content to write to the file"
                },
            }
        })),
        strict: None,
    }
}

fn list_dir_tool() -> FunctionTool {
    FunctionTool {
        name: TOOL_LIST_DIR.to_owned(),
        description: "List all files of a directory".to_owned(),
        parameters: Some(serde_json::json!({
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {
                  "type": "string",
                  "description": "The relative directy path from the repository root."
                },
            }
        })),
        strict: None,
    }
}

fn grep_tool() -> FunctionTool {
    FunctionTool {
        name: TOOL_GREP.to_owned(),
        description: "Search for a pattern (regex) in a glob (to filter target files) at a givem root dir, execute \
            deep search by default".to_owned(),
        parameters: Some(serde_json::json!({
            "type": "object",
            "required": ["root", "glob", "regex"],
            "properties": {
                "root": {
                  "type": "string",
                  "description": "Root directory for the search to start"
                },
                "glob": {
                  "type": "string",
                  "description": "Glob pattern to filter target files",
                },
                "regex": {
                  "type": "string",
                  "description": "Regex pattern to match text to search on"
                },
            }
        })),
        strict: None,
    }
}

fn shell_tool() -> FunctionTool {
    FunctionTool {
        name: TOOL_SHELL.to_owned(),
        description: "Execute a shell command in the current working directory, it uses the default shell of the \
            system or fallsback to 'sh'. Returns stdout and stderr. Output is truncated to last ${DEFAULT_MAX_LINES} \
            lines or ${DEFAULT_MAX_BYTES / 1024}KB (whichever is hit first). If truncated, full output is saved to a \
            temp file. Optionally provide a timeout in seconds.".to_owned(),
        parameters: Some(serde_json::json!({
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {
                  "type": "string",
                  "description": "Shell command to execute"
                },
                "timeout": {
                  "type": "integer",
                  "description": "Timeout in seconds (optional, no default timeout)"
                },
            }
        })),
        strict:None,
    }
}

async fn is_safe(root: &Path, child: &Path) -> anyhow::Result<bool> {
    let canonical_root = tokio::fs::canonicalize(root).await?;
    let canonical_child = tokio::fs::canonicalize(child).await?;
    Ok(canonical_child.starts_with(&canonical_root))
}

// FIXME: implement truncation for output and temp file output (see tool description)
async fn tool_call_shell(args: &HashMap<String, Value>) -> ToolCallResult {
    let command = args
        .get("command")
        .and_then(|v| v.as_str())
        .context("Missing or invalid 'command' argument (must be a string)")
        .map_err(|err| format!("{err}"))?;
    let limit = args.get("timeout").and_then(|v| v.as_u64());
    let shell = std::env::var("SHELL").unwrap_or_else(|_| "sh".to_string());
    let child = Command::new(shell)
        .arg("-c")
        .arg(command)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|err| format!("Failed to spawn command, error: {err}"))?;

    let duration = match limit {
        Some(limit) => Duration::from_secs(limit),
        None => Duration::from_secs(u64::MAX),
    };

    match timeout(duration, child.wait_with_output()).await {
        Ok(Ok(output)) => {
            if output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);
                Ok(format!(
                    "--- SUCCESS ---\n\nSTDOUT:\n{}\n\nSTDERR:\n{}",
                    stdout, stderr
                ))
            } else {
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);
                Err(format!(
                    "--- FAILED (Status: {}) ---\n\nSTDOUT:\n{}\n\nSTDERR:\n{}",
                    output.status, stderr, stdout
                ))
            }
        }
        Ok(Err(e)) => Err(format!("Failed to wait on child: {}", e)),
        Err(_) => Err(format!(
            "Process took longer than {:?} and was killed.",
            duration
        )),
    }
}

async fn tool_call_write_file(root_dir: &Path, args: &HashMap<String, Value>) -> ToolCallResult {
    let path_str = args
        .get("path")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing or invalid 'path' argument (must be a string)".to_string())?;
    let path = std::path::Path::new(path_str);
    if !is_safe(root_dir, path).await.map_err(|err| {
        format!(
            "Fail to check if this path '{}' is safe, all paths should be child of root path '{}', error: {err}",
            path.display(),
            root_dir.display()
        )
    })? {
        return Err(format!("Path '{}' is not a child of root dir '{}', only sub paths are allowed", path.display(), root_dir.display()));
    }
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(parent_dir) = parent {
        tokio::fs::create_dir_all(parent_dir)
            .await
            .map_err(|e| format!("Failed to create parent directories for {path_str}: {e}"))?;
    }
    let content = args
        .get("content")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "Missing or invalid 'content' argument (must be a string)".to_string())?;
    tokio::fs::write(path, content)
        .await
        .map_err(|e| format!("Failed to save content to path {path_str}: {e}"))?;
    Ok(format!(
        "Successfully wrote {} bytes to {path_str}",
        content.len()
    ))
}

async fn tool_call_read_file(root_dir: &Path, args: &HashMap<String, Value>) -> ToolCallResult {
    let limit = args.get("limit").and_then(|v| v.as_u64());
    let offset = args
        .get("offset")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        .max(1);

    let path = args
        .get("path")
        .and_then(|v| v.as_str())
        .map(Path::new)
        .context("Missing or invalid 'path' argument (must be a string)")
        .map_err(|err| format!("{err}"))?;

    if !is_safe(root_dir, path).await.map_err(|err| {
        format!(
            "Fail to check if this path '{}' is safe, all paths should be child of root path '{}', error: {err}",
            path.display(),
            root_dir.display()
        )
    })? {
        return Err(format!("Path '{}' is not a child of root dir '{}', only sub paths are allowed", path.display(), root_dir.display()));
    }

    let content = tokio::fs::read_to_string(&path).await.map_err(|err| {
        format!(
            "Fail to read file content, path: {}, error: {err}",
            path.display()
        )
    })?;
    let total_lines = content.lines().count() as u64;

    if total_lines == 0 {
        return Ok("(File is empty)".to_string());
    }

    if limit.is_none() && args.get("offset").is_none() && content.len() < READ_FILE_MAX_BYTES {
        return Ok(content);
    }

    if offset > total_lines {
        return Ok(format!(
            "(Offset {} is beyond end of file. Total lines: {})",
            offset, total_lines
        ));
    }

    let skip_count = (offset - 1) as usize;
    let take_count = limit.map(|l| l as usize).unwrap_or(usize::MAX);

    let mut formatted_content = String::new();
    let mut actual_read_count = 0;
    let mut output_counter = 0;

    for (i, line) in content
        .lines()
        .skip(skip_count)
        .take(take_count)
        .enumerate()
    {
        let current_line_num = offset + i as u64;
        formatted_content.push_str(&format!("{:4} | {}\n", current_line_num, line));
        actual_read_count += 1;
        output_counter += line.len();
        if output_counter > READ_FILE_MAX_BYTES {
            let start_line = offset;
            let end_line = offset + actual_read_count - 1;
            let next_offset = end_line + 1;
            let output = format!(
                "[Showing lines {start_line} - {end_line} of {total_lines} (limit {}). Use offset={next_offset} to continue.]\n",
                limit.unwrap_or(actual_read_count),
            );
            return Ok(output);
        }
    }

    let start_line = offset;
    let end_line = offset + actual_read_count - 1;
    let next_offset = end_line + 1;

    let mut output = String::new();
    if end_line < total_lines {
        output.push_str(&format!(
            "[Showing lines {start_line} - {end_line} of {total_lines} (limit {}). Use offset={next_offset} to continue.]\n",
            limit.unwrap_or(actual_read_count),
        ));
    } else {
        output.push_str(&format!(
            "[Showing lines {start_line} - {end_line} of {total_lines} (End of file)]\n"
        ));
    }

    output.push_str(&formatted_content);
    Ok(output)
}

async fn tool_call_list_dir(root_dir: &Path, args: &HashMap<String, Value>) -> ToolCallResult {
    let path = args
        .get("path")
        .and_then(|v| v.as_str())
        .map(Path::new)
        .context("Missing or invalid 'path' argument (must be a string)")
        .map_err(|err| format!("{err}"))?;

    if !is_safe(root_dir, path).await.map_err(|err| {
        format!(
            "Fail to check if this path '{}' is safe, all paths should be child of root path '{}', error: {err}",
            path.display(),
            root_dir.display()
        )
    })? {
        return Err(format!("Path '{}' is not a child of root dir '{}', only sub paths are allowed", path.display(), root_dir.display()));
    }

    let mut output = String::new();
    let mut reader = tokio::fs::read_dir(path)
        .await
        .map_err(|err| format!("Unable to list dir, path: {}, error: {err}", path.display()))?;
    while let Some(entry) = reader
        .next_entry()
        .await
        .map_err(|err| format!("Unable to list dir, path: {}, error: {err}", path.display()))?
    {
        let path = entry
            .path()
            .into_string()
            .map_err(|v| format!("Failed to convert to string path: {v:?}"))?;
        output.push_str(&format!("{path}\n"));
    }
    Ok(output)
}

async fn tool_call_grep(root_dir: &Path, args: &HashMap<String, Value>) -> ToolCallResult {
    let root = args
        .get("root")
        .and_then(|v| v.as_str())
        .map(Path::new)
        .context("Missing or invalid 'root' argument (must be a string)")
        .map_err(|err| format!("{err}"))?;
    let glob = args
        .get("glob")
        .and_then(|v| v.as_str())
        .context("Missing or invalid 'glob' argument (must be a string)")
        .map_err(|err| format!("{err}"))?;
    let regex = args
        .get("regex")
        .and_then(|v| v.as_str())
        .context("Missing or invalid 'regex' argument (must be a string)")
        .map_err(|err| format!("{err}"))?;

    if !is_safe(root_dir, root).await.map_err(|err| {
        format!(
            "Fail to check if this path '{}' is safe, all paths should be child of root path '{}', error: {err}",
            root.display(),
            root_dir.display()
        )
    })? {
        return Err(format!("Path '{}' is not a child of root dir '{}', only sub paths are allowed", root.display(), root_dir.display()));
    }
    let matcher = RegexMatcher::new(regex).map_err(|err| format!("Invalid regex, error: {err}"))?;

    let mut override_builder = OverrideBuilder::new(root);
    override_builder
        .add(glob)
        .map_err(|err| format!("Invalid glob, error: {err}"))?;
    let overrides = override_builder
        .build()
        .map_err(|err| format!("Invalid glob, error: {err}"))?;

    let walker = WalkBuilder::new(root)
        .overrides(overrides)
        .hidden(true)
        .git_ignore(true)
        .build();

    let mut searcher = Searcher::new();
    let mut output = String::new();

    for entry_result in walker {
        let entry = match entry_result {
            Ok(entry) => entry,
            Err(_) => continue,
        };
        if entry.file_type().is_some_and(|ft| ft.is_file()) {
            let path = entry.path();
            let mut file_output = String::new();
            let _ = searcher.search_path(
                &matcher,
                path,
                UTF8(|lnum, line| {
                    file_output.push_str(&format!("{lnum}:{}\n", line.trim_end()));
                    Ok(true)
                }),
            );
            if !file_output.is_empty() {
                output.push_str(&format!("{}\n", path.display()));
                output.push_str(&format!("{file_output}\n"));
            }
        }
    }

    Ok(output)
}

async fn tool_call_edit_file(root_dir: &Path, args: &HashMap<String, Value>) -> ToolCallResult {
    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct Edit {
        #[serde(rename = "oldText")]
        old_text: String,
        #[serde(rename = "newText")]
        new_text: String,
    }

    let path = args
        .get("path")
        .and_then(|v| v.as_str())
        .map(Path::new)
        .context("Missing or invalid 'path' argument (must be a string)")
        .map_err(|err| format!("{err}"))?;

    if !is_safe(root_dir, path).await.map_err(|err| {
        format!(
            "Fail to check if this path '{}' is safe, all paths should be child of root path '{}', error: {err}",
            path.display(),
            root_dir.display()
        )
    })? {
        return Err(format!("Path '{}' is not a child of root dir '{}', only sub paths are allowed", path.display(), root_dir.display()));
    }

    let edits: Vec<Edit> = {
        let value = args
            .get("edits")
            .ok_or("Missing or invalid 'edits' argument (must be a string)".to_owned())?;
        serde_json::from_value(value.to_owned()).map_err(|e| {
            format!("Missing or invalid 'edits' argument (must be a string), error:{e}")
        })?
    };

    let old_content = tokio::fs::read_to_string(&path).await.map_err(|e| {
        format!(
            "Could not read file at path: {}, error: {e}",
            path.to_string_lossy()
        )
    })?;

    let mut spans: Vec<(usize, usize, Edit)> = Vec::with_capacity(edits.len());
    for edit in &edits {
        let matches: Vec<_> = old_content.match_indices(&edit.old_text).collect();
        if matches.is_empty() {
            return Err(format!(
                "No match found in file content for target {}",
                edit.old_text
            ));
        }
        if matches.len() > 1 {
            return Err(format!(
                "More than one match for text '{}', refine your 'oldText' target",
                edit.old_text
            ));
        }
        let start = matches[0].0;
        spans.push((start, start + edit.old_text.len(), edit.clone()));
    }

    spans.sort_by_key(|(start, _, _)| *start);
    for i in 1..spans.len() {
        let prev_end = spans[i - 1].1;
        let this_start = spans[i].0;
        if this_start < prev_end {
            return Err(format!(
                "Overlapping edits, edit[{i}], merge them into one edit or target disjoint regions"
            ));
        }
    }

    let mut new_content = old_content.clone();
    for (start, end, edit) in spans.iter().rev() {
        new_content.replace_range(start..end, &edit.new_text);
    }

    if new_content == old_content {
        return Err(
            "No changes after edits been applyied, new and old content are the same".to_owned(),
        );
    }

    tokio::fs::write(&path, new_content).await.map_err(|e| {
        format!(
            "Could not write new content at path: {}, error: {e}",
            path.to_string_lossy()
        )
    })?;
    Ok(format!(
        "Successfully replaced {} block(s) in {}",
        edits.len(),
        path.to_string_lossy()
    ))
}

#[cfg(test)]
mod test {
    use pretty_assertions::assert_eq;
    use std::path::Path;

    use super::*;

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

        let edits = serde_json::Value::Array(vec![serde_json::json!({
            "oldText": "FizBuz".to_owned(),
            "newText": "FizzBuzz".to_owned(),
        })]);

        let mut args = HashMap::new();
        args.insert(
            "path".to_owned(),
            serde_json::Value::String(target.display().to_string()),
        );
        args.insert("edits".to_owned(), edits);
        let result = tool_call_edit_file(tempdir.path(), &args)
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

        let mut args = HashMap::new();
        args.insert(
            "path".to_owned(),
            serde_json::Value::String(tempdir.path().to_str().expect("valid path").to_owned()),
        );
        let result = tool_call_list_dir(tempdir.path(), &args)
            .await
            .expect("list dir");
        let mut lines: Vec<_> = result.lines().collect();
        lines.sort();
        assert!(lines.len() == 2);
        assert!(lines[0].ends_with("file1.txt"));
        assert!(lines[1].ends_with("file2.txt"));
        Ok(())
    }

    async fn execute_tool_call_read_file(
        root_dir: &Path,
        path: &Path,
        limit: Option<u32>,
        offset: Option<u32>,
    ) -> anyhow::Result<String> {
        let mut args = HashMap::new();
        args.insert(
            "path".to_owned(),
            serde_json::Value::String(path.to_str().expect("valid path").to_owned()),
        );
        if let Some(limit) = limit {
            args.insert("limit".to_owned(), serde_json::Value::Number(limit.into()));
        }
        if let Some(offset) = offset {
            args.insert(
                "offset".to_owned(),
                serde_json::Value::Number(offset.into()),
            );
        }
        let result = tool_call_read_file(root_dir, &args)
            .await
            .expect("read file");
        Ok(result)
    }

    #[tokio::test]
    async fn test_tool_call_read_file() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let mut content = String::new();
        for i in 0..50 {
            content.push_str(&format!("Line {i}\n"));
        }
        tokio::fs::write(tempdir.path().join("file1.txt"), &content).await?;

        let result = execute_tool_call_read_file(
            tempdir.path(),
            &tempdir.path().join("file1.txt"),
            None,
            None,
        )
        .await?;
        let lines: Vec<_> = result.lines().collect();
        assert_eq!(lines.len(), 50);
        assert_eq!(result, content);

        let result = execute_tool_call_read_file(
            tempdir.path(),
            &tempdir.path().join("file1.txt"),
            Some(10),
            None,
        )
        .await?;
        let mut lines = result.lines();
        assert_eq!(
            lines.next().unwrap(),
            "[Showing lines 1 - 10 of 50 (limit 10). Use offset=11 to continue.]"
        );
        for i in 0..10 {
            assert_eq!(lines.next().unwrap(), format!("{:4} | Line {i}", i + 1));
        }

        let result = execute_tool_call_read_file(
            tempdir.path(),
            &tempdir.path().join("file1.txt"),
            None,
            Some(40),
        )
        .await?;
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
        let mut big_file = String::new();
        for i in 1..=50 {
            if i % 3 == 0 && i % 5 == 0 {
                big_file.push_str(&format!("{hay}\n{needle}"));
            } else if i % 3 == 0 {
                big_file.push_str(&needle);
            } else if i % 5 == 0 {
                big_file.push_str(&hay);
            } else {
                big_file.push_str(&format!("{}", i))
            }
        }
        tokio::fs::write(tempdir.path().join("big_file.txt"), &needle).await?;
        tokio::fs::write(tempdir.path().join("non_glob_target.md"), &needle).await?;

        let base_path = tempdir.path().to_str().expect("valid path").to_owned();

        let mut args = HashMap::new();
        args.insert(
            "root".to_owned(),
            serde_json::Value::String(tempdir.path().to_str().expect("valid path").to_owned()),
        );
        args.insert(
            "glob".to_owned(),
            serde_json::Value::String("**/*.txt".to_owned()),
        );
        args.insert(
            "regex".to_owned(),
            serde_json::Value::String(needle.clone()),
        );
        let result = tool_call_grep(tempdir.path(), &args).await.expect("grep");
        let lines = result.lines();
        let mut output = String::new();
        for (i, l) in lines.enumerate() {
            output.push_str(&format!("L{i:02}|{l}\n"));
        }
        let expected_output = format!(
            r#"L00|{base_path}/big_file.txt
L01|1:needle
L02|
L03|{base_path}/dir2/other_dir.txt
L04|1:needle
L05|
L06|{base_path}/dir1/dir12/subsub_dir.txt
L07|1:needle
L08|
L09|{base_path}/dir1/sub_dir.txt
L10|2:needle
L11|
L12|{base_path}/root_file.txt
L13|1:needle
L14|
"#
        );
        assert_eq!(output, expected_output);
        Ok(())
    }
}
