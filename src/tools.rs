use std::process::Stdio;
use std::time::Duration;

use anyhow::Context;

use grep_regex::RegexMatcher;
use grep_searcher::Searcher;
use grep_searcher::sinks::UTF8;
use ignore::WalkBuilder;
use ignore::overrides::OverrideBuilder;
use serde::{Deserialize, Serialize};
use tokio::process::Command;
use tokio::time::timeout;

use crate::ollama_client::{ChatMessage, Tool, ToolCall, ToolFunction, ToolType};

const TOOL_READ_FILE: &str = "read_file";
const TOOL_WRITE_FILE: &str = "write_file";
const TOOL_EDIT_FILE: &str = "edit_file";
const TOOL_LIST_DIR: &str = "list_dir";
const TOOL_GREP: &str = "grep";
const TOOL_BASH: &str = "bash";

const READ_FILE_MAX_BYTES: usize = 50 * 1024;

pub type ToolCallResult = Result<String, String>;

pub fn all_supported_tools() -> Vec<Tool> {
    vec![
        read_file_tool(),
        list_dir_tool(),
        grep_tool(),
        write_file_tool(),
        edit_file_tool(),
        bash_tool(),
    ]
}

pub async fn handle_tool_call(tool_call: &ToolCall) -> ChatMessage {
    let call: ToolCallResult = match tool_call.function.name.as_str() {
        TOOL_GREP => tool_call_grep(tool_call).await,
        TOOL_WRITE_FILE => tool_call_write_file(tool_call).await,
        TOOL_LIST_DIR => tool_call_list_dir(tool_call).await,
        TOOL_READ_FILE => tool_call_read_file(tool_call).await,
        TOOL_EDIT_FILE => tool_call_edit_file(tool_call).await,
        TOOL_BASH => tool_call_bash(tool_call).await,
        _ => Err(format!("Unsupported: {tool_call:?}")),
    };
    let content = match call {
        Ok(success) => success,
        Err(err) => err,
    };
    ChatMessage::tool_anwser(content)
}

fn read_file_tool() -> Tool {
    Tool {
        tool_type: ToolType::Function,
        function: ToolFunction {
            description: format!(
                "Read the contents of a file. Supports text files. Output is truncated to {READ_FILE_MAX_BYTES} bytes. Use offset/limit for large files. When you need the full file, continue with offset until complete."
            ),
            name: TOOL_READ_FILE.to_owned(),
            parameters: serde_json::json!({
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
            }),
        },
    }
}

fn edit_file_tool() -> Tool {
    Tool {
        tool_type: ToolType::Function,
        function: ToolFunction {
            description: "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file. If two changes affect the same block or nearby lines, merge them into one edit instead of emitting overlapping edits. Do not include large unchanged regions just to connect distant changes.".to_owned(),
            name: TOOL_EDIT_FILE.to_owned(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to edit (relative or absolute)"
                    },
                    "edits": {
                        "type": "array",
                        "description": "One or more targeted replacements. Each edit is matched against the original file, not incrementally. Do not include overlapping or nested edits. If two changes touch the same block or nearby lines, merge them into one edit instead.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "oldText": {
                                    "type": "string",
                                    "description": "Exact text for one targeted replacement. It must be unique in the original file and must not overlap with any other edits[].oldText in the same call."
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
            }),
        },
    }
}

fn write_file_tool() -> Tool {
    Tool {
        tool_type: ToolType::Function,
        function: ToolFunction {
            description: "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.".to_owned(),
            name: TOOL_READ_FILE.to_owned(),
            parameters: serde_json::json!({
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
            }),
        },
    }
}

fn list_dir_tool() -> Tool {
    Tool {
        tool_type: ToolType::Function,
        function: ToolFunction {
            description: "List all files of a directory".to_owned(),
            name: TOOL_LIST_DIR.to_owned(),
            parameters: serde_json::json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {
                      "type": "string",
                      "description": "The relative directy path from the repository root."
                    },
                }
            }),
        },
    }
}

fn grep_tool() -> Tool {
    Tool {
        tool_type: ToolType::Function,
        function: ToolFunction {
            description:
                "Search for a pattern (regex) in a glob (to filter target files) at a givem root dir, execute deep search by default"
                    .to_owned(),
            name: TOOL_GREP.to_owned(),
            parameters: serde_json::json!({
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
            }),
        },
    }
}

fn bash_tool() -> Tool {
    Tool {
        tool_type: ToolType::Function,
        function: ToolFunction {
            description: "Execute a bash command in the current working directory. Returns stdout and stderr. Output is truncated to last ${DEFAULT_MAX_LINES} lines or ${DEFAULT_MAX_BYTES / 1024}KB (whichever is hit first). If truncated, full output is saved to a temp file. Optionally provide a timeout in seconds.".to_owned(),
            name: TOOL_BASH.to_owned(),
            parameters: serde_json::json!({
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                      "type": "string",
                      "description": "Bash command to execute"
                    },
                    "timeout": {
                      "type": "integer",
                      "description": "Timeout in seconds (optional, no default timeout)"
                    },
                }
            }),
        },
    }
}

fn get_required_str<'a>(tool_call: &'a ToolCall, arg: &'static str) -> anyhow::Result<&'a str> {
    tool_call
        .function
        .arguments
        .get(arg)
        .and_then(|v| v.as_str())
        .with_context(|| format!("Missing or invalid '{arg}' argument (must be a string)"))
}

async fn tool_call_bash(tool_call: &ToolCall) -> ToolCallResult {
    let command = get_required_str(tool_call, "command").map_err(|err| format!("{err}"))?;
    let limit = tool_call
        .function
        .arguments
        .get("timeout")
        .and_then(|v| v.as_u64());

    let child = Command::new(command)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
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
                Ok(format!("--- SUCCESS ---\n{}", stdout))
            } else {
                let stderr = String::from_utf8_lossy(&output.stderr);
                Err(format!(
                    "--- FAILED (Status: {}) ---\n{}",
                    output.status, stderr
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

async fn tool_call_write_file(tool_call: &ToolCall) -> ToolCallResult {
    let path = get_required_str(tool_call, "path").map_err(|err| format!("{err}"))?;
    let canonical_path = tokio::fs::canonicalize(&path)
        .await
        .map_err(|_| format!("File not found: {}", path))?;
    let parent = canonical_path
        .parent()
        .ok_or(format!("File needs a parent folder: {path}"))?;
    tokio::fs::create_dir_all(parent)
        .await
        .map_err(|_| format!("Fail to create path: {path}"))?;
    let content = get_required_str(tool_call, "content").map_err(|err| format!("{err}"))?;
    tokio::fs::write(canonical_path, content)
        .await
        .map_err(|_| format!("Fail to save content to path: {path}"))?;
    Ok(format!(
        "Successfully wrote {} bytes to {path}",
        content.len()
    ))
}

async fn tool_call_read_file(tool_call: &ToolCall) -> ToolCallResult {
    let args = &tool_call.function.arguments;

    let limit = args.get("limit").and_then(|v| v.as_u64());
    let offset = args
        .get("offset")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        .max(1);

    let path = get_required_str(tool_call, "path").map_err(|err| format!("{err}"))?;
    let canonical_path = tokio::fs::canonicalize(&path)
        .await
        .map_err(|_| format!("File not found: {}", path))?;

    let content = tokio::fs::read_to_string(&canonical_path)
        .await
        .map_err(|err| format!("Fail to read file content, path: {path}, error: {err}"))?;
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

    for (i, line) in content
        .lines()
        .skip(skip_count)
        .take(take_count)
        .enumerate()
    {
        let current_line_num = offset + i as u64;
        formatted_content.push_str(&format!("{:4} | {}\n", current_line_num, line));
        actual_read_count += 1;
    }

    let start_line = offset;
    let end_line = offset + actual_read_count - 1;
    let next_offset = end_line + 1;

    let mut output = String::new();
    if end_line < total_lines {
        output.push_str(&format!(
            "[Showing lines {} - {} of {} (limit {}). Use offset={} to continue.]\n",
            start_line,
            end_line,
            total_lines,
            limit.unwrap_or(actual_read_count),
            next_offset
        ));
    } else {
        output.push_str(&format!(
            "[Showing lines {} - {} of {} (End of file)]\n",
            start_line, end_line, total_lines
        ));
    }

    output.push_str(&formatted_content);
    Ok(output)
}

async fn tool_call_list_dir(tool_call: &ToolCall) -> ToolCallResult {
    let path = get_required_str(tool_call, "path").map_err(|err| format!("{err}"))?;
    let canonical_path = tokio::fs::canonicalize(&path)
        .await
        .map_err(|_| format!("File not found: {}", path))?;
    let mut output = String::new();
    let mut reader = tokio::fs::read_dir(canonical_path)
        .await
        .map_err(|err| format!("Unable to list dir, path: {path}, error: {err}"))?;
    while let Some(entry) = reader
        .next_entry()
        .await
        .map_err(|err| format!("Unable to list dir, path: {path}, error: {err}"))?
    {
        let path = entry
            .path()
            .into_string()
            .map_err(|v| format!("Failed to convert to string path: {v:?}"))?;
        output.push_str(&format!("{path}\n"));
    }
    Ok(output)
}

async fn tool_call_grep(tool_call: &ToolCall) -> ToolCallResult {
    let root = get_required_str(tool_call, "root").map_err(|err| format!("{err}"))?;
    let glob = get_required_str(tool_call, "glob").map_err(|err| format!("{err}"))?;
    let regex = get_required_str(tool_call, "regex").map_err(|err| format!("{err}"))?;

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
                output.push_str(&format!(
                    "{}\n",
                    path.to_path_buf().into_string().expect("file path")
                ));
                output.push_str(&format!("{file_output}\n"));
            }
        }
    }

    Ok(output)
}

async fn tool_call_edit_file(tool_call: &ToolCall) -> ToolCallResult {
    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct Edit {
        #[serde(rename = "oldText")]
        old_text: String,
        #[serde(rename = "newText")]
        new_text: String,
    }

    let path = {
        let path = get_required_str(tool_call, "path").map_err(|e| format!("{e}"))?;
        tokio::fs::canonicalize(&path)
            .await
            .map_err(|_| format!("File not found: {}", path))?
    };
    let edits: Vec<Edit> = {
        let value = tool_call
            .function
            .arguments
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

    for edit in &edits {
        let matches: Vec<_> = old_content.match_indices(&edit.old_text).collect();
        if matches.len() > 1 {}
    }

    let mut edit_by_index: Vec<(usize, Edit)> = vec![];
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
        let (index, _) = matches.first().expect("only one match");
        edit_by_index.push((index.to_owned(), edit.clone()));
    }
    edit_by_index.sort_by_key(|(a, _)| *a);

    let mut last_offset = 0;
    let mut new_content = old_content.clone();
    for (i, (index, edit)) in edit_by_index.iter().enumerate() {
        let offset = index + edit.old_text.len();
        new_content.replace_range(index..&offset, &edit.new_text);
        if offset <= last_offset {
            return Err(format!(
                "Overlapping edits, edit[{i}], merge them into one edit or target disjoint regions"
            ));
        }
        last_offset = offset;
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
    use crate::ollama_client::FunctionCall;

    use pretty_assertions::assert_eq;
    use std::collections::HashMap;
    use std::path::Path;
    use tempfile::NamedTempFile;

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
        let target = NamedTempFile::new()?;
        tokio::fs::write(target.path(), content).await?;

        let edits = serde_json::Value::Array(vec![serde_json::json!({
            "oldText": "FizBuz".to_owned(),
            "newText": "FizzBuzz".to_owned(),
        })]);

        let mut arguments = HashMap::new();
        arguments.insert(
            "path".to_owned(),
            serde_json::Value::String(target.path().to_str().expect("valid path").to_owned()),
        );
        arguments.insert("edits".to_owned(), edits);
        let tool_call = ToolCall {
            id: "call1".to_owned(),
            function: FunctionCall {
                name: TOOL_LIST_DIR.to_owned(),
                description: None,
                arguments,
            },
        };
        let result = tool_call_edit_file(&tool_call).await.expect("edit");
        assert_eq!(
            result,
            format!(
                "Successfully replaced 1 block(s) in {}",
                target.path().to_string_lossy()
            )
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
        let content = tokio::fs::read_to_string(target.path()).await?;
        assert_eq!(expected, content);

        Ok(())
    }

    #[tokio::test]
    async fn test_tool_call_list_dir() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        tokio::fs::write(tempdir.path().join("file1.txt"), "echo").await?;
        tokio::fs::write(tempdir.path().join("file2.txt"), "echo").await?;

        let mut arguments = HashMap::new();
        arguments.insert(
            "path".to_owned(),
            serde_json::Value::String(tempdir.path().to_str().expect("valid path").to_owned()),
        );
        let tool_call = ToolCall {
            id: "call1".to_owned(),
            function: FunctionCall {
                name: TOOL_LIST_DIR.to_owned(),
                description: None,
                arguments,
            },
        };
        let result = tool_call_list_dir(&tool_call).await.expect("list dir");
        let mut lines: Vec<_> = result.lines().collect();
        lines.sort();
        assert!(lines.len() == 2);
        assert!(lines[0].ends_with("file1.txt"));
        assert!(lines[1].ends_with("file2.txt"));
        Ok(())
    }

    async fn execute_tool_call_read_file(
        path: &Path,
        limit: Option<u32>,
        offset: Option<u32>,
    ) -> anyhow::Result<String> {
        let mut arguments = HashMap::new();
        arguments.insert(
            "path".to_owned(),
            serde_json::Value::String(path.to_str().expect("valid path").to_owned()),
        );
        if let Some(limit) = limit {
            arguments.insert("limit".to_owned(), serde_json::Value::Number(limit.into()));
        }
        if let Some(offset) = offset {
            arguments.insert(
                "offset".to_owned(),
                serde_json::Value::Number(offset.into()),
            );
        }
        let tool_call = ToolCall {
            id: "call1".to_owned(),
            function: FunctionCall {
                name: TOOL_READ_FILE.to_owned(),
                description: None,
                arguments,
            },
        };
        let result = tool_call_read_file(&tool_call).await.expect("read file");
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

        let result =
            execute_tool_call_read_file(&tempdir.path().join("file1.txt"), None, None).await?;
        let lines: Vec<_> = result.lines().collect();
        assert_eq!(lines.len(), 50);
        assert_eq!(result, content);

        let result =
            execute_tool_call_read_file(&tempdir.path().join("file1.txt"), Some(10), None).await?;
        let mut lines = result.lines();
        assert_eq!(
            lines.next().unwrap(),
            "[Showing lines 1 - 10 of 50 (limit 10). Use offset=11 to continue.]"
        );
        for i in 0..10 {
            assert_eq!(lines.next().unwrap(), format!("{:4} | Line {i}", i + 1));
        }

        let result =
            execute_tool_call_read_file(&tempdir.path().join("file1.txt"), None, Some(40)).await?;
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

        let mut arguments = HashMap::new();
        arguments.insert(
            "root".to_owned(),
            serde_json::Value::String(tempdir.path().to_str().expect("valid path").to_owned()),
        );
        arguments.insert(
            "glob".to_owned(),
            serde_json::Value::String("**/*.txt".to_owned()),
        );
        arguments.insert(
            "regex".to_owned(),
            serde_json::Value::String(needle.clone()),
        );
        let tool_call = ToolCall {
            id: "call1".to_owned(),
            function: FunctionCall {
                name: TOOL_READ_FILE.to_owned(),
                description: None,
                arguments,
            },
        };
        let result = tool_call_grep(&tool_call).await.expect("grep");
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
