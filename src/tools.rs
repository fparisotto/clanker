use anyhow::{Context, bail};

use crate::{ChatMessage, ChatRole, Tool, ToolCall, ToolFunction, ToolType};
use grep_regex::RegexMatcher;
use grep_searcher::Searcher;
use grep_searcher::sinks::UTF8;
use ignore::WalkBuilder;
use ignore::overrides::OverrideBuilder;

const TOOL_READ_FILE: &str = "read_file";
const TOOL_LIST_DIR: &str = "list_dir";
const TOOL_GREP: &str = "grep";

const READ_FILE_MAX_LINES: usize = 2000;
const READ_FILE_MAX_BYTES: usize = 50 * 1024;

pub fn all_supported_tools() -> Vec<Tool> {
    let read_file = Tool {
        tool_type: ToolType::Function,
        function: ToolFunction {
            description: format!(
                "Read the contents of a file. Supports text files. Output is truncated to {READ_FILE_MAX_LINES} lines or {READ_FILE_MAX_BYTES} bytes (whichever is hit first). Use offset/limit for large files. When you need the full file, continue with offset until complete."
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
    };
    let list_dir = Tool {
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
    };
    let grep = Tool {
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
    };
    vec![read_file, list_dir, grep]
}

pub async fn handle_tool_call(tool_call: &ToolCall) -> anyhow::Result<ChatMessage> {
    let content = match tool_call.function.name.as_str() {
        TOOL_READ_FILE => tool_call_read_file(tool_call).await?,
        TOOL_LIST_DIR => tool_call_list_dir(tool_call).await?,
        TOOL_GREP => tool_call_grep(tool_call).await?,
        _ => bail!("Unsupported: {tool_call:?}"),
    };
    Ok(ChatMessage {
        role: ChatRole::Tool,
        content,
        images: vec![],
        tool_calls: vec![],
    })
}

pub async fn tool_call_read_file(tool_call: &ToolCall) -> anyhow::Result<String> {
    let args = &tool_call.function.arguments;
    let path_str = args
        .get("path")
        .and_then(|v| v.as_str())
        .context("Missing or invalid 'path' argument (must be a string)")?;

    let limit = args.get("limit").and_then(|v| v.as_u64());
    let offset = args
        .get("offset")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        .max(1);

    let canonical_path = tokio::fs::canonicalize(&path_str)
        .await
        .with_context(|| format!("File not found: {}", path_str))?;

    let content = tokio::fs::read_to_string(&canonical_path).await?;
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

pub async fn tool_call_list_dir(tool_call: &ToolCall) -> anyhow::Result<String> {
    let args = &tool_call.function.arguments;
    let path_str = args
        .get("path")
        .and_then(|v| v.as_str())
        .context("Missing or invalid 'path' argument (must be a string)")?;
    let mut output = String::new();
    let mut reader = tokio::fs::read_dir(path_str).await?;
    while let Some(entry) = reader.next_entry().await? {
        let path = entry
            .path()
            .into_string()
            .map_err(|v| anyhow::anyhow!("Failed to convert to string path: {v:?}"))?;
        output.push_str(&format!("{path}\n"));
    }
    Ok(output)
}

pub async fn tool_call_grep(tool_call: &ToolCall) -> anyhow::Result<String> {
    let args = &tool_call.function.arguments;
    let root = args
        .get("root")
        .and_then(|v| v.as_str())
        .context("Missing or invalid 'root' argument (must be a string)")?;

    let glob = args
        .get("glob")
        .and_then(|v| v.as_str())
        .context("Missing or invalid 'glob' argument (must be a string)")?;

    let regex = args
        .get("regex")
        .and_then(|v| v.as_str())
        .context("Missing or invalid 'regex' argument (must be a string)")?;

    let matcher = RegexMatcher::new(regex)?;

    let mut override_builder = OverrideBuilder::new(root);
    override_builder.add(glob)?;
    let overrides = override_builder.build()?;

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
            let mut file_output =
                format!("{}\n", path.to_path_buf().into_string().expect("file path"));
            let _ = searcher.search_path(
                &matcher,
                path,
                UTF8(|lnum, line| {
                    file_output.push_str(&format!("{lnum}:{}\n", line.trim_end()));
                    Ok(true)
                }),
            );
            output.push_str(&format!("{file_output}\n"));
        }
    }

    Ok(output)
}

#[cfg(test)]
mod test {
    use std::collections::HashMap;

    use crate::FunctionCall;

    use super::*;

    #[tokio::test]
    async fn test_tool_call_list_dir() -> anyhow::Result<()> {
        let mut arguments = HashMap::new();
        arguments.insert("path".to_owned(), serde_json::Value::String(".".to_owned()));
        let tool_call = ToolCall {
            id: "call1".to_owned(),
            function: FunctionCall {
                name: TOOL_LIST_DIR.to_owned(),
                description: None,
                arguments,
            },
        };
        let result = tool_call_list_dir(&tool_call).await?;
        println!("{result}");
        Ok(())
    }

    #[tokio::test]
    async fn test_tool_call_read_file() -> anyhow::Result<()> {
        let mut arguments = HashMap::new();
        arguments.insert(
            "path".to_owned(),
            serde_json::Value::String("Cargo.toml".to_owned()),
        );
        let tool_call = ToolCall {
            id: "call1".to_owned(),
            function: FunctionCall {
                name: TOOL_READ_FILE.to_owned(),
                description: None,
                arguments,
            },
        };
        let result = tool_call_grep(&tool_call).await?;
        println!("{result}");
        Ok(())
    }

    #[tokio::test]
    async fn test_tool_call_grep() -> anyhow::Result<()> {
        let mut arguments = HashMap::new();
        arguments.insert("root".to_owned(), serde_json::Value::String(".".to_owned()));
        arguments.insert(
            "glob".to_owned(),
            serde_json::Value::String("Cargo.*".to_owned()),
        );
        arguments.insert(
            "regex".to_owned(),
            serde_json::Value::String("grep".to_owned()),
        );
        let tool_call = ToolCall {
            id: "call1".to_owned(),
            function: FunctionCall {
                name: TOOL_READ_FILE.to_owned(),
                description: None,
                arguments,
            },
        };
        let result = tool_call_grep(&tool_call).await?;
        println!("{result}");
        Ok(())
    }
}
