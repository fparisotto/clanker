use anyhow::{Context, bail};

use crate::{ChatMessage, ChatRole, Tool, ToolCall, ToolFunction, ToolType};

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
            description: "Grep for a text in a file".to_owned(),
            name: TOOL_GREP.to_owned(),
            parameters: serde_json::json!({
                "type": "object",
                "required": ["path", "text"],
                "properties": {
                    "path": {
                      "type": "string",
                      "description": "The relative file path from the repository root."
                    },
                    "text": {
                      "type": "string",
                      "description": "The text to be search for"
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
    let path_str = args
        .get("path")
        .and_then(|v| v.as_str())
        .context("Missing or invalid 'path' argument (must be a string)")?;

    let text = args
        .get("text")
        .and_then(|v| v.as_str())
        .context("Missing or invalid 'text' argument (must be a string)")?;

    let canonical_path = tokio::fs::canonicalize(&path_str)
        .await
        .with_context(|| format!("File not found: {}", path_str))?;

    let content = tokio::fs::read_to_string(&canonical_path).await?;

    let mut output = String::new();
    for (i, line) in content.lines().enumerate() {
        if line.contains(text) {
            output.push_str(&format!("{:4} | {}\n", i, line));
        }
    }
    Ok(output)
}
