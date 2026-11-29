//! The tools the model can call: the schemas advertised to the provider, and
//! the dispatch that executes the calls.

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

pub const TOOL_READ_FILE: &str = "read_file";
pub const TOOL_WRITE_FILE: &str = "write_file";
pub const TOOL_EDIT_FILE: &str = "edit_file";
pub const TOOL_LIST_DIR: &str = "list_dir";
pub const TOOL_GREP: &str = "grep";
pub const TOOL_SHELL: &str = "shell";

const READ_FILE_MAX_BYTES: usize = 50 * 1024;
const SHELL_DEFAULT_TIMEOUT_SECS: u64 = 120;
const SHELL_MAX_OUTPUT_LINES: usize = 500;
const SHELL_MAX_OUTPUT_BYTES: usize = 30 * 1024;
const GREP_MAX_MATCHES: usize = 200;
const GREP_MAX_LINE_CHARS: usize = 500;

/// Tool outcome: content on success, error text on failure. Errors are
/// strings because the model reads them as the tool result.
pub type ToolCallResult = Result<String, String>;

/// The set of tools the agent may use in a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ToolPolicy {
    /// All tools, including write_file, edit_file and shell.
    ReadWrite,
    /// Only read_file, list_dir and grep. Write tools are refused at dispatch.
    ReadOnly,
}

impl ToolPolicy {
    /// True when the policy permits dispatching this tool.
    pub fn allows(self, name: &str) -> bool {
        match self {
            Self::ReadWrite => true,
            Self::ReadOnly => matches!(name, TOOL_READ_FILE | TOOL_LIST_DIR | TOOL_GREP),
        }
    }

    /// The tool schemas to advertise to the provider for this policy.
    pub fn schemas(self) -> Vec<ChatCompletionTool> {
        let mut tools = vec![
            ChatCompletionTool::Function {
                function: read_file_tool(),
            },
            ChatCompletionTool::Function {
                function: list_dir_tool(),
            },
            ChatCompletionTool::Function {
                function: grep_tool(),
            },
        ];
        if self == Self::ReadWrite {
            tools.push(ChatCompletionTool::Function {
                function: write_file_tool(),
            });
            tools.push(ChatCompletionTool::Function {
                function: edit_file_tool(),
            });
            tools.push(ChatCompletionTool::Function {
                function: shell_tool(),
            });
        }
        tools
    }
}

/// Execute one tool call: refuse tools outside the policy, parse the JSON
/// arguments, dispatch.
pub async fn handle_tool_call(
    policy: ToolPolicy,
    root_dir: &Path,
    name: &str,
    raw_args: &str,
) -> ToolCallResult {
    if !policy.allows(name) {
        return Err(format!(
            "Tool '{name}' is not permitted in this session (read-only mode). Use only the tools \
            listed in the system prompt."
        ));
    }
    let args: HashMap<String, Value> =
        match serde_json::from_str::<HashMap<String, Value>>(raw_args) {
            Ok(args) => args,
            Err(err) => {
                return Err(format!("Invalid args for '{name}' tool, error: {err}"));
            }
        };

    match name {
        TOOL_GREP => tool_call_grep(&args).await,
        TOOL_WRITE_FILE => tool_call_write_file(root_dir, &args).await,
        TOOL_LIST_DIR => tool_call_list_dir(&args).await,
        TOOL_READ_FILE => tool_call_read_file(&args).await,
        TOOL_EDIT_FILE => tool_call_edit_file(root_dir, &args).await,
        TOOL_SHELL => tool_call_shell(&args).await,
        _ => Err(format!("Tool unsupported: {name}")),
    }
}

fn read_file_tool() -> FunctionTool {
    FunctionTool {
        name: TOOL_READ_FILE.to_owned(),
        description: format!(
            "Read the contents of a text file. Returns a header line, then numbered lines in the format \
            `N | text`. The line numbers are not part of the file content. Output is truncated to \
            {READ_FILE_MAX_BYTES} bytes. Use offset/limit for large files. When you need the full file, continue \
            with offset until complete."
        ),
        parameters: Some(serde_json::json!({
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {
                  "type": "string",
                  "description": "Path of the file, relative to the working directory or absolute."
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
        description: "List the entries of a directory, sorted by path. Directory names end with '/'. Entries that \
            .gitignore excludes and the .git directory are not listed."
            .to_owned(),
        parameters: Some(serde_json::json!({
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {
                  "type": "string",
                  "description": "Path of the directory, relative to the working directory or absolute."
                },
            }
        })),
        strict: None,
    }
}

fn grep_tool() -> FunctionTool {
    FunctionTool {
        name: TOOL_GREP.to_owned(),
        description: format!(
            "Search for a pattern (regex) in a glob (to filter target files) at a given root dir, execute deep \
            search by default. Returns at most {GREP_MAX_MATCHES} matching lines. A matched line longer than \
            {GREP_MAX_LINE_CHARS} characters is cut."
        ),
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
        description: format!(
            "Execute a shell command in the current working directory with the user's shell ($SHELL), or 'sh' \
            when SHELL is not set. Returns the exit status, stdout and stderr. Each of stdout and stderr is \
            truncated to its last {SHELL_MAX_OUTPUT_LINES} lines or {} KiB, whichever is smaller. The command is \
            killed after {SHELL_DEFAULT_TIMEOUT_SECS} seconds unless 'timeout' sets another limit.",
            SHELL_MAX_OUTPUT_BYTES / 1024
        ),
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
                  "description": format!("Timeout in seconds (optional, default {SHELL_DEFAULT_TIMEOUT_SECS})")
                },
            }
        })),
        strict: None,
    }
}

async fn is_inside_root(root: &Path, path: &Path) -> anyhow::Result<bool> {
    let canonical_root = tokio::fs::canonicalize(root).await?;
    let mut existing = path;
    let mut missing = Vec::new();
    while !tokio::fs::try_exists(existing).await? {
        let (Some(parent), Some(name)) = (existing.parent(), existing.file_name()) else {
            return Ok(false);
        };
        missing.push(name);
        existing = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
    }
    let mut canonical_path = tokio::fs::canonicalize(existing).await?;
    canonical_path.extend(missing.iter().rev());
    Ok(canonical_path.starts_with(&canonical_root))
}

fn keep_tail(text: &str, max_lines: usize, max_bytes: usize) -> String {
    let total_lines = text.lines().count();
    let mut kept = Vec::new();
    let mut bytes = 0;
    for line in text.lines().rev() {
        if kept.len() == max_lines || bytes + line.len() + 1 > max_bytes {
            break;
        }
        bytes += line.len() + 1;
        kept.push(line);
    }
    if kept.len() == total_lines {
        return text.to_owned();
    }
    if let (true, Some(last)) = (kept.is_empty(), text.lines().last()) {
        let start = (last.len().saturating_sub(max_bytes)..last.len())
            .find(|&i| last.is_char_boundary(i))
            .unwrap_or(last.len());
        return format!(
            "[Output truncated: showing the end of the last line, {total_lines} lines in total]\n{}",
            &last[start..]
        );
    }
    kept.reverse();
    format!(
        "[Output truncated: showing the last {} of {total_lines} lines]\n{}",
        kept.len(),
        kept.join("\n")
    )
}

async fn tool_call_shell(args: &HashMap<String, Value>) -> ToolCallResult {
    let command = args
        .get("command")
        .and_then(|v| v.as_str())
        .context("Missing or invalid 'command' argument (must be a string)")
        .map_err(|err| format!("{err}"))?;
    // Models serialize numbers as strings; accept "120", refuse "soon" instead of
    // silently falling back to the default.
    let limit = match args.get("timeout") {
        Some(Value::String(text)) => Some(text.parse::<u64>().map_err(|_| {
            format!(
                "Missing or invalid 'timeout' argument (must be a number of seconds), got {text:?}"
            )
        })?),
        Some(value) => value.as_u64(),
        None => None,
    };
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

    let duration = Duration::from_secs(limit.unwrap_or(SHELL_DEFAULT_TIMEOUT_SECS));

    match timeout(duration, child.wait_with_output()).await {
        Ok(Ok(output)) => {
            let stdout = keep_tail(
                &String::from_utf8_lossy(&output.stdout),
                SHELL_MAX_OUTPUT_LINES,
                SHELL_MAX_OUTPUT_BYTES,
            );
            let stderr = keep_tail(
                &String::from_utf8_lossy(&output.stderr),
                SHELL_MAX_OUTPUT_LINES,
                SHELL_MAX_OUTPUT_BYTES,
            );
            if output.status.success() {
                Ok(format!(
                    "--- SUCCESS ---\n\nSTDOUT:\n{}\n\nSTDERR:\n{}",
                    stdout, stderr
                ))
            } else {
                Err(format!(
                    "--- FAILED (Status: {}) ---\n\nSTDOUT:\n{}\n\nSTDERR:\n{}",
                    output.status, stdout, stderr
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
    if !is_inside_root(root_dir, path).await.map_err(|err| {
        format!(
            "Fail to check if path '{}' is inside root dir '{}', error: {err}",
            path.display(),
            root_dir.display()
        )
    })? {
        return Err(format!(
            "Path '{}' is not a child of root dir '{}', only sub paths are allowed",
            path.display(),
            root_dir.display()
        ));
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

async fn tool_call_read_file(args: &HashMap<String, Value>) -> ToolCallResult {
    // `limit: 0` asks for no lines, which no caller means: clamp to one, like `offset`.
    let limit = args.get("limit").and_then(|v| v.as_u64()).map(|l| l.max(1));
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

    let bytes = tokio::fs::read(&path).await.map_err(|err| {
        format!(
            "Fail to read file content, path: {}, error: {err}",
            path.display()
        )
    })?;
    let content = match String::from_utf8(bytes) {
        Ok(content) if !content.contains('\0') => content,
        _ => {
            return Err(format!(
                "File is not UTF-8 text, it can be a binary file: {}",
                path.display()
            ));
        }
    };
    let total_lines = content.lines().count() as u64;

    if total_lines == 0 {
        return Ok("(File is empty)".to_string());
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
            let mut output = format!(
                "[Showing lines {start_line} - {end_line} of {total_lines} (limit {}). Use offset={next_offset} to continue.]\n",
                limit.unwrap_or(actual_read_count),
            );
            output.push_str(&formatted_content);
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

async fn tool_call_list_dir(args: &HashMap<String, Value>) -> ToolCallResult {
    let path = args
        .get("path")
        .and_then(|v| v.as_str())
        .map(Path::new)
        .context("Missing or invalid 'path' argument (must be a string)")
        .map_err(|err| format!("{err}"))?;

    if !tokio::fs::metadata(path)
        .await
        .map_err(|err| format!("Unable to list dir, path: {}, error: {err}", path.display()))?
        .is_dir()
    {
        return Err(format!("Not a directory: {}", path.display()));
    }

    let walker = WalkBuilder::new(path)
        .max_depth(Some(1))
        .hidden(false)
        .require_git(false)
        .filter_entry(|entry| entry.file_name() != ".git")
        .build();
    let mut entries = Vec::new();
    let mut errors = Vec::new();
    for entry_result in walker {
        match entry_result {
            Ok(entry) if entry.depth() == 0 => {}
            Ok(entry) => {
                let suffix = if entry.file_type().is_some_and(|ft| ft.is_dir()) {
                    "/"
                } else {
                    ""
                };
                entries.push(format!("{}{suffix}", entry.path().display()));
            }
            Err(err) => errors.push(err.to_string()),
        }
    }
    entries.sort();

    let mut output = String::new();
    if entries.is_empty() {
        output.push_str("(Directory is empty)\n");
    }
    for entry in entries {
        output.push_str(&format!("{entry}\n"));
    }
    if !errors.is_empty() {
        output.push_str("Errors:\n");
        for err in errors {
            output.push_str(&format!("{err}\n"));
        }
    }
    Ok(output)
}

async fn tool_call_grep(args: &HashMap<String, Value>) -> ToolCallResult {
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
    let mut errors = Vec::new();
    let mut match_count = 0;

    for entry_result in walker {
        if match_count >= GREP_MAX_MATCHES {
            break;
        }
        let entry = match entry_result {
            Ok(entry) => entry,
            Err(err) => {
                errors.push(err.to_string());
                continue;
            }
        };
        if entry.file_type().is_some_and(|ft| ft.is_file()) {
            let path = entry.path();
            let mut file_output = String::new();
            let result = searcher.search_path(
                &matcher,
                path,
                UTF8(|lnum, line| {
                    let line = line.trim_end();
                    match line.char_indices().nth(GREP_MAX_LINE_CHARS) {
                        Some((cut, _)) => {
                            file_output.push_str(&format!("{lnum}:{} [line cut]\n", &line[..cut]))
                        }
                        None => file_output.push_str(&format!("{lnum}:{line}\n")),
                    }
                    match_count += 1;
                    Ok(match_count < GREP_MAX_MATCHES)
                }),
            );
            if let Err(err) = result {
                errors.push(format!("{}: {err}", path.display()));
            }
            if !file_output.is_empty() {
                output.push_str(&format!("{}\n", path.display()));
                output.push_str(&format!("{file_output}\n"));
            }
        }
    }

    if match_count >= GREP_MAX_MATCHES {
        output.push_str(&format!(
            "[Search stopped after {GREP_MAX_MATCHES} matches. Refine the regex or the glob.]\n"
        ));
    }
    if !errors.is_empty() {
        output.push_str("Errors:\n");
        for err in errors {
            output.push_str(&format!("{err}\n"));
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

    if !is_inside_root(root_dir, path).await.map_err(|err| {
        format!(
            "Fail to check if path '{}' is inside root dir '{}', error: {err}",
            path.display(),
            root_dir.display()
        )
    })? {
        return Err(format!(
            "Path '{}' is not a child of root dir '{}', only sub paths are allowed",
            path.display(),
            root_dir.display()
        ));
    }

    let edits: Vec<Edit> = {
        const EDITS_MSG: &str =
            "Missing or invalid 'edits' argument (must be an array of {oldText, newText})";
        let value = args.get("edits").ok_or(EDITS_MSG.to_owned())?;
        let edits: Vec<Edit> = serde_json::from_value(value.to_owned())
            .map_err(|e| format!("{EDITS_MSG}, error:{e}"))?;
        if edits.is_empty() {
            return Err(
                "Missing or invalid 'edits' argument (must be a non-empty array)".to_owned(),
            );
        }
        edits
    };

    let old_content = tokio::fs::read_to_string(&path).await.map_err(|e| {
        format!(
            "Could not read file at path: {}, error: {e}",
            path.to_string_lossy()
        )
    })?;

    let mut spans: Vec<(usize, usize, usize, Edit)> = Vec::with_capacity(edits.len());
    for (edit_index, edit) in edits.iter().enumerate() {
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
        spans.push((start, start + edit.old_text.len(), edit_index, edit.clone()));
    }

    spans.sort_by_key(|(start, _, _, _)| *start);
    for pair in spans.windows(2) {
        let (_, prev_end, prev_index, _) = &pair[0];
        let (this_start, _, this_index, _) = &pair[1];
        if this_start < prev_end {
            return Err(format!(
                "Overlapping edits: edits[{prev_index}] and edits[{this_index}] overlap, merge them into one edit \
                or target disjoint regions"
            ));
        }
    }

    let mut new_content = old_content.clone();
    for (start, end, _, edit) in spans.iter().rev() {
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
    use super::*;

    #[test]
    fn test_keep_tail() {
        assert_eq!(keep_tail("a\nb\nc\n", 5, 100), "a\nb\nc\n");
        assert_eq!(
            keep_tail("a\nb\nc\n", 2, 100),
            "[Output truncated: showing the last 2 of 3 lines]\nb\nc"
        );
        assert_eq!(
            keep_tail("aaaa\nbbbb\ncccc\n", 10, 10),
            "[Output truncated: showing the last 2 of 3 lines]\nbbbb\ncccc"
        );
        // 'é' is 2 bytes: a cut at 3 bytes from the end moves to the next char boundary.
        assert_eq!(
            keep_tail("ééééé", 10, 3),
            "[Output truncated: showing the end of the last line, 1 lines in total]\né"
        );
    }
}
