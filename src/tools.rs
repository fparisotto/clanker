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

pub(crate) const TOOL_READ_FILE: &str = "read_file";
pub(crate) const TOOL_WRITE_FILE: &str = "write_file";
pub(crate) const TOOL_EDIT_FILE: &str = "edit_file";
pub(crate) const TOOL_LIST_DIR: &str = "list_dir";
pub(crate) const TOOL_GREP: &str = "grep";
pub(crate) const TOOL_SHELL: &str = "shell";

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
    use pretty_assertions::assert_eq;
    use std::os::unix::fs::PermissionsExt;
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
        let result = tool_call_list_dir(&args).await.expect("list dir");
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
        let result = tool_call_read_file(&args).await.expect("read file");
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
        let mut lines = result.lines();
        assert_eq!(
            lines.next().unwrap(),
            "[Showing lines 1 - 50 of 50 (End of file)]"
        );
        for i in 0..50 {
            assert_eq!(lines.next().unwrap(), format!("{:4} | Line {i}", i + 1));
        }
        assert_eq!(lines.next(), None);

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
        let result = tool_call_grep(&args).await.expect("grep");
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
        let tempdir = tempfile::tempdir()?;
        let locked = tempdir.path().join("locked.txt");
        tokio::fs::write(&locked, "needle").await?;
        tokio::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).await?;

        let mut args = HashMap::new();
        args.insert(
            "root".to_owned(),
            Value::String(tempdir.path().display().to_string()),
        );
        args.insert("glob".to_owned(), Value::String("**/*.txt".to_owned()));
        args.insert("regex".to_owned(), Value::String("needle".to_owned()));
        let result = tool_call_grep(&args).await.expect("grep");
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

        let mut args = HashMap::new();
        args.insert(
            "path".to_owned(),
            Value::String(target.display().to_string()),
        );
        args.insert("edits".to_owned(), edits.clone());
        let result = tool_call_edit_file(tempdir.path(), &args).await;
        let new_content = tokio::fs::read_to_string(&target).await?;
        Ok((result, new_content))
    }

    async fn run_edit_file(
        content: &str,
        edits: &[(&str, &str)],
    ) -> anyhow::Result<(ToolCallResult, String)> {
        let edits = edits
            .iter()
            .map(|(old, new)| serde_json::json!({"oldText": old, "newText": new}))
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
            (serde_json::json!("alpha"), "Missing or invalid 'edits'"),
            (
                serde_json::json!([{"oldText": "alpha"}]),
                "Missing or invalid 'edits'",
            ),
            (
                serde_json::json!([]),
                "Missing or invalid 'edits' argument (must be a non-empty array)",
            ),
            (
                serde_json::json!([{"oldText": "zzz", "newText": "x"}]),
                "No match found in file content for target zzz",
            ),
            (
                serde_json::json!([{"oldText": "alpha", "newText": "alpha"}]),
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
        let mut args = HashMap::new();
        args.insert(
            "edits".to_owned(),
            serde_json::json!([{"oldText": "a", "newText": "b"}]),
        );
        let err = tool_call_edit_file(root.path(), &args)
            .await
            .expect_err("missing path");
        assert_eq!(err, "Missing or invalid 'path' argument (must be a string)");
        Ok(())
    }

    #[test]
    fn test_shell_tool_default_timeout() {
        let tool = shell_tool();
        assert!(tool.description.contains("killed after 120 seconds"));
        assert!(!tool.description.contains("${"));
    }

    #[tokio::test]
    async fn test_tool_call_write_file_new_path() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let target = tempdir.path().join("new_dir").join("new_file.txt");

        let mut args = HashMap::new();
        args.insert(
            "path".to_owned(),
            Value::String(target.display().to_string()),
        );
        args.insert("content".to_owned(), Value::String("hello".to_owned()));
        let result = tool_call_write_file(tempdir.path(), &args)
            .await
            .expect("write file");
        assert_eq!(
            result,
            format!("Successfully wrote 5 bytes to {}", target.display())
        );
        assert_eq!(tokio::fs::read_to_string(&target).await?, "hello");

        let outside = tempfile::tempdir()?;
        let outside_target = outside.path().join("outside.txt");
        args.insert(
            "path".to_owned(),
            Value::String(outside_target.display().to_string()),
        );
        assert!(tool_call_write_file(tempdir.path(), &args).await.is_err());
        assert!(!tokio::fs::try_exists(&outside_target).await?);

        let escape = tempdir.path().join("missing/../../escape.txt");
        args.insert(
            "path".to_owned(),
            Value::String(escape.display().to_string()),
        );
        // The ancestor `missing` does not exist, so the write itself fails here. The resolved
        // check is covered by test_tool_call_write_file_refuses_parent_escape.
        assert!(tool_call_write_file(tempdir.path(), &args).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn test_tool_call_write_file_refuses_parent_escape() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let inner = root.path().join("a");
        tokio::fs::create_dir(&inner).await?;

        let mut args = HashMap::new();
        args.insert("content".to_owned(), Value::String("x".to_owned()));

        // An existing intermediate directory: the '..' tail resolves outside the root.
        let escape = root.path().join("a/../../escape.txt");
        args.insert(
            "path".to_owned(),
            Value::String(escape.display().to_string()),
        );
        let err = tool_call_write_file(root.path(), &args)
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
        args.insert(
            "path".to_owned(),
            Value::String(inner.join("../b/ok.txt").display().to_string()),
        );
        tool_call_write_file(root.path(), &args)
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

        let mut args = HashMap::new();
        args.insert("content".to_owned(), Value::String("x".to_owned()));

        // `root/link` points outside: canonicalize follows it, so the write is refused.
        args.insert(
            "path".to_owned(),
            Value::String(root.path().join("link/x.txt").display().to_string()),
        );
        let err = tool_call_write_file(root.path(), &args)
            .await
            .expect_err("symlink escape");
        assert!(err.contains("is not a child of root dir"), "{err}");
        assert!(!tokio::fs::try_exists(outside.path().join("x.txt")).await?);

        // A link that stays inside the root is a normal write.
        args.insert(
            "path".to_owned(),
            Value::String(root.path().join("inner_link/ok.txt").display().to_string()),
        );
        tool_call_write_file(root.path(), &args)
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

        let result = execute_tool_call_read_file(&path, None, None).await?;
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
        assert_eq!(
            execute_tool_call_read_file(&empty, None, None).await?,
            "(File is empty)"
        );

        let file = tempdir.path().join("file.txt");
        tokio::fs::write(&file, "one\ntwo\nthree\n").await?;
        assert_eq!(
            execute_tool_call_read_file(&file, None, Some(4)).await?,
            "(Offset 4 is beyond end of file. Total lines: 3)"
        );
        // The last line is a valid offset.
        assert_eq!(
            execute_tool_call_read_file(&file, None, Some(3)).await?,
            "[Showing lines 3 - 3 of 3 (End of file)]\n   3 | three\n"
        );
        // offset 0 is clamped to the first line.
        assert_eq!(
            execute_tool_call_read_file(&file, Some(1), Some(0)).await?,
            "[Showing lines 1 - 1 of 3 (limit 1). Use offset=2 to continue.]\n   1 | one\n"
        );
        // limit 0 is clamped to one line.
        assert_eq!(
            execute_tool_call_read_file(&file, Some(0), None).await?,
            "[Showing lines 1 - 1 of 3 (limit 1). Use offset=2 to continue.]\n   1 | one\n"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_tool_call_write_file_argument_errors() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;

        let args = HashMap::new();
        let err = tool_call_write_file(root.path(), &args)
            .await
            .expect_err("missing path");
        assert_eq!(err, "Missing or invalid 'path' argument (must be a string)");

        let mut args = HashMap::new();
        args.insert(
            "path".to_owned(),
            Value::String(root.path().join("f.txt").display().to_string()),
        );
        let err = tool_call_write_file(root.path(), &args)
            .await
            .expect_err("missing content");
        assert_eq!(
            err,
            "Missing or invalid 'content' argument (must be a string)"
        );

        // A content the model sent as a number is the same error.
        args.insert("content".to_owned(), Value::Number(7.into()));
        let err = tool_call_write_file(root.path(), &args)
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
        let err = tool_call_read_file(&HashMap::new())
            .await
            .expect_err("missing path");
        assert_eq!(err, "Missing or invalid 'path' argument (must be a string)");

        let mut args = HashMap::new();
        args.insert("path".to_owned(), Value::Number(7.into()));
        let err = tool_call_read_file(&args)
            .await
            .expect_err("path not a string");
        assert_eq!(err, "Missing or invalid 'path' argument (must be a string)");
        Ok(())
    }

    #[tokio::test]
    async fn test_tool_call_shell_failure_output() -> anyhow::Result<()> {
        let mut args = HashMap::new();
        args.insert(
            "command".to_owned(),
            Value::String("echo out; echo err >&2; exit 3".to_owned()),
        );
        let err = tool_call_shell(&args).await.expect_err("command fails");
        assert!(err.contains("exit status: 3"), "{err}");
        assert!(err.contains("STDOUT:\nout\n"), "{err}");
        assert!(err.contains("STDERR:\nerr\n"), "{err}");
        Ok(())
    }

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

    #[tokio::test]
    async fn test_tool_call_shell_truncates_output() -> anyhow::Result<()> {
        let mut args = HashMap::new();
        args.insert("command".to_owned(), Value::String("seq 1 1000".to_owned()));
        let output = tool_call_shell(&args).await.expect("command succeeds");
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
        let mut args = HashMap::new();
        args.insert("command".to_owned(), Value::String("sleep 5".to_owned()));
        args.insert("timeout".to_owned(), serde_json::json!(1));
        let start = std::time::Instant::now();
        let err = tool_call_shell(&args).await.expect_err("timeout");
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
        let mut args = HashMap::new();
        args.insert("command".to_owned(), Value::String("sleep 0.2".to_owned()));
        args.insert("timeout".to_owned(), Value::String("5".to_owned()));
        tool_call_shell(&args)
            .await
            .expect("numeric string timeout");

        // A non-numeric string is an argument error, not a silent default.
        let mut args = HashMap::new();
        args.insert("command".to_owned(), Value::String("sleep 1".to_owned()));
        args.insert("timeout".to_owned(), Value::String("soon".to_owned()));
        let err = tool_call_shell(&args).await.expect_err("bad timeout");
        assert_eq!(
            err,
            "Missing or invalid 'timeout' argument (must be a number of seconds), got \"soon\""
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_tool_call_shell_requires_command() -> anyhow::Result<()> {
        for command in [Value::Null, Value::Number(7.into())] {
            let mut args = HashMap::new();
            args.insert("command".to_owned(), command.clone());
            let err = tool_call_shell(&args).await.expect_err("no command");
            assert_eq!(
                err,
                "Missing or invalid 'command' argument (must be a string)"
            );
        }
        let args = HashMap::new();
        let err = tool_call_shell(&args).await.expect_err("missing command");
        assert_eq!(
            err,
            "Missing or invalid 'command' argument (must be a string)"
        );
        Ok(())
    }

    fn grep_args(root: &Path) -> HashMap<String, Value> {
        let mut args = HashMap::new();
        args.insert("root".to_owned(), Value::String(root.display().to_string()));
        args.insert("glob".to_owned(), Value::String("**/*.txt".to_owned()));
        args.insert("regex".to_owned(), Value::String("needle".to_owned()));
        args
    }

    #[tokio::test]
    async fn test_tool_call_list_dir_errors() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let file = tempdir.path().join("file.txt");
        tokio::fs::write(&file, "x").await?;

        let mut args = HashMap::new();
        args.insert("path".to_owned(), Value::String(file.display().to_string()));
        let err = tool_call_list_dir(&args).await.expect_err("not a dir");
        assert_eq!(err, format!("Not a directory: {}", file.display()));

        let missing = tempdir.path().join("missing");
        args.insert(
            "path".to_owned(),
            Value::String(missing.display().to_string()),
        );
        let err = tool_call_list_dir(&args).await.expect_err("missing dir");
        assert!(
            err.starts_with(&format!(
                "Unable to list dir, path: {}, error: ",
                missing.display()
            )),
            "{err}"
        );

        let err = tool_call_list_dir(&HashMap::new())
            .await
            .expect_err("no path");
        assert_eq!(err, "Missing or invalid 'path' argument (must be a string)");

        // An empty directory is a result, not an error.
        let empty = tempdir.path().join("empty");
        tokio::fs::create_dir(&empty).await?;
        args.insert(
            "path".to_owned(),
            Value::String(empty.display().to_string()),
        );
        assert_eq!(
            tool_call_list_dir(&args).await.expect("empty dir"),
            "(Directory is empty)\n"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_tool_call_grep_argument_errors() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let root = tempdir.path();
        let base = grep_args(root);

        let mut args = base.clone();
        args.insert("regex".to_owned(), Value::String("(".to_owned()));
        let err = tool_call_grep(&args).await.expect_err("bad regex");
        assert!(err.starts_with("Invalid regex, error: "), "{err}");

        let mut args = base.clone();
        args.insert("glob".to_owned(), Value::String("**/[a-z".to_owned()));
        let err = tool_call_grep(&args).await.expect_err("bad glob");
        assert!(err.starts_with("Invalid glob, error: "), "{err}");

        for key in ["root", "glob", "regex"] {
            let mut args = base.clone();
            args.remove(key);
            let err = tool_call_grep(&args).await.expect_err("missing arg");
            assert_eq!(
                err,
                format!("Missing or invalid '{key}' argument (must be a string)")
            );
        }

        // No match is an empty result, not an error.
        let mut args = base;
        args.insert("regex".to_owned(), Value::String("nothing-here".to_owned()));
        assert_eq!(tool_call_grep(&args).await.expect("grep"), "");

        // A root that does not exist is reported in the result, the call succeeds.
        let missing = root.join("missing");
        let result = tool_call_grep(&grep_args(&missing)).await.expect("grep");
        assert!(result.starts_with("Errors:\n"), "{result}");
        Ok(())
    }

    #[tokio::test]
    async fn test_tool_call_grep_match_limit() -> anyhow::Result<()> {
        let tempdir = tempfile::tempdir()?;
        let many: String = (0..300).map(|_| "needle\n").collect();
        tokio::fs::write(tempdir.path().join("many.txt"), many).await?;

        let result = tool_call_grep(&grep_args(tempdir.path()))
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

        let result = tool_call_grep(&grep_args(tempdir.path()))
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

        let mut args = HashMap::new();
        args.insert("path".to_owned(), Value::String(root.display().to_string()));
        let result = tool_call_list_dir(&args).await.expect("list dir");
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
            let mut args = HashMap::new();
            args.insert("path".to_owned(), Value::String(path.display().to_string()));
            let err = tool_call_read_file(&args).await.expect_err("binary");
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
                serde_json::json!({"path": target, "content": "x"}).to_string(),
            ),
            (
                TOOL_EDIT_FILE,
                serde_json::json!({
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
        let ok = execute_tool_call_read_file(&outside_file, None, None).await?;
        assert!(ok.contains("needle"), "{ok}");

        let mut args = HashMap::new();
        args.insert(
            "path".to_owned(),
            Value::String(outside.path().display().to_string()),
        );
        let ok = tool_call_list_dir(&args).await.expect("list dir");
        assert!(ok.contains("needle.txt"), "{ok}");

        let ok = tool_call_grep(&grep_args(outside.path()))
            .await
            .expect("grep");
        assert!(ok.contains("needle"), "{ok}");
        Ok(())
    }
}
