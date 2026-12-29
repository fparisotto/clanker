//! The `codemode` tool: a Python script runs in an in-process Monty sandbox
//! and calls the session's tools as host functions. Only what the script
//! prints or returns reaches the model.
//!
//! Nested calls flow through `handle_tool_call` unchanged: schema validation,
//! policy refusal and the approval gate apply as to direct calls. `bash` is
//! callable under the full and offline policies (the approval gate serializes
//! its questions and the script previews its static commands); `codemode`
//! itself is bound but refused.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::llamacpp_client::ChatCompletionTool;
use crate::mcp::McpRegistry;
use crate::text::{escape_xml, truncate_utf8};
use crate::tools::{
    APPROVAL_UNAVAILABLE, SchemaMode, TOOL_BASH, TOOL_CODEMODE, TOOL_EDIT_FILE, TOOL_GREP,
    TOOL_LIST_DIR, TOOL_READ_FILE, TOOL_WEB_FETCH, TOOL_WEB_SEARCH, TOOL_WRITE_FILE, ToolContext,
    ToolOutput, ToolPolicy, handle_tool_call, output_shape_doc, wrap_untrusted,
};

use monty::{FunctionCall, MontyRun, RunProgress};
use monty_types::{
    CallArgs, CollectedStreams, CompileOptions, ExcType, ExtFunctionResult, MontyException,
    MontyObject, NameLookupResult, ObjectRef, OsFunctionCall, OsPolicy, PrintWriter,
    ResourceLimits, ResourceTracker, SleepMode,
};
use serde_json::{Map, Value, json};
use tokio::fs::OpenOptions;
use tokio::io::AsyncReadExt;
use tokio::time::timeout;

const SCRIPT_NAME: &str = "codemode.py";

/// The name the script reads the tool list under.
const ALL_TOOLS_NAME: &str = "ALL_TOOLS";

/// The most suspensions one run services. Monty does not enforce it
/// in-process, so this module counts and aborts past it.
const MAX_SUSPENSIONS: usize = 200;

/// The inline output cap. Small on purpose: the inline text enters the chat
/// history, so a cap near the context window would overflow the next request.
const MAX_OUTPUT_BYTES: usize = 40 * 1024;

const CODEMODE_TIMEOUT: Duration = Duration::from_secs(90);

const MAX_FEED_DURATION: Duration = Duration::from_secs(60);

const MAX_TURN_DURATION: Duration = Duration::from_secs(30);

const MAX_MEMORY_BYTES: usize = 64 * 1024 * 1024;

/// The most nesting the sandbox-to-JSON converter walks; also the cycle guard.
const MAX_JSON_DEPTH: usize = 64;

const MAX_SUMMARY_CALLS: usize = 20;

const NO_BASH_READ_ONLY: &str =
    "bash is not available inside a codemode script or in a read-only session.";

const NO_NESTED_CODEMODE: &str =
    "codemode cannot call itself from inside a script. Write one script that does the work.";

/// The name the script writes and reads the session store under.
const STORE_NAME: &str = "store";

const LOAD_NAME: &str = "load";

const READ_JSON_NAME: &str = "read_json";

const READ_JSON_MAX_BYTES: usize = 4 * 1024 * 1024;

/// The most characters of JSON one stored value carries (Pi's cap).
const MAX_STORE_VALUE_CHARS: usize = 256 * 1024;

/// The most characters of JSON the whole store carries (Pi's cap).
const MAX_STORE_TOTAL_CHARS: usize = 1024 * 1024;

/// The advice the cap errors carry: the store is for small state.
const STORE_CAP_ADVICE: &str = "store() is for small state such as IDs or summaries. Keep large data \n\
     in variables, or write it to a file with a tool.";

/// What a bound host function does when the script calls it.
enum HostTarget {
    Tool(String),

    Refuse(&'static str),

    Store,

    Load,

    ReadJson,
}

/// The JSON key-value store codemode scripts share across calls of one
/// session. In-memory for the session lifetime: not part of the chat history,
/// so it survives compaction.
///
/// Writes are transactional: `run` applies them only when the script
/// completes. `Clone` shares the same entries.
#[derive(Debug, Clone, Default)]
pub struct CodemodeStore {
    entries: Arc<std::sync::Mutex<BTreeMap<String, Value>>>,
}

/// One pending nested call: a settled value, or the error text to raise.
struct PendingCall {
    output: Option<ToolOutput>,
    error: Option<String>,
}

struct HostFn {
    name: String,
    params: Vec<String>,
    target: HostTarget,
}

/// The session context a nested call needs from the dispatch.
struct Dispatch<'a> {
    policy: ToolPolicy,
    mode: SchemaMode,
    root_dir: &'a Path,
    ctx: &'a ToolContext<'a>,
}

/// The state one run carries between suspensions.
struct RunState {
    /// One entry per dispatched nested call, for the failure summary.
    calls: Vec<String>,

    /// Calls answered with `resume_pending`, keyed by `call_id`.
    pending: HashMap<u32, PendingCall>,

    suspensions: usize,

    streams: CollectedStreams,

    /// The `store()` writes of this script, `None` deleting. Applied to the
    /// session store only when the script completes; a failed script's writes
    /// die with the run.
    writes: BTreeMap<String, Option<Value>>,

    untrusted: bool,
}

/// The limits of one run; `Default` is what production uses.
pub struct RunLimits {
    /// Monty execution time per feed, summed across turns.
    pub max_feed_duration: Duration,

    /// Monty execution time between host round trips.
    pub max_turn_duration: Duration,

    /// The soft memory ceiling; past it the sandbox raises `MemoryError`.
    pub max_memory_bytes: usize,

    /// The most suspensions one run services.
    pub max_suspensions: usize,

    /// The wall-clock backstop around the whole run.
    pub wall_clock: Duration,
}

impl CodemodeStore {
    fn get(&self, key: &str) -> Option<Value> {
        self.locked().get(key).cloned()
    }

    fn apply(&self, writes: &BTreeMap<String, Option<Value>>) {
        apply_writes(&mut self.locked(), writes.iter());
    }

    /// The committed entries, for the session dump.
    pub fn snapshot(&self) -> BTreeMap<String, Value> {
        self.locked().clone()
    }

    fn locked(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, Value>> {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl RunState {
    fn writer(&mut self) -> PrintWriter<'_> {
        PrintWriter::collect_streams(&mut self.streams)
    }

    fn printed(&self) -> String {
        self.streams
            .entries()
            .iter()
            .map(|(_, text)| text.as_str())
            .collect()
    }
}

impl Default for RunLimits {
    fn default() -> Self {
        Self {
            max_feed_duration: MAX_FEED_DURATION,
            max_turn_duration: MAX_TURN_DURATION,
            max_memory_bytes: MAX_MEMORY_BYTES,
            max_suspensions: MAX_SUSPENSIONS,
            wall_clock: CODEMODE_TIMEOUT,
        }
    }
}

/// The static `bash("...")` commands of a script, in source order. A scan of
/// the source, not a Python parse: the preview is UX, the approval gate at
/// dispatch is the enforcement.
pub fn preview_bash_commands(script: &str) -> Vec<String> {
    let mut commands = Vec::new();
    let mut rest = script;
    while let Some(start) = rest.find("bash(") {
        let after = &rest[start + "bash(".len()..];
        let trimmed = after.trim_start();
        let Some(first) = trimmed.chars().next() else {
            break;
        };
        if first != '"' && first != '\'' {
            // Raw, byte, formatted, and other prefixed literals need a real
            // lexer. Do not scan their contents as separate commands.
            if trimmed
                .chars()
                .nth(1)
                .is_some_and(|c| c == '"' || c == '\'')
            {
                break;
            }
            rest = after;
            continue;
        }
        let Some((command, consumed)) = parse_preview_command(trimmed) else {
            break;
        };
        commands.push(command);
        // Continue after the closing parenthesis, not inside the literal.
        rest = &trimmed[consumed..];
    }
    commands
}

/// Run one script in the sandbox and shape the result for the model.
pub async fn run(
    script: &str,
    policy: ToolPolicy,
    mode: SchemaMode,
    root_dir: &Path,
    ctx: &ToolContext<'_>,
    limits: &RunLimits,
) -> Result<ToolOutput, String> {
    let functions = host_functions(policy, ctx.mcp);
    let input_names: Vec<String> = functions
        .iter()
        .map(|function| function.name.clone())
        .chain([ALL_TOOLS_NAME.to_owned()])
        .collect();
    // `store` and `load` bind as plain functions: the script calls them
    // without `await`.
    let inputs: Vec<MontyObject> = functions
        .iter()
        .map(|function| match function.target {
            HostTarget::Store | HostTarget::Load => {
                MontyObject::function(function.name.as_str(), None)
            }
            _ => MontyObject::async_function(function.name.as_str(), None),
        })
        .chain([all_tools(policy, ctx.mcp)])
        .collect();

    let runner = MontyRun::new(
        script.to_owned(),
        SCRIPT_NAME,
        input_names,
        CompileOptions::default(),
    )
    .map_err(|err| format!("Script failed\n{err}"))?;
    let runner = runner.with_os_policy(OsPolicy {
        sleep: SleepMode::Zero,
        ..OsPolicy::default()
    });

    let resource_limits = ResourceLimits {
        max_feed_duration: Some(limits.max_feed_duration),
        max_turn_duration: Some(limits.max_turn_duration),
        max_memory: Some(limits.max_memory_bytes),
        ..ResourceLimits::default()
    };
    let mut state = RunState {
        calls: Vec::new(),
        pending: HashMap::new(),
        suspensions: 0,
        streams: CollectedStreams::default(),
        writes: BTreeMap::new(),
        untrusted: false,
    };
    let started = Instant::now();
    let progress = runner
        .start(
            inputs,
            ResourceTracker::new(resource_limits),
            state.writer(),
        )
        .map_err(|err| shape_failure(err, &state, ctx.taint.tainted()))?;

    let outcome = match timeout(
        limits.wall_clock,
        drive(
            progress,
            &functions,
            &Dispatch {
                policy,
                mode,
                root_dir,
                ctx,
            },
            limits,
            &mut state,
        ),
    )
    .await
    {
        Ok(outcome) => outcome,
        Err(_) => {
            return Err(format!(
                "Script failed\ncodemode script exceeded the {} second wall-clock limit and \
                 was stopped. Split the work into smaller scripts.",
                limits.wall_clock.as_secs()
            ));
        }
    };

    match outcome {
        Ok(value) => {
            ctx.store.apply(&state.writes);
            Ok(ToolOutput {
                text: shape_success(
                    &value,
                    &state,
                    started.elapsed(),
                    state.untrusted || ctx.taint.tainted(),
                ),
                data: None,
            })
        }
        Err(err) if err.message() == Some(APPROVAL_UNAVAILABLE) => {
            Err(APPROVAL_UNAVAILABLE.to_owned())
        }
        Err(err) => Err(shape_failure(
            err,
            &state,
            state.untrusted || ctx.taint.tainted(),
        )),
    }
}

fn parse_preview_command(rest: &str) -> Option<(String, usize)> {
    let quote = rest.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let chars: Vec<char> = rest.chars().collect();
    if chars.get(1) == Some(&quote) && chars.get(2) == Some(&quote) {
        return None;
    }
    let mut body = String::new();
    let mut index = 1;
    while index < chars.len() {
        let c = chars[index];
        index += 1;
        match c {
            '\\' => {
                if index == chars.len() {
                    return None;
                }
                let escaped = chars[index];
                index += 1;
                match escaped {
                    '\n' => {}
                    '\r' => {
                        if chars.get(index) == Some(&'\n') {
                            index += 1;
                        }
                    }
                    '\\' | '\'' | '"' => body.push(escaped),
                    'a' => body.push('\x07'),
                    'b' => body.push('\x08'),
                    'f' => body.push('\x0c'),
                    'n' => body.push('\n'),
                    'r' => body.push('\r'),
                    't' => body.push('\t'),
                    'v' => body.push('\x0b'),
                    'x' => body.push(decode_hex_escape(&chars, &mut index, 2)?),
                    'u' => body.push(decode_hex_escape(&chars, &mut index, 4)?),
                    'U' => body.push(decode_hex_escape(&chars, &mut index, 8)?),
                    '0'..='7' => {
                        let start = index - 1;
                        let mut end = start + 1;
                        while end < chars.len()
                            && end < start + 3
                            && matches!(chars[end], '0'..='7')
                        {
                            end += 1;
                        }
                        let octal: String = chars[start..end].iter().collect();
                        let c = u32::from_str_radix(&octal, 8)
                            .ok()
                            .and_then(char::from_u32)?;
                        body.push(c);
                        index = end;
                    }
                    // Named Unicode escapes need the Unicode name database.
                    'N' => return None,
                    other => {
                        body.push('\\');
                        body.push(other);
                    }
                }
            }
            c if c == quote => {
                let mut next = index;
                while next < chars.len() && chars[next].is_whitespace() {
                    next += 1;
                }
                if chars.get(next) != Some(&')') {
                    return None;
                }
                let consumed = rest
                    .char_indices()
                    .nth(next + 1)
                    .map_or(rest.len(), |(offset, _)| offset);
                return Some((body, consumed));
            }
            _ => body.push(c),
        }
    }
    None
}

fn decode_hex_escape(chars: &[char], index: &mut usize, digits: usize) -> Option<char> {
    let end = (*index).checked_add(digits)?;
    if end > chars.len() {
        return None;
    }
    let hex: String = chars[*index..end].iter().collect();
    if !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let value = u32::from_str_radix(&hex, 16).ok()?;
    let c = char::from_u32(value)?;
    *index = end;
    Some(c)
}

/// Every tool, plus `bash` and `codemode`, which are refused so a script
/// naming them gets a message instead of a `NameError`. The MCP tools bind
/// under their exposed names; the policy refusals live in the dispatch, so a
/// script naming a refused tool gets the same error a direct call would.
fn host_functions(policy: ToolPolicy, mcp: &McpRegistry) -> Vec<HostFn> {
    let mut functions = vec![
        HostFn {
            name: TOOL_READ_FILE.to_owned(),
            params: vec!["path".to_owned(), "offset".to_owned(), "limit".to_owned()],
            target: HostTarget::Tool(TOOL_READ_FILE.to_owned()),
        },
        HostFn {
            name: TOOL_LIST_DIR.to_owned(),
            params: vec!["path".to_owned()],
            target: HostTarget::Tool(TOOL_LIST_DIR.to_owned()),
        },
        HostFn {
            name: TOOL_GREP.to_owned(),
            params: vec!["root".to_owned(), "glob".to_owned(), "regex".to_owned()],
            target: HostTarget::Tool(TOOL_GREP.to_owned()),
        },
        HostFn {
            name: TOOL_WEB_SEARCH.to_owned(),
            params: vec![
                "query".to_owned(),
                "num_results".to_owned(),
                "recency_filter".to_owned(),
                "domain_filter".to_owned(),
            ],
            target: HostTarget::Tool(TOOL_WEB_SEARCH.to_owned()),
        },
        HostFn {
            name: TOOL_WEB_FETCH.to_owned(),
            params: vec!["url".to_owned()],
            target: HostTarget::Tool(TOOL_WEB_FETCH.to_owned()),
        },
        HostFn {
            name: TOOL_WRITE_FILE.to_owned(),
            params: vec!["path".to_owned(), "content".to_owned()],
            target: HostTarget::Tool(TOOL_WRITE_FILE.to_owned()),
        },
        HostFn {
            name: TOOL_EDIT_FILE.to_owned(),
            params: vec!["path".to_owned(), "edits".to_owned()],
            target: HostTarget::Tool(TOOL_EDIT_FILE.to_owned()),
        },
        HostFn {
            name: TOOL_BASH.to_owned(),
            params: vec!["command".to_owned(), "timeout".to_owned()],
            target: match policy {
                ToolPolicy::ReadOnly => HostTarget::Refuse(NO_BASH_READ_ONLY),
                ToolPolicy::Full | ToolPolicy::Offline => HostTarget::Tool(TOOL_BASH.to_owned()),
            },
        },
        HostFn {
            name: TOOL_CODEMODE.to_owned(),
            params: Vec::new(),
            target: HostTarget::Refuse(NO_NESTED_CODEMODE),
        },
        HostFn {
            name: READ_JSON_NAME.to_owned(),
            params: vec!["path".to_owned()],
            target: HostTarget::ReadJson,
        },
        HostFn {
            name: STORE_NAME.to_owned(),
            params: vec!["key".to_owned(), "value".to_owned()],
            target: HostTarget::Store,
        },
        HostFn {
            name: LOAD_NAME.to_owned(),
            params: vec!["key".to_owned()],
            target: HostTarget::Load,
        },
    ];
    functions.extend(mcp.exposed_tools().map(|tool| HostFn {
        name: tool.exposed.clone(),
        params: tool.params.clone(),
        target: HostTarget::Tool(tool.exposed.clone()),
    }));
    functions
}

/// `ALL_TOOLS`: the advertised tools and the MCP tools as `{name,
/// description}` dicts, from the same list the provider sees.
fn all_tools(policy: ToolPolicy, mcp: &McpRegistry) -> MontyObject {
    let tools = policy
        .schemas(SchemaMode::Standard)
        .into_iter()
        .filter_map(|tool| match tool {
            ChatCompletionTool::Function { function } => {
                let output_shape = output_shape_doc(&function.name);
                Some(tool_metadata(
                    function.name,
                    function.description,
                    function.parameters,
                    None,
                    output_shape,
                ))
            }
            ChatCompletionTool::Custom { .. } => None,
        })
        .chain(mcp.exposed_tools().map(|tool| {
            tool_metadata(
                tool.exposed.clone(),
                tool.description.clone(),
                Some(tool.schema.clone()),
                tool.output_schema.clone(),
                None,
            )
        }));
    MontyObject::list(tools)
}

fn tool_metadata(
    name: String,
    description: String,
    input_schema: Option<Value>,
    output_schema: Option<Value>,
    output_shape: Option<String>,
) -> MontyObject {
    let mut entries = vec![
        (MontyObject::string("name"), MontyObject::string(name)),
        (
            MontyObject::string("description"),
            MontyObject::string(description),
        ),
    ];
    if let Some(schema) = input_schema {
        entries.push((
            MontyObject::string("inputSchema"),
            value_to_monty(&schema, 0),
        ));
    }
    if let Some(schema) = output_schema {
        entries.push((
            MontyObject::string("outputSchema"),
            value_to_monty(&schema, 0),
        ));
    }
    if let Some(shape) = output_shape {
        entries.push((
            MontyObject::string("outputShape"),
            MontyObject::string(shape),
        ));
    }
    MontyObject::dict(entries)
}

/// Answer every suspension until the script completes.
async fn drive(
    mut progress: RunProgress,
    functions: &[HostFn],
    dispatch: &Dispatch<'_>,
    limits: &RunLimits,
    state: &mut RunState,
) -> Result<MontyObject, MontyException> {
    loop {
        macro_rules! count_suspension {
            ($suspension:expr) => {{
                state.suspensions += 1;
                if state.suspensions > limits.max_suspensions {
                    let exc = cap_exception(limits);
                    return Err(abort($suspension.abort(exc.clone(), state.writer()), &exc));
                }
            }};
        }
        progress = match progress {
            RunProgress::Complete(value) => return Ok(value),
            RunProgress::FunctionCall(call) => {
                count_suspension!(call);
                drive_function_call(call, functions, dispatch, state).await?
            }
            RunProgress::OsCall(os) => {
                count_suspension!(os);
                // Imports get `ModuleNotFoundError` from `NotFound`; every
                // other OS call gets a refusal: the sandbox has no filesystem,
                // network or imports beyond its own modules.
                let result = match os.function_call {
                    OsFunctionCall::Import(_) | OsFunctionCall::ImportStubs(_) => {
                        ExtFunctionResult::NotFound(os.function_call.name().to_owned())
                    }
                    _ => ExtFunctionResult::Error(MontyException::new(
                        ExcType::NotImplementedError,
                        Some(format!(
                            "'{}' is not available in the codemode sandbox",
                            os.function_call.name()
                        )),
                    )),
                };
                match os.resume(result, state.writer()) {
                    Ok(progress) => progress,
                    Err(err) => return Err(err),
                }
            }
            RunProgress::NameLookup(lookup) => {
                count_suspension!(lookup);
                // The bindings cover every tool name; an undefined name is a
                // script bug and raises `NameError`.
                match lookup.resume(NameLookupResult::Undefined, state.writer()) {
                    Ok(progress) => progress,
                    Err(err) => return Err(err),
                }
            }
            RunProgress::ResolveFutures(waiting) => {
                count_suspension!(waiting);
                let results: Vec<(u32, ExtFunctionResult)> = waiting
                    .pending_call_ids()
                    .iter()
                    .map(|call_id| {
                        let pending = state.pending.remove(call_id).unwrap_or(PendingCall {
                            output: None,
                            error: Some("internal: pending call lost".to_owned()),
                        });
                        (*call_id, to_ext_function_result(pending))
                    })
                    .collect();
                match waiting.resume(results, state.writer()) {
                    Ok(progress) => progress,
                    Err(err) => return Err(err),
                }
            }
        };
    }
}

/// Dispatch one nested tool call, or refuse it, and resume the run.
async fn drive_function_call(
    call: FunctionCall,
    functions: &[HostFn],
    dispatch: &Dispatch<'_>,
    state: &mut RunState,
) -> Result<RunProgress, MontyException> {
    let Some(function) = functions.iter().find(|f| f.name == call.function_name) else {
        // Unreachable unless the binding table drifts from the input names.
        let exc = MontyException::new(
            ExcType::NameError,
            Some(format!("name '{}' is not defined", call.function_name)),
        );
        return Err(abort(call.abort(exc.clone(), state.writer()), &exc));
    };
    let tool_name = match &function.target {
        HostTarget::Refuse(message) => return answer(call, state, Err((*message).to_owned())),
        HostTarget::Tool(tool_name) => tool_name.clone(),
        HostTarget::Store => return drive_store(call, function, dispatch, state),
        HostTarget::Load => return drive_load(call, function, dispatch, state),
        HostTarget::ReadJson => return drive_read_json(call, function, state).await,
    };

    let args = call_args_to_json(&tool_name, &function.params, &call.args).and_then(|args| {
        if tool_name == TOOL_EDIT_FILE {
            edit_file_args(args)
        } else {
            Ok(args)
        }
    });
    // A malformed call never reaches the tool; the script sees a `TypeError`
    // at the `await`.
    let args = match args {
        Ok(args) => args,
        Err(err) => {
            return answer_exception(
                call,
                state,
                MontyException::new(ExcType::TypeError, Some(err)),
            );
        }
    };
    let raw_args = match serde_json::to_string(&args) {
        Ok(raw_args) => raw_args,
        Err(err) => {
            return answer(
                call,
                state,
                Err(format!("failed to serialize arguments: {err}")),
            );
        }
    };

    state.calls.push(format!(
        "{tool_name}({} args)",
        args.as_object().map_or(0, |map| map.len())
    ));
    if matches!(tool_name.as_str(), TOOL_WEB_SEARCH | TOOL_WEB_FETCH) {
        state.untrusted = true;
    }
    let result = handle_tool_call(
        dispatch.policy,
        dispatch.mode,
        dispatch.root_dir,
        &tool_name,
        &raw_args,
        dispatch.ctx,
    )
    .await;
    if result
        .as_ref()
        .err()
        .is_some_and(|err| err.as_str() == APPROVAL_UNAVAILABLE)
    {
        let exc = MontyException::new(ExcType::RuntimeError, Some(APPROVAL_UNAVAILABLE.to_owned()));
        return Err(abort(call.abort(exc.clone(), state.writer()), &exc));
    }
    answer(call, state, result)
}

/// `store(key, value)`: record the write (or the delete, for `None`) in the
/// run's pending writes; `run` commits them only on success. Settles
/// synchronously with `None`.
fn drive_store(
    call: FunctionCall,
    function: &HostFn,
    dispatch: &Dispatch<'_>,
    state: &mut RunState,
) -> Result<RunProgress, MontyException> {
    let args = match call_args_to_json(STORE_NAME, &function.params, &call.args) {
        Ok(args) => args,
        Err(err) => return settle_error(call, state, ExcType::TypeError, err),
    };
    let Some(key) = args.get("key").and_then(Value::as_str) else {
        return settle_error(
            call,
            state,
            ExcType::TypeError,
            "store() key must be a string".to_owned(),
        );
    };
    let key = key.to_owned();
    let Some(value) = args.get("value").cloned() else {
        return settle_error(
            call,
            state,
            ExcType::TypeError,
            "store() takes a key and a value".to_owned(),
        );
    };

    if value != Value::Null {
        let json = value.to_string();
        if json.chars().count() > MAX_STORE_VALUE_CHARS {
            return settle_error(
                call,
                state,
                ExcType::ValueError,
                format!(
                    "store('{key}') value has {} characters of JSON, more than the limit of \
                     {MAX_STORE_VALUE_CHARS}. {STORE_CAP_ADVICE}",
                    json.chars().count()
                ),
            );
        }
        let mut prospective = dispatch.ctx.store.snapshot();
        apply_writes(&mut prospective, state.writes.iter());
        apply_writes(
            &mut prospective,
            [(key.clone(), Some(value.clone()))]
                .iter()
                .map(|(k, v)| (k, v)),
        );
        let total: usize = prospective
            .iter()
            .map(|(k, v)| k.chars().count() + v.to_string().chars().count())
            .sum();
        if total > MAX_STORE_TOTAL_CHARS {
            return settle_error(
                call,
                state,
                ExcType::ValueError,
                format!(
                    "the store would hold {total} characters of JSON, more than the limit of \
                     {MAX_STORE_TOTAL_CHARS}. {STORE_CAP_ADVICE}"
                ),
            );
        }
    }

    state.writes.insert(
        key,
        if value == Value::Null {
            None
        } else {
            Some(value)
        },
    );
    call.resume(
        ExtFunctionResult::Return(MontyObject::none()),
        state.writer(),
    )
}

/// `load(key)`: the pending writes of this script first (read your own
/// writes, deletes included), then the committed store. A missing key is
/// `None`, not an exception.
fn drive_load(
    call: FunctionCall,
    function: &HostFn,
    dispatch: &Dispatch<'_>,
    state: &mut RunState,
) -> Result<RunProgress, MontyException> {
    let args = match call_args_to_json(LOAD_NAME, &function.params, &call.args) {
        Ok(args) => args,
        Err(err) => return settle_error(call, state, ExcType::TypeError, err),
    };
    let Some(key) = args.get("key").and_then(Value::as_str) else {
        return settle_error(
            call,
            state,
            ExcType::TypeError,
            "load() key must be a string".to_owned(),
        );
    };
    let value = match state.writes.get(key) {
        Some(Some(value)) => Some(value.clone()),
        Some(None) => None,
        None => dispatch.ctx.store.get(key),
    };
    let result = match value {
        Some(value) => value_to_monty(&value, 0),
        None => MontyObject::none(),
    };
    call.resume(ExtFunctionResult::Return(result), state.writer())
}

async fn drive_read_json(
    call: FunctionCall,
    function: &HostFn,
    state: &mut RunState,
) -> Result<RunProgress, MontyException> {
    let args = match call_args_to_json(READ_JSON_NAME, &function.params, &call.args) {
        Ok(args) => args,
        Err(err) => return settle_error(call, state, ExcType::TypeError, err),
    };
    let Some(path) = args.get("path").and_then(Value::as_str) else {
        return settle_error(
            call,
            state,
            ExcType::TypeError,
            "read_json() path must be a string".to_owned(),
        );
    };
    state.calls.push(format!(
        "read_json({} args)",
        args.as_object().map_or(0, |map| map.len())
    ));
    match read_json_file(path).await {
        Ok(value) => answer(
            call,
            state,
            Ok(ToolOutput {
                text: String::new(),
                data: Some(value),
            }),
        ),
        Err(err) => answer(call, state, Err(err)),
    }
}

async fn read_json_file(path: &str) -> Result<Value, String> {
    let path = Path::new(path);
    let read_error =
        |err: std::io::Error| format!("Failed to read JSON file '{}': {err}", path.display());
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
        .await
        .map_err(read_error)?;
    if !file.metadata().await.map_err(read_error)?.is_file() {
        return Err(format!(
            "JSON path is not a regular file: {}",
            path.display()
        ));
    }
    let mut bytes = Vec::new();
    file.take(READ_JSON_MAX_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .await
        .map_err(read_error)?;
    if bytes.len() > READ_JSON_MAX_BYTES {
        return Err(format!(
            "JSON file '{}' exceeds the {} byte read limit",
            path.display(),
            READ_JSON_MAX_BYTES
        ));
    }
    let text = std::str::from_utf8(&bytes)
        .map_err(|err| format!("JSON file '{}' is not UTF-8: {err}", path.display()))?;
    serde_json::from_str(text)
        .map_err(|err| format!("Failed to parse JSON file '{}': {err}", path.display()))
}

/// Apply writes to a store: `Some(value)` stores, `None` deletes.
fn apply_writes<'a>(
    entries: &mut BTreeMap<String, Value>,
    writes: impl Iterator<Item = (&'a String, &'a Option<Value>)>,
) {
    for (key, value) in writes {
        match value {
            Some(value) => {
                entries.insert(key.clone(), value.clone());
            }
            None => {
                entries.remove(key);
            }
        }
    }
}

/// Settle a synchronous call with a catchable exception.
fn settle_error(
    call: FunctionCall,
    state: &mut RunState,
    exc_type: ExcType,
    message: String,
) -> Result<RunProgress, MontyException> {
    let exc = MontyException::new(exc_type, Some(message));
    call.resume(ExtFunctionResult::Error(exc), state.writer())
}

/// Settle a call eagerly when the script awaits it at once, otherwise record
/// it as pending for the next `ResolveFutures`.
fn answer(
    call: FunctionCall,
    state: &mut RunState,
    result: Result<ToolOutput, String>,
) -> Result<RunProgress, MontyException> {
    if call.allow_eager_await {
        return call.resume_eager(to_py_result(result), state.writer());
    }
    let pending = match result {
        Ok(output) => PendingCall {
            output: Some(output),
            error: None,
        },
        Err(err) => PendingCall {
            output: None,
            error: Some(err),
        },
    };
    state.pending.insert(call.call_id, pending);
    call.resume_pending(state.writer())
}

/// Settle a call with an exception, as [`answer`] does for a failed result.
fn answer_exception(
    call: FunctionCall,
    state: &mut RunState,
    exc: MontyException,
) -> Result<RunProgress, MontyException> {
    if call.allow_eager_await {
        return call.resume_eager(Err(exc), state.writer());
    }
    state.pending.insert(
        call.call_id,
        PendingCall {
            output: None,
            error: Some(exc.to_string()),
        },
    );
    call.resume_pending(state.writer())
}

/// The exception the suspension cap aborts with.
fn cap_exception(limits: &RunLimits) -> MontyException {
    MontyException::new(
        ExcType::RuntimeError,
        Some(format!(
            "codemode suspension limit reached ({} host calls). The script was stopped.",
            limits.max_suspensions
        )),
    )
}

/// The exception an abort ended the run with. The `Ok` arm keeps the
/// function total: an uncatchable raise cannot produce progress.
fn abort(outcome: Result<RunProgress, MontyException>, exc: &MontyException) -> MontyException {
    match outcome {
        Err(err) => err,
        Ok(_) => exc.clone(),
    }
}

/// A settled pending call as the sandbox sees it: the structured value when
/// the tool declares one, else the text; an error entry is a catchable
/// exception.
fn to_ext_function_result(pending: PendingCall) -> ExtFunctionResult {
    if let Some(err) = pending.error {
        return ExtFunctionResult::Error(runtime_error(err));
    }
    match pending.output {
        Some(output) => ExtFunctionResult::Return(output_to_monty(&output)),
        None => ExtFunctionResult::Error(runtime_error("internal: pending call lost".to_owned())),
    }
}

/// A settled tool result as the sandbox sees it: a value, or a catchable
/// exception carrying the error text.
fn to_py_result(result: Result<ToolOutput, String>) -> Result<MontyObject, MontyException> {
    result
        .map(|output| output_to_monty(&output))
        .map_err(runtime_error)
}

/// The tool result as the value the sandbox sees: the structured value when
/// the tool declares one, else the text.
fn output_to_monty(output: &ToolOutput) -> MontyObject {
    match &output.data {
        Some(value) => value_to_monty(value, 0),
        None => MontyObject::string(output.text.clone()),
    }
}

fn runtime_error(message: String) -> MontyException {
    MontyException::new(ExcType::RuntimeError, Some(message))
}

/// The call's arguments as the JSON object the tool's schema expects:
/// positionals mapped to the parameter names in order, kwargs by name.
fn call_args_to_json(name: &str, params: &[String], args: &CallArgs) -> Result<Value, String> {
    let mut map = Map::new();
    for (index, value) in args.args().enumerate() {
        let Some(param) = params.get(index) else {
            return Err(format!(
                "Tool '{name}' takes at most {} argument(s), got {}",
                params.len(),
                args.args().len()
            ));
        };
        map.insert(param.to_owned(), to_json(&value, 0));
    }
    for (key, value) in args.kwargs() {
        let Some(key) = key.as_str() else {
            return Err(format!(
                "Tool '{name}' was called with a keyword argument that is not a string"
            ));
        };
        if !params.iter().any(|param| param == key) {
            return Err(format!(
                "Tool '{name}' has no parameter '{key}'. Parameters: {}",
                params.join(", ")
            ));
        }
        map.insert(key.to_owned(), to_json(&value, 0));
    }
    Ok(Value::Object(map))
}

/// One sandbox value as JSON. Unsupported values, and anything past
/// `MAX_JSON_DEPTH`, become their Python `repr()`, which the schema validator
/// rejects when the type is wrong.
fn to_json(value: &ObjectRef<'_>, depth: usize) -> Value {
    if depth > MAX_JSON_DEPTH {
        return Value::String(value.py_repr());
    }
    if let Some(text) = value.as_str() {
        return Value::String(text.to_owned());
    }
    if let Some(flag) = value.as_bool() {
        return Value::Bool(flag);
    }
    match value.type_name() {
        "NoneType" => return Value::Null,
        "int" => {
            return match value.as_int() {
                Some(number) => Value::Number(number.into()),
                None => Value::String(value.py_repr()),
            };
        }
        "float" => {
            return match value.as_float().filter(|f| f.is_finite()) {
                Some(number) => serde_json::Number::from_f64(number)
                    .map_or_else(|| Value::String(value.py_repr()), Value::Number),
                None => Value::String(value.py_repr()),
            };
        }
        _ => {}
    }
    if let Some(items) = value.items() {
        return Value::Array(items.iter().map(|item| to_json(item, depth + 1)).collect());
    }
    if let Some(pairs) = value.pairs() {
        let mut map = Map::with_capacity(pairs.len());
        for (key, item) in pairs {
            let key = match key.as_str() {
                Some(key) => key.to_owned(),
                None => key.py_repr(),
            };
            map.insert(key, to_json(&item, depth + 1));
        }
        return Value::Object(map);
    }
    Value::String(value.py_repr())
}

/// One JSON value as the sandbox sees it: the native Python shape of the
/// tool's structured result. Past `MAX_JSON_DEPTH` the value renders as its
/// JSON text, a string the script can parse.
fn value_to_monty(value: &Value, depth: usize) -> MontyObject {
    if depth > MAX_JSON_DEPTH {
        return MontyObject::string(value.to_string());
    }
    match value {
        Value::Null => MontyObject::none(),
        Value::Bool(flag) => MontyObject::bool(*flag),
        Value::Number(number) => match number.as_i64() {
            Some(int) => MontyObject::int(int),
            None => number.as_f64().map_or_else(
                || MontyObject::string(number.to_string()),
                MontyObject::float,
            ),
        },
        Value::String(text) => MontyObject::string(text.clone()),
        Value::Array(items) => MontyObject::list(
            items
                .iter()
                .map(|item| value_to_monty(item, depth + 1))
                .collect::<Vec<_>>(),
        ),
        Value::Object(map) => MontyObject::dict(
            map.iter()
                .map(|(key, item)| {
                    (
                        MontyObject::string(key.clone()),
                        value_to_monty(item, depth + 1),
                    )
                })
                .collect::<Vec<_>>(),
        ),
    }
}

/// Rewrite `edit_file`'s `edits` from `(oldText, newText)` tuples into the
/// `{"oldText", "newText"}` objects the tool deserializes.
fn edit_file_args(mut args: Value) -> Result<Value, String> {
    let Some(edits) = args.get_mut("edits").and_then(Value::as_array_mut) else {
        return Err(
            "Tool 'edit_file' expects edits as a list of (oldText, newText) tuples".to_owned(),
        );
    };
    let converted: Vec<Value> = edits
        .iter()
        .enumerate()
        .map(|(index, edit)| {
            let pair = edit
                .as_array()
                .ok_or_else(|| format!("edits[{index}] is not a (oldText, newText) tuple"))?;
            if pair.len() != 2 {
                return Err(format!(
                    "edits[{index}] has {} elements, a tuple has 2",
                    pair.len()
                ));
            }
            let texts: Vec<&str> = pair
                .iter()
                .map(|text| {
                    text.as_str()
                        .ok_or_else(|| format!("edits[{index}] is not made of two strings"))
                })
                .collect::<Result<_, _>>()?;
            Ok(json!({ "oldText": texts[0], "newText": texts[1] }))
        })
        .collect::<Result<_, String>>()?;
    *edits = converted;
    Ok(args)
}

/// The model-facing result of a completed script. The console output can
/// carry external tool data, so it is escaped like other untrusted text.
fn shape_success(
    value: &MontyObject,
    state: &RunState,
    elapsed: Duration,
    untrusted: bool,
) -> String {
    let reference = value.as_ref();
    let mut output = match reference.as_str() {
        Some(text) => text.to_owned(),
        None if reference.type_name() == "NoneType" => String::new(),
        None => format!("{value}"),
    };
    let printed = state.printed();
    if !printed.is_empty() {
        if !output.is_empty() {
            output.push('\n');
        }
        if untrusted {
            output.push_str(&format!(
                "Console output:\n{}",
                printed.trim_end_matches('\n')
            ));
        } else {
            output.push_str(&format!(
                "<console_output>\n{}\n</console_output>",
                escape_xml(printed.trim_end_matches('\n'))
            ));
        }
    }
    let output = format!(
        "Script completed\nWall time {:.1} seconds\nOutput:\n{output}",
        elapsed.as_secs_f64()
    );
    spill_if_large(if untrusted {
        wrap_untrusted("codemode", &output)
    } else {
        output
    })
}

/// The model-facing result of a failed script: traceback, partial output, and
/// the calls already made, whose side effects stand.
fn shape_failure(err: MontyException, state: &RunState, untrusted: bool) -> String {
    let mut message = format!("Script failed\n{err}");
    let printed = state.printed();
    if !printed.is_empty() {
        // The complete failure message is capped after the traceback, console
        // output, and call summary have been assembled.
        if untrusted {
            message.push_str(&format!(
                "\nConsole output:\n{}",
                printed.trim_end_matches('\n')
            ));
        } else {
            message.push_str(&format!(
                "\n<console_output>\n{}\n</console_output>",
                escape_xml(printed.trim_end_matches('\n'))
            ));
        }
    }
    if state.calls.is_empty() {
        message.push_str("\nNo tool calls were made.");
    } else {
        let shown = state.calls.len().min(MAX_SUMMARY_CALLS);
        let more = state.calls.len() - shown;
        let listed = state.calls[..shown].join(", ");
        message.push_str(&format!("\nTool calls made before the failure: {listed}"));
        if more > 0 {
            message.push_str(&format!(" (+{more} more)"));
        }
    }
    spill_if_large(if untrusted {
        wrap_untrusted("codemode", &message)
    } else {
        message
    })
}

/// Keep head and tail of oversized output; the full final message goes to a
/// temp file. The cap is on encoded bytes after all framing and markers.
fn spill_if_large(output: String) -> String {
    if output.len() <= MAX_OUTPUT_BYTES {
        return output;
    }
    let total_chars = output.chars().count();
    let suffix = match crate::spill::write("codemode", "txt", output.as_bytes()) {
        Ok(path) => format!(
            "\n[output truncated, {total_chars} characters total, full output at {}]",
            path.display()
        ),
        Err(err) => format!(
            "\n[output truncated, {total_chars} characters total; the full output could not be \
             written: {err}]"
        ),
    };
    let mut each = (MAX_OUTPUT_BYTES / 2).min(total_chars / 2);
    loop {
        let head: String = output.chars().take(each).collect();
        let tail: String = output.chars().skip(total_chars - each).collect();
        let omitted = total_chars - each * 2;
        let candidate = format!("{head}\n[... {omitted} characters omitted ...]\n{tail}{suffix}");
        if candidate.len() <= MAX_OUTPUT_BYTES {
            return candidate;
        }
        if each == 0 {
            return truncate_utf8(candidate, MAX_OUTPUT_BYTES);
        }
        let overflow = candidate.len() - MAX_OUTPUT_BYTES;
        each = each.saturating_sub(overflow / 2 + 1);
    }
}
