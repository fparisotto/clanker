//! The `codemode` tool: a Python script runs in an in-process Monty sandbox
//! and calls the session's tools as host functions. Only what the script
//! prints or returns reaches the model.
//!
//! Nested calls flow through `handle_tool_call` unchanged: schema validation,
//! policy refusal and the approval gate apply as to direct calls. `bash` is
//! callable under the read-write policy (the approval gate serializes its
//! questions and the script previews its static commands); `codemode` itself
//! is bound but refused. See CODEMODE_V2_PLAN.md for the v2 changes: tools
//! return structured data to scripts, and the remaining v1 gaps: no crash
//! isolation, soft memory limit, sequential settling.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use monty::FunctionCall;
use monty::MontyRun;
use monty::RunProgress;
use monty_types::CallArgs;
use monty_types::CollectedStreams;
use monty_types::CompileOptions;
use monty_types::ExcType;
use monty_types::ExtFunctionResult;
use monty_types::MontyException;
use monty_types::MontyObject;
use monty_types::NameLookupResult;
use monty_types::ObjectRef;
use monty_types::OsFunctionCall;
use monty_types::OsPolicy;
use monty_types::PrintWriter;
use monty_types::ResourceLimits;
use monty_types::ResourceTracker;
use monty_types::SleepMode;
use serde_json::Map;
use serde_json::Value;
use serde_json::json;
use tokio::time::timeout;

use crate::llamacpp_client::ChatCompletionTool;
use crate::tools::SchemaMode;
use crate::tools::TOOL_BASH;
use crate::tools::TOOL_CODEMODE;
use crate::tools::TOOL_EDIT_FILE;
use crate::tools::TOOL_GREP;
use crate::tools::TOOL_LIST_DIR;
use crate::tools::TOOL_READ_FILE;
use crate::tools::TOOL_WEB_FETCH;
use crate::tools::TOOL_WEB_SEARCH;
use crate::tools::TOOL_WRITE_FILE;
use crate::tools::ToolContext;
use crate::tools::ToolOutput;
use crate::tools::ToolPolicy;
use crate::tools::handle_tool_call;

const SCRIPT_NAME: &str = "codemode.py";

/// The name the script reads the tool list under.
const ALL_TOOLS_NAME: &str = "ALL_TOOLS";

/// The most suspensions one run services. Monty does not enforce it
/// in-process, so this module counts and aborts past it.
const MAX_SUSPENSIONS: usize = 200;

/// The most characters of output the model sees inline; past it the full
/// output spills to a temp file. Small on purpose: the inline text enters the
/// chat history, so a cap near the context window would overflow the next
/// request (a single tool result must stay a small fraction of the window).
const MAX_OUTPUT_CHARS: usize = 40 * 1024;

/// The wall-clock backstop around the whole run, host calls included.
const CODEMODE_TIMEOUT: Duration = Duration::from_secs(90);

/// Monty execution limits: feed time, turn time, and the soft memory ceiling.
const MAX_FEED_DURATION: Duration = Duration::from_secs(60);
const MAX_TURN_DURATION: Duration = Duration::from_secs(30);
const MAX_MEMORY_BYTES: usize = 64 * 1024 * 1024;

/// The most nesting the sandbox-to-JSON converter walks; also the cycle guard.
const MAX_JSON_DEPTH: usize = 64;

/// The most tool calls the failure summary lists by name.
const MAX_SUMMARY_CALLS: usize = 20;

/// The refusal for a nested `bash` call in a read-only session.
const NO_BASH_READ_ONLY: &str =
    "bash is not available inside a codemode script or in a read-only session.";

/// The refusal for a nested `codemode` call.
const NO_NESTED_CODEMODE: &str =
    "codemode cannot call itself from inside a script. Write one script that does the work.";

/// The static `bash("...")` commands of a script, in source order. A scan of
/// the source, not a Python parse: commands built at runtime are simply not
/// previewed, and the approval gate still checks them at dispatch. The
/// preview is UX; the gate is enforcement.
pub fn preview_bash_commands(script: &str) -> Vec<String> {
    let mut commands = Vec::new();
    let mut rest = script;
    while let Some(start) = rest.find("bash(") {
        rest = &rest[start + "bash(".len()..];
        let rest = rest.trim_start();
        let Some(quote) = rest.chars().next() else {
            break;
        };
        if quote != '"' && quote != '\'' {
            continue;
        }
        // The literal runs to the matching unescaped quote; anything else
        // (a variable, an f-string) is not a static command.
        let mut body = String::new();
        let mut iter = rest.char_indices();
        iter.next();
        let mut closed = false;
        for (index, c) in iter.by_ref() {
            match c {
                '\\' => {
                    body.push_str(&rest[index..index + 2.min(rest.len() - index)]);
                }
                c if c == quote => {
                    closed = true;
                    break;
                }
                _ => {
                    body.push(c);
                }
            }
        }
        if closed {
            // The escapes stay as written: the preview shows the command the
            // model wrote, not its unescaped form.
            commands.push(body);
        }
    }
    commands
}

/// What a bound host function does when the script calls it.
enum HostTarget {
    /// Dispatch to this tool through `handle_tool_call`.
    Tool(&'static str),
    /// Refuse with this message, without dispatching.
    Refuse(&'static str),
    /// `store(key, value)` of the session store: a write, committed only
    /// when the script succeeds.
    Store,
    /// `load(key)` of the session store: a read, pending writes included.
    Load,
}

/// The name the script writes and reads the session store under.
const STORE_NAME: &str = "store";
const LOAD_NAME: &str = "load";

/// The most characters of JSON one stored value carries (Pi's cap).
const MAX_STORE_VALUE_CHARS: usize = 256 * 1024;

/// The most characters of JSON the whole store carries (Pi's cap).
const MAX_STORE_TOTAL_CHARS: usize = 1024 * 1024;

/// The advice the cap errors carry: the store is for small state.
const STORE_CAP_ADVICE: &str = "store() is for small state such as IDs or summaries. Keep large data \n\
     in variables, or write it to a file with a tool.";

/// The JSON key-value store codemode scripts share across calls of one
/// session. In-memory for the session lifetime, like `ApprovalGate`: not
/// part of the chat history, so it survives compaction; `/dump` records a
/// snapshot for debugging.
///
/// Writes are transactional: `run` applies them only when the script
/// completes. The mutex is short-lived — no lock is held across an await —
/// and a poisoned lock recovers its data, which is still a consistent store.
/// `Clone` shares the same entries: a session creates one store and hands
/// clones to its turns, the way the gate shares its `AllowSession` flag.
#[derive(Debug, Clone, Default)]
pub struct CodemodeStore {
    entries: Arc<std::sync::Mutex<BTreeMap<String, Value>>>,
}

impl CodemodeStore {
    /// The committed value of `key`, if any.
    pub fn get(&self, key: &str) -> Option<Value> {
        self.locked().get(key).cloned()
    }

    /// Apply committed writes: `Some(value)` stores, `None` deletes.
    pub fn apply(&self, writes: &BTreeMap<String, Option<Value>>) {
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

/// One pending nested call: a settled value, or the error text to raise.
struct PendingCall {
    output: Option<ToolOutput>,
    error: Option<String>,
}

/// One host function bound into the script, with its parameter names.
struct HostFn {
    name: &'static str,
    params: &'static [&'static str],
    target: HostTarget,
}

/// Every tool, plus `bash` and `codemode`, which are refused so a script
/// naming them gets a message instead of a `NameError`. Write tools are bound
/// under every policy; the read-only refusal comes from `handle_tool_call`.
fn host_functions(policy: ToolPolicy) -> Vec<HostFn> {
    vec![
        HostFn {
            name: TOOL_READ_FILE,
            params: &["path", "offset", "limit"],
            target: HostTarget::Tool(TOOL_READ_FILE),
        },
        HostFn {
            name: TOOL_LIST_DIR,
            params: &["path"],
            target: HostTarget::Tool(TOOL_LIST_DIR),
        },
        HostFn {
            name: TOOL_GREP,
            params: &["root", "glob", "regex"],
            target: HostTarget::Tool(TOOL_GREP),
        },
        HostFn {
            name: TOOL_WEB_SEARCH,
            params: &["query", "num_results", "recency_filter", "domain_filter"],
            target: HostTarget::Tool(TOOL_WEB_SEARCH),
        },
        HostFn {
            name: TOOL_WEB_FETCH,
            params: &["url"],
            target: HostTarget::Tool(TOOL_WEB_FETCH),
        },
        HostFn {
            name: TOOL_WRITE_FILE,
            params: &["path", "content"],
            target: HostTarget::Tool(TOOL_WRITE_FILE),
        },
        HostFn {
            name: TOOL_EDIT_FILE,
            params: &["path", "edits"],
            target: HostTarget::Tool(TOOL_EDIT_FILE),
        },
        HostFn {
            name: TOOL_BASH,
            params: &["command", "timeout"],
            target: match policy {
                ToolPolicy::ReadWrite => HostTarget::Tool(TOOL_BASH),
                ToolPolicy::ReadOnly => HostTarget::Refuse(NO_BASH_READ_ONLY),
            },
        },
        HostFn {
            name: TOOL_CODEMODE,
            params: &[],
            target: HostTarget::Refuse(NO_NESTED_CODEMODE),
        },
        HostFn {
            name: STORE_NAME,
            params: &["key", "value"],
            target: HostTarget::Store,
        },
        HostFn {
            name: LOAD_NAME,
            params: &["key"],
            target: HostTarget::Load,
        },
    ]
}

/// `ALL_TOOLS`: the advertised tools as `{name, description}` dicts, from the
/// same list the provider sees.
fn all_tools(policy: ToolPolicy) -> MontyObject {
    let tools = policy
        .schemas(SchemaMode::Standard)
        .into_iter()
        .filter_map(|tool| match tool {
            ChatCompletionTool::Function { function } => Some(MontyObject::dict([
                (
                    MontyObject::string("name"),
                    MontyObject::string(function.name),
                ),
                (
                    MontyObject::string("description"),
                    MontyObject::string(function.description),
                ),
            ])),
            ChatCompletionTool::Custom { .. } => None,
        });
    MontyObject::list(tools)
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
    /// Calls answered with `resume_pending`, keyed by `call_id`. An entry
    /// with `data: None` and no shape is the error text: the settle path
    /// raises it as a catchable exception.
    pending: HashMap<u32, PendingCall>,
    /// Suspensions serviced so far, against `RunLimits::max_suspensions`.
    suspensions: usize,
    /// Everything the script printed.
    streams: CollectedStreams,
    /// The `store()` writes of this script, `None` deleting. Applied to the
    /// session store only when the script completes; a failed script's
    /// writes die with the run.
    writes: BTreeMap<String, Option<Value>>,
}

impl RunState {
    fn writer(&mut self) -> PrintWriter<'_> {
        PrintWriter::collect_streams(&mut self.streams)
    }

    /// Everything printed so far, in order.
    fn printed(&self) -> String {
        self.streams
            .entries()
            .iter()
            .map(|(_, text)| text.as_str())
            .collect()
    }
}

/// The limits of one run; `Default` is what production uses. The integration
/// tests lower the durations so the limit paths run fast.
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

/// Run one script in the sandbox and shape the result for the model.
pub async fn run(
    script: &str,
    policy: ToolPolicy,
    mode: SchemaMode,
    root_dir: &Path,
    ctx: &ToolContext<'_>,
    limits: &RunLimits,
) -> Result<ToolOutput, String> {
    let functions = host_functions(policy);
    let input_names: Vec<String> = functions
        .iter()
        .map(|function| function.name.to_owned())
        .chain([ALL_TOOLS_NAME.to_owned()])
        .collect();
    // `store` and `load` bind as plain functions (the script calls them
    // without `await`); everything else is async so `asyncio.gather` works.
    let inputs: Vec<MontyObject> = functions
        .iter()
        .map(|function| match function.target {
            HostTarget::Store | HostTarget::Load => MontyObject::function(function.name, None),
            _ => MontyObject::async_function(function.name, None),
        })
        .chain([all_tools(policy)])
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
    };
    let started = Instant::now();
    let progress = runner
        .start(
            inputs,
            ResourceTracker::new(resource_limits),
            state.writer(),
        )
        .map_err(|err| shape_failure(err, &state))?;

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
                text: shape_success(&value, &state, started.elapsed()),
                data: None,
            })
        }
        Err(err) => Err(shape_failure(err, &state)),
    }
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
        progress = match progress {
            RunProgress::Complete(value) => return Ok(value),
            RunProgress::FunctionCall(call) => {
                state.suspensions += 1;
                if state.suspensions > limits.max_suspensions {
                    let exc = cap_exception(limits);
                    return Err(abort(call.abort(exc.clone(), state.writer()), &exc));
                }
                drive_function_call(call, functions, dispatch, state).await?
            }
            RunProgress::OsCall(os) => {
                state.suspensions += 1;
                if state.suspensions > limits.max_suspensions {
                    let exc = cap_exception(limits);
                    return Err(abort(os.abort(exc.clone(), state.writer()), &exc));
                }
                // Imports get `ModuleNotFoundError` from `NotFound`; every
                // other OS call gets a refusal. The sandbox has no filesystem,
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
                state.suspensions += 1;
                if state.suspensions > limits.max_suspensions {
                    let exc = cap_exception(limits);
                    return Err(abort(lookup.abort(exc.clone(), state.writer()), &exc));
                }
                // The bindings cover every tool name; an undefined name is a
                // script bug and raises `NameError`.
                match lookup.resume(NameLookupResult::Undefined, state.writer()) {
                    Ok(progress) => progress,
                    Err(err) => return Err(err),
                }
            }
            RunProgress::ResolveFutures(waiting) => {
                state.suspensions += 1;
                if state.suspensions > limits.max_suspensions {
                    let exc = cap_exception(limits);
                    return Err(abort(waiting.abort(exc.clone(), state.writer()), &exc));
                }
                // v1 settles the recorded calls sequentially in arrival order.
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
        HostTarget::Tool(tool_name) => *tool_name,
        HostTarget::Store => return drive_store(call, function, dispatch, state),
        HostTarget::Load => return drive_load(call, function, dispatch, state),
    };

    let args = call_args_to_json(tool_name, function.params, &call.args).and_then(|args| {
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

    state
        .calls
        .push(format!("{tool_name}({} args)", arg_count(&args)));
    let result = handle_tool_call(
        dispatch.policy,
        dispatch.mode,
        dispatch.root_dir,
        tool_name,
        &raw_args,
        dispatch.ctx,
    )
    .await;
    answer(call, state, result)
}

/// `store(key, value)`: record the write (or the delete, for `None`) in the
/// run's pending writes; `run` commits them only on success. Settles with
/// `None`, synchronously: the call has no `await`, so it settles with
/// `resume`, not the eager/pending split of [`answer`].
fn drive_store(
    call: FunctionCall,
    function: &HostFn,
    dispatch: &Dispatch<'_>,
    state: &mut RunState,
) -> Result<RunProgress, MontyException> {
    let args = match call_args_to_json(STORE_NAME, function.params, &call.args) {
        Ok(args) => args,
        Err(err) => {
            return answer_exception(
                call,
                state,
                MontyException::new(ExcType::TypeError, Some(err)),
            );
        }
    };
    let Some(key) = args.get("key").and_then(Value::as_str) else {
        return answer_exception(
            call,
            state,
            MontyException::new(
                ExcType::TypeError,
                Some("store() key must be a string".into()),
            ),
        );
    };
    let key = key.to_owned();
    let Some(value) = args.get("value").cloned() else {
        return answer_exception(
            call,
            state,
            MontyException::new(
                ExcType::TypeError,
                Some("store() takes a key and a value".into()),
            ),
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
    let args = match call_args_to_json(LOAD_NAME, function.params, &call.args) {
        Ok(args) => args,
        Err(err) => {
            return answer_exception(
                call,
                state,
                MontyException::new(ExcType::TypeError, Some(err)),
            );
        }
    };
    let Some(key) = args.get("key").and_then(Value::as_str) else {
        return answer_exception(
            call,
            state,
            MontyException::new(
                ExcType::TypeError,
                Some("load() key must be a string".into()),
            ),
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

/// Apply writes to a prospective store: `Some(value)` stores, `None`
/// deletes. Used by the cap checks; the commit reuses it on the real store.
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

/// The exception an abort ended the run with. An uncatchable raise cannot
/// produce progress; the `Ok` arm keeps the function total.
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
        return ExtFunctionResult::Error(MontyException::new(ExcType::RuntimeError, Some(err)));
    }
    match pending.output {
        Some(output) => match output.data {
            Some(value) => ExtFunctionResult::Return(value_to_monty(&value, 0)),
            None => ExtFunctionResult::Return(MontyObject::string(output.text)),
        },
        None => ExtFunctionResult::Error(MontyException::new(
            ExcType::RuntimeError,
            Some("internal: pending call lost".to_owned()),
        )),
    }
}

/// A settled tool result as the sandbox sees it: a value, or a catchable
/// exception carrying the error text.
fn to_py_result(result: Result<ToolOutput, String>) -> Result<MontyObject, MontyException> {
    result
        .map(|output| match output.data {
            Some(value) => value_to_monty(&value, 0),
            None => MontyObject::string(output.text),
        })
        .map_err(|err| MontyException::new(ExcType::RuntimeError, Some(err)))
}

/// The number of arguments of the JSON the tool will receive.
fn arg_count(args: &Value) -> usize {
    args.as_object().map_or(0, |map| map.len())
}

/// The call's arguments as the JSON object the tool's schema expects:
/// positionals mapped to the parameter names in order, kwargs by name.
fn call_args_to_json(name: &str, params: &[&str], args: &CallArgs) -> Result<Value, String> {
    let mut map = Map::new();
    for (index, value) in args.args().enumerate() {
        let Some(param) = params.get(index) else {
            return Err(format!(
                "Tool '{name}' takes at most {} argument(s), got {}",
                params.len(),
                args.args().len()
            ));
        };
        map.insert((*param).to_owned(), to_json(&value, 0));
    }
    for (key, value) in args.kwargs() {
        let Some(key) = key.as_str() else {
            return Err(format!(
                "Tool '{name}' was called with a keyword argument that is not a string"
            ));
        };
        if !params.contains(&key) {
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

/// The model-facing result of a completed script.
fn shape_success(value: &MontyObject, state: &RunState, elapsed: Duration) -> String {
    let reference = value.as_ref();
    let mut output = match reference.as_str() {
        // A final string reads as its text, not its repr.
        Some(text) => text.to_owned(),
        None if reference.type_name() == "NoneType" => String::new(),
        None => format!("{value}"),
    };
    let printed = state.printed();
    if !printed.is_empty() {
        if !output.is_empty() {
            output.push('\n');
        }
        output.push_str(&format!(
            "<console_output>\n{}\n</console_output>",
            printed.trim_end_matches('\n')
        ));
    }
    let output = spill_if_large(output);
    format!(
        "Script completed\nWall time {:.1} seconds\nOutput:\n{output}",
        elapsed.as_secs_f64()
    )
}

/// The model-facing result of a failed script: traceback, partial output, and
/// the calls already made, whose side effects stand.
fn shape_failure(err: MontyException, state: &RunState) -> String {
    let mut message = format!("Script failed\n{err}");
    let printed = state.printed();
    if !printed.is_empty() {
        message.push_str(&format!(
            "\n<console_output>\n{}\n</console_output>",
            printed.trim_end_matches('\n')
        ));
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
    message
}

/// Keep head and tail of oversized output; the full text goes to a temp file.
fn spill_if_large(output: String) -> String {
    let total = output.chars().count();
    if total <= MAX_OUTPUT_CHARS {
        return output;
    }
    let half = MAX_OUTPUT_CHARS / 2;
    let head: String = output.chars().take(half).collect();
    let tail: String = output.chars().skip(total - half).collect();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos());
    let path = std::env::temp_dir().join(format!("clanker-codemode-{nanos}.txt"));
    match std::fs::write(&path, &output) {
        Ok(()) => format!(
            "{head}\n[... {} characters omitted ...]\n{tail}\n[output truncated, \
             {total} characters total, full output at {}]",
            total - MAX_OUTPUT_CHARS,
            path.display()
        ),
        Err(err) => format!(
            "{head}\n[... output omitted ...]\n{tail}\n[output truncated, {total} characters \
             total; the full output could not be written: {err}]"
        ),
    }
}
