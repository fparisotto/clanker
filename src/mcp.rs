//! MCP server support: the `mcp.json` config, the stdio and streamable-HTTP
//! clients, and the tool registry the dispatch and codemode read. The project
//! directory's `.mcp.json` layers over the global config: an entry replaces
//! the same-named global entry, matched by the exact name.
//!
//! One client per server, `tools/call` serialized per server behind a mutex:
//! the stdio client is request/response under that lock, with no background
//! reader and no correlation map. A hand-rolled client covers the three RPCs
//! the session needs (`initialize`, `tools/list`, `tools/call`); the trait is
//! object-safe so a test fake is just another impl. Bearer auth is a config
//! header with `${VAR}` expansion; there is no OAuth. The deprecated HTTP+SSE
//! transport (2024-11-05) is not implemented: its `endpoint` frame fails the
//! connect with a name instead of a timeout.
//!
//! A configured server is operator config, so MCP results carry no web taint.
//! Profiles filter tools; they do not sandbox the server process or its access.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::future::Future;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use crate::llamacpp_client::{ChatCompletionTool, FunctionTool};
use crate::text::{previous_char_boundary, truncate_utf8};
use crate::tools::{ToolOutput, ToolPolicy, parse_tool_args};

use anyhow::Context;
use futures_util::StreamExt;
use reqwest::Url;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout};
use tokio::sync::Mutex;
use tokio::time::timeout;

/// The prefix every exposed MCP tool name carries. It guarantees a letter
/// start, so every name is a valid Python identifier for the codemode binding
/// and cannot collide with a built-in tool name.
pub const MCP_PREFIX: &str = "mcp__";

/// The protocol version the client proposes; whatever the server echoes is
/// recorded and sent from then on.
const PROTOCOL_VERSION: &str = "2025-06-18";

/// The connect budget of one server: spawn plus handshake.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// The budget of one `tools/list`, all pages.
const LIST_TIMEOUT: Duration = Duration::from_secs(30);

/// The budget of one `tools/call`. A codemode script has a 90 s wall clock,
/// so one slow server call consumes most of a script's budget.
const CALL_TIMEOUT: Duration = Duration::from_secs(60);

/// The most `tools/list` pages one server may serve.
const MAX_LIST_PAGES: usize = 100;

/// The most tools one server may offer; past it the server is dropped.
const MAX_TOOLS: usize = 100;

/// The cap of one exposed tool name.
const NAME_CAP: usize = 64;

/// The most stderr bytes kept of a stdio server, as its failure tail. An
/// unread stderr pipe fills at 64 KiB and blocks the child, so the drain task
/// is not optional.
const STDERR_TAIL_BYTES: usize = 2 * 1024;

/// The cap of one MCP result text; past it the head and tail are kept and the
/// full text spills to a temp file the result names.
const MCP_MAX_RESULT_BYTES: usize = 20 * 1024;

/// The most bytes one SSE event may carry: a JSON-RPC reply, tool schemas
/// included, is far below it.
const SSE_MAX_FRAME_BYTES: usize = 4 * 1024 * 1024;

/// The cap of the prompt section.
const PROMPT_SECTION_MAX: usize = 4 * 1024;

/// The JSON-RPC version every message carries.
const JSONRPC: &str = "2.0";

/// How a server's tools reach the model: `codemode` binds them into codemode
/// scripts only, `direct` additionally advertises them as first-class tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Exposure {
    #[default]
    Codemode,
    Direct,
}

/// The transport a server speaks. The offline profile admits stdio only: a
/// streamable-HTTP server is a network call in the same class as `web_fetch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transport {
    Stdio,
    Http,
}

/// One `mcp.json` file: the cross-agent `mcpServers` map.
#[derive(Debug, Deserialize)]
pub struct McpConfig {
    /// The servers the file names, keyed by their `mcp.json` name.
    #[serde(default, rename = "mcpServers")]
    pub servers: BTreeMap<String, McpServerEntry>,
}

/// One server entry of `mcp.json`. Unknown keys are ignored on purpose: other
/// agents add fields, and a key clanker does not read is inert. Never add
/// `deny_unknown_fields`.
#[derive(Debug, Deserialize)]
pub struct McpServerEntry {
    /// The executable of a stdio server, one program found on `PATH`, not a
    /// shell string.
    pub command: Option<String>,

    /// The arguments of a stdio server.
    pub args: Option<Vec<String>>,

    /// Environment of a stdio server, `${VAR}` expanded from the process env.
    pub env: Option<BTreeMap<String, String>>,

    /// The URL of a streamable-HTTP server.
    pub url: Option<String>,

    /// Extra request headers, `${VAR}` expanded: `"Authorization": "Bearer
    /// ${TOKEN}"` is the whole auth story.
    pub headers: Option<BTreeMap<String, String>>,

    /// The working directory of a stdio server.
    pub cwd: Option<String>,

    /// How the tools reach the model; `codemode` is the default.
    #[serde(default)]
    pub exposure: Option<Exposure>,

    /// `false` skips the server entirely.
    #[serde(default)]
    pub enabled: Option<bool>,
}

/// One tool a server advertises, before clanker names it.
#[derive(Clone)]
pub struct RemoteTool {
    /// The name the server gives the tool, before clanker namespaces it.
    pub name: String,
    /// The description the server advertises.
    pub description: String,
    /// The JSON Schema of the arguments.
    pub schema: Value,
    /// The structured output shape, when the server declares one.
    pub output_schema: Option<Value>,
    /// `annotations.readOnlyHint == true`.
    pub read_only: bool,
    /// `annotations.destructiveHint == true`.
    pub destructive: bool,
}

/// One `tools/call` reply, before the dispatch maps it.
#[derive(Clone)]
pub struct CallToolResult {
    /// Whether the server flagged the reply as an error.
    pub is_error: bool,
    /// The text content blocks of the reply, joined.
    pub text: String,
    /// The `structuredContent` of the reply, when present.
    pub structured: Option<Value>,
}

/// The future of [`McpClient::list_tools`].
pub type ListFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Vec<RemoteTool>, String>> + Send + 'a>>;

type RpcFuture<'a> = Pin<Box<dyn Future<Output = Result<Value, String>> + Send + 'a>>;

/// The future of [`McpClient::call`].
pub type CallFuture<'a> = Pin<Box<dyn Future<Output = Result<CallToolResult, String>> + Send + 'a>>;

/// A prepared server: the pair a connection yields plus its remote tools.
type Prepared = (
    String,
    Exposure,
    Transport,
    Arc<dyn McpClient>,
    Vec<RemoteTool>,
);

/// One MCP server connection: the two RPCs the session needs. Object-safe on
/// purpose (no `async-trait`), so the registry holds `Arc<dyn McpClient>` and
/// a test fake is just another impl.
pub trait McpClient: Send + Sync {
    /// The tools the server advertises, all pages.
    fn list_tools(&self) -> ListFuture<'_>;

    /// One tool call with JSON arguments.
    fn call<'a>(&'a self, tool: &'a str, args: Value) -> CallFuture<'a>;
}

/// The stdio client of one server: newline-delimited JSON over the child's
/// stdio. Calls are serialized, so a request writes one line and reads lines
/// until the reply whose `id` matches; there is no background reader.
pub(crate) struct StdioClient {
    inner: Mutex<StdioInner>,
    stderr_tail: Arc<Mutex<String>>,
    pid: Option<u32>,
}

struct StdioInner {
    /// Held to keep the child handle alive: dropping `Child` would run its
    /// `kill_on_drop`. `StdioClient::drop`'s `killpg` runs before this field
    /// drops, so the whole process group dies first.
    #[allow(dead_code)]
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u32,
}

/// The streamable-HTTP client of one server. The negotiated protocol version
/// and the session id travel on every later request.
pub(crate) struct HttpClient {
    http: reqwest::Client,
    url: String,
    headers: Vec<(String, String)>,
    state: Mutex<HttpState>,
}

struct HttpState {
    version: String,
    session: Option<String>,
    next_id: u32,
}

/// One resolved server entry: the transport with its `${VAR}` expansion and
/// path handling applied.
enum Entry {
    Stdio(StdioServer),
    Http(HttpServer),
}

/// A stdio server: one executable found on `PATH`, not a shell string.
pub(crate) struct StdioServer {
    program: String,
    args: Vec<String>,
    env: BTreeMap<String, String>,
    cwd: Option<PathBuf>,
}

/// A streamable-HTTP server: the URL and the expanded request headers.
pub(crate) struct HttpServer {
    url: String,
    headers: Vec<(String, String)>,
}

/// One connected server and its tools, in sorted tool order.
struct Server {
    name: String,
    exposure: Exposure,
    transport: Transport,
    client: Arc<dyn McpClient>,
    call_lock: Mutex<()>,
    tools: Vec<Tool>,
}

/// One tool of a connected server, under its exposed name.
pub struct Tool {
    /// The name the server knows the tool by; calls carry it.
    pub name: String,

    /// The name calls and scripts use: `mcp__<server>__<tool>`, sanitized and
    /// capped.
    pub exposed: String,

    /// The description the server sent.
    pub description: String,

    /// The `inputSchema` the server sent, advertised as-is for `direct`
    /// exposure.
    pub schema: Value,

    /// The `outputSchema` the server sent, if it declares a structured result.
    pub output_schema: Option<Value>,

    /// The keyword parameters of the codemode binding: the `properties` keys
    /// of the schema, in order.
    pub params: Vec<String>,

    /// `annotations.readOnlyHint == true`.
    pub read_only: bool,

    /// `annotations.destructiveHint == true`.
    pub destructive: bool,
}

/// The connected MCP servers of a session, plus the diagnostics of the
/// servers and entries that failed. `Debug` renders names and counts only:
/// the clients carry the expanded env and headers, the secrets.
#[derive(Default)]
pub struct McpRegistry {
    servers: Vec<Server>,
    diagnostics: Vec<String>,
}

/// A JSON-RPC request; a notification carries no `id` and gets no reply.
#[derive(Serialize)]
struct RpcRequest<'a> {
    jsonrpc: &'static str,

    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<u32>,

    method: &'a str,

    params: Value,
}

impl fmt::Display for Exposure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Codemode => f.write_str("codemode"),
            Self::Direct => f.write_str("direct"),
        }
    }
}

impl fmt::Debug for McpRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let servers = self
            .servers
            .iter()
            .map(|server| (&server.name, server.tools.len()))
            .collect::<Vec<_>>();
        f.debug_struct("McpRegistry")
            .field("servers", &servers)
            .field("diagnostics", &self.diagnostics)
            .finish()
    }
}

impl McpRegistry {
    /// A registry over prepared `(name, exposure, transport, client)` pairs:
    /// the tools are listed from each client and named, as at boot. The test
    /// fake is just another `McpClient`.
    pub async fn from_prepared(
        servers: Vec<(String, Exposure, Transport, Arc<dyn McpClient>)>,
    ) -> Result<Self, String> {
        let mut prepared = Vec::new();
        for (name, exposure, transport, client) in servers {
            let tools = client
                .list_tools()
                .await
                .map_err(|err| format!("server '{name}': failed: {err}"))?;
            prepared.push((name, exposure, transport, client, tools));
        }
        Ok(Self {
            servers: build_servers(prepared),
            diagnostics: Vec::new(),
        })
    }

    /// True when no server connected and nothing failed: the session had no
    /// MCP config, or it configured none.
    pub fn is_empty(&self) -> bool {
        self.servers.is_empty() && self.diagnostics.is_empty()
    }

    /// The number of connected servers.
    pub fn server_count(&self) -> usize {
        self.servers.len()
    }

    /// The number of tools across the connected servers.
    pub fn tool_count(&self) -> usize {
        self.servers.iter().map(|server| server.tools.len()).sum()
    }

    /// The diagnostics of the servers and entries that failed.
    pub fn diagnostics(&self) -> &[String] {
        &self.diagnostics
    }

    /// The exposed tool names, in registry order.
    pub fn exposed_names(&self) -> Vec<String> {
        self.servers
            .iter()
            .flat_map(|server| server.tools.iter())
            .map(|tool| tool.exposed.clone())
            .collect()
    }

    /// Every tool of every server, for the codemode binding and `ALL_TOOLS`.
    /// The policy refusals live in [`McpRegistry::dispatch`], so a script
    /// naming a refused tool gets the same error a direct call would.
    pub fn exposed_tools(&self) -> impl Iterator<Item = &Tool> {
        self.servers.iter().flat_map(|server| server.tools.iter())
    }

    /// The tools to advertise to the model: the `direct` servers' tools the
    /// profile would allow. Advertising a tool the dispatch would refuse
    /// wastes prompt space and invites the call.
    pub fn advertised(&self, policy: ToolPolicy) -> Vec<ChatCompletionTool> {
        self.servers
            .iter()
            .filter(|server| server.exposure == Exposure::Direct)
            .flat_map(|server| {
                server
                    .tools
                    .iter()
                    .filter(|tool| tool_allowed(policy, server.transport, tool))
            })
            .map(|tool| {
                ChatCompletionTool::Function {
                    function: FunctionTool {
                        name: tool.exposed.clone(),
                        description: tool.description.clone(),
                        // The schema is advertised as the server sent it; a
                        // server that emits `$defs` or `anyOf` produces a
                        // schema an engine building a grammar may reject, and
                        // `exposure: "codemode"` is the escape hatch.
                        parameters: Some(tool.schema.clone()),
                        strict: None,
                    },
                }
            })
            .collect()
    }

    /// The prompt section: one line per connected server, one per failure,
    /// and the tool names of every `direct` server — the prompt's only record
    /// of them. `None` when the session has no MCP servers at all.
    pub fn prompt_section(&self, policy: ToolPolicy) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let mut lines = vec!["MCP servers:".to_owned()];
        for server in &self.servers {
            let count = server
                .tools
                .iter()
                .filter(|tool| tool_allowed(policy, server.transport, tool))
                .count();
            lines.push(format!(
                "- {} · {} · {count} tools",
                server.name, server.exposure
            ));
        }
        for diagnostic in &self.diagnostics {
            lines.push(format!("- {diagnostic}"));
        }
        let direct = self
            .servers
            .iter()
            .filter(|server| server.exposure == Exposure::Direct)
            .flat_map(|server| {
                server
                    .tools
                    .iter()
                    .filter(|tool| tool_allowed(policy, server.transport, tool))
                    .map(|tool| tool.exposed.as_str())
            })
            .collect::<Vec<_>>();
        if !direct.is_empty() {
            lines.push(format!("Direct MCP tools: {}", direct.join(", ")));
        }
        let section = lines.join("\n");
        Some(cap_section(&section))
    }

    /// Dispatch one exposed tool call: the policy check, the per-server lock,
    /// the call timeout and the result mapping. `raw_args` is the model's
    /// argument string, parsed here so the error names the tool.
    pub async fn dispatch(
        &self,
        policy: ToolPolicy,
        name: &str,
        raw_args: &str,
    ) -> Result<ToolOutput, String> {
        let Some((server, tool)) = self.find(name) else {
            let exposed = self.exposed_names();
            if exposed.is_empty() {
                return Err(format!(
                    "Unknown MCP tool '{name}': this session has no MCP tools."
                ));
            }
            return Err(format!(
                "Unknown MCP tool '{name}'. MCP tools in this session: {}",
                exposed.join(", ")
            ));
        };
        if !tool_allowed(policy, server.transport, tool) {
            return Err(policy_refusal(policy, &server.name, tool));
        }
        let args = parse_tool_args(name, raw_args)?;
        if !args.is_object() {
            return Err(format!("Arguments of tool '{name}' must be a JSON object"));
        }
        let _guard = server.call_lock.lock().await;
        let result = timeout(CALL_TIMEOUT, server.client.call(&tool.name, args))
            .await
            .map_err(|_| {
                format!(
                    "Tool call '{name}' timed out after {} seconds",
                    CALL_TIMEOUT.as_secs()
                )
            })?
            .map_err(|err| cap_result_text(format!("Tool '{name}' failed: {err}")))?;
        if result.is_error {
            let text = if result.text.trim().is_empty() {
                "the server reported an error with no message".to_owned()
            } else {
                cap_result_text(result.text)
            };
            return Err(text);
        }
        let parsed_text = parse_json_object_or_array(&result.text);
        let json_text = parsed_text.is_some();
        let structured_from_text = result.structured.is_none() && json_text;
        let structured = result.structured.or(parsed_text);
        if json_text {
            Ok(cap_json_result(
                result.text,
                structured,
                structured_from_text,
            ))
        } else {
            Ok(ToolOutput {
                text: cap_result_text(result.text),
                data: cap_structured(structured),
            })
        }
    }

    fn find(&self, name: &str) -> Option<(&Server, &Tool)> {
        self.servers.iter().find_map(|server| {
            server
                .tools
                .iter()
                .find(|tool| tool.exposed == name)
                .map(|tool| (server, tool))
        })
    }
}

impl StdioClient {
    /// Spawn the server and run the handshake: `initialize`, then the
    /// `notifications/initialized` notification. The stderr drain starts with
    /// the spawn.
    pub(crate) async fn connect(server: &StdioServer) -> Result<Self, String> {
        let mut command = std::process::Command::new(&server.program);
        command
            .args(&server.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (key, value) in &server.env {
            command.env(key.as_str(), value.as_str());
        }
        if let Some(cwd) = &server.cwd {
            command.current_dir(cwd);
        }
        // The child leads its own process group, so the drop's `killpg` takes
        // the whole wrapper tree (`npx` and its `node` child included).
        #[cfg(unix)]
        command.process_group(0);
        let mut child = tokio::process::Command::from(command)
            .kill_on_drop(true)
            .spawn()
            .map_err(|err| format!("Failed to spawn '{}': {err}", server.program))?;
        let pid = child.id();
        let Some(stdin) = child.stdin.take() else {
            return Err("the server has no stdin".to_owned());
        };
        let Some(stdout) = child.stdout.take() else {
            return Err("the server has no stdout".to_owned());
        };
        let Some(stderr) = child.stderr.take() else {
            return Err("the server has no stderr".to_owned());
        };
        let stderr_tail = Arc::new(Mutex::new(String::new()));
        tokio::spawn(drain_stderr(stderr, stderr_tail.clone()));
        let client = Self {
            inner: Mutex::new(StdioInner {
                child,
                stdin,
                stdout: BufReader::new(stdout),
                next_id: 0,
            }),
            stderr_tail,
            pid,
        };
        match timeout(CONNECT_TIMEOUT, client.initialize()).await {
            Ok(Ok(())) => {}
            Ok(Err(err)) => return Err(client.fail(err).await),
            Err(_) => {
                return Err(format!(
                    "the handshake timed out after {} seconds",
                    CONNECT_TIMEOUT.as_secs()
                ));
            }
        }
        Ok(client)
    }
}

impl McpClient for StdioClient {
    fn list_tools(&self) -> ListFuture<'_> {
        Box::pin(list_all_tools(|params| {
            Box::pin(self.request("tools/list", params))
        }))
    }

    fn call<'a>(&'a self, tool: &'a str, args: Value) -> CallFuture<'a> {
        Box::pin(async move {
            let result = self
                .request("tools/call", json!({ "name": tool, "arguments": args }))
                .await?;
            Ok(map_call_result(&result))
        })
    }
}

impl StdioClient {
    /// The handshake: propose the protocol version, record what the server
    /// echoes, then send the initialized notification. Waiting for a reply to
    /// the notification would deadlock.
    async fn initialize(&self) -> Result<(), String> {
        let reply = self.request("initialize", initialize_params()).await?;
        let _version = reply
            .get("protocolVersion")
            .and_then(Value::as_str)
            .unwrap_or(PROTOCOL_VERSION);
        self.notify("notifications/initialized").await
    }

    /// One request/response exchange under the inner lock: write one line,
    /// read lines until the reply whose `id` matches, skipping notifications
    /// and stale replies. Malformed output fails the server rather than being
    /// mistaken for a reply. A server request is answered with error `-32601`
    /// so it cannot block the loop.
    async fn request(&self, method: &str, params: Value) -> Result<Value, String> {
        let result = async {
            let mut inner = self.inner.lock().await;
            inner.next_id += 1;
            let id = inner.next_id;
            let request = RpcRequest {
                jsonrpc: JSONRPC,
                id: Some(id),
                method,
                params,
            };
            let line = serde_json::to_string(&request)
                .map_err(|err| format!("Failed to serialize the {method} request: {err}"))?;
            write_line(&mut inner.stdin, &line).await?;
            loop {
                let line = read_stdio_line(&mut inner.stdout)
                    .await?
                    .ok_or_else(|| "the server closed its stdout".to_owned())?;
                let line = std::str::from_utf8(&line)
                    .map_err(|err| format!("The server's stdout is not UTF-8: {err}"))?;
                if line.trim().is_empty() {
                    continue;
                }
                let value = serde_json::from_str::<Value>(line.trim())
                    .map_err(|err| format!("Failed to parse the server's stdout: {err}"))?;
                if !value.is_object() {
                    return Err("the server's stdout is not a JSON-RPC object".to_owned());
                }
                if value.get("method").is_some() && value.get("id").is_some() {
                    let reply = json!({
                        "jsonrpc": JSONRPC,
                        "id": value["id"],
                        "error": { "code": -32601, "message": "this client does not accept server requests" },
                    });
                    let line = serde_json::to_string(&reply)
                        .map_err(|err| format!("Failed to serialize the refusal: {err}"))?;
                    write_line(&mut inner.stdin, &line).await?;
                    continue;
                }
                if value.get("id").and_then(Value::as_u64) != Some(u64::from(id)) {
                    continue;
                }
                if let Some(error) = value.get("error") {
                    let message = error
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("no message");
                    return Err(format!("{method} failed: {message}"));
                }
                return match value.get("result") {
                    Some(result) => Ok(result.clone()),
                    None => Err(format!(
                        "protocol error: the {method} reply carries neither result nor error"
                    )),
                };
            }
        }
        .await;
        match result {
            Ok(value) => Ok(value),
            Err(err) => Err(self.fail(err).await),
        }
    }

    /// A notification: no `id`, no reply expected.
    async fn notify(&self, method: &str) -> Result<(), String> {
        let request = RpcRequest {
            jsonrpc: JSONRPC,
            id: None,
            method,
            params: json!({}),
        };
        let line = serde_json::to_string(&request)
            .map_err(|err| format!("Failed to serialize the {method} notification: {err}"))?;
        let mut inner = self.inner.lock().await;
        write_line(&mut inner.stdin, &line).await
    }

    /// The failure text with the stderr tail: what a failure report names.
    async fn fail(&self, err: String) -> String {
        let tail = self.stderr_tail.lock().await;
        let tail = tail.trim_end();
        if tail.is_empty() {
            err
        } else {
            format!("{err}\nstderr: {tail}")
        }
    }
}

impl Drop for StdioClient {
    fn drop(&mut self) {
        // `kill_on_drop` kills only the direct child, so an `npx` wrapper
        // would orphan its `node` child. The child was spawned as its own
        // group leader, so the pid from `Child::id()` is the pgid and `killpg`
        // takes the whole tree. The client never waits on the child, so the
        // pid cannot have been reaped and reused. `kill_process_group` is
        // still nightly, so this is the one `unsafe` block.
        #[cfg(unix)]
        if let Some(pid) = self.pid {
            // TODO: replace me once we have something similar on std
            unsafe {
                libc::killpg(pid as i32, libc::SIGKILL);
            }
        }
    }
}

impl HttpClient {
    /// Build the client and run the handshake, recording the negotiated
    /// protocol version and any session id.
    pub(crate) async fn connect(server: &HttpServer) -> Result<Self, String> {
        let url = Url::parse(&server.url)
            .map_err(|err| format!("Invalid URL '{}': {err}", server.url))?;
        if !matches!(url.scheme(), "http" | "https") {
            return Err(format!(
                "URL '{}' must be HTTP(S), got scheme '{}'",
                server.url,
                url.scheme()
            ));
        }
        let http = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .build()
            .map_err(|err| format!("Failed to build the HTTP client: {err}"))?;
        let client = Self {
            http,
            url: server.url.clone(),
            headers: server.headers.clone(),
            state: Mutex::new(HttpState {
                version: PROTOCOL_VERSION.to_owned(),
                session: None,
                next_id: 0,
            }),
        };
        timeout(CONNECT_TIMEOUT, client.initialize())
            .await
            .map_err(|_| {
                format!(
                    "the handshake timed out after {} seconds",
                    CONNECT_TIMEOUT.as_secs()
                )
            })??;
        Ok(client)
    }

    /// The handshake: propose the protocol version, record what the server
    /// echoes, then send the initialized notification. Boxed: the 404 retry
    /// of `request` calls it again, and async-fn recursion needs a box.
    fn initialize(&self) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + '_>> {
        Box::pin(async move {
            let reply = self
                .request("initialize", initialize_params(), true)
                .await?;
            let version = reply
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or(PROTOCOL_VERSION)
                .to_owned();
            self.state.lock().await.version = version;
            self.notify("notifications/initialized").await
        })
    }
}

impl McpClient for HttpClient {
    fn list_tools(&self) -> ListFuture<'_> {
        Box::pin(list_all_tools(|params| {
            Box::pin(self.request("tools/list", params, false))
        }))
    }

    fn call<'a>(&'a self, tool: &'a str, args: Value) -> CallFuture<'a> {
        Box::pin(async move {
            let result = self
                .request(
                    "tools/call",
                    json!({ "name": tool, "arguments": args }),
                    false,
                )
                .await?;
            Ok(map_call_result(&result))
        })
    }
}

impl HttpClient {
    /// One RPC: POST the request, parse the reply, and on a 404 re-initialize
    /// once and retry. The session id and the protocol version travel on every
    /// request after the handshake.
    async fn request(
        &self,
        method: &str,
        params: Value,
        initializing: bool,
    ) -> Result<Value, String> {
        let mut reinitialized = false;
        loop {
            let id = {
                let mut state = self.state.lock().await;
                state.next_id += 1;
                state.next_id
            };
            let request = RpcRequest {
                jsonrpc: JSONRPC,
                id: Some(id),
                method,
                params: params.clone(),
            };
            let mut builder = self
                .http
                .post(self.url.as_str())
                .header("accept", "application/json, text/event-stream")
                .json(&request);
            for (name, value) in &self.headers {
                builder = builder.header(name.as_str(), value.as_str());
            }
            {
                let state = self.state.lock().await;
                if !initializing {
                    builder = builder.header("mcp-protocol-version", state.version.as_str());
                }
                if let Some(session) = &state.session {
                    builder = builder.header("mcp-session-id", session.as_str());
                }
            }
            let response = builder
                .send()
                .await
                .map_err(|err| format!("The request to {} failed: {err}", self.url))?;
            if response.status() == reqwest::StatusCode::NOT_FOUND
                && !initializing
                && !reinitialized
            {
                drop(response);
                reinitialized = true;
                self.state.lock().await.session = None;
                self.initialize().await?;
                continue;
            }
            if !response.status().is_success() {
                return Err(format!("The server answered HTTP {}", response.status()));
            }
            if let Some(session) = response
                .headers()
                .get("mcp-session-id")
                .and_then(|value| value.to_str().ok())
            {
                self.state.lock().await.session = Some(session.to_owned());
            }
            let content_type = response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .unwrap_or_default()
                .to_owned();
            let reply = if content_type.starts_with("application/json") {
                let url = Url::parse(&self.url)
                    .map_err(|err| format!("Invalid MCP server URL '{}': {err}", self.url))?;
                let body = crate::ssrf::read_capped(response, SSE_MAX_FRAME_BYTES, &url).await?;
                serde_json::from_slice::<Value>(&body)
                    .map_err(|err| format!("Failed to parse the JSON reply: {err}"))?
            } else if content_type.starts_with("text/event-stream") {
                // Reading to EOF would hang against a server that keeps the
                // stream open: scan for the `data:` frame whose `id` matches,
                // then drop the response.
                read_sse_reply(response, id).await?
            } else {
                return Err(format!(
                    "Unexpected content type '{content_type}': expected JSON or event stream"
                ));
            };
            if let Some(error) = reply.get("error") {
                let message = error
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("no message");
                return Err(format!("{method} failed: {message}"));
            }
            return match reply.get("result") {
                Some(result) => Ok(result.clone()),
                None => Err(format!(
                    "protocol error: the {method} reply carries neither result nor error"
                )),
            };
        }
    }

    /// The initialized notification: fire-and-forget, a 4xx is not worth
    /// failing the handshake over on its own.
    async fn notify(&self, method: &str) -> Result<(), String> {
        let request = RpcRequest {
            jsonrpc: JSONRPC,
            id: None,
            method,
            params: json!({}),
        };
        let mut builder = self
            .http
            .post(self.url.as_str())
            .header("accept", "application/json, text/event-stream")
            .json(&request);
        for (name, value) in &self.headers {
            builder = builder.header(name.as_str(), value.as_str());
        }
        {
            let state = self.state.lock().await;
            builder = builder.header("mcp-protocol-version", state.version.as_str());
            if let Some(session) = &state.session {
                builder = builder.header("mcp-session-id", session.as_str());
            }
        }
        builder
            .send()
            .await
            .map_err(|err| format!("The {method} notification failed: {err}"))?;
        Ok(())
    }
}

/// Connect the servers of the two config files concurrently and build the
/// registry: the global file, then the project file, whose entries replace the
/// same-named global ones. A file that exists but does not parse fails the
/// start loudly, like `config.toml`; a missing project file is a silent no-op;
/// a per-server failure is a diagnostic and the session starts without it.
pub async fn connect(global: Option<&Path>, project: Option<&Path>) -> anyhow::Result<McpRegistry> {
    let mut diagnostics = Vec::new();
    let mut servers = BTreeMap::new();
    if let Some(path) = global {
        if path.exists() {
            servers = parse_config(path)?;
        } else {
            diagnostics.push(format!(
                "mcp config {}: the file does not exist; no servers loaded",
                path.display()
            ));
        }
    }
    if let Some(path) = project
        && path.exists()
    {
        servers.extend(parse_config(path)?);
    }
    let mut prepared = Vec::new();
    let mut connecting = Vec::new();
    for (name, entry) in servers {
        if entry.enabled == Some(false) {
            continue;
        }
        match resolve_entry(&name, &entry) {
            Err(err) => diagnostics.push(err),
            Ok((exposure, server)) => connecting.push((name, exposure, server)),
        }
    }
    let outcomes = futures_util::future::join_all(connecting.into_iter().map(
        |(name, exposure, server)| async move { (name, exposure, connect_entry(&server).await) },
    ))
    .await;
    for (name, exposure, outcome) in outcomes {
        match outcome {
            Ok((transport, client, tools)) => {
                prepared.push((name, exposure, transport, client, tools))
            }
            Err(err) => diagnostics.push(format!("server '{name}': failed: {err}")),
        }
    }
    Ok(McpRegistry {
        servers: build_servers(prepared),
        diagnostics,
    })
}

/// One config file's `mcpServers` map. The caller has checked the file
/// exists; a file that does not parse fails the start, naming the path.
fn parse_config(path: &Path) -> anyhow::Result<BTreeMap<String, McpServerEntry>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("Fail to read the MCP config {}", path.display()))?;
    let config: McpConfig = serde_json::from_str(&text)
        .with_context(|| format!("Fail to parse the MCP config {}", path.display()))?;
    Ok(config.servers)
}

/// Connect one resolved entry and list its tools, under the connect and list
/// budgets.
async fn connect_entry(
    server: &Entry,
) -> Result<(Transport, Arc<dyn McpClient>, Vec<RemoteTool>), String> {
    let (transport, client) = timeout(CONNECT_TIMEOUT, async {
        match server {
            Entry::Stdio(stdio) => StdioClient::connect(stdio)
                .await
                .map(|client| (Transport::Stdio, Arc::new(client) as Arc<dyn McpClient>)),
            Entry::Http(http) => HttpClient::connect(http)
                .await
                .map(|client| (Transport::Http, Arc::new(client) as Arc<dyn McpClient>)),
        }
    })
    .await
    .map_err(|_| {
        format!(
            "connect timed out after {} seconds",
            CONNECT_TIMEOUT.as_secs()
        )
    })??;
    let tools = timeout(LIST_TIMEOUT, client.list_tools())
        .await
        .map_err(|_| {
            format!(
                "tools/list timed out after {} seconds",
                LIST_TIMEOUT.as_secs()
            )
        })??;
    Ok((transport, client, tools))
}

/// Validate one entry and expand it: `command` and `url` are mutually
/// exclusive, `${VAR}` expands from the process env, `~` names the home
/// directory.
fn resolve_entry(name: &str, entry: &McpServerEntry) -> Result<(Exposure, Entry), String> {
    let exposure = entry.exposure.unwrap_or_default();
    match (&entry.command, &entry.url) {
        (Some(_), Some(_)) => Err(format!(
            "server '{name}': command and url are mutually exclusive"
        )),
        (None, None) => Err(format!(
            "server '{name}': needs a command (stdio) or a url (HTTP)"
        )),
        (Some(command), None) => {
            let mut env = BTreeMap::new();
            for (key, value) in entry.env.iter().flatten() {
                env.insert(
                    key.clone(),
                    expand_vars(value).map_err(|err| format!("server '{name}': {err}"))?,
                );
            }
            let cwd = match &entry.cwd {
                Some(cwd) => {
                    let cwd = expand_home(Path::new(cwd));
                    let cwd = if cwd.is_relative() {
                        std::env::current_dir()
                            .map_err(|err| format!("server '{name}': {err}"))?
                            .join(cwd)
                    } else {
                        cwd
                    };
                    Some(cwd)
                }
                None => None,
            };
            Ok((
                exposure,
                Entry::Stdio(StdioServer {
                    program: expand_home_str(command),
                    args: entry
                        .args
                        .iter()
                        .flatten()
                        .map(|arg| expand_home_str(arg))
                        .collect(),
                    env,
                    cwd,
                }),
            ))
        }
        (None, Some(url)) => {
            let mut headers = Vec::new();
            for (key, value) in entry.headers.iter().flatten() {
                headers.push((
                    key.clone(),
                    expand_vars(value).map_err(|err| format!("server '{name}': {err}"))?,
                ));
            }
            Ok((
                exposure,
                Entry::Http(HttpServer {
                    url: url.clone(),
                    headers,
                }),
            ))
        }
    }
}

/// Build the servers with their named tools, in sorted `(server, tool)` order
/// so the result is deterministic across runs.
fn build_servers(servers: Vec<Prepared>) -> Vec<Server> {
    let mut taken = HashSet::new();
    servers
        .into_iter()
        .map(|(name, exposure, transport, client, mut remote)| {
            remote.sort_by(|a, b| a.name.cmp(&b.name));
            let tools = remote
                .into_iter()
                .map(|tool| {
                    let base = sanitize(&format!("{MCP_PREFIX}{name}__{}", tool.name));
                    let params = tool
                        .schema
                        .get("properties")
                        .and_then(Value::as_object)
                        .map(|properties| properties.keys().cloned().collect())
                        .unwrap_or_default();
                    Tool {
                        name: tool.name,
                        exposed: unique_name(&base, &mut taken),
                        description: tool.description,
                        schema: tool.schema,
                        output_schema: tool.output_schema,
                        params,
                        read_only: tool.read_only,
                        destructive: tool.destructive,
                    }
                })
                .collect();
            Server {
                name,
                exposure,
                transport,
                client,
                call_lock: Mutex::new(()),
                tools,
            }
        })
        .collect()
}

/// The exposed name of `(server, tool)`: every character outside
/// `[A-Za-z0-9_]` becomes `_`, capped at 64. On collision or overflow the base
/// is truncated to `64 - suffix_len` and `_2`, `_3`, … appended; the first
/// occurrence keeps the plain name.
fn unique_name(base: &str, taken: &mut HashSet<String>) -> String {
    if base.len() <= NAME_CAP && taken.insert(base.to_owned()) {
        return base.to_owned();
    }
    let mut number = 2;
    loop {
        let suffix = format!("_{number}");
        let budget = NAME_CAP - suffix.len();
        let candidate = format!("{}{}", &base[..base.len().min(budget)], suffix);
        if taken.insert(candidate.clone()) {
            return candidate;
        }
        number += 1;
    }
}

fn sanitize(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Expand every `${VAR}` in `value` from the process env. An unset variable
/// fails the one server that named it.
fn expand_vars(value: &str) -> Result<String, String> {
    let mut expanded = String::new();
    let mut rest = value;
    while let Some(start) = rest.find("${") {
        expanded.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else {
            expanded.push_str("${");
            rest = after;
            continue;
        };
        let name = &after[..end];
        match std::env::var(name) {
            Ok(value) => expanded.push_str(&value),
            Err(_) => return Err(format!("env {name} is not set")),
        }
        rest = &after[end + 1..];
    }
    expanded.push_str(rest);
    Ok(expanded)
}

/// A leading `~/` names the home directory.
fn expand_home(path: &Path) -> PathBuf {
    if let Ok(rest) = path.strip_prefix("~")
        && let Some(home) = std::env::home_dir()
    {
        return home.join(rest);
    }
    path.to_path_buf()
}

fn expand_home_str(text: &str) -> String {
    expand_home(Path::new(text)).to_string_lossy().into_owned()
}

fn initialize_params() -> Value {
    json!({
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": { "name": "clanker", "version": env!("CARGO_PKG_VERSION") },
    })
}

async fn list_all_tools<'a>(
    mut request: impl FnMut(Value) -> RpcFuture<'a>,
) -> Result<Vec<RemoteTool>, String> {
    let mut tools = Vec::new();
    let mut cursor = None;
    for _page in 0..MAX_LIST_PAGES {
        let params = match &cursor {
            Some(cursor) => json!({ "cursor": cursor }),
            None => json!({}),
        };
        let result = request(params).await?;
        let page = result
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for tool in page {
            tools.push(remote_tool(&tool)?);
        }
        if tools.len() > MAX_TOOLS {
            return Err(tools_cap_error());
        }
        cursor = result
            .get("nextCursor")
            .and_then(Value::as_str)
            .map(str::to_owned);
        if cursor.is_none() {
            break;
        }
    }
    Ok(tools)
}

/// One advertised tool as the client's shape, reading the annotation hints.
fn remote_tool(tool: &Value) -> Result<RemoteTool, String> {
    let name = tool
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| "a tool without a name".to_owned())?;
    let annotations = tool.get("annotations");
    Ok(RemoteTool {
        name: name.to_owned(),
        description: tool
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        schema: tool
            .get("inputSchema")
            .cloned()
            .unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
        output_schema: tool
            .get("outputSchema")
            .filter(|value| !value.is_null())
            .cloned(),
        read_only: annotations
            .and_then(|annotations| annotations.get("readOnlyHint"))
            .and_then(Value::as_bool)
            == Some(true),
        destructive: annotations
            .and_then(|annotations| annotations.get("destructiveHint"))
            .and_then(Value::as_bool)
            == Some(true),
    })
}

fn tools_cap_error() -> String {
    format!("the server advertises more than {MAX_TOOLS} tools; it is dropped")
}

/// The `tools/call` result as the client's shape: the text blocks joined, an
/// image a placeholder, a resource link its URI.
fn map_call_result(result: &Value) -> CallToolResult {
    let is_error = result.get("isError").and_then(Value::as_bool) == Some(true);
    let mut text = String::new();
    if let Some(content) = result.get("content").and_then(Value::as_array) {
        for block in content {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(text_block) = block.get("text").and_then(Value::as_str) {
                        if !text.is_empty() {
                            text.push('\n');
                        }
                        text.push_str(text_block);
                    }
                }
                // `ChatMessage.content` is a plain string: clanker has no
                // image plumbing, so the block names itself.
                Some("image") => {
                    let mime = block
                        .get("mimeType")
                        .and_then(Value::as_str)
                        .unwrap_or("image");
                    let data = block
                        .get("data")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let padding = data.ends_with("==") as usize + data.ends_with('=') as usize;
                    let bytes = (data.len() / 4) * 3 - padding.min(data.len() / 4);
                    text.push_str(&format!("\n[image: {mime}, {bytes} bytes]\n"));
                }
                Some("resource_link") => {
                    let uri = block
                        .get("uri")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    text.push_str(&format!("\n[resource_link: {uri}]\n"));
                }
                _ => {}
            }
        }
    }
    let structured = result
        .get("structuredContent")
        .filter(|value| !value.is_null())
        .cloned();
    CallToolResult {
        is_error,
        text,
        structured,
    }
}

fn parse_json_object_or_array(text: &str) -> Option<Value> {
    let value = serde_json::from_str::<Value>(text.trim()).ok()?;
    if value.is_object() || value.is_array() {
        Some(value)
    } else {
        None
    }
}

/// Keep an ordinary structured value intact. An oversized value is replaced by
/// a short notice naming the complete JSON spill file; JSON escaping a large
/// head/tail string could otherwise expand it past the result cap.
fn cap_structured(value: Option<Value>) -> Option<Value> {
    value.map(|value| {
        let serialized = value.to_string();
        if serialized.len() <= MCP_MAX_RESULT_BYTES {
            return value;
        }
        let total_bytes = serialized.len();
        let spill = crate::spill::write("mcp", "json", serialized.as_bytes())
            .map(|path| path.display().to_string())
            .map_err(|err| err.to_string());
        structured_notice(total_bytes, spill)
    })
}

fn cap_structured_at(value: Option<Value>, path: &Path) -> Option<Value> {
    value.map(|value| {
        let serialized = value.to_string();
        if serialized.len() <= MCP_MAX_RESULT_BYTES {
            return value;
        }
        structured_notice(serialized.len(), Ok(path.display().to_string()))
    })
}

fn structured_notice(total_bytes: usize, spill: Result<String, String>) -> Value {
    let notice = match spill {
        Ok(path) => {
            format!("[structured result spilled: {total_bytes} bytes total, full JSON at {path}]")
        }
        Err(err) => format!(
            "[structured result too large: {total_bytes} bytes total; the full JSON could not \
             be written: {err}]"
        ),
    };
    let notice = Value::String(truncate_utf8(notice, MCP_MAX_RESULT_BYTES));
    if notice.to_string().len() <= MCP_MAX_RESULT_BYTES {
        notice
    } else {
        Value::String("[structured result too large; spill path unavailable]".to_owned())
    }
}

fn cap_json_result(
    text: String,
    structured: Option<Value>,
    share_structured_spill: bool,
) -> ToolOutput {
    if text.len() <= MCP_MAX_RESULT_BYTES {
        return ToolOutput {
            text,
            data: cap_structured(structured),
        };
    }
    let total_bytes = text.len();
    match crate::spill::write("mcp", "json", text.as_bytes()) {
        Ok(path) => {
            let data = if share_structured_spill {
                cap_structured_at(structured, &path)
            } else {
                cap_structured(structured)
            };
            let notice = format!(
                "[JSON result spilled: {total_bytes} bytes total, full JSON at {}]",
                path.display()
            );
            ToolOutput {
                text: truncate_utf8(notice, MCP_MAX_RESULT_BYTES),
                data,
            }
        }
        Err(err) => {
            let notice = format!(
                "[JSON result too large: {total_bytes} bytes total; the full JSON could not be written: {err}]"
            );
            ToolOutput {
                text: truncate_utf8(notice, MCP_MAX_RESULT_BYTES),
                data: cap_structured(structured),
            }
        }
    }
}

/// Keep head and tail of an oversized result text; the full text spills to a
/// temp file the result names.
fn cap_result_text(text: String) -> String {
    if text.len() <= MCP_MAX_RESULT_BYTES {
        return text;
    }
    let total_bytes = text.len();
    let total_chars = text.chars().count();
    let suffix = match crate::spill::write("mcp", "txt", text.as_bytes()) {
        Ok(path) => format!(
            "\n[result truncated at {MCP_MAX_RESULT_BYTES} bytes, {total_bytes} bytes total, \
             full result at {}]",
            path.display()
        ),
        Err(err) => format!(
            "\n[result truncated at {MCP_MAX_RESULT_BYTES} bytes, {total_bytes} bytes total; \
             the full result could not be written: {err}]"
        ),
    };
    let mut each = (MCP_MAX_RESULT_BYTES / 2).min(total_chars / 2);
    loop {
        let head: String = text.chars().take(each).collect();
        let tail: String = text.chars().skip(total_chars - each).collect();
        let omitted = total_bytes.saturating_sub(head.len() + tail.len());
        let candidate = format!("{head}\n[... {omitted} bytes omitted ...]\n{tail}{suffix}");
        if candidate.len() <= MCP_MAX_RESULT_BYTES {
            return candidate;
        }
        if each == 0 {
            return truncate_utf8(candidate, MCP_MAX_RESULT_BYTES);
        }
        let overflow = candidate.len() - MCP_MAX_RESULT_BYTES;
        each = each.saturating_sub(overflow / 2 + 1);
    }
}

fn cap_section(section: &str) -> String {
    if section.len() <= PROMPT_SECTION_MAX {
        return section.to_owned();
    }
    let marker = "\n[... section truncated ...]";
    let budget = PROMPT_SECTION_MAX.saturating_sub(marker.len());
    let end = previous_char_boundary(section, budget);
    format!("{}{marker}", &section[..end])
}

fn tool_allowed(policy: ToolPolicy, transport: Transport, tool: &Tool) -> bool {
    match policy {
        ToolPolicy::Full => true,
        ToolPolicy::ReadOnly => tool.read_only && !tool.destructive,
        ToolPolicy::Offline => transport == Transport::Stdio,
    }
}

/// The refusal of one tool the profile does not admit.
fn policy_refusal(policy: ToolPolicy, server: &str, tool: &Tool) -> String {
    match policy {
        ToolPolicy::ReadOnly => format!(
            "Tool '{}' is not permitted in this session (read-only profile): only tools \
             annotated read-only and not destructive are allowed, and '{}' is not.",
            tool.exposed, tool.exposed
        ),
        ToolPolicy::Offline => format!(
            "Tool '{}' is not permitted in this session (offline profile): its server '{server}' \
             speaks HTTP, and offline admits only stdio servers.",
            tool.exposed
        ),
        ToolPolicy::Full => format!("Tool '{}' is not permitted in this session.", tool.exposed),
    }
}

async fn read_stdio_line(stdout: &mut BufReader<ChildStdout>) -> Result<Option<Vec<u8>>, String> {
    let mut line = Vec::new();
    loop {
        let available = stdout
            .fill_buf()
            .await
            .map_err(|err| format!("Failed to read the server's stdout: {err}"))?;
        if available.is_empty() {
            if line.is_empty() {
                return Ok(None);
            }
            return Err("the server closed stdout in the middle of a line".to_owned());
        }
        if let Some(index) = available.iter().position(|&byte| byte == b'\n') {
            let take = index + 1;
            if line.len().saturating_add(take) > SSE_MAX_FRAME_BYTES {
                return Err(frame_cap_error());
            }
            line.extend_from_slice(&available[..take]);
            stdout.consume(take);
            return Ok(Some(line));
        }
        if line.len().saturating_add(available.len()) > SSE_MAX_FRAME_BYTES {
            return Err(frame_cap_error());
        }
        let take = available.len();
        line.extend_from_slice(available);
        stdout.consume(take);
    }
}

async fn write_line(stdin: &mut ChildStdin, line: &str) -> Result<(), String> {
    stdin
        .write_all(line.as_bytes())
        .await
        .map_err(|err| format!("Failed to write to the server's stdin: {err}"))?;
    stdin
        .write_all(b"\n")
        .await
        .map_err(|err| format!("Failed to write to the server's stdin: {err}"))?;
    stdin
        .flush()
        .await
        .map_err(|err| format!("Failed to flush the server's stdin: {err}"))
}

/// Drain the child's stderr into the bounded tail, so an unread pipe cannot
/// fill at 64 KiB and block the child.
async fn drain_stderr(mut stderr: ChildStderr, tail: Arc<Mutex<String>>) {
    let mut buffer: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 1024];
    loop {
        match stderr.read(&mut chunk).await {
            Ok(0) => break,
            Ok(read) => {
                buffer.extend_from_slice(&chunk[..read]);
                if buffer.len() > STDERR_TAIL_BYTES {
                    let excess = buffer.len() - STDERR_TAIL_BYTES;
                    buffer.drain(..excess);
                }
            }
            Err(_) => break,
        }
        let text = String::from_utf8_lossy(&buffer).into_owned();
        *tail.lock().await = text;
    }
}

/// Scan an event-stream response for the event whose `data:` frame carries
/// the `id`, then drop the response: closing the stream is fine for
/// streamable HTTP. Events follow their line framing: consecutive `data:`
/// lines join with newlines until the blank line that ends the event. The
/// buffer is byte-based and capped, so a multibyte character split across
/// network chunks stays whole inside one line, and a server that sends
/// neither a complete event nor one within the cap is refused. A frame that
/// carries data and is not JSON is the `endpoint` announcement of the
/// deprecated HTTP+SSE transport: fail at once, naming the transport.
async fn read_sse_reply(response: reqwest::Response, id: u32) -> Result<Value, String> {
    let mut stream = response.bytes_stream();
    let mut buffer: Vec<u8> = Vec::new();
    let mut data: Vec<u8> = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|err| format!("The response stream failed: {err}"))?;
        buffer.extend_from_slice(&chunk);
        if buffer.len() > SSE_MAX_FRAME_BYTES {
            return Err(frame_cap_error());
        }
        while let Some(line) = next_sse_line(&mut buffer, false) {
            if let Some(value) = handle_sse_line(&line, &mut data, id)? {
                return Ok(value);
            }
        }
    }
    while let Some(line) = next_sse_line(&mut buffer, true) {
        if let Some(value) = handle_sse_line(&line, &mut data, id)? {
            return Ok(value);
        }
    }
    // A final line without its newline still belongs to the last event.
    if !buffer.is_empty() {
        let line = std::mem::take(&mut buffer);
        if let Some(value) = handle_sse_line(&line, &mut data, id)? {
            return Ok(value);
        }
    }
    match dispatch_event(&data, id)? {
        Some(value) => Ok(value),
        None => Err("the server closed the stream without answering".to_owned()),
    }
}

fn next_sse_line(buffer: &mut Vec<u8>, at_eof: bool) -> Option<Vec<u8>> {
    let index = buffer
        .iter()
        .position(|&byte| matches!(byte, b'\r' | b'\n'))?;
    // A trailing CR may be the first half of CRLF in the next network chunk.
    if buffer[index] == b'\r' && index + 1 == buffer.len() && !at_eof {
        return None;
    }
    let line = buffer.drain(..index).collect::<Vec<u8>>();
    let terminator = buffer.remove(0);
    if terminator == b'\r' && buffer.first() == Some(&b'\n') {
        buffer.remove(0);
    }
    Some(line)
}

fn handle_sse_line(line: &[u8], data: &mut Vec<u8>, id: u32) -> Result<Option<Value>, String> {
    let line = std::str::from_utf8(line)
        .map_err(|err| format!("The server sent a non-UTF-8 SSE line: {err}"))?;
    if line.is_empty() {
        if let Some(value) = dispatch_event(data, id)? {
            return Ok(Some(value));
        }
        data.clear();
        return Ok(None);
    }
    let Some(payload) = line.strip_prefix("data:") else {
        return Ok(None);
    };
    let payload = payload.strip_prefix(' ').unwrap_or(payload);
    data.extend_from_slice(payload.as_bytes());
    data.push(b'\n');
    if data.len() > SSE_MAX_FRAME_BYTES {
        return Err(frame_cap_error());
    }
    Ok(None)
}

/// One event's accumulated data: the JSON frame whose `id` matches, or
/// `None` to keep scanning.
fn dispatch_event(data: &[u8], id: u32) -> Result<Option<Value>, String> {
    // A data-less event carries framing only (`id:`, `retry:`); rmcp primes
    // every reply stream with one, and a payload-less frame says nothing about
    // the transport.
    if !data.iter().any(|&byte| !byte.is_ascii_whitespace()) {
        return Ok(None);
    }
    let frame = std::str::from_utf8(data)
        .map_err(|err| format!("The server sent a non-UTF-8 event frame: {err}"))?;
    let value = serde_json::from_str::<Value>(frame.trim()).map_err(|_| {
        "the server sent a non-JSON event frame: it may speak the deprecated \
         HTTP+SSE transport, which clanker does not support; use a \
         streamable-HTTP endpoint"
            .to_owned()
    })?;
    if !value.is_object() {
        return Err("the server sent an event frame that is not a JSON object".to_owned());
    }
    if value.get("id").and_then(Value::as_u64) == Some(u64::from(id)) {
        return Ok(Some(value));
    }
    Ok(None)
}

fn frame_cap_error() -> String {
    format!("the server sent an event larger than the {SSE_MAX_FRAME_BYTES} byte cap")
}
