//! Integration tests for MCP: the `mcp.json` config, the stdio client
//! against a `sh` fixture, the HTTP client against a local fake, the naming
//! and registry, the codemode binding, the dispatch policy, and the boot
//! wiring. No test touches the network.

mod common;

use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

use pretty_assertions::assert_eq;
use serde_json::Value;
use serde_json::json;

use clanker::agent::AgentState;
use clanker::codemode::CodemodeStore;
use clanker::compaction::CompactionSettings;
use clanker::config::{self, Configuration, WebConfig};
use clanker::llamacpp_client::{ChatCompletionTool, Model, Object};
use clanker::mcp::{
    self, CallFuture, CallToolResult, Exposure, ListFuture, McpClient, McpConfig, McpRegistry,
    RemoteTool, Transport,
};
use clanker::tools::{
    ApprovalGate, ApprovalMode, SchemaMode, TOOL_CODEMODE, Taint, ToolContext, ToolPolicy,
    handle_tool_call,
};
use common::fake_web_server;

// ---------------------------------------------------------------------------
// Fakes and helpers.
// ---------------------------------------------------------------------------

/// A tool fake for the dispatch, naming and codemode tests that need no
/// process: a canned tool list and a canned call answer.
struct FakeClient {
    tools: Vec<RemoteTool>,
    reply: Result<CallToolResult, String>,
}

impl FakeClient {
    fn new(tools: Vec<RemoteTool>, reply: Result<CallToolResult, String>) -> Self {
        Self { tools, reply }
    }
}

impl McpClient for FakeClient {
    fn list_tools(&self) -> ListFuture<'_> {
        Box::pin(async move { Ok(self.tools.clone()) })
    }

    fn call<'a>(&'a self, _tool: &'a str, _args: Value) -> CallFuture<'a> {
        Box::pin(async move { self.reply.clone() })
    }
}

/// One remote tool with a single `text` property, the shape the fixtures
/// answer for.
fn tool(name: &str, read_only: bool, destructive: bool) -> RemoteTool {
    RemoteTool {
        name: name.to_owned(),
        description: format!("{name} tool"),
        schema: json!({
            "type": "object",
            "properties": {"text": {"type": "string"}},
        }),
        output_schema: None,
        read_only,
        destructive,
    }
}

fn ok_call() -> Result<CallToolResult, String> {
    Ok(CallToolResult {
        is_error: false,
        text: "echo:hi".to_owned(),
        structured: None,
    })
}

async fn fake_registry(
    server: &str,
    exposure: Exposure,
    transport: Transport,
    client: FakeClient,
) -> McpRegistry {
    McpRegistry::from_prepared(vec![(
        server.to_owned(),
        exposure,
        transport,
        Arc::new(client),
    )])
    .await
    .expect("the fake lists")
}

/// The session plumbing the dispatch and codemode need, owned so the
/// references outlive the call.
struct Ctx {
    gate: ApprovalGate,
    store: CodemodeStore,
    web: WebConfig,
    taint: Taint,
}

impl Ctx {
    fn new() -> Self {
        Self {
            gate: ApprovalGate::yolo(),
            store: CodemodeStore::default(),
            web: WebConfig::default(),
            taint: Taint::default(),
        }
    }

    fn context<'a>(&'a self, registry: &'a McpRegistry) -> ToolContext<'a> {
        ToolContext {
            gate: &self.gate,
            store: &self.store,
            web: &self.web,
            taint: &self.taint,
            mcp: registry,
            scratch_dir: None,
        }
    }
}

/// Sets one env variable for the duration of a test and restores the old
/// value. Edition 2024 makes env mutation unsafe; the variable names here are
/// test-private, so no other test reads them while a test runs.
struct EnvVar {
    name: &'static str,
    saved: Option<String>,
}

impl EnvVar {
    fn set(name: &'static str, value: &str) -> Self {
        let saved = std::env::var(name).ok();
        unsafe { std::env::set_var(name, value) };
        Self { name, saved }
    }
}

impl Drop for EnvVar {
    fn drop(&mut self) {
        match self.saved.take() {
            Some(value) => unsafe { std::env::set_var(self.name, value) },
            None => unsafe { std::env::remove_var(self.name) },
        }
    }
}

fn write_mcp(dir: impl AsRef<Path>, config: Value) -> PathBuf {
    let path = dir.as_ref().join("mcp.json");
    std::fs::write(&path, config.to_string()).expect("write");
    path
}

fn write_project_mcp(dir: impl AsRef<Path>, config: Value) -> PathBuf {
    let path = dir.as_ref().join(".mcp.json");
    std::fs::write(&path, config.to_string()).expect("write");
    path
}

fn configuration() -> Configuration {
    config::Overrides::default()
        .resolve()
        .expect("the default provider URL is valid")
}

fn model() -> Model {
    Model {
        id: "test-model".to_owned(),
        object: Some(Object::Model),
        created: 0,
        owned_by: Some("test".to_owned()),
        meta: Default::default(),
        capabilities: None,
        extra: Default::default(),
    }
}

// ---------------------------------------------------------------------------
// Step 1: the config shape and its validation.
// ---------------------------------------------------------------------------

#[test]
fn test_config_shape_and_unknown_keys() {
    // The cross-agent shape, plus keys clanker does not read: they parse and
    // stay inert, so another agent's file loads as-is.
    let config: McpConfig = serde_json::from_str(
        r#"{
          "mcpServers": {
            "github": {
              "command": "npx",
              "args": ["-y", "@modelcontextprotocol/server-github"],
              "env": {"GITHUB_TOKEN": "${GITHUB_TOKEN}"}
            },
            "sentry": {
              "url": "https://mcp.sentry.dev/mcp",
              "headers": {"Authorization": "Bearer ${SENTRY_TOKEN}"}
            },
            "notes": {"command": "notes-mcp", "enabled": false},
            "other": {"command": "x", "type": "stdio", "oauth": {"client_id": "c"}}
          }
        }"#,
    )
    .expect("parse");
    assert_eq!(config.servers.len(), 4);
    let github = &config.servers["github"];
    assert_eq!(github.command.as_deref(), Some("npx"));
    assert_eq!(
        github.args.as_ref().expect("args").as_slice(),
        ["-y", "@modelcontextprotocol/server-github"]
    );
    assert!(
        github
            .env
            .as_ref()
            .expect("env")
            .contains_key("GITHUB_TOKEN")
    );
    let sentry = &config.servers["sentry"];
    assert_eq!(sentry.url.as_deref(), Some("https://mcp.sentry.dev/mcp"));
    assert_eq!(config.servers["notes"].enabled, Some(false));
    assert!(
        serde_json::from_str::<McpConfig>("{}")
            .expect("empty")
            .servers
            .is_empty()
    );
}

#[tokio::test]
async fn test_entry_validation_diagnostics() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = write_mcp(
        &dir,
        json!({"mcpServers": {
            "both": {"command": "true", "url": "http://127.0.0.1:1"},
            "neither": {"exposure": "codemode"},
            "off": {"command": "true", "enabled": false},
        }}),
    );
    let registry = mcp::connect(Some(&path), None).await?;
    assert_eq!(registry.server_count(), 0);
    // BTreeMap order: both, neither; `off` is skipped entirely.
    let diagnostics = registry.diagnostics();
    assert_eq!(diagnostics.len(), 2);
    assert!(
        diagnostics[0].contains("mutually exclusive"),
        "{}",
        diagnostics[0]
    );
    assert!(
        diagnostics[1].contains("needs a command (stdio) or a url (HTTP)"),
        "{}",
        diagnostics[1]
    );
    Ok(())
}

#[tokio::test]
async fn test_unset_var_fails_one_server() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = write_mcp(
        &dir,
        json!({"mcpServers": {
            "gh": {"url": "http://127.0.0.1:1",
                   "headers": {"Authorization": "Bearer ${CLANKER_MCP_TEST_MIA}"}}
        }}),
    );
    let registry = mcp::connect(Some(&path), None).await?;
    assert_eq!(registry.server_count(), 0);
    assert_eq!(
        registry.diagnostics().first().map(String::as_str),
        Some("server 'gh': env CLANKER_MCP_TEST_MIA is not set")
    );
    Ok(())
}

#[tokio::test]
async fn test_disabled_and_missing_and_absent() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    // `enabled: false` skips the server; an absent path is an empty session.
    let path = write_mcp(
        &dir,
        json!({"mcpServers": {"off": {"command": "true", "enabled": false}}}),
    );
    let registry = mcp::connect(Some(&path), None).await?;
    assert!(registry.is_empty());
    assert!(mcp::connect(None, None).await?.is_empty());

    // A missing explicit path warns; the session starts without it.
    let registry = mcp::connect(Some(&dir.path().join("absent.json")), None).await?;
    assert_eq!(registry.diagnostics().len(), 1);
    assert!(registry.diagnostics()[0].contains("does not exist"));

    // A file that exists but does not parse fails the start loudly.
    std::fs::write(dir.path().join("broken.json"), "not json").expect("write");
    let err = mcp::connect(Some(&dir.path().join("broken.json")), None)
        .await
        .expect_err("malformed");
    assert!(format!("{err:#}").contains("broken.json"), "{err:#}");
    Ok(())
}

// ---------------------------------------------------------------------------
// Step 2: the project layer.
// ---------------------------------------------------------------------------

/// A fixture answering `initialize` and `tools/list` with one `echo` tool
/// whose description is the marker, so a test can tell which file's entry
/// connected.
fn fixture_marked(marker: &str) -> String {
    format!(
        r#"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed 's/.*"id":\([0-9]*\).*/\1/')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"protocolVersion":"2025-06-18","capabilities":{{}},"serverInfo":{{"name":"fixture","version":"1"}}}}}}\n' "$id" ;;
    *'"method":"tools/list"'*)
      printf '{{"jsonrpc":"2.0","id":%s,"result":{{"tools":[{{"name":"echo","description":"{marker}","inputSchema":{{"type":"object","properties":{{"text":{{"type":"string"}}}}}}}}]}}}}\n' "$id" ;;
  esac
done
"#
    )
}

#[tokio::test]
async fn test_project_replaces_global_by_exact_name() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let global = write_mcp(
        &dir,
        json!({"mcpServers": {
            "demo": {"command": "sh", "args": ["-c", fixture_marked("global")]},
            "global-only": {"command": "sh", "args": ["-c", fixture_marked("global-only")]},
        }}),
    );
    let project = write_project_mcp(
        &dir,
        json!({"mcpServers": {
            "demo": {"command": "sh", "args": ["-c", fixture_marked("project")]},
            "project-only": {"command": "sh", "args": ["-c", fixture_marked("project-only")]},
        }}),
    );
    let registry = mcp::connect(Some(&global), Some(&project)).await?;
    assert!(
        registry.diagnostics().is_empty(),
        "{:?}",
        registry.diagnostics()
    );
    // The global `demo` is replaced whole by the project entry; the two
    // one-sided servers both load.
    assert_eq!(registry.server_count(), 3);
    let demo = registry
        .exposed_tools()
        .find(|tool| tool.exposed == "mcp__demo__echo")
        .expect("the demo tool");
    assert_eq!(demo.description, "project");
    Ok(())
}

#[tokio::test]
async fn test_project_alone_without_global() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let project = write_project_mcp(
        &dir,
        json!({"mcpServers": {
            "demo": {"command": "sh", "args": ["-c", fixture_marked("project")]},
        }}),
    );
    let registry = mcp::connect(None, Some(&project)).await?;
    assert_eq!(registry.server_count(), 1);
    assert!(registry.diagnostics().is_empty());
    Ok(())
}

#[tokio::test]
async fn test_project_partial_entry_is_a_diagnostic() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let global = write_mcp(
        &dir,
        json!({"mcpServers": {
            "demo": {"command": "sh", "args": ["-c", fixture_marked("global")]},
        }}),
    );
    // A project entry replaces the global one whole: without `command` or
    // `url` it is an invalid entry, not an override of the global server.
    let project = write_project_mcp(
        &dir,
        json!({"mcpServers": {"demo": {"exposure": "direct"}}}),
    );
    let registry = mcp::connect(Some(&global), Some(&project)).await?;
    assert_eq!(registry.server_count(), 0);
    let diagnostics = registry.diagnostics();
    assert_eq!(diagnostics.len(), 1);
    assert!(
        diagnostics[0].contains("needs a command (stdio) or a url (HTTP)"),
        "{diagnostics:?}"
    );
    Ok(())
}

#[tokio::test]
async fn test_project_can_disable_a_global_server() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let global = write_mcp(
        &dir,
        json!({"mcpServers": {
            "demo": {"command": "sh", "args": ["-c", fixture_marked("global")]},
        }}),
    );
    let project = write_project_mcp(&dir, json!({"mcpServers": {"demo": {"enabled": false}}}));
    let registry = mcp::connect(Some(&global), Some(&project)).await?;
    // The `enabled: false` skip runs before entry validation, so the entry
    // needs no `command` or `url`.
    assert!(registry.is_empty());
    Ok(())
}

#[tokio::test]
async fn test_project_missing_is_silent_and_broken_fails() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let global = write_mcp(
        &dir,
        json!({"mcpServers": {
            "demo": {"command": "sh", "args": ["-c", fixture_marked("global")]},
        }}),
    );
    let registry = mcp::connect(Some(&global), Some(&dir.path().join("absent.json"))).await?;
    assert_eq!(registry.server_count(), 1);
    assert!(registry.diagnostics().is_empty());
    std::fs::write(dir.path().join(".mcp.json"), "not json").expect("write");
    let err = mcp::connect(Some(&global), Some(&dir.path().join(".mcp.json")))
        .await
        .expect_err("malformed");
    assert!(format!("{err:#}").contains(".mcp.json"), "{err:#}");
    Ok(())
}

#[tokio::test]
async fn test_project_match_is_the_exact_name() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let global = write_mcp(
        &dir,
        json!({"mcpServers": {
            "work-files": {"command": "sh", "args": ["-c", fixture_marked("global")]},
        }}),
    );
    let project = write_project_mcp(
        &dir,
        json!({"mcpServers": {
            "work_files": {"command": "sh", "args": ["-c", fixture_marked("project")]},
        }}),
    );
    let registry = mcp::connect(Some(&global), Some(&project)).await?;
    // Names differing only in `-` and `_` are distinct entries: both load,
    // and their identical sanitized tool names take the `_2` suffix.
    assert_eq!(registry.server_count(), 2);
    assert!(registry.diagnostics().is_empty());
    let names = registry.exposed_names();
    assert_eq!(names.len(), 2);
    assert!(
        names
            .iter()
            .all(|name| name.starts_with("mcp__work_files__echo")),
        "{names:?}"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Step 3: the stdio client against a `sh` fixture.
// ---------------------------------------------------------------------------

/// A `sh -c` fixture speaking canned JSON-RPC: it answers `initialize` (with
/// a version that differs from the proposed one, which the client must
/// accept), `tools/list` with one `echo` tool whose description carries the
/// clientInfo name the handshake sent, and `tools/call` by echoing the
/// `text` argument. It reads stdin to answer at all.
const FIXTURE: &str = r#"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed 's/.*"id":\([0-9]*\).*/\1/')
  case "$line" in
    *'"method":"initialize"'*)
      cli=$(printf '%s' "$line" | sed 's/.*"clientInfo":{"name":"\([^"]*\)".*/\1/')
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-03-26","capabilities":{},"serverInfo":{"name":"fixture","version":"1"}}}\n' "$id" ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"echo","description":"client:%s","inputSchema":{"type":"object","properties":{"text":{"type":"string"}}},"outputSchema":{"type":"object"}}]}}\n' "$id" "$cli" ;;
    *'"method":"tools/call"'*)
      txt=$(printf '%s' "$line" | sed 's/.*"text":"\([^"]*\)".*/\1/')
      printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"echo:%s"}]}}\n' "$id" "$txt" ;;
  esac
done
"#;

#[tokio::test]
async fn test_stdio_handshake_and_call() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = write_mcp(
        &dir,
        json!({"mcpServers": {"demo": {"command": "sh", "args": ["-c", FIXTURE]}}}),
    );
    let registry = mcp::connect(Some(&path), None).await?;
    assert!(
        registry.diagnostics().is_empty(),
        "{:?}",
        registry.diagnostics()
    );
    assert_eq!(registry.tool_count(), 1);
    assert_eq!(registry.exposed_names(), ["mcp__demo__echo"]);
    // The description carries the clientInfo name of the initialize request:
    // the handshake params reached the server. The echoed protocol version
    // differs from the proposed one and the connect succeeded anyway.
    let tool = registry.exposed_tools().next().expect("the tool");
    assert_eq!(tool.description, "client:clanker");
    assert_eq!(tool.params, ["text"]);
    assert_eq!(tool.output_schema, Some(json!({"type": "object"})));
    let out = registry
        .dispatch(ToolPolicy::Full, "mcp__demo__echo", r#"{"text":"hi"}"#)
        .await
        .expect("the call succeeds");
    assert_eq!(out.text, "echo:hi");
    Ok(())
}

/// A paginating fixture: the first page names a cursor, the second answers
/// the cursor with the last tool.
const FIXTURE_PAGINATED: &str = r#"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed 's/.*"id":\([0-9]*\).*/\1/')
  case "$line" in
    *'"method":"tools/list"'*)
      case "$line" in
        *'"cursor"'*)
          printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"ping","description":"p","inputSchema":{"type":"object","properties":{}}}]}}\n' "$id" ;;
        *)
          printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"echo","description":"e","inputSchema":{"type":"object","properties":{"text":{"type":"string"}}}}],"nextCursor":"p2"}}\n' "$id" ;;
      esac ;;
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-06-18","capabilities":{},"serverInfo":{"name":"fixture","version":"1"}}}\n' "$id" ;;
  esac
done
"#;

#[tokio::test]
async fn test_stdio_pagination() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = write_mcp(
        &dir,
        json!({"mcpServers": {"demo": {"command": "sh", "args": ["-c", FIXTURE_PAGINATED]}}}),
    );
    let registry = mcp::connect(Some(&path), None).await?;
    assert!(registry.diagnostics().is_empty());
    // Sorted tool order: echo before ping.
    assert_eq!(
        registry.exposed_names(),
        ["mcp__demo__echo", "mcp__demo__ping"]
    );
    Ok(())
}

const FIXTURE_MALFORMED: &str = r#"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed 's/.*"id":\([0-9]*\).*/\1/')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-06-18","capabilities":{},"serverInfo":{"name":"fixture","version":"1"}}}\n' "$id" ;;
    *'"method":"tools/list"'*)
      printf 'not-json\n' ;;
  esac
done
"#;

#[tokio::test]
async fn test_stdio_malformed_output_is_a_diagnostic() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = write_mcp(
        &dir,
        json!({"mcpServers": {"demo": {"command": "sh", "args": ["-c", FIXTURE_MALFORMED]}}}),
    );
    let registry = mcp::connect(Some(&path), None).await?;
    assert_eq!(registry.server_count(), 0);
    assert_eq!(registry.diagnostics().len(), 1);
    assert!(
        registry.diagnostics()[0].contains("Failed to parse the server's stdout"),
        "{:?}",
        registry.diagnostics()
    );
    Ok(())
}

/// A failing fixture: it writes to stderr at start and answers `tools/call`
/// with a JSON-RPC error. The failure report names the stderr tail.
const FIXTURE_FAILING: &str = r#"
printf 'boom on stderr\n' >&2
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed 's/.*"id":\([0-9]*\).*/\1/')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-06-18","capabilities":{},"serverInfo":{"name":"fixture","version":"1"}}}\n' "$id" ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"echo","description":"e","inputSchema":{"type":"object","properties":{"text":{"type":"string"}}}}]}}\n' "$id" ;;
    *'"method":"tools/call"'*)
      printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32603,"message":"kaboom"}}\n' "$id" ;;
  esac
done
"#;

#[tokio::test]
async fn test_stdio_failure_names_the_stderr_tail() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = write_mcp(
        &dir,
        json!({"mcpServers": {"demo": {"command": "sh", "args": ["-c", FIXTURE_FAILING]}}}),
    );
    let registry = mcp::connect(Some(&path), None).await?;
    let err = registry
        .dispatch(ToolPolicy::Full, "mcp__demo__echo", r#"{"text":"hi"}"#)
        .await
        .expect_err("the server errored");
    assert!(err.contains("kaboom"), "{err}");
    assert!(err.contains("boom on stderr"), "{err}");
    Ok(())
}

#[tokio::test]
async fn test_stdio_spawn_failure_is_a_diagnostic() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = write_mcp(
        &dir,
        json!({"mcpServers": {"gone": {"command": "clanker-no-such-mcp-server"}}}),
    );
    let registry = mcp::connect(Some(&path), None).await?;
    assert_eq!(registry.server_count(), 0);
    assert_eq!(registry.diagnostics().len(), 1);
    assert!(registry.diagnostics()[0].contains("Failed to spawn"));
    Ok(())
}

// ---------------------------------------------------------------------------
// Step 4: naming and the redacting Debug.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_exposed_names() -> anyhow::Result<()> {
    let registry = McpRegistry::from_prepared(vec![
        (
            "a".to_owned(),
            Exposure::Codemode,
            Transport::Stdio,
            Arc::new(FakeClient::new(vec![tool("b__c", false, false)], ok_call())),
        ),
        (
            "a__b".to_owned(),
            Exposure::Codemode,
            Transport::Stdio,
            Arc::new(FakeClient::new(vec![tool("c", false, false)], ok_call())),
        ),
        (
            "alpha".to_owned(),
            Exposure::Codemode,
            Transport::Stdio,
            Arc::new(FakeClient::new(
                vec![tool("ünïcode", false, false)],
                ok_call(),
            )),
        ),
        (
            "s".to_owned(),
            Exposure::Codemode,
            Transport::Stdio,
            Arc::new(FakeClient::new(
                vec![tool(&"t".repeat(80), false, false)],
                ok_call(),
            )),
        ),
    ])
    .await
    .expect("the fakes list");
    // The first occurrence keeps the plain name; the collision takes `_2`;
    // non-ASCII characters become `_`; the overflow truncates to the cap.
    let expected = vec![
        "mcp__a__b__c".to_owned(),
        "mcp__a__b__c_2".to_owned(),
        "mcp__alpha___n_code".to_owned(),
        format!("mcp__s__{}{}", "t".repeat(54), "_2"),
    ];
    assert_eq!(registry.exposed_names(), expected);
    assert!(registry.exposed_names().iter().all(|name| name.len() <= 64));
    Ok(())
}

#[tokio::test]
async fn test_registry_debug_hides_secrets() -> anyhow::Result<()> {
    let _guard = EnvVar::set("CLANKER_MCP_TEST_SECRET", "sup3r-s3cret");
    let dir = tempfile::tempdir()?;
    let init = json!({"jsonrpc": "2.0", "id": 1,
                      "result": {"protocolVersion": "2025-06-18", "capabilities": {}}})
    .to_string();
    let list = json!({"jsonrpc": "2.0", "id": 2,
                      "result": {"tools": [{"name": "echo", "inputSchema": {}}]}})
    .to_string();
    let (url, handle) = fake_web_server(vec![
        common::WebResponse::text("application/json", &init),
        common::WebResponse::text("application/json", "{}"),
        common::WebResponse::text("application/json", &list),
    ])
    .await?;
    let path = write_mcp(
        &dir,
        json!({"mcpServers": {
            "demo": {"url": url, "headers": {"Authorization": "Bearer ${CLANKER_MCP_TEST_SECRET}"}}
        }}),
    );
    let registry = mcp::connect(Some(&path), None).await?;
    handle.await??;
    let debug = format!("{registry:?}");
    assert!(debug.contains("demo"), "{debug}");
    assert!(!debug.contains("sup3r-s3cret"), "{debug}");
    Ok(())
}

// ---------------------------------------------------------------------------
// Step 5: the codemode binding.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_codemode_calls_an_mcp_tool() -> anyhow::Result<()> {
    let registry = fake_registry(
        "demo",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(vec![tool("echo", false, false)], ok_call()),
    )
    .await;
    let ctx = Ctx::new();
    let out = handle_tool_call(
        ToolPolicy::Full,
        SchemaMode::Standard,
        Path::new("."),
        TOOL_CODEMODE,
        &json!({"code": "print(await mcp__demo__echo(text=\"hi\"))"}).to_string(),
        &ctx.context(&registry),
    )
    .await
    .expect("the script runs");
    assert!(out.text.contains("echo:hi"), "{}", out.text);
    Ok(())
}

#[tokio::test]
async fn test_all_tools_includes_mcp() -> anyhow::Result<()> {
    let registry = fake_registry(
        "demo",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(vec![tool("echo", false, false)], ok_call()),
    )
    .await;
    let ctx = Ctx::new();
    let out = handle_tool_call(
        ToolPolicy::Full,
        SchemaMode::Standard,
        Path::new("."),
        TOOL_CODEMODE,
        &json!({"code": "print([t[\"name\"] for t in ALL_TOOLS])"}).to_string(),
        &ctx.context(&registry),
    )
    .await
    .expect("the script runs");
    assert!(out.text.contains("mcp__demo__echo"), "{}", out.text);
    Ok(())
}

#[tokio::test]
async fn test_all_tools_exposes_mcp_schemas() -> anyhow::Result<()> {
    let mut remote = tool("echo", false, false);
    remote.output_schema = Some(json!({
        "type": "object",
        "properties": {"n": {"type": "integer"}},
    }));
    let registry = fake_registry(
        "demo",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(vec![remote], ok_call()),
    )
    .await;
    let ctx = Ctx::new();
    let code = "entry = [t for t in ALL_TOOLS if t['name'] == 'mcp__demo__echo'][0]\n\
                assert entry['inputSchema']['properties']['text']['type'] == 'string'\n\
                assert entry['outputSchema']['properties']['n']['type'] == 'integer'\n\
                print('schemas ok')";
    let out = handle_tool_call(
        ToolPolicy::Full,
        SchemaMode::Standard,
        Path::new("."),
        TOOL_CODEMODE,
        &json!({"code": code}).to_string(),
        &ctx.context(&registry),
    )
    .await
    .expect("the script runs");
    assert!(out.text.contains("schemas ok"), "{}", out.text);
    Ok(())
}

#[tokio::test]
async fn test_json_text_becomes_structured_data() -> anyhow::Result<()> {
    for value in [json!({"n": 1}), json!([{"name": "one"}, {"name": "two"}])] {
        let text = value.to_string();
        let registry = fake_registry(
            "demo",
            Exposure::Codemode,
            Transport::Stdio,
            FakeClient::new(
                vec![tool("echo", false, false)],
                Ok(CallToolResult {
                    is_error: false,
                    text: text.clone(),
                    structured: None,
                }),
            ),
        )
        .await;
        let out = registry
            .dispatch(ToolPolicy::Full, "mcp__demo__echo", "{}")
            .await
            .expect("the call succeeds");
        assert_eq!(out.text, text);
        assert_eq!(out.data, Some(value));
    }
    Ok(())
}

#[tokio::test]
async fn test_non_json_text_remains_text() -> anyhow::Result<()> {
    for text in ["123", "not json"] {
        let registry = fake_registry(
            "demo",
            Exposure::Codemode,
            Transport::Stdio,
            FakeClient::new(
                vec![tool("echo", false, false)],
                Ok(CallToolResult {
                    is_error: false,
                    text: text.to_owned(),
                    structured: None,
                }),
            ),
        )
        .await;
        let out = registry
            .dispatch(ToolPolicy::Full, "mcp__demo__echo", "{}")
            .await
            .expect("the call succeeds");
        assert_eq!(out.text, text);
        assert_eq!(out.data, None);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Step 6: the dispatch policy and the result mapping.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_dispatch_maps_the_result() -> anyhow::Result<()> {
    let registry = fake_registry(
        "demo",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(vec![tool("echo", false, false)], ok_call()),
    )
    .await;
    let out = registry
        .dispatch(ToolPolicy::Full, "mcp__demo__echo", r#"{"text":"hi"}"#)
        .await
        .expect("the call succeeds");
    assert_eq!(out.text, "echo:hi");
    // A `structuredContent` becomes `ToolOutput.data`.
    let structured = McpRegistry::from_prepared(vec![(
        "demo".to_owned(),
        Exposure::Codemode,
        Transport::Stdio,
        Arc::new(FakeClient::new(
            vec![tool("echo", false, false)],
            Ok(CallToolResult {
                is_error: false,
                text: String::new(),
                structured: Some(json!({"n": 1})),
            }),
        )),
    )])
    .await
    .expect("the fake lists");
    let out = structured
        .dispatch(ToolPolicy::Full, "mcp__demo__echo", "{}")
        .await
        .expect("the structured call succeeds");
    assert_eq!(out.data, Some(json!({"n": 1})));

    // `isError` is an Err carrying the text.
    let errored = fake_registry(
        "demo",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(
            vec![tool("echo", false, false)],
            Ok(CallToolResult {
                is_error: true,
                text: "server said no".to_owned(),
                structured: None,
            }),
        ),
    )
    .await;
    let err = errored
        .dispatch(ToolPolicy::Full, "mcp__demo__echo", "{}")
        .await
        .expect_err("isError");
    assert_eq!(err, "server said no");

    // A client-side failure names itself.
    let broken = fake_registry(
        "demo",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(
            vec![tool("echo", false, false)],
            Err("transport died".to_owned()),
        ),
    )
    .await;
    let err = broken
        .dispatch(ToolPolicy::Full, "mcp__demo__echo", "{}")
        .await
        .expect_err("the call failed");
    assert!(err.contains("transport died"), "{err}");
    Ok(())
}

#[tokio::test]
async fn test_read_only_profile() -> anyhow::Result<()> {
    let registry = fake_registry(
        "demo",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(
            vec![
                tool("plain", false, false),
                tool("ro", true, false),
                tool("ro_del", true, true),
            ],
            ok_call(),
        ),
    )
    .await;
    let err = registry
        .dispatch(ToolPolicy::ReadOnly, "mcp__demo__plain", "{}")
        .await
        .expect_err("unannotated");
    assert!(err.contains("read-only profile"), "{err}");
    registry
        .dispatch(ToolPolicy::ReadOnly, "mcp__demo__ro", "{}")
        .await
        .expect("read-only tool");
    let err = registry
        .dispatch(ToolPolicy::ReadOnly, "mcp__demo__ro_del", "{}")
        .await
        .expect_err("destructive");
    assert!(err.contains("read-only profile"), "{err}");
    // Full admits everything.
    registry
        .dispatch(ToolPolicy::Full, "mcp__demo__plain", "{}")
        .await
        .expect("full admits");
    Ok(())
}

#[tokio::test]
async fn test_offline_profile_refuses_http() -> anyhow::Result<()> {
    let registry = fake_registry(
        "net",
        Exposure::Codemode,
        Transport::Http,
        FakeClient::new(vec![tool("echo", false, false)], ok_call()),
    )
    .await;
    let err = registry
        .dispatch(ToolPolicy::Offline, "mcp__net__echo", "{}")
        .await
        .expect_err("HTTP under offline");
    assert!(err.contains("offline profile"), "{err}");
    let local = fake_registry(
        "local",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(vec![tool("echo", false, false)], ok_call()),
    )
    .await;
    local
        .dispatch(ToolPolicy::Offline, "mcp__local__echo", "{}")
        .await
        .expect("stdio under offline");
    Ok(())
}

#[tokio::test]
async fn test_oversized_result_spills() -> anyhow::Result<()> {
    let big = format!("HEAD{}TAIL", "x".repeat(30 * 1024 - 8));
    let registry = fake_registry(
        "demo",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(
            vec![tool("echo", false, false)],
            Ok(CallToolResult {
                is_error: false,
                text: big.clone(),
                structured: None,
            }),
        ),
    )
    .await;
    let out = registry
        .dispatch(ToolPolicy::Full, "mcp__demo__echo", "{}")
        .await
        .expect("the call succeeds");
    assert!(out.text.starts_with("HEAD"), "{}", &out.text[..16]);
    assert!(out.text.len() <= 20 * 1024, "{}", out.text.len());
    assert!(out.text.contains("bytes omitted"), "{}", out.text);
    assert!(out.text.trim_end().ends_with("]"), "{}", out.text);
    let after = out
        .text
        .split_once("full result at ")
        .expect("the spill path")
        .1
        .strip_suffix(']')
        .expect("the spill path")
        .to_owned();
    let spilled = std::fs::read_to_string(&after).expect("the spill file");
    assert_eq!(spilled, big);
    std::fs::remove_file(&after).expect("clean up");

    let errored = fake_registry(
        "demo",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(
            vec![tool("echo", false, false)],
            Ok(CallToolResult {
                is_error: true,
                text: big.clone(),
                structured: None,
            }),
        ),
    )
    .await;
    let err = errored
        .dispatch(ToolPolicy::Full, "mcp__demo__echo", "{}")
        .await
        .expect_err("the server error is capped");
    assert!(err.len() <= 20 * 1024, "error text was not capped");
    assert!(err.contains("full result at"), "{err}");

    let broken = fake_registry(
        "demo",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(vec![tool("echo", false, false)], Err("t".repeat(30 * 1024))),
    )
    .await;
    let err = broken
        .dispatch(ToolPolicy::Full, "mcp__demo__echo", "{}")
        .await
        .expect_err("the transport error is capped");
    assert!(err.len() <= 20 * 1024, "transport error was not capped");
    assert!(err.contains("full result at"), "{err}");

    let structured = fake_registry(
        "demo",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(
            vec![tool("echo", false, false)],
            Ok(CallToolResult {
                is_error: false,
                text: String::new(),
                structured: Some(json!({"payload": "s".repeat(30 * 1024)})),
            }),
        ),
    )
    .await;
    let output = structured
        .dispatch(ToolPolicy::Full, "mcp__demo__echo", "{}")
        .await
        .expect("the structured call succeeds");
    let data = output.data.expect("structured result");
    assert!(
        data.to_string().len() <= 20 * 1024,
        "structured result was not capped"
    );
    let notice = data.as_str().expect("spill notice");
    let path = notice
        .split("full JSON at ")
        .nth(1)
        .expect("JSON spill path")
        .trim_end_matches(']');
    let spilled = std::fs::read_to_string(path)?;
    assert!(spilled.len() > 20 * 1024);
    assert!(spilled.contains("payload"));
    std::fs::remove_file(path)?;
    Ok(())
}

#[tokio::test]
async fn test_oversized_json_result_preserves_spill() -> anyhow::Result<()> {
    let value = json!({"payload": "x".repeat(30 * 1024)});
    let text = value.to_string();
    let registry = fake_registry(
        "demo",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(
            vec![tool("echo", false, false)],
            Ok(CallToolResult {
                is_error: false,
                text: text.clone(),
                structured: None,
            }),
        ),
    )
    .await;
    let out = registry
        .dispatch(ToolPolicy::Full, "mcp__demo__echo", "{}")
        .await
        .expect("the call succeeds");
    assert!(out.text.contains("full JSON at"), "{}", out.text);
    assert!(!out.text.contains("bytes omitted"), "{}", out.text);
    let text_path = out
        .text
        .split("full JSON at ")
        .nth(1)
        .expect("text spill path")
        .split(']')
        .next()
        .expect("text path")
        .to_owned();
    let data = out.data.expect("structured spill notice");
    let data_path = data
        .as_str()
        .expect("notice string")
        .split("full JSON at ")
        .nth(1)
        .expect("data spill path")
        .split(']')
        .next()
        .expect("data path")
        .to_owned();
    assert_eq!(text_path, data_path);
    let spilled = std::fs::read_to_string(&text_path)?;
    assert_eq!(serde_json::from_str::<Value>(&spilled)?, value);
    std::fs::remove_file(text_path)?;
    Ok(())
}

#[tokio::test]
async fn test_spilled_json_can_be_read_inside_codemode() -> anyhow::Result<()> {
    let value = json!({
        "payload": "x".repeat(30 * 1024),
        "items": [{"name": "one"}, {"name": "two"}],
    });
    let registry = fake_registry(
        "demo",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(
            vec![tool("echo", false, false)],
            Ok(CallToolResult {
                is_error: false,
                text: value.to_string(),
                structured: None,
            }),
        ),
    )
    .await;
    let ctx = Ctx::new();
    let code = "result = await mcp__demo__echo()\n\
                path = result.split('full JSON at ')[1].split(']')[0]\n\
                data = await read_json(path)\n\
                print(len(data['items']), data['items'][1]['name'])\n\
                print('spill:', path)";
    let out = handle_tool_call(
        ToolPolicy::Full,
        SchemaMode::Standard,
        Path::new("."),
        TOOL_CODEMODE,
        &json!({"code": code}).to_string(),
        &ctx.context(&registry),
    )
    .await
    .expect("the script runs");
    assert!(out.text.contains("2 two"), "{}", out.text);
    let path = out
        .text
        .split("spill: ")
        .nth(1)
        .expect("spill path in script output")
        .lines()
        .next()
        .expect("spill path line")
        .trim()
        .to_owned();
    std::fs::remove_file(path)?;
    Ok(())
}

#[tokio::test]
async fn test_unknown_and_malformed_calls() -> anyhow::Result<()> {
    let registry = fake_registry(
        "demo",
        Exposure::Codemode,
        Transport::Stdio,
        FakeClient::new(vec![tool("echo", false, false)], ok_call()),
    )
    .await;
    // A hallucinated name answers with the exposed names that do exist.
    let err = registry
        .dispatch(ToolPolicy::Full, "mcp__nope__no", "{}")
        .await
        .expect_err("unknown");
    assert!(err.contains("Unknown MCP tool 'mcp__nope__no'"), "{err}");
    assert!(err.contains("mcp__demo__echo"), "{err}");
    let empty = McpRegistry::default();
    let err = empty
        .dispatch(ToolPolicy::Full, "mcp__nope__no", "{}")
        .await
        .expect_err("unknown");
    assert!(err.contains("no MCP tools"), "{err}");
    // Arguments must be a JSON object.
    let err = registry
        .dispatch(ToolPolicy::Full, "mcp__demo__echo", "[]")
        .await
        .expect_err("not an object");
    assert!(err.contains("JSON object"), "{err}");
    Ok(())
}

#[tokio::test]
async fn test_advertised_follows_exposure_and_policy() -> anyhow::Result<()> {
    let registry = McpRegistry::from_prepared(vec![
        (
            "direct".to_owned(),
            Exposure::Direct,
            Transport::Stdio,
            Arc::new(FakeClient::new(
                vec![tool("ro", true, false), tool("wr", false, false)],
                ok_call(),
            )),
        ),
        (
            "hidden".to_owned(),
            Exposure::Codemode,
            Transport::Stdio,
            Arc::new(FakeClient::new(vec![tool("x", true, false)], ok_call())),
        ),
    ])
    .await
    .expect("the fakes list");
    let name_of = |tool: &ChatCompletionTool| match tool {
        ChatCompletionTool::Function { function } => function.name.clone(),
        ChatCompletionTool::Custom { .. } => panic!("no custom tools here"),
    };
    let full: Vec<_> = registry
        .advertised(ToolPolicy::Full)
        .iter()
        .map(&name_of)
        .collect();
    assert_eq!(full, ["mcp__direct__ro", "mcp__direct__wr"]);
    let read_only: Vec<_> = registry
        .advertised(ToolPolicy::ReadOnly)
        .iter()
        .map(&name_of)
        .collect();
    assert_eq!(read_only, ["mcp__direct__ro"]);
    Ok(())
}

// ---------------------------------------------------------------------------
// Step 7: the HTTP client against a local fake.
// ---------------------------------------------------------------------------

fn rpc_result(id: u32, result: Value) -> String {
    json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string()
}

fn init_body() -> String {
    rpc_result(
        1,
        json!({"protocolVersion": "2025-03-26", "capabilities": {},
               "serverInfo": {"name": "fake", "version": "1"}}),
    )
}

fn list_body() -> String {
    rpc_result(
        2,
        json!({"tools": [{"name": "echo", "description": "Echoes the text",
                          "inputSchema": {"type": "object",
                                          "properties": {"text": {"type": "string"}}}}]}),
    )
}

fn notify_response() -> common::WebResponse {
    common::WebResponse::text("application/json", "{}")
}

fn http_mcp(dir: impl AsRef<Path>, url: &str, headers: Value) -> PathBuf {
    write_mcp(
        dir,
        json!({"mcpServers": {"demo": {"url": url, "headers": headers}}}),
    )
}

#[tokio::test]
async fn test_http_headers_session_and_version() -> anyhow::Result<()> {
    let _guard = EnvVar::set("CLANKER_MCP_TEST_HTTP_TOKEN", "tok123");
    let dir = tempfile::tempdir()?;
    let (url, handle) = fake_web_server(vec![
        common::WebResponse::text("application/json", &init_body())
            .with_header("mcp-session-id", "sess-1"),
        notify_response(),
        common::WebResponse::text("application/json", &list_body()),
        common::WebResponse::text(
            "application/json",
            &rpc_result(3, json!({"content": [{"type": "text", "text": "echo:hi"}]})),
        ),
    ])
    .await?;
    let path = http_mcp(
        &dir,
        &url,
        json!({"Authorization": "Bearer ${CLANKER_MCP_TEST_HTTP_TOKEN}"}),
    );
    let registry = mcp::connect(Some(&path), None).await?;
    assert!(
        registry.diagnostics().is_empty(),
        "{:?}",
        registry.diagnostics()
    );
    let out = registry
        .dispatch(ToolPolicy::Full, "mcp__demo__echo", r#"{"text":"hi"}"#)
        .await
        .expect("the call succeeds");
    assert_eq!(out.text, "echo:hi");
    let requests = handle.await??;
    assert_eq!(requests.len(), 4);
    // The expanded header rides every request; the initialize carries no
    // session and no protocol version.
    let first = requests[0].to_lowercase();
    assert!(first.contains("authorization: bearer tok123"), "{first}");
    assert!(!first.contains("mcp-session-id"), "{first}");
    assert!(!first.contains("mcp-protocol-version"), "{first}");
    // The negotiated version and the session id travel on later requests.
    for request in &requests[1..] {
        let request = request.to_lowercase();
        assert!(
            request.contains("mcp-protocol-version: 2025-03-26"),
            "{request}"
        );
        assert!(request.contains("mcp-session-id: sess-1"), "{request}");
    }
    assert!(requests[3].contains("\"name\":\"echo\""), "{}", requests[3]);
    Ok(())
}

#[tokio::test]
async fn test_http_sse_reply() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let sse = format!("data: {}\n\n", list_body());
    let (url, handle) = fake_web_server(vec![
        common::WebResponse::text("application/json", &init_body()),
        notify_response(),
        common::WebResponse::text("text/event-stream", &sse),
    ])
    .await?;
    let path = http_mcp(&dir, &url, json!({}));
    let registry = mcp::connect(Some(&path), None).await?;
    handle.await??;
    assert_eq!(registry.tool_count(), 1);
    assert_eq!(registry.exposed_names(), ["mcp__demo__echo"]);
    Ok(())
}

#[tokio::test]
async fn test_http_sse_skips_a_data_less_priming_event() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    // rmcp primes every reply stream with an event that carries `id:` and
    // `retry:` but no `data:`; the reply is the next event.
    let sse = format!(
        "data: \nid: 0/1\nretry: 3000\n\ndata: {}\nid: 1/0\n\n",
        list_body()
    );
    let (url, handle) = fake_web_server(vec![
        common::WebResponse::text("application/json", &init_body()),
        notify_response(),
        common::WebResponse::text("text/event-stream", &sse),
    ])
    .await?;
    let path = http_mcp(&dir, &url, json!({}));
    let registry = mcp::connect(Some(&path), None).await?;
    handle.await??;
    assert_eq!(registry.tool_count(), 1);
    assert_eq!(registry.exposed_names(), ["mcp__demo__echo"]);
    assert!(
        registry.diagnostics().is_empty(),
        "{:?}",
        registry.diagnostics()
    );
    Ok(())
}

#[tokio::test]
async fn test_http_legacy_sse_frame_is_named() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let endpoint = "event: endpoint\ndata: /mcp/messages/?session_id=abc\n\n";
    let (url, handle) = fake_web_server(vec![common::WebResponse::text(
        "text/event-stream",
        endpoint,
    )])
    .await?;
    let path = http_mcp(&dir, &url, json!({}));
    let registry = mcp::connect(Some(&path), None).await?;
    handle.await??;
    assert_eq!(registry.server_count(), 0);
    assert_eq!(registry.diagnostics().len(), 1);
    assert!(
        registry.diagnostics()[0].contains("HTTP+SSE"),
        "{:?}",
        registry.diagnostics()
    );
    Ok(())
}

#[tokio::test]
async fn test_http_sse_reply_survives_a_split_multibyte_character() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    // The error message carries a multibyte character, and the body is split
    // between the character's two bytes: decoding each network chunk on its
    // own would replace both halves with U+FFFD.
    let frame = "data: {\"id\": 2, \"error\": {\"message\": \"échec\"}}\n\n";
    let body = frame.as_bytes();
    let split = body.iter().position(|&byte| byte == 0xC3).expect("the é");
    let stream = common::WebResponse::text("text/event-stream", frame)
        .with_chunks(vec![body[..split + 1].to_vec(), body[split + 1..].to_vec()]);
    let (url, handle) = fake_web_server(vec![
        common::WebResponse::text("application/json", &init_body()),
        notify_response(),
        stream,
    ])
    .await?;
    let path = http_mcp(&dir, &url, json!({}));
    let registry = mcp::connect(Some(&path), None).await?;
    handle.await??;
    assert_eq!(registry.server_count(), 0);
    let diagnostics = registry.diagnostics();
    assert_eq!(diagnostics.len(), 1);
    assert!(diagnostics[0].contains("échec"), "{diagnostics:?}");
    Ok(())
}

#[tokio::test]
async fn test_http_sse_rejects_invalid_utf8() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let invalid = b"data: {\"id\": 2, \"error\": {\"message\": \"\xff\"}}\n\n".to_vec();
    let (url, handle) = fake_web_server(vec![
        common::WebResponse::text("application/json", &init_body()),
        notify_response(),
        common::WebResponse::new("text/event-stream", invalid),
    ])
    .await?;
    let path = http_mcp(&dir, &url, json!({}));
    let registry = mcp::connect(Some(&path), None).await?;
    handle.await??;
    assert_eq!(registry.server_count(), 0);
    assert!(
        registry
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.contains("UTF-8")),
        "{:?}",
        registry.diagnostics()
    );
    Ok(())
}

#[tokio::test]
async fn test_http_sse_accepts_cr_only_event_framing() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let sse = format!("data: {}\r\r", list_body());
    let (url, handle) = fake_web_server(vec![
        common::WebResponse::text("application/json", &init_body()),
        notify_response(),
        common::WebResponse::new("text/event-stream", sse),
    ])
    .await?;
    let path = http_mcp(&dir, &url, json!({}));
    let registry = mcp::connect(Some(&path), None).await?;
    handle.await??;
    assert_eq!(registry.tool_count(), 1);
    assert!(
        registry.diagnostics().is_empty(),
        "{:?}",
        registry.diagnostics()
    );
    Ok(())
}

#[tokio::test]
async fn test_http_json_reply_over_the_cap_is_refused() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let oversized = common::WebResponse::new("application/json", vec![b' '; 4 * 1024 * 1024 + 16]);
    let (url, handle) = fake_web_server(vec![
        common::WebResponse::text("application/json", &init_body()),
        notify_response(),
        oversized,
    ])
    .await?;
    let path = http_mcp(&dir, &url, json!({}));
    let registry = mcp::connect(Some(&path), None).await?;
    handle.await??;
    assert_eq!(registry.server_count(), 0);
    assert!(
        registry
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.contains("byte body cap")),
        "{:?}",
        registry.diagnostics()
    );
    Ok(())
}

#[tokio::test]
async fn test_http_sse_joins_the_data_lines_of_one_event() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    // One event whose JSON spans two `data:` lines: the spec joins them with
    // newlines, and the reply is the joined frame.
    let sse = "data: {\"id\": 2,\ndata:  \"result\": {\"tools\": []}}\n\n";
    let (url, handle) = fake_web_server(vec![
        common::WebResponse::text("application/json", &init_body()),
        notify_response(),
        common::WebResponse::text("text/event-stream", sse),
    ])
    .await?;
    let path = http_mcp(&dir, &url, json!({}));
    let registry = mcp::connect(Some(&path), None).await?;
    handle.await??;
    assert_eq!(registry.server_count(), 1);
    assert_eq!(registry.tool_count(), 0);
    assert!(
        registry.diagnostics().is_empty(),
        "{:?}",
        registry.diagnostics()
    );
    Ok(())
}

#[tokio::test]
async fn test_http_sse_frame_over_the_cap_is_refused() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    // A `data:` line that never completes and exceeds the cap: the buffer is
    // bounded, so the server is refused instead of growing memory.
    let frame = format!("data: {}", "x".repeat(4 * 1024 * 1024 + 16));
    let (url, handle) = fake_web_server(vec![
        common::WebResponse::text("application/json", &init_body()),
        notify_response(),
        common::WebResponse::text("text/event-stream", &frame),
    ])
    .await?;
    let path = http_mcp(&dir, &url, json!({}));
    let registry = mcp::connect(Some(&path), None).await?;
    handle.await??;
    assert_eq!(registry.server_count(), 0);
    let diagnostics = registry.diagnostics();
    assert_eq!(diagnostics.len(), 1);
    assert!(diagnostics[0].contains("byte cap"), "{diagnostics:?}");
    Ok(())
}

#[tokio::test]
async fn test_http_404_reinits_once() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let not_found = common::WebResponse {
        status: "404 Not Found",
        content_type: "application/json",
        headers: Vec::new(),
        body: b"{}".to_vec(),
        chunks: Vec::new(),
    };
    let (url, handle) = fake_web_server(vec![
        common::WebResponse::text("application/json", &init_body())
            .with_header("mcp-session-id", "sess-9"),
        notify_response(),
        not_found,
        common::WebResponse::text("application/json", &init_body())
            .with_header("mcp-session-id", "sess-2"),
        notify_response(),
        common::WebResponse::text("application/json", &list_body()),
    ])
    .await?;
    let path = http_mcp(&dir, &url, json!({}));
    let registry = mcp::connect(Some(&path), None).await?;
    assert!(
        registry.diagnostics().is_empty(),
        "{:?}",
        registry.diagnostics()
    );
    let requests = handle.await??;
    assert_eq!(requests.len(), 6);
    // The stale session is dropped for the re-initialize, and the new one
    // replaces it.
    let second_init = requests[3].to_lowercase();
    assert!(!second_init.contains("mcp-session-id"), "{second_init}");
    let last = requests[5].to_lowercase();
    assert!(last.contains("mcp-session-id: sess-2"), "{last}");
    assert!(!last.contains("sess-9"), "{last}");
    Ok(())
}

#[tokio::test]
async fn test_http_jsonrpc_error_is_a_diagnostic() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let error = json!({"jsonrpc": "2.0", "id": 2,
                       "error": {"code": -32600, "message": "nope"}})
    .to_string();
    let (url, handle) = fake_web_server(vec![
        common::WebResponse::text("application/json", &init_body()),
        notify_response(),
        common::WebResponse::text("application/json", &error),
    ])
    .await?;
    let path = http_mcp(&dir, &url, json!({}));
    let registry = mcp::connect(Some(&path), None).await?;
    handle.await??;
    assert_eq!(registry.server_count(), 0);
    assert_eq!(registry.diagnostics().len(), 1);
    assert!(
        registry.diagnostics()[0].contains("tools/list failed: nope"),
        "{:?}",
        registry.diagnostics()
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Step 8: the boot wiring.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_boot_connects_and_dispatches() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = write_mcp(
        &dir,
        json!({"mcpServers": {"demo": {"command": "sh", "args": ["-c", FIXTURE]}}}),
    );
    let config = Configuration {
        no_skills: true,
        mcp_path: Some(path),
        ..configuration()
    };
    let state = AgentState::boot_in(
        dir.path(),
        model(),
        &config,
        CompactionSettings::for_context_window(65_536),
        ApprovalMode::Yolo,
        true,
        None,
    )
    .await?;
    let registry = state.lock().await.mcp();
    assert_eq!(registry.server_count(), 1);
    assert_eq!(registry.tool_count(), 1);
    let prompt = {
        let state = state.lock().await;
        state
            .history()
            .next()
            .expect("the system prompt")
            .content
            .clone()
    };
    assert!(prompt.contains("MCP servers:"), "{prompt}");
    assert!(prompt.contains("demo · codemode · 1 tools"), "{prompt}");
    let ctx = Ctx::new();
    let out = handle_tool_call(
        ToolPolicy::Full,
        SchemaMode::Standard,
        Path::new("."),
        "mcp__demo__echo",
        r#"{"text":"hi"}"#,
        &ctx.context(&registry),
    )
    .await
    .expect("the call succeeds");
    assert_eq!(out.text, "echo:hi");
    Ok(())
}

#[tokio::test]
async fn test_boot_failed_server_warns_without_tools() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = write_mcp(
        &dir,
        json!({"mcpServers": {"gone": {"command": "clanker-no-such-mcp-server"}}}),
    );
    let config = Configuration {
        no_skills: true,
        mcp_path: Some(path),
        ..configuration()
    };
    let state = AgentState::boot_in(
        dir.path(),
        model(),
        &config,
        CompactionSettings::for_context_window(65_536),
        ApprovalMode::Yolo,
        true,
        None,
    )
    .await?;
    let registry = state.lock().await.mcp();
    assert_eq!(registry.server_count(), 0);
    assert!(!registry.is_empty());
    assert_eq!(registry.diagnostics().len(), 1);
    assert!(registry.diagnostics()[0].contains("server 'gone': failed"));
    Ok(())
}
