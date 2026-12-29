//! Integration tests for the project trust gate: the trigger detection, the
//! saved-decision store with its ancestor inheritance, and the boot gating of
//! `.mcp.json` and the project skill directories. No test touches the network;
//! the MCP fixture is the same `sh` server the mcp tests use.

use std::path::Path;
use std::sync::Arc;

use pretty_assertions::assert_eq;
use serde_json::json;

use clanker::agent::AgentState;
use clanker::compaction::CompactionSettings;
use clanker::config::{self, Configuration};
use clanker::llamacpp_client::{Model, Object};
use clanker::skills::SkillScope;
use clanker::tools::ApprovalMode;
use clanker::trust::{
    TrustDecision, TrustStore, decide, has_trust_requiring_resources, trust_requiring_paths,
};
use tempfile::tempdir;
use tokio::sync::Mutex;

/// A stdio MCP fixture: answers initialize, tools/list and tools/call.
const FIXTURE: &str = r#"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed 's/.*"id":\([0-9]*\).*/\1/')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-03-26","capabilities":{},"serverInfo":{"name":"fixture","version":"1"}}}\n' "$id" ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"echo","description":"e","inputSchema":{"type":"object","properties":{"text":{"type":"string"}}}}]}}\n' "$id" ;;
  esac
done
"#;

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

fn skill_md(name: &str, description: &str) -> String {
    format!("---\nname: {name}\ndescription: {description}\n---\n\n# {name}\nDo the thing.\n")
}

/// A project with every trigger present: `.mcp.json`, both skills directories
/// and an `AGENTS.md` carrying the marker the boot tests look for.
fn write_project(dir: &Path, server: serde_json::Value) {
    std::fs::write(
        dir.join(".mcp.json"),
        json!({"mcpServers": {"demo": server}}).to_string(),
    )
    .expect("write .mcp.json");
    std::fs::create_dir_all(dir.join(".clanker/skills/demo")).expect("create skills dir");
    std::fs::write(
        dir.join(".clanker/skills/demo/SKILL.md"),
        skill_md("demo", "A project skill."),
    )
    .expect("write SKILL.md");
    std::fs::write(dir.join("AGENTS.md"), "TRUST-TEST-MARKER").expect("write AGENTS.md");
}

fn fixture_server() -> serde_json::Value {
    json!({"command": "sh", "args": ["-c", FIXTURE]})
}

async fn boot(dir: &Path, trusted: bool) -> anyhow::Result<Arc<Mutex<AgentState>>> {
    let config = Configuration {
        no_skills: false,
        mcp_path: None,
        ..configuration()
    };
    AgentState::boot_in(
        dir,
        model(),
        &config,
        CompactionSettings::for_context_window(65_536),
        ApprovalMode::Yolo,
        trusted,
        None,
    )
    .await
}

// ---------------------------------------------------------------------------
// Trigger detection.
// ---------------------------------------------------------------------------

#[test]
fn test_trust_requiring_resources() {
    let dir = tempdir().expect("tempdir");
    // A bare directory and an `AGENTS.md`-only directory never trigger.
    assert!(!has_trust_requiring_resources(dir.path()));
    std::fs::write(dir.path().join("AGENTS.md"), "x").expect("write");
    assert!(!has_trust_requiring_resources(dir.path()));

    std::fs::create_dir_all(dir.path().join(".clanker/skills")).expect("create");
    assert_eq!(trust_requiring_paths(dir.path()), [".clanker/skills"]);
    std::fs::create_dir_all(dir.path().join(".agents/skills")).expect("create");
    std::fs::write(dir.path().join(".mcp.json"), "{}").expect("write");
    // The declaration order, not the filesystem order.
    assert_eq!(
        trust_requiring_paths(dir.path()),
        [".mcp.json", ".clanker/skills", ".agents/skills"]
    );
}

// ---------------------------------------------------------------------------
// The store.
// ---------------------------------------------------------------------------

#[test]
fn test_trust_store_round_trip_and_inheritance() {
    let dir = tempdir().expect("tempdir");
    let config = dir.path().join("config.toml");
    let store = TrustStore::new(Some(&config));
    let child = dir.path().join("project");
    std::fs::create_dir(&child).expect("create child");

    assert_eq!(store.get(dir.path()), None);
    store.set(dir.path(), true).expect("set");
    assert_eq!(store.get(dir.path()), Some(true));
    // The child inherits the parent's decision.
    assert_eq!(store.get(&child), Some(true));
    // The nearer entry wins, and the parent keeps its own.
    store.set(&child, false).expect("set child");
    assert_eq!(store.get(&child), Some(false));
    assert_eq!(store.get(dir.path()), Some(true));

    let entry = store.entry(&child).expect("entry");
    assert_eq!(entry.decision, false);
    assert_eq!(
        std::fs::canonicalize(&child).expect("canonical"),
        entry.path,
        "the entry names the directory the decision came from"
    );
}

#[test]
fn test_trust_store_without_config_file_is_inert() {
    let store = TrustStore::new(None);
    let dir = tempdir().expect("tempdir");
    assert_eq!(store.get(dir.path()), None);
    assert!(
        store.set(dir.path(), true).is_err(),
        "saving without a config file fails"
    );
}

// ---------------------------------------------------------------------------
// The resolution order.
// ---------------------------------------------------------------------------

#[test]
fn test_decide_precedence() {
    // The flag beats the saved decision.
    assert_eq!(
        decide(Some(true), Some(false), true),
        TrustDecision::Trusted
    );
    assert_eq!(
        decide(Some(false), Some(true), false),
        TrustDecision::Untrusted
    );
    // A saved decision beats auto-trust: a saved "no" stays "no" even where
    // nothing triggers.
    assert_eq!(decide(None, Some(true), false), TrustDecision::Trusted);
    assert_eq!(decide(None, Some(false), false), TrustDecision::Untrusted);
    // No flag and no saved decision: triggers ask, an empty directory trusts.
    assert_eq!(decide(None, None, true), TrustDecision::Ask);
    assert_eq!(decide(None, None, false), TrustDecision::Trusted);
}

// ---------------------------------------------------------------------------
// The boot gating.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_untrusted_boot_skips_project_resources() -> anyhow::Result<()> {
    let dir = tempdir().expect("tempdir");
    let project = dir.path().join("project");
    std::fs::create_dir(&project)?;
    write_project(&project, fixture_server());

    let state = boot(&project, false).await?;
    let (servers, project_skills, prompt) = {
        let state = state.lock().await;
        (
            state.mcp().server_count(),
            state
                .skills()
                .skills
                .iter()
                .filter(|skill| skill.scope == SkillScope::Project)
                .count(),
            state
                .history()
                .next()
                .expect("the system prompt")
                .content
                .clone(),
        )
    };
    assert_eq!(servers, 0, "the project .mcp.json stays out");
    assert_eq!(project_skills, 0, "the project skills stay out");
    assert!(
        prompt.contains("TRUST-TEST-MARKER"),
        "AGENTS.md loads even untrusted: {prompt}"
    );
    Ok(())
}

#[tokio::test]
async fn test_trusted_boot_loads_project_resources() -> anyhow::Result<()> {
    let dir = tempdir().expect("tempdir");
    let project = dir.path().join("project");
    std::fs::create_dir(&project)?;
    write_project(&project, fixture_server());

    let state = boot(&project, true).await?;
    let (servers, project_skills, prompt) = {
        let state = state.lock().await;
        (
            state.mcp().server_count(),
            state
                .skills()
                .skills
                .iter()
                .filter(|skill| skill.scope == SkillScope::Project)
                .count(),
            state
                .history()
                .next()
                .expect("the system prompt")
                .content
                .clone(),
        )
    };
    assert_eq!(servers, 1, "the project .mcp.json loads");
    assert_eq!(project_skills, 1, "the project skill loads");
    assert!(prompt.contains("TRUST-TEST-MARKER"), "{prompt}");
    Ok(())
}

#[tokio::test]
async fn test_global_mcp_survives_untrusted_project() -> anyhow::Result<()> {
    let dir = tempdir().expect("tempdir");
    let project = dir.path().join("project");
    std::fs::create_dir(&project)?;
    let global = dir.path().join("mcp.json");
    std::fs::write(
        &global,
        json!({"mcpServers": {"global-one": {"command": "sh", "args": ["-c", FIXTURE]}}})
            .to_string(),
    )?;
    write_project(&project, fixture_server());

    let config = Configuration {
        no_skills: true,
        mcp_path: Some(global),
        ..configuration()
    };
    let untrusted = AgentState::boot_in(
        &project,
        model(),
        &config,
        CompactionSettings::for_context_window(65_536),
        ApprovalMode::Yolo,
        false,
        None,
    )
    .await?;
    let trusted = AgentState::boot_in(
        &project,
        model(),
        &config,
        CompactionSettings::for_context_window(65_536),
        ApprovalMode::Yolo,
        true,
        None,
    )
    .await?;
    assert_eq!(untrusted.lock().await.mcp().server_count(), 1);
    assert_eq!(trusted.lock().await.mcp().server_count(), 2);
    Ok(())
}
