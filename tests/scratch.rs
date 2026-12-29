use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use clanker::agent::AgentState;
use clanker::codemode::CodemodeStore;
use clanker::compaction::CompactionSettings;
use clanker::config::{Configuration, Overrides, WebConfig};
use clanker::llamacpp_client::{Model, Object};
use clanker::mcp::McpRegistry;
use clanker::session;
use clanker::tools::{
    ApprovalGate, ApprovalMode, SchemaMode, TOOL_CODEMODE, TOOL_EDIT_FILE, TOOL_WRITE_FILE, Taint,
    ToolContext, ToolPolicy, handle_tool_call,
};
use serde_json::{Value, json};
use tokio::sync::Mutex;
use uuid::Uuid;

async fn call(
    policy: ToolPolicy,
    root: &Path,
    scratch: Option<&Path>,
    name: &str,
    args: Value,
) -> Result<String, String> {
    let gate = ApprovalGate::yolo();
    let store = CodemodeStore::default();
    let web = WebConfig::default();
    let taint = Taint::default();
    let mcp = McpRegistry::default();
    let output = handle_tool_call(
        policy,
        SchemaMode::Standard,
        root,
        name,
        &args.to_string(),
        &ToolContext {
            gate: &gate,
            store: &store,
            web: &web,
            taint: &taint,
            mcp: &mcp,
            scratch_dir: scratch,
        },
    )
    .await?;
    Ok(output.text)
}

#[tokio::test]
async fn scratch_writes_are_limited_to_project_and_scratch() -> anyhow::Result<()> {
    let project = tempfile::tempdir()?;
    let scratch = tempfile::tempdir()?;
    let outside = tempfile::tempdir()?;
    let target = scratch.path().join("nested/file.txt");

    call(
        ToolPolicy::Full,
        project.path(),
        Some(scratch.path()),
        TOOL_WRITE_FILE,
        json!({"path": target, "content": "before"}),
    )
    .await
    .map_err(anyhow::Error::msg)?;
    assert_eq!(tokio::fs::read_to_string(&target).await?, "before");

    call(
        ToolPolicy::Full,
        project.path(),
        Some(scratch.path()),
        TOOL_EDIT_FILE,
        json!({"path": target, "edits": [{"oldText": "before", "newText": "after"}]}),
    )
    .await
    .map_err(anyhow::Error::msg)?;
    assert_eq!(tokio::fs::read_to_string(&target).await?, "after");

    let project_target = project.path().join("project.txt");
    call(
        ToolPolicy::Full,
        project.path(),
        Some(scratch.path()),
        TOOL_WRITE_FILE,
        json!({"path": project_target, "content": "project"}),
    )
    .await
    .map_err(anyhow::Error::msg)?;
    assert_eq!(tokio::fs::read_to_string(project_target).await?, "project");

    let outside_target = outside.path().join("outside.txt");
    let err = call(
        ToolPolicy::Full,
        project.path(),
        Some(scratch.path()),
        TOOL_WRITE_FILE,
        json!({"path": outside_target, "content": "no"}),
    )
    .await
    .expect_err("outside scratch");
    assert!(err.contains("is not a child of root dir"), "{err}");
    assert!(!tokio::fs::try_exists(outside_target).await?);

    let escape_name = format!("{}.txt", Uuid::now_v7());
    let escape = scratch
        .path()
        .join("nested")
        .join("..")
        .join("..")
        .join(&escape_name);
    let err = call(
        ToolPolicy::Full,
        project.path(),
        Some(scratch.path()),
        TOOL_WRITE_FILE,
        json!({"path": escape, "content": "no"}),
    )
    .await
    .expect_err("parent escape");
    assert!(err.contains("is not a child of root dir"), "{err}");
    assert!(!tokio::fs::try_exists(std::env::temp_dir().join(escape_name)).await?);

    let link = scratch.path().join("link");
    std::os::unix::fs::symlink(outside.path(), &link)?;
    let linked_target = outside.path().join("linked.txt");
    let err = call(
        ToolPolicy::Full,
        project.path(),
        Some(scratch.path()),
        TOOL_WRITE_FILE,
        json!({"path": link.join("linked.txt"), "content": "no"}),
    )
    .await
    .expect_err("symlink escape");
    assert!(err.contains("contains a symlink"), "{err}");
    assert!(!tokio::fs::try_exists(linked_target).await?);

    let read_only_target = scratch.path().join("read-only.txt");
    let err = call(
        ToolPolicy::ReadOnly,
        project.path(),
        Some(scratch.path()),
        TOOL_WRITE_FILE,
        json!({"path": read_only_target, "content": "no"}),
    )
    .await
    .expect_err("read-only");
    assert!(err.contains("not permitted"), "{err}");
    assert!(!tokio::fs::try_exists(read_only_target).await?);

    std::fs::remove_dir_all(scratch.path())?;
    let project_after_scratch = project.path().join("after-scratch.txt");
    call(
        ToolPolicy::Full,
        project.path(),
        Some(scratch.path()),
        TOOL_WRITE_FILE,
        json!({"path": project_after_scratch, "content": "project"}),
    )
    .await
    .map_err(anyhow::Error::msg)?;
    assert_eq!(
        tokio::fs::read_to_string(project_after_scratch).await?,
        "project"
    );
    Ok(())
}

struct ScratchCleanup(PathBuf);

impl Drop for ScratchCleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn configuration(profile: ToolPolicy, session_dir: &Path) -> Configuration {
    Configuration {
        no_skills: true,
        session_dir: Some(session_dir.to_path_buf()),
        mcp_path: None,
        profile,
        ..Overrides::default()
            .resolve()
            .expect("the default provider URL is valid")
    }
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

async fn boot(
    profile: ToolPolicy,
    session_dir: &Path,
    opened: Option<session::Opened>,
) -> anyhow::Result<Arc<Mutex<AgentState>>> {
    AgentState::boot(
        model(),
        &configuration(profile, session_dir),
        CompactionSettings::for_context_window(65_536),
        ApprovalMode::Yolo,
        true,
        opened,
    )
    .await
}

fn scratch_path(id: Uuid) -> anyhow::Result<PathBuf> {
    Ok(std::fs::canonicalize(std::env::temp_dir())?.join(format!("clanker-{id}")))
}

#[tokio::test]
async fn boot_creates_session_scratch_and_read_only_creates_none() -> anyhow::Result<()> {
    let session_dir = tempfile::tempdir()?;
    let cwd = tokio::fs::canonicalize(".").await?;
    let opened = session::Opened::fresh(&session::dir(session_dir.path(), &cwd), &cwd, None);
    let id = opened.log.id();
    let scratch = scratch_path(id)?;
    let _cleanup = ScratchCleanup(scratch.clone());

    let state = boot(ToolPolicy::Full, session_dir.path(), Some(opened)).await?;
    assert!(scratch.is_dir());
    let prompt = state
        .lock()
        .await
        .history()
        .next()
        .expect("system prompt")
        .content
        .clone();
    assert!(prompt.contains(&scratch.display().to_string()), "{prompt}");
    drop(state);

    let opened = session::Opened::fresh(&session::dir(session_dir.path(), &cwd), &cwd, None);
    let read_only_id = opened.log.id();
    let read_only_scratch = scratch_path(read_only_id)?;
    let state = boot(ToolPolicy::ReadOnly, session_dir.path(), Some(opened)).await?;
    assert!(!read_only_scratch.exists());
    let prompt = state
        .lock()
        .await
        .history()
        .next()
        .expect("system prompt")
        .content
        .clone();
    assert!(!prompt.contains("session scratch directory"), "{prompt}");
    Ok(())
}

#[tokio::test]
async fn opening_a_new_session_replaces_session_local_state() -> anyhow::Result<()> {
    let session_dir = tempfile::tempdir()?;
    let cwd = tokio::fs::canonicalize(".").await?;
    let opened = session::Opened::fresh(&session::dir(session_dir.path(), &cwd), &cwd, None);
    let first_scratch = scratch_path(opened.log.id())?;
    let _first_cleanup = ScratchCleanup(first_scratch.clone());
    let state = boot(ToolPolicy::Full, session_dir.path(), Some(opened)).await?;

    let (old_approval, old_store) = {
        let guard = state.lock().await;
        let approval = guard.approval_session();
        approval.store(true, Ordering::Relaxed);
        (approval, guard.codemode_store())
    };
    let gate = ApprovalGate::yolo();
    let web = WebConfig::default();
    let taint = Taint::default();
    let mcp = McpRegistry::default();
    handle_tool_call(
        ToolPolicy::Full,
        SchemaMode::Standard,
        &cwd,
        TOOL_CODEMODE,
        &json!({"code": "store('session_key', 'old')"}).to_string(),
        &ToolContext {
            gate: &gate,
            store: &old_store,
            web: &web,
            taint: &taint,
            mcp: &mcp,
            scratch_dir: None,
        },
    )
    .await
    .map_err(anyhow::Error::msg)?;
    assert_eq!(old_store.snapshot().len(), 1);

    state.lock().await.reset()?;
    let guard = state.lock().await;
    let new_approval = guard.approval_session();
    assert!(!new_approval.load(Ordering::Relaxed));
    assert!(!Arc::ptr_eq(&old_approval, &new_approval));
    assert!(guard.codemode_store().snapshot().is_empty());

    let second_scratch = guard
        .scratch_dir()
        .expect("a writable session has a scratch directory")
        .to_path_buf();
    let _second_cleanup = ScratchCleanup(second_scratch.clone());
    let prompt = guard
        .history()
        .next()
        .expect("system prompt")
        .content
        .clone();
    assert_ne!(first_scratch, second_scratch);
    assert!(
        prompt.contains(&second_scratch.display().to_string()),
        "the prompt names the new scratch directory: {prompt}"
    );
    assert!(
        !prompt.contains(&first_scratch.display().to_string()),
        "the prompt does not retain the old scratch directory: {prompt}"
    );
    Ok(())
}
