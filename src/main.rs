//! A self-bootstrapping coding harness with local AI only, inspired by Pi.
//!
//! Drives a local OpenAI-compatible inference server, advertises file and
//! bash tools to the model, and renders the session in the terminal. See
//! README.md for the full documentation.

use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use anyhow::Context;
use chrono::Local;
use clanker::agent::{self, AgentState, Interrupt, Slash, parse_slash_command};
use clanker::cli::{CliOptions, SessionOptions};
use clanker::codemode::CodemodeStore;
use clanker::config::{Configuration, Overrides, compaction_settings, load};
use clanker::editor::LineEditor;
use clanker::llamacpp_client::{ChatMessage, LlamaCppClient, Model, pick_model};
use clanker::session::{self, Request};
use clanker::skills::{SkillScope, expand_skill_command};
use clanker::tools::{
    ApprovalGate, ApprovalMode, INTERRUPTED, NO_BASH, ToolPolicy, WebConfig, bash_program,
};
use clanker::ui::{self, Terminal, Ui, clip, render, replay};
use clap::{Parser, Subcommand};
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::Mutex;
use tokio::sync::mpsc;
use tracing::debug;
use tracing::level_filters::LevelFilter;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The widest session id the listing prints, in characters.
const ID_WIDTH: usize = 36;

/// How much of a session's first user message the `/sessions` label shows.
const LABEL_CHARS: usize = 48;

#[derive(Debug, Parser)]
#[command(version, about)]
struct Args {
    /// Path of the config file, overriding the default location
    /// ($XDG_CONFIG_HOME/clanker/config.toml).
    #[arg(long, global = true, env = "CLANKER_CONFIG", value_name = "PATH")]
    config: Option<PathBuf>,

    #[command(flatten)]
    options: CliOptions,

    #[command(flatten)]
    session: SessionOptions,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Print the provider model list as JSON.
    Models,

    /// Print the provider /props as JSON (llama.cpp).
    Props,

    /// Run one agent turn on the text, then exit.
    Prompt { text: String },

    /// Interactive session, terminal only.
    Chat,
}

/// The session `chat` and `prompt` share: the approval mode, the web config,
/// the agent state and the renderer, with the startup lines already printed.
struct Session {
    approval: ApprovalMode,
    web: WebConfig,
    state: Arc<Mutex<AgentState>>,
    ui: Ui,
}

/// The session settings every turn of one process runs under: the approval
/// mode, the session-wide allow flag, the codemode store, the web config and
/// whether a terminal is attached to answer questions.
struct Turn<'a> {
    approval: ApprovalMode,
    session: &'a Arc<AtomicBool>,
    store: &'a CodemodeStore,
    web: &'a WebConfig,
    interactive: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::registry()
        .with(tracing_subscriber::fmt::layer().with_writer(std::io::stderr))
        .with(
            EnvFilter::builder()
                .with_default_directive(LevelFilter::INFO.into())
                .from_env_lossy(),
        )
        .init();

    let args = Args::parse();
    let configuration = {
        let file = load(args.config.as_deref())?;
        Overrides::from(&args.options).merge(file).resolve()?
    };
    let mut client = LlamaCppClient::new(configuration.provider_url.clone())?
        .with_read_timeout(Duration::from_secs(configuration.read_timeout))?;
    if let Some(api_key) = &configuration.api_key {
        client = client.with_api_key(api_key)?;
    }
    match args.command {
        Commands::Models => models(client).await?,
        Commands::Props => props(client).await?,
        Commands::Prompt { text } => {
            reject_session_flags(&args.session)?;
            if !configuration.yolo
                && configuration.profile != ToolPolicy::ReadOnly
                && !io::stdin().is_terminal()
            {
                anyhow::bail!(
                    "'prompt' has no terminal to ask in, and ask-mode approval needs one. Run \
                     'clanker chat', pass --profile read-only, or pass --yolo to run commands \
                     without asking."
                );
            }
            let model = load_model(&client, configuration.model.clone()).await?;
            prompt(client, configuration, model, text).await?
        }
        Commands::Chat => {
            let request = open_request(&configuration, &args.session)?;
            let model = load_model(&client, configuration.model.clone()).await?;
            chat(client, configuration, request, model).await?
        }
    }
    Ok(())
}

/// The session flag `session` sets, for the errors that refuse one.
fn session_flag(session: &SessionOptions) -> Option<&'static str> {
    if session.cont {
        Some("--continue")
    } else if session.session.is_some() {
        Some("--session")
    } else if session.name.is_some() {
        Some("--name")
    } else {
        None
    }
}

/// `prompt` runs one turn and exits, so a flag that selects a session to run in
/// is refused rather than silently dropped.
fn reject_session_flags(session: &SessionOptions) -> anyhow::Result<()> {
    match session_flag(session) {
        Some(flag) => anyhow::bail!(
            "{flag} selects a session to run in, and 'prompt' runs one turn and exits. Run \
             'clanker chat' instead."
        ),
        None => Ok(()),
    }
}

/// The session a `chat` run opens. `--no-session` writes no file, so a flag that
/// names one cannot also hold; picking one silently would hide the other.
fn open_request(
    configuration: &Configuration,
    session: &SessionOptions,
) -> anyhow::Result<Request> {
    if configuration.no_session {
        return match session_flag(session) {
            Some(flag) => anyhow::bail!(
                "{flag} names a session file and --no-session writes none. Pass one, not both."
            ),
            None => Ok(Request::Off),
        };
    }
    Ok(if session.cont {
        Request::Continue
    } else if let Some(id) = &session.session {
        Request::Resume(id.clone())
    } else {
        Request::New {
            name: session.name.clone(),
        }
    })
}

async fn load_model(client: &LlamaCppClient, model: Option<String>) -> anyhow::Result<Model> {
    let models = client.models().await?;
    pick_model(&models, model.as_deref())
}

async fn models(client: LlamaCppClient) -> anyhow::Result<()> {
    let models = client.models().await?;
    println!("{}", serde_json::to_string_pretty(&models)?);
    Ok(())
}

async fn props(client: LlamaCppClient) -> anyhow::Result<()> {
    let props = client.props().await?;
    println!("{}", serde_json::to_string_pretty(&props)?);
    Ok(())
}

async fn chat(
    client: LlamaCppClient,
    configuration: Configuration,
    request: Request,
    model: Model,
) -> anyhow::Result<()> {
    let stdin = std::io::stdin();
    if !stdin.is_terminal() {
        anyhow::bail!("Chat only supports terminal");
    }
    let Session {
        approval,
        web,
        state,
        ui,
    } = boot_session(&client, &configuration, &request, model).await?;

    let mut term = Terminal::new();
    if !matches!(request, Request::Off) {
        replay_state(&state, ui, &mut term, &request).await?;
    }
    let mut editor = LineEditor::new();
    let marker = ui.input_marker();
    let session = Arc::new(AtomicBool::new(false));
    let store = CodemodeStore::default();
    let turn = Turn {
        approval,
        session: &session,
        store: &store,
        web: &web,
        interactive: true,
    };

    loop {
        let prompt = {
            let state = state.lock().await;
            ui.prompt(state.context_tokens(), state.context_window())
        };
        let Some(input) = ui::read_input(&mut term, &mut editor, &prompt, &marker).await? else {
            println!("exit");
            return Ok(());
        };
        let input = input.trim();

        if input.is_empty() {
            continue;
        }

        match parse_slash_command(input) {
            Some(Slash::Compact(focus)) => {
                let start = {
                    let state = state.lock().await;
                    state
                        .can_compact()
                        .then(|| (state.context_tokens(), state.context_window()))
                };
                if let Some((tokens, window)) = start {
                    println!("{}", ui.compaction_start(tokens, window));
                }
                match agent::compact(&state, &client, focus.as_deref()).await {
                    Ok(Some(report)) => println!("{}", ui.compaction(&report)),
                    Ok(None) => println!("{}", ui.notice("Nothing to compact")),
                    Err(err) => eprintln!("{}", ui.error(&err)),
                }
                continue;
            }
            Some(Slash::Dump) => {
                match dump_state(&state, &store).await {
                    Ok(path) => println!(
                        "{}",
                        ui.notice(&format!("State dumped to {}", path.display()))
                    ),
                    Err(err) => eprintln!("{}", ui.error(&err)),
                }
                continue;
            }
            Some(Slash::Skill { name, args }) => {
                let expanded = match expand_input(&state, &name, args.as_deref(), &ui).await {
                    Some(Ok(expanded)) => expanded,
                    Some(Err(err)) => {
                        eprintln!("{}", ui.error(&err));
                        input.to_owned()
                    }
                    None => {
                        println!("{}", ui.notice(&unknown_skill_notice(&state, &name).await));
                        input.to_owned()
                    }
                };
                state
                    .lock()
                    .await
                    .push_message(ChatMessage::user_message(expanded));
                if let Err(err) = run_turn(&client, &state, ui, &turn, &mut term).await {
                    eprintln!("{}", ui.error(&err));
                }
                println!();
                continue;
            }
            Some(Slash::Skills) => {
                println!("{}", skills_listing(&state, &ui).await);
                continue;
            }
            Some(Slash::Continue) => {
                if let Err(err) = reopen(&state, ui, &mut term, None).await {
                    eprintln!("{}", ui.error(&err));
                }
                continue;
            }
            Some(Slash::Resume(id)) => {
                if let Err(err) = reopen(&state, ui, &mut term, Some(&id)).await {
                    eprintln!("{}", ui.error(&err));
                }
                continue;
            }
            Some(Slash::New) => {
                result(&ui, fresh(&state).await);
                continue;
            }
            Some(Slash::Name(text)) => {
                let message = {
                    let mut state = state.lock().await;
                    name_message(&mut state, text.as_deref())
                };
                println!("{}", ui.notice(&message));
                continue;
            }
            Some(Slash::Session) => {
                let message = {
                    let state = state.lock().await;
                    session_message(&state)
                };
                println!("{}", ui.notice(&message));
                continue;
            }
            Some(Slash::Sessions) => {
                let listing = {
                    let state = state.lock().await;
                    sessions_message(&state)
                };
                result(&ui, listing);
                continue;
            }
            Some(Slash::Copy) => {
                let message = {
                    let state = state.lock().await;
                    state.copy().map(|log| {
                        format!(
                            "copied to session {} · open it with: clanker --session {} chat",
                            short(&log.id()),
                            short(&log.id())
                        )
                    })
                };
                result(&ui, message);
                continue;
            }
            Some(Slash::Untaint) => {
                let message = {
                    let mut state = state.lock().await;
                    let was_tainted = state.taint().tainted();
                    state.taint().clear();
                    // The clear happens between turns, with no message to carry
                    // the taint entry: write it here.
                    state.sync_taint();
                    if was_tainted {
                        "web taint cleared; bash approvals follow the session mode again".to_owned()
                    } else {
                        "the session was not tainted".to_owned()
                    }
                };
                println!("{}", ui.notice(&message));
                continue;
            }
            None => {}
        }

        state
            .lock()
            .await
            .push_message(ChatMessage::user_message(input));

        if let Err(err) = run_turn(&client, &state, ui, &turn, &mut term).await {
            eprintln!("{}", ui.error(&err));
        }
        println!();
    }
}

async fn dump_state(state: &Mutex<AgentState>, store: &CodemodeStore) -> anyhow::Result<PathBuf> {
    let json = {
        let guard = state.lock().await;
        let mut value = serde_json::to_value(&*guard)?;
        if let Some(map) = value.as_object_mut() {
            map.insert(
                "codemode_store".to_owned(),
                serde_json::to_value(store.snapshot())?,
            );
        }
        serde_json::to_string_pretty(&value)?
    };
    let path = PathBuf::from(format!(
        "clanker-state-{timestamp}.json",
        timestamp = Local::now().format("%Y%m%d%H%M%S")
    ));
    tokio::fs::write(&path, json).await?;
    Ok(path)
}

fn result(ui: &Ui, outcome: anyhow::Result<String>) {
    match outcome {
        Ok(message) => println!("{}", ui.notice(&message)),
        Err(err) => eprintln!("{}", ui.error(&err)),
    }
}

/// `/continue` and `/resume <id>`: open the session in place and print it like
/// a boot resume. The error names the path and the reason, because falling
/// through to an older session would leave the user working on a history they
/// did not choose.
async fn reopen(
    state: &Arc<Mutex<AgentState>>,
    ui: Ui,
    term: &mut Terminal,
    id: Option<&str>,
) -> anyhow::Result<()> {
    let request = {
        let mut state = state.lock().await;
        let request = match id {
            Some(id) => Request::Resume(id.to_owned()),
            None => Request::Continue,
        };
        let root = state
            .session_root()
            .context("This session runs with --no-session, so it has no session directory")?
            .to_path_buf();
        let opened = session::open(&request, &root, state.root_dir())?
            .context("This session runs with --no-session, so it has no session directory")?;
        state.open(opened);
        request
    };
    if state.lock().await.history().count() <= 1 {
        println!("{}", ui.notice("no earlier session to restore"));
        return Ok(());
    }
    replay_state(state, ui, term, &request).await
}

/// Print a restored session: the history through the live renderer, then the
/// session line last, so it names the session the transcript came from. A
/// fresh session, or `--continue` on an empty directory, prints the line
/// alone: `--continue` says so, because a silent new session reads like a
/// resumed one.
async fn replay_state(
    state: &Arc<Mutex<AgentState>>,
    ui: Ui,
    term: &mut Terminal,
    request: &Request,
) -> anyhow::Result<()> {
    let messages = state
        .lock()
        .await
        .history()
        .skip(1)
        .cloned()
        .collect::<Vec<_>>();
    if !messages.is_empty() {
        replay(&messages, ui, term, &mut io::stdout()).await?;
    }
    let note = {
        let state = state.lock().await;
        let log = state
            .log()
            .context("A session that writes always has a log")?;
        if !messages.is_empty() || !matches!(request, Request::Continue) {
            format!(
                "session {} · {} · {} messages · {}",
                short(&log.id()),
                log.name().unwrap_or("unnamed"),
                messages.len(),
                log.path().display()
            )
        } else {
            format!(
                "no earlier session in this directory · starting session {}",
                short(&log.id())
            )
        }
    };
    println!("{}", ui.notice(&note));
    Ok(())
}

/// `/new`: a fresh session in place, the old file untouched.
async fn fresh(state: &Mutex<AgentState>) -> anyhow::Result<String> {
    let mut state = state.lock().await;
    state.reset()?;
    let log = state
        .log()
        .context("a session that was just reset always has a log")?;
    Ok(format!(
        "new session {} · {} · the old file is untouched",
        short(&log.id()),
        log.path().display()
    ))
}

/// `/name <text>` names the session, `/name` on its own prints the current one.
fn name_message(state: &mut AgentState, text: Option<&str>) -> String {
    let Some(log) = state.log_mut() else {
        return "this session runs with --no-session, so it has no name".to_owned();
    };
    match text {
        Some(text) => {
            log.set_name(text);
            match log.name() {
                Some(name) => format!("session {} named '{name}'", short(&log.id())),
                None => "Usage: /name <name>".to_owned(),
            }
        }
        None => match log.name() {
            Some(name) => format!("session {} is named '{name}'", short(&log.id())),
            None => "this session has no name; use /name <name>".to_owned(),
        },
    }
}

/// `/session`: name, id, file path and message count. No tokens or cost: the
/// ledger is not persisted, so a restored session's numbers start here.
fn session_message(state: &AgentState) -> String {
    let Some(log) = state.log() else {
        return "this session runs with --no-session and has no file".to_owned();
    };
    format!(
        "session {} · {} · {} messages · {}",
        short(&log.id()),
        log.name().unwrap_or("unnamed"),
        state.history().count().saturating_sub(1),
        log.path().display()
    )
}

/// `/sessions`: this directory's sessions, newest first, the current one marked.
/// Reading a whole file per entry is what makes the preview and the message
/// count possible, and at the volume of a personal session directory it is
/// fine.
fn sessions_message(state: &AgentState) -> anyhow::Result<String> {
    let dir = state.session_dir()?;
    let current = state.log().map(|log| log.id());
    let sessions = session::list(&dir)?;
    if sessions.is_empty() {
        return Ok("no sessions in this directory".to_owned());
    }
    let width = sessions
        .iter()
        .map(|info| info.id.to_string().len())
        .max()
        .unwrap_or(ID_WIDTH);
    let lines = sessions.iter().map(|info| {
        let label = info
            .name
            .as_deref()
            .or(info.preview.as_deref())
            .unwrap_or("(empty)");
        format!(
            "{} {:width$} {}{} · {} messages",
            info.created.format("%Y-%m-%d %H:%M"),
            info.id,
            clip(label, LABEL_CHARS),
            if current == Some(info.id) {
                " · current"
            } else {
                ""
            },
            info.messages,
            width = width
        )
    });
    Ok(lines.collect::<Vec<_>>().join("\n"))
}

/// The first eight characters of an id: long enough to be unambiguous among a
/// directory's sessions, short enough for a line.
fn short(id: &uuid::Uuid) -> String {
    id.to_string().chars().take(8).collect()
}

async fn prompt(
    client: LlamaCppClient,
    configuration: Configuration,
    model: Model,
    text: String,
) -> anyhow::Result<()> {
    let Session {
        approval,
        web,
        state,
        ui,
    } = boot_session(&client, &configuration, &Request::Off, model).await?;
    let text = expand_prompt_text(&state, text, &ui).await;
    state
        .lock()
        .await
        .push_message(ChatMessage::user_message(text));
    let session = Arc::new(AtomicBool::new(false));
    let store = CodemodeStore::default();
    let mut term = Terminal::new();
    let turn = Turn {
        approval,
        session: &session,
        store: &store,
        web: &web,
        interactive: false,
    };
    run_turn(&client, &state, ui, &turn, &mut term).await
}

async fn boot_session(
    client: &LlamaCppClient,
    configuration: &Configuration,
    request: &Request,
    model: Model,
) -> anyhow::Result<Session> {
    let approval = ApprovalMode::from_yolo(configuration.yolo);
    let web = WebConfig::from_configuration(configuration)?;
    // A run with no session needs no directory, so a machine with no home still
    // runs under `--no-session`.
    let opened = match request {
        Request::Off => None,
        _ => {
            let root = session::root(configuration.session_dir.as_deref()).context(
                "No session directory: set $XDG_DATA_HOME or $HOME, or pass --session-dir or \
                 --no-session",
            )?;
            let cwd = tokio::fs::canonicalize(Path::new(".")).await?;
            session::open(request, &root, &cwd)?
        }
    };
    let state = AgentState::boot(
        model,
        configuration,
        compaction_settings(client, configuration).await?,
        approval,
        opened,
    )
    .await?;
    let ui = Ui::new(
        configuration.show_reasoning,
        configuration.show_summary,
        configuration.profile,
    )
    .with_approval(approval);
    println!("{}", ui.notice(&bash_line()?));
    print_skills(&state, &ui).await;
    print_mcp(&state, &ui).await;
    Ok(Session {
        approval,
        web,
        state,
        ui,
    })
}

/// The startup line naming the program that will run the commands.
fn bash_line() -> anyhow::Result<String> {
    let bash = bash_program().context(NO_BASH)?;
    Ok(format!("bash · {}", bash.display()))
}

/// The startup skills lines: the summary, and when project-scoped skills
/// loaded, the untrusted-sources line. Printed whenever the session scanned
/// any root, so a fully gitignored skills tree shows `0 loaded` rather than
/// silence; a session with no roots prints nothing.
async fn print_skills(state: &Arc<Mutex<AgentState>>, ui: &Ui) {
    let (loaded, warnings, roots, project) = {
        let state = state.lock().await;
        let registry = state.skills();
        (
            registry.skills.len(),
            registry.diagnostics.len(),
            registry.roots_scanned,
            registry
                .skills
                .iter()
                .filter(|skill| skill.scope == SkillScope::Project)
                .count(),
        )
    };
    if roots == 0 {
        return;
    }
    println!("{}", ui.skills_summary(loaded, warnings));
    if project > 0 {
        println!("{}", ui.skills_untrusted(project));
    }
}

/// The startup MCP line: the servers and tools that connected, and the
/// warnings of the servers and entries that failed. A session with no MCP
/// config prints nothing.
async fn print_mcp(state: &Arc<Mutex<AgentState>>, ui: &Ui) {
    let (servers, tools, diagnostics) = {
        let state = state.lock().await;
        let registry = state.mcp();
        (
            registry.server_count(),
            registry.tool_count(),
            registry.diagnostics().to_vec(),
        )
    };
    if servers == 0 && diagnostics.is_empty() {
        return;
    }
    println!("{}", ui.mcp_summary(servers, tools, diagnostics.len()));
    for diagnostic in &diagnostics {
        println!("{}", ui.notice(diagnostic));
    }
}

/// `/skills`: the loaded skills, the scope and the location of each (a
/// shadowed skill is findable only through the `Collision` diagnostic unless
/// the listing names the path), then the diagnostics.
async fn skills_listing(state: &Mutex<AgentState>, ui: &Ui) -> String {
    let listing = {
        let state = state.lock().await;
        let registry = state.skills();
        let mut lines: Vec<String> = Vec::new();
        for skill in &registry.skills {
            let invocation = if skill.disable_model_invocation {
                "manual"
            } else {
                "model"
            };
            lines.push(format!(
                "{} · {} · {} · {} · {invocation}\n  {}",
                skill.name,
                skill.scope,
                skill.file_path.display(),
                skill.description,
                skill.base_dir.display()
            ));
        }
        for diagnostic in &registry.diagnostics {
            lines.push(format!(
                "warning: {}: {}",
                diagnostic.path.display(),
                diagnostic.kind
            ));
        }
        if lines.is_empty() {
            lines = vec!["no skills loaded".to_owned()];
        }
        lines.join("\n")
    };
    ui.notice(&listing)
}

/// The expanded input of `/skill:name args`: `Some(Ok(_))` is the expanded
/// text, `Some(Err(_))` a failed read of the skill file, `None` an unknown
/// name. The session lock is dropped before the file read: the read is
/// awaited, and holding the lock across it buys nothing.
async fn expand_input(
    state: &Mutex<AgentState>,
    name: &str,
    args: Option<&str>,
    ui: &Ui,
) -> Option<anyhow::Result<String>> {
    let skill = state.lock().await.skill_by_name(name)?;
    let expanded = expand_skill_command(&skill, name, args).await;
    if expanded.is_ok() {
        let args_len = args.map_or(0, |args| args.chars().count());
        println!("{}", ui.skill_invocation(name, args_len));
    }
    Some(expanded)
}

/// The notice for an unknown skill name: the input passes through unchanged,
/// and the names that do exist are named.
async fn unknown_skill_notice(state: &Mutex<AgentState>, name: &str) -> String {
    let names: Vec<String> = state
        .lock()
        .await
        .skills()
        .skills
        .iter()
        .map(|skill| skill.name.clone())
        .collect();
    if names.is_empty() {
        format!("no skill named '{name}', and no skills are loaded")
    } else {
        format!(
            "no skill named '{name}', loaded skills: {}",
            names.join(", ")
        )
    }
}

/// `/skill:name args` in the `prompt` text expands the same way it does in
/// chat. Unknown names and failed reads pass the text through unchanged.
async fn expand_prompt_text(state: &Mutex<AgentState>, text: String, ui: &Ui) -> String {
    let Some(Slash::Skill { name, args }) = parse_slash_command(text.trim()) else {
        return text;
    };
    match expand_input(state, &name, args.as_deref(), ui).await {
        Some(Ok(expanded)) => expanded,
        Some(Err(err)) => {
            eprintln!("{}", ui.error(&err));
            text
        }
        None => {
            eprintln!("{}", ui.notice(&unknown_skill_notice(state, &name).await));
            text
        }
    }
}

async fn run_turn(
    client: &LlamaCppClient,
    state: &Arc<Mutex<AgentState>>,
    ui: Ui,
    turn: &Turn<'_>,
    term: &mut Terminal,
) -> anyhow::Result<()> {
    let (tx, rx) = mpsc::channel(100);
    // The gate of a turn with a terminal always carries the event channel: a
    // tainted session asks even under yolo, and the question needs somewhere
    // to go. The gate without one is the no-terminal path: yolo runs
    // everything without asking, taint included; ask blocks, and the agent
    // loop fails the turn on the block.
    let gate = match (turn.interactive, turn.approval) {
        (true, ApprovalMode::Yolo) => ApprovalGate::yolo_asking(tx.clone(), turn.session.clone()),
        (true, ApprovalMode::Ask) => ApprovalGate::ask(tx.clone(), turn.session.clone()),
        (false, ApprovalMode::Yolo) => ApprovalGate::yolo(),
        (false, ApprovalMode::Ask) => ApprovalGate::ask_no_terminal(),
    };
    let interrupt = Interrupt::new();
    let watcher = tokio::spawn(watch_ctrl_c(interrupt.clone()));
    let response = tokio::spawn({
        let client = client.clone();
        let state = state.clone();
        let store = turn.store.clone();
        let web = turn.web.clone();
        async move { agent::execute(state, &client, tx, gate, &store, &web).await }
    });
    let mut stdout = io::stdout();
    let turn = render(rx, ui, term, interrupt.clone(), &mut stdout).await;
    watcher.abort();
    let turn = turn?;
    if turn.is_interrupted() {
        // Dropping the future closes the response stream and kills the running
        // command (`kill_on_drop`).
        response.abort();
        let filled = state.lock().await.fill_unanswered_tool_calls(INTERRUPTED);
        debug!("turn interrupted by Ctrl-C, {filled} tool calls answered as interrupted");
        return Ok(());
    }
    match response.await {
        Ok(result) => result.context("Fail to execute agent call")?,
        Err(err) => anyhow::bail!("Join error: {err:?}"),
    }
    if ui.show_summary()
        && let Some(call) = turn.last()
    {
        let ledger = state.lock().await.tokens();
        println!("{}", ui.token_report(&ledger, Some(call)));
    }
    Ok(())
}

/// Hear Ctrl-C for the duration of one turn; when the watcher is dropped,
/// Ctrl-C returns to killing the process. Ctrl-C reaches the whole foreground
/// process group, so a running command dies with the turn.
async fn watch_ctrl_c(interrupt: Interrupt) {
    match signal(SignalKind::interrupt()) {
        Ok(mut ctrl_c) => loop {
            if ctrl_c.recv().await.is_none() {
                return;
            }
            interrupt.trigger();
        },
        Err(err) => debug!("Ctrl-C cannot be watched, a turn cannot be stopped: {err}"),
    }
}
