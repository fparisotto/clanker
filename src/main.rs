//! A self-bootstrapping coding harness with local AI only, inspired by Pi.
//!
//! Drives a local OpenAI-compatible inference server, advertises file and
//! bash tools to the model, and renders the session in the terminal. See
//! README.md for the full documentation.

use anyhow::Context;
use chrono::Local;
use clanker::agent::{self, AgentState, Interrupt};
use clanker::cli::{Options, Slash, compaction_settings, parse_slash_command, pick_model};
use clanker::llamacpp_client::{ChatMessage, DEFAULT_READ_TIMEOUT_SECS, LlamaCppClient, Model};
use clanker::tools::{ApprovalGate, ApprovalMode, INTERRUPTED, NO_BASH, bash_program};
use clanker::ui::{Terminal, Ui, render};
use clap::{Parser, Subcommand};
use reqwest::Url;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::Mutex;
use tokio::sync::mpsc;
use tracing::debug;
use tracing::level_filters::LevelFilter;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

#[derive(Debug, Parser)]
#[command(version, about)]
struct Args {
    /// Base URL of the OpenAI-compatible inference server.
    #[arg(long, default_value = "http://localhost:8100")]
    provider_url: Url,

    /// Bearer token for providers that require one.
    #[arg(long, env = "CLANKER_API_KEY", hide_env_values = true)]
    api_key: Option<String>,

    /// Read timeout of a provider request, in seconds. Applies between
    /// response chunks; the compaction call gets at least 1200 s.
    #[arg(long, value_name = "SECONDS", default_value_t = DEFAULT_READ_TIMEOUT_SECS)]
    read_timeout: u64,

    #[command(flatten)]
    options: Options,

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
    let mut client = LlamaCppClient::new(args.provider_url.clone())?
        .with_read_timeout(Duration::from_secs(args.read_timeout))?;
    if let Some(api_key) = &args.api_key {
        client = client.with_api_key(api_key)?;
    }
    match args.command {
        Commands::Models => models(client).await?,
        Commands::Props => props(client).await?,
        Commands::Prompt { text } => {
            // One turn, and the renderer is the only reader of the terminal while
            // the turn runs: a session with no terminal cannot answer an approval
            // question. A read-only session offers no bash command, so it has
            // nothing to answer. Say it before the provider is contacted.
            if !args.options.yolo && !args.options.read_only && !io::stdin().is_terminal() {
                anyhow::bail!(
                    "'prompt' has no terminal to ask in, and ask-mode approval needs one. Run \
                     'clanker chat', pass --read-only, or pass --yolo to run commands without \
                     asking."
                );
            }
            let model = load_model(&client, args.options.model.clone()).await?;
            prompt(client, args.options.clone(), model, text).await?
        }
        Commands::Chat => {
            let model = load_model(&client, args.options.model.clone()).await?;
            chat(client, args.options.clone(), model).await?
        }
    }
    Ok(())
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

async fn chat(client: LlamaCppClient, options: Options, model: Model) -> anyhow::Result<()> {
    let approval = ApprovalMode::from_yolo(options.yolo);
    let state = AgentState::boot(
        model,
        options.request.clone(),
        compaction_settings(&client, &options).await?,
        options.read_only,
        options.tool_strict,
        approval,
    )
    .await?;

    let ui = Ui::new(
        options.show_reasoning,
        options.show_summary,
        options.read_only,
    )
    .with_approval(approval);
    let stdin = std::io::stdin();
    if !stdin.is_terminal() {
        anyhow::bail!("Chat only supports terminal");
    }
    // The bash program of the whole session, named once, before the first
    // approval question. The tool resolves it the same way, once per process.
    println!("{}", ui.notice(&bash_line()?));

    // The terminal input, shared with the renderer: the chat loop reads it while
    // no turn runs, the renderer reads it while the agent waits for an answer.
    let mut term = Terminal::new();
    let session = Arc::new(AtomicBool::new(false));

    loop {
        let prompt = {
            let state = state.lock().await;
            ui.prompt(state.context_tokens(), state.context_window())
        };
        print!("{prompt}");
        io::stdout().flush()?;

        let Some(input) = term.read_line().await? else {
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
                match dump_state(&state).await {
                    Ok(path) => println!(
                        "{}",
                        ui.notice(&format!("State dumped to {}", path.display()))
                    ),
                    Err(err) => eprintln!("{}", ui.error(&err)),
                }
                continue;
            }
            None => {}
        }

        state
            .lock()
            .await
            .push_message(ChatMessage::user_message(input));

        if let Err(err) = run_turn(&client, &state, ui, approval, &session, &mut term).await {
            eprintln!("{}", ui.error(&err));
        }
        println!();
    }
}

async fn dump_state(state: &Mutex<AgentState>) -> anyhow::Result<PathBuf> {
    let json = {
        let guard = state.lock().await;
        serde_json::to_string_pretty(&*guard)?
    };
    let path = PathBuf::from(format!(
        "clanker-state-{timestamp}.json",
        timestamp = Local::now().format("%Y%m%d%H%M%S")
    ));
    tokio::fs::write(&path, json).await?;
    Ok(path)
}

async fn prompt(
    client: LlamaCppClient,
    options: Options,
    model: Model,
    text: String,
) -> anyhow::Result<()> {
    let approval = ApprovalMode::from_yolo(options.yolo);
    let state = AgentState::boot(
        model,
        options.request.clone(),
        compaction_settings(&client, &options).await?,
        options.read_only,
        options.tool_strict,
        approval,
    )
    .await?;
    let ui = Ui::new(
        options.show_reasoning,
        options.show_summary,
        options.read_only,
    )
    .with_approval(approval);
    println!("{}", ui.notice(&bash_line()?));
    state
        .lock()
        .await
        .push_message(ChatMessage::user_message(text));
    let session = Arc::new(AtomicBool::new(false));
    let mut term = Terminal::new();
    run_turn(&client, &state, ui, approval, &session, &mut term).await
}

/// The startup line naming the program that will run the commands, and the
/// failure when the host has none: the tool is `bash`, so a session with no
/// bash cannot run a command. `NO_BASH` is the same reason the tool gives.
fn bash_line() -> anyhow::Result<String> {
    let bash = bash_program().context(NO_BASH)?;
    Ok(format!("bash · {}", bash.display()))
}

async fn run_turn(
    client: &LlamaCppClient,
    state: &Arc<Mutex<AgentState>>,
    ui: Ui,
    approval: ApprovalMode,
    session: &Arc<AtomicBool>,
    term: &mut Terminal,
) -> anyhow::Result<()> {
    let (tx, rx) = mpsc::channel(100);
    let gate = match approval {
        ApprovalMode::Yolo => ApprovalGate::yolo(),
        ApprovalMode::Ask => ApprovalGate::ask(tx.clone(), session.clone()),
    };
    let interrupt = Interrupt::new();
    let watcher = tokio::spawn(watch_ctrl_c(interrupt.clone()));
    let response = tokio::spawn({
        let client = client.clone();
        let state = state.clone();
        async move { agent::execute(state, &client, tx, gate).await }
    });
    let turn = render(rx, ui, term, interrupt.clone()).await;
    watcher.abort();
    let turn = turn?;
    if turn.is_interrupted() {
        // Dropping the future closes the response stream and kills the running
        // command (`kill_on_drop`).
        response.abort();
        // A cut turn leaves tool calls without an answer in the history, which
        // the chat template of the next request would reject.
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
