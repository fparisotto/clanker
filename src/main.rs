//! A self-bootstrapping coding harness with local AI only, inspired by Pi.
//!
//! Drives a local OpenAI-compatible inference server, advertises file and
//! shell tools to the model, and renders the session in the terminal. See
//! README.md for the full documentation.

use anyhow::Context;
use chrono::Local;
use clanker::agent::{self, AgentState, build_system_prompt};
use clanker::compaction::CompactionSettings;
use clanker::llamacpp_client::{ChatMessage, LlamaCppClient, Model, RequestOptions};
use clanker::tools::ToolPolicy;
use clanker::ui::{Ui, render};
use clap::{Parser, Subcommand};
use reqwest::Url;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::Mutex;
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

#[derive(Debug, clap::Args, Clone)]
struct Options {
    /// Model id, defaults to the first model of the provider.
    #[arg(long)]
    model: Option<String>,

    /// Stream the reasoning block of models that produce one.
    #[arg(long, default_value = "false")]
    show_reasoning: bool,

    /// Print per-call token lines and a session token report.
    #[arg(long, default_value = "false")]
    show_summary: bool,

    /// Context window in tokens, read from /props when unset.
    #[arg(long)]
    context_window: Option<usize>,

    /// Tokens kept free of the context window for the answer.
    #[arg(long)]
    reserve_tokens: Option<usize>,

    /// Newest tokens kept verbatim when compacting.
    #[arg(long)]
    keep_recent_tokens: Option<usize>,

    /// Never compact automatically; use /compact by hand.
    #[arg(long, default_value = "false")]
    no_auto_compact: bool,

    /// Read-only session: only read_file, list_dir and grep are permitted.
    #[arg(long, default_value = "false", env = "CLANKER_READ_ONLY")]
    read_only: bool,

    #[command(flatten)]
    request: RequestOptions,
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
    let mut client = LlamaCppClient::new(args.provider_url.clone())?;
    if let Some(api_key) = &args.api_key {
        client = client.with_api_key(api_key)?;
    }
    match args.command {
        Commands::Models => models(client).await?,
        Commands::Props => props(client).await?,
        Commands::Prompt { text } => {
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
    let result = match model {
        Some(target) => models.data.iter().find(|e| e.id == target),
        None => models.data.first(),
    };
    let model = result.map(|e| e.to_owned()).context("Model not found")?;
    Ok(model)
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

async fn compaction_settings(
    client: &LlamaCppClient,
    options: &Options,
) -> anyhow::Result<CompactionSettings> {
    let context_window = match options.context_window {
        Some(tokens) => tokens,
        None => {
            let props = client
                .props()
                .await
                .context("Fail to read the context window from /props, use --context-window")?;
            usize::try_from(props.default_generation_settings.n_ctx)?
        }
    };
    let mut settings = CompactionSettings::for_context_window(context_window);
    settings.auto = !options.no_auto_compact;
    if let Some(tokens) = options.reserve_tokens {
        settings.reserve_tokens = tokens;
    }
    if let Some(tokens) = options.keep_recent_tokens {
        settings.keep_recent_tokens = tokens;
    }
    debug!("Compaction settings: {settings:?}");
    Ok(settings)
}

async fn chat(client: LlamaCppClient, options: Options, model: Model) -> anyhow::Result<()> {
    let state = new_state(
        model,
        options.request.clone(),
        compaction_settings(&client, &options).await?,
        options.read_only,
    )
    .await?;

    let ui = Ui::new(
        options.show_reasoning,
        options.show_summary,
        options.read_only,
    );
    let stdin = std::io::stdin();
    if !stdin.is_terminal() {
        anyhow::bail!("Chat only supports terminal");
    }
    let stdin = tokio::io::stdin();
    let mut reader = BufReader::new(stdin);

    loop {
        let prompt = {
            let state = state.lock().await;
            ui.prompt(state.context_tokens(), state.context_window())
        };
        print!("{prompt}");
        io::stdout().flush()?;

        let mut input = String::new();
        let n = reader.read_line(&mut input).await?;
        if n < 1 {
            println!("exit");
            return Ok(());
        }
        let input = input.trim();

        if input.is_empty() {
            continue;
        }

        let compact_focus = match input.strip_prefix("/compact") {
            Some(rest) if rest.is_empty() || rest.starts_with(char::is_whitespace) => {
                Some(rest.trim())
            }
            _ => None,
        };
        if let Some(focus) = compact_focus {
            match agent::compact(&state, &client, (!focus.is_empty()).then_some(focus)).await {
                Ok(Some(report)) => println!("{}", ui.compaction(&report)),
                Ok(None) => println!("{}", ui.notice("Nothing to compact")),
                Err(err) => eprintln!("{}", ui.error(&err)),
            }
            continue;
        }

        if input == "/dump" {
            match dump_state(&state).await {
                Ok(path) => println!(
                    "{}",
                    ui.notice(&format!("State dumped to {}", path.display()))
                ),
                Err(err) => eprintln!("{}", ui.error(&err)),
            }
            continue;
        }

        state
            .lock()
            .await
            .push_message(ChatMessage::user_message(input));

        if let Err(err) = run_turn(&client, &state, ui).await {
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
    let state = new_state(
        model,
        options.request.clone(),
        compaction_settings(&client, &options).await?,
        options.read_only,
    )
    .await?;
    state
        .lock()
        .await
        .push_message(ChatMessage::user_message(text));
    run_turn(
        &client,
        &state,
        Ui::new(
            options.show_reasoning,
            options.show_summary,
            options.read_only,
        ),
    )
    .await
}

async fn run_turn(
    client: &LlamaCppClient,
    state: &Arc<Mutex<AgentState>>,
    ui: Ui,
) -> anyhow::Result<()> {
    let (tx, rx) = tokio::sync::mpsc::channel(100);
    let response = tokio::spawn({
        let client = client.clone();
        let state = state.clone();
        async move { agent::execute(state, &client, tx).await }
    });
    let last = render(rx, ui).await?;
    match response.await {
        Ok(result) => result.context("Fail to execute agent call")?,
        Err(err) => anyhow::bail!("Join error: {err:?}"),
    }
    // The ledger is complete here: the channel closed when execute returned.
    if ui.show_summary()
        && let Some(call) = last
    {
        let ledger = state.lock().await.tokens();
        println!("{}", ui.token_report(&ledger, Some(&call)));
    }
    Ok(())
}

async fn new_state(
    model: Model,
    request: RequestOptions,
    compaction: CompactionSettings,
    read_only: bool,
) -> anyhow::Result<Arc<Mutex<AgentState>>> {
    let policy = if read_only {
        ToolPolicy::ReadOnly
    } else {
        ToolPolicy::ReadWrite
    };
    let root_dir = tokio::fs::canonicalize(Path::new(".")).await?;
    let context_files = if tokio::fs::try_exists("AGENTS.md").await? {
        vec![tokio::fs::canonicalize("AGENTS.md").await?]
    } else {
        vec![]
    };
    let system_prompt = build_system_prompt(&root_dir, &context_files, policy).await?;
    debug!("SYSTEM_PROMPT:\n{system_prompt}");
    let state = AgentState::new(model, root_dir, policy, system_prompt, request, compaction);
    Ok(Arc::new(Mutex::new(state)))
}
