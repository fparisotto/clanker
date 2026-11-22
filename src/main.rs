use anyhow::Context;
use clanker::agent::{self, AgentState, CompactionReport, Output, build_system_prompt};
use clanker::compaction::CompactionSettings;
use clanker::llamacpp_client::{ChatMessage, LlamaCppClient, Model, RequestOptions, StreamOptions};
use clap::{Parser, Subcommand};
use futures_util::StreamExt;
use reqwest::Url;
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::Mutex;
use tokio::sync::mpsc::Receiver;
use tracing::debug;
use tracing::level_filters::LevelFilter;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

const TOOL_RESULT_PREVIEW_LINES: usize = 5;

#[derive(Debug, Parser)]
#[command(version, about)]
struct Args {
    #[arg(long, default_value = "http://localhost:8100")]
    provider_url: Url,

    #[command(flatten)]
    options: Options,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    Models,
    Props,
    Prompt { text: String },
    Chat,
    Test,
}

#[derive(Debug, clap::Args, Clone)]
struct Options {
    #[arg(long)]
    model: Option<String>,

    #[arg(long, default_value = "false")]
    show_reasoning: bool,

    #[arg(long, default_value = "false")]
    show_summary: bool,

    #[arg(long)]
    context_window: Option<usize>,

    #[arg(long)]
    reserve_tokens: Option<usize>,

    #[arg(long)]
    keep_recent_tokens: Option<usize>,

    #[arg(long, default_value = "false")]
    no_auto_compact: bool,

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
    let client = LlamaCppClient::new(args.provider_url.clone())?;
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
        Commands::Test => test_stream(args).await?,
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
    )
    .await?;

    let stdin = std::io::stdin();
    if !stdin.is_terminal() {
        anyhow::bail!("Chat only supports terminal");
    }
    let stdin = tokio::io::stdin();
    let mut reader = BufReader::new(stdin);

    loop {
        let usage = {
            let state = state.lock().await;
            context_usage(state.context_tokens(), state.context_window())
        };
        print!("{usage} > ");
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
                Ok(Some(report)) => print_compaction(&report),
                Ok(None) => println!("Nothing to compact"),
                Err(err) => eprintln!("Error: {err:#}"),
            }
            continue;
        }

        state
            .lock()
            .await
            .push_message(ChatMessage::user_message(input));

        if let Err(err) = run_turn(&client, &state, &options).await {
            eprintln!("\nError: {err:#}");
        }
        println!();
    }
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
    )
    .await?;
    state
        .lock()
        .await
        .push_message(ChatMessage::user_message(text));
    run_turn(&client, &state, &options).await
}

async fn run_turn(
    client: &LlamaCppClient,
    state: &Arc<Mutex<AgentState>>,
    options: &Options,
) -> anyhow::Result<()> {
    let (tx, rx) = tokio::sync::mpsc::channel(100);
    let response = tokio::spawn({
        let client = client.clone();
        let state = state.clone();
        async move { agent::execute(state, &client, tx).await }
    });
    print_output(rx, options).await?;
    match response.await {
        Ok(result) => result.context("Fail to execute agent call"),
        Err(err) => anyhow::bail!("Join error: {err:?}"),
    }
}

async fn print_output(mut rx: Receiver<Output>, options: &Options) -> anyhow::Result<()> {
    let mut is_reasoning = false;
    while let Some(output) = rx.recv().await {
        if is_reasoning && !matches!(output, Output::ReasoningToken(_)) {
            println!("\n</REASONING>\n");
            is_reasoning = false;
        }
        match output {
            Output::MessageToken(chunk) => {
                print!("{chunk}");
            }
            Output::ReasoningToken(chunk) => {
                if !options.show_reasoning {
                    continue;
                }
                if !is_reasoning {
                    println!("\n<REASONING>\n");
                    is_reasoning = true;
                }
                print!("{chunk}");
            }
            Output::ToolCall { name, args } => {
                println!("\n<TOOL name=\"{name}\">{args}</TOOL>");
            }
            Output::ToolResult {
                name,
                success,
                output,
            } => {
                let lines: Vec<&str> = output.lines().collect();
                let status = if success { "ok" } else { "error" };
                println!(
                    "<RESULT name=\"{name}\" status=\"{status}\" lines=\"{}\">",
                    lines.len()
                );
                for line in lines.iter().take(TOOL_RESULT_PREVIEW_LINES) {
                    println!("{line}");
                }
                if lines.len() > TOOL_RESULT_PREVIEW_LINES {
                    println!("...");
                }
                println!("</RESULT>\n");
            }
            Output::Compaction(report) => print_compaction(&report),
            Output::Summary { usage, timings } => {
                if options.show_summary {
                    println!(
                        "\n<USAGE>\n{}\n</USAGE>",
                        serde_json::to_string_pretty(&usage)?
                    );
                    println!(
                        "\n<TIMING>\n{}\n</TIMING>",
                        serde_json::to_string_pretty(&timings)?
                    );
                }
            }
        }
        io::stdout().flush()?;
    }
    if is_reasoning {
        println!("\n</REASONING>\n");
    }
    io::stdout().flush()?;
    Ok(())
}

/// Formats context usage as `[12.3k/65.5k 19%]`.
fn context_usage(tokens: usize, window: usize) -> String {
    let percent = (tokens * 100).checked_div(window).unwrap_or(0);
    format!(
        "[{:.1}k/{:.1}k {percent}%]",
        tokens as f64 / 1000.0,
        window as f64 / 1000.0
    )
}

fn print_compaction(report: &CompactionReport) {
    println!(
        "\n<COMPACTION messages=\"{}\" tokens_before=\"{}\" tokens_after=\"{}\"/>\n",
        report.summarized_messages, report.tokens_before, report.tokens_after
    );
}

async fn new_state(
    model: Model,
    request: RequestOptions,
    compaction: CompactionSettings,
) -> anyhow::Result<Arc<Mutex<AgentState>>> {
    let root_dir = tokio::fs::canonicalize(Path::new(".")).await?;
    let context_files = if tokio::fs::try_exists("AGENTS.md").await? {
        vec![tokio::fs::canonicalize("AGENTS.md").await?]
    } else {
        vec![]
    };
    let system_prompt = build_system_prompt(&root_dir, &context_files).await?;
    debug!("SYSTEM_PROMPT:\n{system_prompt}");
    let state = AgentState::new(model, root_dir, system_prompt, request, compaction);
    Ok(Arc::new(Mutex::new(state)))
}

async fn test_stream(args: Args) -> anyhow::Result<()> {
    let client = LlamaCppClient::new(args.provider_url.clone())?;

    let models = client.models().await?;
    let model = models.data.first().expect("model").id.clone();

    let request = clanker::llamacpp_client::ChatRequest {
        model,
        messages: vec![
            clanker::llamacpp_client::ChatMessage {
                role: clanker::llamacpp_client::ChatRole::System,
                content: "You are a helpful assistent".to_owned(),
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
                extra: Default::default(),
            },
            clanker::llamacpp_client::ChatMessage {
                role: clanker::llamacpp_client::ChatRole::User,
                content: "Hello, list all the files in the current path".to_owned(),
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
                extra: Default::default(),
            },
        ],
        options: RequestOptions {
            temperature: Some(0.3),
            seed: Some(42),
            ..Default::default()
        },
        response_format: None,
        stream: Some(true),
        stream_options: Some(StreamOptions {
            include_usage: true,
        }),
        tools: vec![clanker::llamacpp_client::ChatCompletionTool::Function {
            function: clanker::llamacpp_client::FunctionTool {
                name: "list_dir".to_owned(),
                description: "List all files of a directory".to_owned(),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": {
                          "type": "string",
                          "description": "The relative directy path from the repository root."
                        },
                    }
                })),
                strict: None,
            },
        }],
        parallel_tool_calls: Some(true),
        cache_prompt: Some(true),
        timings_per_token: Some(true),
    };

    let mut stream = client.chat_streaming(request).await?;

    while let Some(result) = stream.next().await {
        match result {
            Ok(event) => {
                if let (Some(usage), Some(timings)) = (event.usage, event.timings) {
                    println!(
                        "Usage:\n{}\nTimmings:\n{}",
                        serde_json::to_string_pretty(&usage)?,
                        serde_json::to_string_pretty(&timings)?
                    );
                }
            }
            Err(err) => eprintln!("ERROR: {err}"),
        }
    }

    println!("done");
    Ok(())
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_context_usage() {
        assert_eq!(context_usage(12_345, 65_536), "[12.3k/65.5k 18%]");
        assert_eq!(context_usage(0, 65_536), "[0.0k/65.5k 0%]");
        assert_eq!(context_usage(10, 0), "[0.0k/0.0k 0%]");
    }
}
