use anyhow::Context;
use clanker::agent::{self, AgentState, Output, build_system_prompt};
use clanker::llamacpp_client::{ChatMessage, LlamaCppClient, Model, StreamOptions};
use clap::{Parser, Subcommand};
use futures_util::StreamExt;
use reqwest::Url;
use std::io::{self, IsTerminal, Write};
use std::path::Path;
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

async fn chat(client: LlamaCppClient, options: Options, model: Model) -> anyhow::Result<()> {
    let state = new_state(model).await?;

    let stdin = std::io::stdin();
    if !stdin.is_terminal() {
        anyhow::bail!("Chat only supports terminal");
    }
    let stdin = tokio::io::stdin();
    let mut reader = BufReader::new(stdin);

    loop {
        print!("> ");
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

        state
            .lock()
            .await
            .push_message(ChatMessage::user_message(input));

        let (tx, mut rx) = tokio::sync::mpsc::channel(100);

        let response = tokio::spawn({
            let client = client.clone();
            let state = state.clone();
            async move {
                agent::execute(state, &client, tx)
                    .await
                    .context("Fail to execute agent call")
            }
        });
        let mut is_reasoning = false;
        while let Some(chunk) = rx.recv().await {
            match chunk {
                Output::MessageToken(chunk) => {
                    if is_reasoning {
                        println!("\n</REASONING>\n");
                        is_reasoning = false;
                    }
                    print!("{chunk}");
                    std::io::stdout().flush()?;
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
                    std::io::stdout().flush()?;
                }
                Output::ToolCall { name, args } => {
                    println!("\n<TOOL name=\"{name}\">{args}</TOOL>\n");
                    std::io::stdout().flush()?;
                }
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
        }
        match response.await {
            Ok(Ok(())) => println!(),
            Ok(Err(err)) => anyhow::bail!("Error on execute: {err:?}"),
            Err(err) => anyhow::bail!("Join error: {err:?}"),
        }
    }
}

async fn prompt(
    client: LlamaCppClient,
    options: Options,
    model: Model,
    text: String,
) -> anyhow::Result<()> {
    let state = new_state(model).await?;
    state
        .lock()
        .await
        .push_message(ChatMessage::user_message(text));

    let (tx, mut rx) = tokio::sync::mpsc::channel(100);

    let response = tokio::spawn({
        let client = client.clone();
        let state = state.clone();
        async move {
            agent::execute(state, &client, tx)
                .await
                .context("Fail to execute agent call")
        }
    });
    let mut is_reasoning = false;
    while let Some(chunk) = rx.recv().await {
        match chunk {
            Output::MessageToken(chunk) => {
                if options.show_reasoning && is_reasoning {
                    println!("\n</REASONING>\n");
                    is_reasoning = false;
                }
                print!("{chunk}");
                std::io::stdout().flush()?;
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
                std::io::stdout().flush()?;
            }
            Output::ToolCall { name, args } => {
                print!("\n--- TOOL '{name}' with '{args}'\n");
                std::io::stdout().flush()?;
            }
            Output::Summary { usage, timings } => {
                if options.show_summary {
                    println!(
                        "Usage:\n{}\nTimmings:\n{}",
                        serde_json::to_string_pretty(&usage)?,
                        serde_json::to_string_pretty(&timings)?
                    );
                }
            }
        }
    }
    match response.await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => anyhow::bail!("Error on execute: {err:?}"),
        Err(err) => anyhow::bail!("Join error: {err:?}"),
    }
}

async fn new_state(model: Model) -> anyhow::Result<Arc<Mutex<AgentState>>> {
    let root_dir = tokio::fs::canonicalize(Path::new(".")).await?;
    let context_files = if tokio::fs::try_exists("AGENTS.md").await? {
        vec![tokio::fs::canonicalize("AGENTS.md").await?]
    } else {
        vec![]
    };
    let system_prompt = build_system_prompt(&root_dir, &context_files).await?;
    debug!("SYSTEM_PROMPT:\n{system_prompt}");
    let state = AgentState::new(model, root_dir, system_prompt);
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
                extra: Default::default(),
            },
            clanker::llamacpp_client::ChatMessage {
                role: clanker::llamacpp_client::ChatRole::User,
                content: "Hello, list all the files in the current path".to_owned(),
                tool_call_id: None,
                tool_calls: None,
                extra: Default::default(),
            },
        ],
        reasoning_effort: None,
        response_format: None,
        stream: Some(true),
        stream_options: Some(StreamOptions {
            include_usage: true,
        }),
        temperature: Some(0.3),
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
        seed: Some(42),
        cache_prompt: Some(true),
        max_tokens: None,
        timings_per_token: Some(true),
    };

    let mut stream = client.chat_streaming(request).await?;

    while let Some(result) = stream.next().await {
        match result {
            Ok(event) => {
                // if event
                //     .choices
                //     .iter()
                //     .any(|e| e.delta.iter().any(|ee| !ee.tool_calls.is_empty()))
                // {
                //     println!("{}", serde_json::to_string_pretty(&event)?);
                // }
                //
                // println!("{}", serde_json::to_string_pretty(&event)?);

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
