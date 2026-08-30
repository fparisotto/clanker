use anyhow::Context;
use clanker::agent::{self, AgentState};
use clanker::ollama_client::{ChatMessage, ModelTag, OllamaClient};
use clap::{Parser, Subcommand};
use reqwest::Url;
use std::io::{self, IsTerminal, Write};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::Mutex;
use tracing::level_filters::LevelFilter;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

#[derive(Debug, Parser)]
#[command(version, about)]
struct Args {
    #[arg(long)]
    debug: bool,

    #[arg(long, default_value = "http://localhost:11434")]
    provider_url: Url,

    #[arg(long, default_value = "gemma4:12b")]
    model: ModelTag,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    ListModels,
    ShowModel,
    Prompt { text: String },
    Chat,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::registry()
        .with(tracing_subscriber::fmt::layer())
        .with(
            EnvFilter::builder()
                .with_default_directive(LevelFilter::INFO.into())
                .from_env_lossy(),
        )
        .init();

    let args = Args::parse();
    let client = OllamaClient::new(args.provider_url.clone())?;
    match args.command {
        Commands::ListModels => list_models(client).await?,
        Commands::ShowModel => show_model(client, args.model).await?,
        Commands::Prompt { text } => prompt(client, args.model, text).await?,
        Commands::Chat => chat(client, args.model).await?,
    }
    Ok(())
}

async fn chat(client: OllamaClient, model: ModelTag) -> anyhow::Result<()> {
    let details = client.show(&model).await?;
    let state = {
        let state = AgentState::new(model.clone(), details)?;
        Arc::new(Mutex::new(state))
    };
    let stdin = std::io::stdin();
    if !stdin.is_terminal() {
        // FIXME: make it dynamic
        anyhow::bail!("Chat only supports terminal");
    }
    let stdin = tokio::io::stdin();
    let mut reader = BufReader::new(stdin);

    loop {
        print!("> ");
        io::stdout().flush()?;

        let mut input = String::new();
        reader.read_line(&mut input).await?;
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
        while let Some(chunk) = rx.recv().await {
            match chunk {
                Ok(chunk) => {
                    print!("{}", chunk);
                    std::io::stdout().flush()?;
                }
                Err(err) => {
                    anyhow::bail!("Chunk error: {:?}", err)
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

async fn show_model(client: OllamaClient, model: ModelTag) -> anyhow::Result<()> {
    let model_details = client.show(&model).await?;
    println!("{}", serde_json::to_string_pretty(&model_details)?);
    Ok(())
}

async fn prompt(client: OllamaClient, model: ModelTag, text: String) -> anyhow::Result<()> {
    let details = client.show(&model).await?;
    let state = {
        let state = AgentState::new(model.clone(), details)?;
        Arc::new(Mutex::new(state))
    };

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
    while let Some(chunk) = rx.recv().await {
        match chunk {
            Ok(chunk) => {
                print!("{}", chunk);
                std::io::stdout().flush()?;
            }
            Err(err) => {
                anyhow::bail!("Chunk error: {:?}", err)
            }
        }
    }
    match response.await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => anyhow::bail!("Error on execute: {err:?}"),
        Err(err) => anyhow::bail!("Join error: {err:?}"),
    }
}

async fn list_models(client: OllamaClient) -> anyhow::Result<()> {
    let models = client.list_models().await?;
    for model in &models {
        println!("{:?}", model);
    }
    Ok(())
}
