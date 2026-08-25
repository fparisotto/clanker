use clanker::llm_client::LLMClient;
use clanker::tools::{all_supported_tools, handle_tool_call};
use clanker::{ChatMessage, ChatOptions, ChatRequest, ChatRole, KeepAlive, ModelTag};
use clap::{Parser, Subcommand};
use reqwest::Url;
use tracing_subscriber::FmtSubscriber;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let subscriber = FmtSubscriber::builder().finish();
    tracing::subscriber::set_global_default(subscriber).expect("setting default subscriber failed");

    let args = Args::parse();

    let client = LLMClient::new(args.provider_url.clone(), args.debug)?;

    match args.command {
        Commands::ListModels => list_models(client).await?,
        Commands::Prompt { text } => prompt(client, args.model, text.to_owned()).await?,
        Commands::Repl => unimplemented!(),
        Commands::Stream { text } => prompt_stream(client, args.model, text.to_owned()).await?,
    }

    Ok(())
}

async fn prompt(client: LLMClient, model: ModelTag, text: String) -> anyhow::Result<()> {
    let model_details = client.show(&model).await?;
    let context_length = model_details
        .context_length()
        .expect("context length found");
    let user_message = ChatMessage {
        role: ChatRole::User,
        content: text,
        images: vec![],
        tool_calls: vec![],
    };
    let mut messages = vec![user_message.clone()];
    let request = ChatRequest {
        model: model.clone(),
        messages: messages.clone(),
        options: ChatOptions {
            seed: Some(42),
            temperature: Some(0.0),
            num_ctx: Some(context_length),
            ..Default::default()
        },
        format: None,
        tools: all_supported_tools(),
        stream: false,
        keep_alive: KeepAlive::Seconds(30),
        think: false,
    };

    let mut response = client.chat(request).await?;

    loop {
        let current_message = response.message.clone();
        if current_message.tool_calls.is_empty() {
            println!("Assistent:\n{}", current_message.content);
            break;
        } else {
            messages.push(current_message);
            for tool_call in &response.message.tool_calls {
                let response = handle_tool_call(tool_call).await?;
                messages.push(response);
            }
            let request = ChatRequest {
                model: model.clone(),
                messages: messages.clone(),
                options: ChatOptions {
                    seed: Some(42),
                    temperature: Some(0.2),
                    num_ctx: Some(context_length),
                    ..Default::default()
                },
                format: None,
                tools: all_supported_tools(),
                stream: false,
                keep_alive: KeepAlive::Seconds(0),
                think: false,
            };
            response = client.chat(request).await?;
        }
    }

    Ok(())
}

async fn prompt_stream(client: LLMClient, model: ModelTag, text: String) -> anyhow::Result<()> {
    let model_details = client.show(&model).await?;
    let context_length = model_details
        .context_length()
        .expect("context length found");
    let user_message = ChatMessage {
        role: ChatRole::User,
        content: text,
        images: vec![],
        tool_calls: vec![],
    };
    let messages = vec![user_message.clone()];
    let request = ChatRequest {
        model: model.clone(),
        messages: messages.clone(),
        options: ChatOptions {
            seed: Some(42),
            temperature: Some(0.0),
            num_ctx: Some(context_length),
            ..Default::default()
        },
        format: None,
        tools: all_supported_tools(),
        stream: true,
        keep_alive: KeepAlive::Seconds(30),
        think: false,
    };

    client.chat_streaming(request).await?;

    Ok(())
}

async fn list_models(client: LLMClient) -> anyhow::Result<()> {
    let models = client.list_models().await?;
    for model in &models {
        println!("{:?}", model);
    }
    Ok(())
}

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
    Prompt { text: String },
    Stream { text: String },
    Repl,
}
