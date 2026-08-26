use clanker::llm_client::LLMClient;
use clanker::tools::{all_supported_tools, handle_tool_call};
use clanker::{ChatMessage, ChatOptions, ChatRequest, ChatRole, KeepAlive, ModelTag};
use clap::{Parser, Subcommand};
use futures_util::StreamExt;
use reqwest::Url;
use std::io::Write;
use tracing_subscriber::FmtSubscriber;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let subscriber = FmtSubscriber::builder().finish();
    tracing::subscriber::set_global_default(subscriber).expect("setting default subscriber failed");

    let args = Args::parse();

    // let client = LLMClient::new(args.provider_url.clone(), args.debug)?;
    let client = LLMClient::new(args.provider_url.clone(), false)?;

    match args.command {
        Commands::ListModels => list_models(client).await?,
        Commands::Prompt { text } => prompt(client, args.model, text.to_owned()).await?,
        Commands::Repl => unimplemented!(),
        Commands::Stream { text } => {
            prompt_stream(client, args.model, text.to_owned(), args.debug).await?
        }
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
                keep_alive: KeepAlive::Seconds(600),
                think: false,
            };
            response = client.chat(request).await?;
        }
    }

    Ok(())
}

async fn prompt_stream(
    client: LLMClient,
    model: ModelTag,
    text: String,
    debug: bool,
) -> anyhow::Result<()> {
    let model_details = client.show(&model).await?;
    let context_length = model_details
        .context_length()
        .expect("context length found");
    let user_prompt = ChatMessage {
        role: ChatRole::User,
        content: text,
        images: vec![],
        tool_calls: vec![],
    };

    let mut messages: Vec<ChatMessage> = vec![user_prompt];

    loop {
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
            keep_alive: KeepAlive::Seconds(600),
            think: false,
        };

        if debug {
            eprintln!("---");
            eprintln!("REQUEST MESSAGES: {}", request.messages.len());
            for m in &request.messages {
                eprintln!("MESSAGES: {:?}", m);
            }
        }

        let mut stream = client.chat_streaming(request.clone()).await?;

        let mut inflight: ChatMessage = ChatMessage {
            role: ChatRole::Assistant,
            content: String::new(),
            images: vec![],
            tool_calls: vec![],
        };

        while let Some(chunk_result) = stream.next().await {
            match chunk_result {
                Ok(response) if response.done => {
                    if debug {
                        eprintln!("DONE: {:?}", response);
                    }
                    println!();
                    messages.push(inflight.clone());
                    std::io::stdout().flush()?;
                }
                Ok(response) => {
                    if debug {
                        eprintln!("CHUNK: {:?}", response);
                    }
                    {
                        print!("{}", response.message.content);
                        std::io::stdout().flush()?;
                    }
                    inflight.content.push_str(&response.message.content);
                    for tool_call in &response.message.tool_calls {
                        if debug {
                            eprintln!("TOOL_CALL REQUEST: {:?}", tool_call);
                        }
                        inflight.tool_calls.push(tool_call.clone());
                    }
                }
                Err(err) => {
                    anyhow::bail!("Error while streaming: {}", err);
                }
            }
        }

        if inflight.tool_calls.is_empty() {
            if debug {
                eprintln!("FINISHED: {:?}", inflight);
            }
            return Ok(());
        } else {
            for tool_call in &inflight.tool_calls {
                let response = handle_tool_call(tool_call).await?;
                if debug {
                    eprintln!("TOOL_CALL HANDLE: {:?} -> {:?}", tool_call, response);
                }
                messages.push(response);
            }
            if debug {
                eprintln!("---");
            }
        }
    }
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
