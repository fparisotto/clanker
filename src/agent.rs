use std::sync::Arc;

use crate::ollama_client::{
    ChatMessage, ChatOptions, ChatRequest, ChatRole, KeepAlive, ModelDetail, ModelTag,
    OllamaClient, ToolCall,
};
use crate::tools::{all_supported_tools, handle_tool_call};

use anyhow::Context;
use tokio::sync::Mutex;
use tokio::sync::mpsc::Sender;
use tokio_stream::StreamExt;
use tracing::debug;

pub struct AgentState {
    pub model: ModelTag,
    pub model_details: ModelDetail,
    pub options: ChatOptions,
    pub history: Vec<ChatMessage>,
}

impl AgentState {
    pub fn new(model: ModelTag, model_details: ModelDetail) -> anyhow::Result<Self> {
        let context_length = model_details
            .context_length()
            .context("context length found")?;
        Ok(Self {
            model,
            model_details,
            history: vec![],
            options: ChatOptions {
                seed: Some(42),
                temperature: Some(0.2),
                num_ctx: Some(context_length),
                ..Default::default()
            },
        })
    }

    fn request(&self) -> ChatRequest {
        let context_length = self
            .model_details
            .context_length()
            .expect("context length found");
        ChatRequest {
            model: self.model.clone(),
            messages: self.history.clone(),
            options: ChatOptions {
                seed: Some(42),
                temperature: Some(0.0),
                num_ctx: Some(context_length),
                ..Default::default()
            },
            format: None,
            tools: all_supported_tools(), // FIXME: decouple
            stream: true,
            keep_alive: KeepAlive::Seconds(600),
            think: false,
        }
    }

    pub fn push_message(&mut self, message: ChatMessage) {
        self.history.push(message);
    }
}

pub async fn execute(
    state: Arc<Mutex<AgentState>>,
    client: &OllamaClient,
    token_sender: Sender<anyhow::Result<String>>,
) -> anyhow::Result<()> {
    loop {
        let mut state = state.lock().await;
        let client = client.clone();
        let request = state.request();
        let token_sender = token_sender.clone();

        match inner_execute(client, request, token_sender).await {
            Ok(response) => {
                state.push_message(response.clone());
                if response.tool_calls.is_empty() {
                    break;
                } else {
                    for tool_call in &response.tool_calls {
                        debug!("CALLING TOOL_CALL: {:?}", tool_call);
                        let tool_call_response = handle_tool_call(tool_call).await?;
                        debug!("TOOL_CALL RESPONSE: {:?}", response);
                        state.push_message(tool_call_response);
                    }
                }
            }
            Err(err) => anyhow::bail!("Response error: {err:?}"),
        }
    }
    Ok(())
}

async fn inner_execute(
    client: OllamaClient,
    request: ChatRequest,
    token_sender: Sender<anyhow::Result<String>>,
) -> anyhow::Result<ChatMessage> {
    let mut stream = match client.chat_streaming(request.clone()).await {
        Ok(stream) => stream,
        Err(err) => anyhow::bail!("Fail to call chat api, error: {err:?}"),
    };
    let mut inflight_content = String::new();
    let mut tool_calls: Vec<ToolCall> = vec![];

    while let Some(chunk_result) = stream.next().await {
        match chunk_result {
            Ok(response) if response.done => {
                debug!("DONE: {:?}", response);
                return Ok(ChatMessage {
                    role: ChatRole::Assistant,
                    content: inflight_content,
                    tool_calls,
                    images: vec![],
                });
            }
            Ok(response) => {
                debug!("CHUNK: {:?}", response);
                inflight_content.push_str(&response.message.content);
                for tool_call in &response.message.tool_calls {
                    debug!("TOOL_CALL: {:?}", tool_call);
                    tool_calls.push(tool_call.clone());
                }
                match token_sender
                    .send(Ok(response.message.content.clone()))
                    .await
                {
                    Ok(_) => {
                        debug!("Sent token: {}", response.message.content);
                    }
                    Err(err) => {
                        anyhow::bail!("Receiver dropped: {err}");
                    }
                }
            }
            Err(err) => {
                token_sender
                    .send(Err(anyhow::anyhow!("Stream error: {err}")))
                    .await?;
            }
        }
    }
    anyhow::bail!("Done message is missing, request: {request:?}")
}
