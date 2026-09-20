use std::collections::BTreeMap;
use std::pin::Pin;

use anyhow::anyhow;
use chrono::{DateTime, Utc};
use futures_util::{Stream, StreamExt};
use reqwest::{Client, IntoUrl, Url};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_util::codec::{FramedRead, LinesCodec};
use tokio_util::io::StreamReader;
use tracing::trace;

pub type ChatResponseStream = Pin<Box<dyn Stream<Item = anyhow::Result<ChatResponse>> + Send>>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<ChatCompletionTool>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_prompt: Option<bool>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings_per_token: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamOptions {
    pub include_usage: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelVerbosity {
    Low,
    Medium,
    High,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonSchema { json_schema: JsonSchemaFormat },
    JsonObject,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonSchemaFormat {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schema: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatCompletionTool {
    Function {
        function: FunctionTool,
    },
    Custom {
        name: String,
        description: Option<String>,
        format: Value,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionTool {
    pub name: String,
    pub description: String,
    pub parameters: Option<Value>,
    pub strict: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl ChatMessage {
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: text.into(),
            tool_call_id: None,
            tool_calls: Default::default(),
            extra: Default::default(),
        }
    }

    pub fn user_message(text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: text.into(),
            tool_call_id: None,
            tool_calls: Default::default(),
            extra: Default::default(),
        }
    }

    pub fn assistant_message(text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: text.into(),
            tool_call_id: None,
            tool_calls: Default::default(),
            extra: Default::default(),
        }
    }

    pub fn tool_call(
        id: impl Into<String>,
        name: impl Into<String>,
        args: impl Into<String>,
    ) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: Default::default(),
            tool_call_id: None,
            tool_calls: Some(vec![ToolCall {
                id: Some(id.into()),
                index: None,
                tool_type: Some(ToolType::Function),
                function: FunctionCall {
                    name: Some(name.into()),
                    arguments: Some(args.into()),
                    extra: Default::default(),
                },
                extra: Default::default(),
            }]),
            extra: Default::default(),
        }
    }

    pub fn tool_answer(id: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Tool,
            content: text.into(),
            tool_call_id: Some(id.into()),
            tool_calls: Default::default(),
            extra: Default::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    Developer,
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsResponse {
    pub object: Object,
    pub data: Vec<Model>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub id: String,
    pub object: Object,
    pub created: u64,
    pub owned_by: String,
    #[serde(default)]
    pub meta: BTreeMap<String, Value>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Object {
    List,
    Model,
    #[serde(rename = "chat.completion")]
    ChatCompletion,
    #[serde(rename = "chat.completion.chunk")]
    ChatCompletionChunk,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropsResponse {
    pub default_generation_settings: GenerationSettings,
    pub total_slots: u32,
    pub model_path: String,
    pub chat_template: String,
    pub chat_template_caps: BTreeMap<String, Value>,
    pub modalities: BTreeMap<String, Value>,
    pub build_info: String,
    pub is_sleeping: bool,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationSettings {
    pub n_ctx: u32,
    pub params: BTreeMap<String, Value>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub id: Option<String>,
    pub choices: Vec<ChoiceEntry>,
    #[serde(with = "chrono::serde::ts_seconds")]
    pub created: DateTime<Utc>,
    pub model: String,
    pub object: Object,
    pub usage: Option<Usage>,
    pub timings: Option<Timings>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Timings {
    pub cache_n: u32,
    pub predicted_ms: f32,
    pub predicted_n: u32,
    pub predicted_per_second: f32,
    pub predicted_per_token_ms: f32,
    pub prompt_ms: f32,
    pub prompt_n: u32,
    pub prompt_per_second: f32,
    pub prompt_per_token_ms: f32,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub completion_tokens: u64,
    pub prompt_tokens: u64,
    pub total_tokens: u64,
    #[serde(default)]
    pub prompt_tokens_details: BTreeMap<String, Value>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceEntry {
    pub finish_reason: Option<String>,
    pub index: u32,
    pub message: Option<ChatCompletionMessage>,
    pub delta: Option<ChatCompletionMessage>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionDelta {
    pub role: Option<ChatRole>,
    pub content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionMessage {
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub refusal: Option<String>,
    pub role: Option<ChatRole>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<u32>,
    #[serde(rename = "type")]
    pub tool_type: Option<ToolType>,
    pub function: FunctionCall,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolType {
    Function,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: Option<String>,
    pub arguments: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone)]
pub struct LlamaCppClient {
    url: Url,
    http_client: Client,
}

impl LlamaCppClient {
    pub fn new(url: impl IntoUrl) -> anyhow::Result<Self> {
        Ok(Self {
            url: url.into_url()?,
            http_client: reqwest::Client::new(),
        })
    }

    pub async fn props(&self) -> anyhow::Result<PropsResponse> {
        let response = self
            .http_client
            .get(self.url.join("/props")?)
            .send()
            .await?
            .error_for_status()?;
        let value = response.json::<Value>().await?;
        trace!("<-- Body:\n{}", serde_json::to_string_pretty(&value)?);
        let models = serde_json::from_value(value)?;
        Ok(models)
    }

    pub async fn models(&self) -> anyhow::Result<ModelsResponse> {
        let response = self
            .http_client
            .get(self.url.join("/v1/models")?)
            .send()
            .await?
            .error_for_status()?;
        let value = response.json::<Value>().await?;
        trace!("<-- Body:\n{}", serde_json::to_string_pretty(&value)?);
        let models = serde_json::from_value(value)?;
        Ok(models)
    }

    pub async fn chat_streaming(&self, request: ChatRequest) -> anyhow::Result<ChatResponseStream> {
        trace!("--> Body:\n{}", serde_json::to_string_pretty(&request)?);
        let response = self
            .http_client
            .post(self.url.join("/v1/chat/completions")?)
            .json(&request)
            .send()
            .await?
            .error_for_status()?;
        let byte_stream = response
            .bytes_stream()
            .map(|result| result.map_err(std::io::Error::other));
        let reader = StreamReader::new(byte_stream);
        let lines = FramedRead::new(reader, LinesCodec::new());
        let stream = lines.filter_map(|entry| async move {
            match entry {
                Ok(line) => line
                    .strip_prefix("data:")
                    .map(|line| line.trim())
                    .and_then(|line| {
                        if line.starts_with("[DONE]") {
                            None
                        } else {
                            match serde_json::from_str::<ChatResponse>(line) {
                                Ok(response) => Some(Ok(response)),
                                Err(err) => Some(Err(anyhow!(
                                    "Fail to parse chunk, line: {line}, error: {err}"
                                ))),
                            }
                        }
                    }),
                Err(err) => Some(Err(anyhow!(err))),
            }
        });
        Ok(Box::pin(stream))
    }

    pub async fn chat_sync(&self, request: ChatRequest) -> anyhow::Result<ChatResponse> {
        trace!("--> Body:\n{}", serde_json::to_string_pretty(&request)?);
        let response = self
            .http_client
            .post(self.url.join("/v1/chat/completions")?)
            .json(&request)
            .send()
            .await?
            .error_for_status()?;
        let value = response.json::<Value>().await?;
        trace!("<-- Body:\n{}", serde_json::to_string_pretty(&value)?);
        let chat_response = serde_json::from_value(value)?;
        Ok(chat_response)
    }
}
