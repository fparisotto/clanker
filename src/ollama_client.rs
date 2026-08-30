use std::pin::Pin;

use anyhow::anyhow;
use futures_util::{Stream, StreamExt};
use reqwest::{Client, IntoUrl, Url};
use serde_json::Value;
use std::collections::HashMap;
use std::str::FromStr;
use tokio_util::codec::{FramedRead, LinesCodec};
use tokio_util::io::StreamReader;
use tracing::trace;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

pub type ChatResponseStream = Pin<Box<dyn Stream<Item = anyhow::Result<ChatResponse>> + Send>>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Models {
    pub models: Vec<Model>,
}

impl<'a> IntoIterator for &'a Models {
    type Item = &'a Model;
    type IntoIter = std::slice::Iter<'a, Model>;

    fn into_iter(self) -> Self::IntoIter {
        self.models.iter()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ModelTag(String);

impl FromStr for ModelTag {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> anyhow::Result<Self> {
        // FIXME: validate this
        Ok(Self(s.to_owned()))
    }
}

impl std::fmt::Display for ModelTag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub name: String,
    pub model: ModelTag,
    pub capabilities: Vec<String>,
    pub details: HashMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDetail {
    pub modified_at: DateTime<Utc>,
    pub capabilities: Vec<String>,
    pub template: String,
    pub modelfile: String,
    pub details: HashMap<String, Value>,
    pub model_info: HashMap<String, Value>,
    pub parameters: Option<String>,
    pub license: Option<String>,
}

impl ModelDetail {
    pub fn family(&self) -> Option<&String> {
        if let Some(serde_json::Value::String(family)) = self.details.get("family") {
            return Some(family);
        }
        None
    }

    pub fn context_length(&self) -> Option<u64> {
        let family = self.family()?;
        if let Some(serde_json::Value::Number(context_length)) =
            self.model_info.get(&format!("{family}.context_length"))
        {
            return context_length.as_u64();
        }
        None
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolType {
    Function,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatFormat {
    Json,
    Schema(Value),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub description: Option<String>,
    pub arguments: HashMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunction {
    pub description: String,
    pub name: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    #[serde(default)]
    pub images: Vec<String>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
}

impl ChatMessage {
    pub fn user_message(text: impl Into<String>) -> Self {
        ChatMessage {
            role: ChatRole::User,
            content: text.into(),
            images: vec![],
            tool_calls: vec![],
        }
    }
    pub fn tool_anwser(text: impl Into<String>) -> Self {
        ChatMessage {
            role: ChatRole::Tool,
            content: text.into(),
            images: vec![],
            tool_calls: vec![],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    #[serde(rename = "type")]
    pub tool_type: ToolType,
    pub function: ToolFunction,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatOptions {
    pub seed: Option<i64>,
    pub temperature: Option<f64>,
    pub top_k: Option<i64>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub stop: Option<String>,
    pub num_ctx: Option<u64>,
    pub num_predict: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Low,
    Medium,
    High,
    Max,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Think {
    Boolean(bool),
    Effort(Effort),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum KeepAlive {
    Duration(String),
    Seconds(u32),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: ModelTag,
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<Tool>,
    pub format: Option<ChatFormat>,
    pub options: ChatOptions,
    pub stream: bool,
    pub keep_alive: KeepAlive,
    pub think: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub model: ModelTag,
    pub created_at: DateTime<Utc>,
    pub message: ChatMessage,
    pub done: bool,
    pub done_reason: Option<String>,
    pub total_duration: Option<u64>,
    pub load_duration: Option<u64>,
    pub promp_eval_count: Option<u64>,
    pub promp_eval_duration: Option<u64>,
    pub eval_count: Option<u64>,
    pub eval_duration: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct OllamaClient {
    url: Url,
    http_client: Client,
}

impl OllamaClient {
    pub fn new(url: impl IntoUrl) -> anyhow::Result<Self> {
        Ok(Self {
            url: url.into_url()?,
            http_client: reqwest::Client::new(),
        })
    }

    pub async fn list_models(&self) -> anyhow::Result<Models> {
        let response = self
            .http_client
            .get(self.url.join("/api/tags")?)
            .send()
            .await?
            .error_for_status()?;
        let value = response.json::<Value>().await?;
        trace!("<-- Body:\n{}", serde_json::to_string_pretty(&value)?);
        let models = serde_json::from_value(value)?;
        Ok(models)
    }

    pub async fn show(&self, model: &ModelTag) -> anyhow::Result<ModelDetail> {
        let payload = serde_json::json!({"model":format!("{model}")});
        let response = self
            .http_client
            .post(self.url.join("/api/show")?)
            .json(&payload)
            .send()
            .await?
            .error_for_status()?;
        let value = response.json::<Value>().await?;
        trace!("<-- Body:\n{}", serde_json::to_string_pretty(&value)?);
        let model_detail = serde_json::from_value(value)?;
        Ok(model_detail)
    }

    pub async fn chat(&self, request: ChatRequest) -> anyhow::Result<ChatResponse> {
        let response = self
            .http_client
            .post(self.url.join("/api/chat")?)
            .json(&request)
            .send()
            .await?
            .error_for_status()?;
        let value = response.json::<Value>().await?;
        trace!("<-- Body:\n{}", serde_json::to_string_pretty(&value)?);
        let chat_response = serde_json::from_value(value)?;
        Ok(chat_response)
    }

    pub async fn chat_streaming(&self, request: ChatRequest) -> anyhow::Result<ChatResponseStream> {
        let response = self
            .http_client
            .post(self.url.join("/api/chat")?)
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
                Ok(line) => {
                    let line = line.trim();
                    if line.is_empty() {
                        return None;
                    }
                    Some(serde_json::from_str::<ChatResponse>(line).map_err(|e| anyhow!(e)))
                }
                Err(err) => Some(Err(anyhow!(err))),
            }
        });
        Ok(Box::pin(stream))
    }
}
