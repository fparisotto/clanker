//! HTTP client for a llama.cpp OpenAI-compatible server: `/props`,
//! `/v1/models` and `/v1/chat/completions`, in sync or SSE streaming form.

use std::collections::BTreeMap;
use std::pin::Pin;
use std::time::Duration;

use anyhow::{Context, anyhow};
use chrono::{DateTime, Utc};
use futures_util::{Stream, StreamExt};
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use reqwest::{Client, IntoUrl, Response, Url};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_util::codec::{FramedRead, LinesCodec};
use tokio_util::io::StreamReader;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Default read timeout of `--read-timeout`.
pub const DEFAULT_READ_TIMEOUT_SECS: u64 = 300;

/// Floor read timeout of the non-streamed chat call. The summarizer prefills
/// the whole history and gets one body at the end: no chunk arrives early to
/// restart the timer, so a long prompt needs more headroom than a stream.
const COMPACTION_READ_TIMEOUT: Duration = Duration::from_secs(1200);

const MAX_STREAM_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Chat response chunks in arrival order.
pub type ChatResponseStream = Pin<Box<dyn Stream<Item = anyhow::Result<ChatResponse>> + Send>>;

/// A `/v1/chat/completions` request body.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,

    pub messages: Vec<ChatMessage>,

    pub tools: Vec<ChatCompletionTool>,

    #[serde(flatten)]
    pub options: RequestOptions,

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
    pub timings_per_token: Option<bool>,
}

// No doc comment here: clap applies a flattened `Args` struct's doc comment as
// the parent command's about.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, clap::Args)]
pub struct RequestOptions {
    /// Sampling temperature.
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// Nucleus sampling mass.
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    /// Top-k sampling cutoff.
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,

    /// Min-p sampling cutoff.
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,

    /// Sampling seed.
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,

    /// Reasoning effort for models that support it.
    #[arg(long, value_enum)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,

    /// Maximum tokens generated per call.
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
}

/// The `stream_options` field of a request: ask the server for the usage of
/// the whole call in the last chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamOptions {
    pub include_usage: bool,
}

/// The reasoning-effort level the sampling flags accept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,

    #[value(name = "xhigh")]
    XHigh,
    Max,
}

/// The `response_format` field of a request.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonSchema { json_schema: JsonSchemaFormat },
    JsonObject,
}

/// The `json_schema` payload of a `ResponseFormat::JsonSchema`.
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

/// A tool a request advertises, in either wire shape.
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

/// One advertised function tool: the name, the description the model reads,
/// the JSON Schema of its arguments, and the `strict` flag.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionTool {
    pub name: String,

    pub description: String,

    pub parameters: Option<Value>,

    pub strict: Option<bool>,
}

/// A message of the chat history.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,

    pub content: String,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,

    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// The wire role of a chat message.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    Developer,
    System,
    User,
    Assistant,
    Tool,
}

/// The `/v1/models` response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsResponse {
    pub object: Option<Object>,

    pub data: Vec<Model>,

    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// One model of `/v1/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub id: String,

    pub object: Option<Object>,

    pub created: u64,

    pub owned_by: Option<String>,

    #[serde(default)]
    pub meta: BTreeMap<String, Value>,

    #[serde(default)]
    pub capabilities: Option<ModelCapabilities>,

    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// The capabilities block of a model entry, kept as raw wire text so an
/// engine that advertises a level clanker does not know still parses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCapabilities {
    #[serde(default, deserialize_with = "effort_list")]
    pub reasoning_efforts: Option<Vec<String>>,

    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// The `object` discriminator of a response.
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

/// The llama.cpp `/props` response.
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

/// The generation settings of `/props`: the context window and the server's
/// own parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationSettings {
    pub n_ctx: u32,

    pub params: BTreeMap<String, Value>,

    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// A chat completion response, or one chunk of a streamed response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub id: Option<String>,

    #[serde(default)]
    pub choices: Vec<ChoiceEntry>,

    #[serde(default, with = "chrono::serde::ts_seconds_option")]
    pub created: Option<DateTime<Utc>>,

    pub model: Option<String>,

    pub object: Option<Object>,

    pub usage: Option<Usage>,

    pub timings: Option<Timings>,

    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Server-reported per-call timings (llama.cpp extension).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Timings {
    pub cache_n: u32,

    pub predicted_ms: f32,

    pub predicted_n: u32,

    pub predicted_per_second: Option<f32>,

    pub predicted_per_token_ms: Option<f32>,

    pub prompt_ms: f32,

    pub prompt_n: u32,

    pub prompt_per_second: Option<f32>,

    pub prompt_per_token_ms: Option<f32>,

    /// Speculative decoding: draft tokens proposed by the model.
    #[serde(default)]
    pub draft_n: Option<u32>,

    /// Speculative decoding: draft tokens the model accepted.
    #[serde(default)]
    pub draft_n_accepted: Option<u32>,

    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Server-reported token usage of one call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub completion_tokens: u64,

    pub prompt_tokens: u64,

    pub total_tokens: u64,

    #[serde(default)]
    pub prompt_tokens_details: BTreeMap<String, Value>,

    /// Engines report this only when they split the output. llama.cpp does not,
    /// Strata reports `{"reasoning_tokens": n}`.
    #[serde(default)]
    pub completion_tokens_details: BTreeMap<String, Value>,

    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// One entry of `choices`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceEntry {
    pub finish_reason: Option<String>,

    pub index: u32,

    pub message: Option<ChatCompletionMessage>,

    pub delta: Option<ChatCompletionMessage>,

    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// The message of a non-streamed completion.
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

/// One tool call of a message or a streamed delta.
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

/// The `type` of a tool call.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolType {
    Function,
}

/// The called function: its name and its arguments as a JSON string.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: Option<String>,

    pub arguments: Option<String>,

    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Client for one provider. Cloning is cheap: reqwest keeps a connection
/// pool behind the inner `Client`.
#[derive(Debug, Clone)]
pub struct LlamaCppClient {
    url: Url,
    read_timeout: Duration,
    default_headers: Option<HeaderMap>,
    http_client: Client,

    /// Same client with the `chat_sync` read timeout.
    sync_client: Client,
}

impl ChatMessage {
    /// The system message of a history.
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: text.into(),
            tool_call_id: None,
            tool_calls: Default::default(),
            reasoning_content: None,
            extra: Default::default(),
        }
    }

    /// The user message of the history.
    pub fn user_message(text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: text.into(),
            tool_call_id: None,
            tool_calls: Default::default(),
            reasoning_content: None,
            extra: Default::default(),
        }
    }

    /// The assistant message: its text, its reasoning, and its tool calls as
    /// `(id, name, arguments)` triples.
    pub fn assistant_response<'a>(
        content: impl Into<String>,
        reasoning_content: Option<String>,
        tool_calls: impl IntoIterator<Item = (&'a str, &'a str, &'a str)>,
    ) -> Self {
        let tool_calls: Vec<ToolCall> = tool_calls
            .into_iter()
            .map(|(id, name, args)| ToolCall {
                id: Some(id.to_owned()),
                index: None,
                tool_type: Some(ToolType::Function),
                function: FunctionCall {
                    name: Some(name.to_owned()),
                    arguments: Some(args.to_owned()),
                    extra: Default::default(),
                },
                extra: Default::default(),
            })
            .collect();
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            tool_call_id: None,
            tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
            reasoning_content,
            extra: Default::default(),
        }
    }

    /// The tool result answering the call with id `id`.
    pub fn tool_answer(id: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Tool,
            content: text.into(),
            tool_call_id: Some(id.into()),
            tool_calls: Default::default(),
            reasoning_content: None,
            extra: Default::default(),
        }
    }
}

impl Usage {
    /// Reasoning tokens inside `completion_tokens`, `None` when the engine
    /// does not report the split. Never an estimate.
    pub fn reasoning_tokens(&self) -> Option<u64> {
        detail_u64(&self.completion_tokens_details, "reasoning_tokens")
    }

    /// Prompt tokens served from the prompt cache, `None` when the engine
    /// does not report the split.
    pub fn cached_tokens(&self) -> Option<u64> {
        detail_u64(&self.prompt_tokens_details, "cached_tokens")
    }
}

impl ReasoningEffort {
    /// Matches the serde name the request carries.
    pub fn wire_name(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }
}

impl LlamaCppClient {
    /// The client of the provider at `url`, with the default read timeout.
    pub fn new(url: impl IntoUrl) -> anyhow::Result<Self> {
        let mut url = url.into_url()?;
        if !url.path().ends_with('/') {
            url.set_path(&format!("{}/", url.path()));
        }
        Self::build(url, Duration::from_secs(DEFAULT_READ_TIMEOUT_SECS), None)
    }

    /// Send `Authorization: Bearer <api_key>` on every request.
    pub fn with_api_key(self, api_key: &str) -> anyhow::Result<Self> {
        let mut value = HeaderValue::from_str(&format!("Bearer {api_key}"))?;
        value.set_sensitive(true);
        let headers = HeaderMap::from_iter([(AUTHORIZATION, value)]);
        Self::build(self.url, self.read_timeout, Some(headers))
    }

    /// Read timeout of the streaming, `/props` and `/v1/models` requests.
    pub fn with_read_timeout(self, read_timeout: Duration) -> anyhow::Result<Self> {
        Self::build(self.url, read_timeout, self.default_headers)
    }

    /// Provider base URL, with the trailing slash `new` guarantees.
    #[doc(hidden)]
    pub fn url(&self) -> &Url {
        &self.url
    }

    /// Read timeout set by `with_read_timeout`, before the compaction floor.
    #[doc(hidden)]
    pub fn read_timeout(&self) -> Duration {
        self.read_timeout
    }

    fn build(url: Url, read_timeout: Duration, headers: Option<HeaderMap>) -> anyhow::Result<Self> {
        let client = |timeout: Duration| {
            let mut builder = Client::builder()
                .connect_timeout(CONNECT_TIMEOUT)
                .read_timeout(timeout);
            if let Some(headers) = &headers {
                builder = builder.default_headers(headers.clone());
            }
            builder.build()
        };
        Ok(Self {
            http_client: client(read_timeout)?,
            sync_client: client(compaction_read_timeout(read_timeout))?,
            url,
            read_timeout,
            default_headers: headers,
        })
    }

    /// GET `/props`: model path, chat template, `n_ctx` and generation defaults.
    pub async fn props(&self) -> anyhow::Result<PropsResponse> {
        let response = self.http_client.get(self.url.join("props")?).send().await?;
        let response = check_status(response).await?;
        let value = response.json::<Value>().await?;
        let models = serde_json::from_value(value)?;
        Ok(models)
    }

    /// GET `/v1/models`.
    pub async fn models(&self) -> anyhow::Result<ModelsResponse> {
        let response = self
            .http_client
            .get(self.url.join("v1/models")?)
            .send()
            .await?;
        let response = check_status(response).await?;
        let value = response.json::<Value>().await?;
        let models = serde_json::from_value(value)?;
        Ok(models)
    }

    /// POST `/v1/chat/completions` with `stream: true`, parsed as an SSE
    /// chunk stream.
    pub async fn chat_streaming(&self, request: ChatRequest) -> anyhow::Result<ChatResponseStream> {
        let response = self
            .http_client
            .post(self.url.join("v1/chat/completions")?)
            .json(&request)
            .send()
            .await?;
        let response = check_status(response).await?;
        let byte_stream = response
            .bytes_stream()
            .map(|result| result.map_err(std::io::Error::other));
        let reader = StreamReader::new(byte_stream);
        let lines = FramedRead::new(
            reader,
            LinesCodec::new_with_max_length(MAX_STREAM_LINE_BYTES),
        );
        let stream = lines.filter_map(|entry| async move {
            match entry {
                Ok(line) => parse_sse_line(&line),
                Err(err) => Some(Err(anyhow!(err))),
            }
        });
        Ok(Box::pin(stream))
    }

    /// POST `/v1/chat/completions` with `stream: false`. Used by compaction,
    /// so it runs on the longer read timeout.
    pub async fn chat_sync(&self, request: ChatRequest) -> anyhow::Result<ChatResponse> {
        let response = self
            .sync_client
            .post(self.url.join("v1/chat/completions")?)
            .json(&request)
            .send()
            .await?;
        let response = check_status(response).await?;
        let value = response.json::<Value>().await?;
        let chat_response = serde_json::from_value(value)?;
        Ok(chat_response)
    }
}

/// Read timeout of `chat_sync`: the configured one, never below the floor.
pub fn compaction_read_timeout(read_timeout: Duration) -> Duration {
    read_timeout.max(COMPACTION_READ_TIMEOUT)
}

/// The model to run: the requested id, or the provider's first model.
pub fn pick_model(models: &ModelsResponse, target: Option<&str>) -> anyhow::Result<Model> {
    let result = match target {
        Some(target) => models.data.iter().find(|e| e.id == target),
        None => models.data.first(),
    };
    Ok(result.context("Model not found")?.clone())
}

/// Parse one line of an SSE stream. `Some(Ok)` for a chunk, `Some(Err)` for
/// an in-band `error` payload, an empty or malformed payload, or a chunk that
/// does not have a recognized response shape; `None` for the exact done marker
/// and lines that carry no `data:`/`error:` payload (comments and other
/// keep-alives). A dropped chunk would make a truncated stream look complete,
/// so anything else is an error, not a skip.
pub fn parse_sse_line(line: &str) -> Option<anyhow::Result<ChatResponse>> {
    let payload = line
        .strip_prefix("data:")
        .or_else(|| line.strip_prefix("error:"))?
        .trim();
    if payload == "[DONE]" {
        return None;
    }
    if payload.is_empty() {
        return Some(Err(anyhow!("Stream line has an empty payload")));
    }
    let value: Value = match serde_json::from_str(payload) {
        Ok(value) => value,
        Err(err) => {
            return Some(Err(anyhow!("Stream line is not JSON: {err}")));
        }
    };
    if let Some(error) = value.get("error") {
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .map_or_else(|| error.to_string(), str::to_owned);
        let message: String = message.chars().take(1024).collect();
        return Some(Err(anyhow!("Server error: {message}")));
    }
    if !chunk_shape_is_valid(&value) {
        return Some(Err(anyhow!(
            "Stream chunk has no recognized choices or usage payload"
        )));
    }
    if let Some(reason) = value
        .get("choices")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|choice| choice.get("finish_reason"))
        .filter_map(Value::as_str)
        .find(|reason| !matches!(*reason, "stop" | "length" | "tool_calls"))
    {
        let reason: String = reason.chars().take(64).collect();
        return Some(Err(anyhow!(
            "Stream chunk has an unrecognized finish reason '{reason}'"
        )));
    }
    match serde_json::from_value(value) {
        Ok(response) => Some(Ok(response)),
        Err(err) => Some(Err(anyhow!("Stream chunk does not parse: {err}"))),
    }
}

fn chunk_shape_is_valid(value: &Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    let has_usage = object.get("usage").is_some_and(|usage| usage.is_object());
    match object.get("choices") {
        None => has_usage,
        Some(choices) => {
            let Some(choices) = choices.as_array() else {
                return false;
            };
            if choices.is_empty() {
                return has_usage;
            }
            choices.iter().all(|choice| {
                let Some(choice) = choice.as_object() else {
                    return false;
                };
                let has_delta = choice
                    .get("delta")
                    .is_some_and(|delta| delta.as_object().is_some_and(|delta| !delta.is_empty()));
                let has_message = choice.get("message").is_some_and(|message| {
                    message
                        .as_object()
                        .is_some_and(|message| !message.is_empty())
                });
                let has_finish = choice
                    .get("finish_reason")
                    .and_then(Value::as_str)
                    .is_some();
                has_delta || has_message || has_finish
            })
        }
    }
}

fn detail_u64(details: &BTreeMap<String, Value>, key: &str) -> Option<u64> {
    details.get(key).and_then(Value::as_u64)
}

fn effort_list<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    Ok(value.as_array().map(|items| {
        items
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect()
    }))
}

async fn check_status(response: Response) -> anyhow::Result<Response> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.text().await.unwrap_or_default();
    anyhow::bail!("HTTP {status}: {body}")
}
