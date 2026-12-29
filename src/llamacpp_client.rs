//! HTTP client for a llama.cpp OpenAI-compatible server: `/props`,
//! `/v1/models` and `/v1/chat/completions`, in sync or SSE streaming form.

use std::collections::BTreeMap;
use std::pin::Pin;
use std::time::Duration;

use anyhow::{Context, anyhow};
use chrono::{DateTime, Utc};
use futures_util::{Stream, StreamExt};
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use reqwest::{Client, IntoUrl, RequestBuilder, Response, Url};
use serde::de::DeserializeOwned;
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
    /// The model id the completion runs on.
    pub model: String,

    /// The chat history, oldest first.
    pub messages: Vec<ChatMessage>,

    /// The tools advertised to the model; empty when the policy admits none.
    pub tools: Vec<ChatCompletionTool>,

    /// The sampling flags, flattened into the body.
    #[serde(flatten)]
    pub options: RequestOptions,

    /// The output shape the server must produce.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,

    /// Whether the server replies as SSE chunks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,

    /// Streaming extras: the usage request of the last chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,

    /// Whether the server may return several tool calls per message.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,

    /// llama.cpp extension: reuse the prompt's KV cache across calls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_prompt: Option<bool>,

    /// llama.cpp extension: report per-token timings.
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
    /// Ask the server for the call's usage in the last chunk.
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
    /// The name the schema gives the output.
    pub name: String,

    /// The description shown beside the schema.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,

    /// The JSON Schema the output must satisfy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schema: Option<Value>,

    /// Whether the server must build a grammar from the schema.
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
    /// The tool name the model calls.
    pub name: String,

    /// The description the model reads to decide how to call it.
    pub description: String,

    /// The JSON Schema of the arguments.
    pub parameters: Option<Value>,

    /// Whether the server builds a grammar from `parameters`.
    pub strict: Option<bool>,
}

/// A message of the chat history.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    /// The wire role of the message.
    pub role: ChatRole,

    /// The message text; empty for a pure tool-call message.
    pub content: String,

    /// The id of the call this message answers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,

    /// The tool calls an assistant message makes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,

    /// The reasoning block, when the engine streams one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,

    /// Unmodeled wire fields, kept so an engine extension does not fail parsing.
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
    /// The `object` discriminator; `list`.
    pub object: Option<Object>,

    /// The models the provider serves.
    pub data: Vec<Model>,

    /// Unmodeled wire fields, kept so an engine extension does not fail parsing.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// One model of `/v1/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    /// The model id requests name.
    pub id: String,

    /// The `object` discriminator; `model`.
    pub object: Option<Object>,

    /// The creation timestamp, in seconds since the epoch.
    pub created: u64,

    /// The owner the provider reports, when it reports one.
    pub owned_by: Option<String>,

    /// The `meta` block the engine attaches to the entry.
    #[serde(default)]
    pub meta: BTreeMap<String, Value>,

    /// The capabilities block, when the engine advertises one.
    #[serde(default)]
    pub capabilities: Option<ModelCapabilities>,

    /// Unmodeled wire fields, kept so an engine extension does not fail parsing.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// The capabilities block of a model entry, kept as raw wire text so an
/// engine that advertises a level clanker does not know still parses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCapabilities {
    /// The reasoning-effort levels the engine supports, as raw wire text.
    #[serde(default, deserialize_with = "effort_list")]
    pub reasoning_efforts: Option<Vec<String>>,

    /// Unmodeled wire fields, kept so an engine extension does not fail parsing.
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
    /// The server's default generation settings.
    pub default_generation_settings: GenerationSettings,

    /// The number of KV slots the server runs.
    pub total_slots: u32,

    /// The path of the loaded model on the server.
    pub model_path: String,

    /// The chat template the server applies.
    pub chat_template: String,

    /// The template's capabilities, as raw wire text.
    pub chat_template_caps: BTreeMap<String, Value>,

    /// The modalities the model supports, as raw wire text.
    pub modalities: BTreeMap<String, Value>,

    /// The server's build information.
    pub build_info: String,

    /// Whether the server is asleep.
    pub is_sleeping: bool,

    /// Unmodeled wire fields, kept so an engine extension does not fail parsing.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// The generation settings of `/props`: the context window and the server's
/// own parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationSettings {
    /// The context window in tokens.
    pub n_ctx: u32,

    /// The server's own generation parameters, as raw wire text.
    pub params: BTreeMap<String, Value>,

    /// Unmodeled wire fields, kept so an engine extension does not fail parsing.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// A chat completion response, or one chunk of a streamed response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    /// The completion id, when the server reports one.
    pub id: Option<String>,

    /// The completion choices; one per `n`.
    #[serde(default)]
    pub choices: Vec<ChoiceEntry>,

    /// The creation timestamp, when reported.
    #[serde(default, with = "chrono::serde::ts_seconds_option")]
    pub created: Option<DateTime<Utc>>,

    /// The model that answered.
    pub model: Option<String>,

    /// The `object` discriminator.
    pub object: Option<Object>,

    /// The token usage of the call, when reported.
    pub usage: Option<Usage>,

    /// The server-reported timings (llama.cpp extension), when reported.
    pub timings: Option<Timings>,

    /// Unmodeled wire fields, kept so an engine extension does not fail parsing.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Server-reported per-call timings (llama.cpp extension).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Timings {
    /// The prompt tokens served from the KV cache.
    pub cache_n: u32,

    /// Milliseconds spent generating.
    pub predicted_ms: f32,

    /// The tokens generated.
    pub predicted_n: u32,

    /// Generation rate, tokens per second.
    pub predicted_per_second: Option<f32>,

    /// Milliseconds per generated token.
    pub predicted_per_token_ms: Option<f32>,

    /// Milliseconds spent on the prompt.
    pub prompt_ms: f32,

    /// The prompt tokens processed.
    pub prompt_n: u32,

    /// Prompt rate, tokens per second.
    pub prompt_per_second: Option<f32>,

    /// Milliseconds per prompt token.
    pub prompt_per_token_ms: Option<f32>,

    /// Speculative decoding: draft tokens proposed by the model.
    #[serde(default)]
    pub draft_n: Option<u32>,

    /// Speculative decoding: draft tokens the model accepted.
    #[serde(default)]
    pub draft_n_accepted: Option<u32>,

    /// Unmodeled wire fields, kept so an engine extension does not fail parsing.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Server-reported token usage of one call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    /// The tokens generated.
    pub completion_tokens: u64,

    /// The prompt tokens processed.
    pub prompt_tokens: u64,

    /// The sum of the two.
    pub total_tokens: u64,

    /// The prompt breakdown, e.g. cache hits, as raw wire text.
    #[serde(default)]
    pub prompt_tokens_details: BTreeMap<String, Value>,

    /// Engines report this only when they split the output. llama.cpp does not,
    /// Strata reports `{"reasoning_tokens": n}`.
    #[serde(default)]
    pub completion_tokens_details: BTreeMap<String, Value>,

    /// Unmodeled wire fields, kept so an engine extension does not fail parsing.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// One entry of `choices`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceEntry {
    /// Why the choice stopped: `stop`, `length`, `tool_calls`.
    pub finish_reason: Option<String>,

    /// The position of the choice.
    pub index: u32,

    /// The whole message of a non-streamed choice.
    pub message: Option<ChatCompletionMessage>,

    /// The incremental message of a streamed chunk.
    pub delta: Option<ChatCompletionMessage>,

    /// Unmodeled wire fields, kept so an engine extension does not fail parsing.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// The message of a non-streamed completion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionMessage {
    /// The message text.
    pub content: Option<String>,

    /// The reasoning block, when the engine produces one.
    pub reasoning_content: Option<String>,

    /// The refusal text, when the model refuses.
    pub refusal: Option<String>,

    /// The wire role.
    pub role: Option<ChatRole>,

    /// The tool calls of the message.
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,

    /// Unmodeled wire fields, kept so an engine extension does not fail parsing.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// One tool call of a message or a streamed delta.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// The call id the tool result answers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,

    /// The fragment index of a streamed tool call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<u32>,

    /// The `type` discriminator; `function`.
    #[serde(rename = "type")]
    pub tool_type: Option<ToolType>,

    /// The called function and its arguments.
    pub function: FunctionCall,

    /// Unmodeled wire fields, kept so an engine extension does not fail parsing.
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
    /// The function name; a streamed fragment may omit it.
    pub name: Option<String>,

    /// The arguments as a JSON string, streamed in fragments.
    pub arguments: Option<String>,

    /// Unmodeled wire fields, kept so an engine extension does not fail parsing.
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
        Self::simple(ChatRole::System, text)
    }

    /// The user message of the history.
    pub fn user_message(text: impl Into<String>) -> Self {
        Self::simple(ChatRole::User, text)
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
        let mut message = Self::simple(ChatRole::Tool, text);
        message.tool_call_id = Some(id.into());
        message
    }

    fn simple(role: ChatRole, text: impl Into<String>) -> Self {
        Self {
            role,
            content: text.into(),
            tool_call_id: None,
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
        request_json(self.http_client.get(self.url.join("props")?)).await
    }

    /// GET `/v1/models`.
    pub async fn models(&self) -> anyhow::Result<ModelsResponse> {
        request_json(self.http_client.get(self.url.join("v1/models")?)).await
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
        request_json(
            self.sync_client
                .post(self.url.join("v1/chat/completions")?)
                .json(&request),
        )
        .await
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

async fn request_json<T>(request: RequestBuilder) -> anyhow::Result<T>
where
    T: DeserializeOwned,
{
    let response = request.send().await?;
    let response = check_status(response).await?;
    let value = response.json::<Value>().await?;
    Ok(serde_json::from_value(value)?)
}

async fn check_status(response: Response) -> anyhow::Result<Response> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.text().await.unwrap_or_default();
    anyhow::bail!("HTTP {status}: {body}")
}
