//! HTTP client for a llama.cpp OpenAI-compatible server: `/props`,
//! `/v1/models` and `/v1/chat/completions`, in sync or SSE streaming form.

use std::collections::BTreeMap;
use std::pin::Pin;
use std::time::Duration;

use anyhow::anyhow;
use chrono::{DateTime, Utc};
use futures_util::{Stream, StreamExt};
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use reqwest::{Client, ClientBuilder, IntoUrl, Response, Url};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_util::codec::{FramedRead, LinesCodec};
use tokio_util::io::StreamReader;
use tracing::warn;

/// Chat response chunks in arrival order.
pub type ChatResponseStream = Pin<Box<dyn Stream<Item = anyhow::Result<ChatResponse>> + Send>>;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const READ_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_STREAM_LINE_BYTES: usize = 4 * 1024 * 1024;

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

// Generation and sampling options, sent only when set. Doubles as the CLI
// sampling flags. No doc comment here: clap applies a flattened `Args`
// struct's doc comment as the parent command's about.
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamOptions {
    pub include_usage: bool,
}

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

impl ChatMessage {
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
    pub object: Option<Object>,
    pub data: Vec<Model>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub id: String,
    pub object: Option<Object>,
    pub created: u64,
    pub owned_by: Option<String>,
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

fn detail_u64(details: &BTreeMap<String, Value>, key: &str) -> Option<u64> {
    details.get(key).and_then(Value::as_u64)
}

impl Usage {
    /// Reasoning tokens inside `completion_tokens`, `None` when the engine
    /// does not report the split. Never an estimate.
    pub fn reasoning_tokens(&self) -> Option<u64> {
        detail_u64(&self.completion_tokens_details, "reasoning_tokens")
    }

    pub fn cached_tokens(&self) -> Option<u64> {
        detail_u64(&self.prompt_tokens_details, "cached_tokens")
    }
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

/// Client for one provider. Cloning is cheap: reqwest keeps a connection
/// pool behind the inner `Client`.
#[derive(Debug, Clone)]
pub struct LlamaCppClient {
    url: Url,
    http_client: Client,
}

fn parse_sse_line(line: &str) -> Option<anyhow::Result<ChatResponse>> {
    let payload = line
        .strip_prefix("data:")
        .or_else(|| line.strip_prefix("error:"))?
        .trim();
    if payload.starts_with("[DONE]") {
        return None;
    }
    let value: Value = match serde_json::from_str(payload) {
        Ok(value) => value,
        Err(err) => {
            warn!("Skip stream line that is not JSON, line: {payload}, error: {err}");
            return None;
        }
    };
    if let Some(error) = value.get("error") {
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .map_or_else(|| error.to_string(), str::to_owned);
        return Some(Err(anyhow!("Server error: {message}")));
    }
    match serde_json::from_value(value) {
        Ok(response) => Some(Ok(response)),
        Err(err) => {
            warn!("Skip stream chunk that does not parse, line: {payload}, error: {err}");
            None
        }
    }
}

async fn check_status(response: Response) -> anyhow::Result<Response> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.text().await.unwrap_or_default();
    anyhow::bail!("HTTP {status}: {body}")
}

impl LlamaCppClient {
    pub fn new(url: impl IntoUrl) -> anyhow::Result<Self> {
        let mut url = url.into_url()?;
        if !url.path().ends_with('/') {
            url.set_path(&format!("{}/", url.path()));
        }
        let http_client = Self::http_client_builder().build()?;
        Ok(Self { url, http_client })
    }

    /// Send `Authorization: Bearer <api_key>` on every request.
    pub fn with_api_key(self, api_key: &str) -> anyhow::Result<Self> {
        let mut value = HeaderValue::from_str(&format!("Bearer {api_key}"))?;
        value.set_sensitive(true);
        let headers = HeaderMap::from_iter([(AUTHORIZATION, value)]);
        let http_client = Self::http_client_builder()
            .default_headers(headers)
            .build()?;
        Ok(Self {
            url: self.url,
            http_client,
        })
    }

    fn http_client_builder() -> ClientBuilder {
        Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .read_timeout(READ_TIMEOUT)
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

    /// POST `/v1/chat/completions` with `stream: false`.
    pub async fn chat_sync(&self, request: ChatRequest) -> anyhow::Result<ChatResponse> {
        let response = self
            .http_client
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

#[cfg(test)]
mod test {
    use super::*;
    use crate::test_util::{fake_server, fake_status_server};
    use clap::ValueEnum;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn request_head(client: LlamaCppClient, listener: TcpListener) -> anyhow::Result<String> {
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await?;
            let mut head = Vec::new();
            let mut chunk = [0u8; 1024];
            while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = socket.read(&mut chunk).await?;
                anyhow::ensure!(n > 0, "connection closed before the headers ended");
                head.extend_from_slice(&chunk[..n]);
            }
            let body = r#"{"object":"list","data":[]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                connection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await?;
            anyhow::Ok(String::from_utf8(head)?.to_ascii_lowercase())
        });
        client.models().await?;
        server.await?
    }

    #[tokio::test]
    async fn test_api_key_sends_bearer_header() -> anyhow::Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}", listener.local_addr()?);
        let client = LlamaCppClient::new(url.as_str())?.with_api_key("secret-key")?;
        let head = request_head(client, listener).await?;
        assert!(
            head.contains("\r\nauthorization: bearer secret-key\r\n"),
            "{head}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_no_api_key_sends_no_authorization() -> anyhow::Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}", listener.local_addr()?);
        let head = request_head(LlamaCppClient::new(url.as_str())?, listener).await?;
        assert!(!head.contains("authorization:"), "{head}");
        Ok(())
    }

    #[tokio::test]
    async fn test_failed_request_reports_status_and_body() -> anyhow::Result<()> {
        // The server body is the only explanation of a failed request, it has to
        // reach the caller.
        let url = fake_status_server(
            "500 Internal Server Error",
            r#"{"error":"model load failed"}"#,
        )
        .await?;
        let client = LlamaCppClient::new(url.as_str())?;
        let err = client.models().await.expect_err("server error");
        assert_eq!(
            err.to_string(),
            "HTTP 500 Internal Server Error: {\"error\":\"model load failed\"}"
        );

        let url = fake_status_server("404 Not Found", "no route").await?;
        let client = LlamaCppClient::new(url.as_str())?;
        let err = client.models().await.expect_err("not found");
        assert_eq!(err.to_string(), "HTTP 404 Not Found: no route");
        Ok(())
    }

    #[tokio::test]
    async fn test_props_parses_server_properties() -> anyhow::Result<()> {
        let body = serde_json::json!({
            "total_slots": 2,
            "model_path": "/models/test.gguf",
            "chat_template": "template",
            "chat_template_caps": {"parallel_supported": true},
            "modalities": {"image": false},
            "build_info": "b1234",
            "is_sleeping": false,
            "version": "b1234",
            "default_generation_settings": {
                "n_ctx": 8192,
                "params": {"temp": 0.8},
                "n_keep": 0,
            },
        })
        .to_string();
        let url = fake_status_server("200 OK", &body).await?;
        let client = LlamaCppClient::new(url.as_str())?;
        let props = client.props().await?;
        // The binary reads n_ctx as the context window.
        assert_eq!(props.default_generation_settings.n_ctx, 8192);
        assert_eq!(props.total_slots, 2);
        assert_eq!(props.model_path, "/models/test.gguf");
        assert_eq!(
            props.chat_template_caps["parallel_supported"],
            serde_json::json!(true)
        );
        // Keys the struct does not name are kept, not dropped.
        assert_eq!(props.extra["version"], serde_json::json!("b1234"));
        assert_eq!(
            props.default_generation_settings.extra["n_keep"],
            serde_json::json!(0)
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_chat_sync_request_and_response() -> anyhow::Result<()> {
        let body = serde_json::json!({
            "id": "c1",
            "object": "chat.completion",
            "model": "test-model",
            "created": 1_700_000_000,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "done", "reasoning_content": "thought"}}],
            "usage": {"prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9},
            "timings": {
                "cache_n": 6, "predicted_ms": 100.0, "predicted_n": 3,
                "predicted_per_second": 30.0, "predicted_per_token_ms": 33.3,
                "prompt_ms": 20.0, "prompt_n": 6, "prompt_per_second": 300.0,
                "prompt_per_token_ms": 3.3,
            },
            "server_status": 0,
        })
        .to_string();
        let (url, server) = fake_server(vec![body]).await?;
        let client = LlamaCppClient::new(url.as_str())?;
        let request = ChatRequest {
            model: "test-model".to_owned(),
            messages: vec![ChatMessage::user_message("hi")],
            tools: vec![],
            options: RequestOptions::default(),
            response_format: None,
            stream: Some(false),
            stream_options: None,
            parallel_tool_calls: None,
            cache_prompt: Some(false),
            timings_per_token: None,
        };
        let response = client.chat_sync(request).await?;
        assert_eq!(response.id.as_deref(), Some("c1"));
        assert!(matches!(response.object, Some(Object::ChatCompletion)));
        assert_eq!(
            response.created.expect("created").timestamp(),
            1_700_000_000
        );
        let choice = response.choices.first().expect("choice");
        assert_eq!(choice.finish_reason.as_deref(), Some("stop"));
        let message = choice.message.as_ref().expect("message");
        assert_eq!(message.content.as_deref(), Some("done"));
        assert_eq!(message.reasoning_content.as_deref(), Some("thought"));
        assert!(message.tool_calls.is_empty());
        let usage = response.usage.expect("usage");
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (6, 3));
        assert_eq!(usage.reasoning_tokens(), None);
        assert_eq!(response.timings.expect("timings").predicted_n, 3);
        assert_eq!(response.extra["server_status"], serde_json::json!(0));

        let requests = server.await??;
        assert_eq!(requests[0]["model"], serde_json::json!("test-model"));
        assert_eq!(requests[0]["stream"], serde_json::json!(false));
        assert_eq!(requests[0]["cache_prompt"], serde_json::json!(false));
        assert_eq!(requests[0]["tools"], serde_json::json!([]));
        assert_eq!(
            requests[0]["messages"][0]["role"],
            serde_json::json!("user")
        );
        assert_eq!(
            requests[0]["messages"][0]["content"],
            serde_json::json!("hi")
        );
        Ok(())
    }

    #[test]
    fn test_reasoning_effort_names() -> anyhow::Result<()> {
        let cases = [
            (ReasoningEffort::None, "none"),
            (ReasoningEffort::Minimal, "minimal"),
            (ReasoningEffort::Low, "low"),
            (ReasoningEffort::Medium, "medium"),
            (ReasoningEffort::High, "high"),
            (ReasoningEffort::XHigh, "xhigh"),
            (ReasoningEffort::Max, "max"),
        ];
        for (effort, name) in cases {
            // The wire name is what the provider has to accept.
            assert_eq!(serde_json::to_value(effort)?, serde_json::json!(name));
            assert_eq!(
                serde_json::from_str::<ReasoningEffort>(&format!("\"{name}\""))?,
                effort
            );
            // The --reasoning-effort flag accepts the same spelling.
            assert_eq!(
                ReasoningEffort::from_str(name, true).expect("variant"),
                effort
            );
        }
        Ok(())
    }

    #[test]
    fn test_base_url_keeps_path() -> anyhow::Result<()> {
        let cases = [
            ("http://localhost:8100", "http://localhost:8100/v1/models"),
            ("http://host/llama", "http://host/llama/v1/models"),
            ("http://host/llama/", "http://host/llama/v1/models"),
        ];
        for (base, expected) in cases {
            let client = LlamaCppClient::new(base)?;
            assert_eq!(client.url.join("v1/models")?.as_str(), expected);
        }
        Ok(())
    }

    #[test]
    fn test_parse_sse_line_chunk() {
        let line = r#"data: {"choices":[{"index":0,"finish_reason":null,"delta":{"content":"Hi"}}],"created":1763800000,"id":"c1","model":"m","object":"chat.completion.chunk"}"#;
        let response = parse_sse_line(line).expect("chunk").expect("ok");
        let delta = response.choices[0].delta.as_ref().expect("delta");
        assert_eq!(delta.content.as_deref(), Some("Hi"));
    }

    #[test]
    fn test_parse_sse_line_chunk_without_optional_fields() {
        let line = r#"data: {"choices":[],"usage":{"completion_tokens":1,"prompt_tokens":2,"total_tokens":3}}"#;
        let response = parse_sse_line(line).expect("chunk").expect("ok");
        assert!(response.choices.is_empty());
        assert_eq!(response.usage.expect("usage").total_tokens, 3);
    }

    #[test]
    fn test_parse_sse_line_no_chunk() {
        for line in ["", ": keep-alive", "data: [DONE]", "data: not json"] {
            assert!(parse_sse_line(line).is_none(), "{line}");
        }
    }

    #[test]
    fn test_parse_usage_with_completion_details() {
        // Captured from the Strata 0.2.21 server.
        let line = r#"data: {"choices":[],"usage":{"prompt_tokens":54,"completion_tokens":8,
            "total_tokens":62,"prompt_tokens_details":{"cached_tokens":0},
            "completion_tokens_details":{"reasoning_tokens":8}},
            "timings":{"cache_n":49,"prompt_n":5,"prompt_ms":116.9,"prompt_per_token_ms":23.38,
            "prompt_per_second":42.8,"predicted_n":8,"predicted_ms":98.3,
            "predicted_per_token_ms":12.287,"predicted_per_second":81.4,
            "draft_n":6,"draft_n_accepted":5}}"#;
        let response = parse_sse_line(line).expect("chunk").expect("ok");
        let usage = response.usage.expect("usage");
        assert_eq!(usage.reasoning_tokens(), Some(8));
        assert_eq!(usage.cached_tokens(), Some(0));
        let timings = response.timings.expect("timings");
        assert_eq!(
            (timings.draft_n, timings.draft_n_accepted),
            (Some(6), Some(5))
        );
    }

    #[test]
    fn test_parse_usage_without_completion_details() {
        // Captured from the llama.cpp build 12679 server.
        let line = r#"data: {"choices":[],"usage":{"completion_tokens":771,"prompt_tokens":42923,
            "total_tokens":43694,"prompt_tokens_details":{"cached_tokens":42858}},
            "timings":{"cache_n":42858,"prompt_n":65,"prompt_ms":100.0,
            "prompt_per_token_ms":1.5,"prompt_per_second":650.0,"predicted_n":771,
            "predicted_ms":1000.0,"predicted_per_token_ms":1.3,"predicted_per_second":770.0}}"#;
        let response = parse_sse_line(line).expect("chunk").expect("ok");
        let usage = response.usage.expect("usage");
        assert_eq!(usage.reasoning_tokens(), None);
        assert_eq!(usage.cached_tokens(), Some(42858));
        let timings = response.timings.expect("timings");
        assert_eq!((timings.draft_n, timings.draft_n_accepted), (None, None));
    }

    #[test]
    fn test_parse_sse_line_in_band_error() {
        for line in [
            r#"data: {"error":{"code":500,"message":"context full","type":"server_error"}}"#,
            r#"error: {"error":{"code":500,"message":"context full","type":"server_error"}}"#,
        ] {
            let err = parse_sse_line(line).expect("error").expect_err("error");
            assert_eq!(err.to_string(), "Server error: context full");
        }
    }
}
