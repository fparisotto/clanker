mod common;

use clanker::llamacpp_client::{
    ChatMessage, ChatRequest, LlamaCppClient, Model, ModelsResponse, Object, ReasoningEffort,
    RequestOptions, compaction_read_timeout, parse_sse_line, pick_model,
};
use clap::ValueEnum;
use common::{fake_server, fake_status_server};
use std::time::Duration;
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
        assert_eq!(client.url().join("v1/models")?.as_str(), expected);
    }
    Ok(())
}

#[test]
fn test_read_timeout_defaults() -> anyhow::Result<()> {
    let client = LlamaCppClient::new("http://localhost:8100")?;
    assert_eq!(client.read_timeout(), Duration::from_secs(300));
    assert_eq!(
        compaction_read_timeout(client.read_timeout()),
        Duration::from_secs(1200)
    );
    Ok(())
}

#[test]
fn test_with_read_timeout_keeps_compaction_floor() -> anyhow::Result<()> {
    let client = LlamaCppClient::new("http://localhost:8100")?;
    let client = client.with_read_timeout(Duration::from_secs(60))?;
    assert_eq!(client.read_timeout(), Duration::from_secs(60));
    assert_eq!(
        compaction_read_timeout(client.read_timeout()),
        Duration::from_secs(1200)
    );
    let client = client.with_read_timeout(Duration::from_secs(1800))?;
    assert_eq!(
        compaction_read_timeout(client.read_timeout()),
        Duration::from_secs(1800)
    );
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
    for line in ["", ": keep-alive", "data: [DONE]"] {
        assert!(parse_sse_line(line).is_none(), "{line}");
    }
}

/// Empty and malformed chunks are errors, not keep-alives: skipping one can
/// turn a damaged stream into a partial successful response.
#[test]
fn test_parse_sse_line_rejects_empty_and_malformed_chunks() {
    for line in [
        "data:",
        "data: not json",
        r#"data: {"choices": "not an array"}"#,
        r#"data: {}"#,
        r#"data: {"choices": []}"#,
        r#"data: {"choices": [], "usage": null}"#,
        r#"data: {"choices": [{"index": 0, "finish_reason": null, "delta": {}}]}"#,
    ] {
        assert!(parse_sse_line(line).expect("error").is_err(), "{line}");
    }

    // A well-formed chunk still parses as a control.
    let good = r#"data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}"#;
    assert!(parse_sse_line(good).expect("chunk").is_ok());
}

#[test]
fn test_parse_sse_line_rejects_unknown_finish_reasons() {
    for reason in ["", "bogus"] {
        let line = format!(
            r#"data: {{"choices":[{{"index":0,"finish_reason":"{reason}","delta":{{}}}}]}}"#
        );
        assert!(parse_sse_line(&line).expect("error").is_err(), "{line}");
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

fn model(id: &str) -> Model {
    Model {
        id: id.to_owned(),
        object: Some(Object::Model),
        created: 0,
        owned_by: None,
        meta: Default::default(),
        capabilities: None,
        extra: Default::default(),
    }
}

fn models(data: Vec<Model>) -> ModelsResponse {
    ModelsResponse {
        object: Some(Object::List),
        data,
        extra: Default::default(),
    }
}

#[test]
fn test_pick_model() {
    let list = models(vec![model("a"), model("b")]);
    assert_eq!(pick_model(&list, None).expect("first").id, "a");
    assert_eq!(pick_model(&list, Some("b")).expect("target").id, "b");
    let err = pick_model(&list, Some("missing")).expect_err("unknown id");
    assert_eq!(err.to_string(), "Model not found");
    let empty = models(vec![]);
    let err = pick_model(&empty, None).expect_err("empty list");
    assert_eq!(err.to_string(), "Model not found");
}

#[test]
fn test_model_capabilities() -> anyhow::Result<()> {
    let list: ModelsResponse = serde_json::from_str(
        r#"{"object":"list","data":[{"id":"swift-qwen4-35b-a3b","object":"model","created":0,"capabilities":{"chat":true,"reasoning":true,"reasoning_efforts":["none","low"]}}]}"#,
    )?;
    let capabilities = list.data[0].capabilities.as_ref().expect("capabilities");
    assert_eq!(
        capabilities.reasoning_efforts.as_deref(),
        Some(&["none".to_owned(), "low".to_owned()][..])
    );
    assert_eq!(
        capabilities.extra.get("chat"),
        Some(&serde_json::json!(true))
    );

    let list: ModelsResponse = serde_json::from_str(
        r#"{"object":"list","data":[{"id":"qwen","object":"model","created":0}]}"#,
    )?;
    assert!(list.data[0].capabilities.is_none());

    let list: ModelsResponse = serde_json::from_str(
        r#"{"object":"list","data":[{"id":"qwen","object":"model","created":0,"capabilities":{"reasoning_efforts":"low"}}]}"#,
    )?;
    let capabilities = list.data[0].capabilities.as_ref().expect("capabilities");
    assert_eq!(capabilities.reasoning_efforts, None);
    Ok(())
}
