mod common;

use clanker::llamacpp_client::{
    ChatMessage, ChatRequest, LlamaCppClient, Object, ReasoningEffort, RequestOptions,
};
use clap::ValueEnum;
use common::{fake_server, fake_status_server};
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
