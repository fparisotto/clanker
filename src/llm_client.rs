use std::pin::Pin;

use anyhow::anyhow;
use async_trait::async_trait;
use futures_util::{Stream, StreamExt};
use reqwest::{IntoUrl, Url};
use reqwest::{Request, Response};
use reqwest_middleware::{ClientBuilder, ClientWithMiddleware, Middleware, Next, Result};
use serde_json::Value;
use tokio_util::codec::{FramedRead, LinesCodec};
use tokio_util::io::StreamReader;

use crate::{ChatRequest, ChatResponse, ModelDetail, ModelTag, Models};

struct HttpLogger;

#[async_trait]
impl Middleware for HttpLogger {
    async fn handle(
        &self,
        request: Request,
        extensions: &mut http::Extensions,
        next: Next<'_>,
    ) -> Result<Response> {
        println!("--> {} {}", request.method(), request.url());
        if let Some(body) = request.body().and_then(|b| b.as_bytes()) {
            println!("--> Body: {}", String::from_utf8_lossy(body));
        }
        let response = next.run(request, extensions).await?;
        println!("<-- Status: {}", response.status());
        Ok(response)
    }
}

pub struct LLMClient {
    url: Url,
    http_client: ClientWithMiddleware,
    debug: bool,
}

impl LLMClient {
    pub fn new(url: impl IntoUrl, debug: bool) -> anyhow::Result<Self> {
        let client = if debug {
            ClientBuilder::new(reqwest::Client::new())
                .with(HttpLogger)
                .build()
        } else {
            ClientBuilder::new(reqwest::Client::new()).build()
        };
        Ok(Self {
            url: url.into_url()?,
            http_client: client,
            debug,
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
        if self.debug {
            println!("<-- Body:\n{}", serde_json::to_string_pretty(&value)?);
        }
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
        // if self.debug {
        //     println!("<-- Body:\n{}", serde_json::to_string_pretty(&value)?);
        // }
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
        if self.debug {
            println!("<-- Body:\n{}", serde_json::to_string_pretty(&value)?);
        }
        let chat_response = serde_json::from_value(value)?;
        Ok(chat_response)
    }

    pub async fn chat_streaming(
        &self,
        request: ChatRequest,
    ) -> anyhow::Result<Pin<Box<dyn Stream<Item = anyhow::Result<ChatResponse>> + Send>>> {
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
