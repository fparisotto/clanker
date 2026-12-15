//! The internal fetch-and-clean pipeline of `web_fetch`: a guarded GET with
//! manual redirect hops, content-type dispatch, and the cleaning pipeline
//! (Readability article extraction, ammonia sanitize, html2md).
//!
//! The quality gate falls back to Crawl4AI (the section at the bottom of this
//! file) when the cleaned page is thin and one is configured.

use std::time::Duration;

use futures_util::StreamExt;
use reqwest::Url;
use reqwest::redirect::Policy;
use serde_json::Value;
use serde_json::json;

use crate::ssrf;
use crate::tools::{WebConfig, clip_chars};

/// The cleaned page below this many characters is thin: a configured
/// Crawl4AI retries it before the result is returned.
pub const MIN_USEFUL_CONTENT: usize = 500;

/// The body cap of one response, decompressed.
const BODY_CAP: usize = 5 * 1024 * 1024;

/// A browser-ish User-Agent: sites serve different documents to clients that
/// do not identify as one.
const USER_AGENT: &str = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) \
     Chrome/131.0.0.0 Safari/537.36";

/// The most redirect hops one fetch follows; each hop re-enters the guard.
const MAX_REDIRECTS: usize = 5;

/// One fetched page, cleaned.
#[derive(Debug, Clone)]
pub struct FetchResult {
    /// The final URL, after redirects.
    pub url: String,
    /// The article title, empty when the content type carries none.
    pub title: String,
    /// The markdown of an HTML page, or the raw text of a pass-through type.
    pub content: String,
}

/// The durations and caps of one fetch. `Default` is what production uses;
/// the integration tests lower the timeout and the cap so the limit paths run
/// fast, the way `codemode::RunLimits` does.
#[derive(Debug, Clone)]
pub struct Limits {
    /// The wall-clock timeout of one hop.
    pub timeout: Duration,
    /// The decompressed body cap of one response.
    pub body_cap: usize,
    /// The timeout of the Crawl4AI fallback call.
    pub crawl4ai_timeout: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(30),
            body_cap: BODY_CAP,
            crawl4ai_timeout: Duration::from_secs(60),
        }
    }
}

/// Fetch `url` through the guard, clean it, and retry through Crawl4AI when
/// the cleaned page is thin and one is configured.
///
/// Internal first: one GET plus local cleaning, and most pages are static
/// HTML it handles; Crawl4AI is a headless-browser service, heavier and
/// another service to keep up. The thin gate catches the pages that need a
/// browser: JS-rendered shells clean down to almost nothing. A failed
/// fallback keeps the internal result, so configuring Crawl4AI cannot make
/// the tool less reliable than the internal path alone. The gate measures
/// volume, not quality, and a hard internal failure is returned as-is: only
/// a thin success retries.
pub async fn fetch_page(
    config: &WebConfig,
    url: &Url,
    limits: &Limits,
) -> Result<FetchResult, String> {
    let internal = fetch_internal(config, url, limits).await?;
    let thin = internal.content.trim().chars().count() < MIN_USEFUL_CONTENT;
    if thin
        && let Some(base) = &config.crawl4ai_url
        // A failed fallback keeps the internal result: the caller notes the
        // thin content, which is what the user would have seen anyway.
        && let Ok(result) = crawl4ai_fetch(config, base, url, limits).await
    {
        return Ok(result);
    }
    Ok(internal)
}

/// The guarded GET: every hop resolves and range-checks its URL, pins the
/// connection to the validated addresses, and re-enters the loop on a
/// redirect. A public URL that 302s to `127.0.0.1` is the classic bypass;
/// the re-validation is what stops it.
async fn fetch_internal(
    config: &WebConfig,
    start: &Url,
    limits: &Limits,
) -> Result<FetchResult, String> {
    let mut url = start.clone();
    let mut hops = 0;
    loop {
        let addrs = ssrf::validate(&url, config.allow_local_fetch).await?;
        let host = url
            .host_str()
            .ok_or_else(|| format!("Refusing to fetch '{url}': the URL has no host"))?
            .to_owned();
        let mut builder = reqwest::Client::builder()
            .redirect(Policy::none())
            .user_agent(USER_AGENT)
            .timeout(limits.timeout);
        // DNS pinning: connect to the exact validated addresses. An IP-literal
        // host needs no pin: there is no name to re-resolve. No addresses means
        // a proxy intercepts the URL: the client connects to the proxy, so the
        // target has no connection here to pin.
        if !addrs.is_empty() && host.parse::<std::net::IpAddr>().is_err() {
            builder = builder.resolve_to_addrs(&host, &addrs);
        }
        let client = builder
            .build()
            .map_err(|err| format!("Fail to build the HTTP client: {err}"))?;
        let response = client
            .get(url.clone())
            .send()
            .await
            .map_err(|err| format!("Fetch of '{url}' failed: {err}"))?;
        if let Some(location) = redirect_target(&response) {
            hops += 1;
            if hops > MAX_REDIRECTS {
                return Err(format!(
                    "'{start}' redirected more than {MAX_REDIRECTS} times, giving up"
                ));
            }
            url = url.join(&location).map_err(|err| {
                format!("Invalid redirect Location '{location}' on '{url}': {err}")
            })?;
            continue;
        }
        let status = response.status();
        if !status.is_success() {
            return Err(format!("Fetch of '{url}' failed: HTTP {status}"));
        }
        let content_type = content_type_of(&response);
        let body = read_capped(response, limits.body_cap, &url).await?;
        let text = String::from_utf8_lossy(&body).into_owned();
        let ct = content_type.as_str();
        return Ok(match ct {
            "text/html" | "application/xhtml+xml" => {
                let (title, markdown) = clean_html(&text, url.as_str())?;
                FetchResult {
                    url: url.to_string(),
                    title,
                    content: markdown,
                }
            }
            // No content type: the servers that send none mean text.
            c if c.is_empty() || is_text_like(c) => FetchResult {
                url: url.to_string(),
                title: String::new(),
                content: text,
            },
            c => {
                return Err(format!(
                    "Unsupported content type '{c}' for '{url}': web_fetch reads HTML, plain \
                     text, JSON and markdown; PDF, image and archive extraction is not supported"
                ));
            }
        });
    }
}

/// The lowercased media type of a response, without its parameters.
fn content_type_of(response: &reqwest::Response) -> String {
    response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .to_owned()
}

/// The types that pass through as text, no cleaning.
fn is_text_like(content_type: &str) -> bool {
    content_type.starts_with("text/")
        || content_type == "application/json"
        || content_type.ends_with("+json")
        || content_type == "application/xml"
}

/// Read the body up to `cap` bytes; a larger one is an error, not a truncation:
/// a half-read document cleans into a half-truth.
async fn read_capped(
    response: reqwest::Response,
    cap: usize,
    url: &Url,
) -> Result<Vec<u8>, String> {
    let mut stream = response.bytes_stream();
    let mut body = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk
            .map_err(|err| format!("Fetch of '{url}' failed while reading the body: {err}"))?;
        if body.len() + chunk.len() > cap {
            return Err(format!(
                "Response from '{url}' exceeds the {cap} byte body cap"
            ));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// The cleaning pipeline: Readability drops the chrome, ammonia strips what
/// survives that could run, html2md renders the remainder as markdown.
fn clean_html(html: &str, url: &str) -> Result<(String, String), String> {
    let config = dom_smoothie::Config {
        max_elements_to_parse: usize::MAX,
        ..Default::default()
    };
    let mut reader = dom_smoothie::Readability::new(html, Some(url), Some(config))
        .map_err(|err| format!("Readability failed to read the document: {err}"))?;
    let article = reader
        .parse()
        .map_err(|err| format!("Readability failed to extract the article: {err}"))?;
    let sanitized = ammonia::Builder::default()
        .clean(&article.content)
        .to_string();
    let markdown = html2md::rewrite_html(&sanitized, false);
    Ok((article.title, markdown))
}

/// The `Location` of a redirection response, when it carries one.
fn redirect_target(response: &reqwest::Response) -> Option<String> {
    if !response.status().is_redirection() {
        return None;
    }
    response
        .headers()
        .get(reqwest::header::LOCATION)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

// ---------------------------------------------------------------------------
// The Crawl4AI fallback: a `POST {base}/md` call that returns markdown for a
// URL. The envelope is flat:
// `{url, filter, query, cache, markdown, success}`, no `title` field, so the
// title comes from the first `# ` heading. The token never appears in error
// text: a parser message can echo the body.
// ---------------------------------------------------------------------------

/// The most redirect hops the `/md` call follows; only same-origin ones, and
/// the POST is replayed across them for the reverse proxies that answer 301.
const CRAWL4AI_MAX_REDIRECTS: usize = 5;

/// Fetch `target` through the configured Crawl4AI instance and return its
/// markdown. Both URLs pass the SSRF guard: the target like any fetched URL,
/// the configured host only when loopback is allowed (the self-hosted
/// provider case).
pub async fn crawl4ai_fetch(
    config: &WebConfig,
    base: &Url,
    target: &Url,
    limits: &Limits,
) -> Result<FetchResult, String> {
    ssrf::validate(base, config.allow_local_fetch).await?;
    ssrf::validate(target, config.allow_local_fetch).await?;

    let body = json!({ "url": target.as_str(), "f": "fit" }).to_string();
    let origin = origin_of(base);
    let mut url = Url::parse(&format!("{}{}", base.as_str().trim_end_matches('/'), "/md"))
        .map_err(|err| format!("Invalid Crawl4AI endpoint URL: {err}"))?;
    let mut hops = 0;
    loop {
        let client = reqwest::Client::builder()
            .redirect(Policy::none())
            .timeout(limits.crawl4ai_timeout)
            .build()
            .map_err(|err| format!("Fail to build the HTTP client: {err}"))?;
        let mut request = client
            .post(url.clone())
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body.clone());
        if let Some(token) = &config.crawl4ai_token {
            request = request.bearer_auth(token);
        }
        let response = request.send().await.map_err(|err| {
            redact(
                config,
                &format!("Crawl4AI request to '{url}' failed: {err}"),
            )
        })?;
        if let Some(location) = redirect_target(&response) {
            hops += 1;
            if hops > CRAWL4AI_MAX_REDIRECTS {
                return Err(redact(
                    config,
                    &format!(
                        "Crawl4AI redirected more than {CRAWL4AI_MAX_REDIRECTS} times, giving up"
                    ),
                ));
            }
            let next = url
                .join(&location)
                .map_err(|err| format!("Invalid Crawl4AI redirect Location '{location}': {err}"))?;
            if origin_of(&next) != origin {
                return Err(redact(
                    config,
                    &format!(
                        "Crawl4AI redirect to '{next}' crosses the origin of the configured endpoint, refusing"
                    ),
                ));
            }
            url = next;
            continue;
        }
        let status = response.status();
        if !status.is_success() {
            return Err(redact(
                config,
                &format!("Crawl4AI request to '{url}' failed: HTTP {status}"),
            ));
        }
        let bytes = read_capped(response, limits.body_cap, &url).await?;
        let text = String::from_utf8_lossy(&bytes).into_owned();
        return parse_envelope(config, target, &text);
    }
}

/// The envelope check: `success === true` and a `markdown` string. The title
/// is the first `# ` heading of the markdown, the only source the flat
/// response shape has.
fn parse_envelope(config: &WebConfig, target: &Url, text: &str) -> Result<FetchResult, String> {
    let value: Value = serde_json::from_str(text)
        .map_err(|err| redact(config, &format!("Crawl4AI response is not JSON: {err}")))?;
    if value.get("success").and_then(Value::as_bool) != Some(true) {
        return Err(redact(
            config,
            &format!(
                "Crawl4AI reported failure (success is not true): {}",
                snippet(text)
            ),
        ));
    }
    let Some(markdown) = value.get("markdown").and_then(Value::as_str) else {
        return Err(redact(
            config,
            &format!(
                "Crawl4AI response has no markdown string: {}",
                snippet(text)
            ),
        ));
    };
    let title = markdown
        .lines()
        .find_map(|line| line.strip_prefix("# "))
        .map(str::trim)
        .unwrap_or_default()
        .to_owned();
    Ok(FetchResult {
        url: target.to_string(),
        title,
        content: markdown.to_owned(),
    })
}

/// The head of a response body for an error message: enough to debug with,
/// short enough that a huge body does not drown the model.
fn snippet(text: &str) -> String {
    let trimmed = text.trim();
    let head = clip_chars(trimmed, 200);
    if head.len() == trimmed.len() {
        trimmed.to_owned()
    } else {
        format!("{head}...")
    }
}

/// The scheme, host and port of a URL, for the cross-origin redirect check.
fn origin_of(url: &Url) -> String {
    let port = url
        .port_or_known_default()
        .map(|port| format!(":{port}"))
        .unwrap_or_default();
    format!(
        "{}://{}{port}",
        url.scheme(),
        url.host_str().unwrap_or_default(),
    )
}

/// Remove the token from an error text: a parser message can echo the body,
/// and the token must not reach the model or the transcript.
fn redact(config: &WebConfig, text: &str) -> String {
    match &config.crawl4ai_token {
        Some(token) if !token.is_empty() => text.replace(token, "[redacted]"),
        _ => text.to_owned(),
    }
}
