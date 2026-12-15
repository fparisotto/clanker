//! The SearXNG search client of `web_search`: a `GET {base}/search` call
//! with `format=json`.
//!
//! Domain filters apply twice: `site:`/`-site:` operators folded into the
//! query, and a post-filter on the result URLs. Results arrive server-ranked;
//! there is no client-side re-ranking.

use std::time::Duration;

use reqwest::Url;
use reqwest::redirect::Policy;
use serde_json::Value;

use crate::ssrf;
use crate::tools::WebConfig;

/// The most results one search returns.
pub const MAX_NUM_RESULTS: u64 = 20;

/// The results one search returns when the model asks for none.
pub const DEFAULT_NUM_RESULTS: u64 = 5;

/// The most characters of one snippet, like the grep tool's line cap.
pub const MAX_SNIPPET_CHARS: usize = 500;

/// The wall-clock timeout of one search.
const SEARCH_TIMEOUT: Duration = Duration::from_secs(30);

/// One search result, as the model and the script read it.
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// One search: the engine-provided answers, when any engine gave one, and
/// the ranked results.
#[derive(Debug, Clone)]
pub struct SearchOutput {
    /// The `answers[]` of the response, prepended as text when present. The
    /// array is absent unless an engine provides an answer, so it stays
    /// optional.
    pub answers: Vec<String>,
    pub results: Vec<SearchResult>,
}

/// Search `base` for `query`. `domains` carries the `domain_filter` entries:
/// a leading `-` excludes the domain, anything else keeps only it.
pub async fn search(
    config: &WebConfig,
    base: &Url,
    query: &str,
    num_results: u64,
    recency: Option<&str>,
    domains: &[String],
) -> Result<SearchOutput, String> {
    ssrf::validate(base, config.allow_local_fetch).await?;

    let mut query = query.to_owned();
    for domain in domains {
        match domain.strip_prefix('-') {
            Some(domain) => query.push_str(&format!(" -site:{domain}")),
            None => query.push_str(&format!(" site:{domain}")),
        }
    }
    let mut url = Url::parse(&format!(
        "{}{}",
        base.as_str().trim_end_matches('/'),
        "/search"
    ))
    .map_err(|err| format!("Invalid SearXNG endpoint URL: {err}"))?;
    {
        let mut pairs = url.query_pairs_mut();
        pairs.append_pair("q", &query);
        pairs.append_pair("format", "json");
        if let Some(recency) = recency {
            pairs.append_pair("time_range", recency);
        }
    }

    let client = reqwest::Client::builder()
        .redirect(Policy::limited(3))
        .timeout(SEARCH_TIMEOUT)
        .build()
        .map_err(|err| format!("Fail to build the HTTP client: {err}"))?;
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|err| format!("SearXNG search failed: {err}"))?;
    let status = response.status();
    if !status.is_success() {
        return Err(format!("SearXNG search failed: HTTP {status}"));
    }
    let value: Value = response
        .json()
        .await
        .map_err(|err| format!("SearXNG response is not JSON: {err}"))?;

    let answers = value
        .get("answers")
        .and_then(Value::as_array)
        .map(|answers| {
            answers
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let Some(items) = value.get("results").and_then(Value::as_array) else {
        return Err("SearXNG response has no results array".to_owned());
    };

    let limit = num_results.clamp(1, MAX_NUM_RESULTS);
    let mut results = Vec::new();
    for item in items {
        if results.len() as u64 >= limit {
            break;
        }
        let url = item
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if !matches_domains(&url, domains) {
            continue;
        }
        results.push(SearchResult {
            title: item
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            snippet: cap_chars(
                item.get("content")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                MAX_SNIPPET_CHARS,
            ),
            url,
        });
    }
    Ok(SearchOutput { answers, results })
}

/// The post-filter: a result stays when a kept domain matches its host (the
/// host is the domain or a subdomain of it) and no excluded domain matches.
/// A URL that does not parse cannot be checked against a filter, so a filter
/// that is set drops it.
fn matches_domains(url: &str, domains: &[String]) -> bool {
    if domains.is_empty() {
        return true;
    }
    let host = Url::parse(url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_owned));
    let matches = |domain: &str| match &host {
        Some(host) => host == domain || host.ends_with(&format!(".{domain}")),
        None => false,
    };
    let excludes: Vec<&str> = domains
        .iter()
        .filter_map(|domain| domain.strip_prefix('-'))
        .collect();
    let includes: Vec<&str> = domains
        .iter()
        .filter(|domain| !domain.starts_with('-'))
        .map(String::as_str)
        .collect();
    if !includes.is_empty() && !includes.iter().any(|domain| matches(domain)) {
        return false;
    }
    !excludes.iter().any(|domain| matches(domain))
}

/// Keep the head of a text up to `max` characters, at a character boundary.
fn cap_chars(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((index, _)) => text[..index].to_owned(),
        None => text.to_owned(),
    }
}
