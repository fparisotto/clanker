//! The SearXNG search client of `web_search`: a `GET {base}/search` call
//! with `format=json`. The request goes through the shared guarded GET
//! (`ssrf::get`), so search and fetch carry the same redirect policy.
//!
//! Domain filters apply twice: `site:`/`-site:` operators folded into the
//! query, and a post-filter on the result URLs. Results arrive server-ranked;
//! there is no client-side re-ranking.
//!
//! A broken or malicious engine cannot grow the result without bound: the
//! body is capped while reading, and the answer count, answer length, title
//! length, URL length, and result count are capped here, so the rendered
//! output stays bounded.

use std::time::Duration;

use crate::config::WebConfig;
use crate::ssrf;
use crate::text::clip_chars;

use reqwest::Url;
use serde_json::Value;
/// The most results one search returns.
pub const MAX_NUM_RESULTS: u64 = 20;

/// The results one search returns when the model asks for none.
pub const DEFAULT_NUM_RESULTS: u64 = 5;

/// The most characters of one snippet, like the grep tool's line cap.
pub const MAX_SNIPPET_CHARS: usize = 500;

/// The most characters of one answer: an answer is a one-liner like a
/// snippet.
pub const MAX_ANSWER_CHARS: usize = 500;

/// The most answers one search keeps: engines send a handful.
pub const MAX_ANSWER_COUNT: usize = 10;

/// The most characters of one title.
pub const MAX_TITLE_CHARS: usize = 300;

/// The most characters of one URL: long enough for any real URL.
pub const MAX_URL_CHARS: usize = 2048;

/// The body cap of one search response: a ranked list of 20 results is a few
/// kilobytes, so a megabyte is a broken or hostile engine.
pub const MAX_SEARCH_BODY_BYTES: usize = 1024 * 1024;

/// The wall-clock timeout of one search.
const SEARCH_TIMEOUT: Duration = Duration::from_secs(30);

/// One search result, as the model and the script read it.
#[derive(Debug, Clone)]
pub struct SearchResult {
    /// The title the engine reports.
    pub title: String,
    /// The page the result links to.
    pub url: String,
    /// The engine's text excerpt of the page.
    pub snippet: String,
}

/// One search: the engine-provided answers, when any, and the ranked results.
#[derive(Debug, Clone)]
pub struct SearchOutput {
    /// The engine-provided direct answers, when any.
    pub answers: Vec<String>,
    /// The ranked results.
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

    let (response, _url) = ssrf::get(&url, config.allow_local_fetch, SEARCH_TIMEOUT, None).await?;
    let status = response.status();
    if !status.is_success() {
        return Err(format!("SearXNG search failed: HTTP {status}"));
    }
    let body = ssrf::read_capped(response, MAX_SEARCH_BODY_BYTES, &url).await?;
    let value: Value = serde_json::from_slice(&body)
        .map_err(|err| format!("SearXNG response is not JSON: {err}"))?;

    let answers = value
        .get("answers")
        .and_then(Value::as_array)
        .map(|answers| {
            answers
                .iter()
                .filter_map(Value::as_str)
                .take(MAX_ANSWER_COUNT)
                .map(|answer| clip_chars(answer, MAX_ANSWER_CHARS).to_owned())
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
            title: clip_chars(
                item.get("title")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                MAX_TITLE_CHARS,
            )
            .to_owned(),
            snippet: clip_chars(
                item.get("content")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                MAX_SNIPPET_CHARS,
            )
            .to_owned(),
            // The domain filter ran on the full URL; what the model reads is
            // capped.
            url: clip_chars(&url, MAX_URL_CHARS).to_owned(),
        });
    }
    Ok(SearchOutput { answers, results })
}

/// The post-filter: a result stays when a kept domain matches its host (the
/// host is the domain or a subdomain of it) and no excluded domain matches.
/// A URL that does not parse is dropped when a filter is set.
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
