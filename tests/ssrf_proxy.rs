//! Tests of the proxy handling in the SSRF guard: the routing rules the
//! guard must agree with the HTTP client on, the environment detection, and
//! a fetch that goes through a local fake acting as both proxy and origin.
//!
//! The tests that read or write the proxy environment serialize on one
//! mutex; see `EnvGuard` for the soundness invariant.

mod common;

use std::ffi::OsString;

use clanker::config::WebConfig;
use clanker::ssrf;
use clanker::web_fetch;
use common::WebResponse;
use common::fake_web_server;
use hyper_util::client::proxy::matcher::Matcher;
use reqwest::Url;

/// The proxy variables the guard and the HTTP client read, in both cases of
/// the name: `from_system` checks the upper-case name first.
const PROXY_VARS: [&str; 8] = [
    "ALL_PROXY",
    "all_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "NO_PROXY",
    "no_proxy",
];

/// Serializes the environment-mutating tests: one writer at a time, and no
/// reader of the environment outside a test that holds the lock.
static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// One environment-mutating test: every proxy variable is cleared, the
/// requested values are applied, and all of them are restored on drop.
///
/// # Soundness
///
/// Edition 2024 marks `set_var` and `remove_var` unsafe because a concurrent
/// reader can observe the write. The invariant that makes it sound here:
/// every test that reads or writes the environment holds `ENV_LOCK` for its
/// whole body, and the tests that do not hold the lock never read the
/// environment, so no reader observes these writes concurrently.
struct EnvGuard {
    saved: Vec<(&'static str, Option<OsString>)>,
}

impl EnvGuard {
    fn set(vars: &[(&str, Option<&str>)]) -> Self {
        let saved: Vec<(&'static str, Option<OsString>)> = PROXY_VARS
            .iter()
            .map(|&name| (name, std::env::var_os(name)))
            .collect();
        // Clear first, then apply: a variable the caller does not name ends
        // up removed, so a test never inherits the ambient environment.
        for name in PROXY_VARS {
            unsafe { std::env::remove_var(name) };
        }
        for (name, value) in vars {
            if let Some(value) = value {
                unsafe { std::env::set_var(name, value) };
            }
        }
        Self { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (name, value) in self.saved.drain(..) {
            match value {
                Some(value) => unsafe { std::env::set_var(name, value) },
                None => unsafe { std::env::remove_var(name) },
            }
        }
    }
}

fn url(text: &str) -> Url {
    Url::parse(text).expect("a valid URL")
}

// ---------------------------------------------------------------------------
// The routing rules, against a matcher the test builds: no environment.
// ---------------------------------------------------------------------------

#[test]
fn the_matcher_routes_by_scheme_and_no_proxy() {
    let matcher = Matcher::builder().http("http://127.0.0.1:9").build();
    assert!(ssrf::intercepts(
        &matcher,
        &url("http://example.com/search")
    ));
    // Only the http variable is set: an https URL still goes direct.
    assert!(!ssrf::intercepts(
        &matcher,
        &url("https://example.com/search")
    ));

    let matcher = Matcher::builder()
        .all("http://127.0.0.1:9")
        .no("example.com, 127.0.0.1")
        .build();
    assert!(!ssrf::intercepts(
        &matcher,
        &url("http://example.com/search")
    ));
    // A NO_PROXY domain covers its subdomains.
    assert!(!ssrf::intercepts(
        &matcher,
        &url("http://www.example.com/search")
    ));
    assert!(!ssrf::intercepts(
        &matcher,
        &url("http://127.0.0.1:8080/search")
    ));
    assert!(ssrf::intercepts(
        &matcher,
        &url("http://other.example/search")
    ));
}

// ---------------------------------------------------------------------------
// The environment detection and the guard it lifts.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn a_proxied_url_skips_the_address_guard() {
    let _lock = ENV_LOCK.lock().await;
    let _env = EnvGuard::set(&[
        ("HTTP_PROXY", Some("http://127.0.0.1:9")),
        ("NO_PROXY", Some("127.0.0.1,localhost")),
    ]);

    assert!(ssrf::proxy_intercepts(&url("http://example.com/search")));
    // Only the http variable is set: an https URL still goes direct.
    assert!(!ssrf::proxy_intercepts(&url("https://example.com/search")));

    // The preflight skips resolution for a proxied URL: the name below does
    // not resolve on this machine, and a direct preflight would fail on it.
    let addrs = ssrf::validate(&url("http://no-such-host.invalid/search"), false)
        .await
        .expect("the proxied URL passes the preflight");
    assert!(addrs.is_empty());

    // NO_PROXY keeps loopback off the proxy, so the guard still covers it.
    let err = ssrf::validate(&url("http://127.0.0.1:1/search"), false)
        .await
        .expect_err("refused");
    assert!(err.contains("blocked address range"), "{err}");
}

#[tokio::test]
async fn without_proxy_env_the_guard_applies_directly() {
    let _lock = ENV_LOCK.lock().await;
    let _env = EnvGuard::set(&[]);

    assert!(!ssrf::proxy_intercepts(&url("http://example.com/search")));
    let err = ssrf::validate(&url("http://127.0.0.1:1/search"), false)
        .await
        .expect_err("refused");
    assert!(err.contains("blocked address range"), "{err}");
}

// ---------------------------------------------------------------------------
// The end-to-end check that the guard's opinion matches the client's route:
// a fetch with a proxy in the environment really goes through the proxy.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn a_fetch_routes_through_the_proxy_the_guard_sees() -> anyhow::Result<()> {
    let _lock = ENV_LOCK.lock().await;
    // The fake plays both roles: the proxy the environment names, and the
    // origin the proxied request names. It answers every request alike, and
    // records the raw request, so the test can see how the client addressed
    // it: a proxied GET carries the absolute-form request line.
    let (server, requests) =
        fake_web_server(vec![WebResponse::text("text/plain", "via the proxy")]).await?;
    let _env = EnvGuard::set(&[("HTTP_PROXY", Some(&server)), ("NO_PROXY", Some(""))]);

    // A loopback target the range guard refuses on a direct connection:
    // proxied, the client connects to the proxy instead, so the address of
    // the target never comes into play.
    let result = web_fetch::fetch_page(
        &WebConfig {
            allow_local_fetch: false,
            ..Default::default()
        },
        &url(&format!("{server}/search")),
        &web_fetch::Limits::default(),
    )
    .await
    .expect("the fetch goes through the proxy");
    assert!(
        result.content.contains("via the proxy"),
        "{}",
        result.content
    );

    let requests = requests.await?.expect("the server read the request");
    assert!(
        requests[0].starts_with("GET http://"),
        "the request line must be absolute-form, as a proxied request is: {}",
        requests[0]
    );
    Ok(())
}
