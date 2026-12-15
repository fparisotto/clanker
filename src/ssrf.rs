//! The SSRF guard of the web tools.
//!
//! The model chooses the URL and reads the response, so an injected sentence
//! on any fetched page can aim a fetch at the cloud metadata endpoint or at
//! unauthenticated localhost services. The guard keeps the fetch primitive on
//! public addresses only:
//!
//! 1. Scheme allowlist: http and https.
//! 2. Every resolved address is checked against the blocked ranges:
//!    loopback, private, link-local (where 169.254.169.254 lives), unique
//!    local, unspecified, multicast and broadcast.
//! 3. DNS pinning: the caller connects to the exact validated addresses
//!    (`ClientBuilder::resolve_to_addrs`), so a second resolution of the name
//!    cannot answer private (DNS rebinding / TOCTOU).
//! 4. Redirects are followed manually, every hop re-validated through 1-2.
//!
//! `allow_local` (`--allow-local-fetch`) lifts step 2 for the user's explicit
//! opt-in; steps 1, 3 and 4 always apply.
//!
//! Proxies lift steps 2 and 3 by routing: when the environment's proxy
//! variables intercept a URL, the HTTP client connects to the proxy, and the
//! proxy resolves the target on its own network. The target's addresses are
//! never dialed from here, so resolving and checking them guards nothing.
//! The detection uses the same matcher the client builds by default, so the
//! guard cannot claim "proxied" where the client connects directly.
//!
//! Out of scope: exfiltration to a public host the attacker controls, and
//! injected text entering the context in the first place. The guard stops the
//! fetch primitive, not injection.

use std::net::IpAddr;
use std::net::Ipv4Addr;
use std::net::Ipv6Addr;
use std::net::SocketAddr;

use http::Uri;
use hyper_util::client::proxy::matcher::Matcher;
use reqwest::Url;
use tokio::net::lookup_host;

/// The hint the refusal carries: the escape hatch, by flag and by env var.
const LOCAL_HINT: &str = "Pass --allow-local-fetch (or set CLANKER_ALLOW_LOCAL_FETCH=1) to \
    allow local and private addresses";

/// Step 1: http and https only.
pub fn check_scheme(url: &Url) -> Result<(), String> {
    match url.scheme() {
        "http" | "https" => Ok(()),
        other => Err(format!(
            "Refusing to fetch '{url}': scheme '{other}' is not allowed, only http and https"
        )),
    }
}

/// True when the address is in a range the guard blocks. IPv4-mapped IPv6
/// (`::ffff:127.0.0.1`) is checked as its IPv4 form: the two must not diverge.
pub fn is_blocked(addr: IpAddr) -> bool {
    match addr {
        IpAddr::V4(v4) => blocked_v4(v4),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return blocked_v4(v4);
            }
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || in_prefix(&v6, 0xfc00, 0xfe00) // fc00::/7, unique local
                || in_prefix(&v6, 0xfe80, 0xffc0) // fe80::/10, link-local
        }
    }
}

fn blocked_v4(v4: Ipv4Addr) -> bool {
    // std's `is_private` covers 10/8, 172.16/12, 192.168/16, 169.254/16 and
    // 100.64/10; the rest is explicit.
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_unspecified()
        || v4.is_multicast()
        || v4.is_broadcast()
}

/// True when the leading bits of `v6` match `prefix` under `mask`.
fn in_prefix(v6: &Ipv6Addr, prefix: u16, mask: u16) -> bool {
    v6.segments()[0] & mask == prefix
}

/// Resolve `host` on `port` and check every returned address against the
/// blocked ranges. Returns every resolved address so the caller can pin the
/// connection to exactly them: one private answer among public ones is a
/// refusal, not a coin flip.
pub async fn resolve(host: &str, port: u16, allow_local: bool) -> Result<Vec<SocketAddr>, String> {
    let addrs: Vec<SocketAddr> = match host.parse::<IpAddr>() {
        Ok(ip) => vec![SocketAddr::new(ip, port)],
        Err(_) => lookup_host((host, port))
            .await
            .map_err(|err| format!("Cannot resolve '{host}': {err}"))?
            .collect(),
    };
    if addrs.is_empty() {
        return Err(format!(
            "Refusing to fetch '{host}': the name has no address records"
        ));
    }
    if !allow_local {
        for addr in &addrs {
            if is_blocked(addr.ip()) {
                return Err(format!(
                    "Refusing to fetch '{host}': it resolves to {}, which is in a blocked \
                     address range (loopback, private, link-local or unique-local). {LOCAL_HINT}",
                    addr.ip()
                ));
            }
        }
    }
    Ok(addrs)
}

/// Validate a URL for fetching: the scheme allowlist, then the proxy check,
/// then resolve the host and check every address. The returned addresses pin
/// the connection. The list is empty when a proxy intercepts the URL: the
/// client connects to the proxy, never to the URL's own host, so there is no
/// direct connection to pin and no addresses of ours to check.
pub async fn validate(url: &Url, allow_local: bool) -> Result<Vec<SocketAddr>, String> {
    check_scheme(url)?;
    if proxy_intercepts(url) {
        return Ok(Vec::new());
    }
    let host = url
        .host_str()
        .ok_or_else(|| format!("Refusing to fetch '{url}': the URL has no host"))?;
    let port = url
        .port_or_known_default()
        .ok_or_else(|| format!("Refusing to fetch '{url}': no default port for its scheme"))?;
    resolve(host, port, allow_local).await
}

/// True when the environment routes `url` through a proxy: the `HTTP_PROXY`,
/// `HTTPS_PROXY`, `ALL_PROXY` and `NO_PROXY` variables, matched exactly the
/// way the HTTP client matches them.
pub fn proxy_intercepts(url: &Url) -> bool {
    intercepts(&Matcher::from_system(), url)
}

/// [`proxy_intercepts`] against a given matcher, for tests that pin the
/// routing rules without touching the process environment.
pub fn intercepts(matcher: &Matcher, url: &Url) -> bool {
    url.as_str()
        .parse::<Uri>()
        .is_ok_and(|uri| matcher.intercept(&uri).is_some())
}
