//! The SSRF guard of the web tools.
//!
//! The model chooses the URL and reads the response, so an injected sentence
//! on any fetched page can aim a fetch at the cloud metadata endpoint or at
//! unauthenticated localhost services. The guard keeps the fetch primitive on
//! public addresses only:
//!
//! 1. Scheme allowlist: http and https.
//! 2. Every resolved address is checked against the blocked ranges:
//!    loopback, private, shared (100.64/10), link-local (where
//!    169.254.169.254 lives), unique local, unspecified, multicast,
//!    broadcast and the other special-use ranges (documentation,
//!    benchmarking, reserved).
//! 3. DNS pinning: the guarded `get` connects to the exact validated
//!    addresses (`ClientBuilder::resolve_to_addrs`), so a second resolution
//!    of the name cannot answer private (DNS rebinding / TOCTOU).
//! 4. Redirects are followed manually up to `MAX_REDIRECTS`, every hop
//!    re-validated through 1-2. `web_search` and `web_fetch` share `get`,
//!    so both carry the same policy.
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
use std::time::Duration;

use futures_util::StreamExt;
use http::Uri;
use hyper_util::client::proxy::matcher::Matcher;
use reqwest::Url;
use reqwest::redirect::Policy;
use tokio::net::lookup_host;
/// The hint the refusal carries.
const LOCAL_HINT: &str = "Pass --allow-local-fetch (or set CLANKER_ALLOW_LOCAL_FETCH=1) to \
    allow local and private addresses";

// Non-public special-use, transition and reserved prefixes. Transition
// mechanisms are blocked even when their embedded IPv4 address is public: a
// NAT64 or 6to4 relay can otherwise turn a public-looking destination into a
// private one.
const BLOCKED_V6_PREFIXES: &[(Ipv6Addr, u32)] = &[
    (Ipv6Addr::new(0, 0, 0, 0, 0, 0, 0, 0), 96), // deprecated IPv4-compatible
    (Ipv6Addr::new(0x0064, 0xff9b, 0, 0, 0, 0, 0, 0), 96), // NAT64 well-known
    (Ipv6Addr::new(0x0064, 0xff9b, 1, 0, 0, 0, 0, 0), 48), // NAT64 local-use
    (Ipv6Addr::new(0x0100, 0, 0, 0, 0, 0, 0, 0), 64), // discard-only
    (Ipv6Addr::new(0x0100, 0, 0, 1, 0, 0, 0, 0), 64), // dummy prefix
    (Ipv6Addr::new(0x2001, 0, 0, 0, 0, 0, 0, 0), 23), // IETF protocol assignments
    (Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 0), 32), // documentation
    (Ipv6Addr::new(0x2002, 0, 0, 0, 0, 0, 0, 0), 16), // 6to4 transition
    (Ipv6Addr::new(0x2d00, 0, 0, 0, 0, 0, 0, 0), 8), // reserved global unicast
    (Ipv6Addr::new(0x2e00, 0, 0, 0, 0, 0, 0, 0), 7),
    (Ipv6Addr::new(0x3000, 0, 0, 0, 0, 0, 0, 0), 5),
    (Ipv6Addr::new(0x3800, 0, 0, 0, 0, 0, 0, 0), 6),
    (Ipv6Addr::new(0x3c00, 0, 0, 0, 0, 0, 0, 0), 7),
    (Ipv6Addr::new(0x3e00, 0, 0, 0, 0, 0, 0, 0), 8),
    (Ipv6Addr::new(0x3f00, 0, 0, 0, 0, 0, 0, 0), 9),
    (Ipv6Addr::new(0x3f80, 0, 0, 0, 0, 0, 0, 0), 10),
    (Ipv6Addr::new(0x3fc0, 0, 0, 0, 0, 0, 0, 0), 11),
    (Ipv6Addr::new(0x3fe0, 0, 0, 0, 0, 0, 0, 0), 12),
    (Ipv6Addr::new(0x3ff0, 0, 0, 0, 0, 0, 0, 0), 13),
    (Ipv6Addr::new(0x3ff8, 0, 0, 0, 0, 0, 0, 0), 14),
    (Ipv6Addr::new(0x3ffc, 0, 0, 0, 0, 0, 0, 0), 15),
    (Ipv6Addr::new(0x3ffe, 0, 0, 0, 0, 0, 0, 0), 16), // returned 6bone
    (Ipv6Addr::new(0x3fff, 0, 0, 0, 0, 0, 0, 0), 20), // documentation
    (Ipv6Addr::new(0x5f00, 0, 0, 0, 0, 0, 0, 0), 8),  // 6bone / SRv6 SIDs
    (Ipv6Addr::new(0xfc00, 0, 0, 0, 0, 0, 0, 0), 7),  // unique-local
    (Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 0), 10), // link-local
    (Ipv6Addr::new(0xfec0, 0, 0, 0, 0, 0, 0, 0), 10), // deprecated site-local
];

/// The most redirect hops one guarded request follows; each hop re-enters
/// the guard.
pub const MAX_REDIRECTS: usize = 5;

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
/// (`::ffff:127.0.0.1`) is checked as its IPv4 form.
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
                || BLOCKED_V6_PREFIXES
                    .iter()
                    .any(|(prefix, len)| in_v6_prefix(&v6, *prefix, *len))
        }
    }
}

/// Resolve `host` on `port` and check every returned address against the
/// blocked ranges. Returns every resolved address so the caller can pin the
/// connection to exactly them.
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
                     address range (special-use, loopback, private, shared, link-local or \
                     unique-local). {LOCAL_HINT}",
                    addr.ip()
                ));
            }
        }
    }
    Ok(addrs)
}

/// Validate a URL for fetching: the scheme allowlist, then the proxy check,
/// then resolve the host and check every address. The returned addresses pin
/// the connection; the list is empty when a proxy intercepts the URL.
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

/// The one guarded GET: every hop resolves and range-checks its URL, the
/// connection pins to the validated addresses, and redirects are followed
/// manually up to [`MAX_REDIRECTS`]. `web_search` and `web_fetch` share this
/// implementation, so both carry the same policy. Returns the final
/// response and the URL it came from.
pub async fn get(
    start: &Url,
    allow_local: bool,
    timeout: Duration,
    user_agent: Option<&str>,
) -> Result<(reqwest::Response, Url), String> {
    let mut url = start.clone();
    let mut hops = 0;
    loop {
        let addrs = validate(&url, allow_local).await?;
        let host = url
            .host_str()
            .ok_or_else(|| format!("Refusing to fetch '{url}': the URL has no host"))?
            .to_owned();
        let mut builder = reqwest::Client::builder()
            .redirect(Policy::none())
            .timeout(timeout);
        if let Some(agent) = user_agent {
            builder = builder.user_agent(agent);
        }
        builder = pin(builder, &host, &addrs);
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
        return Ok((response, url));
    }
}

/// Read the body up to `cap` bytes; a larger one is an error, not a
/// truncation: a half-read document cleans into a half-truth.
pub(crate) async fn read_capped(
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

/// Pin the client's connections for `host` to the validated addresses. An
/// IP-literal host needs no pin; no addresses means a proxy intercepts the
/// URL and the client routes it there.
pub fn pin(
    builder: reqwest::ClientBuilder,
    host: &str,
    addrs: &[SocketAddr],
) -> reqwest::ClientBuilder {
    if addrs.is_empty() || host.parse::<IpAddr>().is_ok() {
        return builder;
    }
    builder.resolve_to_addrs(host, addrs)
}

/// The `Location` of a redirection response, when it carries one.
pub fn redirect_target(response: &reqwest::Response) -> Option<String> {
    if !response.status().is_redirection() {
        return None;
    }
    response
        .headers()
        .get(reqwest::header::LOCATION)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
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

fn blocked_v4(v4: Ipv4Addr) -> bool {
    // Explicit ranges instead of std's `is_private`: the special-purpose
    // judgment it encodes is not stable across std releases — 100.64/10 was
    // once reported as private — and the guard must not depend on it.
    in_v4_prefix(&v4, 0x0000_0000, 0xff00_0000) // 0.0.0.0/8, this network
        || in_v4_prefix(&v4, 0x0a00_0000, 0xff00_0000) // 10.0.0.0/8, private
        || in_v4_prefix(&v4, 0x6440_0000, 0xffc0_0000) // 100.64.0.0/10, shared (CGNAT)
        || in_v4_prefix(&v4, 0x7f00_0000, 0xff00_0000) // 127.0.0.0/8, loopback
        || in_v4_prefix(&v4, 0xa9fe_0000, 0xffff_0000) // 169.254.0.0/16, link-local
        || in_v4_prefix(&v4, 0xac10_0000, 0xfff0_0000) // 172.16.0.0/12, private
        || in_v4_prefix(&v4, 0xc000_0000, 0xffffff00) // 192.0.0.0/24, IETF protocol assignments
        || in_v4_prefix(&v4, 0xc000_0200, 0xffffff00) // 192.0.2.0/24, documentation (TEST-NET-1)
        || in_v4_prefix(&v4, 0xc0a8_0000, 0xffff_0000) // 192.168.0.0/16, private
        || in_v4_prefix(&v4, 0xc612_0000, 0xfffe_0000) // 198.18.0.0/15, benchmarking
        || in_v4_prefix(&v4, 0xc633_6400, 0xffffff00) // 198.51.100.0/24, documentation (TEST-NET-2)
        || in_v4_prefix(&v4, 0xcb00_7100, 0xffffff00) // 203.0.113.0/24, documentation (TEST-NET-3)
        || in_v4_prefix(&v4, 0xe000_0000, 0xf000_0000) // 224.0.0.0/4, multicast
        || in_v4_prefix(&v4, 0xf000_0000, 0xf000_0000) // 240.0.0.0/4, reserved (incl. broadcast)
}

/// True when the leading bits of `v4` match `prefix` under `mask`.
fn in_v4_prefix(v4: &Ipv4Addr, prefix: u32, mask: u32) -> bool {
    u32::from(*v4) & mask == prefix
}

/// True when the leading `prefix_len` bits of `v6` match `prefix`.
fn in_v6_prefix(v6: &Ipv6Addr, prefix: Ipv6Addr, prefix_len: u32) -> bool {
    let mask = if prefix_len == 0 {
        0
    } else {
        u128::MAX << (128 - prefix_len)
    };
    u128::from(*v6) & mask == u128::from(prefix) & mask
}
