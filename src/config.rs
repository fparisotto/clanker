//! The persisted configuration: a TOML file under the config directory,
//! layered under the CLI flags and the environment, and resolved into the
//! effective `Configuration`.
//!
//! Precedence, highest first: CLI flag, env variable, config file, built-in
//! default. The env variable needs no layer of its own: clap folds it into
//! the parsed field, so `Overrides` records "set by CLI or env" and the file
//! only fills what is still absent.

use std::path::{Path, PathBuf};

use crate::cli::CliOptions;
use crate::compaction::CompactionSettings;
use crate::llamacpp_client::{DEFAULT_READ_TIMEOUT_SECS, LlamaCppClient, RequestOptions};
use crate::tools::ToolPolicy;

use anyhow::Context;
use reqwest::Url;
use serde::Deserialize;
use tracing::debug;
/// The provider URL of a session that names none.
pub const DEFAULT_PROVIDER_URL: &str = "http://localhost:8100";

/// One configuration source that has not been merged yet: one field per
/// setting, `None` when the source did not set it. Both inputs produce it —
/// `From<&CliOptions>` for the flags, `load` for the file — and `merge`
/// resolves the precedence between two of them.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Overrides {
    pub provider_url: Option<String>,
    pub api_key: Option<String>,
    pub read_timeout: Option<u64>,
    pub model: Option<String>,
    pub show_reasoning: Option<bool>,
    pub show_summary: Option<bool>,
    pub context_window: Option<usize>,
    pub reserve_tokens: Option<usize>,
    pub keep_recent_tokens: Option<usize>,
    pub no_auto_compact: Option<bool>,
    pub profile: Option<ToolPolicy>,
    pub tool_strict: Option<bool>,
    pub yolo: Option<bool>,
    pub skills: Option<Vec<PathBuf>>,
    pub no_skills: Option<bool>,
    pub mcp: Option<PathBuf>,
    pub searxng_url: Option<String>,
    pub crawl4ai_url: Option<String>,
    pub crawl4ai_token: Option<String>,
    pub allow_local_fetch: Option<bool>,
    pub no_session: Option<bool>,
    pub session_dir: Option<PathBuf>,

    #[serde(default)]
    pub request: RequestOptions,
}

/// The effective settings of the process: CLI and env over the config file
/// over the built-in defaults. The single object the session boots from.
#[derive(Debug, Clone)]
pub struct Configuration {
    pub provider_url: Url,
    pub api_key: Option<String>,
    pub read_timeout: u64,
    pub model: Option<String>,
    pub show_reasoning: bool,
    pub show_summary: bool,
    pub context_window: Option<usize>,
    pub reserve_tokens: Option<usize>,
    pub keep_recent_tokens: Option<usize>,
    pub no_auto_compact: bool,
    pub profile: ToolPolicy,
    pub tool_strict: bool,
    pub yolo: bool,
    pub skills: Vec<PathBuf>,
    pub no_skills: bool,
    pub mcp_path: Option<PathBuf>,
    pub searxng_url: Option<String>,
    pub crawl4ai_url: Option<String>,
    pub crawl4ai_token: Option<String>,
    pub allow_local_fetch: bool,
    pub no_session: bool,
    pub session_dir: Option<PathBuf>,
    pub request: RequestOptions,
}

/// The web tool configuration: the provider endpoints and the local-address
/// escape hatch. Built once at startup, then threaded into the session next
/// to `root_dir`.
#[derive(Debug, Clone, Default)]
pub struct WebConfig {
    /// The SearXNG base URL, when web search is configured.
    pub searxng_url: Option<Url>,

    /// The Crawl4AI base URL, when the fetch fallback is configured.
    pub crawl4ai_url: Option<Url>,

    /// The bearer token for Crawl4AI requests.
    pub crawl4ai_token: Option<String>,

    /// Whether web requests may target local or private addresses.
    pub allow_local_fetch: bool,
}

impl From<&CliOptions> for Overrides {
    fn from(cli: &CliOptions) -> Self {
        Self {
            provider_url: cli.provider_url.as_ref().map(Url::to_string),
            api_key: cli.api_key.clone(),
            read_timeout: cli.read_timeout,
            model: cli.model.clone(),
            show_reasoning: cli.show_reasoning,
            show_summary: cli.show_summary,
            context_window: cli.context_window,
            reserve_tokens: cli.reserve_tokens,
            keep_recent_tokens: cli.keep_recent_tokens,
            no_auto_compact: cli.no_auto_compact,
            profile: cli.profile,
            tool_strict: cli.tool_strict,
            yolo: cli.yolo,
            // An explicit `--skills` replaces the file's list.
            skills: (!cli.skills.is_empty()).then(|| cli.skills.clone()),
            no_skills: cli.no_skills,
            mcp: cli.mcp.clone(),
            searxng_url: cli.searxng_url.clone(),
            crawl4ai_url: cli.crawl4ai_url.clone(),
            crawl4ai_token: cli.crawl4ai_token.clone(),
            allow_local_fetch: cli.allow_local_fetch,
            no_session: cli.no_session,
            session_dir: cli.session_dir.clone(),
            request: cli.request.clone(),
        }
    }
}

impl Overrides {
    /// Merge two sources: a field set by `self` (the CLI) wins over the same
    /// field set by `other` (the file).
    pub fn merge(self, other: Self) -> Self {
        Self {
            provider_url: self.provider_url.or(other.provider_url),
            api_key: self.api_key.or(other.api_key),
            read_timeout: self.read_timeout.or(other.read_timeout),
            model: self.model.or(other.model),
            show_reasoning: self.show_reasoning.or(other.show_reasoning),
            show_summary: self.show_summary.or(other.show_summary),
            context_window: self.context_window.or(other.context_window),
            reserve_tokens: self.reserve_tokens.or(other.reserve_tokens),
            keep_recent_tokens: self.keep_recent_tokens.or(other.keep_recent_tokens),
            no_auto_compact: self.no_auto_compact.or(other.no_auto_compact),
            profile: self.profile.or(other.profile),
            tool_strict: self.tool_strict.or(other.tool_strict),
            yolo: self.yolo.or(other.yolo),
            skills: self.skills.or(other.skills),
            no_skills: self.no_skills.or(other.no_skills),
            mcp: self.mcp.or(other.mcp),
            searxng_url: self.searxng_url.or(other.searxng_url),
            crawl4ai_url: self.crawl4ai_url.or(other.crawl4ai_url),
            crawl4ai_token: self.crawl4ai_token.or(other.crawl4ai_token),
            allow_local_fetch: self.allow_local_fetch.or(other.allow_local_fetch),
            no_session: self.no_session.or(other.no_session),
            session_dir: self.session_dir.or(other.session_dir),
            request: RequestOptions {
                temperature: self.request.temperature.or(other.request.temperature),
                top_p: self.request.top_p.or(other.request.top_p),
                top_k: self.request.top_k.or(other.request.top_k),
                min_p: self.request.min_p.or(other.request.min_p),
                seed: self.request.seed.or(other.request.seed),
                reasoning_effort: self
                    .request
                    .reasoning_effort
                    .or(other.request.reasoning_effort),
                max_tokens: self.request.max_tokens.or(other.request.max_tokens),
            },
        }
    }

    /// The effective settings: the built-in defaults fill what neither
    /// source set.
    pub fn resolve(self) -> anyhow::Result<Configuration> {
        let provider_url = match &self.provider_url {
            Some(raw) => Url::parse(raw).with_context(|| {
                format!("provider_url / --provider-url: '{raw}' is not a valid URL")
            })?,
            None => {
                Url::parse(DEFAULT_PROVIDER_URL).context("the default provider URL is invalid")?
            }
        };
        Ok(Configuration {
            provider_url,
            api_key: self.api_key,
            read_timeout: self.read_timeout.unwrap_or(DEFAULT_READ_TIMEOUT_SECS),
            model: self.model,
            show_reasoning: self.show_reasoning.unwrap_or(false),
            show_summary: self.show_summary.unwrap_or(false),
            context_window: self.context_window,
            reserve_tokens: self.reserve_tokens,
            keep_recent_tokens: self.keep_recent_tokens,
            no_auto_compact: self.no_auto_compact.unwrap_or(false),
            profile: self.profile.unwrap_or(ToolPolicy::Full),
            tool_strict: self.tool_strict.unwrap_or(false),
            yolo: self.yolo.unwrap_or(false),
            skills: self.skills.unwrap_or_default(),
            no_skills: self.no_skills.unwrap_or(false),
            mcp_path: self.mcp,
            searxng_url: self.searxng_url,
            crawl4ai_url: self.crawl4ai_url,
            crawl4ai_token: self.crawl4ai_token,
            allow_local_fetch: self.allow_local_fetch.unwrap_or(false),
            no_session: self.no_session.unwrap_or(false),
            session_dir: self.session_dir,
            request: self.request,
        })
    }
}

impl WebConfig {
    /// Validate the base URLs once: an invalid endpoint fails at startup, not
    /// at the first tool call.
    pub fn from_configuration(configuration: &Configuration) -> anyhow::Result<Self> {
        let searxng_url = configuration
            .searxng_url
            .as_deref()
            .map(|raw| normalize_base_url(raw, "--searxng-url", "SEARXNG_BASE_URL"))
            .transpose()?;
        let crawl4ai_url = configuration
            .crawl4ai_url
            .as_deref()
            .map(|raw| normalize_base_url(raw, "--crawl4ai-url", "CRAWL4AI_BASE_URL"))
            .transpose()?;
        Ok(Self {
            searxng_url,
            crawl4ai_url,
            crawl4ai_token: configuration.crawl4ai_token.clone(),
            allow_local_fetch: configuration.allow_local_fetch,
        })
    }
}

/// The config file path: `--config` / `CLANKER_CONFIG`, else
/// `$XDG_CONFIG_HOME/clanker/config.toml`, else `$HOME/.config/clanker/config.toml`.
/// `None` when no source names a home directory.
pub fn config_path(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return Some(path.to_path_buf());
    }
    let config_home = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|home| home.join(".config")))?;
    Some(config_home.join("clanker").join("config.toml"))
}

/// Load the config file. A missing file is an empty config; a file that
/// exists but does not parse, or that names an unknown key, is a hard error
/// naming the path. Paths the file names (`skills`, `mcp`, `session_dir`)
/// resolve inside it: `~` is the home directory, a relative path is the file's
/// own directory.
pub fn load(explicit: Option<&Path>) -> anyhow::Result<Overrides> {
    let Some(path) = config_path(explicit) else {
        return Ok(Overrides::default());
    };
    let mut overrides = match std::fs::read_to_string(&path) {
        Ok(text) => toml::from_str(&text)
            .with_context(|| format!("Fail to parse the config file {}", path.display()))?,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Overrides::default(),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("Fail to read the config file {}", path.display()));
        }
    };
    let base = path.parent().unwrap_or(Path::new("."));
    if let Some(skills) = overrides.skills.as_mut() {
        for skill in skills {
            *skill = expand_config_path(skill, base);
        }
    }
    if let Some(mcp) = overrides.mcp.as_mut() {
        *mcp = expand_config_path(mcp, base);
    }
    if let Some(dir) = overrides.session_dir.as_mut() {
        *dir = expand_config_path(dir, base);
    }
    // The default `mcp.json` beside the config file is silent when missing;
    // only an explicit path that is missing warns, at boot.
    if overrides.mcp.is_none() {
        let default = default_mcp_path(&path);
        overrides.mcp = default.exists().then_some(default);
    }
    Ok(overrides)
}

/// The default MCP config path: `mcp.json` beside the config file.
pub fn default_mcp_path(config_file: &Path) -> PathBuf {
    config_file.with_file_name("mcp.json")
}

/// The compaction defaults for a context window, with the configuration
/// overrides applied.
pub fn resolve_settings(
    context_window: usize,
    configuration: &Configuration,
) -> CompactionSettings {
    let mut settings = CompactionSettings::for_context_window(context_window);
    settings.auto = !configuration.no_auto_compact;
    if let Some(tokens) = configuration.reserve_tokens {
        settings.reserve_tokens = tokens;
    }
    if let Some(tokens) = configuration.keep_recent_tokens {
        settings.keep_recent_tokens = tokens;
    }
    settings
}

/// The compaction settings of the session: the context window, from the
/// configuration or the provider's `/props`, then `resolve_settings`.
pub async fn compaction_settings(
    client: &LlamaCppClient,
    configuration: &Configuration,
) -> anyhow::Result<CompactionSettings> {
    let context_window = match configuration.context_window {
        Some(tokens) => tokens,
        None => {
            let props = client
                .props()
                .await
                .context("Fail to read the context window from /props, use --context-window")?;
            usize::try_from(props.default_generation_settings.n_ctx)?
        }
    };
    let settings = resolve_settings(context_window, configuration);
    debug!("Compaction settings: {settings:?}");
    Ok(settings)
}

fn normalize_base_url(raw: &str, flag: &str, env: &str) -> anyhow::Result<Url> {
    let mut url =
        Url::parse(raw).with_context(|| format!("{flag} / {env}: '{raw}' is not a valid URL"))?;
    if !matches!(url.scheme(), "http" | "https") {
        anyhow::bail!(
            "{flag} / {env}: '{raw}' must be an HTTP(S) URL, got scheme '{}'",
            url.scheme()
        );
    }
    if !url.username().is_empty() || url.password().is_some() {
        anyhow::bail!("{flag} / {env}: '{raw}' must not carry userinfo (user:pass@)");
    }
    url.set_query(None);
    url.set_fragment(None);
    let path = url.path().trim_end_matches('/').to_owned();
    url.set_path(&path);
    Ok(url)
}

/// One skill path of the config file: `~` is the home directory, a relative
/// path is relative to the file's directory.
fn expand_config_path(path: &Path, base: &Path) -> PathBuf {
    if let Ok(rest) = path.strip_prefix("~")
        && let Some(home) = std::env::home_dir()
    {
        return home.join(rest);
    }
    if path.is_relative() {
        base.join(path.strip_prefix(".").unwrap_or(path))
    } else {
        path.to_path_buf()
    }
}
