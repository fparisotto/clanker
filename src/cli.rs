//! CLI plumbing of the `clanker` binary: the option group the flags fill.
//! `crate::config` layers these flags over the config file and resolves the
//! effective settings.

use std::path::PathBuf;

use crate::llamacpp_client::RequestOptions;
use crate::tools::ToolPolicy;

use reqwest::Url;
// No doc comment here: clap applies a flattened `Args` struct's doc comment as
// the parent command's about.
//
// A boolean flag is `Option<bool>` with `num_args = 0..=1`, a missing value of
// `true`, and `require_equals`: `SetTrue` cannot express absence, and without
// `require_equals` a bare `--flag` before a subcommand would swallow the
// subcommand as its value. `None` means neither the flag nor its env variable
// was given, so the config file can fill it.
//
// `trust` and `no_trust` are the exception: mutually exclusive presence
// toggles with no config-file counterpart. The caller maps their absence to
// `None`, and `SetTrue` takes no value, so a bare flag cannot swallow the
// subcommand.
#[derive(Debug, clap::Args, Clone)]
pub struct CliOptions {
    /// Base URL of the OpenAI-compatible inference server.
    #[arg(long, value_name = "URL", env = "CLANKER_PROVIDER_URL")]
    pub provider_url: Option<Url>,

    /// Bearer token for providers that require one.
    #[arg(long, env = "CLANKER_PROVIDER_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,

    /// Read timeout of a provider request, in seconds. Applies between
    /// response chunks; the compaction call gets at least 1200 s.
    #[arg(long, value_name = "SECONDS")]
    pub read_timeout: Option<u64>,

    /// Model id, defaults to the first model of the provider.
    #[arg(long)]
    pub model: Option<String>,

    /// Stream the reasoning block of models that produce one.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true
    )]
    pub show_reasoning: Option<bool>,

    /// Print per-call token lines and a session token report.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true
    )]
    pub show_summary: Option<bool>,

    /// Context window in tokens, read from /props when unset.
    #[arg(long)]
    pub context_window: Option<usize>,

    /// Tokens kept free of the context window for the answer.
    #[arg(long)]
    pub reserve_tokens: Option<usize>,

    /// Newest tokens kept verbatim when compacting.
    #[arg(long)]
    pub keep_recent_tokens: Option<usize>,

    /// Never compact automatically; use /compact by hand.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true
    )]
    pub no_auto_compact: Option<bool>,

    /// The tool profile of the session: full carries every tool, read-only
    /// drops write_file, edit_file and bash, offline drops the web tools.
    #[arg(long, env = "CLANKER_PROFILE")]
    pub profile: Option<ToolPolicy>,

    /// Advertise the strict tool schemas and ask the server to build a grammar
    /// from them. Turn it on only for an engine you measured against them.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true,
        env = "CLANKER_TOOL_STRICT"
    )]
    pub tool_strict: Option<bool>,

    /// Run bash commands without asking the user first. Off by default: a
    /// session that does not ask for it asks the user about every command.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true,
        env = "CLANKER_YOLO"
    )]
    pub yolo: Option<bool>,

    /// Load skills from this path, repeatable. A path may be a skills
    /// directory or a single .md file.
    #[arg(long = "skills", value_name = "PATH")]
    pub skills: Vec<PathBuf>,

    /// Do not scan the project and user skill directories; --skills paths
    /// still load.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true,
        env = "CLANKER_NO_SKILLS"
    )]
    pub no_skills: Option<bool>,

    /// Trust the project-local resources of the working directory for this
    /// run: `.mcp.json` and the project skills directories load without the
    /// startup question. Nothing is saved.
    #[arg(long, action = clap::ArgAction::SetTrue, conflicts_with = "no_trust")]
    pub trust: bool,

    /// Ignore the project-local resources of the working directory for this
    /// run, without the startup question.
    #[arg(long, action = clap::ArgAction::SetTrue, conflicts_with = "trust")]
    pub no_trust: bool,

    /// Path of the MCP server config (mcp.json by default).
    #[arg(long, value_name = "PATH", env = "CLANKER_MCP_CONFIG")]
    pub mcp: Option<PathBuf>,

    /// Base URL of a SearXNG instance for web_search, e.g. https://searx.example.
    #[arg(long, value_name = "URL", env = "SEARXNG_BASE_URL")]
    pub searxng_url: Option<String>,

    /// Base URL of a Crawl4AI instance the web_fetch quality gate falls back to.
    #[arg(long, value_name = "URL", env = "CRAWL4AI_BASE_URL")]
    pub crawl4ai_url: Option<String>,

    /// Bearer token of the Crawl4AI instance, when it wants one.
    #[arg(
        long,
        value_name = "TOKEN",
        env = "CRAWL4AI_API_TOKEN",
        hide_env_values = true
    )]
    pub crawl4ai_token: Option<String>,

    /// Let the web tools fetch local and private addresses, for a self-hosted
    /// SearXNG or Crawl4AI on localhost.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true,
        env = "CLANKER_ALLOW_LOCAL_FETCH"
    )]
    pub allow_local_fetch: Option<bool>,

    /// Do not write the session to disk: the conversation lives in this process
    /// only.
    #[arg(
        long,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true",
        require_equals = true,
        env = "CLANKER_NO_SESSION"
    )]
    pub no_session: Option<bool>,

    /// Root of the session files, overriding
    /// $XDG_DATA_HOME/clanker/sessions.
    #[arg(long, value_name = "PATH", env = "CLANKER_SESSION_DIR")]
    pub session_dir: Option<PathBuf>,

    /// The sampling flags, flattened into the command.
    #[command(flatten)]
    pub request: RequestOptions,
}

// No doc comment here, for the reason above: clap applies a flattened `Args`
// struct's doc comment as the parent command's about.
//
// These three name one session for one run, so they are CLI-only and not part of
// `Overrides`: a config file that said `continue = true` would reopen a session
// the user never asked for.
//
// `--continue` is spelled `cont` because `continue` is a Rust keyword.
#[derive(Debug, clap::Args, Clone)]
pub struct SessionOptions {
    /// Open the newest session of the current directory instead of starting a
    /// new one.
    #[arg(
        long = "continue",
        short = 'c',
        action = clap::ArgAction::SetTrue,
        conflicts_with = "session"
    )]
    pub cont: bool,

    /// Open the session whose id this names. A prefix is accepted when exactly
    /// one session matches.
    #[arg(long, value_name = "ID")]
    pub session: Option<String>,

    /// Name of a new session.
    #[arg(long, short = 'n', value_name = "NAME", conflicts_with_all = ["cont", "session"])]
    pub name: Option<String>,
}
