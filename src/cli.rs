//! CLI plumbing of the `clanker` binary: the option group the flags fill, the
//! chat inputs the loop intercepts, and the choices the flags resolve into
//! provider settings.

use crate::llamacpp_client::LlamaCppClient;
use crate::skills::Skill;
use crate::{
    compaction::CompactionSettings,
    llamacpp_client::{Model, ModelsResponse, RequestOptions},
};
use anyhow::Context;
use std::path::PathBuf;
use tracing::debug;

// No doc comment here: clap applies a flattened `Args` struct's doc comment as
// the parent command's about.
#[derive(Debug, clap::Args, Clone)]
pub struct Options {
    /// Model id, defaults to the first model of the provider.
    #[arg(long)]
    pub model: Option<String>,

    /// Stream the reasoning block of models that produce one.
    #[arg(long, default_value = "false")]
    pub show_reasoning: bool,

    /// Print per-call token lines and a session token report.
    #[arg(long, default_value = "false")]
    pub show_summary: bool,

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
    #[arg(long, default_value = "false")]
    pub no_auto_compact: bool,

    /// Read-only session: only read_file, list_dir, grep and codemode are permitted.
    #[arg(long, default_value = "false", env = "CLANKER_READ_ONLY")]
    pub read_only: bool,

    /// Advertise the strict tool schemas and ask the server to build a grammar
    /// from them. Turn it on only for an engine you measured against them.
    #[arg(long, default_value = "false", env = "CLANKER_TOOL_STRICT")]
    pub tool_strict: bool,

    /// Run bash commands without asking the user first. Off by default: a
    /// session that does not ask for it asks the user about every command.
    #[arg(long, default_value = "false", env = "CLANKER_YOLO")]
    pub yolo: bool,

    /// Load skills from this path, repeatable. A path may be a skills
    /// directory or a single .md file.
    #[arg(long = "skills", value_name = "PATH")]
    pub skills: Vec<PathBuf>,

    /// Do not scan the project and user skill directories; --skills paths
    /// still load.
    #[arg(long, default_value = "false", env = "CLANKER_NO_SKILLS")]
    pub no_skills: bool,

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
    #[arg(long, default_value = "false", env = "CLANKER_ALLOW_LOCAL_FETCH")]
    pub allow_local_fetch: bool,

    #[command(flatten)]
    pub request: RequestOptions,
}

/// A chat input the loop intercepts instead of sending to the model.
#[derive(Debug, PartialEq, Eq)]
pub enum Slash {
    /// Optional focus text: `/compact` or `/compact focus`.
    Compact(Option<String>),
    Dump,
    /// A skill invocation: `/skill:name args`. An empty name (`/skill:`)
    /// passes through as text, like `/compactor`.
    Skill {
        name: String,
        args: Option<String>,
    },
    /// The loaded skills and the warnings.
    Skills,
    /// Clear the web-taint flag: bash approvals follow the session mode again.
    Untaint,
}

/// The remainder of `/compact` must be empty or whitespace-prefixed, so
/// `/compactor` goes to the model as text.
pub fn parse_slash_command(input: &str) -> Option<Slash> {
    if input == "/dump" {
        return Some(Slash::Dump);
    }
    if input == "/skills" {
        return Some(Slash::Skills);
    }
    if input == "/untaint" {
        return Some(Slash::Untaint);
    }
    match input.strip_prefix("/compact") {
        Some(rest) if rest.is_empty() || rest.starts_with(char::is_whitespace) => Some(
            Slash::Compact((!rest.trim().is_empty()).then(|| rest.trim().to_owned())),
        ),
        _ => None,
    }
    .or_else(|| parse_skill_command(input))
}

/// `/skill:name args`: the name is the text up to the first space after
/// `/skill:`, the rest is `args`. `/skill:` alone has an empty name and is
/// not a command, it passes through as text.
fn parse_skill_command(input: &str) -> Option<Slash> {
    let rest = input.strip_prefix("/skill:")?;
    let (name, args) = match rest.find(char::is_whitespace) {
        Some(index) => (&rest[..index], rest[index..].trim()),
        None => (rest, ""),
    };
    if name.is_empty() {
        return None;
    }
    Some(Slash::Skill {
        name: name.to_owned(),
        args: (!args.is_empty()).then(|| args.to_owned()),
    })
}

/// Expand `/skill:name args` into the skill block and the args. The caller
/// has already resolved the name with `skill_by_name`, so the expander only
/// builds: it reads the skill file, strips its frontmatter, and wraps the
/// body in the `<skill>` block whose `location` attribute names the file.
/// The attribute values are escaped: a path containing `"` must not be able
/// to close the attribute.
pub async fn expand_skill_command(
    skill: &Skill,
    name: &str,
    args: Option<&str>,
) -> anyhow::Result<String> {
    let content = tokio::fs::read_to_string(&skill.file_path)
        .await
        .map_err(|err| anyhow::anyhow!("{}: {err}", skill.file_path.display()))?;
    let body = strip_frontmatter(&content).trim();
    let location = escape_attr(&skill.file_path.display().to_string());
    let name = escape_attr(name);
    let block = format!(
        "<skill name=\"{name}\" location=\"{location}\">\nReferences are relative to {}.\n\n{body}\n</skill>",
        skill.base_dir.display()
    );
    Ok(match args {
        Some(args) => format!("{block}\n\n{args}"),
        None => block,
    })
}

/// The text after the closing `---` of the frontmatter. A file without one
/// keeps its whole text.
fn strip_frontmatter(content: &str) -> &str {
    // Byte offsets into the original string: `str::lines()` drops `\r` and
    // counts one byte short per CRLF line, which would leak the fence into
    // the body.
    let is_fence = |line: &str| line.trim_end_matches(['\n', '\r']).trim_end() == "---";
    let mut lines = content.split_inclusive('\n');
    let open = lines.next().unwrap_or("");
    if !is_fence(open) {
        return content.strip_prefix('\u{feff}').unwrap_or(content);
    }
    let mut offset = open.len();
    let mut end = None;
    for line in lines.by_ref() {
        offset += line.len();
        if is_fence(line) {
            end = Some(offset);
            break;
        }
    }
    let Some(end) = end else {
        // No closing fence: the frontmatter never ended, keep the whole file.
        return content;
    };
    // The body starts after the closing fence line and keeps its inner shape;
    // `trim()` at the call site cuts the blank line the fence leaves behind,
    // not the structure of the instructions.
    content[end..]
        .strip_prefix('\u{feff}')
        .unwrap_or(&content[end..])
}

/// Escape the attribute value of the `<skill>` block: `&` first, then `"`
/// and `<`, so an injected entity cannot smuggle a quote through.
fn escape_attr(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// The model to run: the requested id, or the provider's first model.
pub fn pick_model(models: &ModelsResponse, target: Option<&str>) -> anyhow::Result<Model> {
    let result = match target {
        Some(target) => models.data.iter().find(|e| e.id == target),
        None => models.data.first(),
    };
    let model = result.map(|e| e.to_owned()).context("Model not found")?;
    Ok(model)
}

/// The compaction defaults for a context window, with the CLI overrides applied.
pub fn resolve_settings(context_window: usize, options: &Options) -> CompactionSettings {
    let mut settings = CompactionSettings::for_context_window(context_window);
    settings.auto = !options.no_auto_compact;
    if let Some(tokens) = options.reserve_tokens {
        settings.reserve_tokens = tokens;
    }
    if let Some(tokens) = options.keep_recent_tokens {
        settings.keep_recent_tokens = tokens;
    }
    settings
}

pub async fn compaction_settings(
    client: &LlamaCppClient,
    options: &Options,
) -> anyhow::Result<CompactionSettings> {
    let context_window = match options.context_window {
        Some(tokens) => tokens,
        None => {
            let props = client
                .props()
                .await
                .context("Fail to read the context window from /props, use --context-window")?;
            usize::try_from(props.default_generation_settings.n_ctx)?
        }
    };
    let settings = resolve_settings(context_window, options);
    debug!("Compaction settings: {settings:?}");
    Ok(settings)
}
