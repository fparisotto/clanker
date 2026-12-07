//! CLI plumbing of the `clanker` binary: the option group the flags fill, the
//! chat inputs the loop intercepts, and the choices the flags resolve into
//! provider settings.

use crate::llamacpp_client::LlamaCppClient;
use crate::{
    compaction::CompactionSettings,
    llamacpp_client::{Model, ModelsResponse, RequestOptions},
};
use anyhow::Context;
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

    /// Read-only session: only read_file, list_dir and grep are permitted.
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

    #[command(flatten)]
    pub request: RequestOptions,
}

/// A chat input the loop intercepts instead of sending to the model.
#[derive(Debug, PartialEq, Eq)]
pub enum Slash {
    /// Optional focus text: `/compact` or `/compact focus`.
    Compact(Option<String>),
    Dump,
}

/// The remainder of `/compact` must be empty or whitespace-prefixed, so
/// `/compactor` goes to the model as text.
pub fn parse_slash_command(input: &str) -> Option<Slash> {
    if input == "/dump" {
        return Some(Slash::Dump);
    }
    match input.strip_prefix("/compact") {
        Some(rest) if rest.is_empty() || rest.starts_with(char::is_whitespace) => Some(
            Slash::Compact((!rest.trim().is_empty()).then(|| rest.trim().to_owned())),
        ),
        _ => None,
    }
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
