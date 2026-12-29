//! Project trust: a per-directory decision that gates the project-local
//! resources a session loads at boot. The decisions live in `trust.json`
//! beside the config file, in the user's config directory, so a project can
//! never grant itself trust.
//!
//! A directory needs a decision only when it holds resources that execute
//! code or steer the model: `.mcp.json` spawns servers as subprocesses, the
//! skills directories inject instructions into the system prompt. `AGENTS.md`
//! is context, not a resource, and never triggers a decision.
//!
//! [`decide`] is the resolution order itself, pure so the binary and the tests
//! share it: the CLI flag wins, then the nearest saved decision, then the
//! trigger test.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Context;

/// The project-local resources that require a trust decision, relative to the
/// project root.
const TRUST_REQUIRING: [&str; 3] = [".mcp.json", ".clanker/skills", ".agents/skills"];

/// What the trust resolution lands on: the session loads the project
/// resources, keeps them out, or a terminal must ask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrustDecision {
    /// Load the project resources.
    Trusted,
    /// Keep them out.
    Untrusted,
    /// The directory holds trust-requiring resources and no decision exists:
    /// a terminal asks, a headless run fails closed.
    Ask,
}

/// One saved decision: the directory the entry names and the decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustEntry {
    /// The canonicalized directory the entry names.
    pub path: PathBuf,
    /// The decision saved for it.
    pub decision: bool,
}

type Decisions = BTreeMap<String, bool>;

/// The saved trust decisions: a JSON map of a canonicalized absolute path to
/// the decision, in `trust.json` beside the config file. A store built
/// without a config file reads empty and refuses to save.
#[derive(Debug, Clone, Default)]
pub struct TrustStore {
    path: Option<PathBuf>,
}

impl TrustStore {
    /// The store beside `config_file`: `trust.json` in the same directory.
    /// `None` builds an inert store: every read is empty, every save fails.
    pub fn new(config_file: Option<&Path>) -> Self {
        TrustStore {
            path: config_file.map(|file| file.with_file_name("trust.json")),
        }
    }

    /// The nearest saved decision for `cwd`: the entry for `cwd`, or, walking
    /// up, the closest ancestor with one.
    pub fn get(&self, cwd: &Path) -> Option<bool> {
        self.entry(cwd).map(|entry| entry.decision)
    }

    /// The nearest saved entry for `cwd`, with the directory the entry names.
    pub fn entry(&self, cwd: &Path) -> Option<TrustEntry> {
        let path = self.path.as_ref()?;
        let decisions = read_store(path).ok()?;
        let mut current = canonicalize(cwd)?;
        loop {
            let key = current.to_string_lossy();
            if let Some(decision) = decisions.get(key.as_ref()) {
                return Some(TrustEntry {
                    path: current,
                    decision: *decision,
                });
            }
            current = current.parent()?.to_path_buf();
        }
    }

    /// Save `decision` for `path`, replacing any earlier entry for it.
    pub fn set(&self, path: &Path, decision: bool) -> anyhow::Result<()> {
        let file = self
            .path
            .as_ref()
            .context("no config file names a directory, so no trust decision can be saved")?;
        let key =
            canonicalize(path).context("the path to save a trust decision for does not exist")?;
        let mut decisions = match std::fs::read_to_string(file) {
            Ok(text) => serde_json::from_str(&text).with_context(|| {
                format!(
                    "the trust store {} is not a map of path to boolean",
                    file.display()
                )
            })?,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Decisions::default(),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("fail to read the trust store {}", file.display()));
            }
        };
        decisions.insert(key.to_string_lossy().into_owned(), decision);
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).with_context(|| {
                format!("fail to create the trust store directory {}", dir.display())
            })?;
        }
        let text = format!("{}\n", serde_json::to_string_pretty(&decisions)?);
        std::fs::write(file, text)
            .with_context(|| format!("fail to write the trust store {}", file.display()))
    }
}

/// The trust-requiring resources `cwd` holds, in the declaration order of
/// [`TRUST_REQUIRING`].
pub fn trust_requiring_paths(cwd: &Path) -> Vec<&'static str> {
    TRUST_REQUIRING
        .iter()
        .copied()
        .filter(|rel| cwd.join(rel).exists())
        .collect()
}

/// Whether `cwd` holds a resource that requires a trust decision.
pub fn has_trust_requiring_resources(cwd: &Path) -> bool {
    !trust_requiring_paths(cwd).is_empty()
}

/// The resolution order: the CLI flag wins, then the nearest saved decision —
/// a saved "no" stays "no" even where nothing triggers — then a directory
/// with no trust-requiring resources is trusted without asking. Only a
/// directory that holds them and has no saved decision asks.
pub fn decide(flag: Option<bool>, saved: Option<bool>, has_triggers: bool) -> TrustDecision {
    match flag.or(saved) {
        Some(true) => TrustDecision::Trusted,
        Some(false) => TrustDecision::Untrusted,
        None if has_triggers => TrustDecision::Ask,
        None => TrustDecision::Trusted,
    }
}

fn read_store(path: &Path) -> anyhow::Result<Decisions> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("fail to read the trust store {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| {
        format!(
            "the trust store {} is not a map of path to boolean",
            path.display()
        )
    })
}

/// The absolute, symlink-free form of `path`, for the store keys.
fn canonicalize(path: &Path) -> Option<PathBuf> {
    std::fs::canonicalize(path).ok()
}
