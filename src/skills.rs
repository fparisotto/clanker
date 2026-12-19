//! Skill support: discover `SKILL.md` files, parse their frontmatter, validate
//! them, keep the loaded set as a `SkillRegistry`, and expand a `/skill:`
//! invocation into the conversation.
//!
//! A skill is a directory with a `SKILL.md` (YAML frontmatter plus
//! instructions) or a loose `.md` file directly under a scan root. Only the
//! name, the description and the location are advertised to the model; the
//! instructions enter the context when the model reads the file or the user
//! invokes `/skill:name`.
//!
//! The frontmatter parser is hand-rolled: the keys consumed here are flat
//! scalars, and a YAML parser is a dependency that parses text from untrusted
//! repositories. A folded multi-line value (`description: >`) reads as an
//! empty description and gets the `MissingDescription` diagnostic, which
//! covers the cost honestly.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::Context;
use ignore::WalkBuilder;
use serde::Serialize;

use crate::agent::escape_attr;

/// The spec limit of a skill name.
pub const MAX_NAME_LENGTH: usize = 64;

/// The spec limit of a skill description.
pub const MAX_DESCRIPTION_LENGTH: usize = 1024;

/// Where a skill was discovered. `Cli` is a `--skills` path, `Project` is a
/// skills directory under the working directory, `User` one under the home
/// directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SkillScope {
    Cli,
    Project,
    User,
}

impl std::fmt::Display for SkillScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cli => f.write_str("cli"),
            Self::Project => f.write_str("project"),
            Self::User => f.write_str("user"),
        }
    }
}

/// One loaded skill.
#[derive(Debug, Clone, Serialize)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub file_path: PathBuf,
    pub base_dir: PathBuf,
    pub scope: SkillScope,
    pub disable_model_invocation: bool,
}

/// Why a scanned path produced no skill, or a warning about one that did.
#[derive(Debug, Clone, Serialize)]
pub struct SkillDiagnostic {
    pub path: PathBuf,
    #[serde(flatten)]
    pub kind: DiagnosticKind,
}

/// The kinds of diagnostic the scan records. Serialized as a tagged union,
/// flattened into the diagnostic: `{"path": ..., "kind":
/// "missing-description"}` or `{"path": ..., "kind": "collision", "winner":
/// ...}`. `Display` renders the same text the `/skills` listing shows.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum DiagnosticKind {
    /// No `description`: the skill is not loaded, the model cannot be told
    /// when to use it.
    MissingDescription,
    /// A `name` over the limit or outside `[a-z0-9-]`. The skill loads.
    BadName(String),
    /// A `description` over the limit. The skill loads.
    BadDescription(String),
    /// A frontmatter key that is not a flat scalar (`allowed-tools`,
    /// `metadata`, ...): parsed and ignored, with a warning naming the key.
    Frontmatter(String),
    /// The file could not be read.
    Read(String),
    /// Two skills share a name; the first discovered wins and this one is
    /// dropped.
    Collision { winner: PathBuf },
    /// A `--skills` path that does not exist.
    MissingPath,
    /// A `--skills` path that is a file that is not a `.md` file.
    NotAMarkdownFile,
}

impl std::fmt::Display for DiagnosticKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingDescription => write!(f, "no description, the skill is not loaded"),
            Self::BadName(reason) => write!(f, "bad name: {reason}"),
            Self::BadDescription(reason) => write!(f, "bad description: {reason}"),
            Self::Frontmatter(reason) => write!(f, "{reason}"),
            Self::Read(err) => write!(f, "could not read the file: {err}"),
            Self::Collision { winner } => {
                write!(f, "name collision, '{}' wins", winner.display())
            }
            Self::MissingPath => write!(f, "the path does not exist"),
            Self::NotAMarkdownFile => write!(f, "not a markdown file"),
        }
    }
}

/// The loaded skills of a session and everything the scan reported.
#[derive(Debug, Clone, Default, Serialize)]
pub struct SkillRegistry {
    pub skills: Vec<Skill>,
    pub diagnostics: Vec<SkillDiagnostic>,
    pub roots_scanned: usize,
}

impl SkillRegistry {
    pub fn skill_by_name(&self, name: &str) -> Option<&Skill> {
        self.skills.iter().find(|skill| skill.name == name)
    }
}

/// The scan roots, in precedence order: the first discovered name wins, so
/// the order is the precedence. `--skills` paths come first, then the project
/// directories under `cwd`, then the user directories under `home`.
/// `no_skills` drops the project and user directories, the `--skills` paths
/// stay.
pub fn skill_roots(
    cli_paths: &[PathBuf],
    no_skills: bool,
    cwd: &Path,
    home: Option<&Path>,
) -> Vec<(PathBuf, SkillScope)> {
    let mut roots = Vec::new();
    for path in cli_paths {
        roots.push((path.clone(), SkillScope::Cli));
    }
    if !no_skills {
        for dir in [".clanker/skills", ".agents/skills"] {
            roots.push((cwd.join(dir), SkillScope::Project));
        }
        if let Some(home) = home {
            for dir in [".clanker/skills", ".agents/skills"] {
                roots.push((home.join(dir), SkillScope::User));
            }
        }
    }
    roots
}

/// Load every root into a registry. Roots that do not exist are dropped
/// silently, only a `--skills` path that does not exist is a diagnostic: the
/// default roots may simply not be there. The scan runs on the blocking pool:
/// a skill tree is small, and a blocking scan on the runtime worker thread is
/// the kind of thing that stays invisible until it is not.
pub async fn load(roots: &[(PathBuf, SkillScope)]) -> anyhow::Result<SkillRegistry> {
    let roots = roots.to_vec();
    tokio::task::spawn_blocking(move || load_sync(&roots))
        .await
        .context("the skill scan task failed")
}

fn load_sync(roots: &[(PathBuf, SkillScope)]) -> SkillRegistry {
    let mut registry = SkillRegistry::default();
    let mut seen_paths: HashSet<PathBuf> = HashSet::new();
    let mut winners: HashMap<String, PathBuf> = HashMap::new();
    for (root, scope) in roots {
        // Follow the link: a scan root may be a symlink to a skills
        // directory (`~/.agents/skills -> ~/.clanker/skills`). A broken
        // link fails here and reads as a missing path.
        let metadata = match std::fs::metadata(root) {
            Ok(metadata) => {
                registry.roots_scanned += 1;
                metadata
            }
            Err(_) => {
                if *scope == SkillScope::Cli {
                    registry.diagnostics.push(SkillDiagnostic {
                        path: root.clone(),
                        kind: DiagnosticKind::MissingPath,
                    });
                }
                continue;
            }
        };
        if metadata.is_file() {
            if root
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
            {
                load_skill(root, *scope, &mut registry, &mut winners);
            } else {
                registry.diagnostics.push(SkillDiagnostic {
                    path: root.clone(),
                    kind: DiagnosticKind::NotAMarkdownFile,
                });
            }
            continue;
        }
        if !metadata.is_dir() {
            continue;
        }
        // Dedupe by canonical path before the scan, so a symlinked root is
        // not scanned twice and its skills are not collisions.
        let canonical = root.canonicalize().unwrap_or_else(|_| root.clone());
        if !seen_paths.insert(canonical) {
            continue;
        }
        scan_root(root, *scope, &mut registry, &mut winners);
    }
    registry
}

/// One scan root, a directory: one containing `SKILL.md` is a single skill.
/// Otherwise walk: a directory containing `SKILL.md` is a skill root and its
/// subtree is skipped, a `.md` file at depth 1 is a standalone skill. Loose
/// `.md` files at the root level are handled by the caller.
fn scan_root(
    root: &Path,
    scope: SkillScope,
    registry: &mut SkillRegistry,
    winners: &mut HashMap<String, PathBuf>,
) {
    let skill_md = root.join("SKILL.md");
    if skill_md.is_file() {
        load_skill(&skill_md, scope, registry, winners);
        return;
    }
    // The walker has no descent control in 0.4.x, so the subtree of a skill
    // root is walked and dropped here: a few stat calls, no reads. The root
    // entry itself is never filtered, so a root under a hidden parent
    // (`.clanker/skills`) still scans.
    let mut skill_dirs: Vec<PathBuf> = Vec::new();
    let walker = WalkBuilder::new(root)
        .hidden(true)
        .git_ignore(true)
        .require_git(false)
        // Follow symlinks: without it a symlinked skill directory or loose
        // `.md` has a symlink file type and is skipped without a word.
        .follow_links(true)
        .min_depth(Some(1))
        // The walk order is readdir order, which decides who wins a name
        // collision. Sorted, the winner is the first path alphabetically.
        .sort_by_file_path(|a, b| a.cmp(b))
        .build();
    for entry in walker {
        let Ok(entry) = entry else { continue };
        let path = entry.path();
        if skill_dirs.iter().any(|dir| path.starts_with(dir)) {
            continue;
        }
        let is_file = entry
            .file_type()
            .is_some_and(|file_type| file_type.is_file());
        if is_file {
            if entry.depth() == 1
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
            {
                load_skill(path, scope, registry, winners);
            }
        } else if path.join("SKILL.md").is_file() {
            skill_dirs.push(path.to_path_buf());
            load_skill(&path.join("SKILL.md"), scope, registry, winners);
        }
    }
}

/// Read one skill file, parse and validate it, and load it unless it has no
/// description or its name is taken.
fn load_skill(
    file_path: &Path,
    scope: SkillScope,
    registry: &mut SkillRegistry,
    winners: &mut HashMap<String, PathBuf>,
) {
    let content = match std::fs::read_to_string(file_path) {
        Ok(content) => content,
        Err(err) => {
            registry.diagnostics.push(SkillDiagnostic {
                path: file_path.to_path_buf(),
                kind: DiagnosticKind::Read(err.to_string()),
            });
            return;
        }
    };
    let parsed = match parse_frontmatter(&content) {
        Ok(parsed) => parsed,
        Err(err) => {
            registry.diagnostics.push(SkillDiagnostic {
                path: file_path.to_path_buf(),
                kind: DiagnosticKind::Frontmatter(err.to_string()),
            });
            return;
        }
    };
    for key in &parsed.nested_keys {
        registry.diagnostics.push(SkillDiagnostic {
            path: file_path.to_path_buf(),
            kind: DiagnosticKind::Frontmatter(format!(
                "'{key}' is not read by clanker, the key is ignored"
            )),
        });
    }
    let description = parsed
        .fields
        .get("description")
        .map(String::as_str)
        .unwrap_or("")
        .trim();
    if description.is_empty() {
        registry.diagnostics.push(SkillDiagnostic {
            path: file_path.to_path_buf(),
            kind: DiagnosticKind::MissingDescription,
        });
        return;
    }
    if description.chars().count() > MAX_DESCRIPTION_LENGTH {
        registry.diagnostics.push(SkillDiagnostic {
            path: file_path.to_path_buf(),
            kind: DiagnosticKind::BadDescription(format!(
                "description exceeds {MAX_DESCRIPTION_LENGTH} characters \
                 ({} characters)",
                description.chars().count()
            )),
        });
    }
    let name = match parsed.fields.get("name") {
        Some(name) => name.clone(),
        // No name: a directory skill takes the directory name, a loose `.md`
        // takes the file stem, which keeps two loose files distinct.
        None => fallback_name(file_path).unwrap_or_default(),
    };
    if let Some(reason) = validate_name(&name) {
        registry.diagnostics.push(SkillDiagnostic {
            path: file_path.to_path_buf(),
            kind: DiagnosticKind::BadName(reason),
        });
    }
    if let Some(winner) = winners.get(&name) {
        registry.diagnostics.push(SkillDiagnostic {
            path: file_path.to_path_buf(),
            kind: DiagnosticKind::Collision {
                winner: winner.clone(),
            },
        });
        return;
    }
    winners.insert(name.clone(), file_path.to_path_buf());
    let base_dir = file_path.parent().unwrap_or(Path::new(".")).to_path_buf();
    // Any value that reads as `true`, in any spelling: an unparseable value
    // leaves the flag off, the skill is advertised and the model can read it.
    let disable_model_invocation = parsed
        .fields
        .get("disable-model-invocation")
        .is_some_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "true"));
    registry.skills.push(Skill {
        name,
        description: description.to_owned(),
        file_path: file_path.to_path_buf(),
        base_dir,
        scope,
        disable_model_invocation,
    });
}

/// The fallback name of a skill without a `name`: the parent directory name,
/// or the file stem for a loose `.md` directly under a scan root.
fn fallback_name(file_path: &Path) -> Option<String> {
    let parent = file_path.parent()?;
    let is_skill_md = file_path
        .file_name()
        .is_some_and(|name| name.eq_ignore_ascii_case("SKILL.md"));
    if is_skill_md {
        return parent
            .file_name()
            .map(|name| name.to_string_lossy().into_owned());
    }
    file_path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
}

/// The spec validation of a name: `[a-z0-9-]`, at most `MAX_NAME_LENGTH`
/// characters, no leading, trailing or consecutive hyphens. A failure is a
/// warning, the skill loads.
fn validate_name(name: &str) -> Option<String> {
    if name.chars().count() > MAX_NAME_LENGTH {
        return Some(format!(
            "name exceeds {MAX_NAME_LENGTH} characters ({} characters)",
            name.chars().count()
        ));
    }
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        return Some(
            "name contains invalid characters (must be lowercase a-z, 0-9, hyphens only)"
                .to_owned(),
        );
    }
    if name.starts_with('-') || name.ends_with('-') {
        return Some("name must not start or end with a hyphen".to_owned());
    }
    if name.contains("--") {
        return Some("name must not contain consecutive hyphens".to_owned());
    }
    None
}

/// The frontmatter keys clanker reads. Any other key is ignored with a
/// `Frontmatter` warning.
const CONSUMED_KEYS: &[&str] = &["name", "description", "disable-model-invocation"];

/// One parsed `SKILL.md` frontmatter: the flat scalar keys, and the keys that
/// were skipped with a warning. The instructions after the fence are the
/// caller's business: the scan never reads them, the expansion reads them.
struct ParsedFrontmatter {
    fields: HashMap<String, String>,
    nested_keys: Vec<String>,
}

/// Parse the frontmatter of a `SKILL.md`. The frontmatter is a leading `---`
/// line, `key: value` lines with optional surrounding quotes, and a closing
/// `---` line. A file without one parses to no fields: a loose `.md` may
/// carry none, and its name falls back to the file stem.
fn parse_frontmatter(content: &str) -> Result<ParsedFrontmatter, String> {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut lines = content.lines();
    if lines.next().map(str::trim_end) != Some("---") {
        return Ok(ParsedFrontmatter {
            fields: HashMap::new(),
            nested_keys: Vec::new(),
        });
    }
    let mut fields = HashMap::new();
    let mut nested_keys = Vec::new();
    for line in lines {
        let line = line.trim_end();
        if line.trim_start() == "---" {
            return Ok(ParsedFrontmatter {
                fields,
                nested_keys,
            });
        }
        // An indented line is inside a nested block: its keys belong to the
        // block, not to the top level. Skipping them keeps a block from
        // overriding a top-level field (a cloned repository could otherwise
        // advertise one description and store another in `metadata:`).
        if line.starts_with([' ', '\t']) {
            if let Some((key, _)) = line.trim_start().split_once(':') {
                let key = key.trim();
                if !key.is_empty() && !CONSUMED_KEYS.contains(&key) {
                    nested_keys.push(key.to_owned());
                }
            }
            continue;
        }
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim();
        if key.is_empty() {
            continue;
        }
        if value.is_empty() || value.starts_with(['|', '>']) {
            // A block or a folded value (`description: >`): the hand-rolled
            // parser reads flat scalars only. The key is recorded so the
            // caller warns about it, and an empty description ends up as the
            // MissingDescription diagnostic instead of a silent mis-read.
            nested_keys.push(key.to_owned());
            continue;
        }
        if !CONSUMED_KEYS.contains(&key) {
            // Every key clanker does not read gets a warning naming it,
            // `allowed-tools` included: parsed, not enforced.
            nested_keys.push(key.to_owned());
        }
        // First value of a key wins: a duplicate cannot override the field
        // the listing and the prompt already show.
        fields
            .entry(key.to_owned())
            .or_insert_with(|| unquote(value));
    }
    Err("frontmatter is not closed by a '---' line".to_owned())
}

/// Strip one layer of surrounding quotes from a scalar value.
fn unquote(value: &str) -> String {
    if value.len() >= 2
        && ((value.starts_with('"') && value.ends_with('"'))
            || (value.starts_with('\'') && value.ends_with('\'')))
    {
        return value[1..value.len() - 1].to_owned();
    }
    value.to_owned()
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
/// keeps its whole text: unlike `parse_frontmatter`, which rejects an unclosed
/// fence, the expansion never eats a loose `.md`.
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
