//! Session persistence: one append-only JSONL file per session, written as the
//! conversation happens and read back to rebuild a chat history.
//!
//! The file keeps everything the session wrote; the restored history keeps only
//! the tail after the last compaction. The two views diverge on purpose: the
//! file is append-only, so the summarized prefix stays on disk as the record of
//! what was summarized, while the model context drops it.
//!
//! The system prompt is never written. It is built from the current directory,
//! `AGENTS.md`, skills and MCP servers at boot, so replaying a stored one would
//! run a resumed session on a stale prompt and a stale tool list.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use crate::compaction::FileOps;
use crate::llamacpp_client::{ChatMessage, ChatRole};
use crate::tools::ToolPolicy;
use crate::ui::Ui;

use anyhow::Context;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// The session file format version. There is no migration code, because there
/// are no older files: bump it only when a change needs a reader branch, and
/// add the branch at that time.
pub const VERSION: u32 = 1;

/// Which session a process runs: none, a fresh file, the newest file of the
/// directory, or the file an id names.
pub enum Request {
    /// In-memory only, nothing written.
    Off,

    /// A fresh session file.
    New {
        /// Display name, stored as a `name` entry.
        name: Option<String>,
    },

    /// The newest session file of the directory, or a fresh one when the
    /// directory holds none.
    Continue,

    /// The session file whose id the argument names, by prefix.
    Resume(String),
}

/// A session opened from a [`Request`]: the log to append to, and the history
/// the file restores when it already existed.
pub struct Opened {
    /// The log every later message is appended to.
    pub log: SessionLog,

    /// The history the file holds, `None` for a fresh session.
    pub restored: Option<RestoredSession>,
}

/// One line of a session file.
#[derive(Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum Entry {
    /// The header: first line, must parse, or the file is not a session.
    Session {
        version: u32,
        id: Uuid,
        created: DateTime<Utc>,
        cwd: PathBuf,
    },

    /// One model-visible message.
    Message {
        timestamp: DateTime<Utc>,
        message: ChatMessage,
    },

    /// A compaction: the summary message the history was rewritten to, plus the
    /// state the next compaction needs. On restore it clears everything read
    /// before it.
    Summary {
        timestamp: DateTime<Utc>,
        tokens_before: usize,
        summary: String,
        file_ops: FileOps,
        message: ChatMessage,
    },

    /// A display name. The last one wins.
    Name {
        timestamp: DateTime<Utc>,
        name: String,
    },

    /// The session's web-taint state. The last one wins; a file without one is
    /// untainted, which is also the reading of a file written before entries
    /// like this existed.
    Taint {
        timestamp: DateTime<Utc>,
        tainted: bool,
    },
}

/// A session read back from a file: the history to restore and the compaction
/// state the next one needs.
#[derive(Debug)]
pub struct RestoredSession {
    /// The session id, the UUID of its file.
    pub id: Uuid,

    /// The file the session was read from.
    pub path: PathBuf,

    /// When the session was created, from the header.
    pub created: DateTime<Utc>,

    /// The display name, from the last `name` entry.
    pub name: Option<String>,

    /// The messages to append after the freshly built system prompt: the last
    /// summary message plus everything written after it.
    pub messages: Vec<ChatMessage>,

    /// The summary text, so the next compaction merges into it instead of
    /// summarizing the summary message itself.
    pub summary: Option<String>,

    /// The files touched before the last compaction, so the next summary keeps
    /// listing them.
    pub file_ops: FileOps,

    /// The web-taint state: the last `taint` entry, `false` when the file holds
    /// none.
    pub tainted: bool,
}

/// One session of a directory, for the `/sessions` listing.
#[derive(Debug)]
pub struct SessionInfo {
    /// The session id, the file name without the extension.
    pub id: Uuid,

    /// When the session was created.
    pub created: DateTime<Utc>,

    /// The display name, when the file carries one.
    pub name: Option<String>,

    /// The first user message on one line: the listing's label when the session
    /// has no name.
    pub preview: Option<String>,

    /// How many `message` entries the file holds.
    pub messages: usize,
}

/// The append-only log of one running session.
#[derive(Debug)]
pub struct SessionLog {
    /// The working directory of the header.
    cwd: PathBuf,

    /// The open file, `None` until the first entry: opening `chat`, reading the
    /// prompt and exiting leaves no file behind.
    file: Option<File>,

    /// The file path, which is also `<id>.jsonl`.
    path: PathBuf,

    /// The session id.
    id: Uuid,

    /// The header entry, `Some` until the file is written. A resumed session
    /// has none: its header is already on disk and is never rewritten.
    pending_header: bool,

    /// The current display name, buffered until the file exists.
    name: Option<String>,

    /// When the session was created, stamped once so the header and the entries
    /// written with it agree.
    created: DateTime<Utc>,

    /// Set once a write failed: the session keeps running, but nothing more is
    /// written and the error is reported once.
    failed: bool,
}

impl SessionLog {
    /// The log of a fresh session in `dir`, keyed by `cwd`. The file and its
    /// header are written on the first entry.
    pub fn new(dir: &Path, cwd: &Path, name: Option<String>) -> Self {
        let id = Uuid::now_v7();
        Self {
            cwd: cwd.to_path_buf(),
            file: None,
            path: dir.join(format!("{id}.jsonl")),
            id,
            pending_header: true,
            name,
            created: Utc::now(),
            failed: false,
        }
    }

    /// The session id.
    pub fn id(&self) -> Uuid {
        self.id
    }

    /// The file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The current display name.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// True when a write failed: the session keeps running, but the file is no
    /// longer a record of it.
    pub fn failed(&self) -> bool {
        self.failed
    }

    /// Append one model-visible message.
    pub fn append_message(&mut self, message: &ChatMessage) {
        self.write(&Entry::Message {
            timestamp: Utc::now(),
            message: message.clone(),
        });
    }

    /// Append one compaction: the summary message the history was rewritten to,
    /// the raw summary text, and the file lists the next summary must keep.
    pub fn append_summary(
        &mut self,
        tokens_before: usize,
        summary: &str,
        file_ops: &FileOps,
        message: &ChatMessage,
    ) {
        self.write(&Entry::Summary {
            timestamp: Utc::now(),
            tokens_before,
            summary: summary.to_owned(),
            file_ops: file_ops.clone(),
            message: message.clone(),
        });
    }

    /// Append the session's web-taint state: the flag a restored session gets
    /// back, so a resumed session does not lose the provenance question.
    pub fn append_taint(&mut self, tainted: bool) {
        self.write(&Entry::Taint {
            timestamp: Utc::now(),
            tainted,
        });
    }

    /// Name the session. The entry lands with the header when the file does not
    /// exist yet, and as its own line otherwise.
    pub fn set_name(&mut self, name: &str) {
        let name = name.trim();
        if name.is_empty() {
            return;
        }
        self.name = Some(name.to_owned());
        if self.file.is_some() {
            self.write(&Entry::Name {
                timestamp: Utc::now(),
                name: name.to_owned(),
            });
        }
    }

    /// Copy the whole entry list to a new file under a fresh id, and return the
    /// log of the copy. The original keeps running untouched: a copy belongs in
    /// another terminal, not in place of the session that made it. The name is
    /// not passed on, it travels with the copied `name` entries.
    pub fn copy_to(&self, dir: &Path) -> anyhow::Result<SessionLog> {
        let text = std::fs::read_to_string(&self.path)
            .with_context(|| format!("Fail to read the session file {}", self.path.display()))?;
        let mut copy = SessionLog::new(dir, &self.cwd, None);
        copy.write_entries(&text)?;
        Ok(copy)
    }

    fn write(&mut self, entry: &Entry) {
        if self.failed {
            return;
        }
        if let Err(err) = self.write_entry(entry) {
            self.report(err);
        }
    }

    fn write_entry(&mut self, entry: &Entry) -> anyhow::Result<()> {
        self.ensure_file()?;
        let Some(file) = self.file.as_mut() else {
            anyhow::bail!("the session file {} is not open", self.path.display());
        };
        serde_json::to_writer(&mut *file, entry)
            .with_context(|| format!("Fail to encode the entry of {}", self.path.display()))?;
        file.write_all(b"\n")
            .with_context(|| format!("Fail to write to {}", self.path.display()))?;
        file.flush()
            .with_context(|| format!("Fail to flush {}", self.path.display()))
    }

    /// Open the file and write the header, on the first entry of a fresh
    /// session.
    fn ensure_file(&mut self) -> anyhow::Result<()> {
        if self.file.is_some() {
            return Ok(());
        }
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("Fail to create the session directory {}", parent.display())
            })?;
        }
        let mut options = OpenOptions::new();
        options.write(true).append(true);
        if self.pending_header {
            // Exclusive create: the id is generated, so a file that already
            // exists here means a bug, and truncating it would destroy a
            // session.
            options.create(true).create_new(true);
        }
        let mut file = options
            .open(&self.path)
            .with_context(|| format!("Fail to open the session file {}", self.path.display()))?;
        if self.pending_header {
            self.pending_header = false;
            let header = Entry::Session {
                version: VERSION,
                id: self.id,
                created: self.created,
                cwd: self.cwd.clone(),
            };
            write_line(&mut file, &header, &self.path)?;
            // The name is stamped when it was set, not when the file opened:
            // `--name` runs before the first message, and a name that looks
            // newer than the messages it labels reads as a rename.
            if let Some(name) = self.name.clone() {
                write_line(
                    &mut file,
                    &Entry::Name {
                        timestamp: self.created,
                        name,
                    },
                    &self.path,
                )?;
            }
        }
        self.file = Some(file);
        Ok(())
    }

    /// Write `text` under this log's own header, skipping its first line: the
    /// source's header carries its own id and creation time, and a file is one
    /// session.
    fn write_entries(&mut self, text: &str) -> anyhow::Result<()> {
        self.ensure_file()?;
        let Some(file) = self.file.as_mut() else {
            anyhow::bail!("the session file {} is not open", self.path.display());
        };
        for line in text.lines().skip(1) {
            writeln!(file, "{line}")
                .with_context(|| format!("Fail to write to {}", self.path.display()))?;
        }
        file.flush()
            .with_context(|| format!("Fail to flush {}", self.path.display()))
    }

    /// Report a write failure once and stop writing: a session that cannot be
    /// persisted must not kill a turn that is already half-done.
    fn report(&mut self, err: anyhow::Error) {
        if self.failed {
            return;
        }
        self.failed = true;
        eprintln!("{}", Ui::new(false, false, ToolPolicy::Full).error(&err));
    }
}

impl Opened {
    /// A fresh session in `dir`, keyed by `cwd`.
    pub fn fresh(dir: &Path, cwd: &Path, name: Option<String>) -> Self {
        Self {
            log: SessionLog::new(dir, cwd, name),
            restored: None,
        }
    }

    /// A session read from `path`, ready to append to.
    pub fn resumed(path: &Path, cwd: &Path) -> anyhow::Result<Self> {
        Ok(Self::from(load(path)?, cwd))
    }

    fn from(restored: RestoredSession, cwd: &Path) -> Self {
        let log = SessionLog {
            cwd: cwd.to_path_buf(),
            file: None,
            path: restored.path.clone(),
            id: restored.id,
            pending_header: false,
            name: restored.name.clone(),
            created: restored.created,
            failed: false,
        };
        Self {
            log,
            restored: Some(restored),
        }
    }
}

/// The session root: `--session-dir`, else `$XDG_DATA_HOME/clanker/sessions`,
/// else `$HOME/.local/share/clanker/sessions`. `None` when no source names a
/// home directory.
pub fn root(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return Some(path.to_path_buf());
    }
    let data_home = std::env::var_os("XDG_DATA_HOME")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|home| home.join(".local/share")))?;
    Some(data_home.join("clanker").join("sessions"))
}

/// The session directory of `cwd` under `root`.
pub fn dir(root: &Path, cwd: &Path) -> PathBuf {
    root.join(encode_cwd(cwd))
}

/// The directory name of `cwd`: an injective percent-encoding of its raw path
/// bytes, wrapped in `--`. ASCII letters, digits, `.`, and `_` stay readable;
/// every other byte, including `/`, `\`, `:`, `%`, `-`, and non-UTF-8 bytes,
/// becomes `%XX`. The leading `/` is encoded too, so absolute and relative
/// paths cannot collide.
pub fn encode_cwd(cwd: &Path) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";

    let bytes = cwd.as_os_str().as_bytes();
    let mut name = String::with_capacity(bytes.len() * 3 + 4);
    name.push_str("--");
    for &byte in bytes {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' => {
                name.push(byte as char);
            }
            _ => {
                name.push('%');
                name.push(HEX[(byte >> 4) as usize] as char);
                name.push(HEX[(byte & 0x0f) as usize] as char);
            }
        }
    }
    name.push_str("--");
    name
}

/// Open the session a [`Request`] names, in the directory of `cwd` under
/// `root`. `None` for [`Request::Off`]. A file that is not a session, or that
/// cannot be read, is an error naming the path: a silent fallback would leave
/// the user working on a history they did not choose.
pub fn open(request: &Request, root: &Path, cwd: &Path) -> anyhow::Result<Option<Opened>> {
    let dir = dir(root, cwd);
    match request {
        Request::Off => Ok(None),
        Request::New { name } => Ok(Some(Opened::fresh(&dir, cwd, name.clone()))),
        Request::Continue => match newest(&dir)? {
            Some(path) => Ok(Some(Opened::from(load(&path)?, cwd))),
            None => Ok(Some(Opened::fresh(&dir, cwd, None))),
        },
        Request::Resume(id) => Ok(Some(Opened::from(load(&resolve(&dir, id)?)?, cwd))),
    }
}

/// Read a session file back.
///
/// Only an unterminated final line is treated as a torn write: a process
/// killed mid-write leaves it incomplete, and the rest of the session is still
/// good. Repair removes that invalid tail so a later load does not see it as
/// corruption. A malformed newline-terminated final line, or a malformed
/// earlier line, is corruption: the load fails naming the path and line,
/// because skipping a message or a summary silently would restore a history
/// that never was. The first line must be a `session` header with a version
/// this reader knows, or the file is not a session and the error names the path.
/// Each `summary` clears the accumulated messages and starts fresh from its
/// own, so the returned history is the last summary plus its tail.
pub fn load(path: &Path) -> anyhow::Result<RestoredSession> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("Fail to read the session file {}", path.display()))?;
    let missing_final_newline = !text.ends_with('\n');
    repair_trailing_newline(path, &text)?;
    let not_a_session = || {
        anyhow::anyhow!(
            "The session file {} is not a session: its first line is not a session header",
            path.display()
        )
    };
    let mut lines = text.lines();
    let Some(first) = lines.next() else {
        anyhow::bail!("The session file {} is empty", path.display());
    };
    let header: Entry = serde_json::from_str(first).map_err(|_| not_a_session())?;
    let Entry::Session {
        version,
        id,
        created,
        ..
    } = header
    else {
        return Err(not_a_session());
    };
    anyhow::ensure!(
        version <= VERSION,
        "The session file {} was written by a newer clanker (format version {version})",
        path.display()
    );
    let mut restored = RestoredSession {
        id,
        path: path.to_path_buf(),
        created,
        name: None,
        messages: Vec::new(),
        summary: None,
        file_ops: FileOps::default(),
        tainted: false,
    };
    let mut lines = lines.enumerate().peekable();
    while let Some((index, line)) = lines.next() {
        let entry = match serde_json::from_str::<Entry>(line) {
            Ok(entry) => entry,
            Err(_) if lines.peek().is_none() && missing_final_newline => {
                // An unterminated last line is the torn-write case.
                eprintln!(
                    "torn line {} of session file {}: skipped",
                    index + 2,
                    path.display()
                );
                continue;
            }
            Err(err) => {
                anyhow::bail!(
                    "The session file {} is corrupted at line {}: {err}",
                    path.display(),
                    index + 2
                );
            }
        };
        match entry {
            Entry::Message { message, .. } => restored.messages.push(message),
            Entry::Summary {
                summary,
                file_ops,
                message,
                ..
            } => {
                restored.messages.clear();
                restored.messages.push(message);
                restored.summary = Some(summary);
                restored.file_ops = file_ops;
            }
            Entry::Name { name, .. } => restored.name = Some(name),
            Entry::Taint { tainted, .. } => restored.tainted = tainted,
            Entry::Session { .. } => {}
        }
    }
    Ok(restored)
}

/// The session file whose id `id` names: the exact match, else the one file
/// whose id starts with it. Ambiguous matches are an error naming the
/// candidates rather than a guess.
pub fn resolve(dir: &Path, id: &str) -> anyhow::Result<PathBuf> {
    let paths = files(dir)?;
    let stem = |path: &Path| {
        path.file_stem()
            .map_or(String::new(), |stem| stem.to_string_lossy().into_owned())
    };
    if let Some(path) = paths.iter().find(|path| stem(path) == id) {
        return Ok(path.clone());
    }
    let mut matches: Vec<PathBuf> = paths
        .into_iter()
        .filter(|path| stem(path).starts_with(id))
        .collect();
    match matches.len() {
        0 => anyhow::bail!("No session '{id}' in {}", dir.display()),
        1 => Ok(matches.remove(0)),
        _ => {
            let candidates = matches
                .iter()
                .map(|path| stem(path))
                .collect::<Vec<_>>()
                .join(", ");
            anyhow::bail!("Session '{id}' matches {candidates} in {}", dir.display())
        }
    }
}

/// Every session of `dir`, newest first. A file that is not a session is
/// skipped: the listing is a browse, and one broken file must not hide the
/// rest. Opening a file is the loud path.
pub fn list(dir: &Path) -> anyhow::Result<Vec<SessionInfo>> {
    let mut sessions = Vec::new();
    for path in files(dir)?.into_iter().rev() {
        if let Ok(info) = read_info(&path) {
            sessions.push(info);
        }
    }
    Ok(sessions)
}

fn write_line(file: &mut File, entry: &Entry, path: &Path) -> anyhow::Result<()> {
    serde_json::to_writer(&mut *file, entry)
        .with_context(|| format!("Fail to encode an entry of {}", path.display()))?;
    file.write_all(b"\n")
        .with_context(|| format!("Fail to write to {}", path.display()))
}

/// Every session file of `dir`, oldest first: the file name is a UUIDv7, so it
/// sorts by creation and no `stat` is needed. A missing directory holds no
/// sessions.
fn files(dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("Fail to read the session directory {}", dir.display()));
        }
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
        .collect();
    paths.sort();
    Ok(paths)
}

/// The path of the newest session file of `dir`, `None` when it holds none.
fn newest(dir: &Path) -> anyhow::Result<Option<PathBuf>> {
    Ok(files(dir)?.pop())
}

/// The header of one session file plus its label: the display name, else the
/// first user message on one line.
fn read_info(path: &Path) -> anyhow::Result<SessionInfo> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("Fail to read the session file {}", path.display()))?;
    let mut lines = text.lines();
    let Some(first) = lines.next() else {
        anyhow::bail!("The session file {} is empty", path.display());
    };
    let Entry::Session { id, created, .. } = serde_json::from_str::<Entry>(first)? else {
        anyhow::bail!(
            "The session file {} is not a session: its first line is not a session header",
            path.display()
        );
    };
    let mut name = None;
    let mut preview = None;
    let mut messages = 0;
    let mut lines = lines.enumerate().peekable();
    while let Some((index, line)) = lines.next() {
        let entry = match serde_json::from_str::<Entry>(line) {
            Ok(entry) => entry,
            // The listing is a browse: a torn final line loses that entry, and
            // a corrupted file leaves the listing through `list`.
            Err(_) if lines.peek().is_none() && !text.ends_with('\n') => continue,
            Err(err) => {
                anyhow::bail!(
                    "The session file {} is corrupted at line {}: {err}",
                    path.display(),
                    index + 2
                );
            }
        };
        match entry {
            Entry::Message { message, .. } => {
                messages += 1;
                if preview.is_none() && matches!(message.role, ChatRole::User) {
                    preview = Some(
                        message
                            .content
                            .lines()
                            .next()
                            .unwrap_or_default()
                            .to_owned(),
                    );
                }
            }
            Entry::Name { name: value, .. } => name = Some(value),
            Entry::Summary { .. } | Entry::Taint { .. } | Entry::Session { .. } => {}
        }
    }
    Ok(SessionInfo {
        id,
        created,
        name,
        preview,
        messages,
    })
}

/// Repair an unterminated final entry before a later append. A valid entry
/// gets its missing newline; an invalid entry is a torn write, so remove that
/// tail instead of turning it into a malformed newline-terminated line on the
/// next load.
fn repair_trailing_newline(path: &Path, text: &str) -> anyhow::Result<()> {
    if text.is_empty() || text.ends_with('\n') {
        return Ok(());
    }
    let line_start = text.rfind('\n').map_or(0, |index| index + 1);
    let final_line = &text[line_start..];
    if serde_json::from_str::<Entry>(final_line).is_ok() {
        OpenOptions::new()
            .append(true)
            .open(path)
            .and_then(|mut file| file.write_all(b"\n"))
            .with_context(|| format!("Fail to repair the session file {}", path.display()))
    } else {
        OpenOptions::new()
            .write(true)
            .open(path)
            .and_then(|file| file.set_len(line_start as u64))
            .with_context(|| format!("Fail to repair the session file {}", path.display()))
    }
}
