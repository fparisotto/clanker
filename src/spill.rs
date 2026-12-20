//! Spill files for oversized tool output: where the full payload goes when
//! the model-facing result is capped.
//!
//! Creation is exclusive — a name that already exists is never opened, so a
//! collided or pre-created name cannot be written through — and the file is
//! owner-only readable, whatever the umask. Cleanup policy: clanker keeps
//! spill files for the user to read, the capped result names the path; the
//! OS temp policy (tmpfiles, reboot) removes them, clanker never deletes
//! them itself.

use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use tokio::io::AsyncWriteExt;

/// The most names tried before giving up: a collision needs the same
/// nanosecond stamp, so retries are already generous.
const SPILL_MAX_ATTEMPTS: u32 = 4;

/// Write `content` to a uniquely named `clanker-{prefix}-{nanos}.{extension}`
/// file in the OS temp directory, and return its path.
#[doc(hidden)]
pub fn write(prefix: &str, extension: &str, content: &[u8]) -> io::Result<PathBuf> {
    for _ in 0..SPILL_MAX_ATTEMPTS {
        let path = temp_path(prefix, extension);
        let mut file: std::fs::File = match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            Ok(file) => file,
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        };
        file.write_all(content)?;
        return Ok(path);
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "the temp directory kept colliding on the spill name",
    ))
}

/// The async sibling of [`write`], for call sites that hold an async context:
/// the same exclusive creation and permissions.
#[doc(hidden)]
pub async fn write_async(prefix: &str, extension: &str, content: &[u8]) -> io::Result<PathBuf> {
    for _ in 0..SPILL_MAX_ATTEMPTS {
        let path = temp_path(prefix, extension);
        let mut file: tokio::fs::File = match tokio::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .await
        {
            Ok(file) => file,
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        };
        file.write_all(content).await?;
        file.shutdown().await?;
        return Ok(path);
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "the temp directory kept colliding on the spill name",
    ))
}

fn temp_path(prefix: &str, extension: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos());
    std::env::temp_dir().join(format!("clanker-{prefix}-{nanos}.{extension}"))
}
