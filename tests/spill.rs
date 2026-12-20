//! Integration tests of the spill files: exclusive creation, owner-only
//! permissions, and the documented name shape.

use std::os::unix::fs::PermissionsExt;

use clanker::spill;

#[test]
fn a_spill_file_is_owner_only_and_uniquely_named() {
    let content = "payload\n".repeat(100);
    let path = spill::write("test", "txt", content.as_bytes()).expect("written");
    assert!(path.starts_with(std::env::temp_dir()), "{path:?}");
    let filename = path.file_name().expect("a filename").to_string_lossy();
    assert!(
        filename.starts_with("clanker-test-") && filename.ends_with(".txt"),
        "{filename}"
    );
    let metadata = std::fs::metadata(&path).expect("stat");
    assert_eq!(
        metadata.permissions().mode() & 0o777,
        0o600,
        "the spill is owner-only whatever the umask"
    );
    assert_eq!(std::fs::read(&path).expect("read"), content.as_bytes());
    // A second spill never reuses a name.
    let other = spill::write("test", "txt", content.as_bytes()).expect("written");
    assert_ne!(path, other);
    std::fs::remove_file(&path).expect("clean");
    std::fs::remove_file(&other).expect("clean");
}

#[tokio::test]
async fn the_async_spill_matches_the_sync_one() {
    let content = "payload".repeat(50);
    let path = spill::write_async("test", "md", content.as_bytes())
        .await
        .expect("written");
    let metadata = std::fs::metadata(&path).expect("stat");
    assert_eq!(metadata.permissions().mode() & 0o777, 0o600);
    assert_eq!(std::fs::read(&path).expect("read"), content.as_bytes());
    std::fs::remove_file(&path).expect("clean");
}
