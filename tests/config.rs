mod common;

use std::path::PathBuf;

use clap::Parser;
use pretty_assertions::assert_eq;

use clanker::cli::CliOptions;
use clanker::compaction::CompactionSettings;
use clanker::config::{self, Configuration, Overrides, compaction_settings, resolve_settings};
use clanker::llamacpp_client::{DEFAULT_READ_TIMEOUT_SECS, LlamaCppClient, RequestOptions};
use clanker::tools::ToolPolicy;
use common::fake_status_server;

#[derive(clap::Parser)]
struct Cli {
    #[command(flatten)]
    options: CliOptions,
}

/// The CLI source of an `Overrides`: parse the args, convert.
fn cli(args: &[&str]) -> Overrides {
    Overrides::from(&Cli::try_parse_from(args).expect("parse").options)
}

#[test]
fn test_defaults() {
    let configuration = Overrides::default()
        .resolve()
        .expect("the defaults resolve");
    assert_eq!(
        configuration.provider_url.as_str(),
        "http://localhost:8100/"
    );
    assert_eq!(configuration.read_timeout, DEFAULT_READ_TIMEOUT_SECS);
    assert_eq!(configuration.profile, ToolPolicy::Full);
    assert!(!configuration.yolo);
    assert!(!configuration.no_auto_compact);
    assert!(!configuration.allow_local_fetch);
    assert!(configuration.skills.is_empty());
    assert_eq!(configuration.request, RequestOptions::default());
}

#[test]
fn test_cli_wins_over_file() {
    let cli = cli(&[
        "clanker",
        "--yolo",
        "--model",
        "m",
        "--skills",
        "/cli-skills",
    ]);
    let file: Overrides =
        toml::from_str("yolo = false\nmodel = \"file\"\nskills = [\"/file-skills\"]")
            .expect("parse");
    let configuration = cli.merge(file).resolve().expect("resolve");
    assert!(configuration.yolo);
    assert_eq!(configuration.model.as_deref(), Some("m"));
    // An explicit `--skills` replaces the file's list.
    assert_eq!(configuration.skills, vec![PathBuf::from("/cli-skills")]);
}

#[test]
fn test_bool_flag_presence() {
    // A bare `--yolo` is present and true.
    let present = cli(&["clanker", "--yolo"]);
    assert_eq!(present.yolo, Some(true));
    // Absent: no value, so the file layer decides.
    let absent = cli(&["clanker"]);
    assert_eq!(absent.yolo, None);
    // An explicit value is read, and an explicit false beats the file.
    let explicit = cli(&["clanker", "--yolo=false"]);
    let file: Overrides = toml::from_str("yolo = true").expect("parse");
    let configuration = explicit.merge(file).resolve().expect("resolve");
    assert!(!configuration.yolo);
}

#[test]
fn test_file_fills_absent() {
    let cli = cli(&["clanker"]);
    let file: Overrides = toml::from_str(
        "yolo = true\nno_auto_compact = true\nprofile = \"read-only\"\n\n\
         [request]\ntemperature = 0.5\n",
    )
    .expect("parse");
    let configuration = cli.merge(file).resolve().expect("resolve");
    assert!(configuration.yolo);
    assert!(configuration.no_auto_compact);
    assert_eq!(configuration.profile, ToolPolicy::ReadOnly);
    assert_eq!(configuration.request.temperature, Some(0.5));
}

#[test]
fn test_merge_request_fields_take_the_cli() {
    let cli = cli(&["clanker", "--temperature", "0.9"]);
    let file: Overrides = toml::from_str("[request]\ntemperature = 0.1\nseed = 7").expect("parse");
    let configuration = cli.merge(file).resolve().expect("resolve");
    assert_eq!(configuration.request.temperature, Some(0.9));
    // A field only the file sets survives.
    assert_eq!(configuration.request.seed, Some(7));
}

#[test]
fn test_unknown_key_rejected() {
    let err = toml::from_str::<Overrides>("model = \"m\"\nbogus = 1").expect_err("unknown key");
    assert!(err.to_string().contains("bogus"), "{err}");
}

#[test]
fn test_load_missing_file_is_empty() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let overrides = config::load(Some(&dir.path().join("absent.toml")))?;
    assert_eq!(overrides, Overrides::default());
    Ok(())
}

#[test]
fn test_load_errors_name_the_path() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("broken.toml");
    std::fs::write(&path, "model = [").expect("write");
    let err = config::load(Some(&path)).expect_err("malformed");
    let text = format!("{err:#}");
    assert!(text.contains("broken.toml"), "{text}");
}

#[test]
fn test_load_resolves_skill_paths() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("config.toml");
    std::fs::write(
        &path,
        "skills = [\"./skills\", \"~/clanker-skills\", \"/abs\"]",
    )
    .expect("write");
    let overrides = config::load(Some(&path)).expect("load");
    let skills = overrides.skills.expect("skills");
    // `./skills` and `skills` name the file's own directory.
    assert_eq!(skills[0], dir.path().join("skills"));
    if let Some(home) = std::env::home_dir() {
        assert_eq!(skills[1], home.join("clanker-skills"));
    }
    assert_eq!(skills[2], PathBuf::from("/abs"));
}

fn configuration() -> Configuration {
    config::Overrides::default()
        .resolve()
        .expect("the default provider URL is valid")
}

#[test]
fn test_resolve_settings() {
    let settings = resolve_settings(65_536, &configuration());
    assert_eq!(settings, CompactionSettings::for_context_window(65_536));

    let opts = Configuration {
        no_auto_compact: true,
        reserve_tokens: Some(100),
        keep_recent_tokens: Some(200),
        ..configuration()
    };
    let settings = resolve_settings(65_536, &opts);
    assert!(!settings.auto);
    assert_eq!(settings.context_window, 65_536);
    assert_eq!(settings.reserve_tokens, 100);
    assert_eq!(settings.keep_recent_tokens, 200);

    // `--yolo` is a policy flag, not a compaction setting: the same settings.
    let opts = Configuration {
        yolo: true,
        ..configuration()
    };
    assert_eq!(
        resolve_settings(65_536, &opts),
        resolve_settings(65_536, &configuration())
    );
}

/// The `/props` body of a server that reports its context window.
fn props_body(n_ctx: u32) -> String {
    serde_json::json!({
        "total_slots": 1,
        "model_path": "/models/test.gguf",
        "chat_template": "template",
        "chat_template_caps": {},
        "modalities": {},
        "build_info": "b1234",
        "is_sleeping": false,
        "default_generation_settings": {"n_ctx": n_ctx, "params": {}},
    })
    .to_string()
}

/// `--context-window` is the whole question: set, the engine is not asked.
/// Unset, `n_ctx` from `/props` is the context window. A `/props` that cannot be
/// read names the flag, because that is the only way out.
#[tokio::test]
async fn test_compaction_settings_reads_the_window_from_props() -> anyhow::Result<()> {
    // An unreachable provider still resolves: no request is made when the flag is
    // set.
    let client = LlamaCppClient::new("http://127.0.0.1:1")?;
    let opts = Configuration {
        context_window: Some(4_096),
        ..configuration()
    };
    assert_eq!(
        compaction_settings(&client, &opts).await?.context_window,
        4_096
    );

    let url = fake_status_server("200 OK", &props_body(32_768)).await?;
    let client = LlamaCppClient::new(url.as_str())?;
    assert_eq!(
        compaction_settings(&client, &configuration())
            .await?
            .context_window,
        32_768
    );

    let url = fake_status_server("500 Internal Server Error", "{}").await?;
    let client = LlamaCppClient::new(url.as_str())?;
    let err = compaction_settings(&client, &configuration())
        .await
        .expect_err("props failed");
    let text = format!("{err:#}");
    assert!(text.contains("--context-window"), "{text}");
    assert!(text.contains("500 Internal Server Error"), "{text}");
    Ok(())
}
