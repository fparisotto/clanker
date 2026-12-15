use clanker::cli::{
    Options, Slash, expand_skill_command, parse_slash_command, pick_model, resolve_settings,
};
use clanker::compaction::CompactionSettings;
use clanker::llamacpp_client::{Model, ModelsResponse, Object, RequestOptions};
use clanker::skills::{Skill, SkillScope};
use clanker::tools::ToolPolicy;
use clap::Parser;
use pretty_assertions::assert_eq;

fn model(id: &str) -> Model {
    Model {
        id: id.to_owned(),
        object: Some(Object::Model),
        created: 0,
        owned_by: None,
        meta: Default::default(),
        extra: Default::default(),
    }
}

fn models(data: Vec<Model>) -> ModelsResponse {
    ModelsResponse {
        object: Some(Object::List),
        data,
        extra: Default::default(),
    }
}

#[derive(clap::Parser)]
struct Cli {
    #[command(flatten)]
    options: Options,
}

#[test]
fn test_profile_flag() {
    let cli = Cli::try_parse_from(["clanker", "--profile", "read-only"]).expect("parse");
    assert_eq!(cli.options.profile, ToolPolicy::ReadOnly);
    let cli = Cli::try_parse_from(["clanker", "--profile", "offline"]).expect("parse");
    assert_eq!(cli.options.profile, ToolPolicy::Offline);
    let cli = Cli::try_parse_from(["clanker"]).expect("parse");
    assert_eq!(cli.options.profile, ToolPolicy::Full);
}

fn options() -> Options {
    Options {
        model: None,
        show_reasoning: false,
        show_summary: false,
        context_window: None,
        reserve_tokens: None,
        keep_recent_tokens: None,
        no_auto_compact: false,
        profile: ToolPolicy::Full,
        tool_strict: false,
        yolo: false,
        skills: Vec::new(),
        no_skills: false,
        searxng_url: None,
        crawl4ai_url: None,
        crawl4ai_token: None,
        allow_local_fetch: false,
        request: RequestOptions::default(),
    }
}

#[test]
fn test_parse_slash_command() {
    assert_eq!(parse_slash_command("/compact"), Some(Slash::Compact(None)));
    assert_eq!(
        parse_slash_command("/compact focus text"),
        Some(Slash::Compact(Some("focus text".to_owned())))
    );
    assert_eq!(
        parse_slash_command("/compact   spaced"),
        Some(Slash::Compact(Some("spaced".to_owned())))
    );
    assert_eq!(parse_slash_command("/dump"), Some(Slash::Dump));
    assert_eq!(parse_slash_command("/untaint"), Some(Slash::Untaint));
    assert_eq!(parse_slash_command("/untaint now"), None);
    // The quirk pinned: `/compactor` is not a command, the model reads it.
    assert_eq!(parse_slash_command("/compactor"), None);
    assert_eq!(parse_slash_command("/compactx"), None);
    assert_eq!(parse_slash_command("/dump extra"), None);
    assert_eq!(parse_slash_command("hello /dump"), None);
}

#[test]
fn test_parse_slash_skill_command() {
    assert_eq!(
        parse_slash_command("/skill:pdf-tools extract report.pdf"),
        Some(Slash::Skill {
            name: "pdf-tools".to_owned(),
            args: Some("extract report.pdf".to_owned()),
        })
    );
    assert_eq!(
        parse_slash_command("/skill:pdf-tools"),
        Some(Slash::Skill {
            name: "pdf-tools".to_owned(),
            args: None,
        })
    );
    // A run of spaces between the name and the args is one separator.
    // The `/compactor` quirk, pinned for the skill form.
    assert_eq!(parse_slash_command("/skillx"), None);
    assert_eq!(parse_slash_command("/skill:"), None);
    assert_eq!(parse_slash_command("hello /skill:x"), None);
    assert_eq!(parse_slash_command("/skills"), Some(Slash::Skills));
    assert_eq!(parse_slash_command("/skill listing"), None);
}

#[test]
fn test_pick_model() {
    let list = models(vec![model("a"), model("b")]);
    assert_eq!(pick_model(&list, None).expect("first").id, "a");
    assert_eq!(pick_model(&list, Some("b")).expect("target").id, "b");
    let err = pick_model(&list, Some("missing")).expect_err("unknown id");
    assert_eq!(err.to_string(), "Model not found");
    let empty = models(vec![]);
    let err = pick_model(&empty, None).expect_err("empty list");
    assert_eq!(err.to_string(), "Model not found");
}

#[test]
fn test_resolve_settings() {
    let settings = resolve_settings(65_536, &options());
    assert_eq!(settings, CompactionSettings::for_context_window(65_536));

    let opts = Options {
        no_auto_compact: true,
        reserve_tokens: Some(100),
        keep_recent_tokens: Some(200),
        ..options()
    };
    let settings = resolve_settings(65_536, &opts);
    assert!(!settings.auto);
    assert_eq!(settings.context_window, 65_536);
    assert_eq!(settings.reserve_tokens, 100);
    assert_eq!(settings.keep_recent_tokens, 200);

    // `--yolo` is a policy flag, not a compaction setting: the same settings.
    let opts = Options {
        yolo: true,
        ..options()
    };
    assert_eq!(
        resolve_settings(65_536, &opts),
        resolve_settings(65_536, &options())
    );
}

fn skill_in(dir: &std::path::Path, file_name: &str, content: &str) -> Skill {
    let path = dir.join(file_name);
    std::fs::create_dir_all(path.parent().expect("parent")).expect("create dir");
    std::fs::write(&path, content).expect("write skill");
    Skill {
        name: "pdf-tools".to_owned(),
        description: "Extract text from PDFs.".to_owned(),
        file_path: path.clone(),
        base_dir: path.parent().expect("parent").to_owned(),
        scope: SkillScope::Cli,
        disable_model_invocation: false,
    }
}

#[tokio::test]
async fn test_expand_skill_command() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    let skill = skill_in(
        tempdir.path(),
        "pdf-tools/SKILL.md",
        "---\nname: pdf-tools\ndescription: Extract text from PDFs.\n---\n# PDF tools\nRead `references/formats.md` before converting.\n",
    );

    let expanded = expand_skill_command(&skill, "pdf-tools", Some("extract report.pdf")).await?;
    let location = skill.file_path.display();
    let base = skill.base_dir.display();
    assert_eq!(
        expanded,
        format!(
            "<skill name=\"pdf-tools\" location=\"{location}\">\nReferences are relative to {base}.\n\n\
             # PDF tools\nRead `references/formats.md` before converting.\n</skill>\n\nextract report.pdf"
        ),
        "the frontmatter is stripped, the body and the args keep their shape"
    );

    // No args: the block alone, no trailing separator.
    let expanded = expand_skill_command(&skill, "pdf-tools", None).await?;
    assert!(expanded.ends_with("</skill>"), "{expanded}");
    assert!(!expanded.contains("extract"), "{expanded}");
    Ok(())
}

#[tokio::test]
async fn test_expand_skill_command_escapes_the_attributes() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    // A path containing `"` must not be able to close the location attribute.
    let skill = skill_in(
        tempdir.path(),
        "we\"ird/SKILL.md",
        "---\nname: pdf-tools\ndescription: d\n---\nbody\n",
    );
    let expanded = expand_skill_command(&skill, "pdf-tools", None).await?;
    let head = expanded.lines().next().expect("first line");
    // The attribute carries no raw quote: the one in the path is escaped.
    assert_eq!(
        head.matches('"').count(),
        4,
        "two escaped quotes in the attributes: {head}"
    );
    assert!(head.contains("&quot;"), "{head}");
    Ok(())
}

#[tokio::test]
async fn test_expand_skill_command_strips_only_the_frontmatter() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    // The body keeps a `---` line and any `{{...}}` text verbatim: the
    // expansion never rescans the file for placeholders.
    let skill = skill_in(
        tempdir.path(),
        "b/SKILL.md",
        "---\nname: pdf-tools\ndescription: d\n---\n\n# Title\n\n---\n\n{{cwd}} stays\n",
    );
    let expanded = expand_skill_command(&skill, "pdf-tools", None).await?;
    assert!(expanded.contains("{{cwd}} stays"), "{expanded}");
    assert!(
        expanded.contains("---\n\n{{cwd}}"),
        "the body fence is kept: {expanded}"
    );
    assert!(!expanded.starts_with("---\nname:"), "{expanded}");
    Ok(())
}

#[tokio::test]
async fn test_expand_skill_command_crlf_and_trailing_spaces() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    // CRLF frontmatter: the closing fence must not leak into the body, and a
    // multibyte character after the fence must not make the offset land mid-character.
    let crlf = skill_in(
        tempdir.path(),
        "crlf/SKILL.md",
        "---\r\nname: pdf-tools\r\ndescription: Extract text from PDFs.\r\n---\r\n\r\n# Title\r\nbody line\r\n",
    );
    let expanded = expand_skill_command(&crlf, "pdf-tools", None).await?;
    assert!(
        !expanded.contains("description:") && !expanded.starts_with("---"),
        "the fence does not leak into the body: {expanded}"
    );
    assert!(expanded.contains("# Title\r\nbody line"), "{expanded}");

    // A multibyte character in the body: the byte offset must stay on a char boundary.
    let multibyte = skill_in(
        tempdir.path(),
        "mb/SKILL.md",
        "---\nname: pdf-tools\r\ndescription: d\r\n---\nünïcödé body\n",
    );
    let expanded = expand_skill_command(&multibyte, "pdf-tools", None).await?;
    assert!(expanded.contains("ünïcödé body"), "{expanded}");

    // A `---` with trailing spaces is still a fence.
    let spaced = skill_in(
        tempdir.path(),
        "spaced/SKILL.md",
        "---   \nname: pdf-tools\ndescription: d\n---  \nbody\n",
    );
    let expanded = expand_skill_command(&spaced, "pdf-tools", None).await?;
    assert!(expanded.contains("body"), "{expanded}");
    assert!(
        !expanded.contains("description:"),
        "the trailing-spaced fence is stripped too: {expanded}"
    );
    Ok(())
}

#[tokio::test]
async fn test_expand_skill_command_read_failure() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    let skill = skill_in(tempdir.path(), "gone/SKILL.md", "x");
    std::fs::remove_file(&skill.file_path).expect("remove");
    let err = expand_skill_command(&skill, "gone", None)
        .await
        .expect_err("read fails");
    // The error chain names the file that could not be read.
    let mut current: Option<&dyn std::error::Error> = Some(err.as_ref());
    let mut named = false;
    while let Some(err) = current {
        if err
            .to_string()
            .contains(&skill.file_path.display().to_string())
        {
            named = true;
            break;
        }
        current = err.source();
    }
    assert!(named, "the error names the file: {err:#}");
    Ok(())
}
