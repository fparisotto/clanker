use clanker::cli::CliOptions;
use clanker::tools::ToolPolicy;
use clap::Parser;
use pretty_assertions::assert_eq;

#[derive(clap::Parser)]
struct Cli {
    #[command(flatten)]
    options: CliOptions,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(clap::Subcommand)]
enum Command {
    Chat,
    Models,
}

#[test]
fn test_profile_flag() {
    let cli = Cli::try_parse_from(["clanker", "--profile", "read-only"]).expect("parse");
    assert_eq!(cli.options.profile, Some(ToolPolicy::ReadOnly));
    let cli = Cli::try_parse_from(["clanker", "--profile", "offline"]).expect("parse");
    assert_eq!(cli.options.profile, Some(ToolPolicy::Offline));
    // No flag, no env: the built-in default is applied at resolve, not here.
    let cli = Cli::try_parse_from(["clanker"]).expect("parse");
    assert_eq!(cli.options.profile, None);
}

#[test]
fn test_bool_flags_are_presence_aware() {
    // A bare flag before a subcommand is `true` and does not swallow the
    // subcommand as its value.
    let cli = Cli::try_parse_from(["clanker", "--allow-local-fetch", "chat"]).expect("parse");
    assert_eq!(cli.options.allow_local_fetch, Some(true));
    assert!(matches!(cli.command, Some(Command::Chat)));
    // The explicit value still parses.
    let cli = Cli::try_parse_from(["clanker", "--yolo=false", "models"]).expect("parse");
    assert_eq!(cli.options.yolo, Some(false));
    assert!(matches!(cli.command, Some(Command::Models)));
    // Absent stays absent, so the config file can fill it.
    let cli = Cli::try_parse_from(["clanker", "chat"]).expect("parse");
    assert_eq!(cli.options.allow_local_fetch, None);
    assert_eq!(cli.options.yolo, None);
}

#[test]
fn test_trust_flags() {
    // A bare flag before a subcommand does not swallow the subcommand.
    let cli = Cli::try_parse_from(["clanker", "--trust", "chat"]).expect("parse");
    assert!(cli.options.trust);
    assert!(!cli.options.no_trust);
    assert!(matches!(cli.command, Some(Command::Chat)));
    let cli = Cli::try_parse_from(["clanker", "--no-trust", "chat"]).expect("parse");
    assert!(!cli.options.trust);
    assert!(cli.options.no_trust);
    // The two contradict each other.
    assert!(Cli::try_parse_from(["clanker", "--trust", "--no-trust", "chat"]).is_err());
    // Neither given: no override, the saved decision or the question decides.
    let cli = Cli::try_parse_from(["clanker", "chat"]).expect("parse");
    assert!(!cli.options.trust);
    assert!(!cli.options.no_trust);
}
