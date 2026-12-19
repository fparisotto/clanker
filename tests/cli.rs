use clanker::cli::CliOptions;
use clanker::tools::ToolPolicy;
use clap::Parser;
use pretty_assertions::assert_eq;

#[derive(clap::Parser)]
struct Cli {
    #[command(flatten)]
    options: CliOptions,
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
