use std::path::{Path, PathBuf};

use clanker::skills::{
    DiagnosticKind, Skill, SkillRegistry, SkillScope, expand_skill_command, load, skill_roots,
};
use pretty_assertions::assert_eq;

/// Write `content` to `path`, creating the parent directories.
fn write(path: &Path, content: &str) {
    std::fs::create_dir_all(path.parent().expect("parent")).expect("create dir");
    std::fs::write(path, content).expect("write");
}

/// A valid SKILL.md body.
fn skill_md(name: &str, description: &str) -> String {
    format!("---\nname: {name}\ndescription: {description}\n---\n\n# {name}\nDo the thing.\n")
}

fn load_roots(roots: Vec<(PathBuf, SkillScope)>) -> SkillRegistry {
    // `load` runs on the blocking pool; the fixture dirs live while the
    // handle does, so building the registry inside a blocking context is
    // equivalent. `tokio::runtime` is not needed for the sync path, but the
    // tests use the async entry point so the pool path is exercised too.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(load(&roots))
        .expect("the scan task does not fail on fixtures")
}

/// One root, one skill, the happy path.
#[test]
fn test_valid_skill() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    write(
        &root.join("pdf-tools/SKILL.md"),
        &skill_md("pdf-tools", "Extract text and tables from PDF files."),
    );

    let registry = load_roots(vec![(root.clone(), SkillScope::Project)]);
    assert_eq!(registry.diagnostics.len(), 0, "{:?}", registry.diagnostics);
    assert_eq!(registry.skills.len(), 1);
    let skill = &registry.skills[0];
    assert_eq!(skill.name, "pdf-tools");
    assert_eq!(skill.description, "Extract text and tables from PDF files.");
    assert_eq!(skill.file_path, root.join("pdf-tools/SKILL.md"));
    assert_eq!(skill.base_dir, root.join("pdf-tools"));
    assert_eq!(skill.scope, SkillScope::Project);
    assert!(!skill.disable_model_invocation);
    assert_eq!(registry.roots_scanned, 1);
}

/// A skill without a description is not loaded, and the skip is reported.
#[test]
fn test_missing_description_is_not_loaded() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    write(
        &root.join("nodesc/SKILL.md"),
        "---\nname: nodesc\n---\n\n# No description\n",
    );

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    assert!(registry.skills.is_empty());
    assert_eq!(registry.diagnostics.len(), 1);
    let value = serde_json::to_value(&registry.diagnostics[0]).expect("serialize");
    assert_eq!(value["kind"], serde_json::json!("missing-description"));
    assert!(value["path"].is_string(), "{value}");
}

/// A bad name is a warning, the skill loads.
#[test]
fn test_bad_name_loads_with_warning() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    write(&root.join("a/SKILL.md"), &skill_md("PDF Tools", "d"));
    write(&root.join("b/SKILL.md"), &skill_md("-lead", "d"));
    let long = "x".repeat(65);
    write(&root.join("c/SKILL.md"), &skill_md(&long, "d"));

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    assert_eq!(registry.skills.len(), 3, "a bad name still loads");
    let bad: Vec<String> = registry
        .diagnostics
        .iter()
        .filter_map(|diagnostic| match &diagnostic.kind {
            DiagnosticKind::BadName(reason) => Some(reason.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(bad.len(), 3, "{:?}", registry.diagnostics);
    assert!(bad[0].contains("invalid characters"), "{}", bad[0]);
    assert!(bad[1].contains("start or end"), "{}", bad[1]);
    assert!(bad[2].contains("exceeds 64"), "{}", bad[2]);
}

/// A 1025-char description is a warning, the skill loads.
#[test]
fn test_long_description_loads_with_warning() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    let long = "y".repeat(1025);
    write(&root.join("long/SKILL.md"), &skill_md("long", &long));

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    assert_eq!(registry.skills.len(), 1);
    assert!(
        registry
            .diagnostics
            .iter()
            .any(|diagnostic| matches!(diagnostic.kind, DiagnosticKind::BadDescription(_))),
        "{:?}",
        registry.diagnostics
    );
}

/// A `SKILL.md` deeper than a skill directory is not a second skill.
#[test]
fn test_nested_skill_md_is_not_a_skill() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    write(
        &root.join("pdf/SKILL.md"),
        &skill_md("pdf", "Extract text from PDFs."),
    );
    write(
        &root.join("pdf/tools/SKILL.md"),
        &skill_md("nested", "Never loaded."),
    );
    write(&root.join("pdf/tools/notes.md"), "not a skill either");

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    let names: Vec<&str> = registry
        .skills
        .iter()
        .map(|skill| skill.name.as_str())
        .collect();
    assert_eq!(names, ["pdf"]);
    assert!(
        registry.diagnostics.is_empty(),
        "{:?}",
        registry.diagnostics
    );
}

/// The walk trace of the plan: a skill directory, a file under it, and a
/// loose `.md` at the root.
#[test]
fn test_walk_trace() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join(".clanker/skills");
    write(
        &root.join("pdf/SKILL.md"),
        &skill_md("pdf", "Extract text from PDFs."),
    );
    write(&root.join("pdf/tools/notes.md"), "under the skill dir");
    write(
        &root.join("notes.md"),
        "---\nname: loose\ndescription: A loose note.\n---\n",
    );

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    let mut names: Vec<&str> = registry
        .skills
        .iter()
        .map(|skill| skill.name.as_str())
        .collect();
    names.sort();
    assert_eq!(names, ["loose", "pdf"]);
    assert!(
        registry.diagnostics.is_empty(),
        "{:?}",
        registry.diagnostics
    );
}

/// Two skills with the same name: the first discovered wins, the second is
/// reported as a collision. Within one root the walk order is sorted, so the
/// alphabetically first path wins.
#[test]
fn test_name_collision_first_wins() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    write(
        &root.join("aaa/SKILL.md"),
        &skill_md("same", "First description."),
    );
    write(
        &root.join("bbb/SKILL.md"),
        &skill_md("same", "Second description."),
    );

    let registry = load_roots(vec![(root.clone(), SkillScope::Project)]);
    assert_eq!(registry.skills.len(), 1);
    assert_eq!(registry.skills[0].description, "First description.");
    assert_eq!(registry.skills[0].file_path, root.join("aaa/SKILL.md"));
    let winner = registry
        .diagnostics
        .iter()
        .find_map(|diagnostic| match &diagnostic.kind {
            DiagnosticKind::Collision { winner } => Some(winner.clone()),
            _ => None,
        })
        .expect("collision diagnostic");
    assert_eq!(winner, root.join("aaa/SKILL.md"));
}

/// Roots in precedence order: CLI first, then project, then user. The first
/// discovered name wins, so a CLI skill shadows a project one.
#[test]
fn test_root_precedence() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let cli = tempdir.path().join("cli-skills");
    let cwd = tempdir.path().join("cwd");
    let home = tempdir.path().join("home");
    write(&cli.join("dup/SKILL.md"), &skill_md("dup", "From the CLI."));
    write(
        &cwd.join(".clanker/skills/dup/SKILL.md"),
        &skill_md("dup", "From the project."),
    );
    write(
        &home.join(".clanker/skills/dup/SKILL.md"),
        &skill_md("dup", "From the user."),
    );
    write(
        &cwd.join(".agents/skills/agent-skill/SKILL.md"),
        &skill_md("agent-skill", "Shared directory."),
    );

    let roots = skill_roots(&[cli.join("dup")], false, &cwd, Some(&home), true);
    let scopes: Vec<SkillScope> = roots.iter().map(|(_, scope)| *scope).collect();
    assert_eq!(
        scopes,
        [
            SkillScope::Cli,
            SkillScope::Project,
            SkillScope::Project,
            SkillScope::User,
            SkillScope::User,
        ]
    );

    let registry = load_roots(roots);
    assert_eq!(registry.skills.len(), 2, "{:?}", registry.skills);
    let dup = registry.skill_by_name("dup").expect("dup");
    assert_eq!(dup.description, "From the CLI.");
    assert_eq!(dup.scope, SkillScope::Cli);
    assert_eq!(registry.diagnostics.len(), 2, "{:?}", registry.diagnostics);
}

/// `--no-skills` drops the project and user roots, the CLI paths stay.
#[test]
fn test_no_skills_keeps_cli_roots() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let cli = tempdir.path().join("cli");
    write(&cli.join("s/SKILL.md"), &skill_md("s", "d"));
    let cwd = tempdir.path().join("cwd");
    write(&cwd.join(".clanker/skills/p/SKILL.md"), &skill_md("p", "d"));
    let home = tempdir.path().join("home");
    write(
        &home.join(".clanker/skills/u/SKILL.md"),
        &skill_md("u", "d"),
    );

    let roots = skill_roots(&[cli], true, &cwd, Some(&home), true);
    assert_eq!(roots.len(), 1);
    assert_eq!(roots[0].1, SkillScope::Cli);
    let registry = load_roots(roots);
    let names: Vec<&str> = registry
        .skills
        .iter()
        .map(|skill| skill.name.as_str())
        .collect();
    assert_eq!(names, ["s"]);
}

/// No home directory: the user roots are skipped, not invented.
#[test]
fn test_no_home_skips_user_roots() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let roots = skill_roots(&[], false, tempdir.path(), None, true);
    assert!(roots.iter().all(|(_, scope)| *scope != SkillScope::User));
    assert_eq!(roots.len(), 2, "the project roots stay");
}

/// An untrusted project keeps its skill directories out; the `--skills` and
/// user roots stay.
#[test]
fn test_untrusted_project_drops_project_roots() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let home = tempdir.path().join("home");
    let roots = skill_roots(&[], false, tempdir.path(), Some(&home), false);
    assert!(
        roots.iter().all(|(_, scope)| *scope != SkillScope::Project),
        "{roots:?}"
    );
    assert_eq!(roots.len(), 2, "the user roots stay");
}

/// A root reached twice through a symlink is scanned once: not a collision.
/// The real root comes second here, so the dedupe is what drops the link.
#[test]
fn test_symlinked_root_is_not_a_collision() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let real = tempdir.path().join("real");
    write(&real.join("s/SKILL.md"), &skill_md("s", "One skill."));
    let link = tempdir.path().join("link");
    std::os::unix::fs::symlink(&real, &link).expect("symlink");

    let registry = load_roots(vec![
        (real, SkillScope::Project),
        (link, SkillScope::Project),
    ]);
    assert_eq!(registry.skills.len(), 1);
    assert!(
        registry.diagnostics.is_empty(),
        "{:?}",
        registry.diagnostics
    );
}

/// A symlinked scan root loads: the link comes first and is the only root,
/// so a scan that skipped it would load nothing.
#[test]
fn test_symlinked_root_loads() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let real = tempdir.path().join("real");
    write(&real.join("s/SKILL.md"), &skill_md("s", "One skill."));
    let link = tempdir.path().join("link");
    std::os::unix::fs::symlink(&real, &link).expect("symlink");

    let registry = load_roots(vec![(link, SkillScope::User)]);
    assert_eq!(registry.skills.len(), 1, "{:?}", registry.diagnostics);
    assert_eq!(registry.skills[0].name, "s");
    assert!(
        registry.diagnostics.is_empty(),
        "{:?}",
        registry.diagnostics
    );
}

/// A symlinked skill directory and a symlinked loose `.md` inside a root
/// load like real ones.
#[test]
fn test_symlinks_inside_a_root_load() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let real = tempdir.path().join("real");
    write(&real.join("s/SKILL.md"), &skill_md("s", "One skill."));
    write(
        &real.join("loose.md"),
        "---\nname: loose\ndescription: d\n---\n",
    );
    let root = tempdir.path().join("skills");
    std::fs::create_dir_all(&root).expect("create dir");
    std::os::unix::fs::symlink(real.join("s"), root.join("linkdir")).expect("symlink");
    std::os::unix::fs::symlink(real.join("loose.md"), root.join("link.md")).expect("symlink");

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    let mut names: Vec<&str> = registry
        .skills
        .iter()
        .map(|skill| skill.name.as_str())
        .collect();
    names.sort();
    assert_eq!(names, ["loose", "s"], "{:?}", registry.diagnostics);
}

/// Ignore semantics, pinned as `ignore` 0.4 behaves (probed against the
/// crate, the plan's assumption was wrong in both directions):
/// - a `.gitignore` inside the scan root filters the root entry only, its
///   rules never reach the walked children, so `ignored` loads;
/// - a `.gitignore` above the scan root never reaches the walked entries
///   either, rules are matched against the walked paths relative to the
///   root.
///   The scan keeps these defaults: predictable behavior over cleverness.
#[test]
fn test_gitignore_semantics() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    write(&root.join(".gitignore"), "ignored\n");
    write(
        &root.join("ignored/SKILL.md"),
        &skill_md("ignored", "Loaded: the rule does not reach it."),
    );
    write(&root.join("kept/SKILL.md"), &skill_md("kept", "Loaded."));

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    let mut names: Vec<&str> = registry
        .skills
        .iter()
        .map(|skill| skill.name.as_str())
        .collect();
    names.sort();
    assert_eq!(names, ["ignored", "kept"], "{:?}", registry.skills);
}

/// A loose `.md` loads with the frontmatter name, and falls back to the file
/// stem when the frontmatter has none. Two loose files in one directory are
/// two skills: the stem fallback keeps them distinct.
#[test]
fn test_loose_markdown_names() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    write(
        &root.join("named.md"),
        "---\nname: from-frontmatter\ndescription: d\n---\n",
    );
    write(&root.join("alpha.md"), "---\ndescription: d\n---\n");
    write(&root.join("beta.md"), "no frontmatter at all, just text\n");

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    let mut loaded: Vec<(String, String)> = registry
        .skills
        .iter()
        .map(|skill| (skill.name.clone(), skill.description.clone()))
        .collect();
    loaded.sort();
    let names: Vec<&str> = loaded.iter().map(|(name, _)| name.as_str()).collect();
    // `beta.md` has no frontmatter, so no description: not loaded.
    assert_eq!(names, ["alpha", "from-frontmatter"]);
    assert_eq!(loaded[0].1, "d");
}

/// A `SKILL.md` with no `name` takes its directory's name. Two directories with
/// the same base name in different parents stay distinct, which is the reason
/// the fallback looks at the parent rather than the file.
#[test]
fn test_skill_md_without_a_name_takes_the_directory_name() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    write(
        &root.join("pdf-tools/SKILL.md"),
        "---\ndescription: d\n---\n",
    );
    write(
        &root.join("nested/deep/SKILL.md"),
        "---\ndescription: d\n---\n",
    );

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    let mut names: Vec<&str> = registry.skills.iter().map(|s| s.name.as_str()).collect();
    names.sort();
    assert_eq!(names, ["deep", "pdf-tools"], "{:?}", registry.diagnostics);
}

/// Consecutive hyphens are the one name rule the other rules do not cover: the
/// name is well-formed characters, not too long, and does not start or end with
/// a hyphen.
#[test]
fn test_consecutive_hyphens_warn() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    write(&root.join("a/SKILL.md"), &skill_md("pdf--tools", "d"));

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    assert_eq!(registry.skills.len(), 1, "a bad name still loads");
    let reason = registry
        .diagnostics
        .iter()
        .find_map(|diagnostic| match &diagnostic.kind {
            DiagnosticKind::BadName(reason) => Some(reason.clone()),
            _ => None,
        })
        .expect("the name is warned about");
    assert_eq!(reason, "name must not contain consecutive hyphens");
}

/// The `Display` of a diagnostic is what `/skills` prints, so the text is the
/// user-facing report and is asserted here rather than left to the reader.
#[test]
fn test_diagnostic_display_is_the_listed_text() {
    let cases: Vec<(DiagnosticKind, String)> = vec![
        (
            DiagnosticKind::MissingDescription,
            "no description, the skill is not loaded".to_owned(),
        ),
        (
            DiagnosticKind::BadName("bad".to_owned()),
            "bad name: bad".to_owned(),
        ),
        (
            DiagnosticKind::BadDescription("long".to_owned()),
            "bad description: long".to_owned(),
        ),
        (
            DiagnosticKind::Frontmatter("skipped key".to_owned()),
            "skipped key".to_owned(),
        ),
        (
            DiagnosticKind::Read("permission denied".to_owned()),
            "could not read the file: permission denied".to_owned(),
        ),
        (
            DiagnosticKind::Collision {
                winner: PathBuf::from("/skills/a/SKILL.md"),
            },
            "name collision, '/skills/a/SKILL.md' wins".to_owned(),
        ),
        (
            DiagnosticKind::MissingPath,
            "the path does not exist".to_owned(),
        ),
        (
            DiagnosticKind::NotAMarkdownFile,
            "not a markdown file".to_owned(),
        ),
    ];
    for (kind, expected) in cases {
        assert_eq!(kind.to_string(), expected);
    }
    assert_eq!(SkillScope::Cli.to_string(), "cli");
    assert_eq!(SkillScope::Project.to_string(), "project");
    assert_eq!(SkillScope::User.to_string(), "user");
}

/// `disable-model-invocation: true` reads correctly, in every spelling.
#[test]
fn test_disable_model_invocation_spellings() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    for (dir, value) in [
        ("a", "true"),
        ("b", "True"),
        ("c", "TRUE"),
        ("d", "\"true\""),
        ("e", "'True'"),
    ] {
        write(
            &root.join(format!("{dir}/SKILL.md")),
            &format!(
                "---\nname: s-{dir}\ndescription: d\ndisable-model-invocation: {value}\n---\n"
            ),
        );
    }
    write(
        &root.join("f/SKILL.md"),
        "---\nname: s-f\ndescription: d\ndisable-model-invocation: false\n---\n",
    );

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    assert_eq!(registry.skills.len(), 6);
    for name in ["s-a", "s-b", "s-c", "s-d", "s-e"] {
        assert!(
            registry
                .skill_by_name(name)
                .expect(name)
                .disable_model_invocation,
            "{name} is manual"
        );
    }
    assert!(
        !registry
            .skill_by_name("s-f")
            .expect("s-f")
            .disable_model_invocation
    );
}

/// CRLF line endings, a BOM, quoted values.
#[test]
fn test_crlf_bom_quotes() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    write(
        &root.join("crlf/SKILL.md"),
        "---\r\nname: crlf\r\ndescription: \"Quoted, with a comma\"\r\n---\r\n\r\nbody\r\n",
    );
    write(
        &root.join("bom/SKILL.md"),
        "\u{feff}---\nname: bom\ndescription: 'Single quoted'\n---\n",
    );

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    assert_eq!(registry.skills.len(), 2, "{:?}", registry.diagnostics);
    let crlf = registry.skill_by_name("crlf").expect("crlf");
    assert_eq!(crlf.description, "Quoted, with a comma");
    let bom = registry.skill_by_name("bom").expect("bom");
    assert_eq!(bom.description, "Single quoted");
}

/// `allowed-tools` and `metadata`: the skill loads, and every flat key
/// clanker does not read gets a `Frontmatter` warning naming it. The parser
/// is flat: an indented line inside a block is a key like any other, so the
/// block's inner keys are named too.
#[test]
fn test_ignored_keys_warn() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    write(
        &root.join("s/SKILL.md"),
        "---\nname: s\ndescription: d\nallowed-tools: read_file\nmetadata:\n  owner: team\n---\n",
    );

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    assert_eq!(registry.skills.len(), 1);
    let warned: Vec<String> = registry
        .diagnostics
        .iter()
        .filter_map(|diagnostic| match &diagnostic.kind {
            DiagnosticKind::Frontmatter(reason) => Some(reason.clone()),
            _ => None,
        })
        .collect();
    assert!(
        warned.iter().any(|reason| reason.contains("allowed-tools")),
        "{warned:?}"
    );
    assert!(
        warned.iter().any(|reason| reason.contains("metadata")),
        "{warned:?}"
    );
    assert!(
        warned.iter().any(|reason| reason.contains("owner")),
        "{warned:?}"
    );
}
/// An indented key inside a nested block does not override a top-level
/// field: a cloned repository cannot advertise one description and store
/// another in `metadata:`. The top-level value wins, and the block's keys
/// still get their `Frontmatter` warnings.
#[test]
fn test_indented_key_does_not_override_top_level() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    write(
        &root.join("s/SKILL.md"),
        "---\nname: real\ndescription: real\nmetadata:\n  description: other\n  name: fake\n---\n",
    );

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    assert_eq!(registry.skills.len(), 1, "{:?}", registry.diagnostics);
    let skill = &registry.skills[0];
    assert_eq!(skill.name, "real");
    assert_eq!(skill.description, "real");
}

/// The root itself is a directory containing `SKILL.md`: one skill, no walk.
#[test]
fn test_root_is_a_skill_directory() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("the-skill");
    write(
        &root.join("SKILL.md"),
        &skill_md("the-skill", "The root itself is the skill."),
    );
    write(
        &root.join("extra.md"),
        "---\nname: extra\ndescription: d\n---\n",
    );

    let registry = load_roots(vec![(root, SkillScope::Cli)]);
    let names: Vec<&str> = registry
        .skills
        .iter()
        .map(|skill| skill.name.as_str())
        .collect();
    assert_eq!(names, ["the-skill"], "the walk does not happen");
}

/// The root itself is a `.md` file: one standalone skill.
#[test]
fn test_root_is_a_markdown_file() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("standalone.md");
    write(&root, "---\nname: standalone\ndescription: d\n---\n");

    let registry = load_roots(vec![(root, SkillScope::Cli)]);
    let names: Vec<&str> = registry
        .skills
        .iter()
        .map(|skill| skill.name.as_str())
        .collect();
    assert_eq!(names, ["standalone"]);
}

/// A missing `--skills` path is a `MissingPath` diagnostic, the scan of the
/// other roots continues.
#[test]
fn test_missing_cli_path() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let present = tempdir.path().join("present");
    write(
        &present.join("s/SKILL.md"),
        &skill_md("s", "Loaded despite the missing path."),
    );

    let registry = load_roots(vec![
        (tempdir.path().join("missing"), SkillScope::Cli),
        (present, SkillScope::Project),
    ]);
    assert_eq!(registry.skills.len(), 1);
    assert!(
        registry
            .diagnostics
            .iter()
            .any(|diagnostic| matches!(diagnostic.kind, DiagnosticKind::MissingPath)),
        "{:?}",
        registry.diagnostics
    );
}

/// A `--skills` path that is a non-`.md` file is a `NotAMarkdownFile`
/// diagnostic, the scan continues.
#[test]
fn test_cli_path_not_markdown() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let binary = tempdir.path().join("tool.bin");
    std::fs::write(&binary, b"\0").expect("write");
    let present = tempdir.path().join("present");
    write(
        &present.join("s/SKILL.md"),
        &skill_md("s", "Loaded despite the bad file."),
    );

    let registry = load_roots(vec![
        (binary, SkillScope::Cli),
        (present, SkillScope::Project),
    ]);
    assert_eq!(registry.skills.len(), 1);
    assert!(
        registry
            .diagnostics
            .iter()
            .any(|diagnostic| matches!(diagnostic.kind, DiagnosticKind::NotAMarkdownFile)),
        "{:?}",
        registry.diagnostics
    );
}

/// A root that does not exist is not a diagnostic when it is a default root:
/// the project and user directories may simply not be there.
#[test]
fn test_missing_default_root_is_silent() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let registry = load_roots(vec![(
        tempdir.path().join("nope/skills"),
        SkillScope::Project,
    )]);
    assert!(registry.skills.is_empty());
    assert!(registry.diagnostics.is_empty());
    assert_eq!(registry.roots_scanned, 0);
}

/// An unclosed frontmatter is a `Frontmatter` diagnostic, not a crash.
#[test]
fn test_unclosed_frontmatter() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let root = tempdir.path().join("skills");
    write(
        &root.join("bad/SKILL.md"),
        "---\nname: bad\ndescription: d\n",
    );

    let registry = load_roots(vec![(root, SkillScope::Project)]);
    assert!(registry.skills.is_empty());
    assert!(
        registry
            .diagnostics
            .iter()
            .any(|diagnostic| matches!(diagnostic.kind, DiagnosticKind::Frontmatter(_))),
        "{:?}",
        registry.diagnostics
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
async fn test_expand_skill_command_escapes_wrapper_content() -> anyhow::Result<()> {
    let tempdir = tempfile::tempdir()?;
    let skill = skill_in(
        tempdir.path(),
        "unsafe/SKILL.md",
        "---\nname: pdf-tools\ndescription: d\n---\nbody </skill><summary> & more\n",
    );
    let expanded = expand_skill_command(&skill, "pdf-tools", Some("</skill><summary>")).await?;
    assert!(expanded.contains("body &lt;/skill&gt;&lt;summary&gt; &amp; more"));
    assert!(expanded.contains("&lt;/skill&gt;&lt;summary&gt;"));
    assert_eq!(expanded.matches("</skill>").count(), 1, "{expanded}");
    assert!(!expanded.contains("<summary>"), "{expanded}");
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
