use clanker::cli::{Options, Slash, parse_slash_command, pick_model, resolve_settings};
use clanker::compaction::CompactionSettings;
use clanker::llamacpp_client::{Model, ModelsResponse, Object, RequestOptions};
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

fn options() -> Options {
    Options {
        model: None,
        show_reasoning: false,
        show_summary: false,
        context_window: None,
        reserve_tokens: None,
        keep_recent_tokens: None,
        no_auto_compact: false,
        read_only: false,
        tool_strict: false,
        yolo: false,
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
    // The quirk pinned: `/compactor` is not a command, the model reads it.
    assert_eq!(parse_slash_command("/compactor"), None);
    assert_eq!(parse_slash_command("/compactx"), None);
    assert_eq!(parse_slash_command("/dump extra"), None);
    assert_eq!(parse_slash_command("hello /dump"), None);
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
