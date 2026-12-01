//! The tools the model can call: the schemas advertised to the provider, and
//! the dispatch that executes the calls.

use grep_regex::RegexMatcher;
use grep_searcher::Searcher;
use grep_searcher::sinks::UTF8;
use ignore::WalkBuilder;
use ignore::overrides::OverrideBuilder;
use schemars::JsonSchema;
use schemars::generate::SchemaSettings;
use serde::Deserialize;
use serde::Deserializer;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Map;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::LazyLock;
use std::time::Duration;
use tokio::fs::File;
use tokio::io::AsyncBufReadExt;
use tokio::io::AsyncReadExt;
use tokio::io::BufReader;
use tokio::process::Command;
use tokio::time::timeout;

use crate::llamacpp_client::{ChatCompletionTool, FunctionTool};

pub const TOOL_READ_FILE: &str = "read_file";
pub const TOOL_WRITE_FILE: &str = "write_file";
pub const TOOL_EDIT_FILE: &str = "edit_file";
pub const TOOL_LIST_DIR: &str = "list_dir";
pub const TOOL_GREP: &str = "grep";
pub const TOOL_SHELL: &str = "shell";

const READ_FILE_MAX_BYTES: usize = 50 * 1024;
const READ_FILE_MAX_LINE_BYTES: usize = 4096;
const READ_FILE_COUNT_MAX_BYTES: usize = 4 * 1024 * 1024;
const GREP_MAX_MATCHES: usize = 200;
const GREP_MAX_LINE_CHARS: usize = 500;
const SHELL_MAX_OUTPUT_LINES: usize = 500;
const SHELL_MAX_OUTPUT_BYTES: usize = 30 * 1024;
pub const SHELL_DEFAULT_TIMEOUT_SECS: u64 = 120;

/// Tool outcome: content on success, error text on failure. Errors are
/// strings because the model reads them as the tool result.
pub type ToolCallResult = Result<String, String>;

/// The set of tools the agent may use in a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ToolPolicy {
    /// All tools, including write_file, edit_file and shell.
    ReadWrite,
    /// Only read_file, list_dir and grep. Write tools are refused at dispatch.
    ReadOnly,
}

impl ToolPolicy {
    /// True when the policy permits dispatching this tool.
    pub fn allows(self, name: &str) -> bool {
        match self {
            Self::ReadWrite => true,
            Self::ReadOnly => matches!(name, TOOL_READ_FILE | TOOL_LIST_DIR | TOOL_GREP),
        }
    }

    /// The slot of this policy in the schema index.
    fn slot(self) -> usize {
        usize::from(self == Self::ReadWrite)
    }

    /// The tool schemas to advertise to the provider for this policy, in `mode`.
    pub fn schemas(self, mode: SchemaMode) -> Vec<ChatCompletionTool> {
        let mut tools = vec![
            ChatCompletionTool::Function {
                function: read_file_tool(mode),
            },
            ChatCompletionTool::Function {
                function: list_dir_tool(mode),
            },
            ChatCompletionTool::Function {
                function: grep_tool(mode),
            },
        ];
        if self == Self::ReadWrite {
            tools.push(ChatCompletionTool::Function {
                function: write_file_tool(mode),
            });
            tools.push(ChatCompletionTool::Function {
                function: edit_file_tool(mode),
            });
            tools.push(ChatCompletionTool::Function {
                function: shell_tool(mode),
            });
        }
        tools
    }
}

/// Execute one tool call: refuse tools outside the policy, check the JSON
/// arguments against the schema advertised for the tool, dispatch.
///
/// A schema failure is an error the model reads as the tool result, so it can
/// resend a well shaped call in the same turn. The tool never runs on a
/// rejected call.
pub async fn handle_tool_call(
    policy: ToolPolicy,
    mode: SchemaMode,
    root_dir: &Path,
    name: &str,
    raw_args: &str,
) -> ToolCallResult {
    let schemas = mode.schemas_for(policy);
    let Some(schema) = schemas.get(name) else {
        return Err(policy_refusal(policy, name, schemas));
    };
    // Guards a drift between `allows` and the schemas of the policy: a tool the
    // policy advertises must be a tool the policy permits.
    if !policy.allows(name) {
        return Err(policy_refusal(policy, name, schemas));
    }
    let args = parse_tool_args(name, raw_args)?;
    validate_tool_args(name, schema, &args)?;

    match name {
        TOOL_GREP => tool_call_grep(&parse_args(name, args)?).await,
        TOOL_WRITE_FILE => tool_call_write_file(root_dir, &parse_args(name, args)?).await,
        TOOL_LIST_DIR => tool_call_list_dir(&parse_args(name, args)?).await,
        TOOL_READ_FILE => tool_call_read_file(&parse_args(name, args)?).await,
        TOOL_EDIT_FILE => tool_call_edit_file(root_dir, &parse_args(name, args)?).await,
        TOOL_SHELL => tool_call_shell(&parse_args(name, args)?).await,
        _ => Err(unknown_tool(name, schemas)),
    }
}

/// The last gate: the validated JSON becomes the struct the dispatch reads. A
/// failure here means the schema and the struct disagree, which is a bug in this
/// crate, not a bad call from the model.
pub fn parse_args<T>(name: &str, args: Value) -> Result<T, String>
where
    T: DeserializeOwned,
{
    serde_json::from_value(args)
        .map_err(|err| format!("Schema for tool '{name}' does not match its arguments: {err}"))
}

/// The tools only the read-write policy advertises. A read-only session refuses
/// these by name; every other name is one the model invented.
const WRITE_ONLY_TOOLS: &[&str] = &[TOOL_WRITE_FILE, TOOL_EDIT_FILE, TOOL_SHELL];

/// The refusal for a tool name this policy does not advertise. A write tool the
/// policy gates gets the read-only refusal. A name no policy advertises is not a
/// policy question, so it gets the list of names the session can use.
fn policy_refusal(policy: ToolPolicy, name: &str, schemas: &BTreeMap<String, Value>) -> String {
    if !policy.allows(name) && WRITE_ONLY_TOOLS.contains(&name) {
        format!(
            "Tool '{name}' is not permitted in this session (read-only mode). Use only the tools \
            listed in the system prompt."
        )
    } else {
        unknown_tool(name, schemas)
    }
}

/// The refusal for a tool name the model was never given. Lists the names of
/// this policy, so a name that exists in no policy does not get read-only advice.
fn unknown_tool(name: &str, schemas: &BTreeMap<String, Value>) -> String {
    let available = schemas
        .keys()
        .map(String::as_str)
        .collect::<Vec<&str>>()
        .join(", ");
    format!("Unknown tool '{name}'. Available tools: {available}")
}

// ---------------------------------------------------------------------------
// Schema validation of the tool call arguments
// ---------------------------------------------------------------------------

/// Maximum number of property errors reported for one tool call. A payload that
/// is entirely wrong gets a short message, not a long one.
const MAX_VALIDATION_ERRORS: usize = 5;

/// Maximum schema nesting the validator walks. `edit_file` needs 3: object,
/// array, array items, item properties.
const MAX_SCHEMA_DEPTH: usize = 4;

/// Keywords the validator understands. A schema that uses any other keyword
/// fails loudly, so a tool cannot advertise a constraint the validator ignores.
const SUPPORTED_SCHEMA_KEYS: &[&str] = &[
    "additionalProperties",
    "default",
    "description",
    "format",
    "items",
    "maximum",
    "minimum",
    "properties",
    "required",
    "type",
];

/// The schema shape a session advertises, and the `strict` flag that goes with
/// it. Grammar-constrained decoding is a property of the engine, so the mode is
/// chosen per run: measure the engine before you turn it on, see
/// TOOL_CALL_VALIDATION_PLAN.md.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SchemaMode {
    /// The schema exactly as the argument structs generate it. Every
    /// OpenAI-compatible server accepts it, and validation is the only gate on
    /// the arguments.
    Standard,
    /// The same schema in the shape grammar-constrained decoding asks for: every
    /// property required, the optional ones written as nullable, `strict: true`
    /// on the tool. See `strictify`.
    Strict,
}

impl SchemaMode {
    /// The slot of this mode in the schema index.
    fn slot(self) -> usize {
        usize::from(self == Self::Strict)
    }

    /// The `strict` field of an advertised tool. `None` leaves the field out.
    fn strict_flag(self) -> Option<bool> {
        match self {
            Self::Standard => None,
            Self::Strict => Some(true),
        }
    }

    /// The schemas a session in this mode validates its tool calls against: the
    /// shape the session advertised is the shape it checks.
    fn schemas_for(self, policy: ToolPolicy) -> &'static BTreeMap<String, Value> {
        &SCHEMAS[policy.slot()][self.slot()]
    }
}

/// The six schemas of one policy in one mode, keyed by tool name. Built once:
/// every schema is generated from the struct the dispatch parses, so validation
/// runs on the values the model was shown.
fn schema_index(policy: ToolPolicy, mode: SchemaMode) -> BTreeMap<String, Value> {
    policy
        .schemas(mode)
        .into_iter()
        .filter_map(|tool| match tool {
            ChatCompletionTool::Function { function } => {
                Some((function.name, function.parameters.unwrap_or(Value::Null)))
            }
            ChatCompletionTool::Custom { .. } => None,
        })
        .collect()
}

/// Every advertised schema: `[read-only, read-write][standard, strict]`,
/// computed at first use.
static SCHEMAS: LazyLock<[[BTreeMap<String, Value>; 2]; 2]> = LazyLock::new(|| {
    [
        [
            schema_index(ToolPolicy::ReadOnly, SchemaMode::Standard),
            schema_index(ToolPolicy::ReadOnly, SchemaMode::Strict),
        ],
        [
            schema_index(ToolPolicy::ReadWrite, SchemaMode::Standard),
            schema_index(ToolPolicy::ReadWrite, SchemaMode::Strict),
        ],
    ]
});

/// Parse the `arguments` string of a tool call. An empty string is what the
/// servers send for a call with no arguments: treat it as an empty object so the
/// schema reports the missing required properties instead of a parse error.
pub fn parse_tool_args(name: &str, raw_args: &str) -> Result<Value, String> {
    if raw_args.trim().is_empty() {
        return Ok(Value::Object(Map::new()));
    }
    serde_json::from_str(raw_args).map_err(|err| {
        format!(
            "Invalid JSON arguments for tool '{name}': {err}. Arguments: {}",
            truncate(raw_args, 200)
        )
    })
}

fn truncate(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_owned();
    }
    let end = (0..=max)
        .rev()
        .find(|&i| text.is_char_boundary(i))
        .unwrap_or(0);
    format!("{}...", &text[..end])
}

/// The type name of a JSON value, for the model-facing messages.
fn json_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(number) if number.is_i64() || number.is_u64() => "an integer",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Accept an integer as a number or as a numeric string. Models serialize
/// numbers as strings, the schema allows both, so the dispatch must read both.
pub fn as_u64_lenient(value: &Value) -> Option<u64> {
    match value {
        Value::Number(number) => number.as_u64(),
        Value::String(text) => text.parse::<u64>().ok(),
        _ => None,
    }
}

/// The property-level failures collected for one tool call.
struct Validator<'a> {
    tool: &'a str,
    errors: Vec<String>,
    dropped: usize,
}

impl Validator<'_> {
    /// Record one failure, prefixed with the JSON path it concerns. The cap
    /// counts what it drops so the message can say so.
    fn push(&mut self, path: &str, message: String) {
        let text = if path.is_empty() {
            message
        } else {
            format!("{path}: {message}")
        };
        if self.errors.len() < MAX_VALIDATION_ERRORS {
            self.errors.push(text);
        } else {
            self.dropped += 1;
        }
    }

    /// A schema the validator cannot check. This is a bug in this crate, not a
    /// bad call from the model, so it is reported as its own error.
    fn schema_error(&self, detail: impl std::fmt::Display) -> String {
        format!("Schema for tool '{}' is invalid: {detail}", self.tool)
    }

    fn check_schema_keys(&self, schema: &Value) -> Result<(), String> {
        let Some(node) = schema.as_object() else {
            return Err(self.schema_error("every schema node must be an object".to_owned()));
        };
        for key in node.keys() {
            if !SUPPORTED_SCHEMA_KEYS.contains(&key.as_str()) {
                return Err(
                    self.schema_error(format!("keyword '{key}' is not supported by the validator"))
                );
            }
        }
        if node
            .get("additionalProperties")
            .is_some_and(|value| value.as_bool() != Some(false))
        {
            return Err(self.schema_error(
                "\"additionalProperties\" must be false: the validator rejects properties the \
                schema does not list"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    fn validate(
        &mut self,
        schema: &Value,
        value: &Value,
        path: &str,
        depth: usize,
    ) -> Result<(), String> {
        self.check_schema_keys(schema)?;
        if depth > MAX_SCHEMA_DEPTH {
            return Ok(());
        }
        let kinds = match schema.get("type") {
            None => return Ok(()),
            Some(Value::String(kind)) => vec![kind.as_str()],
            Some(Value::Array(list)) => {
                let mut kinds = Vec::with_capacity(list.len());
                for item in list {
                    kinds.push(item.as_str().ok_or_else(|| {
                        self.schema_error("\"type\" array entries must be strings")
                    })?);
                }
                if kinds.is_empty() {
                    return Err(self.schema_error("\"type\" array must not be empty"));
                }
                kinds
            }
            Some(_) => {
                return Err(self.schema_error("\"type\" must be a string or an array of strings"));
            }
        };
        if kinds.len() == 1 {
            return self.validate_kind(schema, value, path, depth, kinds[0]);
        }
        // A union type, which `schemars` generates for `Option<T>`. A union of
        // objects or arrays is not generated by this crate, so the validator does
        // not recurse into one.
        if kinds.iter().any(|kind| matches!(*kind, "object" | "array")) {
            return Err(self.schema_error(format!(
                "union type {} is not supported",
                join_types(&kinds)
            )));
        }
        // Check the value against the one kind it has: the bounds of the schema
        // (`minimum`, `maximum`) belong to that kind.
        if let Some(kind) = kinds.iter().copied().find(|kind| matches_type(value, kind)) {
            return self.validate_kind(schema, value, path, depth, kind);
        }
        self.push(
            path,
            format!("expected {}, got {}", join_types(&kinds), json_name(value)),
        );
        Ok(())
    }

    fn validate_kind(
        &mut self,
        schema: &Value,
        value: &Value,
        path: &str,
        depth: usize,
        kind: &str,
    ) -> Result<(), String> {
        match kind {
            "object" => self.validate_object(schema, value, path, depth)?,
            "array" => self.validate_array(schema, value, path, depth)?,
            "string" => {
                if !value.is_string() {
                    self.push(path, format!("expected a string, got {}", json_name(value)));
                }
            }
            "integer" => self.validate_integer(schema, value, path)?,
            "number" => {
                if !value.is_number() {
                    self.push(path, format!("expected a number, got {}", json_name(value)));
                }
            }
            "boolean" => {
                if !value.is_boolean() {
                    self.push(
                        path,
                        format!("expected a boolean, got {}", json_name(value)),
                    );
                }
            }
            "null" => {
                if !value.is_null() {
                    self.push(path, format!("expected null, got {}", json_name(value)));
                }
            }
            other => return Err(self.schema_error(format!("unsupported type '{other}'"))),
        }
        Ok(())
    }

    fn validate_object(
        &mut self,
        schema: &Value,
        value: &Value,
        path: &str,
        depth: usize,
    ) -> Result<(), String> {
        let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
            return Err(self.schema_error("an object schema needs \"properties\"".to_owned()));
        };
        let Some(object) = value.as_object() else {
            self.push(
                path,
                format!("expected an object, got {}", json_name(value)),
            );
            return Ok(());
        };
        let required: Vec<&str> = schema
            .get("required")
            .and_then(Value::as_array)
            .map(|keys| {
                keys.iter()
                    .map(|key| key.as_str().unwrap_or_default())
                    .collect()
            })
            .unwrap_or_default();
        for key in &required {
            match object.get(*key) {
                None => self.push(path, format!("missing required property \"{key}\"")),
                // A required property whose schema allows null is the strict-mode
                // form of an optional field: null is how the model says "not set".
                Some(Value::Null) if !properties.get(*key).is_some_and(schema_accepts_null) => {
                    self.push(path, format!("property \"{key}\" must not be null"))
                }
                Some(_) => {}
            }
        }
        for (key, child) in object {
            match properties.get(key) {
                Some(sub) => {
                    if child.is_null() {
                        // A null is the model's way of sending no value. A
                        // required property with a null was reported above.
                        if schema_accepts_null(sub) || required.contains(&key.as_str()) {
                            continue;
                        }
                    }
                    let child_path = if path.is_empty() {
                        key.clone()
                    } else {
                        format!("{path}.{key}")
                    };
                    self.validate(sub, child, &child_path, depth + 1)?;
                }
                None => self.push(path, format!("unknown property \"{key}\"")),
            }
        }
        Ok(())
    }

    fn validate_array(
        &mut self,
        schema: &Value,
        value: &Value,
        path: &str,
        depth: usize,
    ) -> Result<(), String> {
        let Some(items) = schema.get("items") else {
            return Err(self.schema_error("an array schema needs \"items\"".to_owned()));
        };
        let Some(array) = value.as_array() else {
            self.push(path, format!("expected an array, got {}", json_name(value)));
            return Ok(());
        };
        for (index, item) in array.iter().enumerate() {
            self.validate(items, item, &format!("{path}[{index}]"), depth + 1)?;
        }
        Ok(())
    }

    /// `integer` accepts a JSON number, a numeric string, and nothing else.
    /// Models serialize numbers as strings; the schema allows both, so the
    /// validator checks both. `minimum` and `maximum` come from the schema.
    fn validate_integer(
        &mut self,
        schema: &Value,
        value: &Value,
        path: &str,
    ) -> Result<(), String> {
        // Read the value as a signed integer so a negative number reaches the
        // bounds and gets the message about the bounds, not a type error.
        let number = match value {
            Value::Number(number) => number
                .as_i64()
                .map(i128::from)
                .or_else(|| number.as_u64().map(i128::from)),
            Value::String(text) => text.parse::<i128>().ok(),
            other => {
                self.push(
                    path,
                    format!("expected an integer, got {}", json_name(other)),
                );
                return Ok(());
            }
        };
        let Some(number) = number else {
            // A number with a fraction, a number outside the integer range, or a
            // string that is not a number.
            self.push(
                path,
                format!(
                    "expected an integer, got {}",
                    truncate(&value.to_string(), 40)
                ),
            );
            return Ok(());
        };
        if let Some(min) = schema.get("minimum") {
            let min = i128::from(self.schema_bound(min, "minimum")?);
            if number < min {
                self.push(path, format!("expected an integer >= {min}, got {number}"));
            }
        }
        if let Some(max) = schema.get("maximum") {
            let max = i128::from(self.schema_bound(max, "maximum")?);
            if number > max {
                self.push(path, format!("expected an integer <= {max}, got {number}"));
            }
        }
        Ok(())
    }

    /// A `minimum`/`maximum` bound. The bounds of this crate are small integers;
    /// a bound that is not a non-negative integer is a schema this validator
    /// cannot check.
    fn schema_bound(&self, bound: &Value, key: &str) -> Result<u64, String> {
        bound.as_u64().ok_or_else(|| {
            self.schema_error(format!(
                "\"{key}\" must be a non-negative integer, got {bound}"
            ))
        })
    }
}

/// Check the arguments of a tool call against the schema advertised for that
/// tool. `Ok(())` means the dispatch may run. Failures are model-facing: they
/// name the property path and the accepted shape, so the model can resend.
pub fn validate_tool_args(tool: &str, schema: &Value, args: &Value) -> Result<(), String> {
    let mut validator = Validator {
        tool,
        errors: Vec::new(),
        dropped: 0,
    };
    validator.validate(schema, args, "", 0)?;
    if validator.errors.is_empty() {
        return Ok(());
    }
    let mut message = format!(
        "Invalid arguments for tool '{tool}': {}",
        validator.errors.join("; ")
    );
    if validator.dropped > 0 {
        message.push_str(&format!("; (+{} more)", validator.dropped));
    }
    message.push_str(". Expected: ");
    message.push_str(&expected_shape(schema));
    Err(message)
}

/// Check a schema this crate advertises: every keyword is one the validator
/// understands and `additionalProperties` is false. A failure is a bug in this
/// crate, not a bad call from the model. Public for the integration tests, see
/// `test_support`.
#[doc(hidden)]
pub fn check_advertised_schema(tool: &str, schema: &Value) -> Result<(), String> {
    let validator = Validator {
        tool,
        errors: Vec::new(),
        dropped: 0,
    };
    validator.check_schema_keys(schema)
}

/// Maximum nesting the shape renderer walks. `edit_file` needs 3: object,
/// array, array items, item properties.
const MAX_SHAPE_DEPTH: usize = 3;

/// Render the accepted shape of a schema, for the model to resend. Derived from
/// the schema we advertise, so it cannot rot away from the real schema.
pub fn expected_shape(schema: &Value) -> String {
    shape_of(schema, 0)
}

fn shape_of(schema: &Value, depth: usize) -> String {
    let kinds = shape_kinds(schema);
    match kinds.as_deref() {
        Some("object") => {
            let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
                return "object".to_owned();
            };
            if depth >= MAX_SHAPE_DEPTH {
                return "object".to_owned();
            }
            let required = schema.get("required").and_then(Value::as_array);
            let parts: Vec<String> = properties
                .iter()
                .map(|(key, sub)| {
                    let required = required.is_some_and(|list| {
                        list.iter().any(|item| item.as_str() == Some(key.as_str()))
                    });
                    let mark = if required { "" } else { "?" };
                    format!("\"{key}\"{mark}: {}", shape_of(sub, depth + 1))
                })
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        Some("array") => match schema.get("items") {
            Some(items) => format!("array of {}", shape_of(items, depth + 1)),
            None => "array".to_owned(),
        },
        Some(kinds) => kinds.to_owned(),
        None => "any".to_owned(),
    }
}

/// The `type` of a schema as the words the shape string uses: `integer`, or
/// `integer|null` for the union `schemars` generates for `Option<T>`.
fn shape_kinds(schema: &Value) -> Option<String> {
    match schema.get("type")? {
        Value::String(kind) => Some(kind.to_owned()),
        Value::Array(list) => {
            let kinds: Vec<&str> = list.iter().filter_map(Value::as_str).collect();
            if kinds.is_empty() {
                None
            } else {
                Some(kinds.join("|"))
            }
        }
        _ => None,
    }
}

/// Does this schema node accept a null? The strict-mode form of an optional
/// field is a required property whose type includes `"null"`.
fn schema_accepts_null(schema: &Value) -> bool {
    match schema.get("type") {
        Some(Value::Array(list)) => list.iter().any(|kind| kind.as_str() == Some("null")),
        Some(Value::String(kind)) => kind == "null",
        // A node with no `type` accepts any JSON value.
        _ => true,
    }
}

/// Does the value have the JSON type the schema asks for?
fn matches_type(value: &Value, kind: &str) -> bool {
    match kind {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "integer" => {
            value.as_u64().is_some()
                || value.as_i64().is_some()
                || value
                    .as_str()
                    .is_some_and(|text| text.parse::<u64>().is_ok())
        }
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        _ => false,
    }
}

/// `"an integer"`, `"a string or null"`: types as prose, for error messages.
fn join_types(kinds: &[&str]) -> String {
    kinds
        .iter()
        .map(|kind| match *kind {
            "integer" | "number" => "an integer",
            "string" => "a string",
            "boolean" => "a boolean",
            "null" => "null",
            other => other,
        })
        .collect::<Vec<&str>>()
        .join(" or ")
}

// ---------------------------------------------------------------------------
// Tool arguments
//
// One struct per tool declares both the schema the model is given and the shape
// the dispatch reads, so the two cannot drift apart. The schema is generated by
// `schemars`; the dispatch deserializes the same struct.
// ---------------------------------------------------------------------------

/// Build the JSON Schema of a tool's arguments, in the shape `mode` advertises.
/// `inline_subschemas` keeps the schema free of `$ref`/`$defs`, which the
/// inference servers do not resolve. The `meta_schema` URI is dropped: the
/// provider knows what it is sent.
fn tool_schema<T: JsonSchema>(mode: SchemaMode) -> Value {
    let settings = SchemaSettings::default().with(|settings| {
        settings.meta_schema = None;
        settings.inline_subschemas = true;
    });
    let mut schema = Value::from(settings.into_generator().into_root_schema_for::<T>());
    // The title is the name of the Rust struct, the description is its doc
    // comment. Neither says anything to the model, and the validator rejects a
    // keyword it cannot check.
    if let Some(object) = schema.as_object_mut() {
        object.remove("title");
        object.remove("description");
    }
    if mode == SchemaMode::Strict {
        strictify(&mut schema);
    }
    schema
}

/// Rewrite a generated schema into the shape grammar-constrained decoding asks
/// for. `strict: true` is a promise about the arguments the server produces, so
/// the schema has to state exactly that shape:
/// - every property of an object is `required`. The fields the tools treat as
///   optional already carry `"type": ["integer", "null"]`, so a null is their
///   way of saying "not set": `schema_accepts_null` and `optional_u64_lenient`
///   read it that way;
/// - every object closes with `additionalProperties: false`;
/// - `default` is dropped. It tells a reader how to fill an absent field, and we
///   read the arguments ourselves.
///
/// `minimum`, `maximum` and `format` stay: the validator checks the bounds, and
/// a grammar builder that ignores them loses no shape.
fn strictify(schema: &mut Value) {
    let Some(object) = schema.as_object_mut() else {
        return;
    };
    object.remove("default");
    if let Some(mut items) = object.remove("items") {
        strictify(&mut items);
        object.insert("items".to_owned(), items);
    }
    let Some(mut properties) = object.remove("properties") else {
        return;
    };
    if let Some(map) = properties.as_object_mut() {
        for (_, child) in map.iter_mut() {
            strictify(child);
        }
        let names = map.keys().map(|key| Value::String(key.clone())).collect();
        object.insert("required".to_owned(), Value::Array(names));
    }
    object.insert("properties".to_owned(), properties);
    object.insert("additionalProperties".to_owned(), Value::Bool(false));
}

/// Accept an integer the model sent as a numeric string, and `null` on an
/// optional field as no value. The schema validator has already rejected any
/// other shape, so this only has to read the two the schema allows.
fn optional_u64_lenient<'de, D>(deserializer: D) -> Result<Option<u64>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    if value.is_null() {
        return Ok(None);
    }
    as_u64_lenient(&value)
        .map(Some)
        .ok_or_else(|| serde::de::Error::custom("expected an integer, or an integer as a string"))
}

/// The `read_file` arguments. Public, with public fields, so the integration
/// tests can read what the dispatch deserialized, see `test_support`.
#[doc(hidden)]
#[derive(Debug, JsonSchema, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadFileArgs {
    /// Path of the file, relative to the working directory or absolute.
    pub path: String,
    /// The 1-based line number to start reading from. Defaults to 1 if omitted.
    #[serde(default, deserialize_with = "optional_u64_lenient")]
    pub offset: Option<u64>,
    /// The maximum number of lines to read. Use to avoid overflowing context on large files.
    #[serde(default, deserialize_with = "optional_u64_lenient")]
    pub limit: Option<u64>,
}

/// The `write_file` arguments. Public, with public fields, so the integration
/// tests can read what the dispatch deserialized, see `test_support`.
#[doc(hidden)]
#[derive(Debug, JsonSchema, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WriteFileArgs {
    /// Path to the file to write (relative or absolute)
    pub path: String,
    /// Content to write to the file
    pub content: String,
}

#[derive(Debug, JsonSchema, Deserialize)]
#[serde(deny_unknown_fields)]
struct ListDirArgs {
    /// Path of the directory, relative to the working directory or absolute.
    path: String,
}

#[derive(Debug, JsonSchema, Deserialize)]
#[serde(deny_unknown_fields)]
struct GrepArgs {
    /// Root directory for the search to start
    root: String,
    /// Glob pattern to filter target files
    glob: String,
    /// Regex pattern to match text to search on
    regex: String,
}

/// The `shell` arguments. Public, with public fields, so the integration tests
/// can read what the dispatch deserialized, see `test_support`.
#[doc(hidden)]
#[derive(Debug, JsonSchema, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShellArgs {
    /// Shell command to execute
    pub command: String,
    /// Timeout in seconds (optional, default 120)
    #[serde(default, deserialize_with = "optional_u64_lenient")]
    pub timeout: Option<u64>,
}

#[derive(Debug, Clone, JsonSchema, Deserialize)]
#[serde(deny_unknown_fields)]
struct Edit {
    /// Exact text for one targeted replacement. It must be unique in the original file and must not overlap with any other edits[].oldText in the same call.
    #[serde(rename = "oldText")]
    old_text: String,
    /// Replacement text for this targeted edit.
    #[serde(rename = "newText")]
    new_text: String,
}

#[derive(Debug, JsonSchema, Deserialize)]
#[serde(deny_unknown_fields)]
struct EditFileArgs {
    /// Path to the file to edit (relative or absolute)
    path: String,
    /// One or more targeted replacements. Each edit is matched against the original file, not incrementally. Do not include overlapping or nested edits. If two changes touch the same block or nearby lines, merge them into one edit instead.
    edits: Vec<Edit>,
}

fn read_file_tool(mode: SchemaMode) -> FunctionTool {
    FunctionTool {
        name: TOOL_READ_FILE.to_owned(),
        description: format!(
            "Read the contents of a text file. Returns a header line, then numbered lines in the format \
            `N | text`. The line numbers are not part of the file content. Output is truncated to \
            {READ_FILE_MAX_BYTES} bytes. Use offset/limit for large files. When you need the full file, continue \
            with offset until complete. A line longer than {READ_FILE_MAX_LINE_BYTES} bytes is cut at a \
            character boundary and marked `[line cut]`. The header total is a lower bound, such as \
            `of 5000+`, when the file is too large to count. A NUL byte in the first 8 KiB is refused as a \
            binary file, bytes that are not UTF-8 are shown as U+FFFD."
        ),
        parameters: Some(tool_schema::<ReadFileArgs>(mode)),
        strict: mode.strict_flag(),
    }
}

fn edit_file_tool(mode: SchemaMode) -> FunctionTool {
    FunctionTool {
        name: TOOL_EDIT_FILE.to_owned(),
        description: "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, \
            non-overlapping region of the original file. If two changes affect the same block or nearby lines, merge \
            them into one  edit instead of emitting overlapping edits. Do not include large unchanged regions just to \
            connect distant changes.".to_owned(),
        parameters: Some(tool_schema::<EditFileArgs>(mode)),
        strict: mode.strict_flag(),
    }
}

fn write_file_tool(mode: SchemaMode) -> FunctionTool {
    FunctionTool {
        name: TOOL_WRITE_FILE.to_owned(),
        description:
            "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically \
            creates parent directories.".to_owned(),
        parameters: Some(tool_schema::<WriteFileArgs>(mode)),
        strict: mode.strict_flag(),
    }
}

fn list_dir_tool(mode: SchemaMode) -> FunctionTool {
    FunctionTool {
        name: TOOL_LIST_DIR.to_owned(),
        description: "List the entries of a directory, sorted by path. Directory names end with '/'. Entries that \
            .gitignore excludes and the .git directory are not listed."
            .to_owned(),
        parameters: Some(tool_schema::<ListDirArgs>(mode)),
        strict: mode.strict_flag(),
    }
}

fn grep_tool(mode: SchemaMode) -> FunctionTool {
    FunctionTool {
        name: TOOL_GREP.to_owned(),
        description: format!(
            "Search for a pattern (regex) in a glob (to filter target files) at a given root dir, execute deep \
            search by default. Returns at most {GREP_MAX_MATCHES} matching lines. A matched line longer than \
            {GREP_MAX_LINE_CHARS} characters is cut."
        ),
        parameters: Some(tool_schema::<GrepArgs>(mode)),
        strict: mode.strict_flag(),
    }
}

fn shell_tool(mode: SchemaMode) -> FunctionTool {
    FunctionTool {
        name: TOOL_SHELL.to_owned(),
        description: format!(
            "Execute a shell command in the current working directory with the user's shell ($SHELL), or 'sh' \
            when SHELL is not set. Returns the exit status, stdout and stderr. Each of stdout and stderr is \
            truncated to its last {SHELL_MAX_OUTPUT_LINES} lines or {} KiB, whichever is smaller. The command is \
            killed after {SHELL_DEFAULT_TIMEOUT_SECS} seconds unless 'timeout' sets another limit.",
            SHELL_MAX_OUTPUT_BYTES / 1024
        ),
        parameters: Some(tool_schema::<ShellArgs>(mode)),
        strict: mode.strict_flag(),
    }
}

async fn is_inside_root(root: &Path, path: &Path) -> anyhow::Result<bool> {
    let canonical_root = tokio::fs::canonicalize(root).await?;
    let mut existing = path;
    let mut missing = Vec::new();
    while !tokio::fs::try_exists(existing).await? {
        let (Some(parent), Some(name)) = (existing.parent(), existing.file_name()) else {
            return Ok(false);
        };
        missing.push(name);
        existing = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
    }
    let mut canonical_path = tokio::fs::canonicalize(existing).await?;
    canonical_path.extend(missing.iter().rev());
    Ok(canonical_path.starts_with(&canonical_root))
}

/// Keep the tail of command output: the last `max_lines` lines, capped at
/// `max_bytes`. Public for the integration tests, see `test_support`.
#[doc(hidden)]
pub fn keep_tail(text: &str, max_lines: usize, max_bytes: usize) -> String {
    let total_lines = text.lines().count();
    let mut kept = Vec::new();
    let mut bytes = 0;
    for line in text.lines().rev() {
        if kept.len() == max_lines || bytes + line.len() + 1 > max_bytes {
            break;
        }
        bytes += line.len() + 1;
        kept.push(line);
    }
    if kept.len() == total_lines {
        return text.to_owned();
    }
    if let (true, Some(last)) = (kept.is_empty(), text.lines().last()) {
        let start = (last.len().saturating_sub(max_bytes)..last.len())
            .find(|&i| last.is_char_boundary(i))
            .unwrap_or(last.len());
        return format!(
            "[Output truncated: showing the end of the last line, {total_lines} lines in total]\n{}",
            &last[start..]
        );
    }
    kept.reverse();
    format!(
        "[Output truncated: showing the last {} of {total_lines} lines]\n{}",
        kept.len(),
        kept.join("\n")
    )
}

async fn tool_call_shell(args: &ShellArgs) -> ToolCallResult {
    let command = args.command.as_str();
    let limit = args.timeout;
    let shell = std::env::var("SHELL").unwrap_or_else(|_| "sh".to_string());
    let child = Command::new(shell)
        .arg("-c")
        .arg(command)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|err| format!("Failed to spawn command, error: {err}"))?;

    let duration = Duration::from_secs(limit.unwrap_or(SHELL_DEFAULT_TIMEOUT_SECS));

    match timeout(duration, child.wait_with_output()).await {
        Ok(Ok(output)) => {
            let stdout = keep_tail(
                &String::from_utf8_lossy(&output.stdout),
                SHELL_MAX_OUTPUT_LINES,
                SHELL_MAX_OUTPUT_BYTES,
            );
            let stderr = keep_tail(
                &String::from_utf8_lossy(&output.stderr),
                SHELL_MAX_OUTPUT_LINES,
                SHELL_MAX_OUTPUT_BYTES,
            );
            if output.status.success() {
                Ok(format!(
                    "--- SUCCESS ---\n\nSTDOUT:\n{}\n\nSTDERR:\n{}",
                    stdout, stderr
                ))
            } else {
                Err(format!(
                    "--- FAILED (Status: {}) ---\n\nSTDOUT:\n{}\n\nSTDERR:\n{}",
                    output.status, stdout, stderr
                ))
            }
        }
        Ok(Err(e)) => Err(format!("Failed to wait on child: {}", e)),
        Err(_) => Err(format!(
            "Process took longer than {:?} and was killed.",
            duration
        )),
    }
}

async fn tool_call_write_file(root_dir: &Path, args: &WriteFileArgs) -> ToolCallResult {
    let path_str = args.path.as_str();
    let path = std::path::Path::new(path_str);
    if !is_inside_root(root_dir, path).await.map_err(|err| {
        format!(
            "Fail to check if path '{}' is inside root dir '{}', error: {err}",
            path.display(),
            root_dir.display()
        )
    })? {
        return Err(format!(
            "Path '{}' is not a child of root dir '{}', only sub paths are allowed",
            path.display(),
            root_dir.display()
        ));
    }
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(parent_dir) = parent {
        tokio::fs::create_dir_all(parent_dir)
            .await
            .map_err(|e| format!("Failed to create parent directories for {path_str}: {e}"))?;
    }
    let content = args.content.as_str();
    tokio::fs::write(path, content)
        .await
        .map_err(|e| format!("Failed to save content to path {path_str}: {e}"))?;
    Ok(format!(
        "Successfully wrote {} bytes to {path_str}",
        content.len()
    ))
}

/// Read one line into `buf`, its line ending removed. `None` at end of file, else
/// whether the line is longer than `READ_FILE_MAX_LINE_BYTES`, in which case its
/// bytes are cut there and the rest of the line is read and dropped: memory stays
/// bounded. `tool_call_read_file` takes the cut text at a character boundary.
async fn read_line_capped(
    reader: &mut BufReader<File>,
    buf: &mut Vec<u8>,
) -> std::io::Result<Option<bool>> {
    buf.clear();
    // Two bytes over the cap leave room for a `\r\n` after a line of exactly the cap.
    let cap = READ_FILE_MAX_LINE_BYTES + 2;
    let read = (&mut *reader)
        .take(cap as u64)
        .read_until(b'\n', buf)
        .await?;
    if read == 0 {
        return Ok(None);
    }
    if buf.ends_with(b"\n") {
        buf.pop();
        if buf.ends_with(b"\r") {
            buf.pop();
        }
    } else if read == cap {
        skip_line(reader).await?;
    }
    let cut = buf.len() > READ_FILE_MAX_LINE_BYTES;
    buf.truncate(READ_FILE_MAX_LINE_BYTES);
    Ok(Some(cut))
}

/// Read and drop the rest of the current line.
async fn skip_line(reader: &mut BufReader<File>) -> std::io::Result<()> {
    loop {
        let chunk = reader.fill_buf().await?;
        if chunk.is_empty() {
            return Ok(());
        }
        if let Some(index) = chunk.iter().position(|byte| *byte == b'\n') {
            reader.consume(index + 1);
            return Ok(());
        }
        let len = chunk.len();
        reader.consume(len);
    }
}

/// Count the lines left in the reader. The flag is `false` when the count stops
/// at `READ_FILE_COUNT_MAX_BYTES` before end of file: the count is then a lower
/// bound.
async fn count_lines(reader: &mut BufReader<File>) -> std::io::Result<(u64, bool)> {
    let mut count = 0u64;
    let mut scanned = 0usize;
    let mut last = b'\n';
    loop {
        let chunk = reader.fill_buf().await?;
        if chunk.is_empty() {
            // A last line without a line ending is still a line.
            return Ok((count + u64::from(last != b'\n'), true));
        }
        if scanned >= READ_FILE_COUNT_MAX_BYTES {
            return Ok((count, false));
        }
        count += chunk.iter().filter(|byte| **byte == b'\n').count() as u64;
        last = chunk[chunk.len() - 1];
        scanned += chunk.len();
        let len = chunk.len();
        reader.consume(len);
    }
}

async fn tool_call_read_file(args: &ReadFileArgs) -> ToolCallResult {
    // `limit: 0` asks for no lines, which no caller means: clamp to one, like `offset`.
    let limit = args.limit.map(|limit| limit.max(1));
    let offset = args.offset.unwrap_or(1).max(1);

    let path = Path::new(&args.path);
    let read_error = |err: std::io::Error| {
        format!(
            "Fail to read file content, path: {}, error: {err}",
            path.display()
        )
    };
    let mut reader = BufReader::new(File::open(path).await.map_err(read_error)?);
    // Binary detection is a NUL byte in the first `BufReader` buffer, 8 KiB. A NUL
    // past it, and every byte that is not UTF-8, is read as text: the tool never
    // refuses a file over its encoding.
    if reader.fill_buf().await.map_err(read_error)?.contains(&0) {
        return Err(format!(
            "File is binary, it contains a NUL byte: {}",
            path.display()
        ));
    }

    let mut buf = Vec::new();
    let mut window = String::new();
    let mut lines = 0u64;
    let mut shown = 0u64;
    let at_eof = loop {
        let Some(cut) = read_line_capped(&mut reader, &mut buf)
            .await
            .map_err(read_error)?
        else {
            break true;
        };
        lines += 1;
        if lines < offset {
            continue;
        }
        let text = String::from_utf8_lossy(&buf);
        // The cut of a long line is taken at a character boundary, so the character
        // that crosses the cap is dropped, not shown as U+FFFD.
        let end = if cut {
            (0..=READ_FILE_MAX_LINE_BYTES)
                .rev()
                .find(|index| text.is_char_boundary(*index))
                .unwrap_or(0)
        } else {
            text.len()
        };
        let mark = if cut { " [line cut]" } else { "" };
        window.push_str(&format!("{lines:4} | {}{mark}\n", &text[..end]));
        shown += 1;
        if window.len() > READ_FILE_MAX_BYTES || limit.is_some_and(|limit| shown >= limit) {
            break false;
        }
    };

    let (rest, exact) = if at_eof {
        (0, true)
    } else {
        count_lines(&mut reader).await.map_err(read_error)?
    };
    let total = lines + rest;
    if total == 0 {
        return Ok("(File is empty)".to_owned());
    }
    if shown == 0 {
        return Ok(format!(
            "(Offset {offset} is beyond end of file. Total lines: {total})"
        ));
    }

    let end_line = offset + shown - 1;
    let header = if exact && end_line >= total {
        format!("[Showing lines {offset} - {end_line} of {total} (End of file)]")
    } else {
        let plus = if exact { "" } else { "+" };
        format!(
            "[Showing lines {offset} - {end_line} of {total}{plus} (limit {}). Use offset={} to continue.]",
            limit.unwrap_or(shown),
            end_line + 1
        )
    };
    Ok(format!("{header}\n{window}"))
}

async fn tool_call_list_dir(args: &ListDirArgs) -> ToolCallResult {
    let path = Path::new(&args.path);

    if !tokio::fs::metadata(path)
        .await
        .map_err(|err| format!("Unable to list dir, path: {}, error: {err}", path.display()))?
        .is_dir()
    {
        return Err(format!("Not a directory: {}", path.display()));
    }

    let walker = WalkBuilder::new(path)
        .max_depth(Some(1))
        .hidden(false)
        .require_git(false)
        .filter_entry(|entry| entry.file_name() != ".git")
        .build();
    let mut entries = Vec::new();
    let mut errors = Vec::new();
    for entry_result in walker {
        match entry_result {
            Ok(entry) if entry.depth() == 0 => {}
            Ok(entry) => {
                let suffix = if entry.file_type().is_some_and(|ft| ft.is_dir()) {
                    "/"
                } else {
                    ""
                };
                entries.push(format!("{}{suffix}", entry.path().display()));
            }
            Err(err) => errors.push(err.to_string()),
        }
    }
    entries.sort();

    let mut output = String::new();
    if entries.is_empty() {
        output.push_str("(Directory is empty)\n");
    }
    for entry in entries {
        output.push_str(&format!("{entry}\n"));
    }
    if !errors.is_empty() {
        output.push_str("Errors:\n");
        for err in errors {
            output.push_str(&format!("{err}\n"));
        }
    }
    Ok(output)
}

async fn tool_call_grep(args: &GrepArgs) -> ToolCallResult {
    let root = Path::new(&args.root);
    let glob = args.glob.as_str();
    let regex = args.regex.as_str();

    let matcher = RegexMatcher::new(regex).map_err(|err| format!("Invalid regex, error: {err}"))?;

    let mut override_builder = OverrideBuilder::new(root);
    override_builder
        .add(glob)
        .map_err(|err| format!("Invalid glob, error: {err}"))?;
    let overrides = override_builder
        .build()
        .map_err(|err| format!("Invalid glob, error: {err}"))?;

    let walker = WalkBuilder::new(root)
        .overrides(overrides)
        .hidden(true)
        .git_ignore(true)
        .build();

    let mut searcher = Searcher::new();
    let mut output = String::new();
    let mut errors = Vec::new();
    let mut match_count = 0;

    for entry_result in walker {
        if match_count >= GREP_MAX_MATCHES {
            break;
        }
        let entry = match entry_result {
            Ok(entry) => entry,
            Err(err) => {
                errors.push(err.to_string());
                continue;
            }
        };
        if entry.file_type().is_some_and(|ft| ft.is_file()) {
            let path = entry.path();
            let mut file_output = String::new();
            let result = searcher.search_path(
                &matcher,
                path,
                UTF8(|lnum, line| {
                    let line = line.trim_end();
                    match line.char_indices().nth(GREP_MAX_LINE_CHARS) {
                        Some((cut, _)) => {
                            file_output.push_str(&format!("{lnum}:{} [line cut]\n", &line[..cut]))
                        }
                        None => file_output.push_str(&format!("{lnum}:{line}\n")),
                    }
                    match_count += 1;
                    Ok(match_count < GREP_MAX_MATCHES)
                }),
            );
            if let Err(err) = result {
                errors.push(format!("{}: {err}", path.display()));
            }
            if !file_output.is_empty() {
                output.push_str(&format!("{}\n", path.display()));
                output.push_str(&format!("{file_output}\n"));
            }
        }
    }

    if match_count >= GREP_MAX_MATCHES {
        output.push_str(&format!(
            "[Search stopped after {GREP_MAX_MATCHES} matches. Refine the regex or the glob.]\n"
        ));
    }
    if !errors.is_empty() {
        output.push_str("Errors:\n");
        for err in errors {
            output.push_str(&format!("{err}\n"));
        }
    }

    Ok(output)
}

async fn tool_call_edit_file(root_dir: &Path, args: &EditFileArgs) -> ToolCallResult {
    let path = Path::new(&args.path);

    if !is_inside_root(root_dir, path).await.map_err(|err| {
        format!(
            "Fail to check if path '{}' is inside root dir '{}', error: {err}",
            path.display(),
            root_dir.display()
        )
    })? {
        return Err(format!(
            "Path '{}' is not a child of root dir '{}', only sub paths are allowed",
            path.display(),
            root_dir.display()
        ));
    }

    let edits = &args.edits;
    if edits.is_empty() {
        return Err("Missing or invalid 'edits' argument (must be a non-empty array)".to_owned());
    }

    let old_content = tokio::fs::read_to_string(&path).await.map_err(|e| {
        format!(
            "Could not read file at path: {}, error: {e}",
            path.to_string_lossy()
        )
    })?;

    let mut spans: Vec<(usize, usize, usize, Edit)> = Vec::with_capacity(edits.len());
    for (edit_index, edit) in edits.iter().enumerate() {
        let matches: Vec<_> = old_content.match_indices(&edit.old_text).collect();
        if matches.is_empty() {
            return Err(format!(
                "No match found in file content for target {}",
                edit.old_text
            ));
        }
        if matches.len() > 1 {
            return Err(format!(
                "More than one match for text '{}', refine your 'oldText' target",
                edit.old_text
            ));
        }
        let start = matches[0].0;
        spans.push((start, start + edit.old_text.len(), edit_index, edit.clone()));
    }

    spans.sort_by_key(|(start, _, _, _)| *start);
    for pair in spans.windows(2) {
        let (_, prev_end, prev_index, _) = &pair[0];
        let (this_start, _, this_index, _) = &pair[1];
        if this_start < prev_end {
            return Err(format!(
                "Overlapping edits: edits[{prev_index}] and edits[{this_index}] overlap, merge them into one edit \
                or target disjoint regions"
            ));
        }
    }

    let mut new_content = old_content.clone();
    for (start, end, _, edit) in spans.iter().rev() {
        new_content.replace_range(start..end, &edit.new_text);
    }

    if new_content == old_content {
        return Err(
            "No changes after edits been applyied, new and old content are the same".to_owned(),
        );
    }

    tokio::fs::write(&path, new_content).await.map_err(|e| {
        format!(
            "Could not write new content at path: {}, error: {e}",
            path.to_string_lossy()
        )
    })?;
    Ok(format!(
        "Successfully replaced {} block(s) in {}",
        edits.len(),
        path.to_string_lossy()
    ))
}

// ---------------------------------------------------------------------------
// Integration test surface
//
// The tool behaviour the model reaches is tested through `handle_tool_call` in
// `tests/tools.rs`. A few pieces have no model-facing entry point: the output
// truncation, the schema keys the validator accepts, and the structs the
// dispatch deserializes. They are public only for those tests, hidden from the
// documentation, and carry no stability promise.
// ---------------------------------------------------------------------------

#[doc(hidden)]
pub mod test_support {
    pub use super::{ReadFileArgs, ShellArgs, WriteFileArgs, check_advertised_schema, keep_tail};
}
