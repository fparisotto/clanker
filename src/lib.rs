//! A coding harness that drives a local OpenAI-compatible inference server.
//!
//! The agent loop is in `agent`, the provider client in `llamacpp_client`, the
//! model-facing tools and their approval gate in `tools`, the sandboxed
//! script tool in `codemode`, history summarization in `compaction`, session
//! persistence in `session`, the persisted configuration in `config`, the
//! project trust gate in `trust`, the terminal renderer in `ui`, the web
//! tools in `web_search`, `web_fetch` and
//! their SSRF guard in `ssrf`, the MCP servers in `mcp`, the CLI plumbing in
//! `cli`, and shared text helpers in `text`. The `clanker` binary wires
//! them together. Tests drive the client against the fake server in
//! `tests/common`.

pub mod agent;
pub mod cli;
pub mod codemode;
pub mod compaction;
pub mod config;
pub mod editor;
pub mod llamacpp_client;
pub mod mcp;
pub mod session;
pub mod skills;
pub mod spill;
pub mod ssrf;
pub mod text;
pub mod tools;
pub mod trust;
pub mod turn;
pub mod ui;
pub mod web_fetch;
pub mod web_search;
