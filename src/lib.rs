//! A coding harness that drives a local OpenAI-compatible inference server.
//!
//! The agent loop is in `agent`, the provider client in `llamacpp_client`, the
//! model-facing tools in `tools`, history summarization in `compaction` and the
//! terminal renderer in `ui`. The `clanker` binary wires them together. Tests
//! drive the client against the fake server in `test_util`.

pub mod agent;
pub mod compaction;
pub mod llamacpp_client;
pub mod tools;
pub mod ui;

#[cfg(test)]
pub mod test_util;
