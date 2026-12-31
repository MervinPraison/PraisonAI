//! Provider for OpenAI's Responses API.
//!
//! `request` writes the request, `reply` reads the answer, whole or streamed.
//!
//! Requests are sent with `store: false`, so the server has no state to go on
//! from: each one holds the whole conversation, with the reasoning of the model in
//! encrypted form. `reply` notes that reasoning in the first tool call of a message
//! ([`ToolCall::extra_content`](super::ToolCall::extra_content)), and `request`
//! sends it back.

mod reply;
mod request;

use serde_json::Value;

use super::driver::{impl_provider, Driver, Fallback, Wire};
use super::endpoint::Endpoint;
use super::http::{Service, OPENAI};
use super::openai::warn_if_temperature_is_ignored;
use super::{LlmConfig, LlmRequest, LlmResponse};
use crate::error::LlmFailure;

/// The key of ours in [`ToolCall::extra_content`](super::ToolCall::extra_content).
pub(super) const EXTRA: &str = "praisonai_openai";

/// OpenAI through its Responses API.
///
/// Unlike with Chat Completions, models from GPT-5.4 on can reason and use tools
/// in the same request, and keep their reasoning between the calls of a turn.
///
/// [`provider_for`](super::provider_for) picks it for OpenAI's own models.
///
/// With a base URL it calls that server, which has to offer this API. A
/// restricted API key of OpenAI needs write permission for Responses
/// (`api.responses.write`).
///
/// ```rust,no_run
/// use praisonai::{Agent, LlmConfig, OpenAiResponsesProvider};
/// use std::sync::Arc;
///
/// # #[tokio::main]
/// # async fn main() -> praisonai::Result<()> {
/// let config = LlmConfig::new("gpt-6-luna").reasoning_effort("low");
/// let provider = Arc::new(OpenAiResponsesProvider::new(config));
/// let agent = Agent::new().llm_provider(provider).build()?;
/// println!("{}", agent.chat("Hello!").await?);
/// # Ok(())
/// # }
/// ```
///
/// Every request holds the whole conversation and is sent with `store: false`:
/// OpenAI does not save it for later requests. By default it still keeps logs to
/// detect abuse, for up to 30 days.
///
/// If you store conversations yourself, store the tool calls of assistant messages
/// with their [`extra_content`](super::ToolCall::extra_content). It has the
/// encrypted reasoning, which the model gets back with the results of its tools.
/// Without it the conversation still works, but the model has to think again. The
/// agent's memory and [`Session`](crate::Session) keep it.
///
/// Failed calls are reported and retried as by [`OpenAiProvider`](super::OpenAiProvider).
pub struct OpenAiResponsesProvider(Driver<Responses>);

impl OpenAiResponsesProvider {
    /// Create a new provider
    pub fn new(config: LlmConfig) -> Self {
        warn_if_temperature_is_ignored(&config);
        Self(Driver::new(config))
    }
}

/// The Responses API.
struct Responses;

impl Wire for Responses {
    const SERVICE: &'static Service = &OPENAI;
    const FALLBACKS: &'static [Fallback] = request::FALLBACKS;
    const REPAIRS: &'static [Fallback] = request::REPAIRS;
    type Stream = reply::Answer;

    fn path(_: &LlmConfig, _: bool) -> Vec<String> {
        vec!["responses".into()]
    }

    fn body(
        config: &LlmConfig,
        request: LlmRequest<'_>,
        endpoint: &Endpoint,
        stream: bool,
    ) -> Result<Value, LlmFailure> {
        request::body(config, request, endpoint, stream)
    }

    fn read(body: &[u8], may_be_empty: bool) -> Result<LlmResponse, LlmFailure> {
        reply::read(body, may_be_empty)
    }
}

impl_provider!(OpenAiResponsesProvider {
    supports_output_schema
});
