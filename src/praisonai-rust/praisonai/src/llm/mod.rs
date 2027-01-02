//! LLM Provider abstraction for PraisonAI
//!
//! This module provides the LLM provider trait and implementations.
//! OpenAI-compatible endpoints, Anthropic and Gemini are called directly over HTTP.
//!
//! The types shared by every provider live here. The rest is split by concern:
//! `openai` (Chat Completions), `responses` (OpenAI's Responses API), `anthropic`
//! and `gemini` (providers and their request bodies), `route` (which of them
//! answers for a model), `driver` (what all of them do the same), `endpoint`
//! (URL, credentials, one call), `http` (client, URL rules, bounded reads),
//! `failure` (HTTP answer to typed error), `retry`, `reply` (Chat Completions
//! JSON to [`LlmResponse`], whole or streamed), `noted` (what a provider needs
//! back in the next request), `output` (what an answer must be), `schema` (checks
//! JSON against a schema), `strict` (OpenAI's rules for schemas) and `mock`.
//! `embedding` uses the same transport.
//!
//! To use several models or keys with automatic switching, see
//! [`FailoverProvider`](crate::failover::FailoverProvider).

use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::tools::ToolDefinition;

mod anthropic;
mod driver;
mod endpoint;
mod failure;
mod gemini;
mod http;
mod image;
mod mock;
mod noted;
mod openai;
mod output;
mod reply;
mod responses;
mod retry;
mod route;
mod schema;
mod strict;
#[cfg(test)]
pub(crate) mod test_server;

pub use anthropic::AnthropicProvider;
pub(crate) use endpoint::{Deadline, Endpoint};
pub(crate) use failure::{failure_from_error, failure_from_response, find_error, sanitize};
pub(crate) use http::{
    http_client, is_openai_host, printable_url, read_reply, resolve_base_url, transport_failure,
    warn_if_unencrypted, DEFAULT_CONNECT_TIMEOUT,
};
pub use gemini::GeminiProvider;
pub use image::ImageInput;
pub use mock::MockLlmProvider;
pub use openai::OpenAiProvider;
pub(crate) use output::without_fence;
pub use output::OutputSchema;
pub use route::provider_for;
pub(crate) use route::{provider_of, takes_temperature};
pub(crate) use reply::{invalid, parse_reply};
pub use responses::OpenAiResponsesProvider;
pub(crate) use retry::{jittered, with_retries, DEFAULT_MAX_RETRIES, MAX_RETRY_AFTER};

/// Message role in a conversation
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// System message (instructions)
    System,
    /// User message
    User,
    /// Assistant message
    Assistant,
    /// Tool/function result
    Tool,
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.serialize(f)
    }
}

/// A message in a conversation
///
/// Its JSON is that of Chat Completions. `content` is a list of parts when there
/// are images, and a plain text otherwise.
#[derive(Debug, Clone)]
pub struct Message {
    /// The role of the message sender
    pub role: Role,
    /// The content of the message
    pub content: String,
    /// Tool call ID (for tool responses)
    pub tool_call_id: Option<String>,
    /// Tool calls made by the assistant
    pub tool_calls: Option<Vec<ToolCall>>,
    /// The model's reasoning behind an assistant message, returned to the
    /// provider as it came or as `AfterLlm` hooks left it. DeepSeek rejects a conversation with tools without it.
    pub reasoning_content: Option<String>,
    /// Images that belong to the text. Only a user message can have some.
    pub images: Vec<ImageInput>,
}

impl Message {
    /// Create a system message
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            tool_call_id: None,
            tool_calls: None,
            reasoning_content: None,
            images: Vec::new(),
        }
    }

    /// Create a user message
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            tool_call_id: None,
            tool_calls: None,
            reasoning_content: None,
            images: Vec::new(),
        }
    }

    /// Add images, for a model that can see. A user message is the only one that
    /// can have some.
    pub fn with_images(mut self, images: impl IntoIterator<Item = ImageInput>) -> Self {
        self.images.extend(images);
        self
    }

    /// Create an assistant message
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            tool_call_id: None,
            tool_calls: None,
            reasoning_content: None,
            images: Vec::new(),
        }
    }

    /// Create a tool response message
    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            tool_call_id: Some(tool_call_id.into()),
            tool_calls: None,
            reasoning_content: None,
            images: Vec::new(),
        }
    }
}

/// Take out of the calls of a message what holds only for the message as the model
/// wrote it, and in that conversation. For a message whose reasoning was changed,
/// or that is kept while something before it is not.
///
/// That is the reasoning of Claude and of OpenAI's models. OpenAI drops what no
/// longer fits by itself, but the summary in it can be what a hook took out.
/// Gemini's thought signatures stay: its docs ask for them unchanged, and do not
/// say that they depend on what came before.
pub(crate) fn forget_context<'a>(calls: impl IntoIterator<Item = &'a mut ToolCall>) {
    noted::forget(calls);
}

/// Function details within a tool call
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    /// The tool/function name
    pub name: String,
    /// The arguments as JSON string
    pub arguments: String,
}

/// A tool call made by the LLM
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// Unique ID for this tool call
    pub id: String,
    /// The type of tool call (always "function" for now)
    #[serde(rename = "type")]
    pub call_type: String,
    /// The function details
    pub function: ToolCallFunction,
    /// What a gateway attached to the call, returned to it unchanged. Gemini 3
    /// and later puts a thought signature here and rejects a call without it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_content: Option<serde_json::Value>,
}

impl ToolCall {
    /// Create a new tool call
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            call_type: "function".to_string(),
            function: ToolCallFunction {
                name: name.into(),
                arguments: arguments.into(),
            },
            extra_content: None,
        }
    }

    /// Get the function name (convenience method)
    pub fn name(&self) -> &str {
        &self.function.name
    }

    /// Get the function arguments (convenience method)
    pub fn arguments(&self) -> &str {
        &self.function.arguments
    }
}

/// LLM response
///
/// Build it with `..Default::default()`, so that new fields do not break you.
#[derive(Debug, Clone, Default)]
pub struct LlmResponse {
    /// The response content
    pub content: String,
    /// Tool calls (if any)
    pub tool_calls: Vec<ToolCall>,
    /// Finish reason
    pub finish_reason: Option<String>,
    /// Usage statistics
    pub usage: Option<Usage>,
    /// The model's reasoning, if the provider sends it as `reasoning_content`.
    /// See [`Message::reasoning_content`].
    pub reasoning_content: Option<String>,
}

/// Token usage statistics
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Usage {
    /// Prompt tokens
    pub prompt_tokens: u32,
    /// Completion tokens
    pub completion_tokens: u32,
    /// Total tokens
    pub total_tokens: u32,
}

/// Default LLM model name used by `LlmConfig::default()`.
pub const DEFAULT_MODEL: &str = "gpt-6-luna";

/// LLM configuration
///
/// `Debug` output hides the API key. Serialized output contains it, so that a
/// saved configuration can be loaded again: treat it as a secret.
///
/// An unknown key is an error when a configuration is read. A misspelled
/// `max_tokens` would otherwise mean no limit without anybody noticing.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmConfig {
    /// Model name (e.g., "gpt-6-luna", "gpt-4o-mini", "claude-3-sonnet")
    pub model: String,
    /// API key. When absent, `OPENAI_API_KEY` from the environment is used
    /// (`ANTHROPIC_API_KEY` by [`AnthropicProvider`], `GEMINI_API_KEY` or
    /// `GOOGLE_API_KEY` by [`GeminiProvider`]),
    /// **also for a custom `base_url`**, as in the official OpenAI SDKs:
    /// gateways and proxies rely on that. Set an empty key to send none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Base URL (optional, for custom endpoints). When absent, `OPENAI_BASE_URL`
    /// is used by the providers for OpenAI. [`provider_for`] asks any server but
    /// OpenAI itself through Chat Completions.
    ///
    /// A user and password in the URL are sent only if there is no API key at all,
    /// see [`api_key`](Self::api_key). [`GeminiProvider`] sends both.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Temperature (0.0 - 2.0)
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    /// The most tokens that a reply may have.
    ///
    /// Reasoning counts too. A small limit can be used up before there is any
    /// text: the reply is then empty, with the finish reason `length`. Raise the
    /// limit, or lower [`reasoning_effort`](Self::reasoning_effort).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Reasoning effort for reasoning models (e.g., "none", "low", "medium", "high").
    ///
    /// From GPT-5.4 on, OpenAI takes tools together with an effort other than
    /// "none" only through its Responses API, which [`provider_for`] picks for its
    /// models. [`OpenAiProvider`] uses Chat Completions.
    ///
    /// When absent, the model's default counts. That of `gpt-6-luna` is "medium",
    /// also beside tools: "none" is faster and uses fewer tokens. It gets "none"
    /// by itself with a custom temperature, and with tools in Chat Completions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Whether `temperature` was explicitly set by the caller (distinguishes explicit `0.7` from default).
    /// A plain `temperature: 0.7` in a file counts as the default without this.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub temperature_explicit: bool,
    /// Longest wait for one attempt: the whole reply, or the response headers
    /// when streaming. Written as seconds in config files.
    ///
    /// Retries end after this time or 10 minutes, whichever is longer. So with
    /// the default an attempt that used all of it is not repeated, while short
    /// timeouts are.
    #[serde(default = "default_timeout", with = "seconds")]
    pub timeout: Duration,
    /// Longest wait for the connection to open (seconds in config files)
    #[serde(default = "default_connect_timeout", with = "seconds")]
    pub connect_timeout: Duration,
    /// Longest silence between two chunks of a stream (seconds in config files)
    #[serde(default = "default_stream_idle_timeout", with = "seconds")]
    pub stream_idle_timeout: Duration,
    /// How often a failed call is repeated, for failures where that can help
    /// (rate limits, server errors, timeouts, lost connections). After a lost
    /// connection or a timeout the provider may have done, and billed, the
    /// work already. Set 0 for a provider inside a
    /// [`FailoverProvider`](crate::failover::FailoverProvider).
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
    /// Let an `https` server choose HTTP/2. All calls to it then share one
    /// connection, and servers usually answer about 100 at a time there: the
    /// others wait, with their time limit running. Without it every call in
    /// flight has a connection, and so an open file, of its own.
    #[serde(default)]
    pub http2: bool,
}

fn default_temperature() -> f32 {
    0.7
}

/// Ten minutes: reasoning models can think for several before they answer.
fn default_timeout() -> Duration {
    Duration::from_secs(600)
}

fn default_connect_timeout() -> Duration {
    http::DEFAULT_CONNECT_TIMEOUT
}

/// Long, because reasoning models send nothing while they think.
fn default_stream_idle_timeout() -> Duration {
    Duration::from_secs(300)
}

fn default_max_retries() -> u32 {
    DEFAULT_MAX_RETRIES
}

/// A `Duration` as a positive number of seconds, fractions allowed.
mod seconds {
    use serde::{de::Error, Deserialize, Deserializer, Serializer};
    use std::time::Duration;

    pub fn serialize<S: Serializer>(value: &Duration, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(value.as_secs_f64())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
        Duration::try_from_secs_f64(f64::deserialize(d)?)
            .ok()
            .filter(|duration| !duration.is_zero())
            .ok_or_else(|| D::Error::custom("a timeout must be a positive number of seconds"))
    }
}

impl std::fmt::Debug for LlmConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Destructured so that a new field cannot be forgotten here.
        let Self {
            model,
            api_key,
            base_url,
            temperature,
            max_tokens,
            reasoning_effort,
            temperature_explicit,
            timeout,
            connect_timeout,
            stream_idle_timeout,
            max_retries,
            http2,
        } = self;
        f.debug_struct("LlmConfig")
            .field("model", model)
            .field("api_key", &api_key.as_ref().map(|_| "[redacted]"))
            .field("base_url", &base_url.as_deref().map(http::printable_url))
            .field("temperature", temperature)
            .field("max_tokens", max_tokens)
            .field("reasoning_effort", reasoning_effort)
            .field("temperature_explicit", temperature_explicit)
            .field("timeout", timeout)
            .field("connect_timeout", connect_timeout)
            .field("stream_idle_timeout", stream_idle_timeout)
            .field("max_retries", max_retries)
            .field("http2", http2)
            .finish()
    }
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            model: DEFAULT_MODEL.to_string(),
            api_key: None,
            base_url: None,
            temperature: default_temperature(),
            max_tokens: None,
            reasoning_effort: None,
            temperature_explicit: false,
            timeout: default_timeout(),
            connect_timeout: default_connect_timeout(),
            stream_idle_timeout: default_stream_idle_timeout(),
            max_retries: default_max_retries(),
            http2: false,
        }
    }
}

impl LlmConfig {
    /// Whether the caller chose the temperature. A choice is never dropped
    /// silently, while the default is only a wish.
    pub(crate) fn has_custom_temperature(&self) -> bool {
        self.temperature_explicit
            || (self.temperature - default_temperature()).abs() > f32::EPSILON
    }

    /// Create a new LLM config with the given model
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            ..Default::default()
        }
    }

    /// Set the API key
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Set the base URL
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// Set the temperature. Claude refuses one other than 1. OpenAI's reasoning
    /// models take none while they reason, and a warning is logged. GPT-5.1 and
    /// later take one with the reasoning effort "none", which `gpt-6-luna` gets by
    /// itself for a temperature, unless an effort is set.
    pub fn temperature(mut self, temp: f32) -> Self {
        self.temperature = temp;
        self.temperature_explicit = true;
        self
    }

    /// Set max tokens
    pub fn max_tokens(mut self, max: u32) -> Self {
        self.max_tokens = Some(max);
        self
    }

    /// Set reasoning effort (e.g., "none", "low", "medium", "high")
    pub fn reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    /// Set the longest wait for one attempt (streaming: for the headers)
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Set the longest wait for the connection to open
    pub fn connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// Set the longest silence between two chunks of a stream
    pub fn stream_idle_timeout(mut self, timeout: Duration) -> Self {
        self.stream_idle_timeout = timeout;
        self
    }

    /// Set how often a retryable failure is retried (0 turns retries off)
    pub fn max_retries(mut self, retries: u32) -> Self {
        self.max_retries = retries;
        self
    }

    /// Set whether an `https` server may choose HTTP/2, see [`http2`](Self::http2)
    pub fn http2(mut self, allowed: bool) -> Self {
        self.http2 = allowed;
        self
    }
}

/// One step of a streamed model reply.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum LlmEvent {
    /// More answer text.
    TextDelta(String),
    /// The model started or extended a tool call. `id` and `name` arrive once,
    /// `arguments` in fragments that are not valid JSON on their own.
    ToolCallDelta {
        /// Position of the call within the reply.
        index: usize,
        /// Call ID, when this fragment carries it.
        id: Option<String>,
        /// Tool name, when this fragment carries it.
        name: Option<String>,
        /// Next piece of the arguments JSON.
        arguments: String,
    },
    /// The whole reply. Always the last event of a successful stream; a stream
    /// that ends without it was cut and must be treated as failed.
    Completed(LlmResponse),
}

/// Stream returned by [`LlmProvider::chat_events`].
pub type LlmEventStream = futures::stream::BoxStream<'static, Result<LlmEvent>>;

/// Trait for LLM providers
///
/// Messages can have [`images`](Message::images). A provider that cannot send
/// them should return [`Error::Unsupported`](crate::Error::Unsupported) instead
/// of leaving them out.
#[async_trait]
pub trait LlmProvider: Send + Sync {
    /// Send a chat completion request
    ///
    /// If this calls [`respond`](Self::respond), implement `respond` too: its
    /// default calls `chat`, and the two would call each other without end.
    async fn chat(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<LlmResponse>;

    /// Stream a chat completion (returns chunks)
    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>>;

    /// Stream a reply as typed events, including tool calls and usage.
    ///
    /// The default makes one [`chat`](Self::chat) call and reports it as a
    /// single text delta plus `Completed`, so every provider can be streamed.
    async fn chat_events(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<LlmEventStream> {
        Ok(events_from_response(self.chat(messages, tools).await?))
    }

    /// Answer a request, with everything that a request can ask for.
    ///
    /// The default passes messages and tools to [`chat`](Self::chat), and
    /// refuses an output schema. So `chat` must not call it.
    async fn respond(&self, request: LlmRequest<'_>) -> Result<LlmResponse> {
        request.refuse_output(self.model())?;
        self.chat(request.messages, request.tools).await
    }

    /// Like [`respond`](Self::respond), as a stream of events.
    ///
    /// The default passes messages and tools to [`chat_events`](Self::chat_events),
    /// and refuses an output schema.
    async fn respond_events(&self, request: LlmRequest<'_>) -> Result<LlmEventStream> {
        request.refuse_output(self.model())?;
        self.chat_events(request.messages, request.tools).await
    }

    /// Whether [`respond`](Self::respond) takes the [`LlmRequest::output`] of this
    /// request. An API may know only some schemas, or none beside tools. If not,
    /// an agent asks for the JSON in words. It checks what comes back either way.
    fn supports_output_schema(&self, _request: &LlmRequest<'_>) -> bool {
        false
    }

    /// Get the model name
    fn model(&self) -> &str;
}

/// One request to a model. Build it with [`LlmRequest::new`]; new fields can be
/// added.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct LlmRequest<'a> {
    /// The conversation so far.
    pub messages: &'a [Message],
    /// The tools the model may call.
    pub tools: Option<&'a [ToolDefinition]>,
    /// The JSON that the answer must be. The model can still call tools first.
    pub output: Option<&'a OutputSchema>,
}

impl<'a> LlmRequest<'a> {
    /// A request with these messages and tools.
    pub fn new(messages: &'a [Message], tools: Option<&'a [ToolDefinition]>) -> Self {
        Self {
            messages,
            tools,
            output: None,
        }
    }

    /// Ask for an answer that is JSON of this schema.
    pub fn with_output(mut self, output: &'a OutputSchema) -> Self {
        self.output = Some(output);
        self
    }

    /// For providers that take no schema.
    pub(crate) fn refuse_output(&self, model: &str) -> Result<()> {
        match self.output {
            None => Ok(()),
            Some(_) => Err(Error::unsupported(format!(
                "the provider of {model:?} takes no output schema; ask for the JSON in the prompt"
            ))),
        }
    }
}

/// The text of an event stream, for [`LlmProvider::chat_stream`]. Tool calls
/// are not text, so a reply that only calls tools gives an empty stream.
pub(crate) fn text_of(
    events: LlmEventStream,
) -> Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin> {
    Box::new(events.filter_map(|event| {
        futures::future::ready(match event {
            Ok(LlmEvent::TextDelta(text)) => Some(Ok(text)),
            Ok(_) => None,
            Err(error) => Some(Err(error)),
        })
    }))
}

/// A reply that arrived in one piece, as an event stream.
fn events_from_response(response: LlmResponse) -> LlmEventStream {
    let text =
        (!response.content.is_empty()).then(|| Ok(LlmEvent::TextDelta(response.content.clone())));
    let events = text.into_iter().chain([Ok(LlmEvent::Completed(response))]);
    Box::pin(futures::stream::iter(events.collect::<Vec<_>>()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_message_creation() {
        let msg = Message::user("Hello");
        assert_eq!(msg.role, Role::User);
        assert_eq!(msg.content, "Hello");
    }

    #[test]
    fn test_llm_config() {
        let config = LlmConfig::new("gpt-4")
            .temperature(0.5)
            .max_tokens(1000)
            .reasoning_effort("low");

        assert_eq!(config.model, "gpt-4");
        assert_eq!(config.temperature, 0.5);
        assert_eq!(config.max_tokens, Some(1000));
        assert_eq!(config.reasoning_effort.as_deref(), Some("low"));
    }

    #[test]
    fn debug_output_hides_credentials_but_serialize_keeps_them() {
        let config = LlmConfig::new("m")
            .api_key("sk-secret")
            .base_url("http://user:hunter2@host/v1?key=q-secret");
        let debug = format!("{config:?}");
        for secret in ["sk-secret", "hunter2", "q-secret"] {
            assert!(!debug.contains(secret), "{debug}");
        }
        assert!(debug.contains("host"), "{debug}");
        assert_eq!(
            serde_json::to_value(&config).unwrap()["api_key"],
            "sk-secret"
        );
    }

    #[test]
    fn a_chosen_temperature_survives_saving() {
        for (config, chosen) in [
            (LlmConfig::new("m").temperature(0.7), true),
            (LlmConfig::new("m"), false),
        ] {
            let saved = serde_json::to_string(&config).unwrap();
            assert_eq!(saved.contains("temperature_explicit"), chosen, "{saved}");
            let loaded: LlmConfig = serde_json::from_str(&saved).unwrap();
            assert_eq!(loaded.has_custom_temperature(), chosen);
        }
    }

    #[test]
    fn transport_settings_have_defaults_and_read_seconds() {
        let old: LlmConfig = serde_json::from_str(r#"{"model":"m"}"#).unwrap();
        assert_eq!(old.max_retries, 2);
        assert_eq!(old.timeout, Duration::from_secs(600));

        let yaml = "model: m\ntimeout: 30\nstream_idle_timeout: 0.5\nmax_retries: 0\n";
        let set: LlmConfig = crate::fsutil::parse_yaml(yaml).unwrap();
        assert_eq!(set.timeout, Duration::from_secs(30));
        assert_eq!(set.stream_idle_timeout, Duration::from_millis(500));
        assert_eq!(set.max_retries, 0);
        let again: LlmConfig = serde_json::from_str(&serde_json::to_string(&set).unwrap()).unwrap();
        assert_eq!(again.stream_idle_timeout, set.stream_idle_timeout);

        for bad in ["0", "-1", ".nan", "1e300"] {
            let yaml = format!("model: m\ntimeout: {bad}\n");
            assert!(crate::fsutil::parse_yaml::<LlmConfig>(&yaml).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_misspelled_key_is_refused_by_name() {
        let refused = |error: String| {
            assert!(error.contains("max_token"), "{error}");
            // It may be a secret under a wrong name.
            assert!(!error.contains("sk-secret"), "{error}");
        };
        let json = r#"{"model": "m", "max_token": "sk-secret"}"#;
        refused(serde_json::from_str::<LlmConfig>(json).unwrap_err().to_string());
        let yaml = "model: m\nmax_token: sk-secret\n";
        refused(crate::fsutil::parse_yaml::<LlmConfig>(yaml).unwrap_err().to_string());

        // Every key that is written can be read.
        let all = LlmConfig::new("m")
            .api_key("k")
            .base_url("http://localhost/v1")
            .temperature(0.7)
            .max_tokens(9)
            .reasoning_effort("low")
            .http2(true);
        let saved = serde_json::to_value(&all).unwrap();
        let loaded: LlmConfig = serde_json::from_value(saved.clone()).unwrap();
        assert_eq!(serde_json::to_value(&loaded).unwrap(), saved);
    }

    #[test]
    fn test_default_model_is_gpt_6_luna() {
        assert_eq!(DEFAULT_MODEL, "gpt-6-luna");
        let config = LlmConfig::default();
        assert_eq!(config.model, DEFAULT_MODEL);
        assert_eq!(config.reasoning_effort, None);
    }

    #[tokio::test]
    async fn test_mock_provider() {
        let provider = MockLlmProvider::with_response("Hello from mock!");

        let response = provider.chat(&[Message::user("Hi")], None).await.unwrap();
        assert_eq!(response.content, "Hello from mock!");
        assert!(response.tool_calls.is_empty());
    }

    #[tokio::test]
    async fn test_mock_provider_with_tool_calls() {
        let provider = MockLlmProvider::new();
        provider.add_response("I'll search for that");
        provider.add_tool_calls(vec![ToolCall::new(
            "call_1",
            "search",
            r#"{"query": "rust"}"#,
        )]);

        let response = provider
            .chat(&[Message::user("Search for rust")], None)
            .await
            .unwrap();
        assert_eq!(response.tool_calls.len(), 1);
        assert_eq!(response.tool_calls[0].name(), "search");
    }

    #[tokio::test]
    async fn mock_replies_in_the_order_added() {
        let provider = MockLlmProvider::new();
        provider.add_error(Error::llm("down"));
        provider.add_response("one");
        provider.add_response("two");

        assert!(provider.chat(&[Message::user("a")], None).await.is_err());
        for expected in ["one", "two", "Mock response"] {
            let reply = provider.chat(&[Message::user("b")], None).await.unwrap();
            assert_eq!(reply.content, expected);
        }
        assert_eq!(provider.requests().len(), 4);
    }

    #[tokio::test]
    async fn default_event_stream_ends_with_completed() {
        use futures::StreamExt;
        let provider = MockLlmProvider::with_response("hi");
        let events: Vec<_> = provider
            .chat_events(&[Message::user("x")], None)
            .await
            .unwrap()
            .collect()
            .await;
        assert!(matches!(&events[0], Ok(LlmEvent::TextDelta(t)) if t == "hi"));
        assert!(matches!(&events[1], Ok(LlmEvent::Completed(r)) if r.content == "hi"));
    }
}
