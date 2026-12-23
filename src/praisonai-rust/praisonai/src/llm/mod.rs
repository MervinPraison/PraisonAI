//! LLM Provider abstraction for PraisonAI
//!
//! This module provides the LLM provider trait and implementations.
//! OpenAI-compatible endpoints are called directly over HTTP.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

use crate::error::{Error, Result};
use crate::tools::ToolDefinition;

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
        match self {
            Role::System => write!(f, "system"),
            Role::User => write!(f, "user"),
            Role::Assistant => write!(f, "assistant"),
            Role::Tool => write!(f, "tool"),
        }
    }
}

/// A message in a conversation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    /// The role of the message sender
    pub role: Role,
    /// The content of the message
    pub content: String,
    /// Tool call ID (for tool responses)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Tool calls made by the assistant
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

impl Message {
    /// Create a system message
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            tool_call_id: None,
            tool_calls: None,
        }
    }

    /// Create a user message
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            tool_call_id: None,
            tool_calls: None,
        }
    }

    /// Create an assistant message
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            tool_call_id: None,
            tool_calls: None,
        }
    }

    /// Create a tool response message
    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            tool_call_id: Some(tool_call_id.into()),
            tool_calls: None,
        }
    }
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
#[derive(Debug, Clone)]
pub struct LlmResponse {
    /// The response content
    pub content: String,
    /// Tool calls (if any)
    pub tool_calls: Vec<ToolCall>,
    /// Finish reason
    pub finish_reason: Option<String>,
    /// Usage statistics
    pub usage: Option<Usage>,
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

/// Default OpenAI-compatible API base URL.
pub(crate) const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// Shared HTTP client for the current Tokio runtime.
///
/// `reqwest::Client` holds a connection pool and TLS configuration; building
/// one per provider costs tens of milliseconds and about 1 MB each, and the
/// pools are never shared. One client is kept per runtime, because a pooled
/// connection is driven by the runtime that opened it and dies with it (for
/// example between `#[tokio::test]` cases, or `block_on` in a fresh runtime).
/// Cloning a client is cheap (it is an `Arc`).
pub(crate) fn shared_http_client() -> reqwest::Result<reqwest::Client> {
    use std::collections::HashMap;
    use std::sync::Mutex;
    type Key = Option<tokio::runtime::Id>;
    static CLIENTS: once_cell::sync::Lazy<Mutex<HashMap<Key, reqwest::Client>>> =
        once_cell::sync::Lazy::new(|| Mutex::new(HashMap::new()));

    let key = tokio::runtime::Handle::try_current().ok().map(|h| h.id());
    if let Some(c) = CLIENTS.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(c.clone());
    }
    // Build outside the lock: loading the root store can take a while. A
    // failed build is returned, not cached, so a later call can retry.
    let built = reqwest::Client::builder().build()?;
    let mut clients = CLIENTS.lock().unwrap_or_else(|e| e.into_inner());
    Ok(client_for(&mut clients, key, built))
}

/// At most this many runtimes' clients are cached. Runtimes that have ended
/// leave entries behind, so the map is cleared when it fills; live runtimes
/// then build a new client on their next request (in-flight clones stay valid).
const MAX_CACHED_CLIENTS: usize = 32;

fn client_for<K: std::hash::Hash + Eq>(
    clients: &mut std::collections::HashMap<K, reqwest::Client>,
    key: K,
    built: reqwest::Client,
) -> reqwest::Client {
    if !clients.contains_key(&key) && clients.len() >= MAX_CACHED_CLIENTS {
        clients.clear();
    }
    clients.entry(key).or_insert(built).clone()
}

/// Resolve the API base URL: the explicit value, else `OPENAI_BASE_URL`, else
/// the legacy `OPENAI_API_BASE`, else [`DEFAULT_BASE_URL`]. Same order as the
/// Python SDK (TypeScript reads `OPENAI_BASE_URL` only). A trailing `/` is
/// removed so paths can be appended.
pub(crate) fn resolve_base_url(explicit: Option<&str>) -> String {
    resolve_base_url_with(explicit, |name| std::env::var(name).ok())
}

fn resolve_base_url_with(explicit: Option<&str>, env: impl Fn(&str) -> Option<String>) -> String {
    let non_empty = |name: &str| env(name).filter(|s| !s.trim().is_empty());
    base_url_from(
        explicit,
        non_empty("OPENAI_BASE_URL").or_else(|| non_empty("OPENAI_API_BASE")),
    )
}

fn base_url_from(explicit: Option<&str>, from_env: Option<String>) -> String {
    let url = explicit
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .or_else(|| from_env.filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());
    url.trim().trim_end_matches('/').to_string()
}

/// LLM configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmConfig {
    /// Model name (e.g., "gpt-6-luna", "gpt-4o-mini", "claude-3-sonnet")
    pub model: String,
    /// API key (optional, can use env var)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Base URL (optional, for custom endpoints)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Temperature (0.0 - 2.0)
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    /// Max tokens
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Reasoning effort for reasoning models (e.g., "none", "low", "medium", "high")
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Whether `temperature` was explicitly set by the caller (distinguishes explicit `0.7` from default)
    #[serde(skip)]
    pub temperature_explicit: bool,
}

fn default_temperature() -> f32 {
    0.7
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
        }
    }
}

impl LlmConfig {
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

    /// Set the temperature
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
#[async_trait]
pub trait LlmProvider: Send + Sync {
    /// Send a chat completion request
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
        let response = self.chat(messages, tools).await?;
        let mut events = Vec::with_capacity(2);
        if !response.content.is_empty() {
            events.push(Ok(LlmEvent::TextDelta(response.content.clone())));
        }
        events.push(Ok(LlmEvent::Completed(response)));
        Ok(Box::pin(futures::stream::iter(events)))
    }

    /// Get the model name
    fn model(&self) -> &str;
}

/// OpenAI-compatible LLM provider
pub struct OpenAiProvider {
    config: LlmConfig,
}

impl OpenAiProvider {
    /// Create a new OpenAI provider
    pub fn new(config: LlmConfig) -> Self {
        // The HTTP client is picked per request, from the runtime that runs
        // it, so a provider built in sync code works under any runtime.
        Self { config }
    }

    /// Create with default config
    pub fn default_model() -> Self {
        Self::new(LlmConfig::default())
    }

    /// Build the Chat Completions JSON request body with model-aware parameter normalization.
    ///
    /// Reasoning models (`gpt-5*`, `gpt-6*`, `o1*`, `o3*`, `o4*`) use `max_completion_tokens`
    /// instead of `max_tokens` and reject `temperature` unless `gpt-6-luna` is run with
    /// `reasoning_effort = "none"`.
    pub fn build_request_body(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> serde_json::Value {
        let bare = self
            .config
            .model
            .rsplit('/')
            .next()
            .unwrap_or(&self.config.model)
            .to_ascii_lowercase();
        let is_luna = bare == "gpt-6-luna" || bare.starts_with("gpt-6-luna-");
        let is_reasoning = bare.starts_with("gpt-5")
            || bare.starts_with("gpt-6")
            || bare.starts_with("o1")
            || bare.starts_with("o3")
            || bare.starts_with("o4");

        let mut body = serde_json::json!({
            "model": self.config.model,
            "messages": messages,
        });

        let has_tools = tools.is_some_and(|t| !t.is_empty());
        let custom_temp = self.config.temperature_explicit
            || (self.config.temperature - default_temperature()).abs() > f32::EPSILON;

        if let Some(ref eff) = self.config.reasoning_effort {
            body["reasoning_effort"] = serde_json::json!(eff);
            if !is_reasoning || (is_luna && eff == "none" && custom_temp) {
                body["temperature"] = serde_json::json!(self.config.temperature);
            }
        } else if is_luna && (has_tools || custom_temp) {
            body["reasoning_effort"] = serde_json::json!("none");
            if custom_temp {
                body["temperature"] = serde_json::json!(self.config.temperature);
            }
        } else if !is_reasoning {
            body["temperature"] = serde_json::json!(self.config.temperature);
        }

        if let Some(max_tokens) = self.config.max_tokens {
            if is_reasoning {
                body["max_completion_tokens"] = serde_json::json!(max_tokens);
            } else {
                body["max_tokens"] = serde_json::json!(max_tokens);
            }
        }

        if let Some(tools) = tools {
            if !tools.is_empty() {
                let tool_defs: Vec<_> = tools
                    .iter()
                    .map(|t| {
                        serde_json::json!({
                            "type": "function",
                            "function": {
                                "name": t.name,
                                "description": t.description,
                                "parameters": t.parameters,
                            }
                        })
                    })
                    .collect();
                body["tools"] = serde_json::json!(tool_defs);
            }
        }

        body
    }
}

#[async_trait]
impl LlmProvider for OpenAiProvider {
    async fn chat(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<LlmResponse> {
        let api_key = self
            .config
            .api_key
            .clone()
            .or_else(|| std::env::var("OPENAI_API_KEY").ok())
            .ok_or_else(|| crate::error::Error::llm("OPENAI_API_KEY not set"))?;

        let base_url = resolve_base_url(self.config.base_url.as_deref());

        let body = self.build_request_body(messages, tools);

        let response = shared_http_client()?
            .post(format!("{}/chat/completions", base_url))
            .header("Authorization", format!("Bearer {}", api_key))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await?;

        if !response.status().is_success() {
            let error_text = response.text().await.unwrap_or_default();
            return Err(crate::error::Error::llm(format!(
                "API error: {}",
                error_text
            )));
        }

        let data: serde_json::Value = response.json().await?;

        let choice = data["choices"]
            .get(0)
            .ok_or_else(|| crate::error::Error::llm("No choices in response"))?;

        let message = &choice["message"];
        let content = message["content"].as_str().unwrap_or("").to_string();

        let tool_calls = if let Some(calls) = message["tool_calls"].as_array() {
            calls
                .iter()
                .filter_map(|call| {
                    Some(ToolCall::new(
                        call["id"].as_str()?.to_string(),
                        call["function"]["name"].as_str()?.to_string(),
                        call["function"]["arguments"].as_str()?.to_string(),
                    ))
                })
                .collect()
        } else {
            vec![]
        };

        let usage = data["usage"].as_object().map(|u| Usage {
            prompt_tokens: u["prompt_tokens"].as_u64().unwrap_or(0) as u32,
            completion_tokens: u["completion_tokens"].as_u64().unwrap_or(0) as u32,
            total_tokens: u["total_tokens"].as_u64().unwrap_or(0) as u32,
        });

        Ok(LlmResponse {
            content,
            tool_calls,
            finish_reason: choice["finish_reason"].as_str().map(|s| s.to_string()),
            usage,
        })
    }

    async fn chat_stream(
        &self,
        _messages: &[Message],
        _tools: Option<&[ToolDefinition]>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
        // TODO: Implement streaming
        Err(crate::error::Error::llm("Streaming not yet implemented"))
    }

    fn model(&self) -> &str {
        &self.config.model
    }
}

/// Mock LLM provider for testing (no API calls)
///
/// Replies are returned in the order they were added. Text and tool calls
/// queued separately are paired up: the first text goes with the first tool
/// calls. Once the queues are empty it answers `"Mock response"`.
pub struct MockLlmProvider {
    model: String,
    responses: std::sync::Mutex<VecDeque<String>>,
    tool_calls: std::sync::Mutex<VecDeque<Vec<ToolCall>>>,
    errors: std::sync::Mutex<VecDeque<Error>>,
    requests: std::sync::Mutex<Vec<Vec<Message>>>,
}

impl MockLlmProvider {
    /// Create a new mock provider
    pub fn new() -> Self {
        Self {
            model: "mock-model".to_string(),
            responses: Default::default(),
            tool_calls: Default::default(),
            errors: Default::default(),
            requests: Default::default(),
        }
    }

    /// Add a response to return (FIFO queue)
    pub fn add_response(&self, response: impl Into<String>) {
        lock(&self.responses).push_back(response.into());
    }

    /// Add tool calls to return with next response
    pub fn add_tool_calls(&self, calls: Vec<ToolCall>) {
        lock(&self.tool_calls).push_back(calls);
    }

    /// Fail the next call with this error. Queued errors are returned before
    /// any queued response.
    pub fn add_error(&self, error: Error) {
        lock(&self.errors).push_back(error);
    }

    /// The messages of every call received so far, oldest first.
    pub fn requests(&self) -> Vec<Vec<Message>> {
        lock(&self.requests).clone()
    }

    /// Create with a single response
    pub fn with_response(response: impl Into<String>) -> Self {
        let provider = Self::new();
        provider.add_response(response);
        provider
    }
}

/// Lock a mutex, ignoring poisoning: the queues stay usable after a panic.
fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl Default for MockLlmProvider {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl LlmProvider for MockLlmProvider {
    async fn chat(
        &self,
        messages: &[Message],
        _tools: Option<&[ToolDefinition]>,
    ) -> Result<LlmResponse> {
        lock(&self.requests).push(messages.to_vec());
        if let Some(error) = lock(&self.errors).pop_front() {
            return Err(error);
        }

        let tool_calls = lock(&self.tool_calls).pop_front().unwrap_or_default();
        let content = lock(&self.responses).pop_front().unwrap_or_else(|| {
            if tool_calls.is_empty() {
                "Mock response".to_string()
            } else {
                String::new()
            }
        });
        let finish_reason = if tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        };

        Ok(LlmResponse {
            content,
            tool_calls,
            finish_reason: Some(finish_reason.to_string()),
            usage: Some(Usage {
                prompt_tokens: 10,
                completion_tokens: 20,
                total_tokens: 30,
            }),
        })
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
        let response = self.chat(messages, tools).await?;
        Ok(Box::new(futures::stream::iter([Ok(response.content)])))
    }

    fn model(&self) -> &str {
        &self.model
    }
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
    fn test_default_model_is_gpt_6_luna() {
        assert_eq!(DEFAULT_MODEL, "gpt-6-luna");
        let config = LlmConfig::default();
        assert_eq!(config.model, DEFAULT_MODEL);
        assert_eq!(config.reasoning_effort, None);
    }

    #[test]
    fn test_build_request_body_gpt6_luna_default() {
        let provider = OpenAiProvider::new(LlmConfig::new("gpt-6-luna"));
        let body = provider.build_request_body(&[Message::user("Hi")], None);

        assert_eq!(body["model"], "gpt-6-luna");
        assert!(body.get("temperature").is_none());
        assert!(body.get("reasoning_effort").is_none());
    }

    #[test]
    fn test_build_request_body_gpt6_luna_with_tools() {
        let provider = OpenAiProvider::new(LlmConfig::new("gpt-6-luna"));
        let tools = vec![ToolDefinition {
            name: "search".to_string(),
            description: "Search the web".to_string(),
            parameters: serde_json::json!({"type": "object", "properties": {}}),
        }];
        let body = provider.build_request_body(&[Message::user("Hi")], Some(&tools));

        assert_eq!(body["reasoning_effort"], "none");
        assert!(body.get("temperature").is_none());
        assert!(body.get("tools").is_some());
    }

    #[test]
    fn test_build_request_body_gpt6_luna_custom_temperature() {
        let provider = OpenAiProvider::new(LlmConfig::new("gpt-6-luna").temperature(0.2));
        let body = provider.build_request_body(&[Message::user("Hi")], None);

        assert_eq!(body["reasoning_effort"], "none");
        let temp = body["temperature"].as_f64().expect("temperature present");
        assert!((temp - 0.2).abs() < 1e-6);
    }

    #[test]
    fn test_build_request_body_gpt6_luna_explicit_default_temperature() {
        let provider = OpenAiProvider::new(LlmConfig::new("gpt-6-luna").temperature(0.7));
        let body = provider.build_request_body(&[Message::user("Hi")], None);

        assert_eq!(body["reasoning_effort"], "none");
        let temp = body["temperature"].as_f64().expect("temperature present");
        assert!((temp - 0.7).abs() < 1e-6);
    }

    #[test]
    fn test_build_request_body_reasoning_max_completion_tokens() {
        for model in ["gpt-6-luna", "o3-mini"] {
            let provider = OpenAiProvider::new(LlmConfig::new(model).max_tokens(100));
            let body = provider.build_request_body(&[Message::user("Hi")], None);

            assert_eq!(body["max_completion_tokens"], 100);
            assert!(body.get("max_tokens").is_none());
        }
    }

    #[test]
    fn test_build_request_body_o3_mini_omits_custom_temperature() {
        let provider = OpenAiProvider::new(LlmConfig::new("o3-mini").temperature(0.2));
        let body = provider.build_request_body(&[Message::user("Hi")], None);

        assert!(body.get("temperature").is_none());
        assert!(body.get("reasoning_effort").is_none());
    }

    #[test]
    fn test_build_request_body_prefixed_gpt6_luna() {
        let provider = OpenAiProvider::new(
            LlmConfig::new("openai/gpt-6-luna")
                .temperature(0.2)
                .max_tokens(100),
        );
        let body = provider.build_request_body(&[Message::user("Hi")], None);

        assert_eq!(body["model"], "openai/gpt-6-luna");
        assert_eq!(body["reasoning_effort"], "none");
        let temp = body["temperature"].as_f64().expect("temperature present");
        assert!((temp - 0.2).abs() < 1e-6);
        assert_eq!(body["max_completion_tokens"], 100);
        assert!(body.get("max_tokens").is_none());
    }

    #[test]
    fn test_build_request_body_gpt4o_mini_control() {
        let provider = OpenAiProvider::new(LlmConfig::new("gpt-4o-mini").max_tokens(100));
        let body = provider.build_request_body(&[Message::user("Hi")], None);

        let temp = body["temperature"].as_f64().expect("temperature present");
        assert!((temp - 0.7).abs() < 1e-6);
        assert_eq!(body["max_tokens"], 100);
        assert!(body.get("max_completion_tokens").is_none());
        assert!(body.get("reasoning_effort").is_none());
    }

    #[test]
    fn test_build_request_body_explicit_reasoning_effort() {
        let high_provider = OpenAiProvider::new(
            LlmConfig::new("gpt-6-luna")
                .temperature(0.2)
                .reasoning_effort("high"),
        );
        let high_body = high_provider.build_request_body(&[Message::user("Hi")], None);
        assert_eq!(high_body["reasoning_effort"], "high");
        assert!(high_body.get("temperature").is_none());

        let none_provider = OpenAiProvider::new(
            LlmConfig::new("gpt-6-luna")
                .temperature(0.2)
                .reasoning_effort("none"),
        );
        let none_body = none_provider.build_request_body(&[Message::user("Hi")], None);
        assert_eq!(none_body["reasoning_effort"], "none");
        let temp = none_body["temperature"]
            .as_f64()
            .expect("temperature present");
        assert!((temp - 0.2).abs() < 1e-6);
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

    #[test]
    fn base_url_prefers_explicit_then_env_then_default() {
        let env = Some("http://env.local/v1".to_string());
        assert_eq!(
            base_url_from(Some("http://cfg.local/v1/"), env.clone()),
            "http://cfg.local/v1"
        );
        assert_eq!(base_url_from(None, env), "http://env.local/v1");
        assert_eq!(
            base_url_from(Some("  "), Some(String::new())),
            DEFAULT_BASE_URL
        );
        assert_eq!(base_url_from(None, None), DEFAULT_BASE_URL);
    }

    #[test]
    fn base_url_reads_env_names_in_order() {
        let env = |vars: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                vars.iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| v.to_string())
            }
        };
        let both = env(&[
            ("OPENAI_BASE_URL", "http://new/v1"),
            ("OPENAI_API_BASE", "http://old/v1"),
        ]);
        assert_eq!(resolve_base_url_with(None, both), "http://new/v1");
        let legacy = env(&[
            ("OPENAI_BASE_URL", " "),
            ("OPENAI_API_BASE", "http://old/v1/"),
        ]);
        assert_eq!(resolve_base_url_with(None, legacy), "http://old/v1");
        let none = env(&[]);
        assert_eq!(resolve_base_url_with(None, none), DEFAULT_BASE_URL);
        let set = env(&[("OPENAI_BASE_URL", "http://new/v1")]);
        assert_eq!(
            resolve_base_url_with(Some("http://cfg/v1"), set),
            "http://cfg/v1"
        );
    }

    #[test]
    fn one_cached_client_per_runtime_and_bounded() {
        let mut map = std::collections::HashMap::new();
        client_for(&mut map, 1, reqwest::Client::new());
        client_for(&mut map, 1, reqwest::Client::new());
        assert_eq!(map.len(), 1);
        client_for(&mut map, 2, reqwest::Client::new());
        assert_eq!(map.len(), 2);
        for k in 3..=MAX_CACHED_CLIENTS + 1 {
            client_for(&mut map, k, reqwest::Client::new());
        }
        assert!(map.len() <= MAX_CACHED_CLIENTS);
    }
}
