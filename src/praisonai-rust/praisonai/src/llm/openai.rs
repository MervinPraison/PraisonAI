//! Provider for OpenAI and every server that speaks its Chat Completions API.

use std::borrow::Cow;

use serde::Serialize;
use serde_json::{Map, Value};

use super::driver::{impl_provider, Driver, Fallback, Wire};
use super::endpoint::Endpoint;
use super::http::{Service, OPENAI};
use super::noted::without_ours;
use super::output::instruction;
use super::reply::{read_reply, refused, StreamedReply};
use super::strict::is_strict;
use super::{LlmConfig, LlmRequest, LlmResponse, Message, OutputSchema};
use crate::error::LlmFailure;
use crate::tools::ToolDefinition;

/// OpenAI-compatible LLM provider
///
/// Failed calls return [`Error::LlmFailure`](crate::error::Error::LlmFailure). Kinds that can pass are retried
/// first, see [`LlmConfig::max_retries`]. A reply with neither text nor tool
/// calls is a failure too, unless its `finish_reason` is `"length"` or it
/// answers tool results and the model says that it is done.
///
/// OpenAI itself needs an API key and a plain model name (an `openai/` prefix
/// is removed). For any other base URL the key is optional and the model name
/// is sent as given, since gateways route on its prefix.
pub struct OpenAiProvider(Driver<ChatCompletions>);

/// See [`Wire::FALLBACKS`].
const FALLBACKS: &[Fallback] = &[
    Fallback {
        signs: &["stream_options", "include_usage"],
        change: |_, body| body.remove("stream_options").is_some(),
    },
    NO_STREAMING,
    NO_TEMPERATURE,
    // The same limit under its newer name.
    Fallback {
        signs: &["max_completion_tokens"],
        change: |_, body| match body.remove("max_tokens") {
            Some(limit) => body.insert("max_completion_tokens".into(), limit).is_none(),
            None => false,
        },
    },
    Fallback {
        signs: NO_SCHEMAS,
        change: |_, body| schema_in_words(body),
    },
];

/// Claude 4.7 and later, and OpenAI's reasoning models. A temperature that the
/// caller chose is never dropped silently: see [`warn_if_temperature_is_ignored`].
pub(super) const NO_TEMPERATURE: Fallback = Fallback {
    signs: &["temperature"],
    change: |config, body| !config.has_custom_temperature() && body.remove("temperature").is_some(),
};

/// OpenAI streams some models only for organizations that it has verified, and
/// some gateways cannot stream. The whole reply then comes as one event.
pub(super) const NO_STREAMING: Fallback = Fallback {
    signs: &[
        "to stream this model",
        "'stream' does not support",
        "does not support streaming",
        "doesn't support streaming",
        "in streaming mode",
        "streaming is not supported",
        "Streaming is not supported",
    ],
    change: |_, body| {
        body.remove("stream_options");
        body.remove("stream").is_some()
    },
};

/// Models and servers without structured outputs, or without them beside tools,
/// such as DeepSeek ("This response_format type is unavailable now").
pub(super) const NO_SCHEMAS: &[&str] = &[
    "response_format",
    "response format",
    "text.format",
    "json_schema",
    "json mode",
    "response mime type",
];

/// See [`Wire::REPAIRS`].
const REPAIRS: &[Fallback] = &[Fallback {
    signs: BAD_SCHEMA,
    change: |_, body| schema_in_words(body),
}];

/// The server takes schemas, but not this one.
pub(super) const BAD_SCHEMA: &[&str] = &[
    "Invalid schema for response_format",
    "invalid JSON schema for response_format",
];

/// Ask in words for what `response_format` demands.
fn schema_in_words(body: &mut Map<String, Value>) -> bool {
    let format = body.remove("response_format");
    let schema = format
        .as_ref()
        .and_then(|f| f.pointer("/json_schema/schema"));
    let Some(schema) = schema else {
        return false;
    };
    add_instruction(body, &instruction(schema));
    true
}

/// The name, the schema and whether it is strict, as OpenAI wants them. `None` if
/// the schema has to be asked for in words.
///
/// OpenAI demands an object at the top, also without `strict`. No schema is ever
/// changed to fit.
pub(super) fn json_schema(
    output: &OutputSchema,
    at_openai: bool,
) -> Result<Option<Value>, LlmFailure> {
    if !output.has_valid_name() {
        return Err(refused(format!(
            "the output schema name {:?} must be 1 to 64 ASCII letters, digits, `_` or `-`",
            output.name
        )));
    }
    let schema = &output.schema;
    let is_object = schema.get("type").is_some_and(|kind| kind == "object");
    Ok(is_object.then(|| {
        serde_json::json!({
            "name": output.name,
            "schema": schema,
            "strict": is_strict(schema, at_openai),
        })
    }))
}

/// Ask for the answer of a request in the way that its schema allows.
fn set_output(
    body: &mut Map<String, Value>,
    output: &OutputSchema,
    at_openai: bool,
) -> Result<(), LlmFailure> {
    match json_schema(output, at_openai)? {
        Some(schema) => {
            let format = serde_json::json!({"type": "json_schema", "json_schema": schema});
            body.insert("response_format".into(), format);
        }
        None => add_instruction(body, &output.instruction()),
    }
    Ok(())
}

/// Add to the system message, or start with one.
fn add_instruction(body: &mut Map<String, Value>, text: &str) {
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    if let Some(first) = messages
        .first_mut()
        .filter(|first| first["role"] == "system")
    {
        let before = first["content"].as_str().unwrap_or_default();
        first["content"] = format!("{before}\n\n{text}").into();
        return;
    }
    messages.insert(0, serde_json::json!({"role": "system", "content": text}));
}

impl OpenAiProvider {
    /// Create a new OpenAI provider
    pub fn new(config: LlmConfig) -> Self {
        warn_if_temperature_is_ignored(&config);
        Self(Driver::new(config))
    }

    /// Create with default config
    pub fn default_model() -> Self {
        Self::new(LlmConfig::default())
    }

    /// Build the Chat Completions JSON request body with model-aware parameter normalization.
    ///
    /// Reasoning models (the `gpt-5`, `gpt-6`, `o1`, `o3` and `o4` families, but not
    /// `gpt-5-chat`) use `max_completion_tokens` instead of `max_tokens` and reject
    /// `temperature`, except from GPT-5.1 on with `reasoning_effort = "none"`.
    pub fn build_request_body(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> serde_json::Value {
        request_body(&self.0.config, messages, tools)
    }
}

/// What kind of model it is, by its name.
struct Family {
    is_luna: bool,
    is_reasoning: bool,
    /// Whether it accepts the effort "none", which turns reasoning off.
    can_stop_reasoning: bool,
    /// Known not to reason. For an unknown model both are false.
    never_reasons: bool,
}

impl Family {
    fn of(model: &str) -> Self {
        let bare = model.rsplit('/').next().unwrap_or(model);
        let bare = bare.to_ascii_lowercase();
        // Fine-tuned models are named `ft:<base model>:<organization>:...`.
        let bare = bare.strip_prefix("ft:").unwrap_or(&bare);
        let is_one_of = |families: &[&str]| families.iter().any(|name| in_family(bare, name));
        let never_reasons = is_one_of(&["gpt-3.5", "gpt-4", "gpt-4o", "chatgpt-4o", "gpt-5-chat"]);
        Self {
            is_luna: in_family(bare, "gpt-6-luna"),
            is_reasoning: is_one_of(&["gpt-5", "gpt-6", "o1", "o3", "o4"]) && !never_reasons,
            // Not `gpt-5` itself, `gpt-5-mini` and so on.
            can_stop_reasoning: bare.starts_with("gpt-5.") || in_family(bare, "gpt-6"),
            never_reasons,
        }
    }
}

/// Whether OpenAI's `model` is known to refuse the reasoning of earlier replies.
pub(super) fn never_reasons(model: &str) -> bool {
    Family::of(model).never_reasons
}

/// Claude 4.7 and later refuse a temperature, also behind a gateway. No other
/// vendor uses the name, so it counts wherever a gateway puts it.
pub(super) fn is_claude(model: &str) -> bool {
    model.to_ascii_lowercase().contains("claude")
}

/// Whether OpenAI's `config.model` accepts a temperature that somebody sets.
/// Reasoning models take one only with the effort "none", which GPT-5.1 and later
/// know. `gpt-6-luna` gets it by itself for a temperature, unless an effort is set.
pub(super) fn takes_temperature(config: &LlmConfig) -> bool {
    let family = Family::of(&config.model);
    match config.reasoning_effort.as_deref() {
        Some("none") => !family.is_reasoning || family.can_stop_reasoning,
        None => !family.is_reasoning || family.is_luna,
        Some(_) => !family.is_reasoning,
    }
}

/// Say once per provider that the temperature of the caller has no effect.
pub(super) fn warn_if_temperature_is_ignored(config: &LlmConfig) {
    if config.has_custom_temperature() && !takes_temperature(config) {
        tracing::warn!(
            model = config.model,
            "the temperature {} has no effect, because this model takes none while it reasons",
            config.temperature
        );
    }
}

/// The effort and the temperature to send, see [`takes_temperature`].
///
/// `must_not_reason`: the API would refuse the rest of this request otherwise.
pub(super) fn effort_and_temperature(
    config: &LlmConfig,
    must_not_reason: bool,
) -> (Option<&str>, Option<f32>) {
    let family = Family::of(&config.model);
    let custom = config.has_custom_temperature();
    let effort = config.reasoning_effort.as_deref();
    let effort = effort.or((family.is_luna && (must_not_reason || custom)).then_some("none"));
    // The default temperature is only for models that do not reason, and not for Claude.
    let takes_default = !family.is_reasoning && !is_claude(&config.model);
    let sends_temperature = takes_temperature(config) && (custom || takes_default);
    (effort, sends_temperature.then_some(config.temperature))
}

/// The name of the model for whoever gets the request. OpenAI itself wants it
/// without a prefix, and has no models of others.
pub(super) fn wire_model<'a>(
    config: &'a LlmConfig,
    endpoint: &Endpoint,
) -> Result<&'a str, LlmFailure> {
    let model = config.model.as_str();
    if !endpoint.is_official() {
        return Ok(model);
    }
    let model = model.strip_prefix("openai/").unwrap_or(model);
    if let Some((provider, _)) = model.split_once('/') {
        return Err(refused(format!(
            "model {model:?} names the provider {provider:?}, but requests go to \
             OpenAI ({}). Set base_url to a server that offers this model, or use \
             an OpenAI model name",
            endpoint.host()
        )));
    }
    Ok(model)
}

fn request_body(
    config: &LlmConfig,
    messages: &[Message],
    tools: Option<&[ToolDefinition]>,
) -> Value {
    let mut body = serde_json::json!({
        "model": config.model,
        "messages": messages,
    });

    let has_tools = tools.is_some_and(|t| !t.is_empty());
    // Chat Completions takes no tools for a model of today that reasons.
    let (effort, temperature) = effort_and_temperature(config, has_tools);
    if let Some(effort) = effort {
        body["reasoning_effort"] = serde_json::json!(effort);
    }
    if let Some(temperature) = temperature {
        body["temperature"] = serde_json::json!(temperature);
    }

    if let Some(max_tokens) = config.max_tokens {
        if Family::of(&config.model).is_reasoning {
            body["max_completion_tokens"] = serde_json::json!(max_tokens);
        } else {
            body["max_tokens"] = serde_json::json!(max_tokens);
        }
    }

    if let Some(tools) = tools {
        if !tools.is_empty() {
            body["tools"] = tools
                .iter()
                .map(|t| {
                    let mut tool = serde_json::json!({
                        "type": "function",
                        "function": {"name": t.name, "description": t.description},
                    });
                    // Moved in: `json!` would copy the schema.
                    tool["function"]["parameters"] = wire_schema(&t.parameters);
                    tool
                })
                .collect();
        }
    }

    body
}

/// The parameter schema as OpenAI demands it: an object schema that lists its
/// properties. Tools without parameters, many MCP tools among them, often
/// leave that out, and one such tool makes OpenAI reject the whole request.
pub(super) fn wire_schema(schema: &Value) -> Value {
    let mut schema = match schema {
        Value::Object(fields) => fields.clone(),
        _ => Map::new(),
    };
    let kind = schema.entry("type").or_insert_with(|| "object".into());
    if kind == "object" {
        let properties = schema.entry("properties").or_insert(Value::Null);
        if properties.is_null() {
            *properties = Value::Object(Map::new());
        }
    }
    schema.into()
}

/// Whether `model` is `family` or a variant of it: `o1` covers `o1-mini` and
/// `o1:free`, but not `o100`.
pub(super) fn in_family(model: &str, family: &str) -> bool {
    model
        .strip_prefix(family)
        .is_some_and(|rest| !rest.starts_with(|c: char| c.is_ascii_alphanumeric()))
}

fn wire_schema_cow(schema: &Value) -> Cow<'_, Value> {
    if let Value::Object(fields) = schema {
        if let Some(kind) = fields.get("type") {
            if kind != "object"
                || fields
                    .get("properties")
                    .is_some_and(|properties| !properties.is_null())
            {
                return Cow::Borrowed(schema);
            }
        }
    }
    Cow::Owned(wire_schema(schema))
}

#[derive(Serialize)]
struct FastStreamOptions {
    include_usage: bool,
}

#[derive(Serialize)]
struct FastFunction<'a> {
    name: &'a str,
    description: &'a str,
    parameters: Cow<'a, Value>,
}

#[derive(Serialize)]
struct FastTool<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    function: FastFunction<'a>,
}

#[derive(Serialize)]
struct FastChatRequest<'a> {
    model: &'a str,
    messages: &'a [Message],
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<FastTool<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<FastStreamOptions>,
}

fn messages_need_scrubbing(messages: &[Message], is_official: bool) -> bool {
    messages.iter().any(|message| {
        (is_official && message.reasoning_content.is_some())
            || message
                .tool_calls
                .as_ref()
                .is_some_and(|calls| calls.iter().any(|call| call.extra_content.is_some()))
    })
}

/// The Chat Completions API.
struct ChatCompletions;

impl Wire for ChatCompletions {
    const SERVICE: &'static Service = &OPENAI;
    const FALLBACKS: &'static [Fallback] = FALLBACKS;
    const REPAIRS: &'static [Fallback] = REPAIRS;
    type Stream = StreamedReply;

    fn path(_: &LlmConfig, _: bool) -> Vec<String> {
        vec!["chat".into(), "completions".into()]
    }

    fn body_bytes(
        config: &LlmConfig,
        request: LlmRequest<'_>,
        endpoint: &Endpoint,
        stream: bool,
    ) -> Option<Result<Vec<u8>, LlmFailure>> {
        if request.output.is_some()
            || messages_need_scrubbing(request.messages, endpoint.is_official())
        {
            return None;
        }
        let model = match wire_model(config, endpoint) {
            Ok(model) => model,
            Err(error) => return Some(Err(error)),
        };
        let has_tools = request.tools.is_some_and(|t| !t.is_empty());
        let (reasoning_effort, temperature) = effort_and_temperature(config, has_tools);
        let (max_completion_tokens, max_tokens) = match config.max_tokens {
            Some(limit) if Family::of(&config.model).is_reasoning => (Some(limit), None),
            Some(limit) => (None, Some(limit)),
            None => (None, None),
        };
        let tools = request.tools.filter(|t| !t.is_empty()).map(|tools| {
            tools
                .iter()
                .map(|t| FastTool {
                    kind: "function",
                    function: FastFunction {
                        name: &t.name,
                        description: &t.description,
                        parameters: wire_schema_cow(&t.parameters),
                    },
                })
                .collect()
        });
        let body = FastChatRequest {
            model,
            messages: request.messages,
            reasoning_effort,
            temperature,
            max_completion_tokens,
            max_tokens,
            tools,
            stream: stream.then_some(true),
            stream_options: stream.then_some(FastStreamOptions {
                include_usage: true,
            }),
        };
        Some(serde_json::to_vec(&body).map_err(|error| {
            let problem = format!("the request cannot be written as JSON: {error}");
            LlmFailure::new(crate::error::LlmErrorKind::InvalidRequest, problem)
        }))
    }

    fn body(
        config: &LlmConfig,
        request: LlmRequest<'_>,
        endpoint: &Endpoint,
        stream: bool,
    ) -> Result<Value, LlmFailure> {
        let mut body = request_body(config, request.messages, request.tools);
        if stream {
            body["stream"] = true.into();
            body["stream_options"] = serde_json::json!({"include_usage": true});
        }
        if let (Some(output), Some(body)) = (request.output, body.as_object_mut()) {
            set_output(body, output, endpoint.is_official())?;
        }
        if endpoint.is_official() {
            body["model"] = wire_model(config, endpoint)?.into();
            // Another provider's, from before a switch. OpenAI refuses it.
            for message in body["messages"].as_array_mut().into_iter().flatten() {
                if let Some(message) = message.as_object_mut() {
                    message.remove("reasoning_content");
                }
                let calls = message.get_mut("tool_calls").and_then(Value::as_array_mut);
                for call in calls.into_iter().flatten().filter_map(Value::as_object_mut) {
                    call.remove("extra_content");
                }
            }
        } else {
            // A gateway may have sent it, but not what our own providers noted.
            for message in body["messages"].as_array_mut().into_iter().flatten() {
                let calls = message.get_mut("tool_calls").and_then(Value::as_array_mut);
                for call in calls.into_iter().flatten().filter_map(Value::as_object_mut) {
                    if let Some(extra) = without_ours(call.remove("extra_content")) {
                        call.insert("extra_content".into(), extra);
                    }
                }
            }
        }
        Ok(body)
    }

    fn read(body: &[u8], may_be_empty: bool) -> Result<LlmResponse, LlmFailure> {
        read_reply(body, may_be_empty)
    }
}

impl_provider!(OpenAiProvider {
    /// True for every server: where one refuses `response_format`, the schema
    /// is put into the system message instead.
    supports_output_schema
});

#[cfg(test)]
mod tests {
    use super::super::endpoint::Deadline;
    use super::super::test_server::{Reply, Request, TestServer};
    use super::super::{LlmEvent, LlmProvider};
    use super::*;
    use crate::error::{self, Error, LlmErrorKind};
    use futures::StreamExt;
    use serde_json::json;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};
    use LlmErrorKind::*;

    fn config(server: &TestServer) -> LlmConfig {
        LlmConfig::new("test-model")
            .api_key("sk-secret")
            .base_url(&server.base_url)
            .timeout(Duration::from_secs(5))
            .stream_idle_timeout(Duration::from_secs(5))
    }

    fn prepare(config: LlmConfig, messages: &[Message]) -> (Endpoint, Value) {
        let provider = OpenAiProvider::new(config);
        let request = LlmRequest::new(messages, None);
        let call = provider.0.prepare(request, false).unwrap();
        let body = call.body().unwrap();
        (call.endpoint, body)
    }

    fn answer(text: &str) -> Reply {
        Reply::json(json!({"choices": [{"message": {"content": text}}]}))
    }

    /// Fails with `status` and asks for a retry in 1 ms, to keep tests fast.
    fn failing(status: &str, body: Value) -> Reply {
        Reply::new(status, "retry-after-ms: 1\r\n", &body.to_string())
    }

    fn data(chunk: Value) -> String {
        format!("data: {chunk}\n\n")
    }

    fn delta(delta: Value, finish_reason: Value) -> String {
        data(json!({"choices": [{"delta": delta, "finish_reason": finish_reason}]}))
    }

    const DONE: &str = "data: [DONE]\n\n";

    async fn chat(config: LlmConfig) -> error::Result<LlmResponse> {
        let provider = OpenAiProvider::new(config);
        provider.chat(&[Message::user("Hi")], None).await
    }

    async fn chat_failure(config: LlmConfig) -> LlmFailure {
        let error = chat(config).await.unwrap_err();
        error.llm_failure().expect("a typed failure").clone()
    }

    /// All text, then the final reply or the failure, wherever it surfaced.
    async fn stream(provider: &OpenAiProvider) -> (String, Result<LlmResponse, LlmFailure>) {
        let typed = |e: Error| e.llm_failure().expect("a typed failure").clone();
        let mut text = String::new();
        let mut events = match provider.chat_events(&[Message::user("Hi")], None).await {
            Ok(events) => events,
            Err(error) => return (text, Err(typed(error))),
        };
        let mut last = None;
        while let Some(event) = events.next().await {
            assert!(last.is_none(), "an event after the end");
            match event {
                Ok(LlmEvent::TextDelta(delta)) => text.push_str(&delta),
                Ok(LlmEvent::Completed(reply)) => last = Some(Ok(reply)),
                Ok(_) => {}
                Err(error) => last = Some(Err(typed(error))),
            }
        }
        (
            text,
            last.expect("a stream ends with Completed or an error"),
        )
    }

    async fn stream_failure(config: LlmConfig) -> (String, LlmFailure) {
        let (text, end) = stream(&OpenAiProvider::new(config)).await;
        (text, end.unwrap_err())
    }

    #[tokio::test]
    async fn chat_sends_the_request_and_reads_the_reply() {
        let server = TestServer::start([Reply::json(json!({
            "choices": [{"message": {"content": "hello"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 1},
        }))])
        .await;
        let reply = chat(config(&server)).await.unwrap();
        assert_eq!(reply.content, "hello");
        assert_eq!(reply.finish_reason.as_deref(), Some("length"));
        assert_eq!(reply.usage.unwrap().total_tokens, 1);

        let requests = server.requests();
        assert!(requests[0].head.starts_with("post /v1/chat/completions "));
        assert!(requests[0]
            .head
            .contains("authorization: bearer sk-secret\r\n"));
        assert_eq!(requests[0].body["messages"][0]["content"], "Hi");
    }

    #[tokio::test]
    async fn an_error_answer_keeps_its_details_but_not_the_key() {
        let body = json!({"error": {
            "message": "Incorrect API key provided: sk-secret.", "code": "invalid_api_key"
        }});
        let headers = "x-request-id: req_1\r\nRetry-After: 7\r\n";
        let server =
            TestServer::start([Reply::new("401 Unauthorized", headers, &body.to_string())]).await;
        let failure = chat_failure(config(&server)).await;
        assert_eq!(failure.kind, Authentication);
        assert_eq!(failure.status, Some(401));
        assert_eq!(failure.code.as_deref(), Some("invalid_api_key"));
        assert_eq!(failure.request_id.as_deref(), Some("req_1"));
        assert_eq!(failure.retry_after, Some(Duration::from_secs(7)));
        assert_eq!(failure.message, "Incorrect API key provided: [redacted].");
        assert_eq!(server.requests().len(), 1, "not retryable");
    }

    #[tokio::test]
    async fn a_huge_or_unfinished_error_body_still_gives_the_status() {
        let endless = Reply::new("500 Oops", "", &"<p>".repeat(100_000)).then_hang();
        let server = TestServer::start([endless]).await;
        let failure = chat_failure(config(&server).max_retries(0)).await;
        assert_eq!((failure.kind, failure.status), (Server, Some(500)));
        assert!(failure.message.len() < 1100);
    }

    #[tokio::test]
    async fn a_slow_error_body_does_not_hide_the_status() {
        let slow = || Reply::without_body("401 Unauthorized");
        let quick = |server: &TestServer| config(server).timeout(Duration::from_millis(300));

        let server = TestServer::start([slow()]).await;
        let failure = chat_failure(quick(&server)).await;
        assert_eq!((failure.kind, failure.status), (Authentication, Some(401)));

        let server = TestServer::start([slow()]).await;
        let failure = stream_failure(quick(&server)).await.1;
        assert_eq!((failure.kind, failure.status), (Authentication, Some(401)));
    }

    #[tokio::test]
    async fn asking_again_without_an_option_shares_the_time_limit() {
        let provider = OpenAiProvider::new(LlmConfig::new("m"));
        let sent = std::sync::atomic::AtomicU32::new(0);
        let deadline = Deadline::after(Duration::from_millis(20));
        let body = || Ok(json!({"stream_options": {}}));
        let result: Result<(), _> = provider
            .0
            .negotiate(body, deadline, |_| async {
                sent.fetch_add(1, Ordering::Relaxed);
                tokio::time::sleep(Duration::from_millis(30)).await;
                Err(LlmFailure::new(InvalidRequest, "no stream_options"))
            })
            .await;
        assert_eq!(result.unwrap_err().kind, InvalidRequest);
        assert_eq!(sent.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn passing_failures_are_retried_up_to_the_limit() {
        let busy = || {
            failing(
                "429 Too Many Requests",
                json!({"error": {"message": "busy"}}),
            )
        };
        let down = || failing("503 Service Unavailable", json!({}));

        let server = TestServer::start([busy(), down(), answer("ok")]).await;
        assert_eq!(chat(config(&server)).await.unwrap().content, "ok");

        let server = TestServer::start([busy(), busy(), answer("late")]).await;
        let failure = chat_failure(config(&server).max_retries(1)).await;
        assert_eq!(failure.kind, RateLimited);
        assert_eq!(server.requests().len(), 2);

        // A connection closed without an answer, then an error in a 200.
        let error = json!({"error": {"message": "upstream", "code": 502}});
        let in_body = Reply::new("200 OK", "retry-after-ms: 1\r\n", &error.to_string());
        let server = TestServer::start([Reply::hang_up(), in_body, answer("ok")]).await;
        assert_eq!(chat(config(&server)).await.unwrap().content, "ok");
    }

    #[tokio::test]
    async fn failures_that_waiting_cannot_fix_are_returned_at_once() {
        let error = |code: &str| json!({"error": {"message": "no", "code": code}});
        for (status, code, kind) in [
            ("429 Too Many Requests", "insufficient_quota", QuotaExceeded),
            ("400 Bad Request", "context_length_exceeded", ContextLength),
            ("400 Bad Request", "invalid_value", InvalidRequest),
        ] {
            let server = TestServer::start([failing(status, error(code)), answer("no")]).await;
            assert_eq!(chat_failure(config(&server)).await.kind, kind);
            assert_eq!(server.requests().len(), 1, "{code}");
        }

        // Asked to wait for an hour: that is for the caller to decide.
        let limited = Reply::new("429 Too Many Requests", "Retry-After: 3600\r\n", "");
        let server = TestServer::start([limited, answer("no")]).await;
        let failure = chat_failure(config(&server)).await;
        assert_eq!(failure.retry_after, Some(Duration::from_secs(3600)));
        assert_eq!(server.requests().len(), 1);
    }

    #[tokio::test]
    async fn a_silent_server_times_out() {
        let short = |server: &TestServer| {
            config(server)
                .timeout(Duration::from_millis(100))
                .stream_idle_timeout(Duration::from_millis(100))
                .max_retries(0)
        };
        let server = TestServer::start([Reply::silence()]).await;
        assert_eq!(chat_failure(short(&server)).await.kind, Timeout);

        // Headers arrive, the body does not.
        let server = TestServer::start([Reply::sse(["{"]).then_hang()]).await;
        assert_eq!(chat_failure(short(&server)).await.kind, Timeout);

        let server = TestServer::start([Reply::silence()]).await;
        assert_eq!(stream_failure(short(&server)).await.1.kind, Timeout);

        let stalled = Reply::sse([delta(json!({"content": "par"}), json!(null))]).then_hang();
        let server = TestServer::start([stalled]).await;
        let (text, failure) = stream_failure(short(&server)).await;
        assert_eq!((text.as_str(), failure.kind), ("par", Timeout));
    }

    #[tokio::test]
    async fn an_unreachable_server_is_a_connection_failure_without_credentials() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        let config = LlmConfig::new("m")
            .base_url(format!("http://user:hunter2@{address}/v1"))
            .max_retries(0);
        let failure = chat_failure(config).await;
        assert_eq!(failure.kind, Connection);
        assert!(!failure.to_string().contains("hunter2"), "{failure}");
    }

    #[tokio::test]
    async fn settings_that_cannot_work_fail_before_any_request() {
        let openai = |model: &str, key: &str| {
            LlmConfig::new(model)
                .api_key(key)
                .base_url("https://api.openai.com/v1")
        };
        let failure = chat_failure(openai("gpt-6-luna", " ")).await;
        assert_eq!(failure.kind, Authentication);
        assert!(failure.message.contains("OPENAI_API_KEY not set"));

        let failure = chat_failure(openai("anthropic/claude-sonnet-5-6", "k")).await;
        assert_eq!(failure.kind, InvalidRequest);
        assert!(failure.message.contains("base_url"), "{failure}");

        let failure = chat_failure(openai("m", "sk-secret\nX-Evil: 1")).await;
        assert_eq!(failure.kind, Authentication);
        assert!(!failure.to_string().contains("sk-secret"));

        let failure = chat_failure(openai("m", "k").base_url("localhost:11434/v1")).await;
        assert_eq!(failure.kind, InvalidRequest);
    }

    #[tokio::test]
    async fn openai_prefix_is_removed_for_openai_only() {
        let wire_model = |base_url: &str| {
            let config = LlmConfig::new("openai/gpt-6-luna")
                .api_key("k\n")
                .base_url(base_url);
            let (endpoint, body) = prepare(config, &[]);
            assert_eq!(endpoint.authorization().unwrap(), "Bearer k");
            body["model"].clone()
        };
        assert_eq!(wire_model("https://api.openai.com/v1"), "gpt-6-luna");
        assert_eq!(
            wire_model("https://openrouter.ai/api/v1"),
            "openai/gpt-6-luna"
        );
    }

    #[tokio::test]
    async fn a_custom_server_needs_no_key_and_gets_the_model_unchanged() {
        let server = TestServer::start([answer("ok")]).await;
        let mut config = config(&server).api_key("");
        config.model = "anthropic/claude-sonnet-5-6".to_string();
        chat(config).await.unwrap();
        let requests = server.requests();
        assert!(!requests[0].head.contains("authorization"));
        assert_eq!(requests[0].body["model"], "anthropic/claude-sonnet-5-6");
    }

    #[tokio::test]
    async fn a_stream_gives_text_tool_calls_usage_and_the_whole_reply() {
        let call = |fragment: Value| delta(json!({"tool_calls": [fragment]}), json!(null));
        let wire = [
            ": keep-alive\r\n\r\n".to_string(),
            delta(json!({"role": "assistant", "content": ""}), json!(null)),
            delta(json!({"content": "Hé"}), json!(null)),
            delta(json!({"content": "llo 😀"}), json!(null)),
            call(json!({"index": 0, "id": "c1", "function": {"name": "f", "arguments": ""}})),
            call(json!({"index": 0, "function": {"arguments": "{\"a\""}})),
            call(json!({"index": 0, "function": {"arguments": ":1}"}})),
            delta(json!({}), json!("tool_calls")),
            data(json!({"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 3}})),
            DONE.to_string(),
        ]
        .concat();
        // Seven bytes at a time cuts lines and characters apart.
        let server = TestServer::start([Reply::sse(wire.as_bytes().chunks(7))]).await;
        let provider = OpenAiProvider::new(config(&server));
        let events: Vec<_> = provider
            .chat_events(&[Message::user("Hi")], None)
            .await
            .unwrap()
            .map(|event| event.unwrap())
            .collect()
            .await;

        assert!(matches!(&events[0], LlmEvent::TextDelta(t) if t == "Hé"));
        assert!(matches!(&events[1], LlmEvent::TextDelta(t) if t == "llo 😀"));
        assert!(matches!(
            &events[2],
            LlmEvent::ToolCallDelta { index: 0, id: Some(id), name: Some(name), .. }
                if id == "c1" && name == "f"
        ));
        assert_eq!(events.len(), 6);
        let LlmEvent::Completed(reply) = &events[5] else {
            panic!("the last event is {:?}", events[5]);
        };
        assert_eq!(reply.content, "Héllo 😀");
        assert_eq!(reply.tool_calls[0].arguments(), "{\"a\":1}");
        assert_eq!(reply.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(reply.usage.as_ref().unwrap().total_tokens, 5);

        let requests = server.requests();
        assert_eq!(requests[0].body["stream"], true);
        assert_eq!(requests[0].body["stream_options"]["include_usage"], true);
    }

    #[tokio::test]
    async fn chat_stream_gives_only_text() {
        let server = TestServer::start([Reply::sse([
            delta(json!({"content": "a"}), json!(null)),
            delta(json!({"content": "b"}), json!("stop")),
            DONE.to_string(),
        ])])
        .await;
        let provider = OpenAiProvider::new(config(&server));
        let text = provider.chat_stream(&[Message::user("Hi")], None).await;
        let text: Vec<_> = text.unwrap().map(|t| t.unwrap()).collect().await;
        assert_eq!(text, ["a", "b"]);
    }

    #[tokio::test]
    async fn stream_endings_other_than_done() {
        let text = |t: &str, reason: Value| delta(json!({"content": t}), reason);
        // Complete: a finish reason, then the server closes or says nothing.
        let closed = Reply::sse([text("hi", json!("stop"))]);
        let open = Reply::sse([text("hi", json!("stop"))]).then_hang();
        let no_blank_line = Reply::sse([text("hi", json!(null)), "data: [DONE]".to_string()]);
        for reply in [closed, open, no_blank_line] {
            let server = TestServer::start([reply]).await;
            let config = config(&server).stream_idle_timeout(Duration::from_millis(100));
            let (_, end) = stream(&OpenAiProvider::new(config)).await;
            assert_eq!(end.unwrap().content, "hi");
        }

        // Cut: between events, and inside one.
        for tail in ["", "data: {\"choices\": [{\"del"] {
            let server =
                TestServer::start([Reply::sse([text("hi", json!(null)), tail.to_string()])]).await;
            let (seen, failure) = stream_failure(config(&server)).await;
            assert_eq!((seen.as_str(), failure.kind), ("hi", Connection));
            assert_eq!(server.requests().len(), 1, "text was already handed out");
        }

        // An error, a refusal and a filtered reply.
        let error = json!({"error": {"message": "sk-secret is over its limit", "code": 429}});
        let named = "event: error\ndata: {\"type\": \"overloaded_error\", \"message\": \"x\"}\n\n";
        for (tail, kind) in [
            (data(error.clone()), RateLimited),
            (format!("data: {error}"), RateLimited),
            (named.to_string(), Server),
            ("data: nonsense\n\n".to_string(), InvalidResponse),
        ] {
            let server = TestServer::start([Reply::sse([text("hi", json!(null)), tail])]).await;
            let (seen, failure) = stream_failure(config(&server)).await;
            assert_eq!((seen.as_str(), failure.kind), ("hi", kind));
            assert!(!failure.message.contains("sk-secret"), "{failure}");
        }
        let refused = delta(json!({"refusal": "I can't"}), json!("stop"));
        let filtered = delta(json!({}), json!("content_filter"));
        for (chunk, kind) in [(refused, Refusal), (filtered, ContentFilter)] {
            let server = TestServer::start([Reply::sse([chunk, DONE.to_string()])]).await;
            assert_eq!(stream_failure(config(&server)).await.1.kind, kind);
        }
    }

    #[tokio::test]
    async fn a_stream_is_retried_only_before_its_first_event() {
        let good = || Reply::sse([delta(json!({"content": "ok"}), json!("stop"))]);
        // Refused outright, cut before any event, then fine.
        let server = TestServer::start([
            failing("503 Service Unavailable", json!({})),
            Reply::sse([": hello\n\n"]),
            good(),
        ])
        .await;
        let (text, end) = stream(&OpenAiProvider::new(config(&server))).await;
        assert_eq!(text, "ok");
        assert!(end.is_ok());
        assert_eq!(server.requests().len(), 3);
    }

    #[tokio::test]
    async fn keep_alives_after_the_finish_reason_do_not_hold_the_reply() {
        let answer = delta(json!({"content": "hi"}), json!("stop"));
        let comments = std::iter::repeat_n(": ping\n\n".to_string(), 2000);
        let server = TestServer::start([Reply::sse(std::iter::once(answer).chain(comments))]).await;
        let config = config(&server).stream_idle_timeout(Duration::from_millis(100));
        let started = Instant::now();
        let (_, end) = stream(&OpenAiProvider::new(config)).await;
        assert_eq!(end.unwrap().content, "hi");
        // The server goes on for at least 4 s.
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[tokio::test]
    async fn dropping_a_stream_closes_the_connection() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
            let first = delta(json!({"content": "a"}), json!(null));
            socket
                .write_all(format!("{head}{first}").as_bytes())
                .await
                .unwrap();
            // Ends only when the client closes. A reset is a close as well.
            let _ = socket.read_to_end(&mut Vec::new()).await;
        });
        let provider = OpenAiProvider::new(LlmConfig::new("m").api_key("").base_url(base_url));
        let mut events = provider
            .chat_events(&[Message::user("Hi")], None)
            .await
            .unwrap();
        assert!(matches!(
            events.next().await,
            Some(Ok(LlmEvent::TextDelta(_)))
        ));
        assert!(!server.is_finished());
        drop(events);
        let closed = tokio::time::timeout(Duration::from_secs(5), server).await;
        closed.expect("the connection is still open").unwrap();
    }

    #[tokio::test]
    async fn a_server_without_stream_options_is_asked_again_without_them() {
        let refuse = failing(
            "400 Bad Request",
            json!({"detail": [{"loc": ["body", "stream_options"], "msg": "extra field"}]}),
        );
        let good = || Reply::sse([delta(json!({"content": "ok"}), json!("stop"))]);
        let server = TestServer::start([refuse, good(), good()]).await;
        let provider = OpenAiProvider::new(config(&server).max_retries(0));
        for _ in 0..2 {
            assert!(stream(&provider).await.1.is_ok());
        }
        let requests = server.requests();
        let asked: Vec<_> = requests
            .iter()
            .map(|r| r.body.get("stream_options").is_some())
            .collect();
        assert_eq!(
            asked,
            [true, false, false],
            "remembered for the second call"
        );
    }

    #[tokio::test]
    async fn a_server_that_cannot_stream_is_asked_for_the_whole_reply() {
        let refusals = [
            "Your organization must be verified to stream this model.",
            "Unsupported value: 'stream' does not support true with this model.",
            "streaming is not supported",
        ];
        for message in refusals {
            let refuse = failing("400 Bad Request", json!({"error": {"message": message}}));
            let good = || {
                let message = json!({"content": "ok"});
                Reply::json(json!({"choices": [{"message": message, "finish_reason": "stop"}]}))
            };
            let server = TestServer::start([refuse, good(), good()]).await;
            let provider = OpenAiProvider::new(config(&server).max_retries(0));
            for _ in 0..2 {
                let (_, reply) = stream(&provider).await;
                assert_eq!(reply.unwrap().content, "ok", "{message}");
            }
            let requests = server.requests();
            let asked =
                |r: &Request| [&r.body["stream"], &r.body["stream_options"]].map(|v| !v.is_null());
            let asked: Vec<_> = requests.iter().map(asked).collect();
            assert_eq!(asked, [[true; 2], [false; 2], [false; 2]], "{message}");
        }
    }

    #[tokio::test]
    async fn an_error_event_without_details_does_not_complete_the_reply() {
        let error = json!({"type": "error", "error": {"code": 0, "message": ""}});
        let events = [
            delta(json!({"content": "half of"}), json!(null)),
            format!("data: {error}\n\n"),
            DONE.to_string(),
        ];
        let server = TestServer::start([Reply::sse(events)]).await;
        let provider = OpenAiProvider::new(config(&server).max_retries(0));
        let (seen, reply) = stream(&provider).await;
        assert_eq!(seen, "half of");
        assert!(reply.is_err(), "{reply:?}");
    }

    /// The request is built anew each time, so nothing that a server refused
    /// earlier may come back.
    #[tokio::test]
    async fn refusals_one_after_the_other_add_up() {
        let refuse = |what: &str| {
            let message = format!("{what} is not supported");
            failing("400 Bad Request", json!({"error": {"message": message}}))
        };
        let format = "Invalid schema for response_format";
        let refusals = [
            refuse(format),
            refuse("temperature"),
            refuse("max_completion_tokens"),
        ];
        let busy = failing("503 Service Unavailable", json!({}));
        let replies = refusals
            .into_iter()
            .chain([busy, answer("ok"), answer("ok")]);
        let server = TestServer::start(replies).await;
        let provider = OpenAiProvider::new(config(&server).max_tokens(9));
        let (messages, output) = (
            [Message::user("Hi")],
            OutputSchema::new("n", strict_schema()),
        );
        for _ in 0..2 {
            let request = LlmRequest::new(&messages, None).with_output(&output);
            assert_eq!(provider.respond(request).await.unwrap().content, "ok");
        }
        let sent: Vec<_> = (server.requests().iter())
            .map(|request| {
                let has = |name: &str| request.body.get(name).is_some();
                [
                    has("response_format"),
                    has("temperature"),
                    has("max_tokens"),
                ]
            })
            .collect();
        let expected = [
            [true, true, true],
            [false, true, true],
            [false, false, true],
            [false, false, false],
            // A new attempt, which does not know that the schema was refused.
            [true, false, false],
            [true, false, false],
        ];
        assert_eq!(sent, expected);
    }

    #[tokio::test]
    async fn a_plain_json_answer_to_a_stream_request_works() {
        let server = TestServer::start([answer("whole")]).await;
        let (text, end) = stream(&OpenAiProvider::new(config(&server))).await;
        assert_eq!(text, "whole");
        assert_eq!(end.unwrap().content, "whole");
    }

    #[test]
    fn model_families_match_whole_names() {
        let uses_new_limit = |model: &str| {
            OpenAiProvider::new(LlmConfig::new(model).max_tokens(9))
                .build_request_body(&[], None)
                .get("max_completion_tokens")
                .is_some()
        };
        for model in [
            "o1",
            "o1-mini",
            "openai/o3:free",
            "gpt-5.1-chat-latest",
            "gpt-5-mini",
            "ft:o4-mini-2025-04-16:org::id",
        ] {
            assert!(uses_new_limit(model), "{model}");
        }
        for model in [
            "o100-local",
            "gpt-50",
            "gpt-5-chat-latest",
            "gpt-4o",
            "ft:gpt-4o:org",
        ] {
            assert!(!uses_new_limit(model), "{model}");
        }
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
    fn claude_behind_a_gateway_gets_only_a_chosen_temperature() {
        for model in [
            "anthropic/claude-opus-5-6",
            "bedrock/us.anthropic.claude-sonnet-5-6",
            "Claude-Haiku-5-5",
        ] {
            let body = |config| OpenAiProvider::new(config).build_request_body(&[], None);
            let usual = body(LlmConfig::new(model));
            assert!(usual.get("temperature").is_none(), "{usual}");
            let chosen = body(LlmConfig::new(model).temperature(0.5));
            assert_eq!(chosen["temperature"], 0.5, "{chosen}");
        }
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

    /// The request bodies of two calls to a server that answers `first` once.
    async fn bodies_after(message: &str, config: impl Fn(LlmConfig) -> LlmConfig) -> Vec<Value> {
        let refuse = failing("400 Bad Request", json!({"error": {"message": message}}));
        let server = TestServer::start([refuse, answer("ok"), answer("ok")]).await;
        let provider = OpenAiProvider::new(config(super::tests::config(&server).max_retries(0)));
        for _ in 0..2 {
            let _ = provider.chat(&[Message::user("Hi")], None).await;
        }
        let requests = server.requests();
        requests.iter().map(|r| r.body.clone()).collect()
    }

    #[tokio::test]
    async fn a_refused_default_temperature_is_left_out_but_a_chosen_one_is_not() {
        let refusal = "`temperature` is deprecated for this model.";
        let sent = |bodies: &[Value]| -> Vec<bool> {
            let has = |body: &Value| body.get("temperature").is_some();
            bodies.iter().map(has).collect()
        };
        let default = bodies_after(refusal, |config| config).await;
        assert_eq!(sent(&default), [true, false, false]);
        let chosen = bodies_after(refusal, |config| config.temperature(0.2)).await;
        assert_eq!(sent(&chosen), [true, true], "the first call failed");
    }

    #[tokio::test]
    async fn the_token_limit_is_renamed_where_the_server_asks_for_it() {
        let refusal = "Unsupported parameter: 'max_tokens' is not supported with this model. \
                       Use 'max_completion_tokens' instead.";
        let bodies = bodies_after(refusal, |config| config.max_tokens(9)).await;
        assert_eq!(bodies.len(), 3);
        for body in &bodies[1..] {
            assert!(body.get("max_tokens").is_none());
            assert_eq!(body["max_completion_tokens"], 9);
        }
    }

    #[test]
    fn schemas_without_properties_are_completed() {
        let empty = json!({"type": "object", "properties": {}});
        for incomplete in [
            json!(null),
            json!({}),
            json!({"type": "object"}),
            json!({"type": "object", "properties": null}),
        ] {
            assert_eq!(wire_schema(&incomplete), empty, "{incomplete}");
        }
        let full = json!({"type": "object", "properties": {"a": {}}, "required": ["a"]});
        assert_eq!(wire_schema(&full), full);
    }

    #[tokio::test]
    async fn an_empty_reply_to_tool_results_is_an_answer() {
        let mut asked = Message::assistant("");
        asked.tool_calls = Some(vec![super::super::ToolCall::new("a", "send", "{}")]);
        let messages = [Message::user("Hi"), asked, Message::tool("a", "sent")];
        let nothing =
            || json!({"choices": [{"message": {"content": null}, "finish_reason": "stop"}]});
        let server = TestServer::start([
            Reply::json(nothing()),
            Reply::sse([delta(json!({}), json!("stop")), DONE.to_string()]),
            Reply::json(nothing()),
        ])
        .await;
        let provider = OpenAiProvider::new(config(&server));
        assert_eq!(provider.chat(&messages, None).await.unwrap().content, "");
        let events = provider.chat_events(&messages, None).await.unwrap();
        let events: Vec<_> = events.collect().await;
        assert!(
            matches!(&events[..], [Ok(LlmEvent::Completed(_))]),
            "{events:?}"
        );
        // To a question it is still none.
        assert!(provider.chat(&messages[..1], None).await.is_err());
    }

    #[test]
    fn extra_content_goes_back_to_gateways_but_not_to_openai() {
        let mut call = super::super::ToolCall::new("a", "f", "{}");
        call.extra_content = Some(json!({"google": {"thought_signature": "sig"}}));
        let mut asked = Message::assistant("");
        asked.tool_calls = Some(vec![call]);
        asked.reasoning_content = Some("because".into());
        let sent = |base_url: &str| {
            let config = LlmConfig::new("m").api_key("k").base_url(base_url);
            let (_, body) = prepare(config, &[asked.clone()]);
            let message = &body["messages"][0];
            let reasoning = message.get("reasoning_content").is_some();
            let extra = message["tool_calls"][0].get("extra_content").is_some();
            assert_eq!(reasoning, extra);
            extra
        };
        assert!(sent(
            "https://generativelanguage.googleapis.com/v1beta/openai"
        ));
        assert!(!sent("https://api.openai.com/v1"));
    }

    #[test]
    fn what_our_providers_noted_does_not_go_to_gateways() {
        let google = json!({"google": {"thought_signature": "sig"}});
        let claude = json!({super::super::anthropic::EXTRA: {"content": [{"type": "thinking"}]}});
        let openai = json!({super::super::responses::EXTRA: {"items": [{"type": "reasoning"}]}});
        let mut all = google.clone();
        for ours in [&claude, &openai] {
            let ours = ours.as_object().unwrap().clone();
            all.as_object_mut().unwrap().extend(ours);
        }
        for (extra, expected) in [(claude, None), (openai, None), (all, Some(&google))] {
            let mut call = super::super::ToolCall::new("a", "f", "{}");
            call.extra_content = Some(extra);
            let mut asked = Message::assistant("");
            asked.tool_calls = Some(vec![call]);
            let config = LlmConfig::new("m").base_url("http://gateway.local/v1");
            let (_, body) = prepare(config, &[asked]);
            let call = &body["messages"][0]["tool_calls"][0];
            assert_eq!(call.get("extra_content"), expected);
        }
    }

    fn strict_schema() -> Value {
        json!({"type": "object", "properties": {"n": {"type": "integer"}},
               "required": ["n"], "additionalProperties": false})
    }

    fn body_with(base_url: &str, messages: &[Message], output: &OutputSchema) -> Value {
        let config = LlmConfig::new("m").api_key("k").base_url(base_url);
        let request = LlmRequest::new(messages, None).with_output(output);
        let provider = OpenAiProvider::new(config);
        let call = provider.0.prepare(request, false);
        call.unwrap().body().unwrap()
    }

    #[test]
    fn a_schema_is_sent_as_it_is_and_strict_where_that_is_allowed() {
        let mut limited = strict_schema();
        limited["properties"]["n"]["minimum"] = json!(1);
        let mut optional = strict_schema();
        optional["required"] = json!([]);
        let (openai, other) = ("https://api.openai.com/v1", "https://example.org/v1");
        for (url, schema, strict) in [
            (openai, strict_schema(), true),
            (openai, limited.clone(), true),
            (openai, optional, false),
            (other, strict_schema(), true),
            (other, limited, false),
        ] {
            let output = OutputSchema::new("count", schema.clone());
            let body = body_with(url, &[Message::user("Hi")], &output);
            let expected = json!({"type": "json_schema", "json_schema": {
                "name": "count", "schema": schema, "strict": strict}});
            assert_eq!(body["response_format"], expected);
            assert_eq!(body["messages"].as_array().unwrap().len(), 1);
        }
    }

    #[test]
    fn a_schema_that_openai_never_takes_is_asked_for_in_words() {
        let list = OutputSchema::new("list", json!({"type": "array"}));
        let messages = [Message::system("Be brief"), Message::user("Hi")];
        for (messages, start) in [(&messages[..], "Be brief\n\n"), (&messages[1..], "Your")] {
            let body = body_with("https://api.openai.com/v1", messages, &list);
            assert!(body.get("response_format").is_none());
            let sent = body["messages"].as_array().unwrap();
            assert_eq!(sent.len(), 2);
            assert_eq!(sent[0]["role"], "system");
            let text = sent[0]["content"].as_str().unwrap();
            assert!(text.starts_with(start) && text.contains(r#"{"type":"array"}"#));
        }

        let bad = OutputSchema::new("a b", strict_schema());
        let request = LlmRequest::new(&messages, None).with_output(&bad);
        let failure = OpenAiProvider::new(LlmConfig::new("m").api_key("k"));
        let failure = (failure.0.prepare(request, false))
            .and_then(|call| call.body())
            .unwrap_err();
        assert_eq!(failure.kind, InvalidRequest);
    }

    #[tokio::test]
    async fn a_refused_response_format_becomes_an_instruction_and_stays_one() {
        for refusal in [
            "This response_format type is unavailable now",
            "Invalid parameter: 'response_format' of type 'json_schema' is not supported",
            "Function calling with a response mime type: 'application/json' is unsupported",
        ] {
            let refused = failing("400 Bad Request", json!({"error": {"message": refusal}}));
            let server = TestServer::start([refused, answer("{}"), answer("{}")]).await;
            let provider = OpenAiProvider::new(config(&server));
            let output = OutputSchema::new("count", strict_schema());
            let messages = [Message::user("Hi")];
            for _ in 0..2 {
                let request = LlmRequest::new(&messages, None).with_output(&output);
                assert_eq!(provider.respond(request).await.unwrap().content, "{}");
            }
            let requests = server.requests();
            assert_eq!(requests.len(), 3, "{refusal}");
            assert!(requests[0].body.get("response_format").is_some());
            for request in &requests[1..] {
                assert!(request.body.get("response_format").is_none());
                let system = request.body["messages"][0]["content"].as_str().unwrap();
                assert!(system.contains(&strict_schema().to_string()), "{system}");
            }
        }
    }

    #[tokio::test]
    async fn a_refused_schema_does_not_turn_schemas_off() {
        // The property must not be taken for the parameter `temperature`.
        let refusal = "Invalid schema for response_format 'a': In context=('properties', \
                       'temperature'), 'oneOf' is not permitted.";
        let refused = failing("400 Bad Request", json!({"error": {"message": refusal}}));
        let server = TestServer::start([refused, answer("{}"), answer("{}")]).await;
        let provider = OpenAiProvider::new(config(&server));
        let output = OutputSchema::new("count", strict_schema());
        let messages = [Message::user("Hi")];
        for _ in 0..2 {
            let request = LlmRequest::new(&messages, None).with_output(&output);
            assert_eq!(provider.respond(request).await.unwrap().content, "{}");
        }
        let requests = server.requests();
        assert_eq!(requests.len(), 3);
        assert!(requests[1].body.get("response_format").is_none());
        let system = requests[1].body["messages"][0]["content"].as_str().unwrap();
        assert!(system.contains(&strict_schema().to_string()), "{system}");
        assert!(requests[2].body.get("response_format").is_some());
        for request in requests.iter() {
            assert!(request.body.get("temperature").is_some());
        }
    }

    #[test]
    fn direct_body_bytes_matches_value_body_across_modes() {
        let messages = [Message::system("Be brief"), Message::user("Hi")];
        let tools = [
            ToolDefinition {
                name: "lookup".into(),
                description: "Find it".into(),
                parameters: json!({"type": "object", "properties": {"q": {"type": "string"}}}),
            },
            ToolDefinition {
                name: "ping".into(),
                description: "No props".into(),
                parameters: json!({"type": "object"}),
            },
        ];
        for model in ["gpt-4o-mini", "gpt-6-luna", "o3-mini", "openai/gpt-4o"] {
            for stream in [false, true] {
                for with_tools in [false, true] {
                    let mut cfg = LlmConfig::new(model);
                    cfg.max_tokens = Some(256);
                    let req = LlmRequest::new(&messages, with_tools.then_some(&tools[..]));
                    let endpoint = Endpoint::of(
                        &OPENAI,
                        Some("http://127.0.0.1:1/v1"),
                        &["chat", "completions"],
                        Some("sk-test"),
                        cfg.connect_timeout,
                        false,
                    )
                    .unwrap();
                    let mut via_value = ChatCompletions::body(&cfg, req, &endpoint, stream).unwrap();
                    let raw = ChatCompletions::body_bytes(&cfg, req, &endpoint, stream)
                        .expect("fast path should run")
                        .unwrap();
                    let mut via_bytes: Value = serde_json::from_slice(&raw).unwrap();
                    // Direct `f32` serialization writes `0.7` instead of `json!(f32)`'s
                    // widened `0.699999988079071`; compare temperature within f32 epsilon.
                    if let (Some(a), Some(b)) = (
                        via_bytes.as_object_mut().and_then(|o| o.remove("temperature")),
                        via_value.as_object_mut().and_then(|o| o.remove("temperature")),
                    ) {
                        assert!((a.as_f64().unwrap() - b.as_f64().unwrap()).abs() < 1e-6);
                    }
                    assert_eq!(via_bytes, via_value, "model={model} stream={stream} tools={with_tools}");
                }
            }
        }
    }
}
