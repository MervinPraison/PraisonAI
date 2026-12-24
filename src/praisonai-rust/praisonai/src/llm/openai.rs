//! Provider for OpenAI and every server that speaks its Chat Completions API.

use std::collections::VecDeque;
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::header::CONTENT_TYPE;
use reqwest::Response;
use serde_json::{Map, Value};

use super::endpoint::{read_whole, timed_out, Deadline, Endpoint};
use super::failure::{failure_from_error, find_error, redact, sanitize, ResponseMeta};
use super::http::{reply_too_large, transport_failure, MAX_REPLY_BYTES};
use super::reply::{read_reply, StreamedReply};
use super::retry::with_retries;
use super::{
    default_temperature, events_from_response, text_of, LlmConfig, LlmEvent, LlmEventStream,
    LlmProvider, LlmResponse, Message, Role,
};
use crate::error::{self, Error, LlmErrorKind, LlmFailure};
use crate::sse::{SseDecoder, SseEvent};
use crate::tools::ToolDefinition;

/// OpenAI-compatible LLM provider
///
/// Failed calls return [`Error::LlmFailure`]. Kinds that can pass are retried
/// first, see [`LlmConfig::max_retries`]. A reply with neither text nor tool
/// calls is a failure too, unless its `finish_reason` is `"length"` or it
/// answers tool results and the model says that it is done.
///
/// OpenAI itself needs an API key and a plain model name (an `openai/` prefix
/// is removed). For any other base URL the key is optional and the model name
/// is sent as given, since gateways route on its prefix.
pub struct OpenAiProvider {
    config: LlmConfig,
    /// Which of [`FALLBACKS`] the server has turned out to need.
    needed: [AtomicBool; FALLBACKS.len()],
}

/// A parameter that some servers or models refuse although the caller did not
/// ask for it, and what to send instead. Names cannot tell which ones do: an
/// Azure deployment may have any name, and new models drop old parameters.
struct Fallback {
    /// Any of these in the message of an `InvalidRequest` failure means this.
    signs: &'static [&'static str],
    /// Changes the request. Returns false if there was nothing to change.
    change: fn(&LlmConfig, &mut Map<String, Value>) -> bool,
}

const FALLBACKS: [Fallback; 3] = [
    Fallback {
        signs: &["stream_options", "include_usage"],
        change: |_, body| body.remove("stream_options").is_some(),
    },
    // Claude 4.7 and later, and OpenAI's reasoning models. A temperature that
    // the caller chose is never dropped silently.
    Fallback {
        signs: &["temperature"],
        change: |config, body| {
            !has_custom_temperature(config) && body.remove("temperature").is_some()
        },
    },
    // The same limit under its newer name.
    Fallback {
        signs: &["max_completion_tokens"],
        change: |_, body| match body.remove("max_tokens") {
            Some(limit) => body.insert("max_completion_tokens".into(), limit).is_none(),
            None => false,
        },
    },
];

fn has_custom_temperature(config: &LlmConfig) -> bool {
    config.temperature_explicit || (config.temperature - default_temperature()).abs() > f32::EPSILON
}

impl OpenAiProvider {
    /// Create a new OpenAI provider
    pub fn new(config: LlmConfig) -> Self {
        // The HTTP client is picked per request, from the runtime that runs
        // it, so a provider built in sync code works under any runtime.
        Self {
            config,
            needed: Default::default(),
        }
    }

    /// Create with default config
    pub fn default_model() -> Self {
        Self::new(LlmConfig::default())
    }

    /// Build the Chat Completions JSON request body with model-aware parameter normalization.
    ///
    /// Reasoning models (the `gpt-5`, `gpt-6`, `o1`, `o3` and `o4` families, but not
    /// `gpt-5-chat`) use `max_completion_tokens` instead of `max_tokens` and reject
    /// `temperature` unless `gpt-6-luna` is run with `reasoning_effort = "none"`.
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
        // Fine-tuned models are named `ft:<base model>:<organization>:...`.
        let bare = bare.strip_prefix("ft:").unwrap_or(&bare);
        let is_luna = in_family(bare, "gpt-6-luna");
        let is_reasoning = ["gpt-5", "gpt-6", "o1", "o3", "o4"]
            .iter()
            .any(|family| in_family(bare, family))
            && !in_family(bare, "gpt-5-chat");

        let mut body = serde_json::json!({
            "model": self.config.model,
            "messages": messages,
        });

        let has_tools = tools.is_some_and(|t| !t.is_empty());
        let custom_temp = has_custom_temperature(&self.config);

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
                                "parameters": wire_schema(&t.parameters),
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

/// The parameter schema as OpenAI demands it: an object schema that lists its
/// properties. Tools without parameters, many MCP tools among them, often
/// leave that out, and one such tool makes OpenAI reject the whole request.
fn wire_schema(schema: &Value) -> Value {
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
fn in_family(model: &str, family: &str) -> bool {
    model
        .strip_prefix(family)
        .is_some_and(|rest| !rest.starts_with(|c: char| c.is_ascii_alphanumeric()))
}

/// Everything about a call that is the same for each attempt.
struct Call {
    endpoint: Endpoint,
    body: Value,
    /// Whether the model is answering tool results and may have nothing to add.
    may_be_empty: bool,
}

impl OpenAiProvider {
    /// Check the settings and build the request. Fails before any network use.
    fn prepare(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<Call, LlmFailure> {
        let endpoint = Endpoint::new(
            self.config.base_url.as_deref(),
            &["chat", "completions"],
            self.config.api_key.as_deref(),
            self.config.connect_timeout,
        )?;
        let mut body = self.build_request_body(messages, tools);
        if endpoint.is_openai() {
            let model = self.config.model.as_str();
            let model = model.strip_prefix("openai/").unwrap_or(model);
            if let Some((provider, _)) = model.split_once('/') {
                return Err(LlmFailure::new(
                    LlmErrorKind::InvalidRequest,
                    format!(
                        "model {model:?} names the provider {provider:?}, but requests go to \
                         OpenAI ({}). Set base_url to a server that offers this model, or use \
                         an OpenAI model name",
                        endpoint.host()
                    ),
                ));
            }
            body["model"] = model.into();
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
        }
        Ok(Call {
            endpoint,
            body,
            may_be_empty: messages.last().is_some_and(|m| m.role == Role::Tool),
        })
    }

    /// Send `body` with `send`, and again with each of [`FALLBACKS`] that the
    /// answer calls for. What was learned is used from the start next time. All
    /// of it shares the `deadline`; once that is over, the answer stands.
    async fn negotiate<T, Fut>(
        &self,
        body: &Value,
        deadline: Deadline,
        send: impl Fn(Value) -> Fut,
    ) -> Result<T, LlmFailure>
    where
        Fut: Future<Output = Result<T, LlmFailure>>,
    {
        let mut body = body.clone();
        let change = |fallback: &Fallback, body: &mut Value| {
            let body = body.as_object_mut();
            body.is_some_and(|body| (fallback.change)(&self.config, body))
        };
        for (fallback, needed) in FALLBACKS.iter().zip(&self.needed) {
            if needed.load(Ordering::Relaxed) {
                change(fallback, &mut body);
            }
        }
        // Ends, because each change can be made only once.
        loop {
            let failure = match send(body.clone()).await {
                Err(failure) if failure.kind == LlmErrorKind::InvalidRequest => failure,
                result => return result,
            };
            let mut changed = false;
            for (fallback, needed) in FALLBACKS.iter().zip(&self.needed) {
                let named = |sign: &&str| failure.message.contains(*sign);
                if fallback.signs.iter().any(named) && change(fallback, &mut body) {
                    needed.store(true, Ordering::Relaxed);
                    changed = true;
                }
            }
            if !changed || deadline.left().is_zero() {
                return Err(failure);
            }
        }
    }

    /// One attempt at a stream, up to and including its first event: until
    /// then nothing was handed out, so the attempt can still be repeated.
    ///
    /// The `deadline` is for the headers. The first event may take longer, as long as
    /// the server shows that it is alive (`stream_idle_timeout`).
    async fn open_stream(
        &self,
        call: &Call,
        body: &Value,
        deadline: Deadline,
    ) -> Result<LlmEventStream, LlmFailure> {
        let sent = call.endpoint.send(body, deadline, "response headers");
        let response = sent.await?;

        // Some servers ignore `stream` and send the whole reply.
        let is_json = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.to_ascii_lowercase().contains("json"));
        if is_json {
            let parse = |bytes: &[u8]| read_reply(bytes, call.may_be_empty);
            let reply = deadline.enforce("complete reply", read_whole(response, parse));
            let reply = reply.await.map_err(|f| redact(f, call.endpoint.key()))?;
            return Ok(events_from_response(reply));
        }

        let mut events = EventReader {
            meta: ResponseMeta::new(&response),
            response,
            idle_timeout: self.config.stream_idle_timeout,
            key: call.endpoint.key().map(str::to_string),
            // The size of the whole stream is limited too, see `read`.
            decoder: SseDecoder::new(MAX_REPLY_BYTES),
            received: 0,
            finished_at: None,
            reply: StreamedReply::new(call.may_be_empty),
            pending: VecDeque::new(),
            ended: false,
        };
        let first = events.advance().await;
        let first = first.map_err(|failure| redact(failure, call.endpoint.key()))?;
        events.ended = matches!(first, LlmEvent::Completed(_));
        let rest = futures::stream::unfold(events, |mut events| async move {
            let event = events.next().await?;
            Some((event.map_err(Error::from), events))
        });
        Ok(Box::pin(
            futures::stream::once(futures::future::ready(Ok(first))).chain(rest),
        ))
    }
}

/// Reads a response body as model events.
struct EventReader {
    meta: ResponseMeta,
    response: Response,
    idle_timeout: Duration,
    key: Option<String>,
    decoder: SseDecoder,
    /// Bytes so far.
    received: usize,
    /// When the finish reason was seen.
    finished_at: Option<Instant>,
    reply: StreamedReply,
    pending: VecDeque<LlmEvent>,
    ended: bool,
}

/// How long to wait for the usage chunk once the reply itself is complete.
const USAGE_GRACE: Duration = Duration::from_secs(5);

impl EventReader {
    /// The next event, or `None` after `Completed` or an error.
    async fn next(&mut self) -> Option<Result<LlmEvent, LlmFailure>> {
        if self.ended {
            return None;
        }
        let event = self.advance().await;
        self.ended = matches!(event, Err(_) | Ok(LlmEvent::Completed(_)));
        Some(event.map_err(|failure| sanitize(failure, self.key.as_deref())))
    }

    async fn advance(&mut self) -> Result<LlmEvent, LlmFailure> {
        let event = self.read().await;
        event.map_err(|failure| self.meta.stamp(failure))
    }

    async fn read(&mut self) -> Result<LlmEvent, LlmFailure> {
        loop {
            if let Some(event) = self.pending.pop_front() {
                return Ok(event);
            }
            if let Some(event) = self.decoder.next_event() {
                if event.data.trim() == "[DONE]" {
                    return self.reply.complete().map(LlmEvent::Completed);
                }
                self.apply(&event)?;
                continue;
            }

            // With a finish reason the reply is whole. Not every server sends
            // `[DONE]` or closes the connection after it, and some go on with
            // keep-alive comments, so this wait does not start over.
            let done = self.reply.has_finish_reason();
            let limit = if done {
                let since = self.finished_at.get_or_insert_with(Instant::now).elapsed();
                self.idle_timeout.min(USAGE_GRACE).saturating_sub(since)
            } else {
                self.idle_timeout
            };
            match tokio::time::timeout(limit, self.response.chunk()).await {
                Ok(Ok(Some(chunk))) => {
                    self.received = self.received.saturating_add(chunk.len());
                    if self.received > MAX_REPLY_BYTES || self.decoder.push(&chunk).is_err() {
                        return Err(reply_too_large());
                    }
                }
                Ok(Ok(None)) => match self.decoder.finish() {
                    Some(event) if event.data.trim() == "[DONE]" => {
                        return self.reply.complete().map(LlmEvent::Completed)
                    }
                    // Anything else unreadable is an event cut in half.
                    Some(event) if event.name == "error" || is_json(&event.data) => {
                        self.apply(&event)?
                    }
                    _ if done => return self.reply.complete().map(LlmEvent::Completed),
                    _ => {
                        return Err(LlmFailure::new(
                            LlmErrorKind::Connection,
                            "the stream ended before the reply was complete",
                        ))
                    }
                },
                _ if done => return self.reply.complete().map(LlmEvent::Completed),
                Ok(Err(error)) => return Err(transport_failure(error)),
                Err(_) => return Err(timed_out(limit, "stream data")),
            }
        }
    }

    fn apply(&mut self, event: &SseEvent) -> Result<(), LlmFailure> {
        if event.data.trim().is_empty() {
            return Ok(());
        }
        let is_error = event.name == "error";
        let chunk: Value = match serde_json::from_str(&event.data) {
            Ok(chunk) => chunk,
            Err(_) if is_error => event.data.as_str().into(),
            Err(e) => {
                return Err(LlmFailure::new(
                    LlmErrorKind::InvalidResponse,
                    format!("a stream event is not valid JSON: {e}"),
                ))
            }
        };
        if is_error {
            return Err(failure_from_error(
                find_error(&chunk).unwrap_or(&chunk),
                None,
            ));
        }
        self.pending.extend(self.reply.apply(&chunk)?);
        Ok(())
    }
}

fn is_json(text: &str) -> bool {
    serde_json::from_str::<serde::de::IgnoredAny>(text).is_ok()
}

#[async_trait]
impl LlmProvider for OpenAiProvider {
    async fn chat(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> error::Result<LlmResponse> {
        let call = self.prepare(messages, tools)?;
        let reply = with_retries(self.config.max_retries, self.config.timeout, |limit| {
            let (call, deadline) = (&call, Deadline::after(limit));
            self.negotiate(&call.body, deadline, move |body| async move {
                let parse = |bytes: &[u8]| read_reply(bytes, call.may_be_empty);
                call.endpoint.call(&body, deadline, parse).await
            })
        })
        .await;
        reply.map_err(|failure| call.endpoint.sanitize(failure).into())
    }

    /// The text of [`chat_events`](LlmProvider::chat_events), piece by piece.
    ///
    /// Tool calls are not text, so a reply that only calls tools gives an
    /// empty stream here. Use `chat_events` when tools are offered.
    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> error::Result<Box<dyn futures::Stream<Item = error::Result<String>> + Send + Unpin>> {
        Ok(text_of(self.chat_events(messages, tools).await?))
    }

    /// Returns once the first event has arrived. Failures before that point
    /// are retried and returned here; later ones end the stream with an error.
    async fn chat_events(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> error::Result<LlmEventStream> {
        let mut call = self.prepare(messages, tools)?;
        call.body["stream"] = true.into();
        call.body["stream_options"] = serde_json::json!({"include_usage": true});

        let call = &call;
        let events = with_retries(self.config.max_retries, self.config.timeout, |limit| {
            let deadline = Deadline::after(limit);
            self.negotiate(&call.body, deadline, move |body| async move {
                self.open_stream(call, &body, deadline).await
            })
        })
        .await;
        events.map_err(|failure| call.endpoint.sanitize(failure).into())
    }

    fn model(&self) -> &str {
        &self.config.model
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_server::{Reply, TestServer};
    use super::*;
    use serde_json::json;
    use LlmErrorKind::*;

    fn config(server: &TestServer) -> LlmConfig {
        LlmConfig::new("test-model")
            .api_key("sk-secret")
            .base_url(&server.base_url)
            .timeout(Duration::from_secs(5))
            .stream_idle_timeout(Duration::from_secs(5))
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
        let body = json!({"stream_options": {}});
        let result: Result<(), _> = provider
            .negotiate(&body, deadline, |_| async {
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
            let call = OpenAiProvider::new(config).prepare(&[], None).unwrap();
            assert_eq!(call.endpoint.authorization().unwrap(), "Bearer k");
            call.body["model"].clone()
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
            let call = OpenAiProvider::new(config).prepare(&[asked.clone()], None);
            let body = call.unwrap().body;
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
}
