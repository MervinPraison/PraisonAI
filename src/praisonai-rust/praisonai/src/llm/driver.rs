//! The part of a model call that is the same for every model API: attempts,
//! deadlines, retries, dropping what a server refuses, and reading a stream.
//!
//! What differs is a [`Wire`]. A provider is a [`Driver`] for its wire.

use std::collections::VecDeque;
use std::future::Future;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use futures::StreamExt;
use reqwest::header::CONTENT_TYPE;
use reqwest::Response;
use serde_json::{Map, Value};

use super::endpoint::{read_whole, timed_out, Deadline, Endpoint};
use super::failure::{failure_from_error, find_error, redact, sanitize, ResponseMeta};
use super::http::{reply_too_large, transport_failure, Service, MAX_REPLY_BYTES};
use super::reply::refused;
use super::retry::with_retries;
use super::{
    events_from_response, LlmConfig, LlmEvent, LlmEventStream, LlmRequest, LlmResponse, Role,
};
use crate::error::{self, Error, LlmErrorKind, LlmFailure};
use crate::sse::{SseDecoder, SseEvent};

/// One model API: how to ask, and how to read the answer.
///
/// Everything here is about JSON. Network, time and repetition are the
/// [`Driver`]'s.
pub(super) trait Wire: Send + Sync + 'static {
    /// Where it is and how to sign in.
    const SERVICE: &'static Service;

    /// What to change when a server refuses a parameter that the caller did not
    /// ask for.
    const FALLBACKS: &'static [Fallback] = &[];

    /// The same for what a server refuses in one conversation. It is not
    /// remembered: the next request is sent unchanged again.
    const REPAIRS: &'static [Fallback] = &[];

    /// Codes of failures of the model, not of the request, after which the same
    /// request is sent once more. Such a reply may cost money, so it is not
    /// done where retries are off.
    const SENT_ONCE_MORE: &'static [&'static str] = &[];

    /// Builds up a streamed reply.
    type Stream: StreamReader;

    /// The path below the base URL. May depend on the model and on streaming.
    fn path(config: &LlmConfig, stream: bool) -> Vec<String>;

    /// The query of a streamed call, if the API needs one.
    const STREAM_QUERY: Option<(&'static str, &'static str)> = None;

    /// The request, or why it cannot work. `endpoint` tells who gets it.
    fn body(
        config: &LlmConfig,
        request: LlmRequest<'_>,
        endpoint: &Endpoint,
        stream: bool,
    ) -> Result<Value, LlmFailure>;

    /// Optional direct-to-JSON fast path used when no fallback/repair changes
    /// are active, avoiding an intermediate `serde_json::Value` DOM round-trip.
    fn body_bytes(
        _config: &LlmConfig,
        _request: LlmRequest<'_>,
        _endpoint: &Endpoint,
        _stream: bool,
    ) -> Option<Result<Vec<u8>, LlmFailure>> {
        None
    }

    /// Read a complete reply. `may_be_empty`: the model is answering tool
    /// results and may have nothing to add.
    fn read(body: &[u8], may_be_empty: bool) -> Result<LlmResponse, LlmFailure>;

    /// Whether the API holds the answer to the schema of `request`.
    fn supports_output_schema(_config: &LlmConfig, _request: &LlmRequest<'_>) -> bool {
        true
    }
}

/// `LlmProvider` for a struct around a [`Driver`]. The documentation in front of
/// `supports_output_schema`, if any, says when the API takes a schema.
macro_rules! impl_provider {
    ($provider:ident { $(#[$when:meta])* supports_output_schema }) => {
        #[async_trait::async_trait]
        impl $crate::llm::LlmProvider for $provider {
            async fn chat(
                &self,
                messages: &[$crate::llm::Message],
                tools: Option<&[$crate::tools::ToolDefinition]>,
            ) -> $crate::error::Result<$crate::llm::LlmResponse> {
                let request = $crate::llm::LlmRequest::new(messages, tools);
                self.respond(request).await
            }

            /// The text of [`chat_events`](crate::LlmProvider::chat_events), piece by piece.
            ///
            /// Tool calls are not text, so a reply that only calls tools gives an
            /// empty stream here. Use `chat_events` when tools are offered.
            async fn chat_stream(
                &self,
                messages: &[$crate::llm::Message],
                tools: Option<&[$crate::tools::ToolDefinition]>,
            ) -> $crate::error::Result<
                Box<dyn futures::Stream<Item = $crate::error::Result<String>> + Send + Unpin>,
            > {
                let events = self.chat_events(messages, tools).await?;
                Ok($crate::llm::text_of(events))
            }

            /// Returns once the first event has arrived. Failures before that point
            /// are retried and returned here; later ones end the stream with an error.
            async fn chat_events(
                &self,
                messages: &[$crate::llm::Message],
                tools: Option<&[$crate::tools::ToolDefinition]>,
            ) -> $crate::error::Result<$crate::llm::LlmEventStream> {
                let request = $crate::llm::LlmRequest::new(messages, tools);
                self.respond_events(request).await
            }

            async fn respond(
                &self,
                request: $crate::llm::LlmRequest<'_>,
            ) -> $crate::error::Result<$crate::llm::LlmResponse> {
                self.0.respond(request).await
            }

            /// Returns once the first event has arrived. Failures before that point
            /// are retried and returned here; later ones end the stream with an error.
            async fn respond_events(
                &self,
                request: $crate::llm::LlmRequest<'_>,
            ) -> $crate::error::Result<$crate::llm::LlmEventStream> {
                self.0.respond_events(request).await
            }

            $(#[$when])*
            fn supports_output_schema(&self, request: &$crate::llm::LlmRequest<'_>) -> bool {
                self.0.supports_output_schema(request)
            }

            fn model(&self) -> &str {
                &self.0.config.model
            }
        }
    };
}
pub(super) use impl_provider;

/// Builds up a reply from stream events.
pub(super) trait StreamReader: Send + 'static {
    /// Names of events that say nothing new and are not even parsed.
    const IGNORED: &'static [&'static str] = &[];

    /// `may_be_empty`: see [`Wire::read`].
    fn new(may_be_empty: bool) -> Self;

    /// Add the data of one event and report what is new in it. Events that say
    /// nothing, such as a ping, give no events. Named `error` events do not get
    /// here.
    fn apply(&mut self, data: &Value) -> Result<Vec<LlmEvent>, LlmFailure>;

    /// Whether the model said it is done, so that only usage can still follow.
    /// A connection that ends before that was cut.
    fn is_done(&self) -> bool;

    /// Whether nothing at all follows, as after `[DONE]`, so that there is no
    /// need to wait for the connection to close.
    fn is_over(&self) -> bool {
        false
    }

    /// The whole reply, once the stream has ended properly.
    fn complete(&mut self) -> Result<LlmResponse, LlmFailure>;
}

/// A parameter that some servers or models refuse although the caller did not
/// ask for it, and what to send instead. Names cannot tell which ones do: an
/// Azure deployment may have any name, and new models drop old parameters.
pub(super) struct Fallback {
    /// Any of these in the message of an `InvalidRequest` failure means this.
    pub signs: &'static [&'static str],
    /// Changes the request. Returns false if there was nothing to change.
    pub change: fn(&LlmConfig, &mut Map<String, Value>) -> bool,
}

/// Calls the model API `W`.
pub(super) struct Driver<W> {
    pub config: LlmConfig,
    /// Which of [`Wire::FALLBACKS`] the server has turned out to need.
    needed: Vec<AtomicBool>,
    wire: PhantomData<W>,
}

/// Everything about a call that is the same for each attempt.
///
/// It can build the request again instead of keeping it: as a [`Value`] that takes
/// a multiple of its text, for as long as the model thinks.
pub(super) struct Call<'a, W> {
    pub endpoint: Endpoint,
    config: &'a LlmConfig,
    request: LlmRequest<'a>,
    stream: bool,
    /// Whether the model is answering tool results and may have nothing to add.
    may_be_empty: bool,
    wire: PhantomData<W>,
}

impl<W: Wire> Call<'_, W> {
    fn check_images(&self) -> Result<(), LlmFailure> {
        let mut messages = self.request.messages.iter();
        if messages.any(|m| m.role != Role::User && !m.images.is_empty()) {
            return Err(refused("only a user message can have images"));
        }
        Ok(())
    }

    pub fn body(&self) -> Result<Value, LlmFailure> {
        self.check_images()?;
        W::body(self.config, self.request, &self.endpoint, self.stream)
    }

    pub fn body_bytes(&self) -> Option<Result<Vec<u8>, LlmFailure>> {
        if let Err(err) = self.check_images() {
            return Some(Err(err));
        }
        W::body_bytes(self.config, self.request, &self.endpoint, self.stream)
    }
}

impl<W: Wire> Driver<W> {
    /// The HTTP client is picked per request, from the runtime that runs it, so
    /// a provider built in sync code works under any runtime.
    pub fn new(config: LlmConfig) -> Self {
        Self {
            config,
            needed: W::FALLBACKS
                .iter()
                .map(|_| AtomicBool::new(false))
                .collect(),
            wire: PhantomData,
        }
    }

    /// One call for a whole reply, with retries.
    pub async fn respond(&self, request: LlmRequest<'_>) -> error::Result<LlmResponse> {
        let call = self.prepare(request, false)?;
        let reply = with_retries(self.config.max_retries, self.config.timeout, |limit| {
            let (call, deadline) = (&call, Deadline::after(limit));
            self.negotiate_with_bytes(
                || call.body_bytes(),
                || call.body(),
                deadline,
                move |body| async move {
                    let parse = |bytes: &[u8]| W::read(bytes, call.may_be_empty);
                    call.endpoint.call(body, deadline, parse).await
                },
            )
        })
        .await;
        reply.map_err(|failure| call.endpoint.sanitize(failure).into())
    }

    /// Returns once the first event has arrived. Failures before that point
    /// are retried and returned here; later ones end the stream with an error.
    pub async fn respond_events(&self, request: LlmRequest<'_>) -> error::Result<LlmEventStream> {
        let call = &self.prepare(request, true)?;
        let events = with_retries(self.config.max_retries, self.config.timeout, |limit| {
            let deadline = Deadline::after(limit);
            self.negotiate_with_bytes(
                || call.body_bytes(),
                || call.body(),
                deadline,
                move |body| async move { self.open_stream(call, body, deadline).await },
            )
        })
        .await;
        events.map_err(|failure| call.endpoint.sanitize(failure).into())
    }

    /// See [`Wire::supports_output_schema`].
    pub fn supports_output_schema(&self, request: &LlmRequest<'_>) -> bool {
        W::supports_output_schema(&self.config, request)
    }

    /// Check the settings. Fails before any network use.
    pub fn prepare<'a>(
        &'a self,
        request: LlmRequest<'a>,
        stream: bool,
    ) -> Result<Call<'a, W>, LlmFailure> {
        let path = W::path(&self.config, stream);
        let mut endpoint = Endpoint::of(
            W::SERVICE,
            self.config.base_url.as_deref(),
            &path.iter().map(String::as_str).collect::<Vec<_>>(),
            self.config.api_key.as_deref(),
            self.config.connect_timeout,
            self.config.http2,
        )?;
        if let (true, Some((name, value))) = (stream, W::STREAM_QUERY) {
            endpoint.add_query(name, value);
        }
        Ok(Call {
            endpoint,
            config: &self.config,
            request,
            stream,
            may_be_empty: (request.messages.last()).is_some_and(|m| m.role == Role::Tool),
            wire: PhantomData,
        })
    }

    /// Send the body that `build` makes, as JSON text, with `send`, and again with
    /// each of [`Wire::FALLBACKS`] that the answer calls for. What was learned is
    /// used from the start next time. All of it shares the `deadline`; once that is
    /// over, the answer stands.
    #[cfg(test)]
    pub async fn negotiate<T, Fut>(
        &self,
        build: impl Fn() -> Result<Value, LlmFailure>,
        deadline: Deadline,
        send: impl Fn(Vec<u8>) -> Fut,
    ) -> Result<T, LlmFailure>
    where
        Fut: Future<Output = Result<T, LlmFailure>>,
    {
        self.negotiate_with_bytes(|| None, build, deadline, send)
            .await
    }

    async fn negotiate_with_bytes<T, Fut>(
        &self,
        fast_bytes: impl Fn() -> Option<Result<Vec<u8>, LlmFailure>>,
        build: impl Fn() -> Result<Value, LlmFailure>,
        deadline: Deadline,
        send: impl Fn(Vec<u8>) -> Fut,
    ) -> Result<T, LlmFailure>
    where
        Fut: Future<Output = Result<T, LlmFailure>>,
    {
        let change = |fallback: &Fallback, body: &mut Value| {
            let body = body.as_object_mut();
            body.is_some_and(|body| (fallback.change)(&self.config, body))
        };
        let known = W::FALLBACKS.iter().zip(&self.needed);
        let mut changes: Vec<&Fallback> = known
            .filter(|(_, needed)| needed.load(Ordering::Relaxed))
            .map(|(fallback, _)| fallback)
            .collect();
        let build = |changes: &[&Fallback]| {
            let mut body = build()?;
            for fallback in changes {
                change(fallback, &mut body);
            }
            Ok(body)
        };
        let mut may_send_again = self.config.max_retries > 0;
        // Ends, because each change can be made only once.
        loop {
            // Nothing but the text is kept while the model works.
            let text = if changes.is_empty() {
                match fast_bytes() {
                    Some(result) => result?,
                    None => serde_json::to_vec(&build(&changes)?).map_err(|error| {
                        let problem = format!("the request cannot be written as JSON: {error}");
                        LlmFailure::new(LlmErrorKind::InvalidRequest, problem)
                    })?,
                }
            } else {
                serde_json::to_vec(&build(&changes)?).map_err(|error| {
                    let problem = format!("the request cannot be written as JSON: {error}");
                    LlmFailure::new(LlmErrorKind::InvalidRequest, problem)
                })?
            };
            let failure = match send(text).await {
                Err(LlmFailure {
                    code: Some(code),
                    no_retry: false,
                    ..
                }) if may_send_again
                    && W::SENT_ONCE_MORE.contains(&code.as_str())
                    && !deadline.left().is_zero() =>
                {
                    may_send_again = false;
                    continue;
                }
                Err(failure) if failure.kind == LlmErrorKind::InvalidRequest => failure,
                result => return result,
            };
            let sign = |fallback: &Fallback| {
                let message = &failure.message;
                fallback.signs.iter().find(|sign| message.contains(**sign))
            };
            let mut body = build(&changes)?;
            let before = changes.len();
            for repair in W::REPAIRS {
                let Some(sign) = sign(repair) else { continue };
                if change(repair, &mut body) {
                    // Not the whole message, which can quote the conversation.
                    tracing::warn!("the request was refused ({sign}) and is sent again, changed");
                    changes.push(repair);
                }
            }
            // Repairs come first and alone: their signs are more precise, and
            // what is changed below is changed for good.
            if changes.len() == before {
                for (fallback, needed) in W::FALLBACKS.iter().zip(&self.needed) {
                    if sign(fallback).is_some() && change(fallback, &mut body) {
                        needed.store(true, Ordering::Relaxed);
                        changes.push(fallback);
                    }
                }
            }
            if changes.len() == before || deadline.left().is_zero() {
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
        call: &Call<'_, W>,
        body: Vec<u8>,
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
            let parse = |bytes: &[u8]| W::read(bytes, call.may_be_empty);
            let reply = deadline.enforce("complete reply", read_whole(response, parse));
            let reply = reply.await.map_err(|f| redact(f, call.endpoint.key()))?;
            return Ok(events_from_response(reply));
        }

        let mut events = EventReader::<W::Stream> {
            meta: ResponseMeta::new(&response),
            response,
            idle_timeout: self.config.stream_idle_timeout,
            key: call.endpoint.key().map(str::to_string),
            // The size of the whole stream is limited too, see `read`.
            decoder: SseDecoder::new(MAX_REPLY_BYTES),
            received: 0,
            finished_at: None,
            reply: W::Stream::new(call.may_be_empty),
            pending: VecDeque::new(),
        };
        let first = events.advance().await;
        let first = first.map_err(|failure| redact(failure, call.endpoint.key()))?;
        let rest = futures::stream::unfold(events.after(&first), |events| async move {
            let mut events = events?;
            match events.next().await {
                Ok(event) => {
                    let events = events.after(&event);
                    Some((Ok(event), events))
                }
                Err(failure) => Some((Err(Error::from(failure)), None)),
            }
        });
        Ok(Box::pin(
            futures::stream::once(futures::future::ready(Ok(first))).chain(rest),
        ))
    }
}

/// Reads a response body as model events.
struct EventReader<S> {
    meta: ResponseMeta,
    response: Response,
    idle_timeout: Duration,
    key: Option<String>,
    decoder: SseDecoder,
    /// Bytes so far.
    received: usize,
    /// When the finish reason was seen.
    finished_at: Option<Instant>,
    reply: S,
    pending: VecDeque<LlmEvent>,
}

/// Read what follows a complete reply, usually no more than the end of the body.
/// Over HTTP/1.1 only a body that was read to its end leaves the connection open
/// for the next call. Nobody waits for this, and it is not worth much time.
async fn read_to_end(mut response: Response) {
    let rest = async { while let Ok(Some(_)) = response.chunk().await {} };
    let _ = tokio::time::timeout(Duration::from_secs(1), rest).await;
}

/// How long to wait for the usage chunk once the reply itself is complete.
const USAGE_GRACE: Duration = Duration::from_secs(5);

impl<S: StreamReader> EventReader<S> {
    /// The next event. An error is the end, and so is `Completed`, see
    /// [`after`](Self::after).
    async fn next(&mut self) -> Result<LlmEvent, LlmFailure> {
        let event = self.advance().await;
        event.map_err(|failure| sanitize(failure, self.key.as_deref()))
    }

    /// What there is to read after `event`: nothing once the reply is complete.
    fn after(self, event: &LlmEvent) -> Option<Self> {
        if !matches!(event, LlmEvent::Completed(_)) {
            return Some(self);
        }
        // Whoever reads a stream outside of Tokio cannot use the connection again.
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(read_to_end(self.response));
        }
        None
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
            if self.reply.is_over() {
                return self.reply.complete().map(LlmEvent::Completed);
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
            let done = self.reply.is_done();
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
        if event.data.trim().is_empty() || S::IGNORED.contains(&event.name.as_str()) {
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

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;
    use crate::llm::test_server::{Reply, TestServer};
    use crate::llm::{
        AnthropicProvider, GeminiProvider, ImageInput, LlmProvider, Message, OpenAiProvider,
        OpenAiResponsesProvider, OutputSchema,
    };
    use crate::tools::ToolDefinition;

    /// Whether this is a request with all of its body.
    fn is_whole(request: &[u8]) -> bool {
        let request = String::from_utf8_lossy(request).to_lowercase();
        request.split_once("\r\n\r\n").is_some_and(|(head, body)| {
            let length = head.split("content-length: ").nth(1).unwrap();
            body.len() == length.lines().next().unwrap().parse::<usize>().unwrap()
        })
    }

    #[tokio::test]
    async fn a_connection_is_used_again_after_a_streamed_reply() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
        tokio::spawn(async move {
            // One connection only. The end of each body comes after `[DONE]`.
            let (mut connection, _) = listener.accept().await.unwrap();
            let mut received = vec![0; 64 * 1024];
            loop {
                let mut length = 0;
                while !is_whole(&received[..length]) {
                    match connection.read(&mut received[length..]).await.unwrap() {
                        0 => return,
                        more => length += more,
                    }
                }
                let events = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\
                              \"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                     Transfer-Encoding: chunked\r\n\r\n{:x}\r\n{events}\r\n",
                    events.len()
                );
                connection.write_all(reply.as_bytes()).await.unwrap();
                tokio::time::sleep(Duration::from_millis(20)).await;
                connection.write_all(b"0\r\n\r\n").await.unwrap();
            }
        });

        let config = LlmConfig::new("m").base_url(base_url).max_retries(0);
        let provider = OpenAiProvider::new(config.timeout(Duration::from_secs(5)));
        let messages = [Message::user("Hi")];
        for _ in 0..3 {
            let events = provider.chat_events(&messages, None);
            let events: Vec<_> = events.await.unwrap().collect().await;
            assert!(matches!(events.last(), Some(Ok(LlmEvent::Completed(_)))));
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Each provider, set up for a server of its own.
    async fn providers() -> Vec<(TestServer, Box<dyn LlmProvider>)> {
        let mut all: Vec<(TestServer, Box<dyn LlmProvider>)> = Vec::new();
        for index in 0..4 {
            // Only the requests matter here, so the replies need not be right.
            let replies = [(); 2].map(|()| Reply::json(serde_json::json!({})));
            let server = TestServer::start(replies).await;
            let config = LlmConfig::new("m").api_key("k").base_url(&server.base_url);
            let config = config.max_retries(0);
            let provider: Box<dyn LlmProvider> = match index {
                0 => Box::new(OpenAiProvider::new(config)),
                1 => Box::new(OpenAiResponsesProvider::new(config)),
                2 => Box::new(AnthropicProvider::new(config)),
                _ => Box::new(GeminiProvider::new(config)),
            };
            all.push((server, provider));
        }
        all
    }

    #[tokio::test]
    async fn each_api_gets_images_in_its_own_form() {
        use serde_json::json;
        let data = ImageInput::bytes(b"\x89PNG\r\n\x1a\n").unwrap();
        let web = "https://example.com/a.png";
        let messages = [Message::user("What is this?").with_images([data])];
        let on_the_web = [Message::user("").with_images([ImageInput::url(web).unwrap()])];
        let uri = "data:image/png;base64,iVBORw0KGgo=";
        let expected = [
            (
                "/messages/0/content",
                json!([{"type": "text", "text": "What is this?"},
                       {"type": "image_url", "image_url": {"url": uri}}]),
                json!([{"type": "image_url", "image_url": {"url": web}}]),
            ),
            (
                "/input/0/content",
                json!([{"type": "input_text", "text": "What is this?"},
                       {"type": "input_image", "image_url": uri}]),
                json!([{"type": "input_image", "image_url": web}]),
            ),
            (
                "/messages/0/content",
                json!([{"type": "image", "source": {
                            "type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
                       {"type": "text", "text": "What is this?"}]),
                json!([{"type": "image", "source": {"type": "url", "url": web}}]),
            ),
            (
                "/contents/0/parts",
                json!([{"text": "What is this?"},
                       {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}]),
                Value::Null,
            ),
        ];
        for ((server, provider), (path, with_data, with_url)) in
            providers().await.into_iter().zip(expected)
        {
            let _ = provider.chat(&messages, None).await;
            let refused = provider.chat(&on_the_web, None).await.unwrap_err();
            let requests = server.requests();
            assert_eq!(requests[0].body.pointer(path), Some(&with_data), "{path}");
            match requests.get(1) {
                Some(request) => assert_eq!(request.body.pointer(path), Some(&with_url)),
                None => {
                    assert_eq!(with_url, Value::Null, "{refused}");
                    assert!(
                        refused.to_string().contains("ImageInput::load"),
                        "{refused}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn images_of_others_than_the_user_are_refused() {
        let image = ImageInput::url("https://example.com/a.png").unwrap();
        let messages = [
            Message::user("Hi"),
            Message::assistant("Look").with_images([image]),
            Message::user("And?"),
        ];
        for (server, provider) in providers().await {
            let error = provider.chat(&messages, None).await.unwrap_err();
            assert!(error.to_string().contains("only a user message"), "{error}");
            assert!(server.requests().is_empty());
        }
    }

    #[test]
    fn each_api_says_which_output_schemas_it_enforces() {
        let known = OutputSchema::new(
            "known",
            serde_json::json!({"type": "object", "properties": {"a": {"type": "integer"}}}),
        );
        let circular = OutputSchema::new("circular", serde_json::json!({"$ref": "#"}));
        let unknown = OutputSchema::new("unknown", serde_json::json!({"not": {}}));
        let tools = [ToolDefinition {
            name: "t".into(),
            description: "d".into(),
            parameters: serde_json::json!({"type": "object"}),
        }];
        let offers = |provider: &dyn LlmProvider| {
            let plain = LlmRequest::new(&[], None);
            let beside_tools = LlmRequest::new(&[], Some(&tools));
            let requests = [
                plain,
                beside_tools,
                plain.with_output(&known),
                beside_tools.with_output(&known),
                LlmRequest::new(&[], Some(&[])).with_output(&known),
                plain.with_output(&circular),
                plain.with_output(&unknown),
            ];
            requests.map(|request| provider.supports_output_schema(&request))
        };
        let model = LlmConfig::new;
        assert_eq!(offers(&OpenAiProvider::new(model("m"))), [true; 7]);
        assert_eq!(offers(&OpenAiResponsesProvider::new(model("m"))), [true; 7]);
        assert_eq!(
            offers(&AnthropicProvider::new(model("claude-opus-5-6"))),
            [true, true, true, true, true, false, false]
        );
        assert_eq!(
            offers(&GeminiProvider::new(model("gemini-3-pro"))),
            [true, true, true, true, true, true, false]
        );
        // Before Gemini 3 not beside tools, also under a name with a prefix.
        for old in ["gemini-2.5-pro", "gemini/gemini-2.5-pro"] {
            assert_eq!(
                offers(&GeminiProvider::new(model(old))),
                [true, false, true, false, true, true, false]
            );
        }
    }
}
