//! Client transport over Streamable HTTP: every message is a POST, answered
//! with JSON or with an event stream.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, PoisonError, RwLock};
use std::time::Duration;

use async_trait::async_trait;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, ACCEPT, CONTENT_TYPE};
use reqwest::{redirect, Client, Response, StatusCode, Url};
use serde_json::Value;

use super::config::MCPConfig;
use super::headers::{self, ParamHeaders};
use super::jsonrpc::{self, Incoming, MAX_MESSAGE_BYTES, META_VERSION};
use super::session::{CallError, CallResult, Connection};
use crate::error::{Error, Result};
use crate::llm::warn_if_unencrypted;
use crate::sse::{EventTooLarge, SseDecoder, SseEvent};

const SESSION_ID: &str = "mcp-session-id";
const PROTOCOL_VERSION: &str = "mcp-protocol-version";
const LAST_EVENT_ID: &str = "last-event-id";
const EVENT_STREAM: &str = "text/event-stream";
/// For messages whose outcome nobody waits for.
const FAREWELL_TIMEOUT: Duration = Duration::from_secs(2);
/// Longest wait for a connection to open, unless the request timeout is shorter.
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Reconnect delay when the server names none, and the shortest one honoured.
const DEFAULT_RETRY: Duration = Duration::from_secs(1);
const MIN_RETRY: Duration = Duration::from_millis(50);
/// Cap for backoff added when consecutive SSE resumes do not advance `last_id`.
const MAX_RETRY_BACKOFF: Duration = Duration::from_secs(5);
/// Stop resuming after this many consecutive streams without advancing `last_id`.
const MAX_STALE_RESUMES: usize = 3;
/// Stop resuming after this many total reconnects for a single request.
const MAX_RESUMES: usize = 8;
/// At most this many clients are cached for one Tokio runtime.
const MAX_CACHED_CLIENTS: usize = 32;

/// The runtime (`None`: outside of one) and the client's connect timeout.
type ClientKey = (Option<tokio::runtime::Id>, Duration);

static CLIENTS: LazyLock<Mutex<HashMap<ClientKey, Client>>> = LazyLock::new(Mutex::default);

/// Drops the clients of a runtime when that ends.
struct ForgetClients(tokio::runtime::Id);

impl Drop for ForgetClients {
    fn drop(&mut self) {
        let mut clients = CLIENTS.lock().unwrap_or_else(PoisonError::into_inner);
        clients.retain(|key, _| key.0 != Some(self.0));
    }
}

/// Shared MCP HTTP client for the current Tokio runtime and connect timeout.
fn http_client(connect_timeout: Duration) -> Result<Client> {
    let handle = tokio::runtime::Handle::try_current().ok();
    let runtime = handle.as_ref().map(tokio::runtime::Handle::id);
    let key = (runtime, connect_timeout);
    if let Some(client) = CLIENTS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&key)
    {
        return Ok(client.clone());
    }
    // Build outside the lock: loading root certificates can take a while.
    let built = Client::builder()
        .connect_timeout(connect_timeout)
        .pool_idle_timeout(Duration::from_secs(4))
        // A redirect could leave the allowed hosts and carry the auth
        // headers with it.
        .redirect(redirect::Policy::none())
        .build()
        .map_err(http_error)?;
    let mut clients = CLIENTS.lock().unwrap_or_else(PoisonError::into_inner);
    let first = clients.keys().all(|known| known.0 != runtime);
    let cached = clients.keys().filter(|known| known.0 == runtime).count();
    if !clients.contains_key(&key) && cached >= MAX_CACHED_CLIENTS {
        clients.retain(|known, _| known.0 != runtime);
    }
    let client = clients.entry(key).or_insert(built).clone();
    // Unlock first: a runtime that is ending drops a new task at once.
    drop(clients);
    if let (true, Some(handle)) = (first, handle) {
        let forget = ForgetClients(handle.id());
        handle.spawn(async move {
            let _forget = forget;
            std::future::pending::<()>().await
        });
    }
    Ok(client)
}

#[derive(Default)]
struct State {
    session_id: Option<HeaderValue>,
    protocol_version: Option<HeaderValue>,
    closed: Option<String>,
    /// Tool parameters that a stateless request repeats as headers
    param_headers: ParamHeaders,
}

#[derive(Clone)]
pub(super) struct HttpConnection {
    client: Client,
    url: Url,
    headers: HeaderMap,
    state: Arc<RwLock<State>>,
}

/// Without the URL, whose query can hold a key.
fn http_error(error: reqwest::Error) -> Error {
    Error::Http(error.without_url())
}

impl HttpConnection {
    pub fn new(config: &MCPConfig) -> Result<Self> {
        let url = config.transport.url.as_deref().unwrap_or_default();
        let url = Url::parse(url)
            .map_err(|e| Error::config(format!("HTTP transport needs a valid URL: {e}")))?;
        let host = match (url.scheme(), url.host_str()) {
            ("http" | "https", Some(host)) => host,
            _ => return Err(Error::config("HTTP transport needs an http or https URL")),
        };
        config.security.check_host(host)?;

        let mut headers = HeaderMap::new();
        for (name, value) in &config.transport.headers {
            let invalid = || Error::config(format!("invalid HTTP header {name:?}"));
            let mut value = HeaderValue::from_str(value).map_err(|_| invalid())?;
            value.set_sensitive(true);
            headers.insert(
                HeaderName::from_bytes(name.as_bytes()).map_err(|_| invalid())?,
                value,
            );
        }
        // Any configured header may be a credential, whatever its name.
        if !headers.is_empty() || !url.username().is_empty() || url.password().is_some() {
            warn_if_unencrypted(&url);
        }
        let connect_timeout = config
            .transport
            .request_timeout()?
            .min(DEFAULT_CONNECT_TIMEOUT);
        let client = http_client(connect_timeout)?;
        Ok(Self {
            client,
            url,
            headers,
            state: Arc::default(),
        })
    }

    fn update(&self, change: impl FnOnce(&mut State)) {
        change(&mut self.state.write().unwrap_or_else(PoisonError::into_inner));
    }

    /// The configured headers, then ours, which win.
    fn headers(&self) -> HeaderMap {
        let mut headers = self.headers.clone();
        let state = self.state.read().unwrap_or_else(PoisonError::into_inner);
        for (name, value) in [
            (SESSION_ID, &state.session_id),
            (PROTOCOL_VERSION, &state.protocol_version),
        ] {
            headers.remove(name);
            if let Some(value) = value {
                headers.insert(name, value.clone());
            }
        }
        headers
    }

    /// The configured headers, then those of a stateless request. `None` when the
    /// message is not one.
    fn stateless_headers(&self, message: &Value) -> Option<HeaderMap> {
        let state = self.state.read().unwrap_or_else(PoisonError::into_inner);
        let ours = headers::for_message(message, &state.param_headers)?;
        let mut headers = self.headers.clone();
        headers.remove(SESSION_ID);
        headers.extend(ours);
        Some(headers)
    }

    async fn post(&self, message: &Value) -> CallResult<Response> {
        let mut headers = self
            .stateless_headers(message)
            .unwrap_or_else(|| self.headers());
        headers.insert(
            ACCEPT,
            HeaderValue::from_static("application/json, text/event-stream"),
        );
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let had_session = headers.contains_key(SESSION_ID);
        let response = self
            .client
            .post(self.url.clone())
            .headers(headers)
            .body(message.to_string())
            .send()
            .await
            .map_err(http_error)?;
        if had_session && response.status() == StatusCode::NOT_FOUND {
            return Err(CallError::not_processed(self.session_ended()));
        }
        Ok(response)
    }

    /// Record what a 404 to a request with a session id means.
    fn session_ended(&self) -> &'static str {
        let reason = "the server ended the session";
        self.update(|state| state.closed = Some(reason.to_string()));
        reason
    }

    async fn read_body(mut response: Response) -> Result<Vec<u8>> {
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(http_error)? {
            if body.len() + chunk.len() > MAX_MESSAGE_BYTES {
                return Err(Error::tool(format!(
                    "answer larger than {MAX_MESSAGE_BYTES} bytes"
                )));
            }
            body.extend_from_slice(&chunk);
        }
        Ok(body)
    }

    /// The error for a non-2xx answer, with the server's JSON-RPC message if
    /// there is one. Other bodies are left out.
    async fn status_error(response: Response, method: &str) -> CallError {
        let status = response.status();
        let body = Self::read_body(response).await.unwrap_or_default();
        let reported =
            Incoming::parse(&body)
                .into_iter()
                .flatten()
                .find_map(|message| match message {
                    Incoming::Response { outcome, .. } => outcome.err(),
                    _ => None,
                });
        if let Some(error) = reported {
            let mut failure = CallError::reported(error, method);
            failure.error = failure.error.with_context(format!("HTTP {status}"));
            return failure;
        }
        let hint = match status.as_u16() {
            401 | 403 => "; check the authorization header",
            300..=399 => "; redirects are not followed, configure the final URL",
            _ => "",
        };
        Error::tool(format!("{method} failed: HTTP {status}{hint}")).into()
    }

    /// Handle one payload and return the answer to request `id` if it is there.
    async fn receive(&self, id: u64, method: &str, payload: &[u8]) -> Option<CallResult<Value>> {
        for message in Incoming::parse(payload).unwrap_or_default() {
            match message {
                Incoming::Response { id: got, outcome } if got.as_u64() == Some(id) => {
                    return Some(outcome.map_err(|e| CallError::reported(e, method)));
                }
                Incoming::Request { id, method, .. } => {
                    let answer = jsonrpc::answer_server_request(id, &method);
                    if let Err(e) = self.notify(answer).await {
                        tracing::warn!("could not answer {method}: {e}");
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Process one decoded SSE event and return the answer to `id` if present.
    async fn handle_event(
        &self,
        id: u64,
        method: &str,
        event: &SseEvent,
    ) -> Option<CallResult<Value>> {
        if !matches!(event.name.as_str(), "" | "message") {
            return None;
        }
        self.receive(id, method, event.data.as_bytes()).await
    }

    /// Read event streams until the answer arrives. A server may cut a stream
    /// and let the client continue from the last event id, but not in the stateless
    /// revision.
    async fn read_events(
        &self,
        id: u64,
        method: &str,
        mut response: Response,
        may_resume: bool,
    ) -> CallResult<Value> {
        let mut last_id = String::new();
        let mut resumes: usize = 0;
        let mut stale_resumes: usize = 0;
        loop {
            let mut decoder = SseDecoder::new(MAX_MESSAGE_BYTES);
            let mut stream_err: Option<reqwest::Error> = None;
            loop {
                match response.chunk().await {
                    Ok(Some(chunk)) => {
                        decoder.push(&chunk).map_err(|EventTooLarge(limit)| {
                            Error::tool(format!("event larger than {limit} bytes"))
                        })?;
                        while let Some(event) = decoder.next_event() {
                            if let Some(answer) = self.handle_event(id, method, &event).await {
                                return answer;
                            }
                        }
                    }
                    Ok(None) => {
                        if let Some(event) = decoder.finish() {
                            if let Some(answer) = self.handle_event(id, method, &event).await {
                                return answer;
                            }
                        }
                        break;
                    }
                    Err(err) => {
                        stream_err = Some(err);
                        break;
                    }
                }
            }
            // A stream without ids keeps the place of the one before it. An
            // empty id takes that place back.
            let prev_id = last_id.clone();
            if let Some(id) = decoder.last_id() {
                last_id = id.to_string();
            }
            let resume = HeaderValue::from_str(&last_id).ok();
            let Some(resume) = resume.filter(|id| may_resume && !id.is_empty()) else {
                if let Some(err) = stream_err {
                    return Err(http_error(err).into());
                }
                return Err(
                    Error::tool(format!("{method}: the stream ended before the answer")).into(),
                );
            };
            if last_id != prev_id {
                stale_resumes = 0;
            } else {
                stale_resumes += 1;
                if stale_resumes >= MAX_STALE_RESUMES {
                    let context = format!(
                        "{method}: the stream ended before the answer \
                         (resume did not advance after {stale_resumes} attempts)"
                    );
                    return Err(match stream_err {
                        Some(err) => http_error(err).with_context(context).into(),
                        None => Error::tool(context).into(),
                    });
                }
            }
            if resumes >= MAX_RESUMES {
                let context = format!(
                    "{method}: the stream ended before the answer \
                     (exceeded {MAX_RESUMES} resume attempts)"
                );
                return Err(match stream_err {
                    Some(err) => http_error(err).with_context(context).into(),
                    None => Error::tool(context).into(),
                });
            }
            resumes += 1;
            let base_delay = decoder.retry().unwrap_or(DEFAULT_RETRY).max(MIN_RETRY);
            let delay = if stale_resumes > 0 {
                let factor = 1u32 << stale_resumes.min(4);
                base_delay
                    .saturating_mul(factor)
                    .min(MAX_RETRY_BACKOFF.max(base_delay))
            } else {
                base_delay
            };
            tokio::time::sleep(delay).await;
            let mut headers = self.headers();
            headers.insert(ACCEPT, HeaderValue::from_static(EVENT_STREAM));
            headers.insert(LAST_EVENT_ID, resume);
            let had_session = headers.contains_key(SESSION_ID);
            response = self
                .client
                .get(self.url.clone())
                .headers(headers)
                .send()
                .await
                .map_err(http_error)?;
            if had_session && response.status() == StatusCode::NOT_FOUND {
                // Not `not_processed`: the POST may have started the tool.
                let reason = self.session_ended();
                return Err(Error::tool(format!("{method}: {reason} before the answer")).into());
            }
            if !response.status().is_success() || !is_type(&response, EVENT_STREAM) {
                return Err(Error::tool(format!(
                    "{method}: the stream ended before the answer and could not be resumed (HTTP {})",
                    response.status()
                ))
                .into());
            }
        }
    }
}

fn is_stateless(message: &Value) -> bool {
    message["params"]["_meta"].get(META_VERSION).is_some()
}

fn is_type(response: &Response, expected: &str) -> bool {
    response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|value| value.trim().eq_ignore_ascii_case(expected))
}

#[async_trait]
impl Connection for HttpConnection {
    async fn request(&self, id: u64, method: &str, message: Value) -> CallResult<Value> {
        let response = self.post(&message).await?;
        if !response.status().is_success() {
            return Err(Self::status_error(response, method).await);
        }
        if method == "initialize" {
            let mut session_id = response.headers().get(SESSION_ID).cloned();
            if let Some(session_id) = &mut session_id {
                session_id.set_sensitive(true);
            }
            self.update(|state| state.session_id = session_id);
        }
        if is_type(&response, EVENT_STREAM) {
            let may_resume = !is_stateless(&message);
            return self.read_events(id, method, response, may_resume).await;
        }
        if !is_type(&response, "application/json") {
            return Err(Error::tool(format!(
                "{method}: the answer is neither JSON nor an event stream (HTTP {})",
                response.status()
            ))
            .into());
        }
        let body = Self::read_body(response).await?;
        self.receive(id, method, &body)
            .await
            .unwrap_or_else(|| Err(Error::tool(format!("{method}: unusable answer")).into()))
    }

    async fn notify(&self, message: Value) -> Result<()> {
        let response = self.post(&message).await.map_err(|e| e.error)?;
        if response.status().is_success() {
            Ok(())
        } else {
            Err(Self::status_error(response, "notification").await.error)
        }
    }

    fn notify_detached(&self, message: Value) {
        // Can run in `Drop`, after the runtime has gone.
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            let this = self.clone();
            runtime.spawn(async move {
                let _ = tokio::time::timeout(FAREWELL_TIMEOUT, this.notify(message)).await;
            });
        }
    }

    fn cancels_by_closing(&self) -> bool {
        true
    }

    /// A tool whose annotations break the rules must not be offered, as a proxy
    /// could then see other values than the server. Called by name all the same,
    /// it goes out without the headers, and the server refuses it.
    fn learn_tools(&self, tools: &mut Vec<Value>) {
        self.update(|state| {
            tools.retain(|tool| {
                let name = tool["name"].as_str().unwrap_or_default();
                match headers::of_schema(&tool["inputSchema"]) {
                    Ok(params) => {
                        state.param_headers.insert(name.to_string(), params);
                        true
                    }
                    Err(reason) => {
                        state.param_headers.remove(name);
                        tracing::warn!("left out the MCP tool {name:?}: {reason}");
                        false
                    }
                }
            });
        });
    }

    fn set_protocol_version(&self, version: &str) {
        let version = HeaderValue::from_str(version).ok();
        self.update(|state| state.protocol_version = version);
    }

    fn closed(&self) -> Option<String> {
        let state = self.state.read().unwrap_or_else(PoisonError::into_inner);
        state.closed.clone()
    }

    async fn close(&self) {
        let headers = self.headers();
        let was_open = self.closed().is_none();
        self.update(|state| {
            state
                .closed
                .get_or_insert_with(|| "the connection was closed".to_string());
        });
        if was_open && headers.contains_key(SESSION_ID) {
            // The server may refuse this. The session then expires by itself.
            let _ = self
                .client
                .delete(self.url.clone())
                .headers(headers)
                .timeout(FAREWELL_TIMEOUT)
                .send()
                .await;
        }
    }
}
