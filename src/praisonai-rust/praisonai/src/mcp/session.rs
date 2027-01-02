//! One connection to a server that is ready for requests, whatever the transport.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde::de::DeserializeOwned;
use serde_json::{json, Value};

use super::config::{MCPConfig, TransportType};
use super::http::HttpConnection;
use super::jsonrpc::{
    self, RpcError, MAX_MESSAGE_BYTES, META_CAPABILITIES, META_CLIENT, META_VERSION,
    PROTOCOL_VERSIONS, STATELESS_VERSION, UNSUPPORTED_PROTOCOL_VERSION,
};
use super::stdio::StdioConnection;
use crate::error::{Error, Result};

/// A server that keeps returning new cursors would otherwise never end.
const MAX_PAGES: usize = 1000;

/// Time for a server to say whether it speaks the stateless revision. Some older
/// servers never answer a method that they do not know. Being too early is no
/// problem: `initialize` then goes out as well, and the question stays open.
const PROBE_TIMEOUT: Duration = Duration::from_secs(1);
/// How long the question stays open once `initialize` has failed. A server that
/// was just woken up over HTTP needs time; one that never answers must not hide
/// its reason for refusing `initialize` until the request times out.
const LATE_ANSWER: Duration = Duration::from_secs(5);

/// An error that only a server of the stateless revision sends: the client does
/// not have a capability that the request needs.
const MISSING_CAPABILITY: i64 = -32021;
/// Another one: the HTTP headers do not repeat what the body says.
const HEADER_MISMATCH: i64 = -32020;

/// Why a request has no result.
#[derive(Debug)]
pub(super) struct CallError {
    pub error: Error,
    /// The server cannot have acted on the request, so sending it again over a
    /// new connection does not run a tool twice.
    pub not_processed: bool,
    /// The error object, when the server answered with one.
    pub reported: Option<RpcError>,
}

impl From<Error> for CallError {
    fn from(error: Error) -> Self {
        Self {
            error,
            not_processed: false,
            reported: None,
        }
    }
}

impl CallError {
    pub fn not_processed(message: impl Into<String>) -> Self {
        Self {
            error: Error::tool(message),
            not_processed: true,
            reported: None,
        }
    }

    /// The server answered `method` with an error object.
    pub fn reported(error: RpcError, method: &str) -> Self {
        Self {
            error: error.clone().into_error(method),
            not_processed: false,
            reported: Some(error),
        }
    }
}

pub(super) type CallResult<T> = std::result::Result<T, CallError>;

/// Carries JSON-RPC messages to one server and back.
#[async_trait]
pub(super) trait Connection: Send + Sync {
    /// Send a request and wait for the answer with the same id.
    async fn request(&self, id: u64, method: &str, message: Value) -> CallResult<Value>;
    /// Send a message that has no answer.
    async fn notify(&self, message: Value) -> Result<()>;
    /// Like `notify`, without waiting or reporting failure. For use in `Drop`.
    fn notify_detached(&self, message: Value);
    /// Whether ending a stateless request is enough to cancel it, so that no
    /// message is sent.
    fn cancels_by_closing(&self) -> bool {
        false
    }
    /// Called with the tools of a stateless server. Removes those that this
    /// transport cannot call.
    fn learn_tools(&self, _tools: &mut Vec<Value>) {}
    /// Called once with the protocol version the server chose.
    fn set_protocol_version(&self, _version: &str) {}
    /// Why the connection is unusable, if it is.
    fn closed(&self) -> Option<String>;
    /// End the connection. Bounded in time.
    async fn close(&self);
}

/// Tells the server to stop working on a request nobody waits for any more,
/// after a timeout as well as when the caller drops the future.
struct CancelOnDrop<'a> {
    connection: &'a dyn Connection,
    id: u64,
    armed: bool,
}

impl Drop for CancelOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.connection.notify_detached(jsonrpc::notification(
                "notifications/cancelled",
                json!({"requestId": self.id, "reason": "timed out or no longer needed"}),
            ));
        }
    }
}

pub(super) struct Session {
    connection: Arc<dyn Connection>,
    timeout: Duration,
    next_id: AtomicU64,
    capabilities: Value,
    /// Every request names the protocol version itself; there was no handshake.
    stateless: bool,
}

/// What the client says about itself: in `initialize`, or in every request.
fn client_info() -> Value {
    json!({"name": "praisonai", "version": env!("CARGO_PKG_VERSION")})
}

/// `_meta` of a request in the stateless revision.
fn request_meta() -> Value {
    json!({
        META_VERSION: STATELESS_VERSION,
        META_CLIENT: client_info(),
        META_CAPABILITIES: {},
    })
}

/// Read the answer to `server/discover`: the capabilities when the server speaks
/// the stateless revision, `None` when `initialize` should follow.
fn discovered(answer: CallResult<Value>) -> Result<Option<Value>> {
    let (supported, capabilities) = match answer {
        Ok(mut result) => (
            result["supportedVersions"].take(),
            Some(result["capabilities"].take()),
        ),
        Err(CallError {
            error,
            reported: Some(reported),
            ..
        }) => match reported.code {
            UNSUPPORTED_PROTOCOL_VERSION => (reported.data["supported"].clone(), None),
            MISSING_CAPABILITY | HEADER_MISMATCH => return Err(error),
            _ => return Ok(None),
        },
        Err(_) => return Ok(None),
    };
    let Some(versions) = supported.as_array() else {
        return Ok(None);
    };
    match capabilities {
        Some(capabilities) if versions.iter().any(|v| v == STATELESS_VERSION) => {
            Ok(Some(capabilities))
        }
        _ if PROTOCOL_VERSIONS
            .iter()
            .any(|old| versions.iter().any(|v| v == old)) =>
        {
            Ok(None)
        }
        _ => Err(Error::unsupported(format!(
            "the server speaks MCP {supported}, this client {STATELESS_VERSION}, {}",
            PROTOCOL_VERSIONS.join(", ")
        ))),
    }
}

impl Session {
    /// Connect with the configured transport and agree on a protocol revision.
    pub async fn open(config: &MCPConfig) -> Result<Self> {
        let timeout = config.transport.request_timeout()?;
        match config.transport.transport_type {
            TransportType::Stdio => Self::open_stdio(config, timeout).await,
            TransportType::HttpStream => {
                Self::agree(Arc::new(HttpConnection::new(config)?), timeout).await
            }
            TransportType::Sse => Err(Error::unsupported(
                "the legacy HTTP+SSE transport; use TransportType::HttpStream",
            )),
            TransportType::WebSocket => Err(Error::unsupported(
                "MCP over WebSocket; use TransportType::HttpStream or Stdio",
            )),
        }
    }

    async fn open_stdio(config: &MCPConfig, timeout: Duration) -> Result<Self> {
        let session = Self::new(Arc::new(StdioConnection::spawn(config)?), timeout);
        let agreed = session.probe().await;
        let refused = matches!(agreed, Err(Error::Unsupported(_)));
        if agreed.is_err() && !refused && session.closed().is_some() {
            // Some older servers end when the first message is not `initialize`.
            // The process is gone: the connection counts as closed only then.
            let connection = Arc::new(StdioConnection::spawn(config)?);
            return Self::handshake(connection, timeout).await;
        }
        session.ready(agreed).await
    }

    fn new(connection: Arc<dyn Connection>, timeout: Duration) -> Self {
        Self {
            connection,
            timeout,
            next_id: AtomicU64::new(1),
            capabilities: Value::Null,
            stateless: false,
        }
    }

    /// Open with `initialize`, as in the older revisions.
    pub async fn handshake(connection: Arc<dyn Connection>, timeout: Duration) -> Result<Self> {
        let session = Self::new(connection, timeout);
        let agreed = session.initialize().await;
        session.ready(agreed.map(|c| (false, c))).await
    }

    /// Ask the server what it speaks.
    pub async fn agree(connection: Arc<dyn Connection>, timeout: Duration) -> Result<Self> {
        let session = Self::new(connection, timeout);
        let agreed = session.probe().await;
        session.ready(agreed).await
    }

    /// Keep what was agreed on, or close the connection.
    async fn ready(mut self, agreed: Result<(bool, Value)>) -> Result<Self> {
        match agreed {
            Ok(agreed) => {
                (self.stateless, self.capabilities) = agreed;
                Ok(self)
            }
            Err(e) => {
                self.close().await;
                Err(e)
            }
        }
    }

    #[cfg(test)]
    pub fn is_stateless(&self) -> bool {
        self.stateless
    }

    /// Ask with `server/discover` whether the server speaks the stateless
    /// revision, and open with `initialize` if not. Returns the answer and the
    /// server's capabilities.
    async fn probe(&self) -> Result<(bool, Value)> {
        let discover = self.request("server/discover", json!({"_meta": request_meta()}));
        let initialize = self.initialize();
        tokio::pin!(discover, initialize);
        let answer = match tokio::time::timeout(PROBE_TIMEOUT, &mut discover).await {
            Ok(answer) => answer,
            // An older server that ignores the question, or any server that is
            // slow. The first takes `initialize`. A new one may refuse it, and
            // its answer to the question still counts.
            Err(_) => tokio::select! {
                biased;
                answer = &mut discover => answer,
                opened = &mut initialize => match opened {
                    Ok(capabilities) => return Ok((false, capabilities)),
                    Err(error) => {
                        let late = tokio::time::timeout(LATE_ANSWER, discover).await;
                        return match late.map(discovered) {
                            Ok(Ok(Some(capabilities))) => Ok((true, capabilities)),
                            Ok(Err(refused)) => Err(refused),
                            Ok(Ok(None)) | Err(_) => Err(error),
                        };
                    }
                },
            },
        };
        match discovered(answer)? {
            Some(capabilities) => Ok((true, capabilities)),
            None => Ok((false, initialize.await?)),
        }
    }

    async fn initialize(&self) -> Result<Value> {
        let mut result = self
            .request(
                "initialize",
                json!({
                    "protocolVersion": PROTOCOL_VERSIONS[0],
                    "capabilities": {},
                    "clientInfo": client_info(),
                }),
            )
            .await
            .map_err(|e| e.error)?;
        let version = result["protocolVersion"].as_str().unwrap_or_default();
        if !PROTOCOL_VERSIONS.contains(&version) {
            return Err(Error::unsupported(format!(
                "the server chose MCP version {version:?}, this client speaks {}",
                PROTOCOL_VERSIONS.join(", ")
            )));
        }
        self.connection.set_protocol_version(version);
        let initialized = jsonrpc::notification("notifications/initialized", json!({}));
        tokio::time::timeout(self.timeout, self.connection.notify(initialized))
            .await
            .map_err(|_| self.timed_out("notifications/initialized"))??;
        Ok(result["capabilities"].take())
    }

    fn timed_out(&self, method: &str) -> Error {
        Error::tool(format!("{method} timed out after {:?}", self.timeout))
    }

    pub async fn request(&self, method: &str, params: Value) -> CallResult<Value> {
        if !self.stateless || method != "tools/call" {
            return self.send(method, params).await;
        }
        match self.send(method, params.clone()).await {
            // Over HTTP, some parameters have to be repeated as headers. The tool
            // list says which, and nobody may have read it yet. The server has
            // refused the call, so it can be sent again.
            Err(CallError {
                error,
                reported: Some(reported),
                ..
            }) if reported.code == HEADER_MISMATCH => {
                let tools = self.list::<Value>("tools").await;
                tools.map_err(|mut failure| {
                    failure.error = failure.error.with_context(error.to_string());
                    failure
                })?;
                self.send(method, params).await
            }
            answer => answer,
        }
    }

    async fn send(&self, method: &str, mut params: Value) -> CallResult<Value> {
        if self.stateless {
            params["_meta"] = request_meta();
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let message = jsonrpc::request(id, method, params);
        let mut cancel = CancelOnDrop {
            connection: &*self.connection,
            id,
            // The protocol forbids cancelling `initialize`, and an older server
            // does not know the other one.
            armed: !(matches!(method, "initialize" | "server/discover")
                || (self.stateless && self.connection.cancels_by_closing())),
        };
        let answer =
            tokio::time::timeout(self.timeout, self.connection.request(id, method, message)).await;
        match answer {
            Ok(answer) => {
                cancel.armed = false;
                // Every MCP result is an object. Its readers rely on that.
                let result = match answer? {
                    result @ Value::Object(_) => result,
                    _ => return Err(Error::tool(format!("{method}: unusable answer")).into()),
                };
                if self.stateless {
                    check_complete(method, &result)?;
                }
                Ok(result)
            }
            Err(_) => Err(self.timed_out(method).into()),
        }
    }

    pub fn offers(&self, capability: &str) -> bool {
        self.capabilities
            .get(capability)
            .is_some_and(|c| !c.is_null())
    }

    /// Fail before sending what the server said it cannot do.
    pub fn require(&self, capability: &str) -> Result<()> {
        if self.offers(capability) {
            Ok(())
        } else {
            Err(Error::tool(format!("the server offers no {capability}")))
        }
    }

    /// All pages of `<capability>/list`. Empty when the server does not have
    /// the capability. All pages together may be as large as one message.
    pub async fn list<T: DeserializeOwned>(&self, capability: &str) -> CallResult<Vec<T>> {
        let mut items = Vec::new();
        if !self.offers(capability) {
            return Ok(items);
        }
        let method = format!("{capability}/list");
        let mut params = json!({});
        let mut seen = HashSet::new();
        let mut size = 0;
        for _ in 0..MAX_PAGES {
            let mut page = self.send(&method, params).await?;
            size += page.to_string().len();
            if size > MAX_MESSAGE_BYTES {
                let message = format!("{method}: larger than {MAX_MESSAGE_BYTES} bytes");
                return Err(Error::tool(message).into());
            }
            if let ("tools", true, Some(tools)) =
                (capability, self.stateless, page[capability].as_array_mut())
            {
                self.connection.learn_tools(tools);
            }
            let parsed: Vec<T> = serde_json::from_value(page[capability].take())
                .map_err(|e| Error::tool(format!("{method}: unusable answer: {e}")))?;
            items.extend(parsed);
            let Some(cursor) = page["nextCursor"].as_str() else {
                return Ok(items);
            };
            if !seen.insert(cursor.to_string()) {
                return Err(Error::tool(format!("{method}: the server repeats a page")).into());
            }
            params = json!({"cursor": cursor});
        }
        Err(Error::tool(format!("{method}: more than {MAX_PAGES} pages")).into())
    }

    pub fn closed(&self) -> Option<String> {
        self.connection.closed()
    }

    pub async fn close(&self) {
        self.connection.close().await;
    }
}

/// Refuse a result that is not the final one, so that it is not taken for it.
fn check_complete(method: &str, result: &Value) -> Result<()> {
    match result.get("resultType").map(Value::as_str) {
        None | Some(Some("complete")) => Ok(()),
        Some(Some("input_required")) => Err(Error::unsupported(format!(
            "{method}: the server asks for more input, which this client cannot give"
        ))),
        _ => Err(Error::tool(format!(
            "{method}: unusable answer of type {}",
            result["resultType"]
        ))),
    }
}
