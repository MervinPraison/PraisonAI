//! One initialized connection to a server, whatever the transport.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde::de::DeserializeOwned;
use serde_json::{json, Value};

use super::config::{MCPConfig, TransportType};
use super::http::HttpConnection;
use super::jsonrpc::{self, MAX_MESSAGE_BYTES, PROTOCOL_VERSIONS};
use super::stdio::StdioConnection;
use crate::error::{Error, Result};

/// A server that keeps returning new cursors would otherwise never end.
const MAX_PAGES: usize = 1000;

/// Why a request has no result.
#[derive(Debug)]
pub(super) struct CallError {
    pub error: Error,
    /// The server cannot have acted on the request, so sending it again over a
    /// new connection does not run a tool twice.
    pub not_processed: bool,
}

impl From<Error> for CallError {
    fn from(error: Error) -> Self {
        Self {
            error,
            not_processed: false,
        }
    }
}

impl CallError {
    pub fn not_processed(message: impl Into<String>) -> Self {
        Self {
            error: Error::tool(message),
            not_processed: true,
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
}

impl Session {
    /// Connect with the configured transport and run the handshake.
    pub async fn open(config: &MCPConfig) -> Result<Self> {
        let timeout = config.transport.request_timeout()?;
        let connection: Arc<dyn Connection> = match config.transport.transport_type {
            TransportType::Stdio => Arc::new(StdioConnection::spawn(config)?),
            TransportType::HttpStream => Arc::new(HttpConnection::new(config)?),
            TransportType::Sse => {
                return Err(Error::unsupported(
                    "the legacy HTTP+SSE transport; use TransportType::HttpStream",
                ))
            }
            TransportType::WebSocket => {
                return Err(Error::unsupported(
                    "MCP over WebSocket; use TransportType::HttpStream or Stdio",
                ))
            }
        };
        Self::handshake(connection, timeout).await
    }

    pub async fn handshake(connection: Arc<dyn Connection>, timeout: Duration) -> Result<Self> {
        let mut session = Self {
            connection,
            timeout,
            next_id: AtomicU64::new(1),
            capabilities: Value::Null,
        };
        match session.initialize().await {
            Ok(capabilities) => session.capabilities = capabilities,
            Err(e) => {
                session.close().await;
                return Err(e);
            }
        }
        Ok(session)
    }

    async fn initialize(&self) -> Result<Value> {
        let mut result = self
            .request(
                "initialize",
                json!({
                    "protocolVersion": PROTOCOL_VERSIONS[0],
                    "capabilities": {},
                    "clientInfo": {"name": "praisonai", "version": env!("CARGO_PKG_VERSION")},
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
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let message = jsonrpc::request(id, method, params);
        let mut cancel = CancelOnDrop {
            connection: &*self.connection,
            id,
            // The protocol forbids cancelling `initialize`.
            armed: method != "initialize",
        };
        let answer =
            tokio::time::timeout(self.timeout, self.connection.request(id, method, message)).await;
        match answer {
            Ok(answer) => {
                cancel.armed = false;
                // Every MCP result is an object. Its readers rely on that.
                answer.and_then(|result| match result {
                    Value::Object(_) => Ok(result),
                    _ => Err(Error::tool(format!("{method}: unusable answer")).into()),
                })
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
            let mut page = self.request(&method, params).await?;
            size += page.to_string().len();
            if size > MAX_MESSAGE_BYTES {
                let message = format!("{method}: larger than {MAX_MESSAGE_BYTES} bytes");
                return Err(Error::tool(message).into());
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
