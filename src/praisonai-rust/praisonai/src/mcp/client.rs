//! The public client: [`MCP`] and its builder.

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use serde_json::{json, Value};

use super::config::{MCPConfig, SecurityConfig, TransportConfig};
use super::session::{CallResult, Session};
use super::tool::MCPRemoteTool;
use super::types::{MCPCall, MCPCallResult, MCPContent, MCPPrompt, MCPResource, MCPTool};
use crate::error::{Error, Result};

/// First wait between reconnect attempts. Doubles each time, up to 2^5 times.
const RECONNECT_DELAY: Duration = Duration::from_millis(200);

/// Connection status for MCP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConnectionStatus {
    /// Not connected
    #[default]
    Disconnected,
    /// Connecting
    Connecting,
    /// Connected
    Connected,
    /// Error state
    Error,
}

/// The connection behind an [`MCP`] and the tools made from it. Replaces its
/// session when that one is lost.
pub(super) struct Link {
    config: MCPConfig,
    /// `None` once disconnected.
    session: Mutex<Option<Arc<Session>>>,
    reconnecting: tokio::sync::Mutex<()>,
}

impl fmt::Debug for Link {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Link")
            .field("config", &self.config)
            .finish()
    }
}

impl Link {
    async fn open(config: MCPConfig) -> Result<Self> {
        config.transport.warn_about_ignored_settings();
        let session = Session::open(&config)
            .await
            .map_err(|e| in_server(&config, e))?;
        Ok(Self {
            config,
            session: Mutex::new(Some(Arc::new(session))),
            reconnecting: tokio::sync::Mutex::new(()),
        })
    }

    fn current(&self) -> Option<Arc<Session>> {
        self.session
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn is_open(&self) -> bool {
        self.current().is_some_and(|s| s.closed().is_none())
    }

    async fn close(&self) {
        let session = self
            .session
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(session) = session {
            session.close().await;
        }
    }

    /// The session to use now, after reconnecting if it was lost.
    async fn live(&self) -> Result<Arc<Session>> {
        let _one_at_a_time = self.reconnecting.lock().await;
        let session = self.current().ok_or_else(not_connected)?;
        let Some(reason) = session.closed() else {
            return Ok(session);
        };
        let mut failure = Error::tool(format!("connection lost: {reason}"));
        if !self.config.auto_reconnect {
            return Err(failure);
        }
        for attempt in 0..self.config.max_reconnect_attempts {
            if attempt > 0 {
                tokio::time::sleep(RECONNECT_DELAY * 2u32.pow((attempt - 1).min(5))).await;
            }
            match Session::open(&self.config).await {
                Ok(session) => {
                    let session = Arc::new(session);
                    if self.replace(session.clone()) {
                        return Ok(session);
                    }
                    session.close().await;
                    return Err(not_connected());
                }
                Err(e) => failure = e.with_context(format!("connection lost: {reason}")),
            }
        }
        Err(failure)
    }

    /// `false` when `disconnect` was called in the meantime.
    fn replace(&self, session: Arc<Session>) -> bool {
        let mut slot = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        let connected = slot.is_some();
        if connected {
            *slot = Some(session);
        }
        connected
    }

    /// Run `operation`, once more on a new session if the server never saw it.
    async fn run<T, Fut>(&self, operation: impl Fn(Arc<Session>) -> Fut) -> Result<T>
    where
        Fut: Future<Output = CallResult<T>>,
    {
        let attempt = async {
            match operation(self.live().await?).await {
                Err(e) if e.not_processed && self.config.auto_reconnect => {
                    operation(self.live().await?).await.map_err(|e| e.error)
                }
                outcome => outcome.map_err(|e| e.error),
            }
        };
        attempt.await.map_err(|e| in_server(&self.config, e))
    }

    async fn request(&self, capability: &str, method: &str, params: Value) -> Result<Value> {
        self.run(|session| {
            let params = params.clone();
            async move {
                session.require(capability)?;
                session.request(method, params).await
            }
        })
        .await
    }

    pub async fn call_tool(&self, call: MCPCall) -> Result<MCPCallResult> {
        let arguments = match call.arguments {
            Value::Null => json!({}),
            arguments @ Value::Object(_) => arguments,
            _ => {
                return Err(Error::tool(format!(
                    "arguments of {:?} must be a JSON object",
                    call.name
                )))
            }
        };
        let params = json!({"name": call.name, "arguments": arguments});
        let result = self.request("tools", "tools/call", params).await?;
        MCPCallResult::from_wire(call.id, result)
    }
}

fn not_connected() -> Error {
    Error::workflow("MCP not connected")
}

fn in_server(config: &MCPConfig, error: Error) -> Error {
    error.with_context(format!("MCP server {:?}", config.name))
}

/// Main MCP client.
#[derive(Debug, Default)]
pub struct MCP {
    /// Configuration. Changes apply from the next [`connect`](Self::connect).
    pub config: MCPConfig,
    /// Outcome of the last `connect` or `disconnect`. Prefer
    /// [`status`](Self::status), which also notices a lost connection.
    pub status: ConnectionStatus,
    /// Tools declared with [`MCPBuilder::tool`]
    declared: Vec<MCPTool>,
    link: Option<Arc<Link>>,
}

impl MCP {
    /// Create a new MCP builder
    #[allow(clippy::new_ret_no_self)] // public API
    pub fn new() -> MCPBuilder {
        MCPBuilder::default()
    }

    /// Get connection status. `Error` when the connection was lost; the next
    /// request reconnects if `auto_reconnect` is set.
    pub fn status(&self) -> ConnectionStatus {
        match (self.status, &self.link) {
            (ConnectionStatus::Connected, Some(link)) if !link.is_open() => ConnectionStatus::Error,
            (status, _) => status,
        }
    }

    /// Check if connected
    pub fn is_connected(&self) -> bool {
        self.status() == ConnectionStatus::Connected
    }

    /// Start the server process or contact the URL, and run the handshake.
    /// Does nothing when already connected.
    pub async fn connect(&mut self) -> Result<()> {
        if self.is_connected() {
            return Ok(());
        }
        if let Some(old) = self.link.take() {
            old.close().await;
        }
        self.status = ConnectionStatus::Connecting;
        match Link::open(self.config.clone()).await {
            Ok(link) => {
                self.link = Some(Arc::new(link));
                self.status = ConnectionStatus::Connected;
                Ok(())
            }
            Err(e) => {
                self.status = ConnectionStatus::Error;
                Err(e)
            }
        }
    }

    /// Disconnect from the MCP server. Tools made from this client stop
    /// working. A server process gets a moment to exit, then is killed.
    pub async fn disconnect(&mut self) -> Result<()> {
        if let Some(link) = self.link.take() {
            link.close().await;
        }
        self.status = ConnectionStatus::Disconnected;
        Ok(())
    }

    pub(super) fn link(&self) -> Result<&Arc<Link>> {
        self.link.as_ref().ok_or_else(not_connected)
    }

    /// List the server's tools. Before connecting, returns the tools declared
    /// with [`MCPBuilder::tool`], or an error if there are none.
    pub async fn list_tools(&self) -> Result<Vec<MCPTool>> {
        match self.link() {
            Err(_) if !self.declared.is_empty() => Ok(self.declared.clone()),
            link => link?.run(|s| async move { s.list("tools").await }).await,
        }
    }

    /// The server's tools, ready for an agent:
    /// `Agent::new().tools(mcp.tools().await?)`.
    ///
    /// They are named `<server name>__<tool>`, so give each server its own name,
    /// without `__` in it or `_` at its end. A name that providers would not
    /// accept, or that leaves open where the server's name ends, is changed and
    /// gets a suffix. Two tools that would still share a name are an error.
    pub async fn tools(&self) -> Result<Vec<MCPRemoteTool>> {
        let link = self.link()?;
        let tools = link.run(|s| async move { s.list("tools").await }).await?;
        MCPRemoteTool::wrap_all(&link.config.name, tools, link)
            .map_err(|e| in_server(&link.config, e))
    }

    /// List available resources. Empty when the server offers none.
    pub async fn list_resources(&self) -> Result<Vec<MCPResource>> {
        self.link()?
            .run(|s| async move { s.list("resources").await })
            .await
    }

    /// List available prompts. Empty when the server offers none.
    pub async fn list_prompts(&self) -> Result<Vec<MCPPrompt>> {
        self.link()?
            .run(|s| async move { s.list("prompts").await })
            .await
    }

    /// Call a tool. A failure the tool itself reports is a result with
    /// `is_error` set, not an `Err`.
    pub async fn call_tool(&self, call: MCPCall) -> Result<MCPCallResult> {
        self.link()?.call_tool(call).await
    }

    /// Read a resource that has one part. See
    /// [`read_resource_parts`](Self::read_resource_parts) for the others.
    pub async fn read_resource(&self, uri: &str) -> Result<MCPContent> {
        let mut parts = self.read_resource_parts(uri).await?;
        match (parts.pop(), parts.len()) {
            (Some(part), 0) => Ok(part),
            (None, _) => Err(Error::tool(format!("resource {uri:?} has no content"))),
            (Some(_), others) => Err(Error::tool(format!(
                "resource {uri:?} has {} parts; use read_resource_parts",
                others + 1
            ))),
        }
    }

    /// Read every part of a resource, such as the files of a directory.
    pub async fn read_resource_parts(&self, uri: &str) -> Result<Vec<MCPContent>> {
        let mut result = self
            .link()?
            .request("resources", "resources/read", json!({"uri": uri}))
            .await?;
        match result["contents"].take() {
            Value::Array(parts) => Ok(parts.into_iter().map(MCPContent::from_resource).collect()),
            _ => Err(Error::tool("resources/read: unusable answer")),
        }
    }

    /// Get a prompt as text. With several messages, each starts with its role.
    pub async fn get_prompt(&self, name: &str, args: HashMap<String, String>) -> Result<String> {
        let mut result = self
            .link()?
            .request(
                "prompts",
                "prompts/get",
                json!({"name": name, "arguments": args}),
            )
            .await?;
        let Value::Array(messages) = result["messages"].take() else {
            return Err(Error::tool("prompts/get: unusable answer"));
        };
        let several = messages.len() > 1;
        let texts: Vec<_> = messages
            .into_iter()
            .map(|message| {
                let text = MCPContent::from_wire(message["content"].clone()).to_text();
                match message["role"].as_str() {
                    Some(role) if several => format!("{role}: {text}"),
                    _ => text,
                }
            })
            .collect();
        Ok(texts.join("\n\n"))
    }
}

/// Builder for MCP
#[derive(Debug, Default)]
pub struct MCPBuilder {
    config: MCPConfig,
    /// Whether the caller chose `config.security`.
    explicit_security: bool,
    tools: Vec<MCPTool>,
}

impl MCPBuilder {
    /// Set server name
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.config.name = name.into();
        self
    }

    /// Set stdio server
    pub fn server(mut self, command: impl Into<String>, args: &[&str]) -> Self {
        self.config.transport = TransportConfig::stdio(command, args);
        self
    }

    /// Set HTTP server. Its host is allowed unless [`security`](Self::security)
    /// or [`config`](Self::config) says otherwise.
    pub fn http(mut self, url: impl Into<String>) -> Self {
        self.config.transport = TransportConfig::http(url);
        self
    }

    /// Set WebSocket server. Not supported yet: `connect` returns an error.
    pub fn websocket(mut self, url: impl Into<String>) -> Self {
        self.config.transport = TransportConfig::websocket(url);
        self
    }

    /// Set the whole transport, for headers, environment and timeout. The host
    /// is treated as in [`http`](Self::http).
    pub fn transport(mut self, transport: TransportConfig) -> Self {
        self.config.transport = transport;
        self
    }

    /// Set config
    pub fn config(mut self, config: MCPConfig) -> Self {
        self.config = config;
        self.explicit_security = true;
        self
    }

    /// Set security
    pub fn security(mut self, security: SecurityConfig) -> Self {
        self.config.security = security;
        self.explicit_security = true;
        self
    }

    /// Add a tool (for testing)
    pub fn tool(mut self, tool: MCPTool) -> Self {
        self.tools.push(tool);
        self
    }

    /// Build the MCP client
    pub fn build(self) -> Result<MCP> {
        let mut config = self.config;
        if let (false, Some(url)) = (self.explicit_security, &config.transport.url) {
            config.security = SecurityConfig::for_url(url);
        }
        Ok(MCP {
            config,
            declared: self.tools,
            ..Default::default()
        })
    }
}
