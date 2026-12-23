//! An MCP server over stdio for the crate's own [`Tool`]s.

use std::collections::HashMap;
use std::fmt;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;

use futures::FutureExt;
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;
use tokio::task::{AbortHandle, JoinHandle, JoinSet};

use super::jsonrpc::{
    self, Incoming, INVALID_PARAMS, INVALID_REQUEST, METHOD_NOT_FOUND, PARSE_ERROR,
    PROTOCOL_VERSIONS,
};
use super::types::{MCPResource, MCPTool};
use crate::error::{Error, Result};
use crate::tools::Tool;

/// Time for running calls to finish once the client has gone.
const DRAIN: Duration = Duration::from_secs(2);

/// MCP server for exposing tools.
///
/// ```rust,ignore
/// let mut server = MCPServer::new("my-tools");
/// server.add_tool(MyTool);
/// server.serve().await?; // until the client closes stdin
/// ```
///
/// Standard output carries the protocol, so tools must not print to it.
pub struct MCPServer {
    /// Server name
    pub name: String,
    /// Registered tools
    tools: Vec<MCPTool>,
    /// What runs when a tool is called, by tool name
    handlers: HashMap<String, Arc<dyn Tool>>,
    /// Registered resources
    resources: Vec<MCPResource>,
    /// The server started by `start`
    task: Option<AbortOnDrop>,
}

impl Default for MCPServer {
    fn default() -> Self {
        Self {
            name: "praisonai-mcp-server".to_string(),
            tools: Vec::new(),
            handlers: HashMap::new(),
            resources: Vec::new(),
            task: None,
        }
    }
}

impl fmt::Debug for MCPServer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MCPServer")
            .field("name", &self.name)
            .field("tools", &self.tools)
            .field("resources", &self.resources)
            .field("running", &self.is_running())
            .finish()
    }
}

impl MCPServer {
    /// Create a new MCP server
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Default::default()
        }
    }

    /// Register a tool definition. A definition alone cannot be called, so the
    /// server does not start with one; use [`add_tool`](Self::add_tool).
    pub fn register_tool(&mut self, tool: MCPTool) {
        self.tools.push(tool);
    }

    /// Register a tool the server can run
    pub fn add_tool(&mut self, tool: impl Tool + 'static) {
        let definition = tool.definition();
        self.tools.push(
            MCPTool::new(&definition.name, definition.description)
                .input_schema(definition.parameters),
        );
        self.handlers.insert(definition.name, Arc::new(tool));
    }

    /// Register a resource. Serving resources is not implemented, so the server
    /// does not start with one.
    pub fn register_resource(&mut self, resource: MCPResource) {
        self.resources.push(resource);
    }

    /// Get registered tools
    pub fn tools(&self) -> &[MCPTool] {
        &self.tools
    }

    /// Get registered resources
    pub fn resources(&self) -> &[MCPResource] {
        &self.resources
    }

    /// Whether a server started with [`start`](Self::start) is still running
    pub fn is_running(&self) -> bool {
        self.task.as_ref().is_some_and(|task| !task.0.is_finished())
    }

    /// Serve stdin and stdout in the background. A program that only serves
    /// should use [`serve`](Self::serve), which returns when the client leaves.
    ///
    /// tokio cannot interrupt a pending read of stdin, so after
    /// [`stop`](Self::stop) the runtime shuts down only once stdin closes.
    pub async fn start(&mut self) -> Result<()> {
        if self.is_running() {
            return Err(Error::workflow("MCP server is already running"));
        }
        let service = Arc::new(self.service()?);
        self.task = Some(AbortOnDrop(tokio::spawn(async move {
            if let Err(e) = service.run(tokio::io::stdin(), tokio::io::stdout()).await {
                tracing::error!("MCP server stopped: {e}");
            }
        })));
        Ok(())
    }

    /// Stop the server
    pub async fn stop(&mut self) -> Result<()> {
        if let Some(mut task) = self.task.take() {
            task.0.abort();
            let _ = (&mut task.0).await;
        }
        Ok(())
    }

    /// Serve stdin and stdout until the client closes stdin.
    pub async fn serve(&self) -> Result<()> {
        self.serve_on(tokio::io::stdin(), tokio::io::stdout()).await
    }

    /// Serve any pair of byte streams until the reader ends.
    pub async fn serve_on(
        &self,
        reader: impl AsyncRead + Send + Unpin + 'static,
        writer: impl AsyncWrite + Send + Unpin + 'static,
    ) -> Result<()> {
        Arc::new(self.service()?).run(reader, writer).await
    }

    /// Refuse to advertise anything that could not be answered.
    fn service(&self) -> Result<Service> {
        if let Some(resource) = self.resources.first() {
            return Err(Error::unsupported(format!(
                "serving resources ({:?}); expose the content through a tool",
                resource.uri
            )));
        }
        let mut names = std::collections::HashSet::new();
        for tool in &self.tools {
            if !names.insert(&tool.name) {
                return Err(Error::config(format!(
                    "tool {:?} is registered twice",
                    tool.name
                )));
            }
            if !self.handlers.contains_key(&tool.name) {
                return Err(Error::unsupported(format!(
                    "tool {:?} has a definition but no code; register it with add_tool",
                    tool.name
                )));
            }
        }
        let list: Vec<_> = self
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": tool.input_schema,
                })
            })
            .collect();
        Ok(Service {
            name: self.name.clone(),
            tools: json!({ "tools": list }),
            handlers: self.handlers.clone(),
        })
    }
}

/// Ends the background server together with its `MCPServer`.
struct AbortOnDrop(JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// What a running server needs.
struct Service {
    name: String,
    /// The answer to `tools/list`
    tools: Value,
    handlers: HashMap<String, Arc<dyn Tool>>,
}

impl Service {
    async fn run(
        self: Arc<Self>,
        reader: impl AsyncRead + Send + Unpin + 'static,
        mut writer: impl AsyncWrite + Send + Unpin + 'static,
    ) -> Result<()> {
        let (answers, mut outbox) = mpsc::channel::<Value>(64);
        let write = async move {
            while let Some(answer) = outbox.recv().await {
                writer.write_all(&jsonrpc::to_line(&answer)).await?;
                writer.flush().await?;
            }
            Ok::<_, Error>(())
        };
        // Reading stops when writing fails. When reading ends, the last sender
        // is dropped and writing ends too.
        tokio::try_join!(self.read(BufReader::new(reader), answers), write)?;
        Ok(())
    }

    async fn read(
        self: Arc<Self>,
        mut reader: BufReader<impl AsyncRead + Unpin>,
        answers: mpsc::Sender<Value>,
    ) -> Result<()> {
        let mut calls = JoinSet::new();
        let mut running: HashMap<String, AbortHandle> = HashMap::new();
        let mut initialized = false;
        while let Some(line) = jsonrpc::read_line(&mut reader).await? {
            while calls.try_join_next().is_some() {}
            running.retain(|_, call| !call.is_finished());

            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let answer = match serde_json::from_slice(&line).map(Incoming::from_value) {
                Err(_) => jsonrpc::failure(Value::Null, PARSE_ERROR, "Parse error"),
                // Includes batches, which only revision 2025-03-26 had.
                Ok(None) => jsonrpc::failure(Value::Null, INVALID_REQUEST, "Invalid request"),
                Ok(Some(Incoming::Response { .. })) => continue,
                Ok(Some(Incoming::Notification { method, params })) => {
                    if method == "notifications/cancelled" {
                        if let Some(call) = running.remove(&params["requestId"].to_string()) {
                            call.abort();
                        }
                    }
                    continue;
                }
                Ok(Some(Incoming::Request { id, method, params })) => match method.as_str() {
                    "ping" => jsonrpc::success(id, json!({})),
                    "initialize" => {
                        initialized = true;
                        jsonrpc::success(id, self.initialize(&params))
                    }
                    "tools/list" | "tools/call" if !initialized => {
                        jsonrpc::failure(id, INVALID_REQUEST, "initialize first")
                    }
                    "tools/list" => jsonrpc::success(id, self.tools.clone()),
                    "tools/call" => {
                        // In its own task, so that a slow tool does not block
                        // `ping`, cancellation or other calls.
                        let (service, answers) = (self.clone(), answers.clone());
                        let key = id.to_string();
                        let call = calls.spawn(async move {
                            let _ = answers.send(service.call(id, params).await).await;
                        });
                        running.insert(key, call);
                        continue;
                    }
                    _ => jsonrpc::failure(
                        id,
                        METHOD_NOT_FOUND,
                        format!("Method not found: {method}"),
                    ),
                },
            };
            if answers.send(answer).await.is_err() {
                break;
            }
        }
        // Answer what is almost done; dropping `calls` ends the rest.
        let _ =
            tokio::time::timeout(DRAIN, async { while calls.join_next().await.is_some() {} }).await;
        Ok(())
    }

    fn initialize(&self, params: &Value) -> Value {
        // The client's version if we speak it, else our newest.
        let version = PROTOCOL_VERSIONS
            .iter()
            .find(|v| params["protocolVersion"] == **v)
            .unwrap_or(&PROTOCOL_VERSIONS[0]);
        json!({
            "protocolVersion": version,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": self.name, "version": env!("CARGO_PKG_VERSION")},
        })
    }

    async fn call(&self, id: Value, mut params: Value) -> Value {
        let name = params["name"].as_str().unwrap_or_default().to_string();
        let Some(tool) = self.handlers.get(&name) else {
            return jsonrpc::failure(id, INVALID_PARAMS, format!("Unknown tool: {name}"));
        };
        let arguments = match params["arguments"].take() {
            Value::Null => json!({}),
            arguments @ Value::Object(_) => arguments,
            _ => return jsonrpc::failure(id, INVALID_PARAMS, "arguments must be an object"),
        };
        let (text, is_error) = match AssertUnwindSafe(tool.execute(arguments))
            .catch_unwind()
            .await
        {
            Ok(Ok(Value::String(text))) => (text, false),
            Ok(Ok(value)) => (value.to_string(), false),
            Ok(Err(e)) => (e.to_string(), true),
            Err(_) => ("the tool panicked".to_string(), true),
        };
        jsonrpc::success(
            id,
            json!({"content": [{"type": "text", "text": text}], "isError": is_error}),
        )
    }
}
