//! An MCP server over stdio for the crate's own [`Tool`]s.

use std::collections::HashMap;
use std::fmt;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;

use futures::FutureExt;
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, Semaphore};
use tokio::task::{AbortHandle, JoinHandle, JoinSet};

use super::jsonrpc::{
    self, Incoming, BATCH_VERSION, INVALID_PARAMS, INVALID_REQUEST, META_CAPABILITIES, META_SERVER,
    META_VERSION, METHOD_NOT_FOUND, PARSE_ERROR, PROTOCOL_VERSIONS, STATELESS_VERSION,
    UNSUPPORTED_PROTOCOL_VERSION,
};
use super::types::{MCPResource, MCPTool};
use crate::error::{Error, Result};
use crate::tools::Tool;

/// Time for running calls to finish once the client has gone.
const DRAIN: Duration = Duration::from_secs(2);
/// Maximum number of messages accepted in a single JSON-RPC batch.
const MAX_BATCH_SIZE: usize = 256;
/// Maximum number of tool calls executed concurrently per client connection.
const MAX_CONCURRENT_CALLS: usize = 32;

/// MCP server for exposing tools.
///
/// ```rust,no_run
/// use praisonai::{tool, MCPServer};
///
/// #[tool(description = "Add two numbers")]
/// async fn add(a: i64, b: i64) -> i64 {
///     a + b
/// }
///
/// # async fn demo() -> praisonai::Result<()> {
/// let mut server = MCPServer::new("my-tools");
/// server.add_tool(AddTool);
/// server.serve().await?; // until the client closes stdin
/// # Ok(())
/// # }
/// ```
///
/// Standard output carries the protocol, so tools must not print to it.
///
/// Serves clients that open with `initialize` as well as clients of the
/// stateless revision 2026-07-28, even over the same pipe.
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

    /// Register a tool the server can run. Do so before [`start`](Self::start): a
    /// running server keeps the tools that it started with.
    pub fn add_tool(&mut self, tool: impl Tool + 'static) {
        if self.is_running() {
            tracing::warn!(
                "an MCP server that runs does not offer a new tool; add tools before start"
            );
        }
        let definition = tool.definition();
        let entry = MCPTool::new(&definition.name, definition.description)
            .input_schema(definition.parameters);
        if let Some(existing) = self.tools.iter_mut().find(|t| t.name == definition.name) {
            tracing::warn!(
                tool = %definition.name,
                "replacing already registered MCP tool"
            );
            *existing = entry;
        } else {
            self.tools.push(entry);
        }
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

    /// Stop the server. Meant for the end of a program: a server that is started
    /// again can miss the client's next message, and the client has to
    /// `initialize` again.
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
        let mut client = Client {
            service: self,
            calls: JoinSet::new(),
            running: HashMap::new(),
            call_permits: Arc::new(Semaphore::new(MAX_CONCURRENT_CALLS)),
            version: None,
        };
        while let Some(line) = jsonrpc::read_line(&mut reader).await? {
            client.forget_finished();
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            match serde_json::from_slice(&line) {
                Err(_) => {
                    let answer = jsonrpc::failure(Value::Null, PARSE_ERROR, "Parse error");
                    let _ = answers.send(answer).await;
                }
                Ok(Value::Array(messages)) if client.may_batch() && !messages.is_empty() => {
                    client.handle_batch(messages, &answers).await;
                }
                Ok(message) => client.handle(message, &answers).await,
            }
        }
        // Answer what is almost done; dropping `calls` ends the rest.
        let mut calls = client.calls;
        let _ =
            tokio::time::timeout(DRAIN, async { while calls.join_next().await.is_some() {} }).await;
        Ok(())
    }

    /// The answer to `initialize`
    fn describe(&self, version: &str) -> Value {
        json!({
            "protocolVersion": version,
            "capabilities": {"tools": {}},
            "serverInfo": self.info(),
        })
    }

    fn info(&self) -> Value {
        json!({"name": self.name, "version": env!("CARGO_PKG_VERSION")})
    }

    /// The answer to `server/discover`
    fn discover(&self) -> Value {
        json!({"supportedVersions": supported_versions(), "capabilities": {"tools": {}}})
    }

    /// Add what the stateless revision wants in every result.
    fn complete(&self, result: &mut Value) {
        result["resultType"] = json!("complete");
        result["_meta"] = json!({ META_SERVER: self.info() });
    }

    /// Like `complete`, for the results that must say how long they hold. Asking
    /// again costs nothing over a pipe, so they are never kept.
    fn complete_list(&self, mut result: Value) -> Value {
        self.complete(&mut result);
        result["ttlMs"] = json!(0);
        result["cacheScope"] = json!("private");
        result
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

/// What a running server knows about its client.
struct Client {
    service: Arc<Service>,
    /// Running tools, and batches that wait for theirs
    calls: JoinSet<()>,
    /// Running tools by request id, for cancellation
    running: HashMap<String, AbortHandle>,
    /// Bounds concurrent tool executions for this connection
    call_permits: Arc<Semaphore>,
    /// The revision agreed on in `initialize`
    version: Option<&'static str>,
}

impl Client {
    fn forget_finished(&mut self) {
        while self.calls.try_join_next().is_some() {}
        self.running.retain(|_, call| !call.is_finished());
    }

    fn may_batch(&self) -> bool {
        self.version == Some(BATCH_VERSION)
    }

    /// Answer the messages of a batch together, once the last tool is done.
    async fn handle_batch(&mut self, messages: Vec<Value>, answers: &mpsc::Sender<Value>) {
        if messages.len() > MAX_BATCH_SIZE {
            let answer = jsonrpc::failure(
                Value::Null,
                INVALID_REQUEST,
                format!("batch exceeds maximum size of {MAX_BATCH_SIZE}"),
            );
            let _ = answers.send(answer).await;
            return;
        }
        // One place for each message, so that sending never has to wait.
        let (parts, mut outcome) = mpsc::channel(messages.len());
        for message in messages {
            let id = message.get("id").cloned();
            if let (Some(id), true) = (id, message["method"] == "initialize") {
                let text = "initialize must not be part of a batch";
                let _ = parts
                    .send(jsonrpc::failure(id, INVALID_REQUEST, text))
                    .await;
            } else {
                self.handle(message, &parts).await;
            }
        }
        // The running tools hold the other senders. A cancelled tool drops its
        // own, so the batch goes out without it.
        drop(parts);
        let answers = answers.clone();
        self.calls.spawn(async move {
            let mut batch = Vec::new();
            while let Some(part) = outcome.recv().await {
                batch.push(part);
            }
            // Notifications have no answer, not even an empty one.
            if !batch.is_empty() {
                let _ = answers.send(Value::Array(batch)).await;
            }
        });
    }

    /// Handle one message and send the answer, if it has one, to `answers`.
    async fn handle(&mut self, message: Value, answers: &mpsc::Sender<Value>) {
        let answer = match Incoming::from_value(message) {
            // Includes batches in the revisions that do not have them.
            None => jsonrpc::failure(Value::Null, INVALID_REQUEST, "Invalid request"),
            Some(Incoming::Response { .. }) => return,
            Some(Incoming::Notification { method, params }) => {
                if method == "notifications/cancelled" {
                    if let Some(call) = self.running.remove(&params["requestId"].to_string()) {
                        call.abort();
                    }
                }
                return;
            }
            Some(Incoming::Request { id, method, params }) => match method.as_str() {
                "initialize" => {
                    let version = negotiate(&params);
                    self.version = Some(version);
                    jsonrpc::success(id, self.service.describe(version))
                }
                _ if is_stateless(&method, &params) => {
                    if let Err(failure) = check_meta(&id, &params) {
                        failure
                    } else {
                        match method.as_str() {
                            "server/discover" => {
                                let result = self.service.discover();
                                jsonrpc::success(id, self.service.complete_list(result))
                            }
                            "tools/list" => {
                                let result = self.service.tools.clone();
                                jsonrpc::success(id, self.service.complete_list(result))
                            }
                            "tools/call" => return self.spawn_call(id, params, true, answers).await,
                            _ => not_found(id, &method),
                        }
                    }
                }
                "ping" => jsonrpc::success(id, json!({})),
                "tools/list" | "tools/call" if self.version.is_none() => {
                    jsonrpc::failure(id, INVALID_REQUEST, "initialize first")
                }
                "tools/list" => jsonrpc::success(id, self.service.tools.clone()),
                "tools/call" => return self.spawn_call(id, params, false, answers).await,
                _ => not_found(id, &method),
            },
        };
        // Fails only when writing has failed, which ends the server.
        let _ = answers.send(answer).await;
    }

    /// Run a tool in its own task, so that a slow one does not block `ping`,
    /// cancellation or other calls.
    async fn spawn_call(
        &mut self,
        id: Value,
        params: Value,
        stateless: bool,
        answers: &mpsc::Sender<Value>,
    ) {
        self.forget_finished();
        let key = id.to_string();
        if self.running.contains_key(&key) {
            let answer = jsonrpc::failure(id, INVALID_REQUEST, "duplicate in-flight request id");
            let _ = answers.send(answer).await;
            return;
        }
        let (service, answers, permits) = (
            self.service.clone(),
            answers.clone(),
            self.call_permits.clone(),
        );
        let call = self.calls.spawn(async move {
            let Ok(_permit) = permits.acquire_owned().await else {
                return;
            };
            let mut answer = service.call(id, params).await;
            drop(_permit);
            if let (true, Some(result)) = (stateless, answer.get_mut("result")) {
                service.complete(result);
            }
            let _ = answers.send(answer).await;
        });
        self.running.insert(key, call);
    }
}

fn not_found(id: Value, method: &str) -> Value {
    jsonrpc::failure(id, METHOD_NOT_FOUND, format!("Method not found: {method}"))
}

/// Whether a request follows the revision without `initialize`. Such a request
/// names its version itself. One that names an older version, which has no such
/// field, is treated like any other request of that version.
fn is_stateless(method: &str, params: &Value) -> bool {
    match params["_meta"].get(META_VERSION) {
        Some(Value::String(version)) => !PROTOCOL_VERSIONS.contains(&version.as_str()),
        Some(_) => true,
        None => method == "server/discover",
    }
}

/// Check what every stateless request must say about its client. The error is
/// the answer to send.
fn check_meta(id: &Value, params: &Value) -> std::result::Result<(), Value> {
    let meta = &params["_meta"];
    let invalid = |key: &str| {
        let message = format!("_meta needs {key:?}");
        Err(jsonrpc::failure(id.clone(), INVALID_PARAMS, message))
    };
    let Some(version) = meta[META_VERSION].as_str() else {
        return invalid(META_VERSION);
    };
    if version != STATELESS_VERSION {
        let mut failure = jsonrpc::failure(
            id.clone(),
            UNSUPPORTED_PROTOCOL_VERSION,
            "Unsupported protocol version",
        );
        failure["error"]["data"] = json!({"supported": supported_versions(), "requested": version});
        return Err(failure);
    }
    if !meta[META_CAPABILITIES].is_object() {
        return invalid(META_CAPABILITIES);
    }
    Ok(())
}

/// Every version that the server speaks, the newest first
fn supported_versions() -> Vec<&'static str> {
    let mut versions = vec![STATELESS_VERSION];
    versions.extend(PROTOCOL_VERSIONS);
    versions
}

/// The client's version if we speak it, else our newest.
fn negotiate(params: &Value) -> &'static str {
    PROTOCOL_VERSIONS
        .into_iter()
        .find(|version| params["protocolVersion"] == *version)
        .unwrap_or(PROTOCOL_VERSIONS[0])
}
