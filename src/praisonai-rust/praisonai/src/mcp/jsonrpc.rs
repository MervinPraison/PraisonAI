//! JSON-RPC 2.0 messages, shared by the client transports and the server.

use serde_json::{json, Value};
use tokio::io::{AsyncBufRead, AsyncBufReadExt};

use crate::error::{Error, Result};

/// The revisions that open with `initialize`, newest first.
pub(super) const PROTOCOL_VERSIONS: [&str; 4] =
    ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

/// The revision without `initialize`: every request names its version and the
/// client's capabilities in `_meta`, under the keys below.
pub(super) const STATELESS_VERSION: &str = "2026-07-28";
pub(super) const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
pub(super) const META_CAPABILITIES: &str = "io.modelcontextprotocol/clientCapabilities";
pub(super) const META_CLIENT: &str = "io.modelcontextprotocol/clientInfo";
pub(super) const META_SERVER: &str = "io.modelcontextprotocol/serverInfo";

/// The only revision in which several messages may come as one array.
pub(super) const BATCH_VERSION: &str = "2025-03-26";

/// Largest single message accepted from the other side, so that a broken peer
/// cannot use up all memory.
pub(super) const MAX_MESSAGE_BYTES: usize = 32 * 1024 * 1024;

pub(super) const PARSE_ERROR: i64 = -32700;
pub(super) const INVALID_REQUEST: i64 = -32600;
pub(super) const METHOD_NOT_FOUND: i64 = -32601;
pub(super) const INVALID_PARAMS: i64 = -32602;
pub(super) const UNSUPPORTED_PROTOCOL_VERSION: i64 = -32022;

/// An error object from the other side.
#[derive(Debug, Clone)]
pub(super) struct RpcError {
    pub code: i64,
    pub message: String,
    pub data: Value,
}

impl RpcError {
    fn from_value(value: &Value) -> Self {
        Self {
            code: value["code"].as_i64().unwrap_or_default(),
            message: value["message"]
                .as_str()
                .unwrap_or("no message")
                .chars()
                .take(1000)
                .collect(),
            data: value["data"].clone(),
        }
    }

    pub fn into_error(self, method: &str) -> Error {
        let Self {
            code,
            message,
            data,
        } = self;
        if code == UNSUPPORTED_PROTOCOL_VERSION {
            return Error::unsupported(format!(
                "the server speaks MCP {}, this client {}",
                data["supported"],
                PROTOCOL_VERSIONS.join(", ")
            ));
        }
        Error::tool(format!("{method} failed: {message} (code {code})"))
    }
}

/// A message from the other side.
#[derive(Debug)]
pub(super) enum Incoming {
    Response {
        id: Value,
        outcome: std::result::Result<Value, RpcError>,
    },
    Request {
        id: Value,
        method: String,
        params: Value,
    },
    Notification {
        method: String,
        params: Value,
    },
}

impl Incoming {
    /// `None` when the value is not a JSON-RPC message.
    pub fn from_value(mut value: Value) -> Option<Self> {
        let object = value.as_object_mut()?;
        let id = object.remove("id");
        let params = object.remove("params").unwrap_or(Value::Null);
        if let Some(Value::String(method)) = object.remove("method") {
            return Some(match id {
                Some(id) => Self::Request { id, method, params },
                None => Self::Notification { method, params },
            });
        }
        let outcome = match (object.remove("error"), object.remove("result")) {
            (Some(error), _) => Err(RpcError::from_value(&error)),
            (None, Some(result)) => Ok(result),
            (None, None) => return None,
        };
        Some(Self::Response {
            id: id.unwrap_or(Value::Null),
            outcome,
        })
    }

    /// Parse one payload. Revision 2025-03-26 allows a batch, hence the list.
    /// `None` when the payload is not JSON.
    pub fn parse(payload: &[u8]) -> Option<Vec<Self>> {
        Some(match serde_json::from_slice(payload).ok()? {
            Value::Array(items) => items.into_iter().filter_map(Self::from_value).collect(),
            value => Self::from_value(value).into_iter().collect(),
        })
    }
}

pub(super) fn request(id: u64, method: &str, params: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

pub(super) fn notification(method: &str, params: Value) -> Value {
    json!({"jsonrpc": "2.0", "method": method, "params": params})
}

pub(super) fn success(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

pub(super) fn failure(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
}

/// The client's answer to a request from the server. The client declares no
/// capabilities, so only `ping` has an answer.
pub(super) fn answer_server_request(id: Value, method: &str) -> Value {
    match method {
        "ping" => success(id, json!({})),
        _ => failure(id, METHOD_NOT_FOUND, format!("Method not found: {method}")),
    }
}

/// Read one line without its newline. `None` at the end of the stream; a last
/// line with no newline still counts.
pub(super) async fn read_line(reader: &mut (impl AsyncBufRead + Unpin)) -> Result<Option<Vec<u8>>> {
    let mut line = Vec::new();
    loop {
        let chunk = reader.fill_buf().await?;
        if chunk.is_empty() {
            return Ok((!line.is_empty()).then_some(line));
        }
        let newline = chunk.iter().position(|b| *b == b'\n');
        let end = newline.unwrap_or(chunk.len());
        if line.len() + end > MAX_MESSAGE_BYTES {
            return Err(Error::tool(format!(
                "message larger than {MAX_MESSAGE_BYTES} bytes"
            )));
        }
        line.extend(chunk.iter().take(end));
        reader.consume(newline.map_or(end, |n| n + 1));
        if newline.is_some() {
            return Ok(Some(line));
        }
    }
}

/// One message as a line. `Value` never prints a raw newline.
pub(super) fn to_line(message: &Value) -> Vec<u8> {
    let mut line = message.to_string().into_bytes();
    line.push(b'\n');
    line
}
