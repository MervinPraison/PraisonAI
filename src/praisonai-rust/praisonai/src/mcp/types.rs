//! The data an MCP server exchanges with its client.
//!
//! The serde aliases accept the protocol's camelCase names, so the same types
//! read both our own serialized form and what a server sends.

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use crate::error::{Error, Result};

fn empty_schema() -> Value {
    serde_json::json!({"type": "object", "properties": {}})
}

/// Some servers send `null` for a field they leave empty.
fn null_as_default<'de, D, T>(deserializer: D) -> std::result::Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::deserialize(deserializer)?.unwrap_or_default())
}

// =============================================================================
// MCP TOOL
// =============================================================================

/// An MCP tool definition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MCPTool {
    /// Tool name
    pub name: String,
    /// Tool description
    #[serde(default, deserialize_with = "null_as_default")]
    pub description: String,
    /// Input schema (JSON Schema)
    #[serde(alias = "inputSchema", default = "empty_schema")]
    pub input_schema: Value,
}

impl MCPTool {
    /// Create a new MCP tool
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            input_schema: empty_schema(),
        }
    }

    /// Set input schema
    pub fn input_schema(mut self, schema: Value) -> Self {
        self.input_schema = schema;
        self
    }
}

// =============================================================================
// MCP CALL
// =============================================================================

/// An MCP tool call request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MCPCall {
    /// Tool name
    pub name: String,
    /// Tool arguments
    pub arguments: Value,
    /// Call ID
    pub id: String,
}

impl MCPCall {
    /// Create a new MCP call
    pub fn new(name: impl Into<String>, arguments: Value) -> Self {
        Self {
            name: name.into(),
            arguments,
            id: uuid::Uuid::new_v4().to_string(),
        }
    }
}

/// Result of an MCP tool call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MCPCallResult {
    /// Call ID
    pub id: String,
    /// Result content
    pub content: Vec<MCPContent>,
    /// Whether the tool reported a failure
    pub is_error: bool,
}

impl MCPCallResult {
    pub(super) fn from_wire(id: String, mut result: Value) -> Result<Self> {
        let mut content = match result["content"].take() {
            Value::Array(items) => items.into_iter().map(MCPContent::from_wire).collect(),
            Value::Null => Vec::new(),
            _ => return Err(Error::tool("tools/call: unusable answer")),
        };
        // Servers should repeat structured output as text, but not all do.
        if content.is_empty() && !result["structuredContent"].is_null() {
            content.push(MCPContent::text(result["structuredContent"].to_string()));
        }
        Ok(Self {
            id,
            content,
            is_error: result["isError"].as_bool().unwrap_or(false),
        })
    }

    /// All content as text. Images appear as a short note.
    pub fn text(&self) -> String {
        let parts: Vec<_> = self.content.iter().map(MCPContent::to_text).collect();
        parts.join("\n")
    }
}

/// MCP content types.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MCPContent {
    /// Text content
    Text { text: String },
    /// Image content
    Image { data: String, mime_type: String },
    /// Resource content
    Resource { uri: String, text: Option<String> },
}

impl MCPContent {
    /// Create text content
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    /// Create image content
    pub fn image(data: impl Into<String>, mime_type: impl Into<String>) -> Self {
        Self::Image {
            data: data.into(),
            mime_type: mime_type.into(),
        }
    }

    /// Read one content block. A kind with no variant here becomes a text note,
    /// so that nothing disappears without a trace.
    pub(super) fn from_wire(mut block: Value) -> Self {
        let string = |value: &Value| value.as_str().map(str::to_string);
        match block["type"].as_str() {
            Some("text") => Self::text(string(&block["text"]).unwrap_or_default()),
            Some("image") => Self::Image {
                data: string(&block["data"]).unwrap_or_default(),
                mime_type: string(&block["mimeType"]).unwrap_or_default(),
            },
            Some("resource") => Self::from_resource(block["resource"].take()),
            Some("resource_link") => Self::Resource {
                uri: string(&block["uri"]).unwrap_or_default(),
                text: None,
            },
            other => Self::text(format!(
                "[{} content is not supported]",
                other.unwrap_or("untyped")
            )),
        }
    }

    pub(super) fn from_resource(resource: Value) -> Self {
        let uri = resource["uri"].as_str().unwrap_or_default().to_string();
        let mime_type = resource["mimeType"].as_str().unwrap_or("unknown type");
        match (resource["text"].as_str(), resource["blob"].as_str()) {
            (Some(text), _) => Self::Resource {
                uri,
                text: Some(text.to_string()),
            },
            (None, Some(data)) if mime_type.starts_with("image/") => Self::image(data, mime_type),
            (None, Some(_)) => Self::text(format!(
                "[binary resource {uri} ({mime_type}) is not supported]"
            )),
            (None, None) => Self::Resource { uri, text: None },
        }
    }

    pub(super) fn to_text(&self) -> String {
        match self {
            Self::Text { text } => text.clone(),
            Self::Image { mime_type, data } => {
                format!("[image {mime_type}, {} base64 characters]", data.len())
            }
            Self::Resource { uri, text } => {
                text.clone().unwrap_or_else(|| format!("[resource {uri}]"))
            }
        }
    }
}

// =============================================================================
// MCP RESOURCE
// =============================================================================

/// An MCP resource.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MCPResource {
    /// Resource URI
    pub uri: String,
    /// Resource name
    pub name: String,
    /// Resource description
    pub description: Option<String>,
    /// MIME type
    #[serde(alias = "mimeType")]
    pub mime_type: Option<String>,
}

impl MCPResource {
    /// Create a new resource
    pub fn new(uri: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            uri: uri.into(),
            name: name.into(),
            description: None,
            mime_type: None,
        }
    }
}

// =============================================================================
// MCP PROMPT
// =============================================================================

/// An MCP prompt template.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MCPPrompt {
    /// Prompt name
    pub name: String,
    /// Prompt description
    pub description: Option<String>,
    /// Prompt arguments
    #[serde(default, deserialize_with = "null_as_default")]
    pub arguments: Vec<MCPPromptArgument>,
}

/// An MCP prompt argument.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MCPPromptArgument {
    /// Argument name
    pub name: String,
    /// Argument description
    pub description: Option<String>,
    /// Whether the argument is required
    #[serde(default)]
    pub required: bool,
}
