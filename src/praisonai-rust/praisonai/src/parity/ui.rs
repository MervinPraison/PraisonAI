//! UI Protocols - A2A and AGUI implementations
//!
//! Provides Agent-to-Agent (A2A) and AG-UI protocol interfaces
//! for exposing PraisonAI agents via standard protocols.
//!
//! These are the types only. Nothing here listens on a port or runs an agent:
//! serve them with a web framework of your choice. JSON follows A2A 0.3 and
//! AG-UI.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// =============================================================================
// A2A Protocol Types
// =============================================================================

/// A2A Task State enum. Written as in A2A 0.3; the names of 1.0 are read too.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum A2ATaskState {
    /// Task is pending
    #[serde(rename = "submitted", alias = "pending", alias = "TASK_STATE_SUBMITTED")]
    Pending,
    /// Task is running
    #[serde(rename = "working", alias = "running", alias = "TASK_STATE_WORKING")]
    Running,
    /// Task completed successfully
    #[serde(alias = "TASK_STATE_COMPLETED")]
    Completed,
    /// Task failed
    #[serde(alias = "TASK_STATE_FAILED")]
    Failed,
    /// Task was cancelled
    #[serde(rename = "canceled", alias = "cancelled", alias = "TASK_STATE_CANCELED")]
    Cancelled,
    /// The agent refused the task
    #[serde(alias = "TASK_STATE_REJECTED")]
    Rejected,
    /// The agent waits for more input
    #[serde(alias = "input_required", alias = "TASK_STATE_INPUT_REQUIRED")]
    InputRequired,
    /// The agent waits for the client to authenticate
    #[serde(alias = "auth_required", alias = "TASK_STATE_AUTH_REQUIRED")]
    AuthRequired,
    /// Any other state
    #[serde(other)]
    Unknown,
}

impl Default for A2ATaskState {
    fn default() -> Self {
        Self::Pending
    }
}

/// A2A Agent Skill definition
///
/// In JSON it also has the required `id`, made from the name, and `tags`, which
/// are empty. Those of other agents' skills are not kept.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(into = "SkillJson", from = "SkillJson")]
pub struct A2AAgentSkill {
    /// Skill name
    pub name: String,
    /// Skill description
    pub description: String,
    /// Input schema (JSON Schema). Not part of A2A.
    pub input_schema: Option<serde_json::Value>,
    /// Output schema (JSON Schema). Not part of A2A.
    pub output_schema: Option<serde_json::Value>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SkillJson {
    #[serde(default)]
    id: String,
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none", alias = "input_schema")]
    input_schema: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none", alias = "output_schema")]
    output_schema: Option<serde_json::Value>,
}

impl From<A2AAgentSkill> for SkillJson {
    fn from(skill: A2AAgentSkill) -> Self {
        Self {
            id: skill.name.to_lowercase().split_whitespace().collect::<Vec<_>>().join("-"),
            name: skill.name,
            description: skill.description,
            tags: Vec::new(),
            input_schema: skill.input_schema,
            output_schema: skill.output_schema,
        }
    }
}

impl From<SkillJson> for A2AAgentSkill {
    fn from(json: SkillJson) -> Self {
        Self {
            name: json.name,
            description: json.description,
            input_schema: json.input_schema,
            output_schema: json.output_schema,
        }
    }
}

/// A2A Agent Capabilities
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct A2AAgentCapabilities {
    /// Whether the agent supports streaming
    pub streaming: bool,
    /// Whether the agent supports push notifications
    #[serde(alias = "push_notifications")]
    pub push_notifications: bool,
    /// Whether the agent reports a task's earlier states
    #[serde(rename = "stateTransitionHistory", alias = "state_transfer")]
    pub state_transfer: bool,
}

/// A2A Agent Card - Discovery information for an agent
///
/// In JSON it also has the other required fields: `protocolVersion`,
/// `preferredTransport` (JSON-RPC) and the default input and output modes
/// (plain text).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(into = "CardJson", from = "CardJson")]
pub struct A2AAgentCard {
    /// Agent name
    pub name: String,
    /// Agent description
    pub description: String,
    /// Agent URL
    pub url: String,
    /// Agent version
    pub version: String,
    /// Agent capabilities
    pub capabilities: A2AAgentCapabilities,
    /// Agent skills
    pub skills: Vec<A2AAgentSkill>,
    /// Additional metadata. Not part of A2A, so left out of JSON when empty.
    pub metadata: HashMap<String, serde_json::Value>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CardJson {
    #[serde(default)]
    protocol_version: String,
    name: String,
    #[serde(default)]
    description: String,
    url: String,
    version: String,
    #[serde(default)]
    preferred_transport: String,
    #[serde(default)]
    capabilities: A2AAgentCapabilities,
    #[serde(default)]
    default_input_modes: Vec<String>,
    #[serde(default)]
    default_output_modes: Vec<String>,
    #[serde(default)]
    skills: Vec<A2AAgentSkill>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    metadata: HashMap<String, serde_json::Value>,
}

impl From<A2AAgentCard> for CardJson {
    fn from(card: A2AAgentCard) -> Self {
        let text = || vec!["text/plain".to_string()];
        Self {
            protocol_version: "0.3.0".to_string(),
            name: card.name,
            description: card.description,
            url: card.url,
            version: card.version,
            preferred_transport: "JSONRPC".to_string(),
            capabilities: card.capabilities,
            default_input_modes: text(),
            default_output_modes: text(),
            skills: card.skills,
            metadata: card.metadata,
        }
    }
}

impl From<CardJson> for A2AAgentCard {
    fn from(json: CardJson) -> Self {
        Self {
            name: json.name,
            description: json.description,
            url: json.url,
            version: json.version,
            capabilities: json.capabilities,
            skills: json.skills,
            metadata: json.metadata,
        }
    }
}

impl A2AAgentCard {
    /// Create a new A2A Agent Card
    pub fn new(name: impl Into<String>, description: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            url: url.into(),
            version: "1.0.0".to_string(),
            capabilities: A2AAgentCapabilities::default(),
            skills: Vec::new(),
            metadata: HashMap::new(),
        }
    }

    /// Set version
    pub fn version(mut self, version: impl Into<String>) -> Self {
        self.version = version.into();
        self
    }

    /// Enable streaming
    pub fn with_streaming(mut self) -> Self {
        self.capabilities.streaming = true;
        self
    }

    /// Add a skill
    pub fn skill(mut self, skill: A2AAgentSkill) -> Self {
        self.skills.push(skill);
        self
    }
}

/// A task as this crate describes it.
///
/// Not the A2A `Task` object, which has `contextId`, `kind`, `status`, `history`
/// and `artifacts`: build that one from it before sending it to a client.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct A2ATask {
    /// Task ID
    pub id: String,
    /// Task state
    pub state: A2ATaskState,
    /// Input message
    pub input: String,
    /// Output message (if completed)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    /// Error message (if failed)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Task metadata
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
}

/// A2A Interface for PraisonAI Agents
///
/// Exposes a PraisonAI Agent via the A2A (Agent2Agent) protocol,
/// enabling agent-to-agent communication with other A2A-compatible systems.
#[derive(Debug, Clone)]
pub struct A2A {
    /// Agent name
    pub name: String,
    /// Agent description
    pub description: String,
    /// A2A endpoint URL
    pub url: String,
    /// Version string
    pub version: String,
    /// URL prefix for router
    pub prefix: String,
    /// OpenAPI tags
    pub tags: Vec<String>,
    /// Agent card cache
    agent_card: Option<A2AAgentCard>,
}

impl A2A {
    /// Create a new A2A interface
    pub fn new(name: impl Into<String>, url: impl Into<String>) -> Self {
        let name = name.into();
        Self {
            description: format!("{} via A2A", &name),
            name,
            url: url.into(),
            version: "1.0.0".to_string(),
            prefix: String::new(),
            tags: vec!["A2A".to_string()],
            agent_card: None,
        }
    }

    /// Set description
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    /// Set version
    pub fn version(mut self, version: impl Into<String>) -> Self {
        self.version = version.into();
        self
    }

    /// Set URL prefix, for your own routes: it is in no card and no event.
    pub fn prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Get the Agent Card for this A2A instance. It announces streaming, so the
    /// server that you put behind `url` has to support `message/stream`.
    pub fn get_agent_card(&self) -> A2AAgentCard {
        A2AAgentCard::new(&self.name, &self.description, &self.url)
            .version(&self.version)
            .with_streaming()
    }

    /// Get status
    ///
    /// Always `ok`: it describes this value, not a running server.
    pub fn get_status(&self) -> HashMap<String, String> {
        let mut status = HashMap::new();
        status.insert("status".to_string(), "ok".to_string());
        status.insert("name".to_string(), self.name.clone());
        status.insert("version".to_string(), self.version.clone());
        status
    }
}

// =============================================================================
// AGUI Protocol Types
// =============================================================================

/// AGUI Message Role
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AGUIRole {
    User,
    Assistant,
    System,
    Tool,
    Developer,
    Activity,
    Reasoning,
}

/// AGUI Message, as a client sends it in the run input
///
/// Only these fields are kept: the message ID and tool calls are not.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AGUIMessage {
    /// Message role
    pub role: AGUIRole,
    /// Message content. Text parts are joined; the content of an activity is
    /// its JSON; an assistant message that only calls tools has none.
    #[serde(default, deserialize_with = "text_content")]
    pub content: String,
    /// Optional name
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// The text of a message. Other content, such as an image, is an error rather
/// than silently lost.
fn text_content<'de, D: serde::Deserializer<'de>>(input: D) -> Result<String, D::Error> {
    use serde_json::Value;
    match Value::deserialize(input)? {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text),
        activity @ Value::Object(_) => Ok(activity.to_string()),
        Value::Array(parts) => parts
            .iter()
            .map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Option<String>>()
            .ok_or_else(|| serde::de::Error::custom("only text content is supported")),
        _ => Err(serde::de::Error::custom("content must be text")),
    }
}

/// AGUI Run Input
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AGUIRunInput {
    /// Run ID
    #[serde(skip_serializing_if = "Option::is_none", alias = "run_id")]
    pub run_id: Option<String>,
    /// Thread ID
    #[serde(skip_serializing_if = "Option::is_none", alias = "thread_id")]
    pub thread_id: Option<String>,
    /// Messages
    #[serde(default)]
    pub messages: Vec<AGUIMessage>,
    /// State
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<serde_json::Value>,
    /// Forwarded properties
    #[serde(skip_serializing_if = "Option::is_none", alias = "forwarded_props")]
    pub forwarded_props: Option<serde_json::Value>,
}

/// AGUI Event Type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum AGUIEventType {
    /// Run started
    RunStarted,
    /// Run finished
    RunFinished,
    /// Run error
    RunError,
    /// Text delta. A chunk, which needs no start and end events around it.
    #[serde(rename = "TEXT_MESSAGE_CHUNK")]
    TextDelta,
    /// Tool call started
    #[serde(rename = "TOOL_CALL_START")]
    ToolCallStarted,
    /// Tool call finished
    #[serde(rename = "TOOL_CALL_END")]
    ToolCallFinished,
}

/// AGUI Base Event
///
/// The other fields of the event, under their protocol names, are in `data`.
/// That has to be a map, or serializing fails.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AGUIEvent {
    /// Event type
    #[serde(rename = "type")]
    pub event_type: AGUIEventType,
    /// Event data
    #[serde(flatten)]
    pub data: Option<serde_json::Value>,
    /// Run ID
    #[serde(rename = "runId", skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
}

impl AGUIEvent {
    fn new(event_type: AGUIEventType, run_id: String, data: serde_json::Value) -> Self {
        Self {
            event_type,
            data: Some(data),
            run_id: Some(run_id),
        }
    }

    /// Set another field of the event, e.g.
    /// `AGUIEvent::run_started(run).with("threadId", thread)`
    pub fn with(mut self, field: impl Into<String>, value: impl Into<serde_json::Value>) -> Self {
        let (field, value) = (field.into(), value.into());
        // It has a field of its own, and JSON must not hold a name twice.
        if field == "runId" {
            self.run_id = match value {
                serde_json::Value::Null => None,
                serde_json::Value::String(run_id) => Some(run_id),
                other => Some(other.to_string()),
            };
            // An event that was built by hand may have it there.
            if let Some(serde_json::Value::Object(fields)) = &mut self.data {
                fields.remove("runId");
            }
            return self;
        }
        let mut fields = match self.data.take() {
            Some(serde_json::Value::Object(fields)) => fields,
            _ => serde_json::Map::new(),
        };
        fields.insert(field, value);
        self.data = Some(serde_json::Value::Object(fields));
        self
    }

    /// Create a run started event
    ///
    /// The run ID is also used as the required `threadId`. For a conversation
    /// of several runs, set its own with [`with`](Self::with).
    pub fn run_started(run_id: impl Into<String>) -> Self {
        let run_id = run_id.into();
        let data = serde_json::json!({ "threadId": run_id });
        Self::new(AGUIEventType::RunStarted, run_id, data)
    }

    /// Create a run finished event. For `threadId` see
    /// [`run_started`](Self::run_started).
    pub fn run_finished(run_id: impl Into<String>) -> Self {
        let run_id = run_id.into();
        let data = serde_json::json!({ "threadId": run_id });
        Self::new(AGUIEventType::RunFinished, run_id, data)
    }

    /// Create a run error event
    pub fn run_error(run_id: impl Into<String>, error: impl Into<String>) -> Self {
        let data = serde_json::json!({ "message": error.into() });
        Self::new(AGUIEventType::RunError, run_id.into(), data)
    }

    /// Create a text delta event
    ///
    /// The run ID is also used as the `messageId`. When a run writes several
    /// messages, give each its own with [`with`](Self::with).
    pub fn text_delta(run_id: impl Into<String>, delta: impl Into<String>) -> Self {
        let run_id = run_id.into();
        let data = serde_json::json!({ "messageId": run_id, "delta": delta.into() });
        Self::new(AGUIEventType::TextDelta, run_id, data)
    }
}

/// AG-UI Interface for PraisonAI Agents
///
/// Exposes a PraisonAI Agent via the AG-UI protocol,
/// enabling integration with CopilotKit and other AG-UI compatible frontends.
#[derive(Debug, Clone)]
pub struct AGUI {
    /// Agent name
    pub name: String,
    /// Agent description
    pub description: String,
    /// URL prefix for router
    pub prefix: String,
    /// OpenAPI tags
    pub tags: Vec<String>,
}

impl AGUI {
    /// Create a new AGUI interface
    pub fn new(name: impl Into<String>) -> Self {
        let name = name.into();
        Self {
            description: format!("{} via AG-UI", &name),
            name,
            prefix: String::new(),
            tags: vec!["AGUI".to_string()],
        }
    }

    /// Set description
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    /// Set URL prefix, for your own routes: it is in no card and no event.
    pub fn prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Get status
    ///
    /// Always `available`: it describes this value, not a running server.
    pub fn get_status(&self) -> HashMap<String, String> {
        let mut status = HashMap::new();
        status.insert("status".to_string(), "available".to_string());
        status.insert("name".to_string(), self.name.clone());
        status
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_a2a_creation() {
        let a2a = A2A::new("TestAgent", "http://localhost:8000/a2a")
            .description("Test agent description")
            .version("2.0.0");

        assert_eq!(a2a.name, "TestAgent");
        assert_eq!(a2a.url, "http://localhost:8000/a2a");
        assert_eq!(a2a.version, "2.0.0");
    }

    #[test]
    fn test_a2a_agent_card() {
        let a2a = A2A::new("TestAgent", "http://localhost:8000/a2a");
        let card = a2a.get_agent_card();

        assert_eq!(card.name, "TestAgent");
        assert!(card.capabilities.streaming);
    }

    #[test]
    fn test_agui_creation() {
        let agui = AGUI::new("TestAgent")
            .description("Test description")
            .prefix("/api/v1");

        assert_eq!(agui.name, "TestAgent");
        assert_eq!(agui.prefix, "/api/v1");
    }

    #[test]
    fn test_agui_events() {
        let event = AGUIEvent::run_started("run-123");
        assert_eq!(event.event_type, AGUIEventType::RunStarted);
        assert_eq!(event.run_id, Some("run-123".to_string()));

        let text = serde_json::to_string(&event.clone().with("runId", "run-9")).unwrap();
        assert_eq!(text.matches("runId").count(), 1, "{text}");
        assert!(text.contains("run-9"), "{text}");

        let by_hand = AGUIEvent {
            event_type: AGUIEventType::RunStarted,
            data: Some(serde_json::json!({"runId": "old", "threadId": "t"})),
            run_id: None,
        };
        let text = serde_json::to_string(&by_hand.with("runId", "run-9")).unwrap();
        assert_eq!(text.matches("runId").count(), 1, "{text}");
        assert!(text.contains("run-9") && text.contains("threadId"), "{text}");

        let in_thread = serde_json::json!(event.with("threadId", "t"));
        assert_eq!(in_thread["threadId"], "t");
        let back: AGUIEvent = serde_json::from_value(in_thread).unwrap();
        assert_eq!(back.run_id.as_deref(), Some("run-123"));

        let error_event = AGUIEvent::run_error("run-123", "Something went wrong");
        assert_eq!(error_event.event_type, AGUIEventType::RunError);
    }

    #[test]
    fn images_in_a_message_are_refused() {
        let message = serde_json::json!({"role": "user", "content": [{"type": "image", "source": {}}]});
        assert!(serde_json::from_value::<AGUIMessage>(message).is_err());
    }

    /// A finished task of an A2A 1.0 agent must not read as `Unknown`.
    #[test]
    fn task_states_of_a2a_1_are_understood() {
        use A2ATaskState::*;
        for (name, state) in [
            ("SUBMITTED", Pending),
            ("WORKING", Running),
            ("COMPLETED", Completed),
            ("FAILED", Failed),
            ("CANCELED", Cancelled),
            ("REJECTED", Rejected),
            ("INPUT_REQUIRED", InputRequired),
            ("AUTH_REQUIRED", AuthRequired),
            ("UNSPECIFIED", Unknown),
        ] {
            let json = serde_json::json!(format!("TASK_STATE_{name}"));
            assert_eq!(serde_json::from_value::<A2ATaskState>(json).unwrap(), state, "{name}");
        }
        assert_eq!(serde_json::json!(Completed), "completed");
    }

    #[test]
    fn test_a2a_task_state() {
        assert_eq!(A2ATaskState::default(), A2ATaskState::Pending);
    }
}
