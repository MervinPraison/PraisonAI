//! Tool system for PraisonAI
//!
//! This module provides the tool abstraction for agents.
//! Tools are functions that agents can call to perform actions.
//!
//! # Example
//!
//! ```rust
//! use praisonai::{tool, ToolRegistry};
//!
//! #[tool(description = "Search the web")]
//! async fn search(query: String) -> String {
//!     format!("Results for: {}", query)
//! }
//!
//! # fn main() -> praisonai::Result<()> {
//! let mut registry = ToolRegistry::new();
//! registry.try_register(SearchTool)?;
//! # Ok(())
//! # }
//! ```

#[doc(hidden)]
pub mod macro_support;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;

use crate::error::{Error, Result};

/// Result of a tool execution
///
/// `success` decides which of the other fields counts: `value` when it is
/// `true`, `error` when it is `false`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResult {
    /// The tool name
    pub name: String,
    /// The result value (JSON)
    pub value: Value,
    /// Whether the execution was successful
    pub success: bool,
    /// Error message if failed
    pub error: Option<String>,
}

impl ToolResult {
    /// Create a successful result
    pub fn success(name: impl Into<String>, value: Value) -> Self {
        Self {
            name: name.into(),
            value,
            success: true,
            error: None,
        }
    }

    /// Create a failed result
    pub fn failure(name: impl Into<String>, error: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            value: Value::Null,
            success: false,
            error: Some(error.into()),
        }
    }
}

/// Trait for tools that can be used by agents
///
/// This trait defines the interface for tools. Tools can be created
/// using the `#[tool]` macro or by implementing this trait directly.
#[async_trait]
pub trait Tool: Send + Sync {
    /// Get the tool name
    fn name(&self) -> &str;

    /// Get the tool description
    fn description(&self) -> &str;

    /// Get the parameter schema as JSON Schema
    fn parameters_schema(&self) -> Value;

    /// Execute the tool with the given arguments
    ///
    /// Return `Err` when the tool failed. A value is always reported to the
    /// model as a success, whatever it says.
    async fn execute(&self, args: Value) -> Result<Value>;

    /// Get the tool definition for LLM function calling.
    ///
    /// [`ToolRegistry`] snapshots this definition when the tool is registered;
    /// re-register the tool if its description or parameter schema changes.
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name().to_string(),
            description: self.description().to_string(),
            parameters: self.parameters_schema(),
        }
    }
}

/// A shared tool is a tool, so one instance can serve several agents, and an
/// `Arc<dyn Tool>` can be registered like any other tool.
#[async_trait]
impl<T: Tool + ?Sized> Tool for Arc<T> {
    fn name(&self) -> &str {
        (**self).name()
    }

    fn description(&self) -> &str {
        (**self).description()
    }

    fn parameters_schema(&self) -> Value {
        (**self).parameters_schema()
    }

    async fn execute(&self, args: Value) -> Result<Value> {
        (**self).execute(args).await
    }

    // Forwarded too, or an override would be lost.
    fn definition(&self) -> ToolDefinition {
        (**self).definition()
    }
}

/// Check that providers will accept this tool name.
///
/// OpenAI allows `^[a-zA-Z0-9_-]{1,64}$` and rejects the whole request
/// otherwise, so a bad name is better reported when the agent is built.
pub fn validate_tool_name(name: &str) -> Result<()> {
    const MAX_LEN: usize = 64;
    let valid = (1..=MAX_LEN).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'));
    if valid {
        return Ok(());
    }
    Err(Error::config(format!(
        "invalid tool name {name:?}: use 1 to {MAX_LEN} ASCII letters, digits, `_` or `-`"
    )))
}

/// Tool definition for LLM function calling
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Tool name
    pub name: String,
    /// Tool description
    pub description: String,
    /// Parameter schema (JSON Schema)
    pub parameters: Value,
}

/// Registry for managing tools
///
/// Tools keep the order in which they were registered. Tool definitions lead
/// the prompt, so a changing order would defeat provider prompt caching.
#[derive(Default)]
pub struct ToolRegistry {
    // A linear scan: registries are small, and a model call dwarfs it.
    tools: Vec<(String, Arc<dyn Tool>)>,
    // Cached in registration order so the agent loop does not re-build and
    // clone every JSON Schema tree on each iteration.
    definitions_cache: Arc<[ToolDefinition]>,
}

impl ToolRegistry {
    /// Create a new empty registry
    pub fn new() -> Self {
        Self::default()
    }

    fn insert_arc(&mut self, tool: Arc<dyn Tool>, definition: ToolDefinition) {
        let name = tool.name().to_string();
        let mut defs = self.definitions_cache.to_vec();
        match self.tools.iter_mut().enumerate().find(|(_, (known, _))| *known == name) {
            Some((idx, (_, slot))) => {
                tracing::warn!(tool = %name, "replacing an already registered tool");
                *slot = tool;
                if let Some(def_slot) = defs.get_mut(idx) {
                    *def_slot = definition;
                }
            }
            None => {
                self.tools.push((name, tool));
                defs.push(definition);
            }
        }
        self.definitions_cache = Arc::from(defs);
    }

    /// Register a tool
    ///
    /// A tool with the same name is replaced and the new one takes its place in
    /// the order. The tool's [`Tool::definition`] is snapshotted at registration
    /// time; re-register to refresh it. Use [`try_register`](Self::try_register)
    /// to reject duplicates and names that providers refuse.
    pub fn register(&mut self, tool: impl Tool + 'static) {
        let definition = tool.definition();
        self.insert_arc(Arc::new(tool), definition);
    }

    /// Register an already-boxed tool without double-wrapping it in another `Arc`.
    pub(crate) fn try_register_arc(&mut self, tool: Arc<dyn Tool>) -> Result<()> {
        let name = tool.name();
        validate_tool_name(name)?;
        if self.has(name) {
            return Err(Error::config(format!(
                "a tool named {name:?} is already registered"
            )));
        }
        let definition = tool.definition();
        if definition.name != name {
            return Err(Error::config(format!(
                "tool {name:?} is defined to the model as {:?}, so its calls could not be routed",
                definition.name
            )));
        }
        if !definition.parameters.is_object() {
            return Err(Error::config(format!(
                "the parameter schema of tool {name:?} must be a JSON object"
            )));
        }
        self.insert_arc(tool, definition);
        Ok(())
    }

    /// Register a tool, failing on anything that would break later: a name that
    /// providers refuse, a name already taken, or a definition that does not
    /// match the tool. The tool's [`Tool::definition`] is snapshotted at
    /// registration time.
    pub fn try_register(&mut self, tool: impl Tool + 'static) -> Result<()> {
        self.try_register_arc(Arc::new(tool))
    }

    /// Get a tool by name
    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools
            .iter()
            .find(|(known, _)| known == name)
            .map(|(_, tool)| tool.clone())
    }

    /// Check if a tool exists
    pub fn has(&self, name: &str) -> bool {
        self.tools.iter().any(|(known, _)| known == name)
    }

    /// List all tool names, in registration order
    pub fn list(&self) -> Vec<&str> {
        self.tools.iter().map(|(name, _)| name.as_str()).collect()
    }

    /// Get all cached tool definitions, in registration order.
    pub fn definitions(&self) -> Vec<ToolDefinition> {
        self.definitions_cache.to_vec()
    }

    /// Borrow a shared snapshot of all tool definitions without cloning schemas.
    pub(crate) fn definitions_shared(&self) -> Arc<[ToolDefinition]> {
        Arc::clone(&self.definitions_cache)
    }

    /// Execute a tool by name
    ///
    /// A tool that fails gives `Ok` with `success: false`, so the
    /// model can be told. `Err` means there is no such tool.
    pub async fn execute(&self, name: &str, args: Value) -> Result<ToolResult> {
        match self.get(name) {
            Some(tool) => match tool.execute(args).await {
                Ok(value) => Ok(ToolResult::success(name, value)),
                Err(e) => Ok(ToolResult::failure(name, e.to_string())),
            },
            None => Err(Error::tool(format!("Tool not found: {}", name))),
        }
    }

    /// Get the number of registered tools
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Check if the registry is empty
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }
}

impl std::fmt::Debug for ToolRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolRegistry")
            .field("tools", &self.list())
            .finish()
    }
}

/// A simple function-based tool
pub struct FunctionTool<F, Fut>
where
    F: Fn(Value) -> Fut + Send + Sync,
    Fut: std::future::Future<Output = Result<Value>> + Send,
{
    name: String,
    description: String,
    parameters: Value,
    func: F,
}

impl<F, Fut> FunctionTool<F, Fut>
where
    F: Fn(Value) -> Fut + Send + Sync,
    Fut: std::future::Future<Output = Result<Value>> + Send,
{
    /// Create a new function tool
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Value,
        func: F,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
            func,
        }
    }
}

#[async_trait]
impl<F, Fut> Tool for FunctionTool<F, Fut>
where
    F: Fn(Value) -> Fut + Send + Sync,
    Fut: std::future::Future<Output = Result<Value>> + Send,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters_schema(&self) -> Value {
        self.parameters.clone()
    }

    async fn execute(&self, args: Value) -> Result<Value> {
        (self.func)(args).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_result_success() {
        let result = ToolResult::success("test", serde_json::json!("hello"));
        assert!(result.success);
        assert_eq!(result.name, "test");
        assert!(result.error.is_none());
    }

    #[test]
    fn test_tool_result_failure() {
        let result = ToolResult::failure("test", "something went wrong");
        assert!(!result.success);
        assert_eq!(result.error, Some("something went wrong".to_string()));
    }

    #[test]
    fn test_tool_registry() {
        let registry = ToolRegistry::new();
        assert!(registry.is_empty());
        assert_eq!(registry.len(), 0);
    }

    fn echo(name: &str, reply: &'static str) -> impl Tool {
        FunctionTool::new(
            name,
            "Echo",
            serde_json::json!({"type": "object"}),
            move |_| async move { Ok(Value::from(reply)) },
        )
    }

    #[tokio::test]
    async fn registry_keeps_order_and_replaces_in_place() {
        let names = ["zeta", "alpha", "mid", "beta", "omega", "gamma"];
        let mut registry = ToolRegistry::new();
        for name in names {
            registry.register(echo(name, "old"));
        }
        registry.register(echo("mid", "new"));

        assert_eq!(registry.list(), names);
        let defined: Vec<_> = registry.definitions().into_iter().map(|d| d.name).collect();
        assert_eq!(defined, names);
        assert_eq!(registry.len(), names.len());
        let result = registry.execute("mid", Value::Null).await.unwrap();
        assert_eq!(result.value, "new");
    }

    #[test]
    fn try_register_rejects_what_would_fail_later() {
        let mut registry = ToolRegistry::new();
        registry.try_register(echo("ok-name_1", "a")).unwrap();

        assert!(registry.try_register(echo("ok-name_1", "b")).is_err());
        for bad in ["", "web search", "fs.read", "søk", &"a".repeat(65)] {
            assert!(registry.try_register(echo(bad, "x")).is_err(), "{bad:?}");
        }
        let no_schema = FunctionTool::new("t", "d", Value::Null, |v| async move { Ok(v) });
        assert!(registry.try_register(no_schema).is_err());
        assert!(registry.try_register(echo(&"a".repeat(64), "x")).is_ok());
        assert_eq!(registry.len(), 2);
    }

    struct Renamed;

    #[async_trait]
    impl Tool for Renamed {
        fn name(&self) -> &str {
            "internal"
        }
        fn description(&self) -> &str {
            ""
        }
        fn parameters_schema(&self) -> Value {
            serde_json::json!({})
        }
        async fn execute(&self, args: Value) -> Result<Value> {
            Ok(args)
        }
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: "public".to_string(),
                description: String::new(),
                parameters: self.parameters_schema(),
            }
        }
    }

    #[test]
    fn shared_tool_registers_and_keeps_its_definition() {
        let shared: Arc<dyn Tool> = Arc::new(echo("shared", "x"));
        let mut first = ToolRegistry::new();
        let mut second = ToolRegistry::new();
        first.try_register(shared.clone()).unwrap();
        second.register(shared);
        assert!(first.has("shared") && second.has("shared"));

        let renamed: Arc<dyn Tool> = Arc::new(Renamed);
        assert_eq!(Tool::definition(&renamed).name, "public");
        let error = first.try_register(renamed).unwrap_err();
        assert!(error.to_string().contains("routed"), "{error}");
    }

    #[tokio::test]
    async fn failing_tool_is_a_failed_result_and_unknown_tool_is_an_error() {
        let mut registry = ToolRegistry::new();
        registry.register(FunctionTool::new(
            "boom",
            "Fail",
            serde_json::json!({}),
            |_| async { Err(Error::tool("no disk")) },
        ));

        let result = registry.execute("boom", Value::Null).await.unwrap();
        assert!(!result.success);
        assert!(result.error.unwrap().contains("no disk"));
        assert!(registry.execute("missing", Value::Null).await.is_err());
    }

    #[test]
    fn try_register_arc_avoids_double_boxing_and_caches_definitions() {
        let shared: Arc<dyn Tool> = Arc::new(FunctionTool::new(
            "shared",
            "v1",
            serde_json::json!({"type": "object"}),
            |v| async move { Ok(v) },
        ));
        let mut registry = ToolRegistry::new();
        registry.try_register_arc(Arc::clone(&shared)).unwrap();

        let stored = registry.get("shared").unwrap();
        assert!(Arc::ptr_eq(&shared, &stored));

        let snap1 = registry.definitions_shared();
        let snap2 = registry.definitions_shared();
        assert!(Arc::ptr_eq(&snap1, &snap2));
        assert_eq!(snap1.len(), 1);
        assert_eq!(snap1[0].description, "v1");

        // Replacing invalidates the cached snapshot and updates the description.
        registry.register(FunctionTool::new(
            "shared",
            "v2",
            serde_json::json!({"type": "object"}),
            |v| async move { Ok(v) },
        ));
        let snap3 = registry.definitions_shared();
        assert!(!Arc::ptr_eq(&snap1, &snap3));
        assert_eq!(snap3.len(), 1);
        assert_eq!(snap3[0].description, "v2");
    }
}
