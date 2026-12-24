//! Telemetry Functions
//!
//! Provides telemetry management functions matching Python SDK:
//! - get_telemetry, enable_telemetry, disable_telemetry
//! - enable_performance_mode, disable_performance_mode
//! - cleanup_telemetry_resources
//! - MinimalTelemetry
//!
//! Events stay in this process: they go to [`crate::telemetry::get_collector`],
//! which keeps the newest ones in memory. Nothing is sent anywhere.
//!
//! Environment variables can switch telemetry off, see
//! [`crate::telemetry::is_opted_out`], and [`enable_telemetry`] cannot override
//! them.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use crate::telemetry::{get_collector, is_opted_out, TelemetryEvent, TelemetryEventType};

// =============================================================================
// Global State
// =============================================================================

static TELEMETRY_ENABLED: AtomicBool = AtomicBool::new(true);
static PERFORMANCE_MODE: AtomicBool = AtomicBool::new(false);
static TELEMETRY_INSTANCE: OnceLock<MinimalTelemetry> = OnceLock::new();

// =============================================================================
// Telemetry Types
// =============================================================================

/// Minimal telemetry implementation
///
/// Provides basic telemetry functionality with minimal overhead.
/// When performance mode is enabled, telemetry operations are no-ops.
#[derive(Debug, Clone)]
pub struct MinimalTelemetry {
    /// Whether telemetry is enabled
    enabled: bool,
    /// Session ID for correlation
    session_id: String,
    /// User ID (optional)
    user_id: Option<String>,
    /// Additional properties
    properties: std::collections::HashMap<String, serde_json::Value>,
}

impl Default for MinimalTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl MinimalTelemetry {
    /// Create a new minimal telemetry instance
    pub fn new() -> Self {
        Self {
            enabled: true,
            session_id: uuid::Uuid::new_v4().to_string(),
            user_id: None,
            properties: std::collections::HashMap::new(),
        }
    }

    /// Create with specific session ID
    pub fn with_session_id(session_id: impl Into<String>) -> Self {
        Self {
            enabled: true,
            session_id: session_id.into(),
            user_id: None,
            properties: std::collections::HashMap::new(),
        }
    }

    /// Set user ID
    pub fn set_user_id(&mut self, user_id: impl Into<String>) {
        self.user_id = Some(user_id.into());
    }

    /// Get session ID
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Get user ID
    pub fn user_id(&self) -> Option<&str> {
        self.user_id.as_deref()
    }

    /// Check if telemetry is enabled
    pub fn is_enabled(&self) -> bool {
        self.enabled && is_telemetry_enabled()
    }

    /// Enable telemetry
    pub fn enable(&mut self) {
        self.enabled = true;
    }

    /// Disable telemetry
    pub fn disable(&mut self) {
        self.enabled = false;
    }

    /// Set a property
    pub fn set_property(&mut self, key: impl Into<String>, value: serde_json::Value) {
        self.properties.insert(key.into(), value);
    }

    /// Get a property
    pub fn get_property(&self, key: &str) -> Option<&serde_json::Value> {
        self.properties.get(key)
    }

    /// Track an event (no-op if disabled or in performance mode)
    pub fn track_event(&self, event_name: &str, properties: Option<&serde_json::Value>) {
        if !self.is_enabled() || PERFORMANCE_MODE.load(Ordering::Relaxed) {
            return;
        }

        let event_type = match event_name {
            "agent_start" => TelemetryEventType::AgentStart,
            "agent_complete" => TelemetryEventType::AgentEnd,
            "tool_execution" => TelemetryEventType::ToolCall,
            "llm_call" => TelemetryEventType::LlmResponse,
            "error" => TelemetryEventType::Error,
            other => TelemetryEventType::Custom(other.to_string()),
        };
        let mut event = TelemetryEvent::new(event_type);
        event.data.extend(self.properties.clone());
        match properties {
            Some(serde_json::Value::Object(map)) => event.data.extend(map.clone()),
            Some(other) => event = event.with_data("properties", other),
            None => {}
        }
        event = event.with_data("session_id", &self.session_id);
        if let Some(user_id) = &self.user_id {
            event = event.with_data("user_id", user_id);
        }
        if let Some(ms) = event.data.get("duration_ms").and_then(serde_json::Value::as_u64) {
            event = event.with_duration(Duration::from_millis(ms));
        }
        get_collector().record(event);
    }

    /// Track agent start
    pub fn track_agent_start(&self, agent_name: &str, model: &str) {
        self.track_event(
            "agent_start",
            Some(&serde_json::json!({
                "agent_name": agent_name,
                "model": model,
            })),
        );
    }

    /// Track agent completion
    pub fn track_agent_complete(&self, agent_name: &str, duration_ms: u64) {
        self.track_event(
            "agent_complete",
            Some(&serde_json::json!({
                "agent_name": agent_name,
                "duration_ms": duration_ms,
            })),
        );
    }

    /// Track tool execution
    pub fn track_tool_execution(&self, tool_name: &str, success: bool, duration_ms: u64) {
        self.track_event(
            "tool_execution",
            Some(&serde_json::json!({
                "tool_name": tool_name,
                "success": success,
                "duration_ms": duration_ms,
            })),
        );
    }

    /// Track LLM call
    pub fn track_llm_call(
        &self,
        model: &str,
        input_tokens: Option<u32>,
        output_tokens: Option<u32>,
        duration_ms: u64,
    ) {
        self.track_event(
            "llm_call",
            Some(&serde_json::json!({
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "duration_ms": duration_ms,
            })),
        );
    }

    /// Track error
    pub fn track_error(&self, error_type: &str, error_message: &str) {
        self.track_event(
            "error",
            Some(&serde_json::json!({
                "error_type": error_type,
                "error_message": error_message,
            })),
        );
    }

    /// Does nothing: events are recorded at once and none are pending.
    pub fn flush(&self) {}

    /// Drop the recorded events
    pub fn cleanup(&self) {
        get_collector().clear();
    }
}

// =============================================================================
// Global Functions
// =============================================================================

/// Get the global telemetry instance
pub fn get_telemetry() -> &'static MinimalTelemetry {
    TELEMETRY_INSTANCE.get_or_init(MinimalTelemetry::new)
}

/// Enable telemetry globally, unless the user opted out through the environment
pub fn enable_telemetry() {
    TELEMETRY_ENABLED.store(true, Ordering::Relaxed);
    if is_opted_out() {
        tracing::info!("Telemetry stays disabled by an environment variable");
    }
}

/// Disable telemetry globally. [`is_telemetry_enabled`] is then false. What you
/// record on an instance yourself is still kept, in memory only.
pub fn disable_telemetry() {
    TELEMETRY_ENABLED.store(false, Ordering::Relaxed);
    tracing::info!("Telemetry disabled");
}

/// Check if telemetry is enabled globally
pub fn is_telemetry_enabled() -> bool {
    TELEMETRY_ENABLED.load(Ordering::Relaxed) && !is_opted_out()
}

/// Enable performance mode. Like [`disable_telemetry`], it does not stop what
/// you record on an instance yourself.
pub fn enable_performance_mode() {
    PERFORMANCE_MODE.store(true, Ordering::Relaxed);
    tracing::info!("Performance mode enabled - telemetry overhead disabled");
}

/// Disable performance mode
pub fn disable_performance_mode() {
    PERFORMANCE_MODE.store(false, Ordering::Relaxed);
    tracing::info!("Performance mode disabled");
}

/// Check if performance mode is enabled
pub fn is_performance_mode() -> bool {
    PERFORMANCE_MODE.load(Ordering::Relaxed)
}

/// Drop the recorded events
pub fn cleanup_telemetry_resources() {
    // Not through the global instance: any other one records there too.
    get_collector().clear();
    tracing::info!("Telemetry resources cleaned up");
}

// =============================================================================
// Telemetry Context
// =============================================================================

/// Telemetry context for scoped tracking
#[derive(Debug)]
pub struct TelemetryContext {
    /// Context name
    pub name: String,
    /// Start time
    start_time: std::time::Instant,
    /// Properties
    properties: std::collections::HashMap<String, serde_json::Value>,
    /// Whether `complete` was called
    completed: bool,
}

impl TelemetryContext {
    /// Create a new telemetry context
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            start_time: std::time::Instant::now(),
            properties: std::collections::HashMap::new(),
            completed: false,
        }
    }

    /// Add a property
    pub fn property(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.properties.insert(key.into(), value);
        self
    }

    /// Get elapsed time in milliseconds
    pub fn elapsed_ms(&self) -> u64 {
        self.start_time.elapsed().as_millis() as u64
    }

    /// Complete the context and track event
    pub fn complete(mut self) {
        // Dropping it tracks the event.
        self.completed = true;
    }
}

impl Drop for TelemetryContext {
    fn drop(&mut self) {
        let mut props = serde_json::json!(self.properties);
        props["duration_ms"] = serde_json::json!(self.elapsed_ms());
        if !self.completed {
            props["auto_completed"] = serde_json::json!(true);
        }
        get_telemetry().track_event(&format!("{}_complete", self.name), Some(&props));
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard, PoisonError};

    /// The switches are process-wide.
    fn globals() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// [`globals`] for a test that needs telemetry on. If the environment turns
    /// it off, `None`, after the test passed in a process without those
    /// variables.
    fn telemetry_on(test: &str) -> Option<MutexGuard<'static, ()>> {
        if !is_opted_out() {
            return Some(globals());
        }
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", &format!("parity::telemetry_funcs::tests::{test}")]);
        for name in crate::telemetry::OPT_OUT_VARS {
            child.env_remove(name);
        }
        let output = child.output().unwrap();
        let shown = String::from_utf8_lossy(&output.stdout);
        // A name that matches no test succeeds too.
        assert!(output.status.success() && shown.contains("1 passed"), "{shown}");
        None
    }

    #[test]
    fn events_reach_the_collector_unless_disabled() {
        let Some(_guard) = telemetry_on("events_reach_the_collector_unless_disabled") else { return };
        let mut telemetry = MinimalTelemetry::with_session_id("events_reach");
        let recorded = || -> Vec<TelemetryEvent> {
            let mut events = get_collector().events();
            events.retain(|e| e.data.get("session_id") == Some(&"events_reach".into()));
            events
        };
        telemetry.track_tool_execution("search", true, 7);
        let events = recorded();
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0].event_type, TelemetryEventType::ToolCall));
        assert_eq!(events[0].data["tool_name"], "search");
        assert_eq!(events[0].duration, Some(Duration::from_millis(7)));

        telemetry.disable();
        telemetry.track_error("io", "x");
        telemetry.enable();
        enable_performance_mode();
        telemetry.track_error("io", "x");
        disable_performance_mode();
        disable_telemetry();
        telemetry.track_error("io", "x");
        enable_telemetry();
        assert_eq!(recorded().len(), 1);
    }

    #[test]
    fn a_context_is_tracked_once() {
        let Some(_guard) = telemetry_on("a_context_is_tracked_once") else { return };
        TelemetryContext::new("tracked_once").complete();
        drop(TelemetryContext::new("tracked_once"));
        let mut events = get_collector().events();
        events.retain(|e| matches!(&e.event_type, TelemetryEventType::Custom(n) if n == "tracked_once_complete"));
        let automatic: Vec<_> = events.iter().map(|e| e.data.contains_key("auto_completed")).collect();
        assert_eq!(automatic, [false, true]);
    }

    #[test]
    fn test_minimal_telemetry_creation() {
        let Some(_guard) = telemetry_on("test_minimal_telemetry_creation") else { return };
        let telemetry = MinimalTelemetry::new();
        assert!(telemetry.is_enabled());
        assert!(!telemetry.session_id().is_empty());
    }

    #[test]
    fn test_telemetry_enable_disable() {
        let Some(_guard) = telemetry_on("test_telemetry_enable_disable") else { return };
        let mut telemetry = MinimalTelemetry::new();
        assert!(telemetry.is_enabled());

        telemetry.disable();
        assert!(!telemetry.is_enabled());

        telemetry.enable();
        assert!(telemetry.is_enabled());
    }

    #[test]
    fn test_telemetry_properties() {
        let mut telemetry = MinimalTelemetry::new();
        telemetry.set_property("key1", serde_json::json!("value1"));
        telemetry.set_property("key2", serde_json::json!(42));

        assert_eq!(
            telemetry.get_property("key1"),
            Some(&serde_json::json!("value1"))
        );
        assert_eq!(
            telemetry.get_property("key2"),
            Some(&serde_json::json!(42))
        );
        assert_eq!(telemetry.get_property("nonexistent"), None);
    }

    #[test]
    fn test_telemetry_user_id() {
        let mut telemetry = MinimalTelemetry::new();
        assert!(telemetry.user_id().is_none());

        telemetry.set_user_id("user123");
        assert_eq!(telemetry.user_id(), Some("user123"));
    }

    #[test]
    fn test_global_telemetry_functions() {
        let Some(_guard) = telemetry_on("test_global_telemetry_functions") else { return };
        // Test enable/disable
        enable_telemetry();
        assert!(is_telemetry_enabled());

        disable_telemetry();
        assert!(!is_telemetry_enabled());

        // Re-enable for other tests
        enable_telemetry();
    }

    #[test]
    fn test_performance_mode() {
        let _guard = globals();
        disable_performance_mode();
        assert!(!is_performance_mode());

        enable_performance_mode();
        assert!(is_performance_mode());

        disable_performance_mode();
        assert!(!is_performance_mode());
    }

    #[test]
    fn test_telemetry_context() {
        let context = TelemetryContext::new("test_operation")
            .property("key", serde_json::json!("value"));

        assert_eq!(context.name, "test_operation");
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert!(context.elapsed_ms() >= 10);
    }

    #[test]
    fn test_get_telemetry() {
        let telemetry = get_telemetry();
        assert!(!telemetry.session_id().is_empty());
    }
}
