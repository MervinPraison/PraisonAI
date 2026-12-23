//! Telemetry Module for PraisonAI Rust SDK.
//!
//! Provides performance monitoring and telemetry capabilities.
//!
//! Everything is kept in memory, in this process. Nothing is written or sent
//! anywhere; a caller that wants to export data reads it from here.
//!
//! The global monitor and collector stay off when the user opted out through
//! the environment ([`is_opted_out`]).
//!
//! # Example
//!
//! ```
//! use praisonai::telemetry::PerformanceMonitor;
//! use std::time::Duration;
//!
//! let monitor = PerformanceMonitor::new();
//! monitor.track_function("my_function", Duration::from_millis(100));
//! let stats = monitor.get_function_stats("my_function").unwrap();
//! assert_eq!(stats.call_count, 1);
//! ```

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use crate::sync::{read, write};

/// Environment variables that turn telemetry off. Same as the Python SDK.
pub(crate) const OPT_OUT_VARS: [&str; 4] = [
    "DO_NOT_TRACK",
    "PRAISONAI_TELEMETRY_DISABLED",
    "PRAISONAI_DISABLE_TELEMETRY",
    "PRAISONAI_PERFORMANCE_DISABLED",
];

/// Whether the user opted out of telemetry: `DO_NOT_TRACK`,
/// `PRAISONAI_TELEMETRY_DISABLED`, `PRAISONAI_DISABLE_TELEMETRY` or
/// `PRAISONAI_PERFORMANCE_DISABLED` is `true`, `1`, `yes` or `on`.
pub fn is_opted_out() -> bool {
    opted_out(|name| std::env::var(name).ok())
}

fn opted_out(var: impl Fn(&str) -> Option<String>) -> bool {
    OPT_OUT_VARS.iter().any(|name| {
        var(name).is_some_and(|value| {
            let value = value.trim().to_ascii_lowercase();
            matches!(value.as_str(), "true" | "1" | "yes" | "on")
        })
    })
}

/// Names a monitor keeps apart. Calls under further names are counted together
/// as [`OTHER`], so that names with an ID in them cannot fill the memory.
const MAX_NAMES: usize = 10_000;

/// Name that collects the calls beyond [`MAX_NAMES`].
const OTHER: &str = "(other)";

fn average(total: Duration, count: usize) -> Duration {
    match total.as_nanos().checked_div(count as u128) {
        // Not above `total`, so the seconds fit.
        Some(nanos) => Duration::new(
            (nanos / 1_000_000_000) as u64,
            (nanos % 1_000_000_000) as u32,
        ),
        None => Duration::ZERO,
    }
}

/// The entry for `name`, or the shared one when there are too many names.
fn entry<'a, T>(
    stats: &'a mut HashMap<String, T>,
    name: &str,
    new: impl FnOnce(String) -> T,
) -> &'a mut T {
    let name = if stats.len() >= MAX_NAMES && !stats.contains_key(name) {
        OTHER
    } else {
        name
    };
    stats
        .entry(name.to_string())
        .or_insert_with(|| new(name.to_string()))
}

/// An endpoint without its query string, which can hold keys and would make
/// every call a new endpoint.
fn endpoint_name(endpoint: &str) -> &str {
    endpoint.split(['?', '#']).next().unwrap_or_default()
}

// =============================================================================
// FUNCTION STATS
// =============================================================================

/// Statistics for a tracked function.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionStats {
    /// Function name
    pub name: String,
    /// Number of calls
    pub call_count: usize,
    /// Total duration
    pub total_duration: Duration,
    /// Minimum duration. `Duration::MAX` until the first call.
    pub min_duration: Duration,
    /// Maximum duration
    pub max_duration: Duration,
    /// Last call duration
    pub last_duration: Duration,
}

impl FunctionStats {
    /// Create new stats for a function.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            call_count: 0,
            total_duration: Duration::ZERO,
            min_duration: Duration::MAX,
            max_duration: Duration::ZERO,
            last_duration: Duration::ZERO,
        }
    }

    /// Record a call.
    pub fn record(&mut self, duration: Duration) {
        self.call_count = self.call_count.saturating_add(1);
        self.total_duration = self.total_duration.saturating_add(duration);
        self.last_duration = duration;
        
        if duration < self.min_duration {
            self.min_duration = duration;
        }
        if duration > self.max_duration {
            self.max_duration = duration;
        }
    }

    /// Get average duration. Zero without calls.
    pub fn average_duration(&self) -> Duration {
        average(self.total_duration, self.call_count)
    }

    /// Get calls per second.
    pub fn calls_per_second(&self, elapsed: Duration) -> f64 {
        if elapsed.as_secs_f64() == 0.0 {
            0.0
        } else {
            self.call_count as f64 / elapsed.as_secs_f64()
        }
    }
}

// =============================================================================
// API STATS
// =============================================================================

/// Statistics for API calls.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiStats {
    /// Endpoint
    pub endpoint: String,
    /// Number of calls
    pub call_count: usize,
    /// Successful calls
    pub success_count: usize,
    /// Failed calls
    pub error_count: usize,
    /// Total duration
    pub total_duration: Duration,
    /// Status code counts
    pub status_codes: HashMap<u16, usize>,
}

impl ApiStats {
    /// Create new API stats.
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            call_count: 0,
            success_count: 0,
            error_count: 0,
            total_duration: Duration::ZERO,
            status_codes: HashMap::new(),
        }
    }

    /// Record a successful call.
    pub fn record_success(&mut self, duration: Duration, status_code: u16) {
        self.record(duration, true, Some(status_code));
    }

    /// Record a failed call.
    pub fn record_error(&mut self, duration: Duration, status_code: Option<u16>) {
        self.record(duration, false, status_code);
    }

    fn record(&mut self, duration: Duration, success: bool, status_code: Option<u16>) {
        let add = |count: &mut usize| *count = count.saturating_add(1);
        add(&mut self.call_count);
        add(if success {
            &mut self.success_count
        } else {
            &mut self.error_count
        });
        self.total_duration = self.total_duration.saturating_add(duration);
        if let Some(code) = status_code {
            add(self.status_codes.entry(code).or_insert(0));
        }
    }

    /// Get success rate, from 0.0 to 1.0. Without calls it is 1.0: nothing
    /// failed. Check `call_count` to tell that from a real success rate.
    pub fn success_rate(&self) -> f64 {
        if self.call_count == 0 {
            1.0
        } else {
            self.success_count as f64 / self.call_count as f64
        }
    }

    /// Get average duration. Zero without calls.
    pub fn average_duration(&self) -> Duration {
        average(self.total_duration, self.call_count)
    }
}

// =============================================================================
// PERFORMANCE MONITOR
// =============================================================================

/// An on/off switch that works through a shared reference, because the global
/// instances can only be reached that way.
#[derive(Debug)]
struct Switch {
    on: AtomicBool,
    /// Locked in the off position.
    locked: bool,
}

impl Switch {
    fn on() -> Self {
        Self {
            on: AtomicBool::new(true),
            locked: false,
        }
    }

    fn get(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }

    fn set(&self, on: bool) {
        if on && self.locked {
            tracing::warn!("telemetry stays off: an environment variable opts out of it");
            return;
        }
        self.on.store(on, Ordering::Relaxed);
    }

    /// The switch of a global instance: off for good if the user opted out.
    fn global() -> Self {
        let locked = is_opted_out();
        Self {
            on: AtomicBool::new(!locked),
            locked,
        }
    }
}

/// Performance monitor for tracking function and API performance.
#[derive(Debug)]
pub struct PerformanceMonitor {
    /// Function statistics
    functions: Arc<RwLock<HashMap<String, FunctionStats>>>,
    /// API statistics
    apis: Arc<RwLock<HashMap<String, ApiStats>>>,
    /// Start time
    start_time: Instant,
    /// Whether monitoring is enabled
    enabled: Switch,
}

impl Default for PerformanceMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl PerformanceMonitor {
    /// Create a new monitor.
    pub fn new() -> Self {
        Self {
            functions: Arc::new(RwLock::new(HashMap::new())),
            apis: Arc::new(RwLock::new(HashMap::new())),
            start_time: Instant::now(),
            enabled: Switch::on(),
        }
    }

    /// Enable monitoring. The global instance stays off if the user opted out.
    pub fn enable(&self) {
        self.enabled.set(true);
    }

    /// Disable monitoring.
    pub fn disable(&self) {
        self.enabled.set(false);
    }

    /// Check if enabled.
    pub fn is_enabled(&self) -> bool {
        self.enabled.get()
    }

    /// Track a function call.
    pub fn track_function(&self, name: &str, duration: Duration) {
        if !self.enabled.get() {
            return;
        }

        entry(&mut write(&self.functions), name, FunctionStats::new).record(duration);
    }

    /// Track an API call. The query string of `endpoint` is not kept.
    pub fn track_api(&self, endpoint: &str, duration: Duration, success: bool, status_code: Option<u16>) {
        if !self.enabled.get() {
            return;
        }

        entry(
            &mut write(&self.apis),
            endpoint_name(endpoint),
            ApiStats::new,
        )
        .record(duration, success, status_code);
    }

    /// Get function stats.
    pub fn get_function_stats(&self, name: &str) -> Option<FunctionStats> {
        read(&self.functions).get(name).cloned()
    }

    /// Get API stats.
    pub fn get_api_stats(&self, endpoint: &str) -> Option<ApiStats> {
        read(&self.apis).get(endpoint_name(endpoint)).cloned()
    }

    /// Get all function stats.
    pub fn all_function_stats(&self) -> Vec<FunctionStats> {
        read(&self.functions).values().cloned().collect()
    }

    /// Get all API stats.
    pub fn all_api_stats(&self) -> Vec<ApiStats> {
        read(&self.apis).values().cloned().collect()
    }

    /// Get slowest functions.
    pub fn slowest_functions(&self, limit: usize) -> Vec<FunctionStats> {
        slowest(
            self.all_function_stats(),
            limit,
            FunctionStats::average_duration,
        )
    }

    /// Get slowest APIs.
    pub fn slowest_apis(&self, limit: usize) -> Vec<ApiStats> {
        slowest(self.all_api_stats(), limit, ApiStats::average_duration)
    }

    /// Get elapsed time since start.
    pub fn elapsed(&self) -> Duration {
        self.start_time.elapsed()
    }

    /// Clear all data.
    pub fn clear(&self) {
        write(&self.functions).clear();
        write(&self.apis).clear();
    }

    /// Get performance report.
    pub fn get_report(&self) -> PerformanceReport {
        // One snapshot of each, so that the numbers fit together.
        let functions = self.all_function_stats();
        let apis = self.all_api_stats();
        PerformanceReport {
            elapsed: self.elapsed(),
            function_count: functions.len(),
            api_count: apis.len(),
            total_function_calls: total(functions.iter().map(|s| s.call_count)),
            total_api_calls: total(apis.iter().map(|s| s.call_count)),
            slowest_functions: slowest(functions, 5, FunctionStats::average_duration),
            slowest_apis: slowest(apis, 5, ApiStats::average_duration),
        }
    }
}

fn slowest<T>(mut stats: Vec<T>, limit: usize, duration: fn(&T) -> Duration) -> Vec<T> {
    stats.sort_by_key(|s| std::cmp::Reverse(duration(s)));
    stats.truncate(limit);
    stats
}

fn total(counts: impl Iterator<Item = usize>) -> usize {
    counts.fold(0, usize::saturating_add)
}

/// Performance report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerformanceReport {
    /// Elapsed time
    pub elapsed: Duration,
    /// Number of tracked functions
    pub function_count: usize,
    /// Number of tracked APIs
    pub api_count: usize,
    /// Total function calls
    pub total_function_calls: usize,
    /// Total API calls
    pub total_api_calls: usize,
    /// Slowest functions
    pub slowest_functions: Vec<FunctionStats>,
    /// Slowest APIs
    pub slowest_apis: Vec<ApiStats>,
}

// =============================================================================
// TELEMETRY COLLECTOR
// =============================================================================

/// Event types for telemetry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TelemetryEventType {
    AgentStart,
    AgentEnd,
    ToolCall,
    LlmRequest,
    LlmResponse,
    Error,
    Custom(String),
}

/// A telemetry event.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryEvent {
    /// Event type
    pub event_type: TelemetryEventType,
    /// Timestamp
    pub timestamp: chrono::DateTime<chrono::Utc>,
    /// Event data
    pub data: HashMap<String, serde_json::Value>,
    /// Duration (if applicable)
    pub duration: Option<Duration>,
}

impl TelemetryEvent {
    /// Create a new event.
    pub fn new(event_type: TelemetryEventType) -> Self {
        Self {
            event_type,
            timestamp: chrono::Utc::now(),
            data: HashMap::new(),
            duration: None,
        }
    }

    /// Add data.
    pub fn with_data(mut self, key: impl Into<String>, value: impl Serialize) -> Self {
        self.data.insert(key.into(), serde_json::to_value(value).unwrap_or_default());
        self
    }

    /// Set duration.
    pub fn with_duration(mut self, duration: Duration) -> Self {
        self.duration = Some(duration);
        self
    }
}

/// Telemetry collector. Keeps the most recent events.
#[derive(Debug)]
pub struct TelemetryCollector {
    /// Collected events
    events: Arc<RwLock<VecDeque<TelemetryEvent>>>,
    /// Whether collection is enabled
    enabled: Switch,
    /// Maximum events to keep
    max_events: usize,
}

impl Default for TelemetryCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryCollector {
    /// Create a new collector.
    pub fn new() -> Self {
        Self {
            events: Arc::default(),
            enabled: Switch::on(),
            max_events: 10000,
        }
    }

    /// Set max events.
    pub fn with_max_events(mut self, max: usize) -> Self {
        self.max_events = max;
        self
    }

    /// Enable collection. The global instance stays off if the user opted out.
    pub fn enable(&self) {
        self.enabled.set(true);
    }

    /// Disable collection.
    pub fn disable(&self) {
        self.enabled.set(false);
    }

    /// Record an event.
    pub fn record(&self, event: TelemetryEvent) {
        if !self.enabled.get() {
            return;
        }

        let mut events = write(&self.events);
        events.push_back(event);
        while events.len() > self.max_events {
            events.pop_front();
        }
    }

    /// Get all events.
    pub fn events(&self) -> Vec<TelemetryEvent> {
        read(&self.events).iter().cloned().collect()
    }

    /// Get events by type.
    pub fn events_by_type(&self, event_type: &TelemetryEventType) -> Vec<TelemetryEvent> {
        read(&self.events)
            .iter()
            .filter(|e| e.event_type == *event_type)
            .cloned()
            .collect()
    }

    /// Get event count.
    pub fn event_count(&self) -> usize {
        read(&self.events).len()
    }

    /// Clear all events.
    pub fn clear(&self) {
        write(&self.events).clear();
    }
}

// =============================================================================
// GLOBAL INSTANCES
// =============================================================================

use std::sync::OnceLock;

static GLOBAL_MONITOR: OnceLock<PerformanceMonitor> = OnceLock::new();
static GLOBAL_COLLECTOR: OnceLock<TelemetryCollector> = OnceLock::new();

/// Get the global performance monitor.
pub fn get_monitor() -> &'static PerformanceMonitor {
    GLOBAL_MONITOR.get_or_init(|| PerformanceMonitor {
        enabled: Switch::global(),
        ..PerformanceMonitor::new()
    })
}

/// Get the global telemetry collector.
pub fn get_collector() -> &'static TelemetryCollector {
    GLOBAL_COLLECTOR.get_or_init(|| TelemetryCollector {
        enabled: Switch::global(),
        ..TelemetryCollector::new()
    })
}

/// Track a function call on the global monitor.
pub fn track_function(name: &str, duration: Duration) {
    get_monitor().track_function(name, duration);
}

/// Track an API call on the global monitor.
pub fn track_api(endpoint: &str, duration: Duration, success: bool, status_code: Option<u16>) {
    get_monitor().track_api(endpoint, duration, success, status_code);
}

/// Record a telemetry event.
pub fn record_event(event: TelemetryEvent) {
    get_collector().record(event);
}

/// Get the global performance report.
pub fn get_performance_report() -> PerformanceReport {
    get_monitor().get_report()
}

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_function_stats() {
        let mut stats = FunctionStats::new("test");
        stats.record(Duration::from_millis(100));
        stats.record(Duration::from_millis(200));

        assert_eq!(stats.call_count, 2);
        assert_eq!(stats.min_duration, Duration::from_millis(100));
        assert_eq!(stats.max_duration, Duration::from_millis(200));
        assert_eq!(stats.average_duration(), Duration::from_millis(150));
    }

    #[test]
    fn test_api_stats() {
        let mut stats = ApiStats::new("/api/test");
        stats.record_success(Duration::from_millis(100), 200);
        stats.record_success(Duration::from_millis(150), 200);
        stats.record_error(Duration::from_millis(50), Some(500));

        assert_eq!(stats.call_count, 3);
        assert_eq!(stats.success_count, 2);
        assert_eq!(stats.error_count, 1);
        assert!((stats.success_rate() - 0.666).abs() < 0.01);
    }

    #[test]
    fn test_performance_monitor() {
        let monitor = PerformanceMonitor::new();
        
        monitor.track_function("func1", Duration::from_millis(100));
        monitor.track_function("func1", Duration::from_millis(200));
        monitor.track_function("func2", Duration::from_millis(50));

        let stats = monitor.get_function_stats("func1").unwrap();
        assert_eq!(stats.call_count, 2);

        let slowest = monitor.slowest_functions(1);
        assert_eq!(slowest.len(), 1);
        assert_eq!(slowest[0].name, "func1");
    }

    #[test]
    fn test_performance_monitor_disabled() {
        let monitor = PerformanceMonitor::new();
        monitor.disable();
        
        monitor.track_function("func1", Duration::from_millis(100));
        
        assert!(monitor.get_function_stats("func1").is_none());
    }

    #[test]
    fn test_telemetry_event() {
        let event = TelemetryEvent::new(TelemetryEventType::AgentStart)
            .with_data("agent_name", "test-agent")
            .with_duration(Duration::from_secs(1));

        assert!(event.data.contains_key("agent_name"));
        assert_eq!(event.duration, Some(Duration::from_secs(1)));
    }

    #[test]
    fn test_telemetry_collector() {
        let collector = TelemetryCollector::new();
        
        collector.record(TelemetryEvent::new(TelemetryEventType::AgentStart));
        collector.record(TelemetryEvent::new(TelemetryEventType::ToolCall));
        
        assert_eq!(collector.event_count(), 2);
        
        let agent_events = collector.events_by_type(&TelemetryEventType::AgentStart);
        assert_eq!(agent_events.len(), 1);
    }

    #[test]
    fn test_telemetry_collector_max_events() {
        let collector = TelemetryCollector::new().with_max_events(5);
        
        for _ in 0..10 {
            collector.record(TelemetryEvent::new(TelemetryEventType::ToolCall));
        }
        
        assert_eq!(collector.event_count(), 5);
    }

    #[test]
    fn opt_out_variables_match_the_python_sdk() {
        let set = |name: &'static str, value: &'static str| {
            move |asked: &str| (asked == name).then(|| value.to_string())
        };
        for name in OPT_OUT_VARS {
            for value in ["true", "1", "YES", " on "] {
                assert!(opted_out(set(name, value)), "{name}={value}");
            }
            for value in ["", "0", "false"] {
                assert!(!opted_out(set(name, value)), "{name}={value}");
            }
        }
        assert!(!opted_out(set("PRAISONAI_TELEMETRY_ENABLED", "true")));
    }

    #[test]
    fn names_are_bounded_and_no_call_is_lost() {
        let monitor = PerformanceMonitor::new();
        for i in 0..MAX_NAMES + 5 {
            monitor.track_function(&format!("f{i}"), Duration::ZERO);
        }
        let report = monitor.get_report();
        assert_eq!(report.function_count, MAX_NAMES + 1);
        assert_eq!(report.total_function_calls, MAX_NAMES + 5);
        assert_eq!(monitor.get_function_stats(OTHER).unwrap().call_count, 5);
    }

    #[test]
    fn test_performance_report() {
        let monitor = PerformanceMonitor::new();
        monitor.track_function("func1", Duration::from_millis(100));
        monitor.track_api("/api/test", Duration::from_millis(200), true, Some(200));
        
        let report = monitor.get_report();
        assert_eq!(report.function_count, 1);
        assert_eq!(report.api_count, 1);
        assert_eq!(report.total_function_calls, 1);
        assert_eq!(report.total_api_calls, 1);
    }
}
