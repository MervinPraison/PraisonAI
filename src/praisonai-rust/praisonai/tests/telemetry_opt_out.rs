//! Its own test binary: the variable must be set before the globals exist.

use praisonai::{get_collector, get_monitor, record_event, track_function};
use praisonai::{TelemetryEvent, TelemetryEventType};

#[test]
fn an_opt_out_keeps_the_global_telemetry_off() {
    std::env::set_var("DO_NOT_TRACK", "1");
    get_monitor().enable();
    get_collector().enable();
    track_function("f", std::time::Duration::from_secs(1));
    record_event(TelemetryEvent::new(TelemetryEventType::AgentStart));
    assert!(!get_monitor().is_enabled());
    assert!(get_monitor().get_function_stats("f").is_none());
    assert_eq!(get_collector().event_count(), 0);
}
