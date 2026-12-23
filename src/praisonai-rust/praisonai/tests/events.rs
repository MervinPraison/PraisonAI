//! Event plumbing: bus, plugins, streaming, trace, telemetry and conditions
//! must survive callbacks that fail, panic or call back in.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use praisonai::*;
use serde_json::{json, Value};

/// Run `f` on its own thread and fail if it does not finish: a deadlock.
fn finishes<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || sender.send(f()));
    receiver
        .recv_timeout(Duration::from_secs(5))
        .expect("deadlocked or panicked")
}

fn context(value: Value) -> HashMap<String, Value> {
    serde_json::from_value(value).unwrap()
}

// --- bus -------------------------------------------------------------------

#[test]
fn bus_handlers_may_use_the_bus() {
    let (seen, history) = finishes(|| {
        let bus = Arc::new(EventBus::new());
        let seen = Arc::new(AtomicUsize::new(0));
        let (inner, count) = (bus.clone(), seen.clone());
        bus.subscribe(EventType::AgentStart, move |_| {
            let id = inner.subscribe(EventType::ToolStart, |_| {});
            assert!(inner.unsubscribe(id));
            inner.publish(Event::agent_end("agent"));
        });
        bus.subscribe(EventType::AgentEnd, move |_| {
            count.fetch_add(1, SeqCst);
        });
        bus.publish(Event::agent_start("agent"));
        (seen.load(SeqCst), bus.history().len())
    });
    assert_eq!((seen, history), (1, 2));
}

#[test]
fn bus_isolates_a_panicking_handler() {
    let bus = EventBus::new();
    let seen = Arc::new(AtomicUsize::new(0));
    bus.subscribe(EventType::AgentStart, |_| panic!("bad handler"));
    let count = seen.clone();
    bus.subscribe_all(move |_| {
        count.fetch_add(1, SeqCst);
    });
    bus.publish(Event::agent_start("a"));
    bus.publish(Event::agent_start("a"));
    assert_eq!(seen.load(SeqCst), 2);
}

#[test]
fn bus_stops_a_handler_that_publishes_what_it_handles() {
    finishes(|| {
        let bus = Arc::new(EventBus::new());
        let inner = bus.clone();
        bus.subscribe(EventType::Custom, move |event| {
            inner.publish(event.clone());
        });
        bus.publish(Event::custom("loop", Value::Null));
    });
}

// --- plugins ---------------------------------------------------------------

struct Counted {
    name: &'static str,
    init_ok: bool,
    inits: Arc<AtomicUsize>,
    shutdowns: Arc<AtomicUsize>,
}

impl Plugin for Counted {
    fn info(&self) -> PluginInfo {
        PluginInfo::new(self.name).hook(PluginHook::BeforeTool)
    }
    fn init(&mut self) -> Result<()> {
        self.inits.fetch_add(1, SeqCst);
        if self.init_ok {
            Ok(())
        } else {
            Err(Error::config("no licence"))
        }
    }
    fn shutdown(&mut self) -> Result<()> {
        self.shutdowns.fetch_add(1, SeqCst);
        Ok(())
    }
}

fn counted(name: &'static str, init_ok: bool) -> (Counted, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let (inits, shutdowns) = (Arc::default(), Arc::default());
    let plugin = Counted {
        name,
        init_ok,
        inits: Arc::clone(&inits),
        shutdowns: Arc::clone(&shutdowns),
    };
    (plugin, inits, shutdowns)
}

#[test]
fn a_plugin_that_cannot_start_is_not_enabled() {
    let mut manager = PluginManager::new();
    manager.register(counted("p", false).0);
    assert!(!manager.enable("p"));
    assert!(!manager.is_enabled("p"));
}

#[test]
fn plugins_start_and_stop_once() {
    let mut manager = PluginManager::new();
    let (plugin, inits, shutdowns) = counted("p", true);
    manager.register(plugin);
    assert!(manager.disable("p"));
    assert_eq!(shutdowns.load(SeqCst), 0, "it never started");
    assert!(manager.enable("p") && manager.enable("p"));
    assert!(manager.disable("p") && manager.disable("p"));
    assert_eq!((inits.load(SeqCst), shutdowns.load(SeqCst)), (1, 1));
}

#[test]
fn replacing_a_plugin_stops_the_old_one_and_runs_the_new_one_once() {
    let mut manager = PluginManager::new();
    let (old, _, shutdowns) = counted("p", true);
    manager.register(old);
    manager.enable("p");
    let runs = Arc::new(AtomicUsize::new(0));
    let count = runs.clone();
    manager.register(FunctionPlugin::new(
        "p",
        vec![PluginHook::BeforeTool, PluginHook::BeforeTool],
        move |_, data| {
            count.fetch_add(1, SeqCst);
            Ok(Some(data))
        },
    ));
    assert_eq!(shutdowns.load(SeqCst), 1);
    assert_eq!(manager.len(), 1);
    manager.enable("p");
    manager
        .execute_hook(PluginHook::BeforeTool, json!({}))
        .unwrap();
    assert_eq!(runs.load(SeqCst), 1);
}

#[test]
fn a_failing_plugin_stops_before_hooks_and_is_skipped_by_observers() {
    for panics in [false, true] {
        let mut manager = PluginManager::new();
        let hooks = vec![PluginHook::BeforeTool, PluginHook::OnError];
        manager.register(FunctionPlugin::new("bad", hooks.clone(), move |_, _| {
            if panics {
                panic!("bug");
            }
            Err(Error::tool("refused"))
        }));
        manager.register(FunctionPlugin::new("good", hooks, |_, _| {
            Ok(Some(json!("seen")))
        }));
        assert!(manager.enable("bad") && manager.enable("good"));

        let error = manager
            .execute_hook(PluginHook::BeforeTool, json!({}))
            .unwrap_err()
            .to_string();
        assert!(error.contains("bad"), "{error}");
        let observed = manager.execute_hook(PluginHook::OnError, json!({}));
        assert_eq!(observed.unwrap(), json!("seen"));
    }
}

#[test]
fn plugins_are_listed_in_registration_order() {
    let mut manager = PluginManager::new();
    let names = ["z", "m", "a", "k", "b", "y", "c"];
    for name in names {
        manager.register(FunctionPlugin::new(name, vec![], |_, data| Ok(Some(data))));
    }
    let listed: Vec<_> = manager.list_plugins().into_iter().map(|p| p.name).collect();
    assert_eq!(listed, names);
}

// --- streaming -------------------------------------------------------------

#[test]
fn a_panicking_stream_callback_does_not_stop_the_others() {
    struct Bad;
    impl StreamCallback for Bad {
        fn on_event(&self, _: &StreamEvent) {
            panic!("bad callback");
        }
    }
    struct Count(Arc<AtomicUsize>);
    impl StreamCallback for Count {
        fn on_event(&self, _: &StreamEvent) {
            self.0.fetch_add(1, SeqCst);
        }
    }
    let seen = Arc::new(AtomicUsize::new(0));
    let mut handler = StreamHandler::new();
    handler.add_callback(Bad);
    handler.add_callback(Count(seen.clone()));
    handler.emit(&StreamEvent::stream_end());
    assert_eq!(seen.load(SeqCst), 1);
}

#[test]
fn stream_metrics_survive_a_clock_that_goes_back() {
    let mut metrics = StreamMetrics::new();
    metrics.request_start = 2000;
    metrics.first_token = 1500;
    metrics.last_token = 1000;
    metrics.stream_end = 900;
    metrics.token_count = 3;
    assert_eq!(metrics.ttft_ms(), 0);
    assert_eq!(metrics.stream_duration_ms(), 0);
    assert_eq!(metrics.total_time_ms(), 0);
    assert_eq!(metrics.tokens_per_second(), 0.0);
}

#[test]
fn stream_metrics_work_without_marker_events() {
    let mut metrics = StreamMetrics::new();
    for (kind, timestamp) in [
        (StreamEventType::RequestStart, 1000),
        (StreamEventType::DeltaText, 1100),
        (StreamEventType::DeltaText, 1300),
    ] {
        let mut event = StreamEvent::new(kind);
        event.timestamp = timestamp;
        metrics.update_from_event(&event);
    }
    assert_eq!(metrics.ttft_ms(), 100);
    assert_eq!(metrics.stream_duration_ms(), 200);
    assert_eq!(metrics.tokens_per_second(), 10.0);
}

// --- trace -----------------------------------------------------------------

#[derive(Default)]
struct Keep(Arc<Mutex<Vec<Value>>>);

impl TraceExporter for Keep {
    fn export(&self, trace: &TraceContext) -> std::result::Result<(), Box<dyn std::error::Error>> {
        self.0.lock().unwrap().push(trace.to_json());
        Ok(())
    }
}

#[test]
fn exporters_may_use_the_tracer() {
    struct Reenter(Arc<Tracer>);
    impl TraceExporter for Reenter {
        fn export(&self, _: &TraceContext) -> std::result::Result<(), Box<dyn std::error::Error>> {
            self.0.start_trace("export");
            self.0.add_exporter(ConsoleExporter);
            Ok(())
        }
    }
    let count = finishes(|| {
        let tracer = Arc::new(Tracer::new());
        tracer.add_exporter(Reenter(tracer.clone()));
        let id = tracer.start_trace("t");
        tracer.end_trace(&id);
        tracer.trace_count()
    });
    assert_eq!(count, 1);
}

#[test]
fn an_unfinished_span_is_not_exported_as_a_success() {
    let kept = Keep::default();
    let traces = kept.0.clone();
    let tracer = Tracer::new();
    tracer.add_exporter(kept);
    let id = tracer.start_trace("t");
    tracer.start_span(&id, "forgotten", SpanKind::Tool);
    tracer.end_trace(&id);

    let traces = traces.lock().unwrap();
    let span = &traces[0]["spans"][0];
    assert_eq!(span["status"], "unset");
    assert_eq!(span["attributes"]["unfinished"], true);
    assert!(!span["duration"].is_null());
    assert!(traces[0]["started_at"].is_string());
}

#[test]
fn ending_a_span_again_keeps_its_first_end() {
    let mut trace = TraceContext::new("t");
    let id = trace.start_span("s", SpanKind::Tool);
    trace.end_span(&id);
    let first = trace.get_span(&id).unwrap().end_offset;
    std::thread::sleep(Duration::from_millis(2));
    trace.end_span(&id);
    assert_eq!(trace.get_span(&id).unwrap().end_offset, first);
}

#[test]
fn tracer_debug_output_hides_attributes() {
    let tracer = Tracer::new();
    tracer.start_trace("customer-secret");
    assert!(!format!("{tracer:?}").contains("customer-secret"));
}

#[cfg(unix)]
#[test]
fn trace_files_are_private() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("praisonai-trace-{}", std::process::id()));
    let path = dir.join("trace.json");
    let exporter = JsonFileExporter::new(&path);
    let export = exporter.export(&TraceContext::new("quote \" and \n newline"));
    let read = std::fs::read_to_string(&path);
    let mode = std::fs::metadata(&path).map(|m| m.permissions().mode() & 0o777);
    let _ = std::fs::remove_dir_all(&dir);
    export.unwrap();
    let json: Value = serde_json::from_str(&read.unwrap()).unwrap();
    assert_eq!(json["name"], "quote \" and \n newline");
    assert_eq!(mode.unwrap(), 0o600);
}

// --- telemetry -------------------------------------------------------------

#[test]
fn telemetry_numbers_do_not_overflow() {
    let mut stats = FunctionStats::new("f");
    stats.call_count = u32::MAX as usize;
    stats.record(Duration::MAX);
    stats.record(Duration::from_secs(1));
    assert_eq!(stats.total_duration, Duration::MAX);
    stats.call_count = 1 << 32; // truncates to a zero divisor as u32
    assert!(stats.average_duration() > Duration::ZERO);

    let mut stats = ApiStats::new("/");
    stats.record_error(Duration::MAX, None);
    stats.record_success(Duration::from_secs(1), 200);
    stats.call_count = 1 << 32;
    assert!(stats.average_duration() > Duration::ZERO);
}

#[test]
fn telemetry_does_not_invent_a_status_or_keep_url_secrets() {
    let monitor = PerformanceMonitor::new();
    let url = "https://api.test/v1?key=SECRET";
    monitor.track_api(url, Duration::ZERO, true, None);
    let stats = monitor.get_api_stats(url).unwrap();
    assert_eq!((stats.success_count, stats.status_codes.len()), (1, 0));
    assert!(!format!("{:?}", monitor.get_report()).contains("SECRET"));
}

#[test]
fn telemetry_collector_default_collects_and_filters_custom_events() {
    let collector = TelemetryCollector::default();
    for name in ["a", "b"] {
        collector.record(TelemetryEvent::new(TelemetryEventType::Custom(name.into())));
    }
    let only_a = collector.events_by_type(&TelemetryEventType::Custom("a".into()));
    assert_eq!((collector.event_count(), only_a.len()), (2, 1));
}

// --- conditions ------------------------------------------------------------

#[test]
fn conditions_that_used_to_be_silently_false_or_wrong() {
    let ctx = context(json!({
        "op": "a >= b", "score": "90", "low": "9", "big": 9007199254740993_u64,
        "tiny": 1e-17, "user": {"age": 40}, "mix": "'quoted'", "code": "200",
    }));
    for expected_true in [
        "op == 'a >= b'",
        "'a >= b' == op",
        "score > 80",
        "low < score",
        "low < '10'",
        "80 < score",
        "code == 200",
        "big != 9007199254740992",
        "tiny != 2e-17",
        "user.age >= 40",
        "mix == \"'quoted'\"",
        "{{user.age}} == 40",
        "{{ code }} == 200",
    ] {
        assert!(evaluate_condition(expected_true, &ctx), "{expected_true}");
    }
    for expected_false in [
        "mix == 'quoted'",
        "tiny == 2e-17",
        "code != 200",
        "low > '10'",
    ] {
        assert!(
            !evaluate_condition(expected_false, &ctx),
            "{expected_false}"
        );
    }
}
