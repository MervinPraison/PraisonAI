//! Behaviour of the bots, gateway, protocols and parity modules, through the
//! public API only.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use praisonai::bots;
use praisonai::gateway::{EventType, GatewayConfig, GatewayEvent, GatewayMessage};
use praisonai::handoff::{ContextPolicy, HandoffConfig};
use praisonai::parity::{
    config_loader, display_types, extras, param_resolver, parse_utils, plugins, specialized,
    telemetry_funcs, ui, workflow_aliases,
};
use praisonai::protocols::AgentOSConfig;
use praisonai::sandbox::{ResourceLimits, SandboxResult, SandboxStatus};
use praisonai::thinking::{BudgetLevel, ThinkingBudget};
use serde_json::{json, Value};

/// Held by tests that use the process-wide callbacks or logs.
static GLOBALS: Mutex<()> = Mutex::new(());

fn globals() -> MutexGuard<'static, ()> {
    GLOBALS.lock().unwrap_or_else(PoisonError::into_inner)
}

fn command(text: &str) -> bots::BotMessage {
    bots::BotMessage::text(text, bots::BotUser::new("u"), "c")
}

// --- bots -------------------------------------------------------------------

#[test]
fn a_bot_command_is_a_name_after_the_slash() {
    // Telegram adds the bot's name to commands in groups.
    let addressed = command("/help@my_bot now");
    assert_eq!(addressed.command().as_deref(), Some("help"));
    assert_eq!(addressed.command_args(), ["now"]);
    // Neither of these names a command.
    for text in ["/", "/ hello", "/usr/bin/env is a path", "// comment"] {
        assert!(!command(text).is_command(), "{text}");
        assert_eq!(command(text).command(), None, "{text}");
    }
    // Platforms with native commands deliver them without a slash.
    let native = command("status all").message_type(bots::MessageType::Command);
    assert_eq!(native.command().as_deref(), Some("status"));
    assert_eq!(native.command_args(), ["all"]);
}

#[test]
fn debug_output_hides_credentials() {
    let bot = bots::BotConfig::new("s3cret", "slack")
        .webhooks("https://hooks.example/T0/s3cret")
        .extra("app_token", json!("s3cret"));
    let gateway = GatewayConfig::new().auth("s3cret");
    let os = AgentOSConfig::new("https://os.example").api_key("s3cret");
    let defaults = config_loader::DefaultsConfig {
        api_key: Some("s3cret".into()),
        ..Default::default()
    };
    for text in [format!("{bot:?}"), format!("{gateway:?}"), format!("{os:?}"), format!("{defaults:?}")] {
        assert!(!text.contains("s3cret"), "{text}");
    }
}

// --- gateway ----------------------------------------------------------------

#[test]
fn an_unknown_gateway_event_is_not_a_message() {
    let event = |kind: &str| GatewayEvent::from_dict(&HashMap::from([("type".into(), json!(kind))]));
    assert_eq!(event("typing").event_type, EventType::Typing);
    assert_eq!(event("shutdown_all").event_type, EventType::Error);
    assert_eq!(event("bad\"quote").event_type, EventType::Error);
}

#[test]
fn messages_without_a_session_do_not_share_one() {
    let message = || GatewayMessage::from_dict(&HashMap::from([("content".into(), json!("hi"))]));
    assert_ne!(message().session_id, message().session_id);
}

// --- no invented results ----------------------------------------------------

#[test]
fn load_plugin_does_not_claim_success() {
    assert!(extras::load_plugin("/no/such/plugin.so").is_err());
}

#[test]
fn auto_rag_answers_come_from_the_documents() {
    let dir = std::env::temp_dir().join(format!("surfaces-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("ferry.txt");
    std::fs::write(&file, "The ferry to Skye leaves at nine.").unwrap();

    let mut agent = specialized::AutoRagAgent::new(Default::default());
    agent.add_source(file.display().to_string());
    agent.index().unwrap();
    assert_eq!(agent.query("ferry").unwrap(), ["The ferry to Skye leaves at nine."]);
    assert!(agent.query("zebra").unwrap().is_empty());

    agent.add_source("/no/such/file.pdf");
    let error = agent.index().unwrap_err();
    assert!(error.contains("/no/such/file.pdf"), "{error}");
    assert!(!agent.is_indexed());
    std::fs::remove_dir_all(&dir).unwrap();
}

// --- approval ---------------------------------------------------------------

struct Answer(display_types::ApprovalDecision);

impl display_types::ApprovalCallback for Answer {
    fn request_approval(
        &self,
        _: &str,
        _: &Value,
        _: display_types::RiskLevel,
    ) -> display_types::ApprovalDecision {
        self.0
    }
}

#[test]
fn parity_approval_is_the_real_approval_system() {
    use display_types::{ApprovalDecision, RiskLevel};
    let _guard = globals();
    let ask = |risk| display_types::request_approval("rm", &json!({}), risk);
    let real = || praisonai::request_approval("rm", &json!({}), praisonai::RiskLevel::Low);

    display_types::remove_approval_callback();
    for risk in [RiskLevel::Low, RiskLevel::Medium, RiskLevel::High, RiskLevel::Critical] {
        assert_eq!(ask(risk), ApprovalDecision::Deny);
    }
    // One registry: an approver set on either side answers for both.
    display_types::register_approval_callback(Arc::new(Answer(ApprovalDecision::Approve)));
    assert_eq!(ask(RiskLevel::High), ApprovalDecision::Approve);
    assert_eq!(real(), praisonai::ApprovalDecision::Approve);
    display_types::register_approval_callback(Arc::new(Answer(ApprovalDecision::AskMore)));
    assert_eq!(real(), praisonai::ApprovalDecision::Deny);
    praisonai::register_approval_callback(|_, _, _| praisonai::ApprovalDecision::ApproveAll);
    assert_eq!(ask(RiskLevel::Low), ApprovalDecision::Approve);
    display_types::remove_approval_callback();
    assert_eq!(real(), praisonai::ApprovalDecision::Deny);
}

// --- display ----------------------------------------------------------------

#[test]
fn a_display_callback_may_change_the_callbacks() {
    struct Once;
    impl display_types::DisplayCallback for Once {
        fn on_display(&self, _: &display_types::DisplayEvent) {
            display_types::remove_display_callback("once");
        }
    }
    let _guard = globals();
    display_types::register_display_callback("once", Arc::new(Once));
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let event = display_types::DisplayEvent::new(display_types::DisplayEventType::Error);
        display_types::execute_callback("once", &event);
        let _ = done.send(());
    });
    let finished = finished.recv_timeout(std::time::Duration::from_secs(5));
    assert!(finished.is_ok(), "deadlock");
}

#[test]
fn both_error_logs_are_the_same_log() {
    let _guard = globals();
    display_types::clear_error_logs();
    display_types::log_error("disk full", "io");
    assert_eq!(extras::error_logs(), ["disk full"]);
    display_types::clear_error_logs();
}

// --- deep research ----------------------------------------------------------

#[test]
fn citation_offsets_count_characters() {
    let report = extras::DeepResearchResponse::new("Größe: 3 km");
    let cite = |start_index, end_index| extras::Citation {
        start_index,
        end_index,
        ..extras::Citation::new("t", "u")
    };
    assert_eq!(report.get_citation_text(&cite(0, 5)), "Größe");
    assert_eq!(report.get_citation_text(&cite(7, 11)), "3 km");
    assert_eq!(report.get_citation_text(&cite(2, 3)), "ö");
    assert_eq!(report.get_citation_text(&cite(0, 99)), "");
}

#[test]
fn a_tracked_workflow_stays_in_its_trace() {
    let parent = extras::trace_context();
    let child = extras::track_workflow("w", Some(&parent));
    assert_eq!(child.trace_id, parent.trace_id);
    assert_eq!(child.parent_span_id.as_ref(), Some(&parent.span_id));
    assert_ne!(child.span_id, parent.span_id);
}

// --- parsing model output ---------------------------------------------------

#[test]
fn json_is_found_whole_or_not_at_all() {
    use parse_utils::extract_json;
    assert_eq!(extract_json(r#"[{"a":1},{"b":2}]"#), Some(r#"[{"a":1},{"b":2}]"#));
    assert_eq!(extract_json(r#"use {name}: {"a":"}"} ok}"#), Some(r#"{"a":"}"}"#));
    assert_eq!(extract_json("see [1] or {x"), Some("[1]"));
    assert_eq!(extract_json("{not json}"), None);
}

#[test]
fn a_one_line_code_fence_keeps_its_content() {
    use parse_utils::clean_triple_backticks;
    assert_eq!(clean_triple_backticks("```{\"a\":1}```"), "{\"a\":1}");
    assert_eq!(clean_triple_backticks("```json {\"a\":1}```"), "{\"a\":1}");
    assert_eq!(clean_triple_backticks("```\nx\n```"), "x");
    assert_eq!(clean_triple_backticks("```json\n{}"), "{}");
}

#[test]
fn urls_are_not_policies() {
    assert!(!parse_utils::is_policy_string("postgres://localhost/db"));
    assert!(parse_utils::is_policy_string("pii:redact"));
}

// --- parameter resolution ---------------------------------------------------

#[test]
fn presets_are_those_of_the_presets_module() {
    let resolved = |value: param_resolver::ResolvedValue| value.to_json();
    // `limited` used to say `approval_required`, a key that no config has.
    assert_eq!(resolved(param_resolver::resolve_autonomy(&json!("limited")))["require_approval"], true);
    assert_eq!(resolved(param_resolver::resolve_autonomy(&json!("suggest")))["require_approval"], true);
    assert_eq!(resolved(param_resolver::resolve_web(&json!("tavily")))["provider"], "tavily");
    assert_eq!(resolved(param_resolver::resolve_memory(&json!("sqlite")))["backend"], "sqlite");
    assert_eq!(resolved(param_resolver::resolve_output(&json!(["silent"])))["verbose"], false);
}

#[test]
fn overrides_are_never_dropped() {
    let resolved = |value: Value| param_resolver::resolve_output(&value).to_json();
    assert_eq!(resolved(json!(["Silent", {"stream": true}]))["stream"], true);
    let unknown = resolved(json!(["nope", {"stream": true}]));
    assert_eq!(unknown, json!(["nope", {"stream": true}]));
}

// --- config -----------------------------------------------------------------

#[test]
fn an_empty_plugins_variable_enables_nothing() {
    std::env::set_var("PRAISONAI_PLUGINS", "");
    let empty = config_loader::is_plugins_enabled();
    std::env::set_var("PRAISONAI_PLUGINS", " , ");
    let blank_names = config_loader::is_plugins_enabled();
    std::env::remove_var("PRAISONAI_PLUGINS");
    assert!(!empty);
    assert!(!blank_names);
}

#[test]
fn config_defaults_do_not_depend_on_how_it_was_made() {
    let same = |a: Value, b: Value| assert_eq!(a, b);
    same(
        json!(config_loader::PluginsConfig::default()),
        json!(serde_json::from_value::<config_loader::PluginsConfig>(json!({})).unwrap()),
    );
    same(
        json!(config_loader::DefaultsConfig::default()),
        json!(serde_json::from_value::<config_loader::DefaultsConfig>(json!({})).unwrap()),
    );
}

#[test]
fn plugins_can_be_enabled_with_text() {
    let enabled = |value: Value| {
        serde_json::from_value::<config_loader::PluginsConfig>(json!({ "enabled": value }))
            .unwrap()
            .enabled
    };
    assert!(enabled(json!("true")).is_enabled());
    assert!(!enabled(json!("false")).is_enabled());
    assert_eq!(enabled(json!("audit")).get_list().unwrap(), ["audit"]);
}

#[test]
fn a_config_typo_is_explained() {
    let error = config_loader::validate_config(&json!({"plugins": {"enabeld": true}})).unwrap_err();
    assert!(error.to_string().ends_with("Did you mean 'enabled'?"), "{error}");
    let error = config_loader::validate_config(&json!({"zzz": 1})).unwrap_err();
    assert!(!error.to_string().contains("Did you mean"), "{error}");
}

// --- protocols on the wire --------------------------------------------------

#[test]
fn ag_ui_events_use_the_protocol_names() {
    assert_eq!(
        json!(ui::AGUIEvent::run_started("r")),
        json!({"type": "RUN_STARTED", "runId": "r", "threadId": "r"})
    );
    assert_eq!(
        json!(ui::AGUIEvent::run_error("r", "boom")),
        json!({"type": "RUN_ERROR", "runId": "r", "message": "boom"})
    );
    // A chunk needs no separate start and end events.
    assert_eq!(
        json!(ui::AGUIEvent::text_delta("r", "Hi")),
        json!({"type": "TEXT_MESSAGE_CHUNK", "runId": "r", "messageId": "r", "delta": "Hi"})
    );
}

#[test]
fn ag_ui_input_from_a_client_is_read() {
    let input: ui::AGUIRunInput = serde_json::from_value(json!({
        "threadId": "t", "runId": "r", "state": {}, "tools": [], "context": [], "forwardedProps": {"a": 1},
        "messages": [
            {"id": "1", "role": "developer", "content": "Be brief"},
            {"id": "2", "role": "user", "content": [{"type": "text", "text": "Hi"}]},
            {"id": "3", "role": "assistant", "toolCalls": []}
        ]
    }))
    .unwrap();
    assert_eq!(input.thread_id.as_deref(), Some("t"));
    assert_eq!(input.run_id.as_deref(), Some("r"));
    assert_eq!(input.forwarded_props, Some(json!({"a": 1})));
    let text: Vec<_> = input.messages.iter().map(|m| m.content.as_str()).collect();
    assert_eq!(text, ["Be brief", "Hi", ""]);
}

#[test]
fn an_a2a_card_has_every_required_field() {
    let card = ui::A2AAgentCard::new("Ann", "Helps", "https://a.example").skill(ui::A2AAgentSkill {
        name: "Web Search".into(),
        description: "Searches".into(),
        input_schema: None,
        output_schema: None,
    });
    let wire = json!(card);
    for field in ["protocolVersion", "name", "description", "url", "version", "capabilities",
        "defaultInputModes", "defaultOutputModes", "skills"] {
        assert!(wire.get(field).is_some(), "{field}: {wire}");
    }
    assert_eq!(wire["capabilities"]["pushNotifications"], false);
    assert_eq!(wire["skills"][0]["id"], "web-search");
    assert_eq!(wire["skills"][0]["tags"], json!([]));
    assert_eq!(json!(serde_json::from_value::<ui::A2AAgentCard>(wire.clone()).unwrap()), wire);
    // Optional parts may be missing from another agent's card.
    let other = json!({"name": "B", "description": "", "url": "u", "version": "1", "capabilities": {},
        "skills": [{"id": "x", "name": "X", "description": "", "tags": ["t"]}]});
    assert_eq!(serde_json::from_value::<ui::A2AAgentCard>(other).unwrap().skills[0].name, "X");
}

#[test]
fn a2a_task_states_use_the_protocol_names() {
    let states = [
        (ui::A2ATaskState::Pending, "submitted"),
        (ui::A2ATaskState::Running, "working"),
        (ui::A2ATaskState::Cancelled, "canceled"),
    ];
    for (state, name) in states {
        assert_eq!(json!(state), json!(name));
    }
    // The spelling that the Python SDK sends.
    assert_eq!(serde_json::from_value::<ui::A2ATaskState>(json!("cancelled")).unwrap(), ui::A2ATaskState::Cancelled);
}

// --- context, plans, traces -------------------------------------------------

#[test]
fn recent_context_is_in_order_and_within_its_tokens() {
    let mut agent = specialized::create_context_agent_with_config(specialized::ContextAgentConfig {
        max_tokens: Some(25),
        ..Default::default()
    });
    for text in ["a", "b", "c"] {
        agent.add("user", text.repeat(40)); // about 10 tokens each
    }
    let kept: Vec<_> = agent.get_context().iter().map(|e| e.content[..1].to_string()).collect();
    assert_eq!(kept, ["b", "c"]);
}

#[test]
fn a_plan_cannot_run_past_its_end() {
    let mut agent = specialized::PlanningAgent::default();
    agent.complete_step(None);
    agent.add_step("first");
    assert_eq!(agent.current().map(|s| s.step), Some(1));
    agent.complete_step(None);
    agent.complete_step(None);
    assert_eq!(agent.progress(), 100.0);
}

#[test]
fn a_default_trace_sink_keeps_events() {
    use specialized::TraceSinkProtocol;
    let sink = specialized::ContextTraceSink::default();
    sink.write(&specialized::TraceEvent::new("e"));
    assert_eq!(sink.events().len(), 1);
}

// --- plugins ----------------------------------------------------------------

#[test]
fn plugin_templates_are_safe_and_typed() {
    let code = plugins::get_plugin_template(plugins::PluginType::Hook, "my-hook\"; evil!(");
    assert!(code.contains("pub struct MyHookEvilPlugin"), "{code}");
    assert!(code.contains(r#"name: "my-hook\"; evil!(".to_string()"#), "{code}");
    assert!(code.contains("plugin_type: PluginType::Hook"), "{code}");
    let header = plugins::parse_plugin_header(&code).unwrap();
    assert_eq!(header.plugin_type, plugins::PluginType::Hook);
}

// --- telemetry, handoff -----------------------------------------------------

/// Every variable that switches telemetry off.
const OPT_OUTS: [&str; 4] = [
    "DO_NOT_TRACK",
    "PRAISONAI_TELEMETRY_DISABLED",
    "PRAISONAI_DISABLE_TELEMETRY",
    "PRAISONAI_PERFORMANCE_DISABLED",
];

/// Set in the process that [`runs_alone`] starts, to the opt-out it was given.
const ALONE: &str = "SURFACES_TEST_ALONE";

/// Run one test of this file in its own process, with no opt-out except the
/// given one, whatever the environment of this process says.
fn runs_alone(test: &str, opt_out: &str) {
    let mut child = std::process::Command::new(std::env::current_exe().unwrap());
    child.args(["--exact", test]).env(ALONE, opt_out);
    for name in OPT_OUTS {
        child.env_remove(name);
    }
    if !opt_out.is_empty() {
        child.env(opt_out, "1");
    }
    let output = child.output().unwrap();
    let shown = String::from_utf8_lossy(&output.stdout);
    // A name that matches no test succeeds too.
    assert!(output.status.success() && shown.contains("1 passed"), "{opt_out}: {shown}");
}

#[test]
fn an_opt_out_beats_enable_telemetry() {
    let Ok(opt_out) = std::env::var(ALONE) else {
        for opt_out in OPT_OUTS.into_iter().chain([""]) {
            runs_alone("an_opt_out_beats_enable_telemetry", opt_out);
        }
        return;
    };
    telemetry_funcs::enable_telemetry();
    assert_eq!(telemetry_funcs::is_telemetry_enabled(), opt_out.is_empty());
}

/// Alone, so that nothing else has made the global instance.
#[test]
fn telemetry_cleanup_does_not_need_the_global_instance() {
    if std::env::var(ALONE).is_err() {
        return runs_alone("telemetry_cleanup_does_not_need_the_global_instance", "");
    }
    let recorded = || praisonai::telemetry::get_collector().events().len();
    telemetry_funcs::MinimalTelemetry::new().track_error("io", "x");
    assert_eq!(recorded(), 1);
    telemetry_funcs::cleanup_telemetry_resources();
    assert_eq!(recorded(), 0);
}

#[test]
fn a_handoff_keeps_history_by_default() {
    let config = workflow_aliases::HandoffConfig {
        target: "b".into(),
        ..Default::default()
    };
    assert!(config.include_history);
}

// --- one type under several names -------------------------------------------

#[test]
fn twins_are_the_same_type() {
    let tool = praisonai::ToolSchema {
        name: "t".into(),
        description: "d".into(),
        parameters: json!({}),
    };
    let tool: praisonai::protocols::ToolSchema = tool;
    let tool: praisonai::ParityToolDefinition = tool;
    let tool: plugins::ToolDefinition = tool;
    let _: praisonai::ToolDefinition = tool;
    let message = praisonai::LLMMessage {
        role: "user".into(),
        content: "hi".into(),
    };
    let message: plugins::LLMMessage = message;
    let _: praisonai::LlmMessage = message;
}

// --- names and dictionaries -------------------------------------------------

/// Every variant prints the name that it has in JSON.
#[rustfmt::skip]
#[test]
fn enums_are_displayed_as_in_json() {
    fn check<T: std::fmt::Display + serde::Serialize>(variants: &[T], names: &[&str]) {
        assert_eq!(variants.len(), names.len());
        for (variant, name) in variants.iter().zip(names) {
            assert_eq!(variant.to_string(), *name);
            assert_eq!(json!(variant), *name);
        }
    }
    use bots::MessageType as M;
    check(
        &[
            M::Text, M::Image, M::Audio, M::Video, M::File, M::Location, M::Sticker,
            M::Command, M::Callback, M::Reaction, M::Reply, M::Edit, M::Delete,
        ],
        &[
            "text", "image", "audio", "video", "file", "location", "sticker",
            "command", "callback", "reaction", "reply", "edit", "delete",
        ],
    );
    use EventType as E;
    check(
        &[
            E::Connect, E::Disconnect, E::Reconnect, E::SessionStart, E::SessionEnd,
            E::SessionUpdate, E::AgentRegister, E::AgentUnregister, E::AgentStatus,
            E::Message, E::MessageAck, E::Typing, E::Health, E::Error, E::Broadcast,
        ],
        &[
            "connect", "disconnect", "reconnect", "session_start", "session_end",
            "session_update", "agent_register", "agent_unregister", "agent_status",
            "message", "message_ack", "typing", "health", "error", "broadcast",
        ],
    );
    use praisonai::streaming::StreamEventType as S;
    check(
        &[
            S::RequestStart, S::HeadersReceived, S::FirstToken, S::DeltaText,
            S::DeltaToolCall, S::ToolCallEnd, S::LastToken, S::StreamEnd, S::Error,
        ],
        &[
            "request_start", "headers_received", "first_token", "delta_text",
            "delta_tool_call", "tool_call_end", "last_token", "stream_end", "error",
        ],
    );
    use praisonai::hooks::HookEvent as H;
    check(
        &[
            H::BeforeTool, H::AfterTool, H::BeforeAgent, H::AfterAgent, H::BeforeLlm, H::AfterLlm,
            H::SessionStart, H::SessionEnd, H::OnError, H::OnRetry, H::OnInit, H::OnShutdown,
        ],
        &[
            "before_tool", "after_tool", "before_agent", "after_agent", "before_llm", "after_llm",
            "session_start", "session_end", "on_error", "on_retry", "on_init", "on_shutdown",
        ],
    );
    use praisonai::display::DisplayType as D;
    check(
        &[
            D::Interaction, D::SelfReflection, D::ToolCall, D::Error,
            D::Generating, D::Instruction, D::Reasoning, D::Working,
        ],
        &[
            "interaction", "self_reflection", "tool_call", "error",
            "generating", "instruction", "reasoning", "working",
        ],
    );
    use SandboxStatus as B;
    check(
        &[B::Pending, B::Running, B::Completed, B::Failed, B::Timeout, B::Killed],
        &["pending", "running", "completed", "failed", "timeout", "killed"],
    );
    use praisonai::llm::Role as R;
    check(
        &[R::System, R::User, R::Assistant, R::Tool],
        &["system", "user", "assistant", "tool"],
    );
    use praisonai::guardrails::GuardrailAction as G;
    check(
        &[G::Stop, G::Retry, G::Warn, G::Skip, G::Fallback],
        &["stop", "retry", "warn", "skip", "fallback"],
    );
    use extras::Provider as P;
    check(&[P::OpenAI, P::Gemini, P::LiteLLM], &["openai", "gemini", "litellm"]);
}

fn map(value: Value) -> HashMap<String, Value> {
    serde_json::from_value(value).unwrap()
}

#[test]
fn bot_and_gateway_types_convert_to_dictionaries() {
    let user = bots::BotUser::new("u");
    let unset = json!({"user_id": "u", "username": null, "display_name": null,
                       "is_bot": false, "metadata": {}});
    assert_eq!(user.to_dict(), map(unset));
    let user = user.username("n").display_name("N").is_bot(true).metadata("k", json!([1]));
    let user_dict = json!({"user_id": "u", "username": "n", "display_name": "N",
                           "is_bot": true, "metadata": {"k": [1]}});
    assert_eq!(user.to_dict(), map(user_dict.clone()));

    let channel = bots::BotChannel::new("c");
    let unset = json!({"channel_id": "c", "name": null, "channel_type": "dm", "metadata": {}});
    assert_eq!(channel.to_dict(), map(unset));
    let channel = channel.name("n").channel_type("group").metadata("k", json!(null));
    let channel_dict = json!({"channel_id": "c", "name": "n", "channel_type": "group",
                              "metadata": {"k": null}});
    assert_eq!(channel.to_dict(), map(channel_dict.clone()));

    let mut message = bots::BotMessage::new(json!({"a": 1.5}));
    (message.message_id, message.timestamp) = ("m".into(), 1.25);
    let unset = json!({"message_id": "m", "content": {"a": 1.5}, "message_type": "text",
                       "sender": null, "channel": null, "timestamp": 1.25, "reply_to": null,
                       "thread_id": null, "attachments": [], "metadata": {}});
    assert_eq!(message.to_dict(), map(unset));
    message = message.message_type(bots::MessageType::Reaction);
    (message.sender, message.channel) = (Some(user), Some(channel));
    (message.reply_to, message.thread_id) = (Some("r".into()), Some("t".into()));
    message.attachments = vec![json!("file"), json!({"id": 1})];
    message.metadata = map(json!({"k": "v"}));
    message.timestamp = f64::NAN;
    let set = json!({"message_id": "m", "content": {"a": 1.5}, "message_type": "reaction",
                     "sender": user_dict, "channel": channel_dict, "timestamp": null,
                     "reply_to": "r", "thread_id": "t", "attachments": ["file", {"id": 1}],
                     "metadata": {"k": "v"}});
    assert_eq!(message.to_dict(), map(set));

    let mut event = GatewayEvent::new(EventType::SessionStart);
    (event.event_id, event.timestamp) = ("e".into(), 1.25);
    let unset = json!({"type": "session_start", "data": {}, "event_id": "e", "timestamp": 1.25,
                       "source": null, "target": null});
    assert_eq!(event.to_dict(), map(unset));
    let event = event.data(json!([1])).source("s").target("t");
    let set = json!({"type": "session_start", "data": [1], "event_id": "e", "timestamp": 1.25,
                     "source": "s", "target": "t"});
    assert_eq!(event.to_dict(), map(set));

    let mut message = GatewayMessage::text("hi", "u", "s");
    (message.message_id, message.timestamp) = ("m".into(), 1.25);
    let unset = json!({"content": "hi", "sender_id": "u", "session_id": "s", "message_id": "m",
                       "timestamp": 1.25, "metadata": {}, "reply_to": null});
    assert_eq!(message.to_dict(), map(unset));
    let message = message.reply_to("r").metadata("k", json!({"a": 1}));
    let set = json!({"content": "hi", "sender_id": "u", "session_id": "s", "message_id": "m",
                     "timestamp": 1.25, "metadata": {"k": {"a": 1}}, "reply_to": "r"});
    assert_eq!(message.to_dict(), map(set));
}

#[test]
fn settings_and_results_convert_to_dictionaries() {
    let limits = json!({"memory_mb": 1, "cpu_percent": 2, "timeout_seconds": 3,
                        "max_processes": 4, "max_open_files": 5, "network_enabled": true,
                        "disk_write_mb": 6});
    let set = ResourceLimits::new().memory_mb(1).cpu_percent(2).timeout_seconds(3);
    let set = set.max_processes(4).max_open_files(5).network_enabled(true).disk_write_mb(6);
    assert_eq!(set.to_dict(), map(limits));

    let mut result = SandboxResult::new();
    result.execution_id = "x".into();
    let unset = json!({"execution_id": "x", "status": "pending", "exit_code": null, "stdout": "",
                       "stderr": "", "duration_seconds": 0.0, "started_at": null,
                       "completed_at": null, "error": null, "metadata": {}});
    assert_eq!(result.to_dict(), map(unset));
    let result = SandboxResult {
        execution_id: "x".into(),
        status: SandboxStatus::Killed,
        exit_code: Some(-9),
        stdout: "out".into(),
        stderr: "err".into(),
        duration_seconds: 0.5,
        started_at: Some(1.0),
        completed_at: Some(1.5),
        error: Some("e".into()),
        metadata: map(json!({"k": 1})),
    };
    let set = json!({"execution_id": "x", "status": "killed", "exit_code": -9, "stdout": "out",
                     "stderr": "err", "duration_seconds": 0.5, "started_at": 1.0,
                     "completed_at": 1.5, "error": "e", "metadata": {"k": 1}});
    assert_eq!(result.to_dict(), map(set));

    let config = HandoffConfig::new().context_policy(ContextPolicy::LastN).max_context_tokens(1);
    let config = config.max_context_messages(2).preserve_system(false).timeout_seconds(3.5);
    let config = config.max_concurrent(4).detect_cycles(false).max_depth(5).async_mode();
    let set = json!({"context_policy": "lastn", "max_context_tokens": 1,
                     "max_context_messages": 2, "preserve_system": false, "timeout_seconds": 3.5,
                     "max_concurrent": 4, "detect_cycles": false, "max_depth": 5,
                     "async_mode": true});
    assert_eq!(config.to_map(), map(set));

    let budget = ThinkingBudget::new().build();
    let unset = json!({"max_tokens": 8000, "max_time_seconds": null, "adaptive": true,
                       "level": null, "min_tokens": 1000, "complexity_multiplier": 1.0});
    assert_eq!(budget.to_map(), map(unset));
    let budget = ThinkingBudget {
        max_tokens: 1,
        max_time_seconds: Some(2.5),
        adaptive: false,
        level: Some(BudgetLevel::High),
        min_tokens: 3,
        complexity_multiplier: 0.5,
    };
    let set = json!({"max_tokens": 1, "max_time_seconds": 2.5, "adaptive": false,
                     "level": "high", "min_tokens": 3, "complexity_multiplier": 0.5});
    assert_eq!(budget.to_map(), map(set));
}
