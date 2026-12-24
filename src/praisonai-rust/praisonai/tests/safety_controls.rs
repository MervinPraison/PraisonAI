//! Safety controls must fail closed.

use praisonai::guardrails::{Guardrail, GuardrailAction, GuardrailConfig, LengthGuardrail};
use praisonai::hooks::{HookDecision, HookEvent, HookInput, HookRegistry, HookResult};
use praisonai::policy::{PolicyAction, PolicyEngine, PolicyRule};
use praisonai::{GuardrailChain, PatternGuardrail};
use serde_json::json;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

fn before_tool(name: &str) -> HookInput {
    HookInput::new(HookEvent::BeforeTool, "s").with_tool(name, json!({"path": "/etc/passwd"}))
}

fn run(registry: &HookRegistry, name: &str) -> HookResult {
    registry.execute(HookEvent::BeforeTool, &before_tool(name))
}

// --- hooks -----------------------------------------------------------------

#[test]
fn ask_is_not_allow() {
    let mut registry = HookRegistry::new();
    registry.add_hook(HookEvent::BeforeTool, |_| HookResult::ask("sure?"));
    registry.add_hook(HookEvent::BeforeTool, |_| HookResult::allow());

    let result = run(&registry, "rm");
    assert_eq!(result.decision, HookDecision::Ask);
    assert_eq!(result.reason.as_deref(), Some("sure?"));
}

#[test]
fn a_deny_after_an_ask_wins() {
    let mut registry = HookRegistry::new();
    registry.add_hook(HookEvent::BeforeTool, |_| HookResult::ask("sure?"));
    registry.add_hook(HookEvent::BeforeTool, |_| HookResult::deny("never"));

    let result = run(&registry, "rm");
    assert!(result.is_denied());
    assert_eq!(result.reason.as_deref(), Some("never"));
}

#[test]
fn modifications_reach_the_next_hook_and_the_caller() {
    let seen = Arc::new(Mutex::new(None));
    let mut registry = HookRegistry::new();
    registry.add_hook(HookEvent::BeforeTool, |_| {
        HookResult::allow()
            .with_modified_input(HashMap::from([("path".to_string(), json!("/tmp/x"))]))
            .with_context("rewrote path")
            .suppress()
    });
    let sink = seen.clone();
    registry.add_hook(HookEvent::BeforeTool, move |input| {
        *sink.lock().unwrap() = input.tool_args.clone();
        HookResult::allow()
    });

    let result = run(&registry, "read");
    assert_eq!(*seen.lock().unwrap(), Some(json!({"path": "/tmp/x"})));
    assert_eq!(result.modified_input.unwrap()["path"], json!("/tmp/x"));
    assert_eq!(result.additional_context.as_deref(), Some("rewrote path"));
    assert!(result.suppress_output);
}

#[test]
fn a_panicking_before_hook_denies() {
    let mut registry = HookRegistry::new();
    registry.add_hook(HookEvent::BeforeTool, |_| panic!("hook bug"));
    assert!(run(&registry, "rm").is_denied());
}

#[test]
fn matchers_with_several_wildcards_or_regex_syntax_fire() {
    for (pattern, target, fires) in [
        ("fs_*_file*", "fs_write_file_v2", true),
        ("write_file|delete_file", "delete_file", true),
        ("^(write|delete)_.*$", "delete_file", true),
        ("*write*", "fs_write_file", true),
        ("fs_*_file*", "net_get", false),
        ("write_file|delete_file", "read_file", false),
        // The two halves may not share characters.
        ("ab*ba", "aba", false),
        // An invalid pattern must not switch the hook off.
        ("write_(", "write_file", true),
    ] {
        let mut registry = HookRegistry::new();
        registry.add_hook_with_matcher(HookEvent::BeforeTool, pattern, |_| HookResult::deny("no"));
        assert_eq!(
            run(&registry, target).is_denied(),
            fires,
            "{pattern} on {target}"
        );
    }
}

#[test]
fn a_matcher_does_not_disable_hooks_on_events_without_a_tool() {
    let mut registry = HookRegistry::new();
    registry.add_hook_with_matcher(HookEvent::BeforeLlm, "write_*", |_| HookResult::deny("no"));
    let input = HookInput::new(HookEvent::BeforeLlm, "s").with_message("hi");
    assert!(registry.execute(HookEvent::BeforeLlm, &input).is_denied());
}

#[test]
fn a_minimal_hook_result_deserializes() {
    let result: HookResult = serde_json::from_value(json!({"decision": "deny"})).unwrap();
    assert!(result.is_denied());
    // A result that forgot its decision is an error, not an allow.
    assert!(serde_json::from_value::<HookResult>(json!({"reason": "x"})).is_err());
}

// --- policy ----------------------------------------------------------------

#[test]
fn a_default_policy_engine_enforces_its_rules() {
    let mut engine = PolicyEngine::default();
    engine.add_rule(PolicyRule::new("r").keyword("bad"));
    assert!(!engine.check("bad").passed);
}

#[test]
fn an_invalid_policy_pattern_blocks() {
    for action in [
        PolicyAction::Block,
        PolicyAction::Redact,
        PolicyAction::Warn,
    ] {
        let mut engine = PolicyEngine::new();
        engine.add_rule(PolicyRule::new("broken").pattern("(").action(action));
        assert_eq!(engine.check("anything").action, PolicyAction::Block);
        assert!(!engine.check_and_redact("anything").0.passed);
    }
}

#[test]
fn a_warn_or_redact_does_not_hide_a_later_block() {
    for action in [PolicyAction::Warn, PolicyAction::Redact] {
        let mut engine = PolicyEngine::new();
        engine.add_rule(
            PolicyRule::new("soft")
                .keyword("foo")
                .action(action)
                .priority(10),
        );
        engine.add_rule(
            PolicyRule::new("hard")
                .keyword("bar")
                .action(PolicyAction::Block),
        );

        let result = engine.check("foo bar");
        assert_eq!(result.triggered_rule.as_deref(), Some("hard"));
        assert!(!result.passed);
    }
}

#[test]
fn check_applies_every_redaction() {
    let mut engine = PolicyEngine::new();
    engine.add_rule(
        PolicyRule::new("a")
            .keyword("foo")
            .action(PolicyAction::Redact),
    );
    engine.add_rule(
        PolicyRule::new("b")
            .keyword("bar")
            .action(PolicyAction::Redact),
    );
    let text = engine.check("foo bar").modified_content.unwrap();
    assert_eq!(text, "[REDACTED] [REDACTED]");
}

#[test]
fn check_and_redact_reports_warnings() {
    let mut engine = PolicyEngine::new();
    engine.add_rule(
        PolicyRule::new("w")
            .keyword("foo")
            .action(PolicyAction::Warn),
    );
    assert_eq!(engine.check_and_redact("foo").0.action, PolicyAction::Warn);
}

#[test]
fn keywords_are_redacted_in_any_case() {
    let rule = PolicyRule::new("k")
        .keyword("secret")
        .action(PolicyAction::Redact);
    let text = rule
        .apply("SECRET Secret é secret")
        .modified_content
        .unwrap();
    assert_eq!(text, "[REDACTED] [REDACTED] é [REDACTED]");
}

#[test]
fn overlapping_redactions_leave_no_fragment() {
    let rule = PolicyRule::new("k")
        .keyword("abc")
        .keyword("bcd")
        .keyword("redacted")
        .action(PolicyAction::Redact);
    assert_eq!(
        rule.apply("xabcdx").modified_content.unwrap(),
        "x[REDACTED]x"
    );
}

#[test]
fn a_priority_changed_in_place_is_respected() {
    let mut engine = PolicyEngine::new();
    engine.add_rule(PolicyRule::new("a").keyword("x").priority(1));
    engine.add_rule(PolicyRule::new("b").keyword("x").priority(2));
    engine.get_rule_mut("a").unwrap().priority = 3;
    assert_eq!(engine.check("x").triggered_rule.as_deref(), Some("a"));
}

// --- guardrails ------------------------------------------------------------

#[test]
fn pattern_guardrail_uses_regular_expressions() {
    let ssn = PatternGuardrail::new().must_not_match(r"\d{3}-\d{2}-\d{4}");
    assert!(ssn.validate("my ssn is 123-45-6789").is_failure());
    assert!(ssn.validate("nothing here").is_success());

    let json = PatternGuardrail::new().must_match(r"^\{.*\}$");
    assert!(json.validate("{\"a\": 1}").is_success());

    let broken = PatternGuardrail::new().must_not_match("(");
    assert!(broken.validate("anything").is_failure());
}

#[test]
fn length_guardrail_counts_characters() {
    assert!(LengthGuardrail::new()
        .max(3)
        .validate("日本語")
        .is_success());
}

struct Panics;
impl Guardrail for Panics {
    fn validate(&self, _: &str) -> praisonai::GuardrailsResult {
        panic!("guardrail bug")
    }
}

#[test]
fn a_panicking_guardrail_fails_the_chain() {
    let chain = GuardrailChain::new()
        .add(Panics)
        .config(GuardrailConfig::new().on_failure(GuardrailAction::Stop));
    assert!(chain.validate("x").is_failure());
}

// --- display and sandbox -----------------------------------------------------

/// Run `f` on its own thread so that a deadlock fails the test.
fn finishes(f: impl FnOnce() + Send + 'static) -> bool {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        f();
        let _ = tx.send(());
    });
    rx.recv_timeout(std::time::Duration::from_secs(5)).is_ok()
}

#[test]
fn callbacks_may_register_callbacks() {
    use praisonai::{display::*, ApprovalDecision, RiskLevel};

    // One test, in order: the registry is global to the process.
    assert!(finishes(|| {
        register_approval_callback(|_, _, _| {
            register_approval_callback(|_, _, _| ApprovalDecision::Deny);
            ApprovalDecision::Approve
        });
        let first = request_approval("t", &json!({}), RiskLevel::Low);
        assert_eq!(first, ApprovalDecision::Approve);
        let second = request_approval("t", &json!({}), RiskLevel::Low);
        assert_eq!(second, ApprovalDecision::Deny);

        register_display_callback(DisplayType::Error, |_| {
            clear_display_callbacks(DisplayType::Error)
        });
        display_error(None, "x");
        assert!(!has_callbacks(DisplayType::Error));
    }));
}

#[test]
fn clean_display_content_never_panics() {
    use praisonai::clean_display_content;
    assert_eq!(clean_display_content("日本語テキスト", 5), "日本...");
    assert_eq!(clean_display_content("abcdef", 2), "..");
}

#[test]
fn sandbox_config_debug_hides_environment_values() {
    let config = praisonai::SandboxConfig::subprocess().env("API_KEY", "sk-secret");
    let shown = format!("{config:?}");
    assert!(shown.contains("API_KEY"));
    assert!(!shown.contains("sk-secret"));
}
