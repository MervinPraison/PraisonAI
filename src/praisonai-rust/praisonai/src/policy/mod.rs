//! Policy Module for PraisonAI Rust SDK.
//!
//! Provides policy engine for controlling agent behavior.
//!
//! # How rules combine
//!
//! Rules run in priority order, highest first, and each one sees the text as
//! redacted by the rules before it. The most severe action wins: `Block`, then
//! `RequireApproval`, `Redact`, `Warn`. `Allow` and `Log` never exempt content
//! from another rule. To block on something that is also redacted, give the
//! blocking rule the higher priority.
//!
//! A rule that cannot be evaluated (invalid pattern, empty keyword) blocks
//! everything. Use [`PolicyEngine::try_add_rule`] to get an error instead.
//!
//! # Example
//!
//! ```
//! use praisonai::policy::{PolicyEngine, PolicyRule, PolicyAction};
//!
//! let mut engine = PolicyEngine::new();
//! engine.try_add_rule(PolicyRule::new("no-pii")
//!     .pattern(r"\b\d{3}-\d{2}-\d{4}\b")
//!     .action(PolicyAction::Block))?;
//! assert!(!engine.check("SSN 123-45-6789").passed);
//! # Ok::<(), praisonai::Error>(())
//! ```
//!
//! The engine is also a [`Hook`], so it can guard an agent's tools and model
//! calls: `registry.add_async_hook(HookEvent::BeforeTool, engine)`.

use crate::error::{Error, Result};
use crate::hooks::{Hook, HookEvent, HookInput, HookResult};
use async_trait::async_trait;
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

// =============================================================================
// POLICY ACTION
// =============================================================================

/// Action to take when a policy is triggered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PolicyAction {
    /// Allow the action
    #[default]
    Allow,
    /// Block the action
    Block,
    /// Warn but allow
    Warn,
    /// Require approval
    RequireApproval,
    /// Redact sensitive content
    Redact,
    /// Log and allow
    Log,
}

// =============================================================================
// POLICY RESULT
// =============================================================================

/// Result of a policy check.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyResult {
    /// Whether the check passed
    pub passed: bool,
    /// Action to take
    pub action: PolicyAction,
    /// Rule that was triggered (if any)
    pub triggered_rule: Option<String>,
    /// Message
    pub message: Option<String>,
    /// Modified content (if redacted)
    pub modified_content: Option<String>,
}

impl PolicyResult {
    /// Which rule was triggered, and what it says.
    pub(crate) fn reason(&self) -> String {
        format!(
            "policy rule '{}': {}",
            self.triggered_rule.as_deref().unwrap_or_default(),
            self.message.as_deref().unwrap_or_default()
        )
    }

    /// Create a passing result.
    pub fn pass() -> Self {
        Self {
            passed: true,
            action: PolicyAction::Allow,
            triggered_rule: None,
            message: None,
            modified_content: None,
        }
    }

    /// Create a blocking result.
    pub fn block(rule: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            passed: false,
            action: PolicyAction::Block,
            triggered_rule: Some(rule.into()),
            message: Some(message.into()),
            modified_content: None,
        }
    }

    /// Create a warning result.
    pub fn warn(rule: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            passed: true,
            action: PolicyAction::Warn,
            triggered_rule: Some(rule.into()),
            message: Some(message.into()),
            modified_content: None,
        }
    }

    /// Create a redact result.
    pub fn redact(rule: impl Into<String>, modified: impl Into<String>) -> Self {
        Self {
            passed: true,
            action: PolicyAction::Redact,
            triggered_rule: Some(rule.into()),
            message: None,
            modified_content: Some(modified.into()),
        }
    }

    /// Take over `other` if its action is more severe. Its content is left
    /// out: it covers only the part that `other` was about.
    fn raise_to(&mut self, other: PolicyResult) {
        if severity(other.action) > severity(self.action) {
            *self = PolicyResult {
                modified_content: None,
                ..other
            };
        }
    }
}

// =============================================================================
// POLICY RULE
// =============================================================================

/// The compiled form of a rule's pattern and keywords.
#[derive(Debug)]
struct Matchers {
    pattern: Option<Regex>,
    keywords: Vec<Regex>,
}

impl Matchers {
    fn compile(rule: &PolicyRule) -> std::result::Result<Self, String> {
        let pattern = rule
            .pattern
            .as_deref()
            .map(Regex::new)
            .transpose()
            .map_err(|e| format!("policy rule '{}' has an invalid pattern: {e}", rule.name))?;
        let keywords = rule
            .keywords
            .iter()
            .map(|keyword| {
                if keyword.is_empty() {
                    return Err(format!("policy rule '{}' has an empty keyword", rule.name));
                }
                // One case-insensitive regex both finds and redacts, so what
                // is found is always what gets redacted.
                RegexBuilder::new(&regex::escape(keyword))
                    .case_insensitive(true)
                    .build()
                    .map_err(|e| format!("policy rule '{}': {e}", rule.name))
            })
            .collect::<std::result::Result<_, _>>()?;
        Ok(Self { pattern, keywords })
    }

    fn is_match(&self, content: &str) -> bool {
        self.pattern
            .iter()
            .chain(&self.keywords)
            .any(|re| re.is_match(content))
    }

    /// Replace every match. Matches are all found in the original text and
    /// overlapping ones are merged, so no part of one is left behind.
    fn redact(&self, content: &str, replacement: &str) -> String {
        let mut spans: Vec<(usize, usize, String)> = Vec::new();
        for captures in self.pattern.iter().flat_map(|re| re.captures_iter(content)) {
            if let Some(found) = captures.get(0) {
                let mut text = String::new();
                captures.expand(replacement, &mut text);
                spans.push((found.start(), found.end(), text));
            }
        }
        for found in self.keywords.iter().flat_map(|re| re.find_iter(content)) {
            spans.push((found.start(), found.end(), replacement.to_string()));
        }
        spans.retain(|(start, end, _)| start < end);
        spans.sort_by_key(|(start, end, _)| (*start, std::cmp::Reverse(*end)));

        let mut result = String::with_capacity(content.len());
        let mut done = 0;
        for (start, end, text) in spans {
            if start >= done {
                result.push_str(&content[done..start]);
                result.push_str(&text);
            }
            done = done.max(end);
        }
        result.push_str(&content[done..]);
        result
    }
}

/// A policy rule.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyRule {
    /// Rule name
    pub name: String,
    /// Rule description
    pub description: Option<String>,
    /// Pattern to match (regex)
    pub pattern: Option<String>,
    /// Keywords to match, in any case
    pub keywords: Vec<String>,
    /// Action to take
    pub action: PolicyAction,
    /// Whether the rule is enabled
    pub enabled: bool,
    /// Priority (higher = checked first)
    pub priority: i32,
    /// Replacement text for redaction. For `pattern` matches, `$1` or
    /// `${name}` inserts a capture group; write `$$` for a dollar sign.
    pub replacement: Option<String>,
}

impl PolicyRule {
    /// Create a new rule.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: None,
            pattern: None,
            keywords: Vec::new(),
            action: PolicyAction::Block,
            enabled: true,
            priority: 0,
            replacement: None,
        }
    }

    /// Set description.
    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.description = Some(desc.into());
        self
    }

    /// Set pattern.
    pub fn pattern(mut self, pattern: impl Into<String>) -> Self {
        self.pattern = Some(pattern.into());
        self
    }

    /// Add keyword.
    pub fn keyword(mut self, keyword: impl Into<String>) -> Self {
        self.keywords.push(keyword.into());
        self
    }

    /// Set action.
    pub fn action(mut self, action: PolicyAction) -> Self {
        self.action = action;
        self
    }

    /// Set priority.
    pub fn priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Set replacement.
    pub fn replacement(mut self, replacement: impl Into<String>) -> Self {
        self.replacement = Some(replacement.into());
        self
    }

    /// Enable the rule.
    pub fn enable(&mut self) {
        self.enabled = true;
    }

    /// Disable the rule.
    pub fn disable(&mut self) {
        self.enabled = false;
    }

    /// Check that the rule can be evaluated.
    pub fn validate(&self) -> Result<()> {
        Matchers::compile(self).map(|_| ()).map_err(Error::config)
    }

    /// Check if content matches this rule. A rule that cannot be evaluated
    /// matches everything.
    pub fn matches(&self, content: &str) -> bool {
        self.enabled && Matchers::compile(self).map_or(true, |m| m.is_match(content))
    }

    /// Apply the rule to content.
    pub fn apply(&self, content: &str) -> PolicyResult {
        self.apply_with(&Matchers::compile(self), content)
    }

    fn apply_with(
        &self,
        matchers: &std::result::Result<Matchers, String>,
        content: &str,
    ) -> PolicyResult {
        if !self.enabled {
            return PolicyResult::pass();
        }
        let matchers = match matchers {
            Ok(matchers) => matchers,
            Err(error) => return PolicyResult::block(&self.name, error),
        };
        if !matchers.is_match(content) {
            return PolicyResult::pass();
        }

        let message = |default: &str| self.description.clone().unwrap_or(default.to_string());
        match self.action {
            PolicyAction::Block => PolicyResult::block(&self.name, message("Policy violation")),
            PolicyAction::Warn => PolicyResult::warn(&self.name, message("Policy warning")),
            PolicyAction::Redact => {
                let replacement = self.replacement.as_deref().unwrap_or("[REDACTED]");
                PolicyResult::redact(&self.name, matchers.redact(content, replacement))
            }
            PolicyAction::Allow => PolicyResult::pass(),
            PolicyAction::Log => {
                // Only the rule: the content may be what must not be logged.
                tracing::info!(rule = %self.name, "policy rule matched");
                PolicyResult::pass()
            }
            PolicyAction::RequireApproval => PolicyResult {
                action: PolicyAction::RequireApproval,
                ..PolicyResult::block(&self.name, message("Requires approval"))
            },
        }
    }
}

// =============================================================================
// POLICY ENGINE
// =============================================================================

/// A rule with its matchers, compiled on first use.
#[derive(Debug)]
struct Entry {
    rule: PolicyRule,
    matchers: OnceLock<std::result::Result<Matchers, String>>,
}

impl Entry {
    fn apply(&self, content: &str) -> PolicyResult {
        let matchers = self.matchers.get_or_init(|| Matchers::compile(&self.rule));
        self.rule.apply_with(matchers, content)
    }
}

/// Engine for evaluating policies.
#[derive(Debug)]
pub struct PolicyEngine {
    /// Rules
    rules: Vec<Entry>,
    /// Whether the engine is enabled
    enabled: bool,
    /// False if `get_rule_mut` may have changed a rule's priority out of order.
    sorted: bool,
}

impl Default for PolicyEngine {
    fn default() -> Self {
        Self::new()
    }
}

/// How strongly an action overrides the others.
fn severity(action: PolicyAction) -> u8 {
    match action {
        PolicyAction::Allow | PolicyAction::Log => 0,
        PolicyAction::Warn => 1,
        PolicyAction::Redact => 2,
        PolicyAction::RequireApproval => 3,
        PolicyAction::Block => 4,
    }
}

impl PolicyEngine {
    /// Create a new engine.
    pub fn new() -> Self {
        Self {
            rules: Vec::new(),
            enabled: true,
            sorted: true,
        }
    }

    /// Enable the engine.
    pub fn enable(&mut self) {
        self.enabled = true;
    }

    /// Disable the engine.
    pub fn disable(&mut self) {
        self.enabled = false;
    }

    fn insert_compiled(&mut self, rule: PolicyRule, compiled: std::result::Result<Matchers, String>) {
        if let Err(error) = &compiled {
            tracing::error!(%error, "invalid policy rule; it will block all content");
        } else if rule.enabled
            && rule.action != PolicyAction::Allow
            && rule.pattern.is_none()
            && rule.keywords.is_empty()
        {
            tracing::warn!(
                rule = %rule.name,
                "a policy rule matches nothing without a pattern or keywords"
            );
        }
        self.rules.push(Entry {
            rule,
            matchers: OnceLock::from(compiled),
        });
        self.rules
            .sort_by_key(|e| std::cmp::Reverse(e.rule.priority));
        self.sorted = true;
    }

    /// Add a rule. One without a pattern and keywords matches nothing; a warning
    /// is logged unless it is disabled or allows. A rule that cannot be evaluated is kept and blocks
    /// everything; [`try_add_rule`](Self::try_add_rule) rejects it instead.
    pub fn add_rule(&mut self, rule: PolicyRule) {
        let compiled = Matchers::compile(&rule);
        self.insert_compiled(rule, compiled);
    }

    /// Add a rule, or return an error if it cannot be evaluated.
    pub fn try_add_rule(&mut self, rule: PolicyRule) -> Result<()> {
        let compiled = Matchers::compile(&rule).map_err(Error::config)?;
        self.insert_compiled(rule, Ok(compiled));
        Ok(())
    }

    /// Remove a rule by name.
    pub fn remove_rule(&mut self, name: &str) -> Option<PolicyRule> {
        let pos = self.rules.iter().position(|e| e.rule.name == name)?;
        Some(self.rules.remove(pos).rule)
    }

    /// Get a rule by name.
    pub fn get_rule(&self, name: &str) -> Option<&PolicyRule> {
        self.rules.iter().map(|e| &e.rule).find(|r| r.name == name)
    }

    /// Get mutable rule by name.
    pub fn get_rule_mut(&mut self, name: &str) -> Option<&mut PolicyRule> {
        let entry = self.rules.iter_mut().find(|e| e.rule.name == name)?;
        // The caller may change the pattern, keywords, or priority.
        entry.matchers = OnceLock::new();
        self.sorted = false;
        Some(&mut entry.rule)
    }

    /// List all rules.
    pub fn list_rules(&self) -> Vec<&PolicyRule> {
        self.rules.iter().map(|e| &e.rule).collect()
    }

    /// Check content against all rules and report the most severe action.
    ///
    /// On `Redact`, `modified_content` has every redaction applied and must
    /// be used in place of the original.
    pub fn check(&self, content: &str) -> PolicyResult {
        self.evaluate(content).0
    }

    /// Check content, and return it with every redaction applied.
    pub fn check_and_redact(&self, content: &str) -> (PolicyResult, String) {
        let (result, text, _) = self.evaluate(content);
        (result, text.into_owned())
    }

    /// Also names the first rule that redacted something, which a more severe
    /// action hides from the result.
    fn evaluate<'a, 'b>(&'b self, content: &'a str) -> (PolicyResult, Cow<'a, str>, Option<&'b str>) {
        let mut redacted_by: Option<&'b str> = None;
        let mut text = Cow::Borrowed(content);
        let mut worst = PolicyResult::pass();
        if !self.enabled || self.rules.is_empty() {
            return (worst, text, redacted_by);
        }

        let mut apply_entry = |entry: &'b Entry| -> bool {
            let mut result = entry.apply(&text);
            if let Some(redacted) = result.modified_content.take() {
                text = Cow::Owned(redacted);
                redacted_by.get_or_insert(entry.rule.name.as_str());
            }
            worst.raise_to(result);
            worst.action == PolicyAction::Block
        };

        if self.sorted {
            for entry in &self.rules {
                if apply_entry(entry) {
                    break;
                }
            }
        } else {
            // A priority may have been changed through `get_rule_mut`.
            let mut rules: Vec<_> = self.rules.iter().collect();
            rules.sort_by_key(|e| std::cmp::Reverse(e.rule.priority));
            for entry in rules {
                if apply_entry(entry) {
                    break;
                }
            }
        }
        if worst.action == PolicyAction::Redact {
            worst.modified_content = Some(text.as_ref().to_string());
        }
        (worst, text, redacted_by)
    }

    /// Check every string, number and object key inside a JSON value, and
    /// return the value with every redaction applied.
    ///
    /// Each is checked on its own, so a pattern cannot span two fields. A key
    /// cannot be redacted without changing the structure, so a `Redact` match
    /// on a key blocks, also when another rule only asks for approval.
    pub fn check_value(&self, value: &serde_json::Value) -> (PolicyResult, serde_json::Value) {
        let mut value = value.clone();
        let mut worst = PolicyResult::pass();
        self.check_json(&mut value, &mut worst);
        (worst, value)
    }

    fn check_json(&self, value: &mut serde_json::Value, worst: &mut PolicyResult) {
        use serde_json::Value;
        match value {
            Value::Null | Value::Bool(_) => {}
            Value::String(text) => {
                let (result, redacted, redacted_by) = self.evaluate(text);
                worst.raise_to(result);
                if redacted_by.is_some() && redacted.as_ref() != text.as_str() {
                    *text = redacted.into_owned();
                }
            }
            Value::Number(num) => {
                let text = num.to_string();
                let (result, redacted, redacted_by) = self.evaluate(&text);
                worst.raise_to(result);
                if redacted_by.is_some() && redacted.as_ref() != text.as_str() {
                    *value = Value::String(redacted.into_owned());
                }
            }
            Value::Array(items) => {
                for item in items {
                    self.check_json(item, worst);
                }
            }
            Value::Object(fields) => {
                for (key, field) in fields {
                    let (result, _, redacted_by) = self.evaluate(key);
                    worst.raise_to(result);
                    if let Some(rule) = redacted_by {
                        let reason = "a field name cannot be redacted";
                        worst.raise_to(PolicyResult::block(rule, reason));
                    }
                    self.check_json(field, worst);
                }
            }
        }
    }

    /// Get rule count.
    pub fn rule_count(&self) -> usize {
        self.rules.len()
    }

    /// Clear all rules.
    pub fn clear(&mut self) {
        self.rules.clear();
        self.sorted = true;
    }
}

/// Lets a policy guard an agent.
///
/// `Block` denies, `RequireApproval` asks, and `Redact` changes the input. On
/// `BeforeTool` the rules see the tool name and arguments, on the other events
/// the message and everything in `extra` (tool result, message list).
#[async_trait]
impl Hook for PolicyEngine {
    async fn run(&self, input: &HookInput) -> Result<HookResult> {
        let mut worst = PolicyResult::pass();
        let mut changes = HashMap::new();

        if input.event_name == HookEvent::BeforeTool.to_string() {
            if let Some(name) = &input.tool_name {
                let result = self.check(name);
                // A name is not content: there is nothing to redact in it.
                if result.action != PolicyAction::Redact {
                    worst.raise_to(result);
                }
            }
            if let Some(args) = &input.tool_args {
                let (result, redacted) = self.check_value(args);
                worst.raise_to(result);
                if &redacted != args {
                    let serde_json::Value::Object(fields) = redacted else {
                        return Ok(HookResult::deny(
                            "policy cannot redact arguments that are not an object",
                        ));
                    };
                    changes.extend(fields.into_iter().filter(|(k, v)| args.get(k) != Some(v)));
                }
            }
        } else {
            if let Some(message) = &input.message {
                let (result, redacted) = self.check_and_redact(message);
                worst.raise_to(result);
                if &redacted != message {
                    changes.insert("message".to_string(), redacted.into());
                }
            }
            for (key, value) in &input.extra {
                let (result, redacted) = self.check_value(value);
                worst.raise_to(result);
                if &redacted != value {
                    changes.insert(key.clone(), redacted);
                }
            }
        }

        let reason = worst.reason();
        let mut result = match worst.action {
            PolicyAction::Block => HookResult::deny(reason),
            PolicyAction::RequireApproval => HookResult::ask(reason),
            PolicyAction::Warn => {
                tracing::warn!("{reason}");
                HookResult::allow()
            }
            _ => HookResult::allow(),
        };
        if !changes.is_empty() {
            result.modified_input = Some(changes);
        }
        Ok(result)
    }
}

// =============================================================================
// BUILT-IN RULES
// =============================================================================

/// Create a rule to block PII (Social Security Numbers).
pub fn ssn_rule() -> PolicyRule {
    PolicyRule::new("no-ssn")
        .description("Block Social Security Numbers")
        .pattern(r"\b\d{3}-\d{2}-\d{4}\b")
        .action(PolicyAction::Redact)
        .replacement("[SSN REDACTED]")
}

/// Create a rule to block credit card numbers.
pub fn credit_card_rule() -> PolicyRule {
    PolicyRule::new("no-credit-card")
        .description("Block credit card numbers")
        .pattern(r"\b(?:\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}|3[47]\d{2}[- ]?\d{6}[- ]?\d{5})\b")
        .action(PolicyAction::Redact)
        .replacement("[CARD REDACTED]")
}

/// Create a rule to block email addresses.
pub fn email_rule() -> PolicyRule {
    PolicyRule::new("no-email")
        .description("Block email addresses")
        .pattern(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
        .action(PolicyAction::Redact)
        .replacement("[EMAIL REDACTED]")
}

/// Create a rule to block phone numbers.
pub fn phone_rule() -> PolicyRule {
    PolicyRule::new("no-phone")
        .description("Block phone numbers")
        .pattern(r"(?:\(\d{3}\)|\b\d{3})[-. ]?\d{3}[-. ]?\d{4}\b")
        .action(PolicyAction::Redact)
        .replacement("[PHONE REDACTED]")
}

/// Create a rule to block profanity.
pub fn profanity_rule(words: Vec<String>) -> PolicyRule {
    let mut rule = PolicyRule::new("no-profanity")
        .description("Block profanity")
        .action(PolicyAction::Block);

    for word in words {
        rule = rule.keyword(word);
    }

    rule
}

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_policy_rule_new() {
        let rule = PolicyRule::new("test-rule");
        assert_eq!(rule.name, "test-rule");
        assert!(rule.enabled);
    }

    #[test]
    fn test_policy_rule_pattern() {
        let rule = PolicyRule::new("ssn")
            .pattern(r"\d{3}-\d{2}-\d{4}")
            .action(PolicyAction::Block);

        assert!(rule.matches("My SSN is 123-45-6789"));
        assert!(!rule.matches("No SSN here"));
    }

    #[test]
    fn test_policy_rule_keyword() {
        let rule = PolicyRule::new("bad-word")
            .keyword("secret")
            .action(PolicyAction::Block);

        assert!(rule.matches("This is a secret message"));
        assert!(!rule.matches("This is a public message"));
    }

    #[test]
    fn test_policy_rule_redact() {
        let rule = PolicyRule::new("ssn")
            .pattern(r"\d{3}-\d{2}-\d{4}")
            .action(PolicyAction::Redact)
            .replacement("[REDACTED]");

        let result = rule.apply("My SSN is 123-45-6789");
        assert!(result.passed);
        assert_eq!(result.action, PolicyAction::Redact);
        assert_eq!(
            result.modified_content,
            Some("My SSN is [REDACTED]".to_string())
        );
    }

    #[test]
    fn test_policy_engine() {
        let mut engine = PolicyEngine::new();
        engine.add_rule(
            PolicyRule::new("test")
                .keyword("blocked")
                .action(PolicyAction::Block),
        );

        let result = engine.check("This is blocked content");
        assert!(!result.passed);

        let result = engine.check("This is allowed content");
        assert!(result.passed);
    }

    #[test]
    fn test_policy_engine_priority() {
        let mut engine = PolicyEngine::new();
        engine.add_rule(
            PolicyRule::new("low")
                .keyword("test")
                .action(PolicyAction::Warn)
                .priority(1),
        );
        engine.add_rule(
            PolicyRule::new("high")
                .keyword("test")
                .action(PolicyAction::Block)
                .priority(10),
        );

        let result = engine.check("This is a test");
        assert!(!result.passed);
        assert_eq!(result.triggered_rule, Some("high".to_string()));
    }

    #[test]
    fn test_policy_engine_disabled() {
        let mut engine = PolicyEngine::new();
        engine.add_rule(
            PolicyRule::new("test")
                .keyword("blocked")
                .action(PolicyAction::Block),
        );
        engine.disable();

        let result = engine.check("This is blocked content");
        assert!(result.passed);
    }

    #[test]
    fn test_ssn_rule() {
        let rule = ssn_rule();
        assert!(rule.matches("SSN: 123-45-6789"));
        assert!(!rule.matches("No SSN here"));
    }

    #[test]
    fn test_credit_card_rule() {
        let rule = credit_card_rule();
        assert!(rule.matches("Card: 1234-5678-9012-3456"));
        assert!(rule.matches("Card: 1234567890123456"));
    }

    #[test]
    fn test_email_rule() {
        let rule = email_rule();
        assert!(rule.matches("Email: test@example.com"));
        assert!(!rule.matches("No email here"));
    }

    #[test]
    fn test_check_and_redact() {
        let mut engine = PolicyEngine::new();
        engine.add_rule(ssn_rule());

        let (result, modified) = engine.check_and_redact("My SSN is 123-45-6789");
        assert!(result.passed);
        assert!(modified.contains("[SSN REDACTED]"));
        assert!(!modified.contains("123-45-6789"));
    }

    #[test]
    fn an_invalid_rule_is_an_error_when_built() {
        let mut engine = PolicyEngine::new();
        let error = engine
            .try_add_rule(PolicyRule::new("broken").pattern("("))
            .unwrap_err();
        assert!(error.to_string().contains("broken"));
        assert!(engine
            .try_add_rule(PolicyRule::new("e").keyword(""))
            .is_err());
        assert_eq!(engine.rule_count(), 0);
    }

    #[test]
    fn a_pattern_changed_in_place_is_recompiled() {
        let mut engine = PolicyEngine::new();
        engine.add_rule(PolicyRule::new("r").pattern("old"));
        assert!(!engine.check("old").passed);
        engine.get_rule_mut("r").unwrap().pattern = Some("new".into());
        assert!(engine.check("old").passed);
        assert!(!engine.check("new").passed);
    }

    #[test]
    fn built_in_rules_cover_common_formats() {
        let amex = credit_card_rule().apply("3782 822463 10005");
        assert_eq!(amex.modified_content.as_deref(), Some("[CARD REDACTED]"));
        for phone in ["(555) 123-4567", "555 123 4567", "555.123.4567"] {
            let result = phone_rule().apply(phone);
            assert_eq!(result.modified_content.as_deref(), Some("[PHONE REDACTED]"));
        }
    }

    #[test]
    fn values_are_checked_and_redacted_at_any_depth() {
        let mut engine = PolicyEngine::new();
        engine.add_rule(credit_card_rule());
        let (result, value) = engine.check_value(&serde_json::json!({
            "a": [{"card": 1234567890123456u64}, "x 1234-5678-9012-3456", 7, null]
        }));
        assert_eq!(result.action, PolicyAction::Redact);
        assert_eq!(
            value,
            serde_json::json!({"a": [{"card": "[CARD REDACTED]"}, "x [CARD REDACTED]", 7, null]})
        );

        let (result, _) = engine.check_value(&serde_json::json!({"1234567890123456": 1}));
        assert!(!result.passed);
    }

    #[test]
    fn a_key_that_needs_redaction_blocks_even_if_another_rule_asks() {
        // The order of the rules must not matter.
        for priority in [-1, 1] {
            let mut engine = PolicyEngine::new();
            engine.add_rule(ssn_rule());
            engine.add_rule(
                PolicyRule::new("prod")
                    .keyword("production")
                    .action(PolicyAction::RequireApproval)
                    .priority(priority),
            );
            let check = |key: &str| {
                let value = serde_json::json!({ "a": [{ key: 1 }] });
                engine.check_value(&value).0
            };
            let result = check("production 123-45-6789");
            assert_eq!(result.action, PolicyAction::Block);
            assert!(!result.passed);
            assert_eq!(result.triggered_rule.as_deref(), Some("no-ssn"));
            assert!(!result.reason().contains("6789"));

            assert_eq!(check("production").action, PolicyAction::RequireApproval);
            assert_eq!(check("123-45-6789").action, PolicyAction::Block);
            assert!(check("name").passed);
        }
    }

    #[tokio::test]
    async fn the_engine_guards_tools_as_a_hook() {
        use crate::hooks::{HookDecision, HookRegistry};
        let mut engine = PolicyEngine::new();
        engine.add_rule(ssn_rule());
        engine.add_rule(
            PolicyRule::new("shell")
                .pattern("^bash$")
                .description("no shell"),
        );
        engine.add_rule(
            PolicyRule::new("prod")
                .keyword("production")
                .action(PolicyAction::RequireApproval),
        );
        let engine = std::sync::Arc::new(engine);

        let mut registry = HookRegistry::new();
        registry.add_async_hook(HookEvent::BeforeTool, engine.clone());
        registry.add_async_hook(HookEvent::AfterTool, engine);

        let call = |name: &str, args| {
            let input = HookInput::new(HookEvent::BeforeTool, "s").with_tool(name, args);
            registry.run(HookEvent::BeforeTool, input)
        };
        let denied = call("bash", serde_json::json!({})).await.result;
        assert_eq!(denied.decision, HookDecision::Deny);
        assert!(denied.reason.unwrap().contains("no shell"));

        // The redaction still reaches the input when approval is needed.
        let ask = call(
            "db",
            serde_json::json!({"on": "production", "ssn": "123-45-6789"}),
        )
        .await;
        assert_eq!(ask.result.decision, HookDecision::Ask);
        assert_eq!(
            ask.input.tool_args,
            Some(serde_json::json!({"on": "production", "ssn": "[SSN REDACTED]"}))
        );

        let input = HookInput::new(HookEvent::AfterTool, "s")
            .with_tool("db", serde_json::json!({}))
            .with_tool_result(serde_json::json!({"rows": ["123-45-6789"]}));
        let after = registry.run(HookEvent::AfterTool, input).await;
        assert_eq!(
            after.input.extra["tool_result"],
            serde_json::json!({"rows": ["[SSN REDACTED]"]})
        );
    }
}
