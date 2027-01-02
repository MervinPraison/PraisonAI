//! What inspects, changes or blocks a run: hooks, policy, guardrails, approval
//! and context fitting. The loop calls them through the seams in `run.rs`.
//!
//! Everything here fails closed: a control that cannot decide denies.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde_json::Value;

use crate::context::{
    estimate_tokens_heuristic, known_model_limit, ContextConfig, ContextManager, OptimizerStrategy,
};
use crate::display::{ApprovalGate, RiskLevel};
use crate::error::{Error, Result};
use crate::guardrails::{GuardrailChain, GuardrailVerdict};
use crate::hooks::{
    Asking, HookDecision, HookEvent, HookInput, HookOutcome, HookRegistry, HookResult, MESSAGES,
    TOOL_RESULT,
};
use crate::llm::{Message, OutputSchema, Role};
use crate::policy::{PolicyAction, PolicyEngine};
use crate::tools::{ToolDefinition, ToolResult};

/// The risk of an operation nobody rated, and the least risk of one that a hook
/// or policy asks about: a tool's rating does not know what they found.
const DEFAULT_RISK: RiskLevel = RiskLevel::High;

/// Events that an agent never fires. A hook on them would wait in vain.
const NOT_FIRED: [HookEvent; 4] = [
    HookEvent::SessionEnd,
    HookEvent::OnRetry,
    HookEvent::OnInit,
    HookEvent::OnShutdown,
];

/// The controls of one agent. The default has none and does nothing.
#[derive(Default)]
pub(super) struct Controls {
    /// Run in this order, as one chain. The policy comes last, so that it sees
    /// what the other hooks made of the input.
    hooks: Vec<Arc<HookRegistry>>,
    /// The same policies, for what does not pass through a hook event.
    policies: Vec<Arc<PolicyEngine>>,
    /// The same policies, for text that replaced one they had checked.
    replaced: HookRegistry,
    pub(super) gate: ApprovalGate,
    /// Tools that always need approval, and how risky they are.
    pub(super) approvals: HashMap<String, RiskLevel>,
    pub(super) input_guardrails: GuardrailChain,
    pub(super) output_guardrails: GuardrailChain,
    context: Option<ContextManager>,
    /// Tool allowlist from configured skills. `None` means unrestricted.
    allowed_tools: Option<HashSet<String>>,
}

impl Controls {
    pub(super) fn set_allowed_tools(&mut self, tools: Option<HashSet<String>>) {
        self.allowed_tools = tools;
    }

    pub(super) fn is_tool_allowed(&self, name: &str) -> bool {
        self.allowed_tools
            .as_ref()
            .is_none_or(|set| set.contains(name))
    }

    pub(super) fn filter_definitions(&self, defs: Arc<[ToolDefinition]>) -> Arc<[ToolDefinition]> {
        match &self.allowed_tools {
            None => defs,
            Some(set) => defs
                .iter()
                .filter(|d| set.contains(&d.name))
                .cloned()
                .collect::<Vec<_>>()
                .into(),
        }
    }
    pub(super) fn add_hooks(&mut self, registry: Arc<HookRegistry>) {
        for event in NOT_FIRED {
            if registry.has_hooks(event) {
                tracing::warn!(%event, "an agent does not fire this event; its hooks will not run");
            }
        }
        self.hooks.push(registry);
    }

    pub(super) fn has_hooks(&self, event: HookEvent) -> bool {
        self.hooks.iter().any(|registry| registry.has_hooks(event))
    }

    /// Check prompts, tool calls, tool results and model replies against these
    /// policies. Must be called after all [`add_hooks`](Self::add_hooks).
    pub(super) fn add_policies(&mut self, policies: Vec<Arc<PolicyEngine>>) -> Result<()> {
        if policies.is_empty() {
            return Ok(());
        }
        let mut registry = HookRegistry::new();
        for policy in &policies {
            for rule in policy.list_rules() {
                rule.validate()?;
            }
            // Not BeforeLlm: message keys and roles are not content, and the
            // system prompt is the developer's own.
            for event in [
                HookEvent::BeforeAgent,
                HookEvent::BeforeTool,
                HookEvent::AfterTool,
                HookEvent::AfterLlm,
            ] {
                registry.add_async_hook(event, Arc::clone(policy));
            }
            for event in [HookEvent::BeforeAgent, HookEvent::AfterAgent] {
                self.replaced.add_async_hook(event, Arc::clone(policy));
            }
        }
        self.hooks.push(Arc::new(registry));
        self.policies = policies;
        Ok(())
    }

    /// Fit requests to `config`, or to the window of `model` if it sets none.
    pub(super) fn set_context(&mut self, mut config: ContextConfig, model: &str) -> Result<()> {
        config.validate()?;
        if config.strategy == OptimizerStrategy::Summarize {
            return Err(Error::unsupported(
                "an agent cannot summarize its context; use the smart, sliding_window, truncate, \
                 prune_tools or non_destructive strategy",
            ));
        }
        config.model = model.to_string();
        if config.max_tokens == 0 && known_model_limit(model).is_none() {
            return Err(Error::config(format!(
                "the context window of model {model:?} is not known; set \
                 `ContextConfig::max_tokens`"
            )));
        }
        self.context = Some(ContextManager::new(config));
        Ok(())
    }

    pub(super) fn has(&self, event: HookEvent) -> bool {
        self.hooks.iter().any(|registry| registry.has_hooks(event))
    }

    /// Whether final answers are checked in a way that other text is not.
    pub(super) fn checks_answers(&self) -> bool {
        !self.output_guardrails.is_empty() || self.has(HookEvent::AfterAgent)
    }

    /// Whether text may only be shown once the whole reply was checked.
    pub(super) fn holds_text(&self) -> bool {
        self.checks_answers() || self.has(HookEvent::AfterLlm)
    }

    /// Run the hooks for `event`, and get approval if one of them demands it, or
    /// if this is a call of a tool that is `rated`. Returns the changed input,
    /// also when it is denied, and what hooks want to add.
    ///
    /// The approver is asked once, after all hooks, about the final input and
    /// the notes that need approval.
    async fn authorize(
        &self,
        event: HookEvent,
        mut input: HookInput,
        rated: Option<RiskLevel>,
        tool_version: Option<u64>,
    ) -> (HookInput, Result<Vec<String>>) {
        let mut result = HookResult::allow();
        let mut reasons = Vec::new();
        let mut notes = Vec::new();
        let mut asking = Asking {
            tool_version,
            ..Asking::with_risk(rated.unwrap_or(DEFAULT_RISK))
        };
        if rated.is_some() && event == HookEvent::BeforeTool {
            result.decision = HookDecision::Ask;
        }
        for registry in self.hooks.iter().filter(|r| r.has_hooks(event)) {
            let next = registry.run(event, input).await;
            input = next.input;
            if next.result.is_denied() {
                reasons.clear();
                result = next.result;
                break;
            }
            notes.extend(next.result.additional_context);
            if next.result.decision == HookDecision::Ask {
                result.decision = HookDecision::Ask;
                asking.risk = asking.risk.max(DEFAULT_RISK);
                reasons.extend(next.result.reason);
            }
        }
        if !result.is_denied() {
            // Policies ran as hooks above, but those cannot see these notes.
            'notes: for note in &mut notes {
                let mut needs_approval = false;
                for policy in &self.policies {
                    let (found, redacted) = policy.check_and_redact(note);
                    *note = redacted;
                    match found.action {
                        PolicyAction::Block => {
                            reasons.clear();
                            result = HookResult::deny(found.reason());
                            break 'notes;
                        }
                        PolicyAction::RequireApproval => {
                            result.decision = HookDecision::Ask;
                            needs_approval = true;
                            reasons.push(found.reason());
                        }
                        _ => {}
                    }
                }
                if needs_approval {
                    asking.risk = asking.risk.max(DEFAULT_RISK);
                    asking.notes.push(note.clone());
                }
            }
        }
        if !reasons.is_empty() {
            result.reason = Some(reasons.join("; "));
        }
        let outcome = HookOutcome { result, input };
        let checked = outcome.check(&self.gate, asking).await;
        (outcome.input, checked.map(|()| notes))
    }

    /// Run the hooks of an event that only observes.
    pub(super) async fn observe(&self, event: HookEvent, about: impl FnOnce() -> HookInput) {
        if !self.has(event) {
            return;
        }
        let input = about();
        for registry in &self.hooks {
            let _ = registry.run(event, input.clone()).await;
        }
    }

    /// Run the hooks that see and may change one text.
    pub(super) async fn check_text(
        &self,
        event: HookEvent,
        about: impl FnOnce() -> HookInput,
        text: String,
    ) -> Result<String> {
        if !self.has(event) {
            return Ok(text);
        }
        let input = about().with_message(text);
        let (input, checked) = self.authorize(event, input, None, None).await;
        checked?;
        Ok(input.message.unwrap_or_default())
    }

    /// Check `text` against the policies if it is no longer the `approved` text:
    /// a guardrail or hook that ran after them has replaced it.
    pub(super) async fn check_replaced(
        &self,
        event: HookEvent,
        about: impl FnOnce() -> HookInput,
        approved: &str,
        text: String,
    ) -> Result<String> {
        if text == approved || !self.replaced.has_hooks(event) {
            return Ok(text);
        }
        let outcome = self.replaced.run(event, about().with_message(text)).await;
        outcome
            .check(&self.gate, Asking::with_risk(DEFAULT_RISK))
            .await?;
        Ok(outcome.input.message.unwrap_or_default())
    }

    /// Make what a model sent for a call that will not run fit to record and to
    /// send back. Nobody is asked: what would need approval is left out.
    pub(super) fn redact_refused(&self, value: &mut Value) {
        for policy in &self.policies {
            let (result, redacted) = policy.check_value(value);
            *value = match result.action {
                PolicyAction::Block | PolicyAction::RequireApproval if value.is_object() => {
                    Value::Object(Default::default())
                }
                PolicyAction::Block | PolicyAction::RequireApproval => {
                    Value::String(format!("[withheld by {}]", result.reason()))
                }
                _ => redacted,
            };
        }
    }

    /// Hooks may rewrite the messages; then they are fitted to the window, beside
    /// the schema if one is sent through the API. The last `turn` messages are
    /// those of this run.
    pub(super) async fn check_request<'a>(
        &self,
        about: impl FnOnce() -> HookInput,
        messages: &'a [Message],
        tools: &[ToolDefinition],
        schema: Option<&OutputSchema>,
        mut turn: usize,
    ) -> Result<Cow<'a, [Message]>> {
        let mut messages = Cow::Borrowed(messages);
        if self.has(HookEvent::BeforeLlm) {
            let input = about().with_extra(MESSAGES, serde_json::to_value(&*messages)?);
            let (mut input, checked) = self
                .authorize(HookEvent::BeforeLlm, input, None, None)
                .await;
            checked?;
            let changed = input.extra.remove(MESSAGES).unwrap_or_default();
            let changed: Vec<Message> = serde_json::from_value(changed).map_err(|error| {
                Error::agent(format!("a hook made the messages unusable: {error}"))
            })?;
            // Hooks may add messages at the end, leave out old ones, or change the
            // text of this one.
            let question_idx = messages.len().checked_sub(turn);
            let question = question_idx.and_then(|i| messages.get(i));
            let found = question.and_then(|question| {
                changed
                    .iter()
                    .rposition(|m| m.role == question.role && m.content == question.content)
            });
            turn = match found {
                Some(index) => changed.len() - index,
                None => {
                    let role = question.map_or(Role::User, |m| m.role);
                    let after = question_idx
                        .and_then(|i| messages.get(i + 1..))
                        .map_or(0, |tail| tail.iter().filter(|m| m.role == role).count());
                    let matched = changed
                        .iter()
                        .enumerate()
                        .rev()
                        .filter(|(_, m)| m.role == role)
                        .nth(after)
                        .map(|(index, _)| index)
                        .or_else(|| changed.iter().rposition(|m| m.role == role));
                    match matched {
                        Some(index) => changed.len() - index,
                        None => (turn + changed.len().saturating_sub(messages.len()))
                            .min(changed.len()),
                    }
                }
            };
            messages = Cow::Owned(changed);
        }
        if let Some(context) = &self.context {
            let schema = schema.map(|output| output.schema.to_string());
            let reserved = schema.as_deref().map_or(0, estimate_tokens_heuristic);
            messages = Cow::Owned(context.fit_beside(reserved, &messages, tools, turn)?);
        }
        Ok(messages)
    }

    /// Decide about a tool call. Changes its arguments to those to run it with,
    /// or, if it is denied, to those that may be recorded.
    pub(super) async fn check_call(
        &self,
        about: impl FnOnce() -> HookInput,
        (tool, tool_version): (&str, u64),
        arguments: &mut Value,
        notes: &mut Vec<String>,
    ) -> Result<()> {
        let rated = self.approvals.get(tool).copied();
        if rated.is_none() && !self.has(HookEvent::BeforeTool) {
            return Ok(());
        }
        let input = about().with_tool(tool, std::mem::take(arguments));
        let (input, checked) = self
            .authorize(HookEvent::BeforeTool, input, rated, Some(tool_version))
            .await;
        // Hooks can only merge into the arguments, so they are still an object.
        *arguments = input.tool_args.unwrap_or_default();
        notes.extend(checked?);
        Ok(())
    }

    /// Check the outcome of a tool that ran, be it a value or an error text.
    pub(super) async fn check_result(
        &self,
        about: impl FnOnce() -> HookInput,
        tool_version: u64,
        arguments: &Value,
        result: &mut ToolResult,
        notes: &mut Vec<String>,
    ) {
        if !self.has(HookEvent::AfterTool) {
            return;
        }
        let mut input = about().with_tool(&result.name, arguments.clone());
        let shown = if result.success {
            result.value.clone()
        } else {
            let error = result.error.clone().unwrap_or_default();
            input = input.with_error(&error);
            Value::String(error)
        };
        let input = input.with_tool_result(shown);
        let rated = self.approvals.get(&result.name).copied();
        let (mut input, checked) = self
            .authorize(HookEvent::AfterTool, input, rated, Some(tool_version))
            .await;
        match checked {
            Ok(more) => {
                let shown = input.extra.remove(TOOL_RESULT).unwrap_or_default();
                if result.success {
                    result.value = shown;
                } else {
                    result.error = Some(match shown {
                        Value::String(text) => text,
                        other => other.to_string(),
                    });
                }
                notes.extend(more);
            }
            Err(error) => {
                *result = ToolResult::failure(
                    &result.name,
                    format!("the tool ran, but its result is withheld: {error}"),
                );
            }
        }
    }
}

/// Apply guardrails. Never returns `Reject`: that is an error.
pub(super) async fn guard(
    chain: &GuardrailChain,
    what: &str,
    content: String,
    retries: usize,
) -> Result<GuardrailVerdict> {
    if chain.is_empty() {
        return Ok(GuardrailVerdict::Accept {
            content,
            ignored: Vec::new(),
        });
    }
    match chain.enforce(&content, retries).await {
        GuardrailVerdict::Reject { error } => Err(Error::agent(format!(
            "the {what} was rejected by a guardrail: {error}"
        ))),
        verdict => Ok(verdict),
    }
}
