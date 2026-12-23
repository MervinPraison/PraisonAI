//! What inspects, changes or blocks a run: hooks, policy, guardrails, approval
//! and context fitting. The loop calls them through the seams in `run.rs`.
//!
//! Everything here fails closed: a control that cannot decide denies.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;

use crate::context::{known_model_limit, ContextConfig, ContextManager, OptimizerStrategy};
use crate::display::{ApprovalGate, RiskLevel};
use crate::error::{Error, Result};
use crate::guardrails::{GuardrailChain, GuardrailVerdict};
use crate::hooks::{
    HookDecision, HookEvent, HookInput, HookOutcome, HookRegistry, HookResult, MESSAGES,
    TOOL_RESULT,
};
use crate::llm::Message;
use crate::policy::PolicyEngine;
use crate::tools::{ToolDefinition, ToolResult};

/// The risk of an operation nobody rated.
const DEFAULT_RISK: RiskLevel = RiskLevel::High;

/// Events that an agent never fires. A hook on them would wait in vain.
const NOT_FIRED: [HookEvent; 5] = [
    HookEvent::SessionStart,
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
    pub(super) gate: ApprovalGate,
    /// Tools that always need approval, and how risky they are.
    pub(super) approvals: HashMap<String, RiskLevel>,
    pub(super) input_guardrails: GuardrailChain,
    pub(super) output_guardrails: GuardrailChain,
    context: Option<ContextManager>,
}

impl Controls {
    pub(super) fn add_hooks(&mut self, registry: Arc<HookRegistry>) {
        for event in NOT_FIRED {
            if registry.has_hooks(event) {
                tracing::warn!(%event, "an agent does not fire this event; its hooks will not run");
            }
        }
        self.hooks.push(registry);
    }

    /// Check prompts, tool calls, tool results and model replies against these
    /// policies. Must be called after all [`add_hooks`](Self::add_hooks).
    pub(super) fn add_policies(&mut self, policies: Vec<Arc<PolicyEngine>>) -> Result<()> {
        if policies.is_empty() {
            return Ok(());
        }
        let mut registry = HookRegistry::new();
        for policy in policies {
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
                registry.add_async_hook(event, Arc::clone(&policy));
            }
        }
        self.hooks.push(Arc::new(registry));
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

    /// Run the hooks for `event`, and get approval if one of them or `ask`
    /// demands it. Returns the changed input and what hooks want to add.
    ///
    /// The approver is asked once, after all hooks, about the final input.
    async fn authorize(
        &self,
        event: HookEvent,
        mut input: HookInput,
        risk: RiskLevel,
        ask: bool,
    ) -> Result<(HookInput, Vec<String>)> {
        let mut result = HookResult::allow();
        let mut reasons = Vec::new();
        let mut notes = Vec::new();
        if ask {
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
                reasons.extend(next.result.reason);
            }
        }
        if !reasons.is_empty() {
            result.reason = Some(reasons.join("; "));
        }
        let outcome = HookOutcome { result, input };
        Ok((outcome.authorize(&self.gate, risk).await?, notes))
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
        let (input, _) = self.authorize(event, input, DEFAULT_RISK, false).await?;
        Ok(input.message.unwrap_or_default())
    }

    /// Hooks may rewrite the messages; then they are fitted to the window.
    pub(super) async fn check_request<'a>(
        &self,
        about: impl FnOnce() -> HookInput,
        messages: &'a [Message],
        tools: &[ToolDefinition],
    ) -> Result<Cow<'a, [Message]>> {
        let mut messages = Cow::Borrowed(messages);
        if self.has(HookEvent::BeforeLlm) {
            let input = about().with_extra(MESSAGES, serde_json::to_value(&*messages)?);
            let (mut input, _) = self
                .authorize(HookEvent::BeforeLlm, input, DEFAULT_RISK, false)
                .await?;
            let changed = input.extra.remove(MESSAGES).unwrap_or_default();
            messages = Cow::Owned(serde_json::from_value(changed).map_err(|error| {
                Error::agent(format!("a hook made the messages unusable: {error}"))
            })?);
        }
        if let Some(context) = &self.context {
            messages = Cow::Owned(context.fit(&messages, tools)?);
        }
        Ok(messages)
    }

    /// Decide about a tool call. Returns the arguments to run it with.
    pub(super) async fn check_call(
        &self,
        about: impl FnOnce() -> HookInput,
        tool: &str,
        arguments: Value,
        notes: &mut Vec<String>,
    ) -> Result<Value> {
        let rated = self.approvals.get(tool).copied();
        if rated.is_none() && !self.has(HookEvent::BeforeTool) {
            return Ok(arguments);
        }
        let input = about().with_tool(tool, arguments);
        let risk = rated.unwrap_or(DEFAULT_RISK);
        let (input, more) = self
            .authorize(HookEvent::BeforeTool, input, risk, rated.is_some())
            .await?;
        notes.extend(more);
        input
            .tool_args
            .filter(Value::is_object)
            .ok_or_else(|| Error::tool("a hook removed the tool's arguments"))
    }

    /// Check the outcome of a tool that ran, be it a value or an error text.
    pub(super) async fn check_result(
        &self,
        about: impl FnOnce() -> HookInput,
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
        let risk = self.approvals.get(&result.name).copied();
        let checked = self
            .authorize(
                HookEvent::AfterTool,
                input.with_tool_result(shown),
                risk.unwrap_or(DEFAULT_RISK),
                false,
            )
            .await;
        match checked {
            Ok((mut input, more)) => {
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
