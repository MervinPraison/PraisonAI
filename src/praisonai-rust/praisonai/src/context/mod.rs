//! Context Management Module for PraisonAI Agents.
//!
//! This module provides comprehensive context management capabilities:
//! - Token estimation and budgeting
//! - Context composition within limits
//! - Optimization strategies (truncate, sliding window, summarize)
//! - Multi-agent context isolation
//!
//! # Example
//!
//! ```
//! use praisonai::{ContextConfig, ContextManager, Message, OptimizerStrategy};
//!
//! let manager = ContextManager::new(
//!     ContextConfig::new()
//!         .model("gpt-6-luna")
//!         .strategy(OptimizerStrategy::Smart),
//! );
//! let messages = vec![Message::system("Be brief."), Message::user("Hello")];
//! let to_send = manager.fit(&messages, &[])?;
//! assert_eq!(to_send.len(), 2);
//! # Ok::<(), praisonai::Error>(())
//! ```

use crate::error::{Error, LlmErrorKind, LlmFailure, Result};
use crate::llm::{Message, Role};
use crate::tools::ToolDefinition;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// =============================================================================
// OPTIMIZER STRATEGY
// =============================================================================

/// Strategy for optimizing context when it exceeds limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptimizerStrategy {
    /// Drop the oldest messages, one at a time
    Truncate,
    /// Drop the oldest whole turns (a user message and everything that
    /// answered it), so the window starts with a user message
    #[serde(alias = "slidingwindow")]
    SlidingWindow,
    /// Summarize older messages. Needs a model, so [`OptimizerStrategy::fit`]
    /// returns an error when the messages do not fit.
    Summarize,
    /// Blank the oldest tool outputs; fail if that is not enough
    #[serde(alias = "prunetools")]
    PruneTools,
    /// Non-destructive (fail if over limit)
    #[serde(alias = "nondestructive", alias = "full")]
    NonDestructive,
    /// Blank old tool outputs first, then drop the oldest whole turns
    #[default]
    Smart,
}

// =============================================================================
// CONTEXT SEGMENT
// =============================================================================

/// A segment of context with token count.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextSegment {
    /// Segment name/type
    pub name: String,
    /// Token count for this segment
    pub tokens: usize,
    /// Priority (higher = more important)
    pub priority: i32,
    /// Content of the segment
    pub content: Option<String>,
}

impl ContextSegment {
    /// Create a new context segment
    pub fn new(name: impl Into<String>, tokens: usize) -> Self {
        Self {
            name: name.into(),
            tokens,
            priority: 0,
            content: None,
        }
    }

    /// Set priority
    pub fn priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Set content
    pub fn content(mut self, content: impl Into<String>) -> Self {
        self.content = Some(content.into());
        self
    }
}

// =============================================================================
// CONTEXT LEDGER
// =============================================================================

/// Tracks token usage across different context segments.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ContextLedger {
    /// Segments in the ledger
    pub segments: Vec<ContextSegment>,
    /// Total tokens used
    pub total_tokens: usize,
    /// Maximum allowed tokens
    pub max_tokens: usize,
}

impl ContextLedger {
    /// Create a new ledger with max tokens
    pub fn new(max_tokens: usize) -> Self {
        Self {
            segments: Vec::new(),
            total_tokens: 0,
            max_tokens,
        }
    }

    /// Add a segment to the ledger
    pub fn add(&mut self, segment: ContextSegment) {
        self.total_tokens = self.total_tokens.saturating_add(segment.tokens);
        self.segments.push(segment);
    }

    /// Get remaining tokens
    pub fn remaining(&self) -> usize {
        self.max_tokens.saturating_sub(self.total_tokens)
    }

    /// Check if over budget
    pub fn is_over_budget(&self) -> bool {
        self.total_tokens > self.max_tokens
    }

    /// Get utilization as a fraction (1.0 = full)
    pub fn utilization(&self) -> f64 {
        if self.max_tokens == 0 {
            // Nothing fits, so anything at all fills it.
            if self.total_tokens == 0 {
                0.0
            } else {
                1.0
            }
        } else {
            self.total_tokens as f64 / self.max_tokens as f64
        }
    }
}

// =============================================================================
// BUDGET ALLOCATION
// =============================================================================

/// Budget allocation for different context components.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetAllocation {
    /// Total budget in tokens
    pub total: usize,
    /// Budget for system prompt
    pub system: usize,
    /// Budget for conversation history
    pub history: usize,
    /// Budget for tools
    pub tools: usize,
    /// Reserved for output
    pub output_reserve: usize,
}

impl BudgetAllocation {
    /// Create a new budget allocation, with 20% of `total` reserved for output
    pub fn new(total: usize) -> Self {
        Self::split(total, total / 5, DEFAULT_RATIOS)
    }

    /// Create with custom ratios of what remains after the 20% output reserve.
    ///
    /// Negative and non-finite ratios count as 0. Ratios that add up to more
    /// than 1 are scaled down so that the parts never exceed the whole.
    pub fn with_ratios(total: usize, system_pct: f64, history_pct: f64, tools_pct: f64) -> Self {
        Self::split(total, total / 5, [system_pct, history_pct, tools_pct])
    }

    fn split(total: usize, output_reserve: usize, ratios: [f64; 3]) -> Self {
        let available = total.saturating_sub(output_reserve) as f64;
        // The limit only keeps the sum of absurd ratios finite.
        let ratios = ratios.map(|r| {
            if r.is_finite() {
                r.clamp(0.0, 1e100)
            } else {
                0.0
            }
        });
        let scale = ratios.iter().sum::<f64>().max(1.0);
        let [system, history, tools] = ratios.map(|r| (available * (r / scale)) as usize);
        Self {
            total,
            system,
            history,
            tools,
            output_reserve,
        }
    }
}

/// System, history and tools share of the input budget
const DEFAULT_RATIOS: [f64; 3] = [0.1, 0.6, 0.1];

// =============================================================================
// CONTEXT CONFIG
// =============================================================================

/// Configuration for context management.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ContextConfig {
    /// Model name for token limits
    pub model: String,

    /// Maximum context tokens (0 = auto from model)
    pub max_tokens: usize,

    /// Optimization strategy
    pub strategy: OptimizerStrategy,

    /// Emit structured `tracing::debug!` diagnostics when [`ContextManager::fit`] runs
    pub monitoring: bool,

    /// Share of the window kept free for the answer (0.0 up to, not including, 1.0)
    pub output_reserve_pct: f64,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            model: "gpt-6-luna".to_string(),
            max_tokens: 0,
            strategy: OptimizerStrategy::Smart,
            monitoring: false,
            output_reserve_pct: 0.2,
        }
    }
}

impl ContextConfig {
    /// Create a new context config
    pub fn new() -> Self {
        Self::default()
    }

    /// Set model
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Set max tokens
    pub fn max_tokens(mut self, tokens: usize) -> Self {
        self.max_tokens = tokens;
        self
    }

    /// Set optimization strategy
    pub fn strategy(mut self, strategy: OptimizerStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Enable structured `tracing::debug!` diagnostics during [`ContextManager::fit`].
    pub fn with_monitoring(mut self) -> Self {
        self.monitoring = true;
        self
    }

    /// Set output reserve percentage
    pub fn output_reserve_pct(mut self, pct: f64) -> Self {
        self.output_reserve_pct = pct;
        self
    }

    /// Check that the values make sense together
    pub fn validate(&self) -> Result<()> {
        if !(0.0..1.0).contains(&self.output_reserve_pct) {
            return Err(Error::config(format!(
                "output_reserve_pct must be at least 0.0 and below 1.0, got {}",
                self.output_reserve_pct
            )));
        }
        Ok(())
    }
}

// =============================================================================
// MODEL LIMITS
// =============================================================================

/// Context window and output reserve by model name prefix. The longest
/// matching prefix wins, so dated and sized variants need no entry.
const MODEL_LIMITS: &[(&str, usize, usize)] = &[
    ("gpt-6", 922_000, 32_768),
    ("gpt-5", 272_000, 32_768),
    ("gpt-4.1", 1_047_576, 32_768),
    ("gpt-4o", 128_000, 16_384),
    ("chatgpt-4o", 128_000, 16_384),
    ("gpt-4-turbo", 128_000, 4_096),
    ("gpt-4-1106", 128_000, 4_096),
    ("gpt-4-0125", 128_000, 4_096),
    ("gpt-4-32k", 32_768, 4_096),
    ("gpt-4", 8_192, 2_048),
    ("gpt-3.5-turbo", 16_385, 4_096),
    ("o1", 200_000, 32_768),
    ("o1-mini", 128_000, 32_768),
    ("o1-preview", 128_000, 32_768),
    ("o3", 200_000, 32_768),
    ("o4", 200_000, 32_768),
    ("claude-", 200_000, 8_192),
    ("claude-opus-4-6", 1_000_000, 32_768),
    ("claude-opus-4-7", 1_000_000, 32_768),
    ("claude-opus-4-8", 1_000_000, 32_768),
    ("claude-opus-5", 1_000_000, 32_768),
    ("claude-sonnet-4-6", 1_000_000, 32_768),
    ("claude-sonnet-5", 1_000_000, 32_768),
    ("claude-haiku-5", 1_000_000, 32_768),
    ("claude-fable-5", 1_000_000, 32_768),
    ("claude-mythos-5", 1_000_000, 32_768),
    ("claude-3-", 200_000, 4_096),
    ("claude-2", 100_000, 4_096),
    ("claude-instant", 100_000, 4_096),
    ("gemini-", 1_000_000, 8_192),
    ("gemini-pro", 32_760, 2_048),
    ("gemini-1.0-pro", 32_760, 2_048),
];

/// Used for models that are not in the table.
const UNKNOWN_MODEL_LIMITS: (usize, usize) = (8_192, 2_048);

fn known_limits(model: &str) -> Option<(usize, usize)> {
    let name = model.to_ascii_lowercase();
    let bare = name.rsplit('/').next().unwrap_or(&name);
    // Fine-tuned OpenAI models and Bedrock model IDs wrap the base name.
    let bare = bare.strip_prefix("ft:").unwrap_or(bare);
    let bare = bare.rsplit("anthropic.").next().unwrap_or(bare);
    MODEL_LIMITS
        .iter()
        .filter(|(prefix, ..)| bare.starts_with(prefix))
        .max_by_key(|(prefix, ..)| prefix.len())
        .map(|&(_, limit, reserve)| (limit, reserve))
}

/// Context limit for a model, or `None` if the model is not known.
pub fn known_model_limit(model: &str) -> Option<usize> {
    known_limits(model).map(|(limit, _)| limit)
}

/// Get context limit for a model.
///
/// Unknown models get a small, safe 8,192. Use [`known_model_limit`] to tell
/// the two apart, and [`ContextConfig::max_tokens`] to set the real one.
pub fn get_model_limit(model: &str) -> usize {
    known_limits(model).unwrap_or(UNKNOWN_MODEL_LIMITS).0
}

/// Get recommended output reserve for a model.
pub fn get_output_reserve(model: &str) -> usize {
    known_limits(model).unwrap_or(UNKNOWN_MODEL_LIMITS).1
}

// =============================================================================
// TOKEN ESTIMATION
// =============================================================================

/// Estimate tokens for a string: 4 ASCII characters per token, and 1.3 tokens
/// per other character (CJK and most other scripts are much denser). Same
/// ratios as the Python SDK.
pub fn estimate_tokens_heuristic(text: &str) -> usize {
    let chars = text.chars().count();
    let ascii = text.bytes().filter(u8::is_ascii).count();
    // In twentieths of a token, rounded up.
    (ascii * 5 + (chars - ascii) * 26).div_ceil(20)
}

/// Estimate tokens for one content part or tool call.
fn estimate_part(part: &serde_json::Value) -> usize {
    match part.get("type").and_then(|t| t.as_str()) {
        Some("text") => part["text"].as_str().map_or(0, estimate_tokens_heuristic),
        // Billed by size in pixels, not by the length of the encoded data.
        Some("image" | "image_url") => 1_000,
        _ => estimate_tokens_heuristic(&part.to_string()),
    }
}

/// Estimate tokens for one message in the Chat Completions format: text, tool
/// calls, IDs and the per-message overhead.
fn estimate_message_value(msg: &serde_json::Value) -> usize {
    let text = |value: &serde_json::Value| match value {
        serde_json::Value::Null => 0,
        serde_json::Value::String(s) => estimate_tokens_heuristic(s),
        serde_json::Value::Array(parts) => parts.iter().map(estimate_part).sum(),
        other => estimate_tokens_heuristic(&other.to_string()),
    };
    // Base overhead per message
    4 + [
        "role",
        "name",
        "content",
        "tool_call_id",
        "tool_calls",
        "reasoning_content",
    ]
    .iter()
    .filter_map(|field| msg.get(field))
    .map(text)
    .sum::<usize>()
}

/// Estimate tokens for messages.
pub fn estimate_messages_tokens(messages: &[serde_json::Value]) -> usize {
    messages.iter().map(estimate_message_value).sum()
}

/// Estimate tokens for one LLM message.
pub fn estimate_message_tokens(message: &Message) -> usize {
    // Serializing a message cannot fail: it holds only strings.
    serde_json::to_value(message).map_or(0, |value| estimate_message_value(&value))
}

/// Estimate tokens for tool schemas.
pub fn estimate_tool_schema_tokens(tools: &[serde_json::Value]) -> usize {
    tools
        .iter()
        .map(|tool| estimate_tokens_heuristic(&tool.to_string()))
        .sum()
}

// =============================================================================
// FITTING MESSAGES INTO A BUDGET
// =============================================================================

/// Replaces a tool output that was removed to save space.
const PRUNED_TOOL_OUTPUT: &str = "[tool output removed to save context]";

/// Split messages into groups that providers only accept as a whole: an
/// assistant message with tool calls and the results that follow it, or any
/// other single message.
fn message_groups(messages: &[Message]) -> Vec<&[Message]> {
    let mut groups = Vec::new();
    let mut rest = messages;
    while let Some(first) = rest.first() {
        let results = if calls_tools(first) {
            rest[1..]
                .iter()
                .take_while(|m| m.role == Role::Tool)
                .count()
        } else {
            0
        };
        let (group, tail) = rest.split_at(1 + results);
        groups.push(group);
        rest = tail;
    }
    groups
}

fn calls_tools(message: &Message) -> bool {
    message.role == Role::Assistant && message.tool_calls.as_ref().is_some_and(|c| !c.is_empty())
}

/// Remove what providers reject in a history that was cut off or trimmed:
/// tool results without their call, and tool calls without all their results.
/// Text that came with such a call is kept.
pub fn drop_incomplete_tool_turns(messages: &[Message]) -> Vec<Message> {
    complete_tool_turns(messages.to_vec())
}

/// [`drop_incomplete_tool_turns`] for messages that nobody else needs, so that a
/// long history is not copied.
pub(crate) fn complete_tool_turns(messages: Vec<Message>) -> Vec<Message> {
    let mut kept = Vec::with_capacity(messages.len());
    let mut rest = messages.into_iter().peekable();
    while let Some(first) = rest.next() {
        let calls = match &first.tool_calls {
            Some(calls) if calls_tools(&first) => calls,
            _ => {
                if first.role != Role::Tool {
                    kept.push(first);
                }
                continue;
            }
        };
        let mut results = Vec::new();
        while let Some(result) = rest.next_if(|m| m.role == Role::Tool) {
            results.push(result);
        }
        let answers = |m: &Message, id: &str| m.tool_call_id.as_deref() == Some(id);
        if calls
            .iter()
            .all(|c| results.iter().any(|m| answers(m, &c.id)))
        {
            results.retain(|m| calls.iter().any(|c| answers(m, &c.id)));
            kept.push(first);
            kept.append(&mut results);
        } else if !first.content.is_empty() {
            kept.push(Message::assistant(first.content));
        }
    }
    kept
}

/// Return the messages to send so that they take at most `budget` tokens
/// (estimated), using the default [`OptimizerStrategy`].
///
/// See [`OptimizerStrategy::fit`] for what is kept.
pub fn fit(messages: &[Message], budget: usize) -> Result<Vec<Message>> {
    OptimizerStrategy::default().fit(messages, budget)
}

impl OptimizerStrategy {
    /// Return the messages to send so that they take at most `budget` tokens
    /// (estimated).
    ///
    /// Always kept: system messages, the newest user message, and the newest
    /// message or tool exchange. A tool call is never separated from its
    /// results. If that alone is over the budget, the error is a
    /// [`LlmErrorKind::ContextLength`] failure.
    pub fn fit(self, messages: &[Message], budget: usize) -> Result<Vec<Message>> {
        self.fit_turn(messages, budget, 0)
    }

    /// [`fit`](Self::fit) that also keeps the first of the last `turn` messages:
    /// the question of this run, which a request to answer again follows.
    fn fit_turn(self, messages: &[Message], budget: usize, turn: usize) -> Result<Vec<Message>> {
        let mut messages = drop_incomplete_tool_turns(messages);
        let total: usize = messages.iter().map(estimate_message_tokens).sum();
        if total <= budget {
            return Ok(messages);
        }
        let (total, whole_turns) = match self {
            Self::NonDestructive => return Err(over_budget(total, budget)),
            Self::Summarize => {
                return Err(Error::unsupported(
                    "summarizing the context needs a model call; summarize the older messages \
                     yourself or use the smart, sliding_window or truncate strategy",
                ))
            }
            Self::PruneTools => {
                let total = prune_tool_outputs(&mut messages, total, budget);
                return if total <= budget {
                    Ok(messages)
                } else {
                    Err(over_budget(total, budget))
                };
            }
            Self::Truncate => (total, false),
            Self::SlidingWindow => (total, true),
            Self::Smart => (prune_tool_outputs(&mut messages, total, budget), true),
        };
        drop_oldest(&messages, total, budget, whole_turns, turn)
    }
}

fn over_budget(needed: usize, budget: usize) -> Error {
    LlmFailure::new(
        LlmErrorKind::ContextLength,
        format!("the messages need about {needed} tokens, but only {budget} are available"),
    )
    .into()
}

/// Blank tool outputs, oldest first, until the messages fit. The newest
/// exchange is left alone: the model has not seen its results yet.
fn prune_tool_outputs(messages: &mut [Message], mut total: usize, budget: usize) -> usize {
    let newest = message_groups(messages).last().map_or(0, |g| g.len());
    let older = messages.len() - newest;
    for message in &mut messages[..older] {
        if total <= budget {
            break;
        }
        if message.role != Role::Tool {
            continue;
        }
        let before = estimate_tokens_heuristic(&message.content);
        let after = estimate_tokens_heuristic(PRUNED_TOOL_OUTPUT);
        if after < before {
            message.content = PRUNED_TOOL_OUTPUT.to_string();
            total -= before - after;
        }
    }
    total
}

/// Drop the oldest groups until the rest fits.
fn drop_oldest(
    messages: &[Message],
    mut total: usize,
    budget: usize,
    whole_turns: bool,
    turn: usize,
) -> Result<Vec<Message>> {
    let groups = message_groups(messages);
    let newest_user = groups.iter().rposition(|g| g[0].role == Role::User);
    let mut kept = Vec::with_capacity(messages.len());
    let mut in_dropped_turn = false;
    let mut left = messages.len();
    for (i, group) in groups.iter().enumerate() {
        let protected = group[0].role == Role::System
            || Some(i) == newest_user
            || i + 1 == groups.len()
            || left == turn;
        left -= group.len();
        if group[0].role == Role::User || newest_user.is_some_and(|n| i > n) {
            in_dropped_turn = false;
        }
        if protected || (total <= budget && !in_dropped_turn) {
            kept.extend_from_slice(group);
            continue;
        }
        in_dropped_turn = whole_turns;
        total -= group.iter().map(estimate_message_tokens).sum::<usize>();
    }
    if total <= budget {
        Ok(kept)
    } else {
        Err(over_budget(total, budget))
    }
}

// =============================================================================
// CONTEXT BUDGETER
// =============================================================================

/// Manages context budget allocation.
#[derive(Debug, Clone)]
pub struct ContextBudgeter {
    /// Model name
    pub model: String,
    /// Maximum tokens
    pub max_tokens: usize,
    /// Output reserve
    pub output_reserve: usize,
}

impl ContextBudgeter {
    /// Create a new budgeter for a model
    pub fn new(model: impl Into<String>) -> Self {
        let model = model.into();
        let max_tokens = get_model_limit(&model);
        let output_reserve = get_output_reserve(&model);
        Self {
            model,
            max_tokens,
            output_reserve,
        }
    }

    /// Create with custom limits
    pub fn with_limits(model: impl Into<String>, max_tokens: usize, output_reserve: usize) -> Self {
        Self {
            model: model.into(),
            max_tokens,
            output_reserve,
        }
    }

    /// Get available tokens (total - output reserve)
    pub fn available(&self) -> usize {
        self.max_tokens.saturating_sub(self.output_reserve)
    }

    /// Allocate budget
    pub fn allocate(&self) -> BudgetAllocation {
        BudgetAllocation::split(self.max_tokens, self.output_reserve, DEFAULT_RATIOS)
    }

    /// Allocate with custom ratios
    pub fn allocate_custom(
        &self,
        system_pct: f64,
        history_pct: f64,
        tools_pct: f64,
    ) -> BudgetAllocation {
        BudgetAllocation::split(
            self.max_tokens,
            self.output_reserve,
            [system_pct, history_pct, tools_pct],
        )
    }
}

// =============================================================================
// CONTEXT MANAGER
// =============================================================================

/// High-level context manager facade.
#[derive(Debug, Clone)]
pub struct ContextManager {
    /// Configuration
    pub config: ContextConfig,
    /// Budgeter
    pub budgeter: ContextBudgeter,
    /// Current ledger
    pub ledger: ContextLedger,
}

impl ContextManager {
    /// Create a new context manager
    pub fn new(config: ContextConfig) -> Self {
        let max_tokens = if config.max_tokens > 0 {
            config.max_tokens
        } else {
            get_model_limit(&config.model)
        };
        let output_reserve = (max_tokens as f64 * config.output_reserve_pct) as usize;
        let budgeter = ContextBudgeter::with_limits(&config.model, max_tokens, output_reserve);
        let ledger = ContextLedger::new(budgeter.available());

        Self {
            config,
            budgeter,
            ledger,
        }
    }

    /// Return the messages to send with `tools`, trimmed by the configured
    /// strategy to leave room for the tool schemas and the answer.
    ///
    /// See [`OptimizerStrategy::fit`] for what is kept.
    pub fn fit(&self, messages: &[Message], tools: &[ToolDefinition]) -> Result<Vec<Message>> {
        self.fit_beside(0, messages, tools, 0)
    }

    /// [`fit`](Self::fit), with `reserved` tokens for what is sent beside
    /// messages and tools. The last `turn` messages are those of this run, and
    /// the first of them is kept.
    pub(crate) fn fit_beside(
        &self,
        reserved: usize,
        messages: &[Message],
        tools: &[ToolDefinition],
        turn: usize,
    ) -> Result<Vec<Message>> {
        self.config.validate()?;
        let schemas = tools
            .iter()
            .map(serde_json::to_value)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let budget = self
            .budgeter
            .available()
            .saturating_sub(estimate_tool_schema_tokens(&schemas))
            .saturating_sub(reserved);
        let fitted = self.config.strategy.fit_turn(messages, budget, turn)?;
        if self.config.monitoring {
            tracing::debug!(
                model = %self.config.model,
                budget,
                before_messages = messages.len(),
                after_messages = fitted.len(),
                strategy = ?self.config.strategy,
                "context fitted"
            );
        }
        Ok(fitted)
    }

    /// Create with default config
    pub fn default_for_model(model: impl Into<String>) -> Self {
        Self::new(ContextConfig::new().model(model))
    }

    /// Get budget allocation
    pub fn allocate_budget(&self) -> BudgetAllocation {
        self.budgeter.allocate()
    }

    /// Add a segment to the ledger, which is for your own figures:
    /// [`fit`](Self::fit) does not count it.
    pub fn add_segment(&mut self, segment: ContextSegment) {
        self.ledger.add(segment);
    }

    /// Get remaining tokens
    pub fn remaining(&self) -> usize {
        self.ledger.remaining()
    }

    /// Check if over budget
    pub fn is_over_budget(&self) -> bool {
        self.ledger.is_over_budget()
    }

    /// Get utilization
    pub fn utilization(&self) -> f64 {
        self.ledger.utilization()
    }

    /// Reset the ledger
    pub fn reset(&mut self) {
        self.ledger = ContextLedger::new(self.budgeter.available());
    }

    /// Estimate and track system prompt
    pub fn track_system(&mut self, system_prompt: &str) {
        let tokens = estimate_tokens_heuristic(system_prompt);
        self.add_segment(ContextSegment::new("system", tokens).priority(100));
    }

    /// Estimate and track messages
    pub fn track_messages(&mut self, messages: &[serde_json::Value]) {
        let tokens = estimate_messages_tokens(messages);
        self.add_segment(ContextSegment::new("history", tokens).priority(50));
    }

    /// Estimate and track tools
    pub fn track_tools(&mut self, tools: &[serde_json::Value]) {
        let tokens = estimate_tool_schema_tokens(tools);
        self.add_segment(ContextSegment::new("tools", tokens).priority(75));
    }
}

// =============================================================================
// MULTI-AGENT CONTEXT MANAGER
// =============================================================================

/// Context manager for multi-agent scenarios.
#[derive(Debug, Default)]
pub struct MultiAgentContextManager {
    /// Per-agent managers
    managers: HashMap<String, ContextManager>,
    /// Shared context segments
    shared_segments: Vec<ContextSegment>,
}

impl MultiAgentContextManager {
    /// Create a new multi-agent context manager
    pub fn new() -> Self {
        Self::default()
    }

    /// Register an agent
    pub fn register_agent(&mut self, agent_id: impl Into<String>, config: ContextConfig) {
        let mut manager = ContextManager::new(config);
        for segment in &self.shared_segments {
            manager.add_segment(segment.clone());
        }
        self.managers.insert(agent_id.into(), manager);
    }

    /// Get manager for an agent
    pub fn get(&self, agent_id: &str) -> Option<&ContextManager> {
        self.managers.get(agent_id)
    }

    /// Get mutable manager for an agent
    pub fn get_mut(&mut self, agent_id: &str) -> Option<&mut ContextManager> {
        self.managers.get_mut(agent_id)
    }

    /// Add shared segment to the ledger of every agent, including those that are
    /// registered later. See [`ContextManager::add_segment`].
    pub fn add_shared(&mut self, segment: ContextSegment) {
        for manager in self.managers.values_mut() {
            manager.add_segment(segment.clone());
        }
        self.shared_segments.push(segment);
    }

    /// Get all agent IDs
    pub fn agent_ids(&self) -> Vec<&String> {
        self.managers.keys().collect()
    }
}

// =============================================================================
// FAST CONTEXT TYPES
// =============================================================================

/// A line range within a file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineRange {
    /// Start line (1-indexed)
    pub start: usize,
    /// End line (1-indexed)
    pub end: usize,
    /// Content of the lines (optional)
    pub content: Option<String>,
    /// Relevance score (0.0 to 1.0)
    pub relevance_score: f32,
}

impl LineRange {
    /// Create a new line range.
    pub fn new(start: usize, end: usize) -> Self {
        Self {
            start,
            end,
            content: None,
            relevance_score: 1.0,
        }
    }

    /// Set content.
    pub fn content(mut self, content: impl Into<String>) -> Self {
        self.content = Some(content.into());
        self
    }

    /// Set relevance score.
    pub fn relevance_score(mut self, score: f32) -> Self {
        self.relevance_score = score;
        self
    }

    /// Get line count.
    pub fn line_count(&self) -> usize {
        // Both ends are included; a reversed range is empty.
        self.end
            .checked_sub(self.start)
            .map_or(0, |lines| lines.saturating_add(1))
    }
}

/// A file match from a search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileMatch {
    /// File path (relative to workspace)
    pub path: String,
    /// Relevance score (0.0 to 1.0)
    pub relevance_score: f32,
    /// Matching line ranges
    pub line_ranges: Vec<LineRange>,
}

impl FileMatch {
    /// Create a new file match.
    pub fn new(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            relevance_score: 1.0,
            line_ranges: Vec::new(),
        }
    }

    /// Set relevance score.
    pub fn relevance_score(mut self, score: f32) -> Self {
        self.relevance_score = score;
        self
    }

    /// Add a line range.
    pub fn line_range(mut self, range: LineRange) -> Self {
        self.line_ranges.push(range);
        self
    }
}

/// Result of a fast context search.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FastContextResult {
    /// Original query
    pub query: String,
    /// Matching files
    pub files: Vec<FileMatch>,
    /// Search time in milliseconds
    pub search_time_ms: u64,
    /// Number of turns used
    pub turns_used: usize,
    /// Total tool calls made
    pub total_tool_calls: usize,
    /// Whether result is from cache
    pub from_cache: bool,
}

impl FastContextResult {
    /// Create a new result.
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            ..Default::default()
        }
    }

    /// Add a file match.
    pub fn add_file(&mut self, file: FileMatch) {
        self.files.push(file);
    }

    /// Get total number of files.
    pub fn total_files(&self) -> usize {
        self.files.len()
    }

    /// Check if empty.
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// Convert to context string for agent injection.
    pub fn to_context_string(&self) -> String {
        if self.files.is_empty() {
            return format!("No relevant code found for: {}", self.query);
        }

        let mut lines = vec![
            format!("# Relevant Code Context for: {}", self.query),
            format!(
                "Found {} file(s) in {}ms\n",
                self.files.len(),
                self.search_time_ms
            ),
        ];

        for file in &self.files {
            lines.push(format!("## {}", file.path));
            for range in &file.line_ranges {
                lines.push(format!("Lines {}-{}:", range.start, range.end));
                if let Some(content) = &range.content {
                    lines.push(format!("```\n{}\n```", content));
                }
            }
            lines.push(String::new());
        }

        lines.join("\n")
    }
}

/// Configuration for FastContext. For your own use: nothing here reads it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FastContextConfig {
    /// Workspace path
    pub workspace_path: Option<String>,
    /// LLM model for intelligent search
    pub model: String,
    /// Maximum search turns
    pub max_turns: usize,
    /// Maximum parallel tool calls
    pub max_parallel: usize,
    /// Timeout per tool call in seconds
    pub timeout: f64,
    /// Enable caching
    pub cache_enabled: bool,
    /// Cache TTL in seconds
    pub cache_ttl: u64,
}

impl Default for FastContextConfig {
    fn default() -> Self {
        Self {
            workspace_path: None,
            model: "gpt-6-luna".to_string(),
            max_turns: 4,
            max_parallel: 8,
            timeout: 30.0,
            cache_enabled: true,
            cache_ttl: 300,
        }
    }
}

impl FastContextConfig {
    /// Create a new config.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set workspace path.
    pub fn workspace_path(mut self, path: impl Into<String>) -> Self {
        self.workspace_path = Some(path.into());
        self
    }

    /// Set model.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Set max turns.
    pub fn max_turns(mut self, turns: usize) -> Self {
        self.max_turns = turns;
        self
    }

    /// Set max parallel.
    pub fn max_parallel(mut self, parallel: usize) -> Self {
        self.max_parallel = parallel;
        self
    }

    /// Set timeout.
    pub fn timeout(mut self, timeout: f64) -> Self {
        self.timeout = timeout;
        self
    }

    /// Enable/disable caching.
    pub fn cache_enabled(mut self, enabled: bool) -> Self {
        self.cache_enabled = enabled;
        self
    }

    /// Set cache TTL.
    pub fn cache_ttl(mut self, ttl: u64) -> Self {
        self.cache_ttl = ttl;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_context_config_defaults() {
        let config = ContextConfig::new();
        assert_eq!(config.model, "gpt-6-luna");
        assert_eq!(config.strategy, OptimizerStrategy::Smart);

        let deserialized: ContextConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(deserialized.model, "gpt-6-luna");

        let fast_config = FastContextConfig::default();
        assert_eq!(fast_config.model, "gpt-6-luna");
    }

    #[test]
    fn test_context_config_builder() {
        let config = ContextConfig::new()
            .model("gpt-4")
            .max_tokens(8000)
            .strategy(OptimizerStrategy::Truncate)
            .with_monitoring();

        assert_eq!(config.model, "gpt-4");
        assert_eq!(config.max_tokens, 8000);
        assert_eq!(config.strategy, OptimizerStrategy::Truncate);
        assert!(config.monitoring);
    }

    #[test]
    fn test_model_limits() {
        assert_eq!(get_model_limit("gpt-6-luna"), 922_000);
        assert_eq!(get_model_limit("openai/gpt-6-luna"), 922_000);
        assert_eq!(get_model_limit("gpt-5"), 272_000);
        assert_eq!(get_model_limit("gpt-4.1-mini"), 1_047_576);
        assert_eq!(get_model_limit("o3-mini"), 200_000);
        assert_eq!(get_model_limit("o4-mini"), 200_000);
        assert_eq!(get_model_limit("gpt-4o"), 128_000);
        assert_eq!(get_model_limit("gpt-4"), 8_192);
        assert_eq!(get_model_limit("claude-3-opus"), 200_000);
        for old in ["claude-3-5-sonnet-20241022", "claude-opus-4-5", "claude-haiku-4-5"] {
            assert_eq!(get_model_limit(old), 200_000, "{old}");
        }
        for new in [
            "claude-opus-4-6",
            "claude-opus-4-8",
            "claude-opus-5",
            "anthropic/claude-opus-5-6",
            "claude-sonnet-4-6",
            "us.anthropic.claude-sonnet-5-6",
            "claude-haiku-5-5",
            "claude-fable-5-2",
            "claude-mythos-5-2",
        ] {
            assert_eq!(get_model_limit(new), 1_000_000, "{new}");
            assert_eq!(get_output_reserve(new), 32_768, "{new}");
        }
        assert_eq!(get_model_limit("unknown"), 8_192);

        assert_eq!(get_output_reserve("gpt-6-luna"), 32_768);
        assert_eq!(get_output_reserve("gpt-5"), 32_768);
        assert_eq!(get_output_reserve("gpt-4.1"), 32_768);
        assert_eq!(get_output_reserve("o3-mini"), 32_768);
        assert_eq!(get_output_reserve("o4-mini"), 32_768);
    }

    #[test]
    fn test_token_estimation() {
        let text = "Hello, world!"; // 13 chars
        let tokens = estimate_tokens_heuristic(text);
        assert!((3..=5).contains(&tokens));
    }

    #[test]
    fn test_context_ledger() {
        let mut ledger = ContextLedger::new(1000);
        assert_eq!(ledger.remaining(), 1000);

        ledger.add(ContextSegment::new("system", 100));
        ledger.add(ContextSegment::new("history", 500));

        assert_eq!(ledger.total_tokens, 600);
        assert_eq!(ledger.remaining(), 400);
        assert!(!ledger.is_over_budget());
        assert!((ledger.utilization() - 0.6).abs() < 0.01);
    }

    #[test]
    fn test_budget_allocation() {
        let budget = BudgetAllocation::new(10000);
        assert_eq!(budget.total, 10000);
        assert_eq!(budget.output_reserve, 2000);
        // Available = 8000, system = 800, history = 4800, tools = 800
        assert_eq!(budget.system, 800);
        assert_eq!(budget.history, 4800);
        assert_eq!(budget.tools, 800);
    }

    #[test]
    fn test_context_budgeter() {
        let budgeter = ContextBudgeter::new("gpt-4o");
        assert_eq!(budgeter.max_tokens, 128_000);
        assert!(budgeter.available() < 128_000);
    }

    #[test]
    fn test_context_manager() {
        let config = ContextConfig::new().model("gpt-4o");
        let mut manager = ContextManager::new(config);

        manager.track_system("You are a helpful assistant.");
        assert!(manager.ledger.total_tokens > 0);

        let remaining_before = manager.remaining();
        manager.track_messages(&[serde_json::json!({"role": "user", "content": "Hello"})]);
        assert!(manager.remaining() < remaining_before);
    }

    #[test]
    fn test_multi_agent_context_manager() {
        let mut multi = MultiAgentContextManager::new();

        multi.register_agent("agent_a", ContextConfig::new().model("gpt-4o"));
        multi.register_agent("agent_b", ContextConfig::new().model("gpt-4"));

        assert!(multi.get("agent_a").is_some());
        assert!(multi.get("agent_b").is_some());
        assert!(multi.get("agent_c").is_none());

        assert_eq!(multi.agent_ids().len(), 2);
    }

    #[test]
    fn test_context_segment() {
        let segment = ContextSegment::new("test", 100)
            .priority(50)
            .content("Test content");

        assert_eq!(segment.name, "test");
        assert_eq!(segment.tokens, 100);
        assert_eq!(segment.priority, 50);
        assert_eq!(segment.content, Some("Test content".to_string()));
    }

    use crate::llm::ToolCall;

    fn call(ids: &[&str]) -> Message {
        let mut message = Message::assistant("");
        message.tool_calls = Some(
            ids.iter()
                .map(|id| ToolCall::new(*id, "search", "{}"))
                .collect(),
        );
        message
    }

    /// Two finished turns, then a turn that is still running tools.
    fn conversation() -> Vec<Message> {
        let long = "word ".repeat(50);
        vec![
            Message::system("Be brief."),
            Message::user(format!("first {long}")),
            call(&["1", "2"]),
            Message::tool("1", &long),
            Message::tool("2", &long),
            Message::assistant(&long),
            Message::user(format!("second {long}")),
            Message::assistant(&long),
            Message::user("newest question"),
            call(&["3"]),
            Message::tool("3", &long),
            call(&["4"]),
            Message::tool("4", "short"),
        ]
    }

    fn tokens(messages: &[Message]) -> usize {
        messages.iter().map(estimate_message_tokens).sum()
    }

    fn assert_no_split_exchange(messages: &[Message]) {
        let intact = drop_incomplete_tool_turns(messages);
        assert_eq!(intact.len(), messages.len());
    }

    #[test]
    fn only_whole_tool_exchanges_are_kept() {
        let named = |content: &str, mut message: Message| {
            message.content = content.into();
            message
        };
        let messages = [
            Message::tool("0", "its call is gone"),
            Message::user("a"),
            named("whole", call(&["1", "2"])),
            Message::tool("2", "b"),
            Message::tool("9", "nobody asked"),
            Message::tool("1", "c"),
            named("one result is missing", call(&["3", "4"])),
            Message::tool("3", "d"),
            call(&["5"]),
            Message::user("e"),
            call(&["6"]),
        ];
        let kept = drop_incomplete_tool_turns(&messages);
        let texts: Vec<_> = kept.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(
            texts,
            ["a", "whole", "b", "c", "one result is missing", "e"]
        );
        assert_eq!(kept[1].tool_calls.as_ref().map(Vec::len), Some(2));
        assert!(kept[4].tool_calls.is_none());
    }

    #[test]
    fn fit_honours_every_budget_and_keeps_what_matters() {
        use OptimizerStrategy::*;
        let messages = conversation();
        let full = tokens(&messages);
        for strategy in [
            Truncate,
            SlidingWindow,
            Smart,
            PruneTools,
            NonDestructive,
            Summarize,
        ] {
            let mut fitted = 0;
            for budget in 0..=full {
                let Ok(kept) = strategy.fit(&messages, budget) else {
                    continue;
                };
                fitted += 1;
                assert!(tokens(&kept) <= budget, "{strategy:?} {budget}");
                assert_eq!(kept[0].role, Role::System);
                assert!(kept.iter().any(|m| m.content == "newest question"));
                assert_eq!(kept.last().unwrap().content, "short");
                assert_no_split_exchange(&kept);
            }
            assert!(
                fitted > 0,
                "{strategy:?} must at least accept messages that fit"
            );
            assert_eq!(strategy.fit(&messages, full).unwrap().len(), messages.len());
        }
    }

    #[test]
    fn trimming_strategies_reach_the_smallest_possible_budget() {
        let messages = conversation();
        let keep: Vec<_> = [0, 8, 11, 12]
            .iter()
            .map(|&i| messages[i].clone())
            .collect();
        let smallest = tokens(&keep);
        for strategy in [
            OptimizerStrategy::Truncate,
            OptimizerStrategy::SlidingWindow,
            OptimizerStrategy::Smart,
        ] {
            assert_eq!(strategy.fit(&messages, smallest).unwrap().len(), 4);
            let err = strategy.fit(&messages, smallest - 1).unwrap_err();
            assert_eq!(err.llm_failure().unwrap().kind, LlmErrorKind::ContextLength);
        }
    }

    #[test]
    fn strategies_differ_in_what_goes_first() {
        let messages = conversation();
        let slightly_less = tokens(&messages) - 1;
        let first_content = |s: OptimizerStrategy| s.fit(&messages, slightly_less).unwrap();

        // Only the first user message is dropped.
        let truncated = first_content(OptimizerStrategy::Truncate);
        assert_eq!(truncated.len(), messages.len() - 1);
        // The whole first turn is dropped, so the window starts with a question.
        let window = first_content(OptimizerStrategy::SlidingWindow);
        assert!(window[1].content.starts_with("second"));
        // Nothing is dropped, one old tool output is blanked.
        let smart = first_content(OptimizerStrategy::Smart);
        assert_eq!(smart.len(), messages.len());
        assert_eq!(smart[3].content, PRUNED_TOOL_OUTPUT);
        assert_ne!(smart[4].content, PRUNED_TOOL_OUTPUT);

        let err = OptimizerStrategy::Summarize
            .fit(&messages, slightly_less)
            .unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)));
    }

    #[test]
    fn broken_tool_exchanges_are_removed() {
        let mut interrupted = call(&["b", "c"]);
        interrupted.content = "Let me look".to_string();
        let messages = [
            Message::tool("a", "orphan"),
            Message::user("hi"),
            interrupted,
            Message::tool("b", "only one of two"),
            Message::user("still there?"),
            call(&["d"]),
        ];
        let kept = fit(&messages, 1_000).unwrap();
        let contents: Vec<_> = kept.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(contents, ["hi", "Let me look", "still there?"]);
        assert!(kept.iter().all(|m| m.tool_calls.is_none()));
        assert!(fit(&[], 0).unwrap().is_empty());
    }

    #[test]
    fn estimates_cover_other_scripts_and_tool_calls() {
        // About one token per character with real tokenizers.
        assert!(estimate_tokens_heuristic(&"漢".repeat(100)) >= 100);
        assert_eq!(estimate_tokens_heuristic("abcd"), 1);
        assert_eq!(estimate_tokens_heuristic(""), 0);

        let mut with_call = Message::assistant("");
        with_call.tool_calls = Some(vec![ToolCall::new("1", "write", "x".repeat(4_000))]);
        assert!(estimate_message_tokens(&with_call) > 1_000);

        let image = serde_json::json!([{"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": "A".repeat(1_000_000)}},
        ]}]);
        let estimate = estimate_messages_tokens(image.as_array().unwrap());
        assert!((1_000..1_100).contains(&estimate), "{estimate}");
    }

    #[test]
    fn model_variants_use_the_longest_matching_prefix() {
        assert_eq!(get_model_limit("gpt-4-turbo-2024-04-09"), 128_000);
        assert_eq!(get_model_limit("gpt-4-32k-0314"), 32_768);
        assert_eq!(get_model_limit("GPT-4o-2024-11-20"), 128_000);
        assert_eq!(get_output_reserve("gpt-4o-2024-11-20"), 16_384);
        assert_eq!(get_model_limit("ft:gpt-4o-mini:acme::1"), 128_000);
        assert_eq!(
            get_model_limit("us.anthropic.claude-3-5-sonnet-20241022-v2:0"),
            200_000
        );
        assert_eq!(get_model_limit("gemini-2.0-flash"), 1_000_000);
        assert_eq!(known_model_limit("gpt-4"), Some(8_192));
        assert_eq!(known_model_limit("my-local-model"), None);
    }

    #[test]
    fn manager_fit_leaves_room_for_tools_and_output() {
        let config = ContextConfig::new()
            .max_tokens(1_000)
            .output_reserve_pct(0.5);
        let tool = ToolDefinition {
            name: "big".to_string(),
            description: "d".repeat(1_600),
            parameters: serde_json::json!({}),
        };
        let messages = [
            Message::user("old ".repeat(100)),
            Message::assistant("ok"),
            Message::user("new"),
        ];
        let manager = ContextManager::new(config.clone());
        assert_eq!(manager.fit(&messages, &[]).unwrap().len(), 3);
        assert_eq!(
            manager
                .fit(&messages, std::slice::from_ref(&tool))
                .unwrap()
                .len(),
            1
        );

        for pct in [1.0, 1.5, -0.1, f64::NAN] {
            let manager = ContextManager::new(config.clone().output_reserve_pct(pct));
            assert!(
                matches!(manager.fit(&messages, &[]), Err(Error::Config(_))),
                "{pct}"
            );
        }
    }

    #[test]
    fn budgets_never_exceed_the_window() {
        // The output reserve is taken once, not again from what remains.
        let budget = ContextBudgeter::with_limits("m", 10_000, 2_000).allocate();
        assert_eq!(
            (budget.total, budget.output_reserve, budget.history),
            (10_000, 2_000, 4_800)
        );

        let small = ContextBudgeter::with_limits("m", 100, 2_000);
        assert_eq!(small.available(), 0);
        assert_eq!(small.allocate().history, 0);

        for ratios in [
            (0.9, 0.9, 0.9),
            (f64::NAN, -1.0, 5.0),
            (f64::INFINITY, 1.0, 1.0),
            (1e308, 0.0, 0.0),
            (1e308, 1e308, 1e308),
        ] {
            let b = BudgetAllocation::with_ratios(1_000, ratios.0, ratios.1, ratios.2);
            assert!(
                b.system + b.history + b.tools + b.output_reserve <= 1_000,
                "{b:?}"
            );
        }
        BudgetAllocation::new(usize::MAX);
    }

    #[test]
    fn shared_segments_count_for_every_agent() {
        let mut multi = MultiAgentContextManager::new();
        multi.register_agent("early", ContextConfig::new());
        multi.add_shared(ContextSegment::new("docs", 500));
        multi.register_agent("late", ContextConfig::new());
        for agent in ["early", "late"] {
            assert_eq!(
                multi.get(agent).unwrap().ledger.total_tokens,
                500,
                "{agent}"
            );
        }
    }

    #[test]
    fn strategy_names_match_presets_and_old_files() {
        let parse = |s: &str| serde_json::from_value::<OptimizerStrategy>(s.into()).unwrap();
        assert_eq!(parse("sliding_window"), OptimizerStrategy::SlidingWindow);
        assert_eq!(parse("slidingwindow"), OptimizerStrategy::SlidingWindow);
    }

    #[test]
    fn reversed_line_range_is_empty() {
        assert_eq!(LineRange::new(10, 2).line_count(), 0);
        assert_eq!(LineRange::new(3, 3).line_count(), 1);
        assert_eq!(LineRange::new(0, usize::MAX).line_count(), usize::MAX);
    }

    #[test]
    fn monitoring_emits_debug_diagnostics_only_when_enabled() {
        use std::io::Write;
        use std::sync::{Arc, Mutex};

        #[derive(Clone, Default)]
        struct Buf(Arc<Mutex<Vec<u8>>>);
        impl Write for Buf {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().write(bytes)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let capture = |config: ContextConfig| -> String {
            let buf = Buf::default();
            let writer = buf.clone();
            let subscriber = tracing_subscriber::fmt()
                .with_max_level(tracing::Level::DEBUG)
                .with_ansi(false)
                .with_writer(move || writer.clone())
                .finish();
            let messages = [Message::user("hello"), Message::assistant("world")];
            let manager = ContextManager::new(config);
            tracing::subscriber::with_default(subscriber, || {
                let fitted = manager.fit(&messages, &[]).unwrap();
                assert_eq!(fitted.len(), 2);
            });
            let bytes = buf.0.lock().unwrap().clone();
            String::from_utf8(bytes).unwrap()
        };

        let quiet = capture(ContextConfig::new().model("gpt-4o"));
        assert!(!quiet.contains("context fitted"), "{quiet}");

        let logged = capture(ContextConfig::new().model("gpt-4o").with_monitoring());
        assert!(logged.contains("context fitted"), "{logged}");
        assert!(logged.contains("model=gpt-4o"), "{logged}");
        assert!(logged.contains("before_messages=2"), "{logged}");
        assert!(logged.contains("after_messages=2"), "{logged}");
        assert!(logged.contains("budget="), "{logged}");
        assert!(logged.contains("strategy=Smart"), "{logged}");
    }
}
