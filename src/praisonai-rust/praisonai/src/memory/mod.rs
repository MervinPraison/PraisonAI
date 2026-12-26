//! Memory system for PraisonAI
//!
//! This module provides memory abstractions for agents.
//! Memory stores conversation history and can be extended with long-term storage.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

use crate::config::MemoryConfig;
use crate::error::{Error, Result};
use crate::llm::{Message, Role};

const DEFAULT_MAX_MESSAGES: usize = 100;

/// Conversation history storage
///
/// Holds about `max_messages` messages. Over the limit, the oldest go first,
/// in units a provider still accepts:
///
/// - whole turns (a user message and everything up to the next one);
/// - within the newest turn, an assistant message together with the tool
///   results that answer it.
///
/// System messages, the newest user message and the newest exchange are always
/// kept, even if that exceeds the limit. A limit of 0 turns history off: only
/// system messages are kept.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationHistory {
    messages: VecDeque<Message>,
    max_messages: usize,
}

impl Default for ConversationHistory {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_MESSAGES)
    }
}

impl ConversationHistory {
    /// Create a new conversation history
    pub fn new(max_messages: usize) -> Self {
        Self {
            messages: VecDeque::new(),
            max_messages,
        }
    }

    /// Add a message to the history
    pub fn add(&mut self, message: Message) {
        self.messages.push_back(message);
        self.trim();
    }

    /// Add the messages of a whole turn, trimming once at the end.
    pub fn add_turn(&mut self, messages: impl IntoIterator<Item = Message>) {
        self.messages.extend(messages);
        self.trim();
    }

    /// Drop the oldest units until the history fits. See the type's docs.
    fn trim(&mut self) {
        if self.max_messages == 0 {
            self.messages.retain(|m| m.role == Role::System);
            return;
        }
        let mut excess = self.messages.len().saturating_sub(self.max_messages);
        if excess == 0 {
            return;
        }

        let newest_user = self.messages.iter().rposition(|m| m.role == Role::User);
        // Tool results that are still to come belong to this message.
        let newest_exchange = self
            .messages
            .iter()
            .rposition(|m| matches!(m.role, Role::User | Role::Assistant))
            .unwrap_or(0);

        let mut index = 0;
        let mut dropping = true;
        self.messages.retain(|message| {
            let i = index;
            index += 1;
            if message.role == Role::System {
                return true;
            }
            if i >= newest_exchange || Some(i) == newest_user {
                dropping = false;
            } else {
                let unit_starts = if newest_user.is_some_and(|user| i < user) {
                    message.role == Role::User
                } else {
                    message.role != Role::Tool
                };
                if unit_starts {
                    dropping = excess > 0;
                }
            }
            if dropping {
                excess = excess.saturating_sub(1);
            }
            !dropping
        });
    }

    /// Get all messages
    pub fn messages(&self) -> Vec<Message> {
        self.messages.iter().cloned().collect()
    }

    /// Clear the history
    pub fn clear(&mut self) {
        self.messages.clear();
    }

    /// Get the number of messages
    pub fn len(&self) -> usize {
        self.messages.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }
}

/// Trait for memory adapters
///
/// Short-term memory is the conversation. Long-term memory is optional: an
/// adapter without it keeps the default methods, which return
/// [`Error::Unsupported`] instead of pretending to store.
#[async_trait]
pub trait MemoryAdapter: Send + Sync {
    /// Store a message in short-term memory
    async fn store_short_term(&mut self, message: Message) -> Result<()>;

    /// Store all messages of one turn: the user message, tool calls, tool
    /// results and the answer.
    ///
    /// The default stores them one by one, so an error can leave part of the
    /// turn behind. Persistent adapters should override it with a transaction.
    async fn store_turn(&mut self, messages: Vec<Message>) -> Result<()> {
        for message in messages {
            self.store_short_term(message).await?;
        }
        Ok(())
    }

    /// Search short-term memory
    async fn search_short_term(&self, query: &str, limit: usize) -> Result<Vec<Message>>;

    /// Get all short-term messages
    async fn get_short_term(&self) -> Result<Vec<Message>>;

    /// Clear short-term memory
    async fn clear_short_term(&mut self) -> Result<()>;

    /// Store in long-term memory (optional)
    async fn store_long_term(
        &mut self,
        _text: &str,
        _metadata: Option<serde_json::Value>,
    ) -> Result<()> {
        Err(no_long_term())
    }

    /// Search long-term memory (optional)
    async fn search_long_term(&self, _query: &str, _limit: usize) -> Result<Vec<String>> {
        Err(no_long_term())
    }
}

fn no_long_term() -> Error {
    Error::unsupported(
        "this memory adapter has no long-term memory; use a `MemoryAdapter` that implements \
         `store_long_term` and `search_long_term`",
    )
}

/// In-memory adapter (default)
///
/// Keeps the conversation in this process. It has no long-term memory.
pub struct InMemoryAdapter {
    history: ConversationHistory,
}

impl InMemoryAdapter {
    /// Create a new in-memory adapter
    pub fn new(max_messages: usize) -> Self {
        Self {
            history: ConversationHistory::new(max_messages),
        }
    }
}

impl Default for InMemoryAdapter {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_MESSAGES)
    }
}

#[async_trait]
impl MemoryAdapter for InMemoryAdapter {
    async fn store_short_term(&mut self, message: Message) -> Result<()> {
        self.history.add(message);
        Ok(())
    }

    async fn store_turn(&mut self, messages: Vec<Message>) -> Result<()> {
        self.history.add_turn(messages);
        Ok(())
    }

    async fn search_short_term(&self, query: &str, limit: usize) -> Result<Vec<Message>> {
        // Simple substring search
        let query_lower = query.to_lowercase();
        let results: Vec<_> = self
            .history
            .messages
            .iter()
            .filter(|m| m.content.to_lowercase().contains(&query_lower))
            .take(limit)
            .cloned()
            .collect();
        Ok(results)
    }

    async fn get_short_term(&self) -> Result<Vec<Message>> {
        Ok(self.history.messages())
    }

    async fn clear_short_term(&mut self) -> Result<()> {
        self.history.clear();
        Ok(())
    }
}

/// Memory manager for agents
pub struct Memory {
    adapter: Box<dyn MemoryAdapter>,
    config: MemoryConfig,
}

impl Memory {
    /// Create a new memory with the given adapter
    ///
    /// The adapter decides where messages go, so `config.provider` and
    /// `config.max_messages` are not used here.
    pub fn new(adapter: impl MemoryAdapter + 'static, config: MemoryConfig) -> Self {
        Self {
            adapter: Box::new(adapter),
            config,
        }
    }

    /// Create a new in-memory memory
    ///
    /// Settings that in-process memory cannot honour are logged as a warning
    /// and ignored. Use [`try_in_memory`](Self::try_in_memory) to fail instead.
    pub fn in_memory(config: MemoryConfig) -> Self {
        if let Some(problem) = in_memory_problem(&config) {
            tracing::warn!("ignoring memory setting: {problem}");
        }
        Self::new(InMemoryAdapter::new(config.max_messages), config)
    }

    /// Create a new in-memory memory, or fail if the config asks for a storage
    /// provider or for long-term memory, which in-process memory does not have.
    pub fn try_in_memory(config: MemoryConfig) -> Result<Self> {
        match in_memory_problem(&config) {
            Some(problem) => Err(Error::unsupported(problem)),
            None => Ok(Self::in_memory(config)),
        }
    }

    /// Create with default config
    pub fn default_memory() -> Self {
        Self::in_memory(MemoryConfig::default())
    }

    /// Store a message
    ///
    /// Does nothing when short-term memory is switched off.
    pub async fn store(&mut self, message: Message) -> Result<()> {
        if self.config.use_short_term {
            self.adapter.store_short_term(message).await?;
        }
        Ok(())
    }

    /// Store all messages of one turn together, so that history never holds a
    /// question without its answer or a tool call without its result.
    ///
    /// Does nothing when short-term memory is switched off. As atomic as the
    /// adapter's [`MemoryAdapter::store_turn`].
    pub async fn store_turn(&mut self, messages: Vec<Message>) -> Result<()> {
        if self.config.use_short_term && !messages.is_empty() {
            self.adapter.store_turn(messages).await?;
        }
        Ok(())
    }

    /// Get conversation history
    ///
    /// Empty when short-term memory is switched off, even if the adapter still
    /// holds messages from before.
    pub async fn history(&self) -> Result<Vec<Message>> {
        if !self.config.use_short_term {
            return Ok(Vec::new());
        }
        self.adapter.get_short_term().await
    }

    /// Search conversation history
    ///
    /// Empty when short-term memory is switched off.
    pub async fn search(&self, query: &str, limit: usize) -> Result<Vec<Message>> {
        if !self.config.use_short_term {
            return Ok(Vec::new());
        }
        self.adapter.search_short_term(query, limit).await
    }

    /// Store a fact in the adapter's long-term memory
    ///
    /// Fails if `use_long_term` is off or the adapter has no long-term memory.
    pub async fn store_long_term(
        &mut self,
        text: &str,
        metadata: Option<serde_json::Value>,
    ) -> Result<()> {
        self.require_long_term()?;
        self.adapter.store_long_term(text, metadata).await
    }

    /// Search the adapter's long-term memory
    ///
    /// Fails if `use_long_term` is off or the adapter has no long-term memory.
    pub async fn search_long_term(&self, query: &str, limit: usize) -> Result<Vec<String>> {
        self.require_long_term()?;
        self.adapter.search_long_term(query, limit).await
    }

    fn require_long_term(&self) -> Result<()> {
        if self.config.use_long_term {
            return Ok(());
        }
        Err(Error::config(
            "long-term memory is off; enable it with `MemoryConfig::with_long_term`",
        ))
    }

    /// Clear memory
    pub async fn clear(&mut self) -> Result<()> {
        self.adapter.clear_short_term().await
    }

    /// Get the config
    pub fn config(&self) -> &MemoryConfig {
        &self.config
    }
}

/// The setting in-process memory would silently ignore, if any.
fn in_memory_problem(config: &MemoryConfig) -> Option<String> {
    const INSTEAD: &str = "pass a `MemoryAdapter` to `Memory::new` and give that to \
                           `AgentBuilder::with_memory`";
    if config.provider != "memory" {
        Some(format!(
            "memory provider {:?} is not built in; {INSTEAD}",
            config.provider
        ))
    } else if config.use_long_term {
        Some(format!(
            "in-process memory has no long-term memory; {INSTEAD}. The agent itself \
             uses the history only, so store and search long-term memory yourself"
        ))
    } else {
        None
    }
}

impl Default for Memory {
    fn default() -> Self {
        Self::default_memory()
    }
}

impl std::fmt::Debug for Memory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Memory")
            .field("config", &self.config)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ToolCall;

    #[test]
    fn test_conversation_history() {
        let mut history = ConversationHistory::new(5);

        history.add(Message::user("Hello"));
        history.add(Message::assistant("Hi there!"));

        assert_eq!(history.len(), 2);
        assert!(!history.is_empty());
    }

    #[test]
    fn test_history_trimming() {
        let mut history = ConversationHistory::new(3);

        history.add(Message::system("You are helpful"));
        history.add(Message::user("1"));
        history.add(Message::assistant("1"));
        history.add(Message::user("2"));
        history.add(Message::assistant("2"));

        // Should keep system message and trim oldest non-system
        assert_eq!(history.len(), 3);
        assert_eq!(history.messages()[0].role, Role::System);
    }

    #[tokio::test]
    async fn test_in_memory_adapter() {
        let mut adapter = InMemoryAdapter::default();

        adapter
            .store_short_term(Message::user("Hello world"))
            .await
            .unwrap();
        adapter
            .store_short_term(Message::assistant("Hi!"))
            .await
            .unwrap();

        let messages = adapter.get_short_term().await.unwrap();
        assert_eq!(messages.len(), 2);

        let search = adapter.search_short_term("world", 10).await.unwrap();
        assert_eq!(search.len(), 1);
    }

    fn calls(ids: &[&str]) -> Message {
        let mut message = Message::assistant("");
        message.tool_calls = Some(ids.iter().map(|id| ToolCall::new(*id, "t", "{}")).collect());
        message
    }

    /// Every tool result must follow the call it answers, and every call that
    /// is not the newest exchange must have all its results.
    fn assert_valid(history: &ConversationHistory) {
        let messages = history.messages();
        let mut open: Vec<String> = Vec::new();
        for message in &messages {
            match message.role {
                Role::Tool => {
                    let id = message.tool_call_id.as_ref().unwrap();
                    let at = open.iter().position(|o| o == id);
                    open.remove(at.unwrap_or_else(|| panic!("orphan {id}: {messages:?}")));
                }
                Role::System => {}
                _ => {
                    assert!(open.is_empty(), "unanswered {open:?}: {messages:?}");
                    let ids = message.tool_calls.iter().flatten();
                    open = ids.map(|c| c.id.clone()).collect();
                }
            }
        }
    }

    fn text(history: &ConversationHistory) -> Vec<String> {
        history.messages().into_iter().map(|m| m.content).collect()
    }

    #[test]
    fn trimming_never_breaks_a_tool_exchange() {
        let turns = |n: usize| {
            [
                Message::user(format!("question {n}")),
                calls(&["a", "b"]),
                Message::tool("a", "1"),
                Message::tool("b", "2"),
                calls(&["c"]),
                Message::tool("c", "3"),
                Message::assistant(format!("answer {n}")),
            ]
        };
        for limit in 1..20 {
            let mut history = ConversationHistory::new(limit);
            history.add(Message::system("rules"));
            for n in 0..4 {
                for message in turns(n) {
                    history.add(message);
                    assert_valid(&history);
                    let texts = text(&history);
                    assert_eq!(texts[0], "rules");
                    assert_eq!(texts[1..].iter().filter(|t| **t == "rules").count(), 0);
                    assert!(
                        texts.contains(&format!("question {n}")),
                        "limit {limit}: {texts:?}"
                    );
                }
            }
            // rules, question 3, answer 3 at the least
            assert!(
                history.len() <= limit.max(3),
                "limit {limit}: {}",
                history.len()
            );
            // What is left starts with a question.
            assert_eq!(history.messages()[1].role, Role::User);
        }
    }

    #[test]
    fn long_turn_loses_its_oldest_exchanges_first() {
        let mut history = ConversationHistory::new(4);
        history.add(Message::user("q"));
        for id in ["1", "2", "3"] {
            history.add(calls(&[id]));
            history.add(Message::tool(id, format!("r{id}")));
        }
        assert_valid(&history);
        assert_eq!(text(&history), ["q", "", "r3"]);
    }

    #[test]
    fn default_history_keeps_messages() {
        let mut history = ConversationHistory::default();
        history.add(Message::user("hello"));
        assert_eq!(history.len(), 1);
    }

    #[test]
    fn zero_limit_turns_history_off() {
        let mut history = ConversationHistory::new(0);
        history.add(Message::system("rules"));
        history.add(Message::user("hello"));
        history.add_turn([Message::user("a"), Message::assistant("b")]);
        assert_eq!(text(&history), ["rules"]);
    }

    #[tokio::test]
    async fn turn_is_stored_whole() {
        let turn = || {
            vec![
                Message::user("q"),
                calls(&["1"]),
                Message::tool("1", "r"),
                Message::assistant("a"),
            ]
        };
        let mut memory = Memory::in_memory(MemoryConfig::new().max_messages(5));
        memory.store_turn(turn()).await.unwrap();
        memory.store_turn(turn()).await.unwrap();
        // 8 messages do not fit, so the first turn goes as a whole.
        assert_eq!(memory.history().await.unwrap().len(), 4);
    }

    /// An adapter written before `store_turn` existed.
    #[derive(Default)]
    struct Minimal(Vec<Message>);

    #[async_trait]
    impl MemoryAdapter for Minimal {
        async fn store_short_term(&mut self, message: Message) -> Result<()> {
            self.0.push(message);
            Ok(())
        }
        async fn search_short_term(&self, _: &str, _: usize) -> Result<Vec<Message>> {
            Ok(self.0.clone())
        }
        async fn get_short_term(&self) -> Result<Vec<Message>> {
            Ok(self.0.clone())
        }
        async fn clear_short_term(&mut self) -> Result<()> {
            self.0.clear();
            Ok(())
        }
    }

    #[tokio::test]
    async fn existing_adapters_get_store_turn_in_order() {
        let mut memory = Memory::new(Minimal::default(), MemoryConfig::new());
        let turn = vec![Message::user("q"), Message::assistant("a")];
        memory.store_turn(turn).await.unwrap();
        let roles: Vec<_> = memory
            .history()
            .await
            .unwrap()
            .iter()
            .map(|m| m.role)
            .collect();
        assert_eq!(roles, [Role::User, Role::Assistant]);
    }

    #[tokio::test]
    async fn short_term_off_neither_stores_nor_recalls() {
        let mut config = MemoryConfig::new();
        config.use_short_term = false;
        let old = Minimal(vec![Message::user("from before")]);
        let mut memory = Memory::new(old, config);
        memory.store_turn(vec![Message::user("new")]).await.unwrap();

        assert!(memory.history().await.unwrap().is_empty());
        assert!(memory.search("before", 5).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn long_term_memory_never_pretends() {
        let mut off = Memory::new(Minimal::default(), MemoryConfig::new());
        assert!(matches!(
            off.store_long_term("x", None).await,
            Err(Error::Config(_))
        ));

        let mut on = Memory::new(Minimal::default(), MemoryConfig::new().with_long_term());
        assert!(matches!(
            on.store_long_term("x", None).await,
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            on.search_long_term("x", 1).await,
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn in_process_memory_rejects_settings_it_cannot_honour() {
        assert!(Memory::try_in_memory(MemoryConfig::new()).is_ok());
        for config in [
            MemoryConfig::new().provider("sqlite"),
            MemoryConfig::new().with_long_term(),
        ] {
            assert!(matches!(
                Memory::try_in_memory(config),
                Err(Error::Unsupported(_))
            ));
        }
    }
}
