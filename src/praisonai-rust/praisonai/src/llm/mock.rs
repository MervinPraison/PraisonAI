//! Scripted provider for tests.

use std::collections::VecDeque;

use async_trait::async_trait;

use super::{LlmProvider, LlmResponse, Message, ToolCall, Usage};
use crate::error::{Error, Result};
use crate::tools::ToolDefinition;

/// Mock LLM provider for testing (no API calls)
///
/// Replies are returned in the order they were added. Text and tool calls
/// queued separately are paired up: the first text goes with the first tool
/// calls. Once the queues are empty it answers `"Mock response"`.
pub struct MockLlmProvider {
    model: String,
    responses: std::sync::Mutex<VecDeque<String>>,
    tool_calls: std::sync::Mutex<VecDeque<Vec<ToolCall>>>,
    errors: std::sync::Mutex<VecDeque<Error>>,
    requests: std::sync::Mutex<Vec<Vec<Message>>>,
}

impl MockLlmProvider {
    /// Create a new mock provider
    pub fn new() -> Self {
        Self {
            model: "mock-model".to_string(),
            responses: Default::default(),
            tool_calls: Default::default(),
            errors: Default::default(),
            requests: Default::default(),
        }
    }

    /// Add a response to return (FIFO queue)
    pub fn add_response(&self, response: impl Into<String>) {
        lock(&self.responses).push_back(response.into());
    }

    /// Add tool calls to return with next response
    pub fn add_tool_calls(&self, calls: Vec<ToolCall>) {
        lock(&self.tool_calls).push_back(calls);
    }

    /// Fail the next call with this error. Queued errors are returned before
    /// any queued response.
    pub fn add_error(&self, error: Error) {
        lock(&self.errors).push_back(error);
    }

    /// The messages of every call received so far, oldest first.
    pub fn requests(&self) -> Vec<Vec<Message>> {
        lock(&self.requests).clone()
    }

    /// Create with a single response
    pub fn with_response(response: impl Into<String>) -> Self {
        let provider = Self::new();
        provider.add_response(response);
        provider
    }
}

/// Lock a mutex, ignoring poisoning: the queues stay usable after a panic.
fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl Default for MockLlmProvider {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl LlmProvider for MockLlmProvider {
    async fn chat(
        &self,
        messages: &[Message],
        _tools: Option<&[ToolDefinition]>,
    ) -> Result<LlmResponse> {
        lock(&self.requests).push(messages.to_vec());
        if let Some(error) = lock(&self.errors).pop_front() {
            return Err(error);
        }

        let tool_calls = lock(&self.tool_calls).pop_front().unwrap_or_default();
        let content = lock(&self.responses).pop_front().unwrap_or_else(|| {
            if tool_calls.is_empty() {
                "Mock response".to_string()
            } else {
                String::new()
            }
        });
        let finish_reason = if tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        };

        Ok(LlmResponse {
            content,
            tool_calls,
            finish_reason: Some(finish_reason.to_string()),
            usage: Some(Usage {
                prompt_tokens: 10,
                completion_tokens: 20,
                total_tokens: 30,
            }),
            ..Default::default()
        })
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
        let response = self.chat(messages, tools).await?;
        Ok(Box::new(futures::stream::iter([Ok(response.content)])))
    }

    fn model(&self) -> &str {
        &self.model
    }
}
