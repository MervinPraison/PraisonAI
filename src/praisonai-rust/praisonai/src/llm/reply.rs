//! From Chat Completions JSON to [`LlmResponse`], whole or streamed.
//!
//! Servers that call themselves compatible differ in what they leave out, so
//! nothing here assumes that a field exists or has the documented type.

use serde_json::Value;

use super::failure::{failure_from_error, find_error};
use super::{LlmEvent, LlmResponse, ToolCall, Usage};
use crate::error::{LlmErrorKind, LlmFailure};

/// Read a complete (non-streamed) reply.
pub(super) fn parse_reply(body: &[u8]) -> Result<LlmResponse, LlmFailure> {
    let body: Value = serde_json::from_slice(body)
        .map_err(|e| invalid(format!("the reply is not valid JSON: {e}")))?;
    if let Some(error) = find_error(&body) {
        return Err(failure_from_error(error, None));
    }
    let choice = first_choice(&body).ok_or_else(|| invalid("no choices in the reply"))?;
    if let Some(error) = find_error(choice) {
        return Err(failure_from_error(error, None));
    }

    let mut reply = Reply {
        finish_reason: string(choice.get("finish_reason")),
        usage: usage(&body),
        ..Default::default()
    };
    if let Some(message) = choice.get("message") {
        reply.content = text(message.get("content"));
        reply.refusal = text(message.get("refusal"));
        for call in array(message.get("tool_calls")) {
            reply.calls.push(PartialCall::new(call));
        }
    }
    reply.finish()
}

/// Builds up a reply from streamed chunks.
#[derive(Default)]
pub(super) struct StreamedReply {
    reply: Reply,
    /// The `index` of the choice that is read. Chunks of other choices, which
    /// nobody asked for, would otherwise be mixed into its text.
    choice: Option<u64>,
}

impl StreamedReply {
    /// Add one chunk and report what is new in it.
    pub fn apply(&mut self, chunk: &Value) -> Result<Vec<LlmEvent>, LlmFailure> {
        if let Some(error) = find_error(chunk) {
            return Err(failure_from_error(error, None));
        }
        let reply = &mut self.reply;
        if let Some(usage) = usage(chunk) {
            reply.usage = Some(usage);
        }
        let mut events = Vec::new();
        // The usage chunk has an empty `choices`.
        let choice = array(chunk.get("choices")).iter().find(|choice| {
            let index = choice.get("index").and_then(Value::as_u64);
            index.is_none_or(|index| *self.choice.get_or_insert(index) == index)
        });
        let Some(choice) = choice else {
            return Ok(events);
        };
        if let Some(error) = find_error(choice) {
            return Err(failure_from_error(error, None));
        }
        if let Some(delta) = choice.get("delta") {
            reply.refusal.push_str(&text(delta.get("refusal")));
            let new_text = text(delta.get("content"));
            if !new_text.is_empty() {
                reply.content.push_str(&new_text);
                events.push(LlmEvent::TextDelta(new_text));
            }
            for fragment in array(delta.get("tool_calls")) {
                events.push(reply.add_fragment(fragment));
            }
        }
        if let Some(reason) = string(choice.get("finish_reason")) {
            reply.finish_reason = Some(reason);
        }
        Ok(events)
    }

    /// Whether the model said it is done. Only usage can still follow.
    pub fn has_finish_reason(&self) -> bool {
        self.reply.finish_reason.is_some()
    }

    /// The whole reply, once the stream has ended properly.
    pub fn complete(&mut self) -> Result<LlmResponse, LlmFailure> {
        std::mem::take(&mut self.reply).finish()
    }
}

#[derive(Default)]
struct Reply {
    content: String,
    refusal: String,
    calls: Vec<PartialCall>,
    finish_reason: Option<String>,
    usage: Option<Usage>,
}

/// A tool call, possibly still missing parts.
struct PartialCall {
    /// The server's own `index`, which is not always present or distinct.
    wire_index: Option<u64>,
    id: Option<String>,
    name: Option<String>,
    arguments: String,
}

impl PartialCall {
    fn new(call: &Value) -> Self {
        let function = call.get("function");
        Self {
            wire_index: call.get("index").and_then(Value::as_u64),
            id: string(call.get("id")),
            name: string(function.and_then(|f| f.get("name"))),
            arguments: arguments(function.and_then(|f| f.get("arguments"))),
        }
    }

    fn finish(self) -> Result<ToolCall, LlmFailure> {
        // Without a name nothing can run. Dropping the call would leave the
        // model waiting for a result, so the reply as a whole is unusable.
        let name = self
            .name
            .ok_or_else(|| invalid("a tool call in the reply has no function name"))?;
        let id = self
            .id
            .unwrap_or_else(|| format!("call_{}", uuid::Uuid::new_v4().simple()));
        // Tools without parameters often come with empty arguments.
        let arguments = if self.arguments.trim().is_empty() {
            "{}".to_string()
        } else {
            self.arguments
        };
        Ok(ToolCall::new(id, name, arguments))
    }
}

impl Reply {
    /// Merge a streamed tool-call fragment into the call it belongs to.
    fn add_fragment(&mut self, fragment: &Value) -> LlmEvent {
        let new = PartialCall::new(fragment);
        let found = self.calls.iter().rposition(|call| {
            // Some servers number every parallel call 0, or not at all. A
            // different ID then marks the next call, and without IDs a
            // different name does.
            let differs = |new: &Option<String>, old: &Option<String>| {
                matches!((new, old), (Some(new), Some(old)) if new != old)
            };
            if differs(&new.id, &call.id) || differs(&new.name, &call.name) {
                return false;
            }
            match new.wire_index {
                Some(index) => call.wire_index == Some(index),
                None => (new.id.is_some() && new.id == call.id) || new.name.is_none(),
            }
        });
        let (id, name, arguments) = (new.id.clone(), new.name.clone(), new.arguments.clone());
        let index = match found {
            Some(index) => {
                let call = &mut self.calls[index];
                call.arguments.push_str(&new.arguments);
                call.id = call.id.take().or(new.id);
                call.name = call.name.take().or(new.name);
                index
            }
            None => {
                self.calls.push(new);
                self.calls.len() - 1
            }
        };
        LlmEvent::ToolCallDelta {
            index,
            id,
            name,
            arguments,
        }
    }

    /// Decide whether this is an answer.
    ///
    /// An empty reply without tool calls is an error, never an empty success:
    /// `Refusal` or `ContentFilter` when the provider says so, otherwise
    /// `InvalidResponse`. The exception is `finish_reason: "length"`, which
    /// is passed on even when empty: a reasoning model that spent all of
    /// `max_tokens` thinking did answer, and the caller can raise the limit.
    fn finish(self) -> Result<LlmResponse, LlmFailure> {
        let finish_reason = self.finish_reason.as_deref();
        if self.content.is_empty() && self.calls.is_empty() {
            if !self.refusal.is_empty() {
                return Err(LlmFailure::new(LlmErrorKind::Refusal, self.refusal));
            }
            match finish_reason {
                Some("length") => {}
                Some("content_filter") => {
                    return Err(LlmFailure::new(
                        LlmErrorKind::ContentFilter,
                        "the provider's content filter stopped the reply",
                    ))
                }
                _ => {
                    return Err(invalid(format!(
                        "the reply has no text and no tool calls (finish_reason: {})",
                        finish_reason.unwrap_or("none")
                    )))
                }
            }
        }
        Ok(LlmResponse {
            content: self.content,
            tool_calls: self
                .calls
                .into_iter()
                .map(PartialCall::finish)
                .collect::<Result<_, _>>()?,
            finish_reason: self.finish_reason,
            usage: self.usage,
        })
    }
}

fn invalid(message: impl Into<String>) -> LlmFailure {
    LlmFailure::new(LlmErrorKind::InvalidResponse, message)
}

fn first_choice(body: &Value) -> Option<&Value> {
    body.get("choices")?.get(0)
}

fn array(value: Option<&Value>) -> &[Value] {
    value.and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

/// A string field, `None` when absent, blank or of another type.
fn string(value: Option<&Value>) -> Option<String> {
    let text = value?.as_str()?;
    (!text.trim().is_empty()).then(|| text.to_string())
}

/// Text sent as a string, or as an array of parts of which only text counts.
fn text(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| part.as_str().or_else(|| part.get("text")?.as_str()))
            .collect(),
        _ => String::new(),
    }
}

/// Tool arguments are a JSON string by contract, a JSON value in practice.
fn arguments(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(value) => value.to_string(),
    }
}

/// Token counts, or `None` if the server sent none: unknown is not zero.
fn usage(body: &Value) -> Option<Usage> {
    let usage = body.get("usage")?;
    let count = |name: &str| {
        let count = usage.get(name)?.as_u64()?;
        Some(u32::try_from(count).unwrap_or(u32::MAX))
    };
    let (prompt, completion) = (count("prompt_tokens"), count("completion_tokens"));
    let total = count("total_tokens");
    prompt.or(completion).or(total)?;
    let (prompt, completion) = (prompt.unwrap_or(0), completion.unwrap_or(0));
    Some(Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: total.unwrap_or_else(|| prompt.saturating_add(completion)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parse(message: Value, finish_reason: Value) -> Result<LlmResponse, LlmFailure> {
        let body = json!({"choices": [{"message": message, "finish_reason": finish_reason}]});
        parse_reply(body.to_string().as_bytes())
    }

    fn kind(message: Value, finish_reason: Value) -> LlmErrorKind {
        parse(message, finish_reason).unwrap_err().kind
    }

    /// Feed chunks, given as `choices[0]`, and return the events and the reply.
    fn stream(choices: &[Value]) -> (Vec<LlmEvent>, Result<LlmResponse, LlmFailure>) {
        let mut reply = StreamedReply::default();
        let mut events = Vec::new();
        for choice in choices {
            events.extend(reply.apply(&json!({"choices": [choice]})).unwrap());
        }
        (events, reply.complete())
    }

    #[test]
    fn no_shape_of_reply_panics() {
        let odd = [
            json!(null),
            json!(1),
            json!("x"),
            json!([]),
            json!({}),
            json!([null]),
            json!({"x": 1}),
            json!([{"function": 1}]),
        ];
        for value in &odd {
            let bodies = [
                value.clone(),
                json!({"choices": value}),
                json!({"choices": [value]}),
                json!({"choices": [{"message": value, "delta": value}], "usage": value}),
                json!({"choices": [{"message": {"content": value}, "delta": {"content": value}}]}),
                json!({"choices": [{"message": {"tool_calls": value}, "delta": {"tool_calls": value}}]}),
                json!({"error": value}),
            ];
            for body in bodies {
                let _ = parse_reply(body.to_string().as_bytes());
                let mut reply = StreamedReply::default();
                let _ = reply.apply(&body);
                let _ = reply.complete();
            }
        }
        assert!(parse_reply(b"<html>").is_err());
        assert!(parse_reply(b"").is_err());
    }

    #[test]
    fn missing_usage_counts_are_filled_in() {
        let usage_of = |usage: Value| super::usage(&json!({ "usage": usage }));
        let partial = usage_of(json!({"prompt_tokens": 3, "completion_tokens": 4})).unwrap();
        assert_eq!(partial.total_tokens, 7);
        let only_total = usage_of(json!({"total_tokens": 9})).unwrap();
        assert_eq!((only_total.prompt_tokens, only_total.total_tokens), (0, 9));
        let huge = usage_of(json!({"prompt_tokens": u64::MAX})).unwrap();
        assert_eq!(huge.prompt_tokens, u32::MAX);
        assert!(usage_of(json!({})).is_none());
        assert!(usage_of(json!(null)).is_none());
    }

    #[test]
    fn content_may_be_parts() {
        let parts = json!({"content": [
            {"type": "thinking", "thinking": "hm"},
            {"type": "text", "text": "a"},
            {"type": "text", "text": "b"},
        ]});
        let reply = parse(parts, json!(null)).unwrap();
        assert_eq!(reply.content, "ab");
        assert_eq!(reply.finish_reason, None);
    }

    #[test]
    fn tool_calls_are_repaired_or_rejected_but_never_dropped() {
        let reply = parse(
            json!({"content": null, "tool_calls": [
                {"id": "a", "function": {"name": "f", "arguments": {"x": 1}}},
                {"function": {"name": "g", "arguments": "{not json"}},
                {"id": "", "function": {"name": "h"}},
            ]}),
            json!("tool_calls"),
        )
        .unwrap();
        let calls = &reply.tool_calls;
        assert_eq!(calls.len(), 3);
        assert_eq!(
            (calls[0].id.as_str(), calls[0].arguments()),
            ("a", r#"{"x":1}"#)
        );
        // Validating the JSON is the agent loop's job.
        assert_eq!(calls[1].arguments(), "{not json");
        assert_eq!(calls[2].arguments(), "{}");
        assert!(!calls[1].id.is_empty() && !calls[2].id.is_empty());
        assert_ne!(calls[1].id, calls[2].id);

        let unnamed = json!({"content": "text", "tool_calls": [{"id": "a", "function": {}}]});
        assert_eq!(kind(unnamed, json!(null)), LlmErrorKind::InvalidResponse);
    }

    #[test]
    fn an_empty_reply_is_not_a_success() {
        let refusal = parse(
            json!({"content": null, "refusal": "I can't"}),
            json!("stop"),
        );
        let refusal = refusal.unwrap_err();
        assert_eq!(refusal.kind, LlmErrorKind::Refusal);
        assert_eq!(refusal.message, "I can't");

        let empty = json!({"content": ""});
        assert_eq!(
            kind(empty.clone(), json!("content_filter")),
            LlmErrorKind::ContentFilter
        );
        assert_eq!(
            kind(empty.clone(), json!("stop")),
            LlmErrorKind::InvalidResponse
        );
        // The caller has to see that the token limit was the reason.
        let cut = parse(empty, json!("length")).unwrap();
        assert_eq!(cut.finish_reason.as_deref(), Some("length"));
        // Partial text is still useful, and marked.
        let filtered = parse(json!({"content": "par"}), json!("content_filter")).unwrap();
        assert_eq!(filtered.content, "par");
    }

    #[test]
    fn errors_inside_a_successful_reply_are_errors() {
        let body = json!({"error": {"message": "slow", "code": 429}});
        let failure = parse_reply(body.to_string().as_bytes()).unwrap_err();
        assert_eq!(failure.kind, LlmErrorKind::RateLimited);

        let body = json!({"choices": [{"error": {"message": "up", "code": 502}}]});
        let failure = parse_reply(body.to_string().as_bytes()).unwrap_err();
        assert_eq!(failure.kind, LlmErrorKind::Server);

        let body = json!({"error": null, "choices": [{"message": {"content": "ok"}}]});
        assert!(parse_reply(body.to_string().as_bytes()).is_ok());
    }

    #[test]
    fn parallel_tool_calls_are_assembled_however_they_are_numbered() {
        let fragment = |index: Value, id: Value, name: Value, arguments: &str| {
            json!({"delta": {"tool_calls": [
                {"index": index, "id": id, "function": {"name": name, "arguments": arguments}}
            ]}})
        };
        let null = || json!(null);
        // OpenAI: interleaved by index.
        let by_index = [
            fragment(json!(0), json!("a"), json!("f"), ""),
            fragment(json!(1), json!("b"), json!("g"), "{\"y\""),
            fragment(json!(0), null(), null(), "{\"x\":1}"),
            fragment(json!(1), null(), null(), ":2}"),
        ];
        // Every call numbered 0, ID repeated in each fragment.
        let all_zero = [
            fragment(json!(0), json!("a"), json!("f"), "{\"x\""),
            fragment(json!(0), json!("a"), null(), ":1}"),
            fragment(json!(0), json!("b"), json!("g"), "{\"y\":2}"),
        ];
        // No index at all.
        let unnumbered = [
            fragment(null(), json!("a"), json!("f"), "{\"x\":1}"),
            fragment(null(), json!("b"), json!("g"), "{\"y\""),
            fragment(null(), null(), null(), ":2}"),
        ];
        for chunks in [&by_index[..], &all_zero[..], &unnumbered[..]] {
            let (events, reply) = stream(chunks);
            assert_eq!(events.len(), chunks.len());
            let calls: Vec<_> = reply
                .unwrap()
                .tool_calls
                .into_iter()
                .map(|c| (c.id, c.function.name, c.function.arguments))
                .collect();
            let expected = [("a", "f", "{\"x\":1}"), ("b", "g", "{\"y\":2}")]
                .map(|(a, b, c)| (a.to_string(), b.to_string(), c.to_string()));
            assert_eq!(calls, expected, "{chunks:?}");
        }

        // Neither index nor ID: each named fragment is a call of its own.
        let (_, reply) = stream(&[
            fragment(null(), null(), json!("f"), "{}"),
            fragment(null(), null(), json!("f"), "{}"),
        ]);
        assert_eq!(reply.unwrap().tool_calls.len(), 2);

        let (_, reply) = stream(&[fragment(json!(0), json!("a"), null(), "{}")]);
        assert_eq!(reply.unwrap_err().kind, LlmErrorKind::InvalidResponse);
    }

    #[test]
    fn calls_with_few_ids_are_told_apart_by_name() {
        let call = |fragment: Value| json!({"delta": {"tool_calls": [fragment]}});
        let f = |name: &str| json!({"name": name, "arguments": "{}"});
        for (first, second) in [
            // All numbered 0, no IDs.
            (
                json!({"index": 0, "function": f("f")}),
                json!({"index": 0, "function": f("g")}),
            ),
            // No numbers, and an ID only on the second.
            (
                json!({"function": f("f")}),
                json!({"id": "b", "function": f("g")}),
            ),
            (
                json!({"function": f("f")}),
                json!({"id": "b", "function": f("f")}),
            ),
        ] {
            let (_, reply) = stream(&[call(first.clone()), call(second.clone())]);
            let calls = reply.unwrap().tool_calls;
            assert_eq!(calls.len(), 2, "{first} {second}");
            assert!(calls.iter().all(|c| c.arguments() == "{}"));
        }
        // An ID that comes after the name belongs to the same call.
        let late_id = json!({"id": "a", "function": {"arguments": ""}});
        let (_, reply) = stream(&[call(json!({"function": f("f")})), call(late_id)]);
        let calls = reply.unwrap().tool_calls;
        assert_eq!((calls.len(), calls[0].id.as_str()), (1, "a"));
    }

    #[test]
    fn only_one_choice_of_a_stream_is_read() {
        let chunk = |index: u64, text: &str| json!({"index": index, "delta": {"content": text}});
        let (events, reply) = stream(&[
            chunk(0, "a"),
            chunk(1, "X"),
            chunk(0, "b"),
            json!({"index": 1, "delta": {}, "finish_reason": "length"}),
            json!({"index": 0, "delta": {}, "finish_reason": "stop"}),
        ]);
        let reply = reply.unwrap();
        assert_eq!((events.len(), reply.content.as_str()), (2, "ab"));
        assert_eq!(reply.finish_reason.as_deref(), Some("stop"));

        // In one chunk, and a server that counts from 1.
        let mut reply = StreamedReply::default();
        let both = json!({"choices": [chunk(1, "a"), chunk(2, "X")]});
        reply.apply(&both).unwrap();
        assert_eq!(reply.complete().unwrap().content, "a");
    }
}
