//! The request of the Responses API.

use std::borrow::Cow;
use std::hash::{DefaultHasher, Hash, Hasher};

use serde_json::{json, Map, Value};

use super::super::driver::Fallback;
use super::super::endpoint::Endpoint;
use super::super::noted::{replay, Notes, Part};
use super::super::openai::{
    effort_and_temperature, json_schema, never_reasons, wire_model, wire_schema, BAD_SCHEMA,
    NO_SCHEMAS, NO_STREAMING, NO_TEMPERATURE,
};
use super::super::output::instruction;
use super::super::reply::refused;
use super::super::{LlmConfig, LlmRequest, Message, Role, ToolCall};
use super::EXTRA;
use crate::error::LlmFailure;
use crate::tools::ToolDefinition;

pub(super) const FALLBACKS: &[Fallback] = &[
    NO_STREAMING,
    NO_TEMPERATURE,
    Fallback {
        signs: NO_SCHEMAS,
        change: |_, body| schema_in_words(body),
    },
];

pub(super) const REPAIRS: &[Fallback] = &[
    Fallback {
        signs: BAD_SCHEMA,
        change: |_, body| schema_in_words(body),
    },
    // Reasoning of another organization, region or server, or for a model that
    // takes none. The model can still go on without it.
    Fallback {
        signs: &[
            "ncrypted content",
            "encrypted_content",
            "Item with id 'rs_",
            "of type 'reasoning' was provided without",
            "Reasoning input items can only be provided",
            // Fields of another server.
            "Unknown parameter: 'input[",
            "Invalid 'input[",
            "Missing required parameter: 'input[",
        ],
        change: |_, body| remove_reasoning(body),
    },
];

pub(super) fn body(
    config: &LlmConfig,
    request: LlmRequest<'_>,
    endpoint: &Endpoint,
    stream: bool,
) -> Result<Value, LlmFailure> {
    let (instructions, mut input) = conversation(request.messages)?;
    // It would be refused and repaired each time. Elsewhere a name says nothing.
    if endpoint.is_official() && never_reasons(&config.model) {
        input.retain(|item| !is_reasoning(item));
    }
    let mut body = Map::new();
    body.insert("model".into(), wire_model(config, endpoint)?.into());
    if !instructions.is_empty() {
        if endpoint.is_official() {
            // From GPT-6.2 on, OpenAI puts `instructions` behind the input, where
            // they are never cached and cost the full price each time.
            input.insert(0, json!({"role": "developer", "content": instructions}));
        } else {
            body.insert("instructions".into(), instructions.into());
        }
    }
    // The reply has the encrypted reasoning without asking for it in `include`,
    // which OpenAI only still accepts and servers may refuse for other models.
    body.insert("store".into(), false.into());
    body.insert("input".into(), input.into());
    if let Some(tools) = request.tools.filter(|tools| !tools.is_empty()) {
        body.insert("tools".into(), tools.iter().map(tool).collect());
    }
    let (effort, temperature) = effort_and_temperature(config, false);
    if let Some(effort) = effort {
        body.insert("reasoning".into(), json!({"effort": effort}));
    }
    if let Some(temperature) = temperature {
        body.insert("temperature".into(), json!(temperature));
    }
    if let Some(limit) = config.max_tokens {
        body.insert("max_output_tokens".into(), limit.into());
    }
    if let Some(output) = request.output {
        match json_schema(output, endpoint.is_official())? {
            Some(mut format) => {
                format["type"] = "json_schema".into();
                body.insert("text".into(), json!({"format": format}));
            }
            None => add_instruction(&mut body, &output.instruction()),
        }
    }
    if stream {
        body.insert("stream".into(), true.into());
    }
    Ok(body.into())
}

/// The instructions, and the items of the conversation.
fn conversation(messages: &[Message]) -> Result<(String, Vec<Value>), LlmFailure> {
    let mut system = Vec::new();
    let mut input = Vec::new();
    for message in messages {
        match message.role {
            Role::System if message.content.trim().is_empty() => {}
            Role::System => system.push(message.content.as_str()),
            Role::User if message.images.is_empty() => {
                input.push(json!({"role": "user", "content": message.content}));
            }
            Role::User => {
                let text = Some(&message.content).filter(|text| !text.trim().is_empty());
                let text = text.map(|text| json!({"type": "input_text", "text": text}));
                let images = message.images.iter();
                let images =
                    images.map(|i| json!({"type": "input_image", "image_url": i.as_url()}));
                let content: Vec<_> = text.into_iter().chain(images).collect();
                input.push(json!({"role": "user", "content": content}));
            }
            Role::Assistant => {
                let calls = message.tool_calls.iter().flatten().map(function_call);
                input.extend(replay::<Items>(message, calls.collect()));
            }
            Role::Tool => input.push(json!({
                "type": "function_call_output",
                "call_id": wire_id(message.tool_call_id.as_deref().unwrap_or_default()),
                "output": message.content,
            })),
        }
    }
    // Chat Completions answers a system message alone. Here there has to be input.
    if input.is_empty() {
        let system = system.drain(..);
        input.extend(system.map(|text| json!({"role": "system", "content": text})));
    }
    if input.is_empty() {
        return Err(refused("the conversation has no message with content"));
    }
    Ok((system.join("\n\n"), input))
}

/// Without the `id` of the item, which would tie it to the reasoning before it.
fn function_call(call: &ToolCall) -> Value {
    json!({
        "type": "function_call",
        "call_id": wire_id(&call.id),
        "name": call.name(),
        "arguments": call.arguments(),
    })
}

/// Other providers' IDs can be longer than the 64 characters that this API takes.
/// What was cut off is replaced by a hash, so that different IDs stay different.
fn wire_id(id: &str) -> Cow<'_, str> {
    if id.chars().count() <= 64 {
        return id.into();
    }
    let mut hash = DefaultHasher::new();
    id.hash(&mut hash);
    let start: String = id.chars().take(47).collect();
    format!("{start}_{:016x}", hash.finish()).into()
}

fn tool(tool: &ToolDefinition) -> Value {
    json!({
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": wire_schema(&tool.parameters),
        // Left out, the API tries strict mode, which makes every parameter required.
        "strict": false,
    })
}

/// What was noted about a reply, in the order in which it came:
///
/// - a reasoning item, whole. Without `encrypted_content` it is there only for
///   its text, see [`Notes::readable`]
/// - `{"type": "message", "length", "phase"}` for text in [`Message::content`]
/// - `{"type": "message", "text", "phase"}` for commentary, which is not in there
/// - `{"type": "function_call"}`
struct Items;

impl Notes for Items {
    const KEY: &'static str = EXTRA;
    const LIST: &'static str = "items";

    fn part(noted: &Value) -> Option<Part> {
        match noted["type"].as_str()? {
            // Without its content the server would look for it, and find nothing.
            "reasoning" => Some(match noted["encrypted_content"].as_str() {
                Some(_) => Part::Reasoning,
                None => Part::Unsent,
            }),
            "function_call" => Some(Part::Call),
            "message" => match noted["text"].as_str() {
                Some(text) => Some(Self::text(text, Some(noted)).map_or(Part::Unsent, Part::Other)),
                None => Some(Part::Text),
            },
            _ => None,
        }
    }

    fn text(text: &str, noted: Option<&Value>) -> Option<Value> {
        if text.trim().is_empty() {
            return None;
        }
        let mut message = json!({"role": "assistant", "content": text});
        if let Some(phase) = noted.and_then(|noted| noted["phase"].as_str()) {
            message["phase"] = phase.into();
        }
        Some(message)
    }

    fn readable(noted: &[Value]) -> String {
        super::reply::readable(noted)
    }
}

/// Ask in words for what `text.format` demands.
fn schema_in_words(body: &mut Map<String, Value>) -> bool {
    let text = body.remove("text");
    let Some(schema) = text
        .as_ref()
        .and_then(|text| text.pointer("/format/schema"))
    else {
        return false;
    };
    add_instruction(body, &instruction(schema));
    true
}

fn add_instruction(body: &mut Map<String, Value>, text: &str) {
    let before = body.get("instructions").and_then(Value::as_str);
    let all = before.into_iter().chain([text]).collect::<Vec<_>>();
    let all = all.join("\n\n");
    body.insert("instructions".into(), all.into());
}

fn is_reasoning(item: &Value) -> bool {
    item["type"] == "reasoning"
}

/// Take reasoning out of a request: that from before the last message of the
/// user, or if there is none, the rest. After a change of the key or the server
/// only the older one is refused, and the model needs the newest to go on with
/// its calls.
fn remove_reasoning(body: &mut Map<String, Value>) -> bool {
    let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) else {
        return false;
    };
    let turn = input.iter().rposition(|item| item["role"] == "user");
    let turn = turn.unwrap_or(0);
    let has_earlier = input[..turn].iter().any(is_reasoning);
    let before = input.len();
    let mut index = 0;
    input.retain(|item| {
        let is_removed = is_reasoning(item) && (index < turn || !has_earlier);
        index += 1;
        !is_removed
    });
    input.len() < before
}

#[cfg(test)]
mod tests {
    use super::super::super::driver::Wire;
    use super::super::super::endpoint::Deadline;
    use super::super::super::test_server::{Reply, TestServer};
    use super::super::super::{LlmEvent, LlmProvider, OutputSchema};
    use super::super::{OpenAiResponsesProvider, Responses};
    use super::*;
    use crate::error::LlmErrorKind;
    use futures::StreamExt;
    use std::time::Duration;
    use LlmErrorKind::*;

    const OFFICIAL: &str = "https://api.openai.com/v1";

    fn config(model: &str, base_url: &str) -> LlmConfig {
        LlmConfig::new(model)
            .api_key("sk-secret")
            .base_url(base_url)
            .timeout(Duration::from_secs(5))
    }

    fn try_body(
        config: LlmConfig,
        request: LlmRequest<'_>,
        stream: bool,
    ) -> Result<Value, LlmFailure> {
        let provider = OpenAiResponsesProvider::new(config);
        let call = provider.0.prepare(request, stream)?;
        call.body()
    }

    fn body_of(config: LlmConfig, request: LlmRequest<'_>) -> Value {
        try_body(config, request, false).unwrap()
    }

    /// The items that are sent for these messages.
    fn input(messages: &[Message]) -> Value {
        let request = LlmRequest::new(messages, None);
        body_of(config("gpt-6-luna", OFFICIAL), request)["input"].take()
    }

    fn user(text: &str) -> Value {
        json!({"role": "user", "content": text})
    }

    fn said(text: &str) -> Value {
        json!({"role": "assistant", "content": text})
    }

    fn said_in(phase: &str, text: &str) -> Value {
        json!({"role": "assistant", "content": text, "phase": phase})
    }

    fn call(id: &str, name: &str) -> Value {
        json!({"type": "function_call", "call_id": id, "name": name, "arguments": "{}"})
    }

    fn result(id: &str, output: &str) -> Value {
        json!({"type": "function_call_output", "call_id": id, "output": output})
    }

    fn reasoning(id: &str, summary: &str) -> Value {
        json!({"type": "reasoning", "id": id, "encrypted_content": format!("secret of {id}"),
               "summary": [{"type": "summary_text", "text": summary}]})
    }

    /// A reply with these calls, as the agent keeps it.
    fn asks(text: &str, reasoning: &str, calls: &[&str], noted: Value) -> Message {
        let mut message = Message::assistant(text);
        let calls = calls.iter().map(|id| ToolCall::new(*id, "f", "{}"));
        let mut calls: Vec<_> = calls.collect();
        calls[0].extra_content = Some(json!({EXTRA: {"items": noted}}));
        message.tool_calls = Some(calls);
        message.reasoning_content = Some(reasoning.into()).filter(|text: &String| !text.is_empty());
        message
    }

    fn object() -> Value {
        json!({"type": "object", "properties": {"n": {"type": "integer"}},
               "required": ["n"], "additionalProperties": false})
    }

    #[test]
    fn the_request_is_exactly_this() {
        let tools = [
            ToolDefinition {
                name: "f".into(),
                description: "does f".into(),
                parameters: json!({"type": "object", "properties": {"a": {"type": "integer"}}}),
            },
            ToolDefinition {
                name: "g".into(),
                description: String::new(),
                parameters: json!(null),
            },
        ];
        let mut asks = Message::assistant("Let me see");
        asks.tool_calls = Some(vec![
            ToolCall::new("c1", "f", "{\"a\": 1}"),
            ToolCall::new("c2", "g", ""),
        ]);
        let messages = [
            Message::system("One"),
            Message::system(" "),
            Message::user("Hi"),
            asks,
            Message::tool("c1", "ok"),
            Message::tool("c2", ""),
            Message::system("Two"),
            Message::assistant(" "),
            Message::assistant("Done"),
            Message::user("Thanks"),
        ];
        let output = OutputSchema::new("answer", object());
        let request = LlmRequest::new(&messages, Some(&tools)).with_output(&output);
        let config = config("openai/gpt-6-luna", OFFICIAL)
            .max_tokens(100)
            .reasoning_effort("low");
        assert_eq!(Responses::path(&config, true), ["responses"]);
        let expected = json!({
            "model": "gpt-6-luna",
            "store": false,
            "input": [
                {"role": "developer", "content": "One\n\nTwo"},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Let me see"},
                {"type": "function_call", "call_id": "c1", "name": "f",
                 "arguments": "{\"a\": 1}"},
                {"type": "function_call", "call_id": "c2", "name": "g", "arguments": ""},
                {"type": "function_call_output", "call_id": "c1", "output": "ok"},
                {"type": "function_call_output", "call_id": "c2", "output": ""},
                {"role": "assistant", "content": "Done"},
                {"role": "user", "content": "Thanks"},
            ],
            "tools": [
                {"type": "function", "name": "f", "description": "does f", "strict": false,
                 "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}},
                {"type": "function", "name": "g", "description": "", "strict": false,
                 "parameters": {"type": "object", "properties": {}}},
            ],
            "max_output_tokens": 100,
            "reasoning": {"effort": "low"},
            "text": {"format": {"type": "json_schema", "name": "answer", "schema": object(),
                                "strict": true}},
            "stream": true,
        });
        assert_eq!(try_body(config, request, true).unwrap(), expected);
    }

    #[test]
    fn unset_options_are_left_out() {
        let messages = [Message::user("Hi")];
        let request = LlmRequest::new(&messages, Some(&[]));
        let body = body_of(config("gpt-6-luna", OFFICIAL), request);
        let expected = json!({"model": "gpt-6-luna", "store": false, "input": [user("Hi")]});
        assert_eq!(body, expected);
    }

    #[test]
    fn tools_do_not_turn_reasoning_off() {
        let messages = [Message::user("Hi")];
        let tools = [ToolDefinition {
            name: "f".into(),
            description: String::new(),
            parameters: json!({}),
        }];
        for effort in [None, Some("high")] {
            let mut config = config("gpt-6-luna", OFFICIAL);
            config.reasoning_effort = effort.map(str::to_string);
            let body = body_of(config, LlmRequest::new(&messages, Some(&tools)));
            assert_eq!(
                body.pointer("/reasoning/effort").and_then(Value::as_str),
                effort
            );
            assert_eq!(body["tools"].as_array().unwrap().len(), 1);
        }
    }

    #[test]
    fn temperature_and_effort_fit_the_model() {
        let messages = [Message::user("Hi")];
        // Model, temperature and effort that were set; those that are sent.
        for (model, set, sent) in [
            ("gpt-4o-mini", (None, None), (Some(0.75), None)),
            ("gpt-4o-mini", (Some(0.5), None), (Some(0.5), None)),
            ("gpt-5-chat-latest", (Some(0.5), None), (Some(0.5), None)),
            ("gpt-6-luna", (None, None), (None, None)),
            ("gpt-6-luna", (Some(0.5), None), (Some(0.5), Some("none"))),
            (
                "gpt-6-luna",
                (Some(0.5), Some("none")),
                (Some(0.5), Some("none")),
            ),
            ("gpt-6-luna", (None, Some("none")), (None, Some("none"))),
            ("gpt-6-luna", (Some(0.5), Some("low")), (None, Some("low"))),
            ("gpt-5.4", (Some(0.5), None), (None, None)),
            ("gpt-5.4", (None, Some("none")), (None, Some("none"))),
            (
                "gpt-5.4",
                (Some(0.5), Some("none")),
                (Some(0.5), Some("none")),
            ),
            ("ft:o4-mini:org::id", (Some(0.5), None), (None, None)),
            ("o3", (Some(0.5), Some("none")), (None, Some("none"))),
            (
                "gpt-5-mini",
                (Some(0.5), Some("none")),
                (None, Some("none")),
            ),
        ] {
            let mut config = config(model, OFFICIAL);
            if let Some(temperature) = set.0 {
                config = config.temperature(temperature);
            }
            config.reasoning_effort = set.1.map(str::to_string);
            let default = f64::from(config.temperature);
            let body = body_of(config, LlmRequest::new(&messages, None));
            let expected = sent.0.map(|t| if set.0.is_none() { default } else { t });
            assert_eq!(
                body.get("temperature").and_then(Value::as_f64),
                expected,
                "{model}"
            );
            let effort = body
                .get("reasoning")
                .map(|reasoning| reasoning["effort"].clone());
            assert_eq!(effort, sent.1.map(Value::from), "{model}");
        }
    }

    #[test]
    fn instructions_alone_are_the_input() {
        let messages = [Message::system("Say hi"), Message::system("Now")];
        let request = LlmRequest::new(&messages, None);
        let body = body_of(config("gpt-6-luna", OFFICIAL), request);
        let system = |text: &str| json!({"role": "system", "content": text});
        assert_eq!(body["input"], json!([system("Say hi"), system("Now")]));
        assert_eq!(body.get("instructions"), None);
    }

    #[test]
    fn a_noted_reply_comes_back_as_it_was() {
        let items = json!([
            reasoning("rs_1", "a"),
            {"type": "message", "phase": "commentary", "text": "I look"},
            reasoning("rs_2", ""),
            {"type": "message", "length": 3, "phase": "final_answer"},
            {"type": "function_call"},
            {"type": "message", "length": 3},
            {"type": "function_call"},
        ]);
        let message = asks("Héllo", "a\n\nI look", &["c1", "c2"], items.clone());
        let results = [Message::tool("c1", "x"), Message::tool("c2", "y")];
        let sent = |message: &Message| {
            let messages = [&[Message::user("Hi"), message.clone()], &results[..]].concat();
            input(&messages)
        };
        let expected = json!([
            user("Hi"),
            items[0],
            said_in("commentary", "I look"),
            items[2],
            said_in("final_answer", "Hé"),
            call("c1", "f"),
            said("llo"),
            call("c2", "f"),
            result("c1", "x"),
            result("c2", "y"),
        ]);
        // It survives being stored.
        let stored = serde_json::to_value(&message).unwrap();
        let stored: Message = serde_json::from_value(stored).unwrap();
        assert_eq!(sent(&stored), expected);
        // Nobody kept the reasoning, which says nothing about the rest.
        let mut unknown = message.clone();
        unknown.reasoning_content = None;
        assert_eq!(sent(&unknown), expected);
        // How the parts were joined does not matter.
        let mut joined = message.clone();
        joined.reasoning_content = Some("a\nI look\n".into());
        assert_eq!(sent(&joined), expected);

        // A hook changed the text: only the reasoning from before it still holds.
        let mut changed = message.clone();
        changed.content = "Hello".into();
        let without_order = |text: &str| {
            json!([
                user("Hi"),
                items[0],
                said(text),
                call("c1", "f"),
                call("c2", "f"),
                result("c1", "x"),
                result("c2", "y")
            ])
        };
        assert_eq!(sent(&changed), without_order("Hello"));
        // The same if there is another call.
        let mut more = message.clone();
        let calls = more.tool_calls.as_mut().unwrap();
        calls.push(ToolCall::new("c3", "f", "{}"));
        let mut expected = without_order("Héllo");
        expected.as_array_mut().unwrap().insert(5, call("c3", "f"));
        assert_eq!(sent(&more), expected);

        // A hook took something out of the reasoning.
        let mut redacted = message;
        redacted.reasoning_content = Some("[redacted]".into());
        let mut expected = without_order("Héllo");
        expected.as_array_mut().unwrap().remove(1);
        assert_eq!(sent(&redacted), expected);
    }

    #[test]
    fn a_reply_without_text_has_no_message() {
        let items = json!([reasoning("rs_1", ""), {"type": "function_call"}]);
        let message = asks("", "", &["c1"], items.clone());
        assert_eq!(input(&[message]), json!([items[0], call("c1", "f")]));
    }

    #[test]
    fn what_was_noted_only_for_its_text_is_not_sent() {
        let mut asks = ToolCall::new("c", "f", "{}");
        asks.extra_content = Some(json!({EXTRA: {"items": [
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "hm"}]},
            {"type": "message", "phase": "commentary", "text": " "},
            reasoning("rs_2", ""),
            {"type": "function_call"},
        ]}}));
        let mut message = Message::assistant("");
        message.reasoning_content = Some("hm\n\n ".into());
        message.tool_calls = Some(vec![asks]);
        let sent = input(&[Message::user("Hi"), message]);
        let expected = json!([user("Hi"), reasoning("rs_2", ""), call("c", "f")]);
        assert_eq!(sent, expected);
    }

    #[test]
    fn reasoning_that_is_not_sent_does_not_hide_the_next() {
        let items = json!([
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "hm"}]},
            reasoning("rs_2", ""), {"type": "message", "length": 1}, {"type": "function_call"}]);
        let message = asks("changed", "hm", &["c"], items);
        let sent = input(&[Message::user("Hi"), message]);
        assert_eq!(
            sent,
            json!([
                user("Hi"),
                reasoning("rs_2", ""),
                said("changed"),
                call("c", "f")
            ])
        );
    }

    #[test]
    fn long_ids_of_other_providers_are_shortened_alike_and_stay_different() {
        let ids = [64, 65, 66].map(|length| "é".repeat(length));
        let mut messages = vec![Message::user("Hi"), Message::assistant("")];
        let calls = ids.each_ref().map(|id| ToolCall::new(id, "f", "{}"));
        messages[1].tool_calls = Some(calls.to_vec());
        messages.extend(ids.iter().map(|id| Message::tool(id, "1")));
        let sent = input(&messages);
        let sent: Vec<_> = (1..7)
            .map(|at| sent[at]["call_id"].as_str().unwrap())
            .collect();
        assert_eq!(sent[..3], sent[3..]);
        assert_eq!(sent[0], ids[0]);
        assert_ne!(sent[1], sent[2]);
        assert!(sent.iter().all(|id| id.chars().count() == 64), "{sent:?}");
    }

    #[test]
    fn foreign_or_damaged_state_sends_nothing_unexpected() {
        let ours = |items: Value| json!({EXTRA: {"items": items}});
        let without_content = json!({"type": "reasoning", "id": "rs_1", "summary": []});
        for extra in [
            ours(json!("x")),
            ours(json!([{"type": "message", "length": 1}, {"type": "function_call"}])),
            ours(json!([{"type": "message", "length": -1}, {"type": "function_call"}])),
            ours(json!([{"type": "web_search_call"}, reasoning("rs_1", "")])),
            ours(json!([without_content, {"type": "message", "length": 2},
                        {"type": "function_call"}])),
            ours(json!([{"type": "function_call"}, {"no": "type"}, 5])),
            json!({EXTRA: 5}),
            json!("x"),
            json!({"google": {"thought_signature": "s"}}),
            json!({"praisonai_anthropic": {"content": [
                {"type": "thinking", "thinking": "a", "signature": "s"}]}}),
        ] {
            let mut message = Message::assistant("é");
            let mut asks = ToolCall::new("c", "f", "{}");
            asks.extra_content = Some(extra.clone());
            message.tool_calls = Some(vec![asks]);
            let sent = input(&[Message::user("Hi"), message]);
            assert_eq!(
                sent,
                json!([user("Hi"), said("é"), call("c", "f")]),
                "{extra}"
            );
        }
    }

    #[test]
    fn a_schema_is_strict_where_that_is_allowed_and_else_in_words() {
        let messages = [Message::system("Be brief"), Message::user("Hi")];
        let mut limited = object();
        limited["properties"]["n"]["minimum"] = json!(1);
        for (url, schema, strict) in [
            (OFFICIAL, limited.clone(), true),
            ("https://example.org/v1", limited, false),
        ] {
            let output = OutputSchema::new("count", schema.clone());
            let request = LlmRequest::new(&messages, None).with_output(&output);
            let body = body_of(config("m", url), request);
            let expected = json!({"type": "json_schema", "name": "count", "schema": schema,
                                  "strict": strict});
            assert_eq!(body["text"], json!({"format": expected}));
        }

        let list = OutputSchema::new("list", json!({"type": "array"}));
        let elsewhere = "https://example.org/v1";
        let brief = json!({"role": "developer", "content": "Be brief"});
        for (url, messages, input, start) in [
            (OFFICIAL, &messages[..], json!([brief, user("Hi")]), "Your"),
            (OFFICIAL, &messages[1..], json!([user("Hi")]), "Your"),
            (
                elsewhere,
                &messages[..],
                json!([user("Hi")]),
                "Be brief\n\nYour",
            ),
        ] {
            let request = LlmRequest::new(messages, None).with_output(&list);
            let body = body_of(config("m", url), request);
            assert_eq!(body.get("text"), None);
            assert_eq!(body["input"], input);
            let text = body["instructions"].as_str().unwrap();
            assert!(text.starts_with(start) && text.contains(r#"{"type":"array"}"#));
        }
    }

    #[test]
    fn requests_that_cannot_work_fail_early() {
        let refusal_of = |config: LlmConfig, request: LlmRequest<'_>| {
            let failure = try_body(config, request, false).unwrap_err();
            (failure.kind, failure.message)
        };
        let hi = [Message::user("Hi")];
        let request = LlmRequest::new(&hi, None);
        let luna = |base_url: &str| config("gpt-6-luna", base_url);

        let (kind, message) = refusal_of(luna(OFFICIAL).api_key(" "), request);
        assert_eq!(kind, Authentication);
        assert!(message.contains("OPENAI_API_KEY not set"), "{message}");

        let claude = "anthropic/claude-opus-5-6";
        let (kind, message) = refusal_of(config(claude, OFFICIAL), request);
        assert_eq!(kind, InvalidRequest);
        assert!(message.contains("base_url"), "{message}");

        let (kind, message) = refusal_of(luna(OFFICIAL), LlmRequest::new(&[], None));
        assert_eq!(kind, InvalidRequest);
        assert!(message.contains("no message"), "{message}");

        let bad = OutputSchema::new("a b", object());
        let (kind, _) = refusal_of(luna(OFFICIAL), request.with_output(&bad));
        assert_eq!(kind, InvalidRequest);
    }

    #[test]
    fn another_server_needs_no_key_and_gets_the_model_unchanged() {
        let messages = [Message::user("Hi")];
        let request = LlmRequest::new(&messages, None);
        for model in ["openai/gpt-6-luna", "anthropic/claude-opus-5-6"] {
            let config = config(model, "http://gateway.local/v1").api_key("");
            assert_eq!(body_of(config, request)["model"], model);
        }
    }

    fn refuses(status: &str, message: &str) -> Reply {
        let body = json!({"error": {"type": "invalid_request_error", "message": message}});
        Reply::new(status, "", &body.to_string())
    }

    /// Ends the exchange: reading an answer is not tested here.
    fn stops() -> Reply {
        refuses("401 Unauthorized", "enough")
    }

    /// The requests of `calls` equal calls, to a server that refuses the first
    /// ones with these messages.
    async fn sent_after(
        refusals: &[(&str, &str)],
        calls: usize,
        config_of: impl Fn(LlmConfig) -> LlmConfig,
        request: LlmRequest<'_>,
    ) -> Vec<Value> {
        let refusals = refusals
            .iter()
            .map(|(status, message)| refuses(status, message));
        let replies = refusals.chain((0..calls).map(|_| stops()));
        let server = TestServer::start(replies).await;
        let config = config_of(config("test-model", &server.base_url).max_retries(0));
        let provider = OpenAiResponsesProvider::new(config);
        for _ in 0..calls {
            let error = provider.respond(request).await.unwrap_err();
            assert_eq!(error.llm_failure().unwrap().kind, Authentication);
        }
        let requests = server.requests();
        for request in requests.iter() {
            assert!(request.head.starts_with("post /v1/responses "));
            assert!(request.head.contains("authorization: bearer sk-secret\r\n"));
        }
        requests
            .iter()
            .map(|request| request.body.clone())
            .collect()
    }

    const BAD_REQUEST: &str = "400 Bad Request";

    #[tokio::test]
    async fn a_refused_default_temperature_is_left_out_from_then_on() {
        let messages = [Message::user("Hi")];
        let request = LlmRequest::new(&messages, None);
        let refusal = [(
            BAD_REQUEST,
            "Unsupported parameter: 'temperature' is not supported with this model.",
        )];
        let sent = sent_after(&refusal, 2, |config| config, request).await;
        let has = |body: &Value| body.get("temperature").is_some();
        assert_eq!(
            sent.iter().map(has).collect::<Vec<_>>(),
            [true, false, false]
        );

        // One that the caller chose is not dropped silently.
        let server = TestServer::start([refuses(refusal[0].0, refusal[0].1)]).await;
        let config = config("m", &server.base_url).temperature(0.5);
        let error = OpenAiResponsesProvider::new(config).respond(request).await;
        let error = error.unwrap_err();
        assert_eq!(error.llm_failure().unwrap().kind, InvalidRequest);
        assert_eq!(server.requests().len(), 1);
    }

    #[tokio::test]
    async fn an_organization_that_may_not_stream_gets_the_whole_reply() {
        let refusal = "Your organization must be verified to stream this model.";
        let good = Reply::json(json!({"status": "completed", "output": [{
            "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": "ok"}],
        }]}));
        let server = TestServer::start([refuses(BAD_REQUEST, refusal), good]).await;
        let config = config("test-model", &server.base_url).max_retries(0);
        let provider = OpenAiResponsesProvider::new(config);
        let events = provider.chat_events(&[Message::user("Hi")], None).await;
        let events: Vec<_> = events.unwrap().collect().await;
        let Some(Ok(LlmEvent::Completed(reply))) = events.last() else {
            panic!("{events:?}");
        };
        assert_eq!(reply.content, "ok");
        let streams = server
            .requests()
            .iter()
            .map(|r| r.body["stream"] == true)
            .collect::<Vec<_>>();
        assert_eq!(streams, [true, false]);
    }

    #[tokio::test]
    async fn a_refused_schema_is_asked_for_in_words() {
        let messages = [Message::system("Be brief"), Message::user("Hi")];
        let output = OutputSchema::new("count", object());
        let request = LlmRequest::new(&messages, None).with_output(&output);
        for (refusal, later) in [
            // Remembered: the model takes no schemas.
            (
                "Invalid parameter: 'text.format' of type 'json_schema' is not supported with \
                 model version `gpt-5-chat-latest`.",
                false,
            ),
            // Not remembered: another schema may do.
            (
                "Invalid schema for response_format 'count': In context=('properties', \
                 'temperature'), 'oneOf' is not permitted.",
                true,
            ),
        ] {
            let sent = sent_after(&[(BAD_REQUEST, refusal)], 2, |config| config, request).await;
            let has = |body: &Value| body.get("text").is_some();
            let expected = [true, false, later];
            assert_eq!(
                sent.iter().map(has).collect::<Vec<_>>(),
                expected,
                "{refusal}"
            );
            let text = sent[1]["instructions"].as_str().unwrap();
            assert!(text.starts_with("Be brief\n\n"), "{text}");
            assert!(text.contains(&object().to_string()), "{text}");
            assert!(sent.iter().all(|body| body.get("temperature").is_some()));
        }
    }

    #[tokio::test]
    async fn refused_reasoning_is_left_out_of_that_request_only() {
        let noted = |id: &str| json!([reasoning(id, ""), {"type": "function_call"}]);
        let messages = [
            Message::user("one"),
            asks("", "", &["a"], noted("rs_old")),
            Message::tool("a", "r"),
            Message::user("two"),
            asks("", "", &["b"], noted("rs_new")),
            Message::tool("b", "r"),
        ];
        let request = LlmRequest::new(&messages, None);
        let kept = |body: &Value| {
            let items = body["input"].as_array().unwrap();
            assert_eq!(
                items
                    .iter()
                    .filter(|i| i["type"] == "function_call")
                    .count(),
                2
            );
            let ids = items.iter().filter_map(|item| item["id"].as_str());
            ids.map(str::to_string).collect::<Vec<_>>()
        };
        for (status, refusal) in [
            (
                BAD_REQUEST,
                "The encrypted content gAAA...= could not be verified. Reason: Encrypted \
                 content organization_id did not match the target organization.",
            ),
            (
                "404 Not Found",
                "Item with id 'rs_old' not found. Items are not persisted when `store` is set \
                 to false.",
            ),
            (
                BAD_REQUEST,
                "Item 'rs_old' of type 'reasoning' was provided without its required \
                 following item.",
            ),
            (
                BAD_REQUEST,
                "Reasoning input items can only be provided to a reasoning or computer use \
                 model. Remove reasoning items from your input and try again.",
            ),
            (BAD_REQUEST, "Unknown parameter: 'input[1].format'."),
            (BAD_REQUEST, "Invalid 'input[1].content': array too long."),
        ] {
            let once = sent_after(&[(status, refusal)], 2, |config| config, request).await;
            let ids: Vec<_> = once.iter().map(kept).collect();
            let all = vec!["rs_old".to_string(), "rs_new".into()];
            assert_eq!(ids, [all.clone(), vec!["rs_new".into()], all.clone()]);

            let refusals = [(status, refusal); 2];
            let twice = sent_after(&refusals, 1, |config| config, request).await;
            let ids: Vec<_> = twice.iter().map(kept).collect();
            assert_eq!(ids, [all, vec!["rs_new".into()], vec![]]);
        }
    }

    /// What OpenAI says to each request of a call that goes to `url`: it refuses
    /// reasoning of earlier replies, and takes the rest.
    async fn sent_to(url: &str, model: &str, request: LlmRequest<'_>) -> Vec<Value> {
        let provider = OpenAiResponsesProvider::new(config(model, url));
        let call = provider.0.prepare(request, false).unwrap();
        let sent = std::sync::Mutex::new(Vec::new());
        let send = |body: Vec<u8>| {
            let body: Value = serde_json::from_slice(&body).unwrap();
            let has_reasoning = kinds(&body).contains(&"reasoning");
            sent.lock().unwrap().push(body);
            std::future::ready(if has_reasoning {
                Err(LlmFailure::new(
                    InvalidRequest,
                    "Reasoning input items can only be provided to a reasoning or computer use \
                     model. Remove reasoning items from your input and try again.",
                ))
            } else {
                Ok(())
            })
        };
        let deadline = Deadline::after(Duration::from_secs(5));
        let answer = provider.0.negotiate(|| call.body(), deadline, send).await;
        answer.unwrap();
        sent.into_inner().unwrap()
    }

    fn kinds(body: &Value) -> Vec<&str> {
        let items = body["input"].as_array().unwrap().iter();
        items.filter_map(|item| item["type"].as_str()).collect()
    }

    /// A conversation that goes on with another model.
    #[tokio::test]
    async fn a_model_known_not_to_reason_gets_no_reasoning_and_is_asked_once() {
        let noted = json!([
            reasoning("rs_1", ""),
            {"type": "message", "phase": "commentary", "text": "I look"},
            {"type": "function_call"},
        ]);
        let messages = [
            Message::user("Hi"),
            asks("", "I look", &["c"], noted),
            Message::tool("c", "r"),
        ];
        let request = LlmRequest::new(&messages, None);
        const GATEWAY: &str = "https://gateway.test/v1";
        for (url, model, requests) in [
            (OFFICIAL, "gpt-4.1", 1),
            (OFFICIAL, "openai/GPT-4o-mini", 1),
            ("https://eu.api.openai.com/v1", "gpt-4-turbo", 1),
            (OFFICIAL, "chatgpt-4o-latest", 1),
            (OFFICIAL, "gpt-5-chat-latest", 1),
            (OFFICIAL, "ft:gpt-4o-mini-2024-07-18:acme::1", 1),
            // They may reason, for all that is known here.
            (OFFICIAL, "gpt-6-luna", 2),
            (OFFICIAL, "gpt-daybreak-blue-latest", 2),
            (OFFICIAL, "gpt-4x", 2),
            // Any model can have any name there.
            (GATEWAY, "gpt-4.1", 2),
        ] {
            let sent = sent_to(url, model, request).await;
            assert_eq!(sent.len(), requests, "{url} {model}");
            // All else is there, and is what the repair would have sent.
            let last = sent.last().unwrap();
            assert_eq!(kinds(last), ["function_call", "function_call_output"]);
            assert_eq!(last["input"][1], said_in("commentary", "I look"));
        }
    }

    /// Like a temperature, an effort that the caller chose is not dropped silently.
    #[tokio::test]
    async fn a_refused_effort_is_reported_and_not_sent_again() {
        let messages = [Message::user("Hi")];
        let request = LlmRequest::new(&messages, None);
        let effort = json!({"effort": "low"});
        let official = config("gpt-4.1", OFFICIAL).reasoning_effort("low");
        assert_eq!(body_of(official, request)["reasoning"], effort);

        let server = TestServer::start([refuses(
            BAD_REQUEST,
            "Unsupported parameter: 'reasoning.effort' is not supported with this model.",
        )])
        .await;
        let config = config("gpt-4.1", &server.base_url).reasoning_effort("low");
        let error = OpenAiResponsesProvider::new(config).respond(request).await;
        assert_eq!(
            error.unwrap_err().llm_failure().unwrap().kind,
            InvalidRequest
        );
        let sent = server.requests();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].body["reasoning"], effort);
    }

    #[tokio::test]
    async fn a_model_that_does_not_exist_is_not_asked_again() {
        let server = TestServer::start([refuses(
            "404 Not Found",
            "The model `temperature` does not exist",
        )])
        .await;
        let provider = OpenAiResponsesProvider::new(config("temperature", &server.base_url));
        let error = provider.chat(&[Message::user("Hi")], None).await;
        assert_eq!(error.unwrap_err().llm_failure().unwrap().kind, NotFound);
        assert_eq!(server.requests().len(), 1);
    }
}
