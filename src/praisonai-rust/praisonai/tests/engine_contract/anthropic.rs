//! The tool loop over Anthropic's Messages API, where thinking has to go back
//! as it came.

use std::collections::HashMap;

use praisonai::hooks::{HookEvent, HookRegistry, HookResult};
use praisonai::{AnthropicProvider, OutputSchema};

use super::support::Reply;
use super::*;

fn claude(server: &Server) -> AgentBuilder {
    let mut config = llm(server);
    config.model = "anthropic/claude-opus-5-6".into();
    Agent::new()
        .instructions(INSTRUCTIONS)
        .llm_provider(Arc::new(AnthropicProvider::new(config)))
}

/// These blocks as the API sends them, whole or streamed.
fn reply(mode: Mode, content: Value, stop_reason: &str) -> Reply {
    if mode == Mode::Execute {
        let body = json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "content": content, "stop_reason": stop_reason, "stop_sequence": null,
            "usage": {"input_tokens": 4, "cache_read_input_tokens": 10, "output_tokens": 3},
        });
        return Reply::raw("200 OK", "application/json", [body.to_string()]);
    }
    let mut events = vec![
        json!({"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "content": [],
            "stop_reason": null,
            "usage": {"input_tokens": 4, "cache_read_input_tokens": 10, "output_tokens": 1}}}),
        json!({"type": "ping"}),
    ];
    for (index, block) in content.as_array().unwrap().iter().enumerate() {
        let mut start = block.clone();
        let mut deltas = Vec::new();
        let mut take = |field: &str, empty: Value, delta: &str, key: &str| {
            let whole = std::mem::replace(&mut start[field], empty);
            let whole = whole.as_str().map_or(whole.to_string(), str::to_string);
            let half = whole.len() / 2;
            for part in [&whole[..half], &whole[half..]] {
                deltas.push(json!({"type": delta, key: part}));
            }
        };
        match block["type"].as_str().unwrap() {
            "text" => take("text", json!(""), "text_delta", "text"),
            "tool_use" => take("input", json!({}), "input_json_delta", "partial_json"),
            "thinking" => {
                take("thinking", json!(""), "thinking_delta", "thinking");
                start["signature"] = json!("");
                let signature = &block["signature"];
                deltas.push(json!({"type": "signature_delta", "signature": signature}));
            }
            _ => {}
        }
        events.push(json!({"type": "content_block_start", "index": index, "content_block": start}));
        for delta in deltas {
            events.push(json!({"type": "content_block_delta", "index": index, "delta": delta}));
        }
        events.push(json!({"type": "content_block_stop", "index": index}));
    }
    events.push(json!({"type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": null},
        "usage": {"output_tokens": 3}}));
    events.push(json!({"type": "message_stop"}));
    let events = events.iter();
    let events = events.map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap()));
    Reply::raw("200 OK", "text/event-stream", events)
}

fn text(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

fn result(id: &str) -> Value {
    json!({"type": "tool_result", "tool_use_id": id, "content": "\"found it\""})
}

#[tokio::test]
async fn thinking_goes_back_unchanged_through_the_tool_loop() {
    for mode in MODES {
        let first = json!([
            {"type": "thinking", "thinking": "Look it up.", "signature": "sig-1"},
            {"type": "redacted_thinking", "data": "opaque"},
            text("One moment."),
            {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"query": "x"}},
            {"type": "tool_use", "id": "toolu_2", "name": "lookup", "input": {}},
        ]);
        let second = json!([
            {"type": "thinking", "thinking": "", "signature": "sig-2"},
            {"type": "tool_use", "id": "toolu_3", "name": "lookup", "input": {"query": "y"}},
        ]);
        let server = Server::script([
            reply(mode, first.clone(), "tool_use"),
            reply(mode, second.clone(), "tool_use"),
            reply(mode, json!([text("hello")]), "end_turn"),
            reply(mode, json!([text("again")]), "end_turn"),
        ]);
        let lookup = lookup();
        let agent = claude(&server).tool(Arc::clone(&lookup)).build().unwrap();
        let output = turn(&agent, mode, "go").await.unwrap();
        assert_eq!(output.content, "hello");
        assert_eq!(output.finish_reason.as_deref(), Some("stop"));
        assert_eq!(lookup.calls().len(), 3);
        let usage = output.usage.unwrap();
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (42, 9));

        // The next run has all of it in its history.
        assert_eq!(turn(&agent, mode, "more").await.unwrap().content, "again");

        let mut messages = vec![
            json!({"role": "user", "content": [text("go")]}),
            json!({"role": "assistant", "content": first}),
            json!({"role": "user", "content": [result("toolu_1"), result("toolu_2")]}),
            json!({"role": "assistant", "content": second}),
            json!({"role": "user", "content": [result("toolu_3")]}),
            json!({"role": "assistant", "content": [text("hello")]}),
            json!({"role": "user", "content": [text("more")]}),
        ];
        let requests = server.requests();
        assert_eq!(requests.len(), 4);
        for (request, count) in requests.iter().zip([1, 3, 5, 7]).rev() {
            messages.truncate(count);
            let mut expected = json!({
                "model": "claude-opus-5-6",
                "max_tokens": if mode == Mode::Stream { 64_000 } else { 21_333 },
                "system": INSTRUCTIONS,
                "messages": messages,
                "tools": [{
                    "name": "lookup",
                    "description": "Look something up",
                    "input_schema":
                        {"type": "object", "properties": {"query": {"type": "string"}}},
                }],
            });
            if mode == Mode::Stream {
                expected["stream"] = json!(true);
            }
            assert_eq!(request.body, expected, "{mode:?}");
        }
    }
}

#[tokio::test]
async fn a_cut_call_does_not_run() {
    for mode in MODES {
        for reason in ["max_tokens", "model_context_window_exceeded", "end_turn"] {
            let asks = json!([
                {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"query": "x"}},
            ]);
            let server = Server::script([reply(mode, asks, reason)]);
            let lookup = lookup();
            let agent = claude(&server).tool(Arc::clone(&lookup)).build().unwrap();
            let _ = turn(&agent, mode, "go").await;
            assert_eq!(lookup.calls().len(), 0, "{mode:?} {reason}");
        }
    }
}

#[tokio::test]
async fn a_refusal_ends_the_run_with_its_kind() {
    for mode in MODES {
        let server = Server::script([reply(mode, json!([text("Well")]), "refusal")]);
        let agent = claude(&server).build().unwrap();
        assert_eq!(kind(turn(&agent, mode, "go").await), LlmErrorKind::Refusal);
    }
}

/// Claude does not hold to `minimum`, so the agent asks in words and checks.
#[tokio::test]
async fn a_schema_that_claude_cannot_hold_to_is_asked_for_in_words() {
    let counted = |least: Value| {
        let mut count = json!({"type": "integer"});
        if !least.is_null() {
            count["minimum"] = least;
        }
        let properties = json!({"count": count});
        let schema = json!({"type": "object", "properties": properties,
            "required": ["count"], "additionalProperties": false});
        OutputSchema::new("counted", schema)
    };
    for mode in MODES {
        // The agent does not stream a checked answer, whatever the mode.
        let answer = |json: &str| reply(Mode::Execute, json!([text(json)]), "end_turn");
        let server = Server::script([
            answer("{\"count\":-1}"),
            answer("{\"count\":1}"),
            answer("{\"count\":-1}"),
        ]);
        let agent = claude(&server).output_schema(counted(json!(0)));
        let run = turn(&agent.build().unwrap(), mode, "go").await.unwrap();
        assert_eq!((run.content.as_str(), run.iterations), ("{\"count\":1}", 2));
        let agent = claude(&server).output_schema(counted(Value::Null));
        turn(&agent.build().unwrap(), mode, "go").await.unwrap();

        let requests = server.requests();
        let system = |index: usize| requests[index].body["system"].as_str().unwrap();
        assert!(requests[0].body.get("output_config").is_none());
        assert!(system(0).contains("\"minimum\":0"));
        assert!(requests[1].body["messages"].to_string().contains("count"));
        assert_eq!(
            requests[2].body["output_config"]["format"]["type"],
            "json_schema"
        );
        assert_eq!(system(2), INSTRUCTIONS);
    }
}

/// What a hook takes out of the reasoning is not in the copy for the API either:
/// not in the history, and not in what later hooks see.
#[tokio::test]
async fn reasoning_that_a_hook_changed_leaves_no_original_behind() {
    for mode in MODES {
        // With such a hook the agent does not stream, whatever the mode.
        let asks = json!([
            {"type": "thinking", "thinking": "The code is 1234.", "signature": "sig"},
            {"type": "tool_use", "id": "t1", "name": "lookup", "input": {}},
        ]);
        let server = Server::script([
            reply(Mode::Execute, asks, "tool_use"),
            reply(Mode::Execute, json!([text("done")]), "end_turn"),
        ]);
        let mut hooks = HookRegistry::new();
        hooks.add_hook(HookEvent::AfterLlm, |input| {
            let text = input.message.as_deref().unwrap_or_default();
            let text = text.replace("1234", "[hidden]");
            HookResult::allow()
                .with_modified_input(HashMap::from([("message".into(), json!(text))]))
        });
        let seen = Arc::new(Mutex::new(String::new()));
        let log = Arc::clone(&seen);
        hooks.add_hook(HookEvent::BeforeLlm, move |input| {
            *log.lock().unwrap() += &serde_json::to_string(input).unwrap();
            HookResult::allow()
        });
        let agent = claude(&server).tool(lookup()).hooks(Arc::new(hooks));
        let agent = agent.build().unwrap();
        assert_eq!(turn(&agent, mode, "go").await.unwrap().content, "done");

        let history = serde_json::to_string(&agent.history().await.unwrap()).unwrap();
        let sent = server.requests()[1].body.to_string();
        for text in [history, sent, seen.lock().unwrap().clone()] {
            assert!(
                text.contains("lookup") && !text.contains("1234"),
                "{mode:?}: {text}"
            );
        }
    }
}

/// Thinking from after a rejected answer holds only together with that answer,
/// which is not stored.
#[tokio::test]
async fn thinking_from_after_a_rejected_answer_is_not_stored() {
    let schema = || {
        let schema = json!({"type": "object", "properties": {"n": {"type": "integer"}},
            "required": ["n"], "additionalProperties": false});
        OutputSchema::new("count", schema)
    };
    for mode in MODES {
        // The agent does not stream a checked answer, whatever the mode.
        let asks = |signature: &str, id: &str| {
            let content = json!([
                {"type": "thinking", "thinking": "", "signature": signature},
                {"type": "tool_use", "id": id, "name": "lookup", "input": {}},
            ]);
            reply(Mode::Execute, content, "tool_use")
        };
        let answer = |json: &str| reply(Mode::Execute, json!([text(json)]), "end_turn");
        let server = Server::script([
            asks("before", "t1"),
            answer("nope"),
            asks("after", "t2"),
            answer("{\"n\":1}"),
            answer("{\"n\":2}"),
        ]);
        let agent = claude(&server).tool(lookup()).output_schema(schema());
        let agent = agent.build().unwrap();
        turn(&agent, mode, "go").await.unwrap();
        turn(&agent, mode, "more").await.unwrap();

        let requests = server.requests();
        let has = |index: usize, what: &str| requests[index].body.to_string().contains(what);
        // Within the run nothing is missing yet, so all of it goes back.
        assert!(has(3, "nope") && has(3, "before") && has(3, "after"));
        assert!(has(4, "before") && has(4, "t2"));
        assert!(!has(4, "nope") && !has(4, "after"));
    }
}

#[tokio::test]
async fn a_blank_prompt_is_not_sent_as_the_start_of_an_answer() {
    for mode in MODES {
        let server = Server::script([reply(mode, json!([text("one")]), "end_turn")]);
        let agent = claude(&server).build().unwrap();
        turn(&agent, mode, "go").await.unwrap();
        let failed = kind(turn(&agent, mode, " ").await);
        assert_eq!(failed, LlmErrorKind::InvalidRequest);
        assert_eq!(server.requests().len(), 1);
    }
}
