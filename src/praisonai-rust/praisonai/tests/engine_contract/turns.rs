//! What is sent and stored when all goes well.

use praisonai::{MemoryConfig, Role};
use tokio::sync::{oneshot, watch};

use super::support::{Reply, USAGE_IN, USAGE_OUT};
use super::*;

const X: &str = r#"{"query":"x"}"#;

fn system() -> Value {
    json!({"role": "system", "content": INSTRUCTIONS})
}

fn user(text: &str) -> Value {
    json!({"role": "user", "content": text})
}

fn assistant(text: &str) -> Value {
    json!({"role": "assistant", "content": text})
}

fn call(id: &str, name: &str, arguments: &str) -> Value {
    json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}})
}

#[tokio::test]
async fn a_plain_answer_costs_one_request() {
    for mode in MODES {
        let server = Server::script([Reply::text("hello")]);
        let agent = agent(&server).build().unwrap();
        let output = turn(&agent, mode, "go").await.unwrap();

        assert_eq!(output.content, "hello");
        assert_eq!(output.finish_reason.as_deref(), Some("stop"));
        assert_eq!(output.iterations, 1);
        let usage = output.usage.expect("usage");
        assert_eq!(
            (usage.prompt_tokens, usage.completion_tokens),
            (USAGE_IN, USAGE_OUT)
        );

        let requests = server.requests();
        assert_eq!(requests.len(), 1);
        let request = &requests[0];
        assert!(request.head.starts_with("post /v1/chat/completions "));
        assert!(request
            .head
            .contains("authorization: bearer sk-local-fake\r\n"));
        assert_eq!(request.body["model"], "gpt-4o-mini");
        assert_eq!(request.messages(), [system(), user("go")]);
        assert_eq!(request.body.get("tools"), None);
        assert_eq!(request.streams(), mode == Mode::Stream);
    }
}

#[tokio::test]
async fn a_tool_round_trip_on_the_wire() {
    for mode in MODES {
        let server = Server::script([
            Reply::calls([("call_1", "lookup", X)]),
            Reply::text("hello"),
        ]);
        let lookup = lookup();
        let agent = agent(&server).tool(Arc::clone(&lookup)).build().unwrap();
        let output = turn(&agent, mode, "go").await.unwrap();

        assert_eq!(output.content, "hello");
        assert_eq!(output.iterations, 2);
        assert_eq!(lookup.calls(), [json!({"query": "x"})]);
        // Usage counts every call of the run.
        assert_eq!(
            output.usage.unwrap().total_tokens,
            2 * (USAGE_IN + USAGE_OUT)
        );

        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].body["tools"],
            json!([{"type": "function", "function": {
                "name": "lookup",
                "description": "Look something up",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            }}])
        );
        assert_eq!(
            requests[1].messages(),
            [
                system(),
                user("go"),
                json!({"role": "assistant", "content": "", "tool_calls": [call("call_1", "lookup", X)]}),
                json!({"role": "tool", "tool_call_id": "call_1", "content": "\"found it\""}),
            ]
        );
        assert_eq!(requests[1].body["tools"], requests[0].body["tools"]);
    }
}

/// DeepSeek refuses a conversation with tools that lacks the reasoning of any
/// earlier assistant message.
#[tokio::test]
async fn reasoning_is_sent_back_with_the_message_it_belongs_to() {
    for mode in MODES {
        let asked = json!({
            "role": "assistant", "content": "", "reasoning_content": "look first",
            "tool_calls": [call("call_1", "lookup", X)],
        });
        let answered =
            json!({"role": "assistant", "content": "hello", "reasoning_content": "found"});
        let server = Server::script([
            Reply::message(asked, "tool_calls"),
            Reply::message(answered, "stop"),
            Reply::text("bye"),
        ]);
        let agent = agent(&server).tool(lookup()).build().unwrap();
        turn(&agent, mode, "go").await.unwrap();
        turn(&agent, mode, "again").await.unwrap();

        let requests = server.requests();
        assert_eq!(requests[1].messages()[2]["reasoning_content"], "look first");
        let last = requests[2].messages();
        assert_eq!(last[2]["reasoning_content"], "look first");
        assert_eq!(last[4]["reasoning_content"], "found");
        assert!(last[1].get("reasoning_content").is_none());
    }
}

/// The tools finish in the opposite order, so the order of results is the order
/// of the calls and not of completion.
#[tokio::test]
async fn parallel_calls_keep_their_order() {
    for mode in MODES {
        let server = Server::script([
            Reply::calls([
                ("call_a", "step", r#"{"n":0}"#),
                ("call_b", "step", r#"{"n":1}"#),
                ("call_c", "step", r#"{"n":2}"#),
            ]),
            Reply::text("done"),
        ]);
        // Tool n waits until all later ones are done.
        let (done, _) = watch::channel(3);
        let step = tool("step", move |arguments| {
            let done = done.clone();
            async move {
                let n = arguments["n"].as_u64().unwrap();
                let mut turn = done.subscribe();
                turn.wait_for(|lowest| *lowest == n + 1).await.unwrap();
                done.send_replace(n);
                Ok(json!(n * 10))
            }
        });
        let agent = agent(&server).tool(step).build().unwrap();
        let output = support::soon("the run", turn(&agent, mode, "go"))
            .await
            .unwrap();
        assert_eq!(output.content, "done");

        let requests = server.requests();
        let results: Vec<_> = requests[1].messages()[3..]
            .iter()
            .map(|m| (m["tool_call_id"].clone(), m["content"].clone()))
            .collect();
        assert_eq!(
            results,
            [("call_a", "0"), ("call_b", "10"), ("call_c", "20")]
                .map(|(id, content)| (json!(id), json!(content)))
        );
    }
}

#[tokio::test]
async fn a_turn_runs_more_than_one_tool_round() {
    for mode in MODES {
        let server = Server::script([
            Reply::calls([("call_1", "lookup", X)]),
            Reply::calls([("call_2", "lookup", X)]),
            Reply::text("hello"),
        ]);
        let lookup = lookup();
        let agent = agent(&server).tool(Arc::clone(&lookup)).build().unwrap();
        assert_eq!(turn(&agent, mode, "go").await.unwrap().content, "hello");
        assert_eq!(lookup.calls().len(), 2);
        assert_eq!(server.request_count(), 3);
        assert_eq!(server.requests()[2].messages().len(), 6);
    }
}

#[tokio::test]
async fn later_turns_replay_the_whole_conversation() {
    for mode in MODES {
        let server = Server::script([
            Reply::calls([("call_1", "lookup", X)]),
            Reply::text("one"),
            Reply::text("two"),
            Reply::text("three"),
        ]);
        let agent = agent(&server).tool(lookup()).build().unwrap();
        for prompt in ["first", "second", "third"] {
            turn(&agent, mode, prompt).await.unwrap();
        }
        assert_eq!(
            server.requests()[3].messages(),
            [
                system(),
                user("first"),
                json!({"role": "assistant", "content": "", "tool_calls": [call("call_1", "lookup", X)]}),
                json!({"role": "tool", "tool_call_id": "call_1", "content": "\"found it\""}),
                assistant("one"),
                user("second"),
                assistant("two"),
                user("third"),
            ]
        );

        agent.clear_memory().await.unwrap();
        server.then([Reply::text("four")]);
        turn(&agent, mode, "fourth").await.unwrap();
        assert_eq!(server.requests()[4].messages(), [system(), user("fourth")]);
    }
}

/// xorshift64*: the same script on every run and every machine.
struct Random(u64);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % limit
    }
}

/// Random conversations with tools, bad calls, cut replies and failing turns.
/// The server checks the pairing of every request; here the history is compared
/// with the turns that succeeded.
#[tokio::test]
async fn long_conversations_are_trimmed_and_stay_valid() {
    for seed in 1..=8 {
        let mut random = Random(seed * 7919);
        let max_messages = 2 + random.below(20);
        let server = Server::script([]);
        let failing = tool("failing", |_| async { Err(praisonai::Error::tool("no")) });
        let agent = agent(&server)
            .tool(lookup())
            .tool(failing)
            .memory_config(MemoryConfig::new().max_messages(max_messages))
            .build()
            .unwrap();
        // Every turn that succeeded, as it should be replayed.
        let mut stored: Vec<Vec<Value>> = Vec::new();

        for number in 0..40 {
            let context = format!("seed {seed}, turn {number}, max_messages {max_messages}");
            let mode = MODES[random.below(2)];
            let rounds = random.below(4);
            for round in 0..rounds {
                let calls: Vec<(String, &str, &str)> = (0..1 + random.below(3))
                    .map(|i| {
                        let id = format!("call_{number}_{round}_{i}");
                        let (name, arguments) = [
                            ("lookup", X),
                            ("failing", "{}"),
                            ("missing", X),
                            ("lookup", "{\"q"),
                        ][random.below(4)];
                        (id, name, arguments)
                    })
                    .collect();
                let reply = Reply::calls(calls.iter().map(|(id, n, a)| (id.as_str(), *n, *a)));
                let was_cut = random.below(8) == 0;
                server.then([if was_cut {
                    reply.finish("length")
                } else {
                    reply
                }]);
            }
            let fails = random.below(6) == 0;
            let answer = format!("answer {number}");
            server.then([if fails {
                Reply::error("400 Bad Request", "no")
            } else {
                Reply::text(&answer)
            }]);

            let before = server.request_count();
            let prompt = format!("question {number}");
            let outcome = turn(&agent, mode, &prompt).await;
            assert_eq!(outcome.is_err(), fails, "{context}: {outcome:?}");

            let requests = server.requests();
            let requests = &requests[before..];
            assert_eq!(requests.len(), rounds + 1, "{context}");
            let first = requests[0].messages();
            assert_eq!(first[0], system(), "{context}");
            assert_eq!(first.last(), Some(&user(&prompt)), "{context}");
            let history = &first[1..first.len() - 1];

            // It is the end of the conversation, unchanged, except that a turn
            // larger than the limit loses the exchanges after its question.
            assert!(
                history.len() <= max_messages,
                "{context}: {}",
                history.len()
            );
            let kept: Vec<&[Value]> = history.chunk_by(|_, next| next["role"] != "user").collect();
            let recent = &stored[stored.len().saturating_sub(kept.len())..];
            assert_eq!(kept.len(), recent.len(), "{context}");
            for (i, (kept, full)) in kept.iter().zip(recent).enumerate() {
                let is_whole = *kept == full;
                let is_shortened = kept[0] == full[0] && full.ends_with(&kept[1..]);
                assert!(
                    is_whole || (i == 0 && is_shortened),
                    "{context}: {kept:#?} is not from {full:#?}"
                );
            }
            // Nothing is dropped without need.
            let one_more: usize = stored.iter().rev().take(kept.len() + 1).map(Vec::len).sum();
            assert!(
                kept.len() == stored.len() || one_more > max_messages,
                "{context}: only {} turns kept",
                kept.len()
            );
            // Follow-up requests only add to the first one.
            for pair in requests.windows(2) {
                assert!(
                    pair[1].messages().starts_with(pair[0].messages()),
                    "{context}"
                );
            }

            if !fails {
                let last = requests.last().unwrap().messages();
                let mut turn = last[first.len() - 1..].to_vec();
                turn.push(assistant(&answer));
                stored.push(turn);
            }
        }
    }
}

/// 2,000 turns: neither the history nor what is sent keeps growing.
#[tokio::test]
async fn an_agent_does_not_grow_with_its_age() {
    let server = Server::answering(|request| {
        let is_answered = request.last_message()["role"] == "tool";
        if request.last_user().ends_with('0') && !is_answered {
            return Reply::calls([("call_1", "lookup", X)]);
        }
        Reply::text("an answer of the same length")
    });
    let agent = agent(&server)
        .tool(lookup())
        .memory_config(MemoryConfig::new().max_messages(20))
        .build()
        .unwrap();
    for number in 0..2_000 {
        let output = agent.execute(&format!("question {number:04}")).await;
        assert!(output.is_ok(), "{output:?}");
        assert!(agent.history().await.unwrap().len() <= 20);
    }
    let requests = server.requests();
    assert_eq!(requests.len(), 2_200);
    let largest = |range: std::ops::Range<usize>| {
        let sizes = requests[range].iter().map(|r| r.body.to_string().len());
        sizes.max().unwrap()
    };
    assert_eq!(largest(100..1_100), largest(1_100..2_200));
    // Connections are reused. Not always one: another test may push this
    // runtime's client out of the cache.
    assert!(requests.last().unwrap().connection < 10);
}

/// Azure opens a stream with a content-filter chunk that has no choices.
#[tokio::test]
async fn a_stream_survives_a_chunk_without_choices() {
    let server = Server::script([Reply::events([
        json!({"choices": [], "prompt_filter_results": [{"prompt_index": 0}]}).to_string(),
        json!({"choices": [{"index": 0, "delta": {"content": "hello"}}]}).to_string(),
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}).to_string(),
        "[DONE]".to_string(),
    ])]);
    let agent = agent(&server).build().unwrap();
    let (text, end) = streamed(&agent, "go").await;
    assert_eq!(
        (text.as_str(), end.unwrap().content.as_str()),
        ("hello", "hello")
    );
    assert_eq!(server.request_count(), 1);
}

/// Servers that do not stream, or do not know `stream_options`, work too.
#[tokio::test]
async fn servers_that_cannot_stream_still_answer() {
    let whole = json!({"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}]});
    let unknown = Reply::error("400 Bad Request", "unknown field stream_options");
    let server = Server::script([
        Reply::raw("200 OK", "application/json", [whole.to_string()]),
        unknown,
        Reply::text("hello"),
        Reply::text("hello"),
    ]);
    let streaming = agent(&server).build().unwrap();
    for _ in 0..3 {
        let (text, end) = streamed(&streaming, "go").await;
        assert_eq!(
            (text.as_str(), end.unwrap().content.as_str()),
            ("hello", "hello")
        );
    }
    let options: Vec<_> = server
        .requests()
        .iter()
        .map(|r| r.body.get("stream_options").is_some())
        .collect();
    assert_eq!(
        options,
        [true, true, false, false],
        "rejected once, then left out"
    );

    // Switched off by the caller: the events are the same, the request is not.
    let server = Server::script([Reply::text("hello")]);
    let whole = agent(&server).stream(false).build().unwrap();
    assert_eq!(streamed(&whole, "go").await.0, "hello");
    assert!(!server.requests()[0].streams());
}

/// Compatible servers send no call IDs, or the same one twice, and end with
/// `stop`. Each call still gets exactly one answer (the server checks it).
#[tokio::test]
async fn calls_without_usable_ids_are_answered() {
    for mode in MODES {
        let server = Server::script([
            Reply::calls([
                ("same", "echo", r#"{"n":1}"#),
                ("same", "echo", r#"{"n":2}"#),
            ])
            .finish("stop"),
            Reply::calls([("", "echo", r#"{"n":3}"#), ("", "echo", r#"{"n":4}"#)]),
            Reply::text("hello"),
        ]);
        let echo = tool(
            "echo",
            |arguments| async move { Ok(arguments["n"].clone()) },
        );
        let agent = agent(&server).tool(echo).build().unwrap();
        assert_eq!(turn(&agent, mode, "go").await.unwrap().content, "hello");
        let requests = server.requests();
        assert_eq!(
            requests[2].with_role("tool"),
            ["1", "2", "3", "4"],
            "{mode:?}"
        );
    }
}

/// Models explain what they are about to do. That is part of the conversation,
/// but not of the answer.
#[tokio::test]
async fn text_that_comes_with_tool_calls_is_kept() {
    for mode in MODES {
        let mut message = json!({"role": "assistant", "content": "Let me look."});
        message["tool_calls"] = json!([call("call_1", "lookup", X)]);
        let server = Server::script([
            Reply::message(message.clone(), "tool_calls"),
            Reply::text("hello"),
        ]);
        let agent = agent(&server).tool(lookup()).build().unwrap();
        assert_eq!(turn(&agent, mode, "go").await.unwrap().content, "hello");
        assert_eq!(server.requests()[1].messages()[2], message);
    }
}

#[test]
fn outside_of_a_runtime_the_error_says_so() {
    let server = Server::script([]);
    let agent = agent(&server).build().unwrap();
    for mode in MODES {
        let error = futures::executor::block_on(turn(&agent, mode, "go")).unwrap_err();
        assert!(error.to_string().contains("Tokio runtime"), "{error}");
    }
    assert_eq!(server.request_count(), 0);
}

/// Text arrives while the model still talks, not once it is done.
#[tokio::test]
async fn text_is_delivered_before_the_reply_is_complete() {
    let hanging = Reply::text("one two three").cut(support::End::Hang);
    let server = Server::script([hanging]);
    let agent = agent(&server).build().unwrap();
    let mut events = agent.execute_stream("go");
    let first = support::soon("the first text", events.next()).await;
    assert!(
        matches!(first, Some(Ok(AgentEvent::TextDelta(_)))),
        "{first:?}"
    );
}

/// A tool may add a tool; the model is offered it on its next call.
#[tokio::test]
async fn a_tool_added_during_a_run_is_offered_next() {
    let server = Server::script([
        Reply::calls([("call_1", "install", "{}")]),
        Reply::calls([("call_2", "lookup", X)]),
        Reply::text("hello"),
    ]);
    let (give, take) = oneshot::channel::<Arc<Agent>>();
    let take = Arc::new(tokio::sync::Mutex::new(Some(take)));
    let install = tool("install", move |_| {
        let take = Arc::clone(&take);
        async move {
            let agent = take.lock().await.take().unwrap().await.unwrap();
            agent.add_tool(lookup()).await;
            Ok(json!("installed"))
        }
    });
    let agent = Arc::new(agent(&server).tool(install).build().unwrap());
    give.send(Arc::clone(&agent)).ok().unwrap();
    let output = turn(&agent, Mode::Execute, "go").await.unwrap();
    assert_eq!(output.content, "hello");
    assert!(output.tool_calls.iter().all(|call| call.result.success));
    let offered: Vec<_> = server
        .requests()
        .iter()
        .map(|r| r.body["tools"].as_array().unwrap().len())
        .collect();
    assert_eq!(offered, [1, 2, 2]);
}

#[tokio::test]
async fn history_is_the_conversation_without_the_instructions() {
    for mode in MODES {
        let server = Server::script([
            Reply::calls([("call_1", "lookup", X)]),
            Reply::text("hello"),
        ]);
        let agent = agent(&server).tool(lookup()).build().unwrap();
        turn(&agent, mode, "go").await.unwrap();
        let roles: Vec<_> = agent
            .history()
            .await
            .unwrap()
            .iter()
            .map(|m| m.role)
            .collect();
        assert_eq!(
            roles,
            [Role::User, Role::Assistant, Role::Tool, Role::Assistant]
        );
    }
}
