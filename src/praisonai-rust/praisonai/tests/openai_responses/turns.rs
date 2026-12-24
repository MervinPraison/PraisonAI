//! What is sent and stored when all goes well.
//!
//! The settings of a request and the notes about a reply are tested case by case
//! in `responses/request.rs` and `responses/reply.rs`.

use std::collections::HashMap;

use futures::future::join_all;
use praisonai::hooks::{HookEvent, HookRegistry, HookResult};
use praisonai::{MemoryConfig, Message};
use tokio::sync::Barrier;

use super::server::*;
use super::support::{soon, USAGE_IN, USAGE_OUT};
use super::*;

/// The whole request, apart from tools.
fn request(streams: bool, input: Vec<Value>) -> Value {
    let mut body = json!({"model": MODEL, "store": false, "instructions": INSTRUCTIONS});
    body["input"] = input.into();
    if streams {
        body["stream"] = json!(true);
    }
    body
}

fn tools() -> Value {
    json!([{
        "type": "function", "name": "lookup", "description": "Look something up", "strict": false,
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
    }])
}

fn output_of(call_id: &str) -> Value {
    output(call_id, FOUND)
}

/// Let the model give back these items, which have calls. The input of the
/// request after that, and the reply as it is stored.
async fn sent_back(items: &[Value], streams: bool, hooks: HookRegistry) -> (Value, Message) {
    let server = Mock::script(steps![answer(items.to_vec()), says("done")]);
    let agent = agent(&server).tool(lookup()).hooks(Arc::new(hooks));
    let agent = agent.build().unwrap();
    turn(&agent, streams, "go").await.unwrap();
    let mut history = agent.history().await.unwrap();
    (server.input(1), history.swap_remove(1))
}

/// The input for a reply that goes back in this form.
fn with(reply: Vec<Value>, call_ids: &[&str]) -> Value {
    let outputs = call_ids.iter().map(|id| output_of(id));
    let input = [user("go")].into_iter().chain(reply).chain(outputs);
    input.collect()
}

#[tokio::test]
async fn a_plain_answer_costs_one_request() {
    for streams in MODES {
        let server = Mock::script(steps![says("hello")]);
        let agent = agent(&server).build().unwrap();
        let output = turn(&agent, streams, "go").await.unwrap();
        assert_eq!(output.content, "hello");
        assert_eq!(output.finish_reason.as_deref(), Some("stop"));
        assert_eq!(output.iterations, 1);

        let requests = server.requests();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].head.starts_with("post /v1/responses "));
        let key = "authorization: bearer sk-local-fake\r\n";
        assert!(requests[0].head.contains(key));
        assert_eq!(requests[0].body, request(streams, vec![user("go")]));
    }
}

/// Two turns, the first with two rounds of tools. Every request holds all that
/// was before it, with the reasoning at the calls that came from it.
#[tokio::test]
async fn tool_rounds_and_turns_add_up_to_one_conversation() {
    for streams in MODES {
        let first = [
            reasoning(1, &["Look it up."]),
            call("call_a", "lookup", X),
            call("call_b", "lookup", r#"{"query": "y"}"#),
        ];
        let second = [reasoning(2, &[]), call("call_c", "lookup", "{}")];
        let third = [reasoning(3, &["Say it."]), message(1, "hello")];
        let server = Mock::script(steps![
            answer(first.clone()),
            answer(second.clone()),
            answer(third),
            says("again"),
        ]);
        let lookup = lookup();
        let agent = agent(&server).tool(Arc::clone(&lookup)).build().unwrap();

        let output = turn(&agent, streams, "go").await.unwrap();
        assert_eq!((output.content.as_str(), output.iterations), ("hello", 3));
        assert_eq!(output.finish_reason.as_deref(), Some("stop"));
        assert_eq!(output.tool_calls.len(), 3);
        assert_eq!(
            *lookup.calls.lock().unwrap(),
            [json!({"query": "x"}), json!({"query": "y"}), json!({})]
        );
        // Usage counts every call of the run.
        let usage = output.usage.unwrap();
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens
            ),
            (3 * USAGE_IN, 3 * USAGE_OUT, 3 * (USAGE_IN + USAGE_OUT))
        );
        let output = turn(&agent, streams, "more").await.unwrap();
        assert_eq!(output.content, "again");
        assert_eq!(output.usage.unwrap().prompt_tokens, USAGE_IN);

        let mut input = vec![user("go")];
        input.extend(all_back(&first));
        input.extend([output_of("call_a"), output_of("call_b")]);
        input.extend(all_back(&second));
        input.push(output_of("call_c"));
        // Reasoning is only noted with calls: after the answer it is over.
        input.extend([assistant("hello"), user("more")]);
        assert_eq!(server.request_count(), 4);
        for (index, length) in [1, 6, 9, 11].into_iter().enumerate().rev() {
            input.truncate(length);
            let mut expected = request(streams, input.clone());
            expected["tools"] = tools();
            assert_eq!(server.body(index), expected, "request {index}");
        }
    }
}

/// Reasoning between calls, several messages and their phases.
#[tokio::test]
async fn all_that_a_reply_said_goes_back_in_its_order() {
    let open = || {
        let mut open = reasoning(1, &["Look."]);
        open.as_object_mut().unwrap().remove("encrypted_content");
        open
    };
    let lookup = || call("call_a", "lookup", X);
    let looking = |phase| in_phase(phase, message(1, "Looking."));
    for streams in MODES {
        let items = [
            reasoning(1, &["Plan."]),
            in_phase("commentary", message(1, "I will look twice. 🐈")),
            lookup(),
            reasoning(2, &[]),
            message(2, "Nä, "),
            call("call_b", "lookup", X),
            in_phase("final_answer", message(3, "één más 猫.")),
        ];
        let (input, stored) = sent_back(&items, streams, HookRegistry::new()).await;
        assert_eq!(input, with(all_back(&items), &["call_a", "call_b"]));
        // The commentary is not part of the text.
        assert_eq!(stored.content, "Nä, één más 猫.");
        let readable = "Plan.\n\nI will look twice. 🐈";
        assert_eq!(stored.reasoning_content.as_deref(), Some(readable));

        // The items, how many of them do not go back, and whether a note is
        // needed: a phase alone is worth one, as OpenAI wants it back.
        for (items, unsent, is_noted) in [
            (vec![looking("commentary"), lookup()], 0, true),
            (vec![looking("final_answer"), lookup()], 0, true),
            (vec![lookup(), looking("final_answer")], 0, true),
            (vec![open(), looking("commentary"), lookup()], 1, true),
            (vec![message(1, "One moment."), lookup()], 0, false),
            (vec![open(), message(1, "One moment."), lookup()], 1, false),
        ] {
            let (input, stored) = sent_back(&items, streams, HookRegistry::new()).await;
            assert_eq!(input, with(all_back(&items[unsent..]), &["call_a"]));
            let calls = stored.tool_calls.unwrap();
            assert_eq!(calls[0].extra_content.is_some(), is_noted, "{items:?}");
        }
    }
}

/// What a hook takes out of the reasoning is not in the copy for the API either.
/// Text that it changed is not what the model wrote after its reasoning, but the
/// reasoning from before that still holds.
#[tokio::test]
async fn what_a_hook_changed_leaves_no_original_behind() {
    let secret = [
        reasoning(1, &["The code is 1234."]),
        in_phase("commentary", message(1, "I use 1234.")),
        call("call_a", "lookup", X),
    ];
    let answer = [
        reasoning(1, &[]),
        message(1, "The code is 1234."),
        call("call_a", "lookup", X),
        reasoning(2, &[]),
        call("call_b", "lookup", X),
    ];
    let hidden = [
        &answer[0],
        &message(1, "The code is hidden."),
        &answer[2],
        &answer[4],
    ];
    for streams in MODES {
        for (items, expected) in [
            (&secret[..], with(all_back(&secret[2..]), &["call_a"])),
            (&answer[..], with(all_back(hidden), &["call_a", "call_b"])),
        ] {
            let mut hooks = HookRegistry::new();
            hooks.add_hook(HookEvent::AfterLlm, |input| {
                let text = input.message.as_deref().unwrap_or_default();
                let text = text.replace("1234", "hidden");
                HookResult::allow()
                    .with_modified_input(HashMap::from([("message".into(), json!(text))]))
            });
            let (input, stored) = sent_back(items, streams, hooks).await;
            assert_eq!(input, expected);
            let stored = serde_json::to_string(&stored).unwrap();
            assert!(
                stored.contains("hidden") && !stored.contains("1234"),
                "{stored}"
            );
            // The whole reasoning was changed, or nothing of it.
            let has_original = stored.contains("secret-1");
            assert_eq!(has_original, items.len() == answer.len(), "{stored}");
        }
    }
}

#[tokio::test]
async fn events_come_in_the_order_of_the_work() {
    let server = Mock::script(steps![
        answer([
            reasoning(1, &["Hidden."]),
            in_phase("commentary", message(1, "Also not the answer.")),
            message(2, "One moment. "),
            call("call_a", "lookup", X),
        ]),
        answer([call("call_b", "lookup", X), call("call_c", "missing", X)]),
        answer([
            in_phase("commentary", message(3, "Nearly.")),
            in_phase("final_answer", message(4, "hello")),
        ]),
    ]);
    // One at a time, so that the order is known.
    let agent = agent(&server).tool(lookup()).max_parallel_tools(1);
    let (events, end) = watch(&agent.build().unwrap(), "go").await;
    assert_eq!(end.unwrap().content, "hello");
    assert_eq!(
        events,
        [
            "text One moment. ",
            "started call_a",
            "finished call_a",
            "started call_b",
            "finished call_b",
            // Never started, as there is no such tool.
            "finished call_c",
            "text hello",
        ]
    );
}

/// Trimming takes whole turns, so no output is ever without its call.
#[tokio::test]
async fn a_long_conversation_is_trimmed_and_stays_valid() {
    for streams in MODES {
        let server = Mock::answering(|request| {
            let input = request.body["input"].as_array().unwrap();
            let n = input.len() as u32;
            let last = input.last().unwrap();
            let reply = match last["type"] == "function_call_output" {
                true => answer([reasoning(n, &[]), message(n, "hello")]),
                false => answer([
                    reasoning(n, &["Look."]),
                    call("call_a", "lookup", X),
                    reasoning(n + 1, &[]),
                    call("call_b", "lookup", X),
                ]),
            };
            reply.render(request.streams())
        });
        let agent = agent(&server)
            .tool(lookup())
            .memory_config(MemoryConfig::new().max_messages(12))
            .build()
            .unwrap();
        for number in 0..12 {
            turn(&agent, streams, &format!("question {number}"))
                .await
                .unwrap();
        }
        let last = server.input(22);
        let last = last.as_array().unwrap();
        assert!(last[0]["role"] == "user" && last.len() < 30, "{last:#?}");
        assert!(last.iter().any(|item| item["type"] == "reasoning"));
    }
}

/// 50 agents, all with a request in flight at the same moment. A mix-up of
/// requests, reasoning, tools or results shows in the answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn many_agents_at_once() {
    const COUNT: usize = 50;
    let barrier = Arc::new(Barrier::new(COUNT));
    let server = Mock::answering(move |request| {
        let input = request.body["input"].as_array().unwrap();
        let prompt = input[0]["content"].as_str().unwrap();
        let last = input.last().unwrap();
        if last["type"] != "function_call_output" {
            let mut thought = reasoning(1, &[prompt]);
            thought["encrypted_content"] = json!(prompt);
            let arguments = json!({ "query": prompt }).to_string();
            let asks = answer([thought, call("call_a", "echo", &arguments)]);
            return asks.render(request.streams()).together(&barrier);
        }
        let thought = input[1]["encrypted_content"].as_str().unwrap();
        let found = last["output"].as_str().unwrap();
        says(&format!("{prompt}, {thought}, {found}")).render(request.streams())
    });
    let echo = tool(
        "echo",
        |arguments| async move { Ok(arguments["query"].clone()) },
    );
    let runs = (0..COUNT).map(|number| {
        let agent = agent(&server).tool(Arc::clone(&echo)).build().unwrap();
        tokio::spawn(async move {
            let prompt = format!("question {number}");
            let run = turn(&agent, MODES[number % 2], &prompt).await.unwrap();
            assert_eq!(run.content, format!("{prompt}, {prompt}, \"{prompt}\""));
            assert_eq!(agent.history().await.unwrap().len(), 4);
        })
    });
    for run in soon("all runs", join_all(runs)).await {
        run.unwrap();
    }
    assert_eq!(echo.runs(), COUNT);
    assert_eq!(server.request_count(), 2 * COUNT);
}
