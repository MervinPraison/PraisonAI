//! Broken servers, broken replies and dropped runs.
//!
//! What does not depend on the API, such as failing tools, answers that were cut
//! and rate limits, is in `engine_contract/faults.rs`.

use LlmErrorKind::{
    Connection, InvalidRequest, InvalidResponse, Refusal, Server as ServerError, Timeout,
};

use futures::future::join_all;

use super::server::*;
use super::support::{soon, End, Reply};
use super::*;

/// The agent still works, and remembers nothing of the turn that failed.
async fn assert_unharmed(server: &Mock, agent: &Agent, streams: bool) {
    assert!(agent.history().await.unwrap().is_empty());
    let before = server.request_count();
    server.then(steps![says("recovered")]);
    let output = turn(agent, streams, "again").await.unwrap();
    assert_eq!(output.content, "recovered");
    assert_eq!(server.request_count(), before + 1);
    assert_eq!(server.input(before), json!([user("again")]));
}

fn down() -> Reply {
    Reply::error("500 Internal Server Error", "down")
}

// --- calls -------------------------------------------------------------------------

#[tokio::test]
async fn unusable_calls_are_explained_and_never_run() {
    for streams in MODES {
        let items = [
            reasoning(1, &[]),
            call("call_a", "serach", X),
            call("call_b", "lookup", r#"{"query": "del"#),
            call("call_c", "lookup", "[1]"),
            call("call_d", "lookup", "\"x\""),
            call("call_e", "lookup", "query=x"),
            call("call_f", "lookup", X),
        ];
        let server = Mock::script(steps![answer(items.clone()), says("hello")]);
        let lookup = lookup();
        let agent = agent(&server).tool(Arc::clone(&lookup)).build().unwrap();
        let output = turn(&agent, streams, "go").await.unwrap();
        assert_eq!((output.content.as_str(), lookup.runs()), ("hello", 1));
        let started: Vec<_> = output.tool_calls.iter().map(|call| call.started).collect();
        assert_eq!(started, [false, false, false, false, false, true]);
        // The reasoning is still the one for these calls.
        let input = server.input(1);
        let input = input.as_array().unwrap();
        assert_eq!(input[1..3], all_back(&items[..2]));
        for (item, (id, says)) in input[8..].iter().zip([
            ("call_a", "no tool named 'serach'"),
            ("call_b", "JSON"),
            ("call_c", "JSON"),
            ("call_d", "JSON"),
            ("call_e", "JSON"),
            ("call_f", "found it"),
        ]) {
            assert_eq!(item["call_id"], id);
            assert!(item["output"].as_str().unwrap().contains(says), "{item}");
        }
    }
}

/// The limit can also be reached in the middle of a thought. OpenAI refuses
/// reasoning "without its required following item", so that cannot go back.
#[tokio::test]
async fn calls_of_an_incomplete_reply_do_not_run() {
    let mut last = reasoning(2, &["And th"]);
    last["status"] = json!("incomplete");
    // The second one looks complete, but the reply is not.
    let items = [
        reasoning(1, &[]),
        call("call_a", "lookup", X),
        call("call_b", "lookup", r#"{"que"#),
        last,
    ];
    for streams in MODES {
        for reason in ["max_output_tokens", "content_filter", "something_new"] {
            let cut = answer(items.clone()).incomplete(reason);
            let mut ways = vec![cut.clone()];
            if streams {
                ways.push(cut.hollow());
            }
            for cut in ways {
                let server = Mock::script(steps![cut, says("hello")]);
                let lookup = lookup();
                let agent = agent(&server).tool(Arc::clone(&lookup)).build().unwrap();
                let output = turn(&agent, streams, "go").await.unwrap();
                assert_eq!((output.content.as_str(), lookup.runs()), ("hello", 0));
                let input = server.input(1);
                let input = input.as_array().unwrap();
                assert_eq!(input[1..3], all_back(&items[..2]));
                let kinds: Vec<_> = input[3..].iter().map(|item| &item["type"]).collect();
                let result = "function_call_output";
                assert_eq!(kinds, ["function_call", result, result], "{reason}");
                for told in &input[4..] {
                    assert!(told["output"].as_str().unwrap().contains("cut off"));
                }
            }
        }
    }
}

/// Not every server gives calls an ID, or one of their own.
#[tokio::test]
async fn calls_with_missing_or_repeated_ids_are_told_apart() {
    for streams in MODES {
        let mut bare = call("", "lookup", X);
        bare["id"] = json!("fc_1");
        bare.as_object_mut().unwrap().remove("call_id");
        let mut other = bare.clone();
        other["id"] = json!("fc_2");
        let twin = || {
            let mut twin = call("same", "lookup", X);
            twin["id"] = json!("fc_3");
            [call("same", "lookup", X), twin]
        };
        let server = Mock::script(steps![
            answer([reasoning(1, &[]), bare, other]),
            answer(twin()),
            says("hello"),
        ]);
        let lookup = lookup();
        let agent = agent(&server).tool(Arc::clone(&lookup)).build().unwrap();
        turn(&agent, streams, "go").await.unwrap();
        assert_eq!(lookup.runs(), 4);
        let input = server.input(2);
        let input = input.as_array().unwrap();
        let ids = |kind: &str| -> Vec<_> {
            let items = input.iter().filter(|item| item["type"] == kind);
            items.map(|item| item["call_id"].clone()).collect()
        };
        let calls = ids("function_call");
        assert_eq!(calls, ids("function_call_output"));
        let distinct: std::collections::HashSet<_> = calls.iter().map(Value::to_string).collect();
        assert_eq!(distinct.len(), 4, "{calls:?}");
        assert_eq!(input[1]["type"], "reasoning");
    }
}

#[tokio::test]
async fn a_stream_that_breaks_off_in_a_call_runs_nothing() {
    for unfinished in [false, true] {
        let asks = answer([reasoning(1, &[]), call("call_a", "lookup", X)]);
        let step = match unfinished {
            // All of the call was there, but not the end of the reply.
            true => asks.unfinished().into(),
            false => asks.cut(End::Close),
        };
        let server = Mock::script(vec![step]);
        let lookup = lookup();
        let agent = agent(&server).tool(Arc::clone(&lookup)).build().unwrap();
        assert_eq!(kind(turn(&agent, true, "go").await), Connection);
        assert_eq!(lookup.runs(), 0);
        assert_unharmed(&server, &agent, true).await;
    }
}

// --- failures and retries -------------------------------------------------------------

/// A reply that says itself that it failed, with HTTP status 200.
fn failed(code: &str) -> Answer {
    let nothing = answer([]).usage(Value::Null);
    nothing.failed(code, "what went wrong")
}

#[tokio::test]
async fn a_retry_after_a_tool_ran_does_not_run_it_again() {
    // Both modes at once, as each has to wait for its retries.
    join_all(MODES.map(|streams| async move {
        let asks = || {
            answer([
                reasoning(1, &[]),
                call("call_a", "lookup", X),
                call("call_b", "lookup", X),
            ])
        };
        let server = Mock::script(steps![
            asks(),
            // Without a hint from the server each wait is longer, so these first.
            Reply::nothing(End::Close),
            failed("server_error"),
            down(),
            says("hello"),
        ]);
        let lookup = lookup();
        let agent = with_llm(llm(&server.base_url).max_retries(3));
        let agent = agent.tool(Arc::clone(&lookup)).build().unwrap();
        assert_eq!(turn(&agent, streams, "go").await.unwrap().content, "hello");
        assert_eq!(lookup.runs(), 2, "once per call");
        assert_eq!(server.request_count(), 5);
        for again in 2..5 {
            assert_eq!(server.body(1), server.body(again));
        }

        // A lasting failure ends the run, which says what was done.
        let no = Reply::error("400 Bad Request", "no");
        let server = Mock::script(steps![asks(), no]);
        let agent = with_llm(llm(&server.base_url).max_retries(2));
        let agent = agent.tool(Arc::clone(&lookup)).build().unwrap();
        let error = turn(&agent, streams, "go").await.unwrap_err();
        assert!(error.has_effects(), "{error}");
        assert_eq!(error.partial_run().unwrap().tool_calls.len(), 2);
        assert_eq!((lookup.runs(), server.request_count()), (4, 2));
        assert_unharmed(&server, &agent, streams).await;
    }))
    .await;
}

#[tokio::test]
async fn a_lasting_failure_ends_the_run_with_its_kind() {
    for streams in MODES {
        let refuses = || {
            answer([
                reasoning(1, &[]),
                message(1, "Well, "),
                refusal(2, "what went wrong"),
            ])
        };
        for (reply, expected, code) in [
            (
                failed("invalid_prompt"),
                InvalidRequest,
                Some("invalid_prompt"),
            ),
            (refuses(), Refusal, None),
            // Without a stream there is nothing but the output.
            (
                if streams {
                    refuses().hollow()
                } else {
                    refuses()
                },
                Refusal,
                None,
            ),
        ] {
            let server = Mock::script(steps![reply]);
            let agent = with_llm(llm(&server.base_url).max_retries(2));
            let agent = agent.build().unwrap();
            let error = turn(&agent, streams, "go").await.unwrap_err();
            let failure = error.llm_failure().expect("a typed failure");
            assert_eq!((failure.kind, failure.code.as_deref()), (expected, code));
            assert!(failure.message.contains("what went wrong"), "{failure}");
            assert_eq!(server.request_count(), 1);
            assert_unharmed(&server, &agent, streams).await;
        }
    }
}

#[tokio::test]
async fn a_stream_is_repeated_only_if_nothing_came_of_it() {
    // `response.failed`, and `error` with and without a name of the event. The
    // error of the latter is not in an `error` field.
    let start = &says("").events()[..2];
    let error = json!({
        "type": "error", "code": "server_error", "message": "what went wrong",
        "param": null, "sequence_number": 2,
    });
    let error = [start, &[error]].concat();
    let broken = [
        failed("server_error").render(true),
        stream(&error, true),
        stream(&error, false),
        stream(start, true),
    ];
    // All at once, as each has to wait for its retry.
    join_all(broken.map(|broken| async move {
        let server = Mock::script(steps![broken, says("hello")]);
        let agent = with_llm(llm(&server.base_url).max_retries(1));
        let output = turn(&agent.build().unwrap(), true, "go").await.unwrap();
        assert_eq!(output.content, "hello");
    }))
    .await;

    // Once text was handed out, the reader would see the beginning twice.
    let whole = || says("a whole sentence");
    for (index, (step, expected)) in [
        (Step::from(whole().failed("server_error", "")), ServerError),
        (whole().cut(End::Close), Connection),
        (whole().cut(End::Reset), Connection),
        // In good order, but without a terminal event.
        (whole().unfinished().into(), Connection),
        (whole().unfinished().unnamed().into(), Connection),
    ]
    .into_iter()
    .enumerate()
    {
        let server = Mock::script(vec![step, says("too late").into()]);
        let agent = with_llm(llm(&server.base_url).max_retries(2));
        let (events, end) = watch(&agent.build().unwrap(), "go").await;
        assert_eq!(kind(end), expected, "{index}");
        let [text] = &events[..] else {
            panic!("{index}: {events:?}");
        };
        assert!("text a whole sentence".starts_with(text.as_str()), "{text}");
        assert_eq!(server.request_count(), 1, "{index}");
    }
}

#[tokio::test]
async fn a_server_that_stops_talking_times_out() {
    // Both modes at once, as each has to wait for its time limit.
    join_all(MODES.map(|streams| async move {
        let server = Mock::script(vec![says("a whole sentence").cut(End::Hang)]);
        let short = Duration::from_millis(300);
        let config = llm(&server.base_url)
            .timeout(short)
            .stream_idle_timeout(short);
        let agent = with_llm(config).build().unwrap();
        let run = soon("the end", turn(&agent, streams, "go")).await;
        assert_eq!(kind(run), Timeout);
        assert!(agent.history().await.unwrap().is_empty());
    }))
    .await;
}

/// See also `replies_that_are_none_are_failures` in `responses/reply.rs`.
#[tokio::test]
async fn unusable_replies_are_errors() {
    let nameless = json!({"type": "function_call", "id": "fc", "call_id": "a", "arguments": "{}"});
    let bodies = [
        "".to_string(),
        r#"{"status": "ok"}"#.to_string(),
        r#"{"status": "completed", "output": [{"mess"#.to_string(),
        answer([message(1, "")]).body().to_string(),
        // Reasoning is no answer.
        answer([reasoning(1, &["Hm."])]).body().to_string(),
        answer([nameless]).body().to_string(),
        json!({"choices": [{"message": {"content": "another API"}}]}).to_string(),
    ];
    for streams in MODES {
        for body in &bodies {
            let reply = Reply::raw("200 OK", "application/json", [body]);
            let server = Mock::script(steps![reply]);
            let agent = agent(&server).tool(lookup()).build().unwrap();
            let failed = kind(turn(&agent, streams, "go").await);
            assert_eq!(failed, InvalidResponse, "{body}");
            assert_unharmed(&server, &agent, streams).await;
        }
    }
}

/// A model that is done after its tools need not say so.
#[tokio::test]
async fn nothing_to_add_after_a_tool_is_no_error() {
    for streams in MODES {
        let server = Mock::script(steps![
            answer([call("call_a", "lookup", X)]),
            answer([reasoning(1, &[])]),
        ]);
        let agent = agent(&server).tool(lookup()).build().unwrap();
        assert_eq!(turn(&agent, streams, "go").await.unwrap().content, "");
    }
}

/// OpenAI cannot read reasoning from another account, or lost it. The model can
/// go on without it, and no tool runs again.
#[tokio::test]
async fn reasoning_that_the_server_refuses_is_left_out() {
    let gone = "Item with id 'rs_1' not found. Items are not persisted when `store` is set to \
                false. Try again with `store` set to true, or remove this item from your input.";
    let unread = "The encrypted content for item rs_1 could not be verified. Reason: Encrypted \
                  content could not be decrypted or parsed.";
    // Status and body as OpenAI sends them; relays answer 400 for the first too.
    let cases = [
        (
            "400 Bad Request",
            unread,
            json!("invalid_encrypted_content"),
        ),
        ("400 Bad Request", gone, Value::Null),
        ("404 Not Found", gone, Value::Null),
    ];
    for streams in MODES {
        for (status, problem, code) in &cases {
            let body = json!({"error": {"message": problem, "type": "invalid_request_error",
                                        "param": "input", "code": code}});
            let no = || Reply::raw(status, "application/json", [body.to_string()]);
            let items = [
                reasoning(1, &[]),
                in_phase("commentary", message(1, "Looking.")),
                call("call_a", "lookup", X),
            ];
            let server = Mock::script(steps![
                answer(items.clone()),
                no(),
                says("hello"),
                says("again"),
            ]);
            let lookup = lookup();
            let agent = agent(&server).tool(Arc::clone(&lookup)).build().unwrap();
            let run = turn(&agent, streams, "go").await;
            let run = run.unwrap_or_else(|error| panic!("{status}: {error}"));
            assert_eq!((run.content.as_str(), lookup.runs()), ("hello", 1));

            let mut input = vec![user("go")];
            input.extend(all_back(&items));
            input.push(output("call_a", FOUND));
            assert_eq!(server.input(1), json!(input));
            // Only the reasoning is dropped.
            input.remove(1);
            assert_eq!(server.input(2), json!(input));
            // That was about this request. The next one tries again.
            turn(&agent, streams, "more").await.unwrap();
            assert_eq!(server.input(3)[1], back(&items[0]));
        }
    }
}

// --- dropped runs -----------------------------------------------------------------------

#[tokio::test]
async fn a_dropped_turn_closes_the_connection() {
    for streams in MODES {
        for hanging in [
            Step::from(Reply::nothing(End::Hang)),
            says("half a sentence").cut(End::Hang),
        ] {
            let asks = answer([reasoning(1, &[]), call("call_a", "lookup", X)]);
            let server = Mock::script(vec![asks.into(), hanging]);
            let lookup = lookup();
            // Retries are on: a dropped run must not come back.
            let agent = with_llm(llm(&server.base_url).max_retries(2));
            let agent = agent.tool(Arc::clone(&lookup)).build().unwrap();
            tokio::select! {
                biased;
                () = server.arrived(2) => {}
                run = turn(&agent, streams, "dropped") => panic!("the run ended: {run:?}"),
            }
            server.hung_up(1).await;
            assert_unharmed(&server, &agent, streams).await;
            assert_eq!(lookup.runs(), 1);
        }
    }
}
