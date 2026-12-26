//! Broken servers, broken replies and broken tools.

use std::time::Instant;

use futures::future::join_all;
use praisonai::Error;
use LlmErrorKind::{Connection, ContentFilter, InvalidRequest, InvalidResponse, Refusal, Timeout};

use super::support::{End, Reply};
use super::*;

const X: &str = r#"{"query":"x"}"#;

/// The agent still works, and remembers only the turns that succeeded.
async fn assert_recovers(server: &Server, agent: &Agent, mode: Mode) {
    assert!(agent.history().await.unwrap().is_empty(), "{mode:?}");
    let before = server.request_count();
    server.then([Reply::text("recovered")]);
    let output = turn(agent, mode, "again").await.unwrap();
    assert_eq!(output.content, "recovered");
    let requests = server.requests();
    assert_eq!(requests.len(), before + 1);
    assert_eq!(requests[before].with_role("user"), ["again"]);
}

// --- failures that pass ---------------------------------------------------------

#[tokio::test]
async fn a_rate_limit_is_waited_out() {
    // Both modes at once, as each has to wait for a real second.
    join_all(MODES.map(|mode| async move {
        let limited = Reply::raw(
            "429 Too Many Requests",
            "application/json",
            [r#"{"error": {"message": "slow down", "code": "rate_limit_exceeded"}}"#],
        );
        let server = Server::script([limited.header("retry-after: 1"), Reply::text("hello")]);
        let agent = with_llm(llm(&server).max_retries(2)).build().unwrap();
        let start = Instant::now();
        assert_eq!(turn(&agent, mode, "go").await.unwrap().content, "hello");
        assert!(
            start.elapsed() >= Duration::from_secs(1),
            "retried too soon"
        );
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].body, requests[1].body);
    }))
    .await;
}

#[tokio::test]
async fn retries_run_out() {
    for mode in MODES {
        let down = || Reply::error("500 Internal Server Error", "down");
        let server = Server::script([down(), down(), down(), Reply::text("too late")]);
        let agent = with_llm(llm(&server).max_retries(2)).build().unwrap();
        let error = turn(&agent, mode, "go").await.unwrap_err();
        let failure = error.llm_failure().unwrap();
        assert_eq!(
            (failure.kind, failure.status),
            (LlmErrorKind::Server, Some(500))
        );
        assert_eq!(failure.message, "down");
        assert_eq!(server.request_count(), 3);
        assert!(agent.history().await.unwrap().is_empty());
    }
}

#[tokio::test]
async fn a_failure_after_a_tool_ran_does_not_run_it_again() {
    // Both modes at once, as each has to wait for its retries.
    join_all(MODES.map(|mode| async move {
        // A passing failure is retried by the model call alone.
        let server = Server::script([
            Reply::calls([("a", "lookup", X), ("b", "lookup", X)]),
            // Without a hint from the server each wait is longer, so this first.
            Reply::nothing(End::Close),
            Reply::error("503 Service Unavailable", "busy"),
            Reply::text("hello"),
        ]);
        let tool = lookup();
        let agent = with_llm(llm(&server).max_retries(2))
            .tool(Arc::clone(&tool))
            .build()
            .unwrap();
        assert_eq!(turn(&agent, mode, "go").await.unwrap().content, "hello");
        assert_eq!(tool.calls().len(), 2, "once per requested call");
        let requests = server.requests();
        assert_eq!(requests.len(), 4);
        assert_eq!(requests[1].body, requests[3].body);

        // A lasting one ends the run.
        let server = Server::script([
            Reply::calls([("a", "lookup", X), ("b", "lookup", X)]),
            Reply::error("400 Bad Request", "no"),
        ]);
        let tool = lookup();
        let agent = super::agent(&server)
            .tool(Arc::clone(&tool))
            .build()
            .unwrap();
        let error = turn(&agent, mode, "go").await.unwrap_err();
        // The caller learns what ran, before asking again and repeating it.
        assert!(error.has_effects(), "{error}");
        let run = error.partial_run().unwrap();
        assert!(run.tool_calls.len() == 2 && run.tool_calls.iter().all(|c| c.started));
        assert_eq!(kind(Err(error)), InvalidRequest);
        assert_eq!(tool.calls().len(), 2);
        assert_recovers(&server, &agent, mode).await;
    }))
    .await;
}

/// A server may close an idle connection at any time. The next request then
/// has to go out on a new one.
#[tokio::test]
async fn a_connection_closed_while_idle_is_replaced() {
    for mode in MODES {
        let one = || Reply::text("hello").then(End::Close);
        let server = Server::script([one(), one(), one(), one()]);
        let agent = with_llm(llm(&server).max_retries(1)).build().unwrap();
        for _ in 0..4 {
            assert_eq!(turn(&agent, mode, "go").await.unwrap().content, "hello");
        }
    }
}

// --- broken transports ------------------------------------------------------------

#[tokio::test]
async fn a_silent_server_times_out() {
    for mode in MODES {
        let server = Server::script([Reply::nothing(End::Hang)]);
        let short = Duration::from_millis(100);
        let config = llm(&server).timeout(short).stream_idle_timeout(short);
        let agent = with_llm(config).build().unwrap();
        assert_eq!(kind(turn(&agent, mode, "go").await), Timeout);
        assert!(agent.history().await.unwrap().is_empty());
    }
}

#[tokio::test]
async fn a_server_that_stops_talking_times_out() {
    // Both modes at once, as each has to wait for its time limit.
    join_all(MODES.map(|mode| async move {
        let server = Server::script([Reply::text("a whole sentence").cut(End::Hang)]);
        let short = Duration::from_millis(300);
        let config = llm(&server).timeout(short).stream_idle_timeout(short);
        let agent = with_llm(config).build().unwrap();
        assert_eq!(kind(turn(&agent, mode, "go").await), Timeout);
        assert!(agent.history().await.unwrap().is_empty());
    }))
    .await;
}

#[tokio::test]
async fn a_lost_connection_is_not_an_answer() {
    // All at once, as a reset takes the server a moment.
    join_all(MODES.map(|mode| {
        let replies = [
            Reply::nothing(End::Close),
            Reply::nothing(End::Reset),
            Reply::text("a whole sentence").cut(End::Close),
            Reply::text("a whole sentence").cut(End::Reset),
        ];
        join_all(replies.map(|reply| async move {
            let server = Server::script([reply]);
            let agent = agent(&server).build().unwrap();
            assert_eq!(kind(turn(&agent, mode, "go").await), Connection, "{mode:?}");
            assert_recovers(&server, &agent, mode).await;
        }))
    }))
    .await;
}

/// Text that was delivered cannot be taken back, so the call is not repeated:
/// the reader would see the beginning twice.
#[tokio::test]
async fn a_stream_cut_after_its_first_text_is_not_retried() {
    let server = Server::script([
        Reply::text("a whole sentence").cut(End::Close),
        Reply::text("a whole sentence"),
    ]);
    let agent = with_llm(llm(&server).max_retries(2)).build().unwrap();
    let (text, end) = streamed(&agent, "go").await;
    assert_eq!(kind(end), Connection);
    assert!(
        !text.is_empty() && "a whole sentence".starts_with(&text),
        "{text:?}"
    );
    assert_eq!(server.request_count(), 1);
}

/// The connection ends in good order, but the reply does not.
#[tokio::test]
async fn a_stream_that_ends_early_is_not_an_answer() {
    let text = json!({"choices": [{"index": 0, "delta": {"content": "half an"}}]});
    let server = Server::script([Reply::events([text.to_string()])]);
    let agent = agent(&server).build().unwrap();
    let (text, end) = streamed(&agent, "go").await;
    assert_eq!((text.as_str(), kind(end)), ("half an", Connection));
    assert_recovers(&server, &agent, Mode::Stream).await;
}

/// Slow is not silent: the limit is on the gap between chunks.
#[tokio::test]
async fn a_slow_drip_is_read_to_its_end() {
    let words: Vec<String> = (0..24).map(|n| format!("w{n} ")).collect();
    let mut events: Vec<String> = words
        .iter()
        .map(|word| json!({"choices": [{"delta": {"content": word}}]}).to_string())
        .collect();
    events.push("[DONE]".to_string());
    let server = Server::script([Reply::events(events).slowly(Duration::from_millis(50))]);
    let idle = Duration::from_secs(1);
    let agent = with_llm(llm(&server).stream_idle_timeout(idle))
        .build()
        .unwrap();
    let start = Instant::now();
    let output = turn(&agent, Mode::Stream, "go").await.unwrap();
    assert_eq!(output.content, words.concat());
    assert!(
        start.elapsed() > idle,
        "the test should outlast the idle limit"
    );

    // One byte at a time, also inside a character.
    let body = json!({"choices": [{"message": {"content": "héllo 😀"}}]}).to_string();
    let bytes: Vec<[u8; 1]> = body.bytes().map(|byte| [byte]).collect();
    let server = Server::script([
        Reply::raw("200 OK", "application/json", bytes).slowly(Duration::from_millis(1))
    ]);
    let agent = super::agent(&server).build().unwrap();
    let output = turn(&agent, Mode::Execute, "go").await.unwrap();
    assert_eq!(output.content, "héllo 😀");
}

// --- replies that are no answer -----------------------------------------------------

#[tokio::test]
async fn unusable_replies_are_errors() {
    let json = "application/json";
    let ok = "200 OK";
    for mode in MODES {
        let cases = [
            (
                "truncated JSON",
                Reply::raw(ok, json, [r#"{"choices": [{"mess"#]),
            ),
            (
                "HTML",
                Reply::raw(ok, "text/html", ["<html><body>Sign in</body></html>"]),
            ),
            ("empty body", Reply::raw(ok, json, [""])),
            ("empty body, no JSON", Reply::raw(ok, "text/plain", [""])),
            ("other JSON", Reply::raw(ok, json, [r#"{"status": "ok"}"#])),
            ("JSON array", Reply::raw(ok, json, ["[]"])),
            ("no choices", Reply::raw(ok, json, [r#"{"choices": []}"#])),
            (
                "null message",
                Reply::raw(ok, json, [r#"{"choices": [{"message": null}]}"#]),
            ),
            (
                "null content",
                Reply::message(json!({"content": null}), "stop"),
            ),
            (
                "no tool name",
                Reply::message(json!({"tool_calls": [{"id": "a"}]}), "tool_calls"),
            ),
        ];
        for (case, reply) in cases {
            let server = Server::script([reply]);
            let agent = agent(&server).tool(lookup()).build().unwrap();
            let result = turn(&agent, mode, "go").await;
            let failed = result.expect_err(case);
            let kind = failed.llm_failure().map(|failure| failure.kind);
            // A stream without any event looks like a lost connection.
            let expected = [Some(InvalidResponse), Some(Connection)];
            let expected = &expected[..if mode == Mode::Stream { 2 } else { 1 }];
            assert!(expected.contains(&kind), "{mode:?}, {case}: {failed}");
            assert_recovers(&server, &agent, mode).await;
        }
    }
}

#[tokio::test]
async fn missing_usage_is_unknown_and_not_zero() {
    for mode in MODES {
        let server = Server::script([Reply::text("hello").without_usage()]);
        let agent = agent(&server).build().unwrap();
        let output = turn(&agent, mode, "go").await.unwrap();
        assert_eq!(output.content, "hello");
        assert!(output.usage.is_none(), "{:?}", output.usage);
    }
}

#[tokio::test]
async fn large_replies_are_read_and_endless_ones_are_not() {
    let large = "0123456789abcdef".repeat(4 << 16); // 4 MB
    for mode in MODES {
        let server = Server::script([Reply::text(&large)]);
        let agent = agent(&server).build().unwrap();
        let output = turn(&agent, mode, "go").await.unwrap();
        assert!(output.content == large, "{} bytes", output.content.len());
    }

    let blank = vec![b' '; 1 << 20];
    let endless = [
        (Mode::Execute, "application/json"),
        (Mode::Stream, "text/event-stream"),
    ];
    for (mode, content_type) in endless {
        let server = Server::script([Reply::endless(content_type, blank.clone())]);
        let agent = agent(&server).build().unwrap();
        assert_eq!(kind(turn(&agent, mode, "go").await), InvalidResponse);
        assert_recovers(&server, &agent, mode).await;
    }
}

#[tokio::test]
async fn an_error_in_a_successful_answer_is_an_error() {
    let error = json!({"error": {"message": "overloaded", "type": "server_error"}});
    let server = Server::script([Reply::raw(
        "200 OK",
        "application/json",
        [error.to_string()],
    )]);
    let agent = agent(&server).build().unwrap();
    assert_eq!(
        kind(turn(&agent, Mode::Execute, "go").await),
        LlmErrorKind::Server
    );

    let text = json!({"choices": [{"index": 0, "delta": {"content": "half"}}]});
    let server = Server::script([Reply::events([
        text.to_string(),
        error.to_string(),
        "[DONE]".to_string(),
    ])]);
    let agent = super::agent(&server).build().unwrap();
    let (text, end) = streamed(&agent, "go").await;
    assert_eq!((text.as_str(), kind(end)), ("half", LlmErrorKind::Server));
    assert_recovers(&server, &agent, Mode::Stream).await;
}

#[tokio::test]
async fn an_answer_cut_by_the_provider_says_so() {
    for mode in MODES {
        for reason in ["length", "content_filter"] {
            let server = Server::script([Reply::text("half an").finish(reason)]);
            let agent = agent(&server).build().unwrap();
            let output = turn(&agent, mode, "go").await.unwrap();
            assert_eq!(output.content, "half an");
            assert_eq!(output.finish_reason.as_deref(), Some(reason));
        }

        let nothing = Reply::message(json!({"content": null}), "content_filter");
        let refusal = Reply::message(json!({"content": null, "refusal": "I can't"}), "stop");
        for (reply, expected) in [(nothing, ContentFilter), (refusal, Refusal)] {
            let server = Server::script([reply]);
            let agent = agent(&server).build().unwrap();
            assert_eq!(kind(turn(&agent, mode, "go").await), expected);
            assert_recovers(&server, &agent, mode).await;
        }
    }
}

// --- broken tool calls ----------------------------------------------------------------

/// Let the model make `calls`, and return what it was told about them.
async fn told(mode: Mode, builder: impl Fn(&Server) -> AgentBuilder, reply: Reply) -> Vec<String> {
    let server = Server::script([reply, Reply::text("hello")]);
    let agent = builder(&server).build().unwrap();
    let output = support::soon("the run", turn(&agent, mode, "go")).await;
    assert_eq!(output.unwrap().content, "hello");
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    let told = requests[1].with_role("tool");
    told.into_iter().map(str::to_string).collect()
}

#[tokio::test]
async fn unusable_calls_are_explained_to_the_model_and_not_run() {
    for mode in MODES {
        let tool = lookup();
        let builder = |server: &Server| agent(server).tool(Arc::clone(&tool));

        let cut = r#"{"query": "del"#;
        let answers = told(
            mode,
            builder,
            Reply::calls([("a", "lookup", cut), ("b", "lookup", "[1]")]),
        );
        assert_eq!(
            answers.await.iter().filter(|a| a.contains("JSON")).count(),
            2
        );

        let answers = told(mode, builder, Reply::calls([("a", "serach", X)])).await;
        assert!(
            answers[0].contains("serach") && answers[0].contains("lookup"),
            "{answers:?}"
        );

        // Complete JSON, but the reply was cut: more may have been missing.
        for reason in ["length", "content_filter"] {
            let cut = Reply::calls([("a", "lookup", X)]).finish(reason);
            let answers = told(mode, builder, cut).await;
            assert!(answers[0].contains("cut off"), "{answers:?}");
        }
        assert_eq!(tool.calls(), Vec::<Value>::new());
    }
}

#[tokio::test]
async fn a_failing_tool_runs_once_and_is_reported() {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        // The panic of the tool below is wanted. Keep the output readable.
        if !info.to_string().contains("wires crossed") {
            hook(info);
        }
    }));
    for mode in MODES {
        let declined = tool("pay", |_| async { Err(Error::tool("card declined")) });
        let crossed = tool("panic", |_| async { panic!("wires crossed") });
        let stuck = tool("stuck", |_| std::future::pending());
        let fine = lookup();
        let tools = [&declined, &crossed, &stuck, &fine].map(Arc::clone);
        let answers = told(
            mode,
            |server| {
                agent(server)
                    .tools(tools.clone())
                    .tool_timeout(Duration::from_millis(100))
            },
            Reply::calls([
                ("a", "pay", X),
                ("b", "panic", X),
                ("c", "stuck", X),
                ("d", "lookup", X),
            ]),
        )
        .await;
        for (answer, expected) in
            answers
                .iter()
                .zip(["card declined", "wires crossed", "timed out", "found it"])
        {
            assert!(answer.contains(expected), "{answers:?}");
        }
        for tool in &tools {
            assert_eq!(tool.calls().len(), 1, "{}", tool.name);
        }
    }
}

/// Python: `test_wrong_arguments_reach_model`.
#[tokio::test]
async fn arguments_of_the_wrong_shape_reach_the_model() {
    #[praisonai::tool(description = "Charge a card")]
    async fn charge(amount: i64) -> String {
        panic!("charged {amount}")
    }
    for mode in MODES {
        for arguments in [X, r#"{"amount": "a lot"}"#] {
            let builder = |server: &Server| agent(server).tool(ChargeTool);
            let answers = told(mode, builder, Reply::calls([("a", "charge", arguments)])).await;
            assert!(
                answers[0].starts_with("Error") && answers[0].contains("amount"),
                "{answers:?}"
            );
        }
    }
}

#[tokio::test]
async fn a_model_that_never_stops_calling_tools_is_stopped() {
    for mode in MODES {
        let server = Server::answering(|_| Reply::calls([("a", "lookup", X)]));
        let tool = lookup();
        let agent = agent(&server)
            .tool(Arc::clone(&tool))
            .max_iterations(3)
            .build()
            .unwrap();
        let error = turn(&agent, mode, "go").await.unwrap_err();
        let partial = error.partial_run().expect("what was done so far");
        assert_eq!((partial.iterations, partial.tool_calls.len()), (3, 3));
        assert_eq!(server.request_count(), 3);
        assert_eq!(tool.calls().len(), 3);
        assert_recovers(&server, &agent, mode).await;
    }
}
