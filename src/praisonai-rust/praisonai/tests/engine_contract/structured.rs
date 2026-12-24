//! Answers that must match a JSON schema, however the model's API goes about it.

use praisonai::guardrails::{
    BlocklistGuardrail, FunctionGuardrail, GuardrailAction, GuardrailChain, GuardrailConfig,
    GuardrailResult,
};
use praisonai::{
    Error, LlmProvider, LlmResponse, Message, MockLlmProvider, OutputSchema, Role, ToolCall,
    ToolDefinition,
};

use super::support::Reply;
use super::*;

const GOOD: &str = r#"{"city":"Paris","people":2}"#;
const BAD: &str = r#"{"city":"Paris","people":"two"}"#;

#[derive(Debug, PartialEq, serde::Deserialize)]
struct City {
    city: String,
    people: u32,
}

fn schema() -> OutputSchema {
    let schema = json!({
        "type": "object",
        "properties": {"city": {"type": "string"}, "people": {"type": "integer"}},
        "required": ["city", "people"],
        "additionalProperties": false,
    });
    OutputSchema::new("city", schema)
}

fn structured(server: &Server) -> AgentBuilder {
    agent(server).output_schema(schema())
}

fn has_instruction(system: &str) -> bool {
    system.contains("JSON Schema") && system.contains(&schema().schema.to_string())
}

/// The run behind an `InvalidOutput`, and what was wrong.
fn invalid<T: std::fmt::Debug>(result: Result<T>) -> (String, RunOutput) {
    match result.expect_err("the run should fail") {
        Error::InvalidOutput { problem, run } => (problem, *run),
        error => panic!("another error: {error}"),
    }
}

#[tokio::test]
async fn a_native_schema_is_sent_and_the_answer_comes_in_one_piece() {
    for mode in MODES {
        let server = Server::script([Reply::text(GOOD)]);
        let agent = structured(&server).build().unwrap();
        assert_eq!(turn(&agent, mode, "go").await.unwrap().content, GOOD);
        let requests = server.requests();
        let format = &requests[0].body["response_format"]["json_schema"];
        assert_eq!(format["schema"], schema().schema);
        assert_eq!(format["strict"], true);
        assert_eq!(requests[0].with_role("system"), [INSTRUCTIONS]);
    }
}

#[tokio::test]
async fn one_run_gives_a_value_and_leaves_the_agent_as_it_was() {
    let server = Server::script([Reply::text(GOOD), Reply::text("free text")]);
    let agent = agent(&server).build().unwrap();
    let (city, run) = (agent.execute_structured::<City>("go", &schema()).await).unwrap();
    assert_eq!((city.city.as_str(), city.people), ("Paris", 2));
    assert_eq!((run.content.as_str(), run.iterations), (GOOD, 1));
    assert_eq!(agent.chat("and now?").await.unwrap(), "free text");
    assert!(server.requests()[1].body.get("response_format").is_none());
}

#[tokio::test]
async fn a_server_that_refuses_the_format_is_asked_in_words() {
    for mode in MODES {
        let refusal = "This response_format type is unavailable now";
        let server = Server::script([
            Reply::error("400 Bad Request", refusal),
            Reply::text(format!("```json\n{GOOD}\n```")),
        ]);
        let agent = structured(&server).build().unwrap();
        assert_eq!(turn(&agent, mode, "go").await.unwrap().content, GOOD);
        let requests = server.requests();
        assert!(requests[1].body.get("response_format").is_none());
        assert!(has_instruction(requests[1].with_role("system")[0]));
        let history = agent.history().await.unwrap();
        let stored: Vec<_> = history.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(stored, ["go", GOOD]);
    }
}

/// Also what a provider that knows only `chat` goes through.
#[tokio::test]
async fn a_provider_without_schemas_is_asked_in_words() {
    for mode in MODES {
        let model = Arc::new(MockLlmProvider::new());
        model.add_response(BAD);
        model.add_response(GOOD);
        let agent = Agent::new()
            .instructions(INSTRUCTIONS)
            .llm_provider(model.clone())
            .output_schema(schema())
            .build()
            .unwrap();
        assert_eq!(turn(&agent, mode, "go").await.unwrap().content, GOOD);
        for request in model.requests() {
            let system = &request[0];
            assert_eq!(system.role, Role::System);
            assert!(system.content.starts_with(INSTRUCTIONS) && has_instruction(&system.content));
        }
        let history = agent.history().await.unwrap();
        assert!(!history.iter().any(|m| m.content.contains("JSON Schema")));
    }
}

#[tokio::test]
async fn a_wrong_answer_is_corrected_without_repeating_tools_or_leaving_traces() {
    for mode in MODES {
        let server = Server::script([
            Reply::calls([("call_1", "lookup", "{}")]),
            Reply::text(BAD),
            Reply::text("Paris!"),
            Reply::text(GOOD),
        ]);
        let lookup = lookup();
        let agent = structured(&server).tool(lookup.clone()).build().unwrap();
        // `streamed` checks that a stream ends with the final answer.
        let run = turn(&agent, mode, "go").await.unwrap();
        assert_eq!((run.content.as_str(), run.iterations), (GOOD, 4));
        assert_eq!(run.guardrail_failures.len(), 2);
        assert_eq!(lookup.calls().len(), 1);

        let requests = server.requests();
        for request in &requests {
            assert!(request.body.get("response_format").is_some());
            assert!(request.body.get("tools").is_some());
        }
        let told = requests[2].last_user();
        assert!(told.contains("/people: must be of type integer"), "{told}");
        assert!(has_instruction(told), "for servers that ignore the format");
        assert_eq!(requests[2].with_role("assistant").last(), Some(&BAD));

        let history = agent.history().await.unwrap();
        let roles: Vec<_> = history.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            [Role::User, Role::Assistant, Role::Tool, Role::Assistant]
        );
        assert_eq!(history[3].content, GOOD);
    }
}

#[tokio::test]
async fn text_that_does_not_match_is_never_streamed() {
    let server = Server::script([Reply::text(BAD), Reply::text(GOOD)]);
    let agent = structured(&server).build().unwrap();
    let (text, end) = streamed(&agent, "go").await;
    assert_eq!(text, GOOD);
    end.unwrap();
}

#[tokio::test]
async fn when_the_retries_are_used_up_the_error_holds_the_run() {
    for mode in MODES {
        let server = Server::script([
            Reply::calls([("call_1", "lookup", "{}")]),
            Reply::text("one"),
            Reply::text("two"),
            Reply::text(BAD),
        ]);
        let two = GuardrailConfig::new().max_retries(2);
        let agent = structured(&server)
            .tool(lookup())
            .output_guardrails(GuardrailChain::new().config(two))
            .build()
            .unwrap();
        let error = turn(&agent, mode, "go").await.unwrap_err();
        assert!(error.has_effects() && !error.is_retryable());
        assert_eq!(error.partial_run().unwrap().tool_calls.len(), 1);
        let (problem, run) = invalid::<()>(Err(error));
        assert!(problem.contains("/people"), "{problem}");
        assert_eq!((run.content.as_str(), run.iterations), (BAD, 4));
        assert_eq!(server.request_count(), 4);
        assert!(agent.history().await.unwrap().is_empty());
    }
    // Without an iteration left there is no retry either.
    let server = Server::script([Reply::text(BAD)]);
    let agent = structured(&server).max_iterations(1).build().unwrap();
    let (problem, run) = invalid(agent.execute("go").await);
    assert!(problem.contains("/people"), "{problem}");
    assert_eq!((run.content.as_str(), run.iterations), (BAD, 1));
    // Three by default.
    let server = Server::answering(|_| Reply::text("no"));
    let agent = structured(&server).build().unwrap();
    invalid(agent.execute("go").await);
    assert_eq!(server.request_count(), 4);
}

#[tokio::test]
async fn a_cut_answer_is_an_error_at_once() {
    for mode in MODES {
        for (reason, expected) in [("length", "token limit"), ("content_filter", "filter")] {
            // Even one that happens to be complete.
            for text in [&GOOD[..9], GOOD] {
                let server = Server::script([Reply::text(text).finish(reason)]);
                let agent = structured(&server).build().unwrap();
                let (problem, run) = invalid(turn(&agent, mode, "go").await);
                assert!(problem.contains(expected), "{problem}");
                assert_eq!(run.finish_reason.as_deref(), Some(reason));
                assert_eq!(run.content, text);
                assert_eq!(server.request_count(), 1);
            }
        }
    }
}

#[tokio::test]
async fn a_refusal_stays_a_refusal() {
    let refusal = json!({"role": "assistant", "content": null, "refusal": "I cannot"});
    for mode in MODES {
        let server = Server::script([Reply::raw(
            "200 OK",
            "application/json",
            [json!({"choices": [{"message": refusal, "finish_reason": "stop"}]}).to_string()],
        )]);
        let agent = structured(&server).build().unwrap();
        assert_eq!(kind(turn(&agent, mode, "go").await), LlmErrorKind::Refusal);
        assert_eq!(server.request_count(), 1);
    }
}

#[tokio::test]
async fn guardrails_see_only_matching_answers_and_cannot_break_them() {
    // Both send answers back, and share the retries.
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let guardrail = FunctionGuardrail::new("log", move |answer: &str| {
        log.lock().unwrap().push(answer.to_string());
        GuardrailResult::pass()
    });
    let retry = GuardrailConfig::new()
        .on_failure(GuardrailAction::Retry)
        .max_retries(2);
    let chain = GuardrailChain::new()
        .add(guardrail)
        .add(BlocklistGuardrail::new(vec!["Paris".into()]))
        .config(retry);
    let other = r#"{"city":"Rome","people":3}"#;
    let server = Server::script([Reply::text(BAD), Reply::text(GOOD), Reply::text(other)]);
    let agent = structured(&server).output_guardrails(chain).build();
    let run = agent.unwrap().execute("go").await.unwrap();
    assert_eq!((run.content.as_str(), run.iterations), (other, 3));
    assert_eq!(*seen.lock().unwrap(), [GOOD, other]);

    let sorry = GuardrailConfig::new()
        .on_failure(GuardrailAction::Fallback)
        .fallback_response("sorry");
    let blocked = |word: &str| {
        GuardrailChain::new()
            .add(BlocklistGuardrail::new(vec![word.into()]))
            .config(sorry.clone())
    };
    let server = Server::script([Reply::text(GOOD)]);
    let agent = structured(&server).output_guardrails(blocked("Paris"));
    let (problem, run) = invalid(agent.build().unwrap().execute("go").await);
    assert!(problem.contains("guardrail"), "{problem}");
    assert_eq!(run.content, "", "not accepted, so not shown");
    assert_eq!(server.request_count(), 1);

    // The answer of an input guardrail is one, too.
    let agent = structured(&server).input_guardrails(blocked("secret"));
    invalid(agent.build().unwrap().execute("the secret").await);
    assert_eq!(server.request_count(), 1);
}

#[tokio::test]
async fn a_schema_that_cannot_be_checked_is_refused_before_any_call() {
    let server = Server::script([]);
    let bad = OutputSchema::new("x", json!({"properties": {"a": {"if": {}}}}));
    let built = agent(&server).output_schema(bad.clone()).build();
    assert!(matches!(built, Err(Error::Config(text)) if text.contains("/properties/a/if")));
    let agent = agent(&server).build().unwrap();
    let result = agent.execute_structured::<Value>("go", &bad).await;
    assert!(matches!(result, Err(Error::Config(_))));
    assert_eq!(server.request_count(), 0);
}

#[tokio::test]
async fn a_type_that_contradicts_the_schema_is_an_error_with_the_run() {
    let server = Server::script([Reply::text(GOOD)]);
    let agent = agent(&server).build().unwrap();
    let result = agent.execute_structured::<Vec<City>>("go", &schema()).await;
    let (problem, run) = invalid(result);
    assert!(problem.contains("City"), "{problem}");
    assert_eq!(run.content, GOOD);
}

/// Providers written before `respond` existed keep getting the same calls.
#[tokio::test]
async fn a_provider_with_only_chat_is_called_as_before() {
    #[derive(Default)]
    struct Old(Mutex<Vec<(usize, Option<usize>)>>);
    #[async_trait]
    impl LlmProvider for Old {
        fn model(&self) -> &str {
            "old"
        }
        async fn chat(
            &self,
            messages: &[Message],
            tools: Option<&[ToolDefinition]>,
        ) -> Result<LlmResponse> {
            let mut calls = self.0.lock().unwrap();
            calls.push((messages.len(), tools.map(<[_]>::len)));
            Ok(match calls.len() {
                1 => LlmResponse {
                    tool_calls: vec![ToolCall::new("call_1", "lookup", "{}")],
                    ..Default::default()
                },
                _ => LlmResponse {
                    content: "done".into(),
                    ..Default::default()
                },
            })
        }
        async fn chat_stream(
            &self,
            _: &[Message],
            _: Option<&[ToolDefinition]>,
        ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
            Err(Error::unsupported("not used"))
        }
    }
    for mode in MODES {
        let old = Arc::new(Old::default());
        let agent = Agent::new().llm_provider(old.clone()).tool(lookup());
        let run = turn(&agent.build().unwrap(), mode, "go").await.unwrap();
        assert_eq!(run.content, "done");
        assert_eq!(*old.0.lock().unwrap(), [(2, Some(1)), (4, Some(1))]);
    }
}

#[tokio::test]
async fn names_from_a_rejected_answer_are_told_to_the_model_only() {
    let open = json!({"type": "object", "properties": {"city": {"type": "string"}},
                      "additionalProperties": {"type": "integer"}});
    let leaky = r#"{"city":5,"secret@example.org":"x"}"#;
    for mode in MODES {
        let server = Server::script([Reply::text(leaky), Reply::text(leaky)]);
        let chain = GuardrailChain::new()
            .add(BlocklistGuardrail::new(vec!["secret".into()]))
            .config(GuardrailConfig::new().max_retries(1));
        let agent = agent(&server)
            .output_schema(OutputSchema::new("open", open.clone()))
            .output_guardrails(chain)
            .build()
            .unwrap();
        let (problem, run) = invalid(turn(&agent, mode, "go").await);
        assert_eq!(run.guardrail_failures.len(), 1);
        for shown in [&problem, &run.guardrail_failures[0]] {
            assert!(!shown.contains("secret"), "{shown}");
            assert!(shown.contains("/city: must be of type string"), "{shown}");
        }
        let requests = server.requests();
        assert!(requests[1].last_user().contains("/secret@example.org"));
    }
}

#[tokio::test]
async fn a_native_schema_takes_room_in_the_context_window() {
    let mut large = schema().schema;
    large["description"] = "word ".repeat(2_000).into();
    for (max_tokens, fits) in [(2_000, false), (4_000, true)] {
        let server = Server::script([Reply::text(GOOD)]);
        let config = praisonai::ContextConfig::new()
            .max_tokens(max_tokens)
            .output_reserve_pct(0.0);
        let agent = agent(&server)
            .output_schema(OutputSchema::new("large", large.clone()))
            .context_config(config)
            .build()
            .unwrap();
        let result = agent.execute("go").await;
        if fits {
            assert_eq!(result.unwrap().content, GOOD);
        } else {
            assert_eq!(kind(result), LlmErrorKind::ContextLength);
            assert_eq!(server.request_count(), 0);
        }
    }
}
