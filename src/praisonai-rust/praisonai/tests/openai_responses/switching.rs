//! A conversation that moves between providers. Each gets all of it, in its own
//! form, with what itself noted and with nothing that another one did.

use praisonai::{
    Agent, AnthropicProvider, AuthProfile, FailoverConfig, FailoverManager, FailoverProvider,
    GeminiProvider, LlmProvider, OpenAiProvider,
};

use super::server::*;
use super::support::{Reply, USAGE_IN, USAGE_OUT};
use super::*;

/// The other provider of a test.
struct Other {
    name: &'static str,
    provider: fn(LlmConfig) -> Arc<dyn LlmProvider>,
    /// Its reply that calls `lookup`, with whatever it wants back.
    asks: fn() -> Reply,
    says: fn(&str) -> Reply,
    /// The ID of that call.
    id: &'static str,
    /// The conversation in its request.
    conversation: fn(&Value) -> &Value,
    /// What it should get: up to the outputs of the first reply, and what comes
    /// after that until its own answer.
    expected: fn() -> (Vec<Value>, Vec<Value>),
}

/// After this it always starts with the first one again.
fn failover(providers: Vec<Arc<dyn LlmProvider>>) -> Arc<FailoverProvider> {
    let config = FailoverConfig::new()
        .max_retries(0)
        .cooldown_on_error(0.0)
        .cooldown_on_rate_limit(0.0);
    Arc::new(FailoverProvider::with_config(providers, config).unwrap())
}

/// Without a `Retry-After`, which would count as a cooldown.
fn down() -> Reply {
    let body = r#"{"error": {"message": "down"}}"#;
    Reply::raw("500 Internal Server Error", "application/json", [body])
}

/// All of these read a whole reply where a stream was asked for.
fn whole(body: Value) -> Reply {
    Reply::raw("200 OK", "application/json", [body.to_string()])
}

// --- Chat Completions ---------------------------------------------------------------

fn chat_call(id: &str) -> Value {
    json!({"id": id, "type": "function", "function": {"name": "lookup", "arguments": X}})
}

fn chat_result(id: &str) -> Value {
    json!({"role": "tool", "tool_call_id": id, "content": FOUND})
}

const CHAT: Other = Other {
    name: "Chat Completions",
    provider: |mut config| {
        config.model = "vendor/model".into();
        Arc::new(OpenAiProvider::new(config))
    },
    asks: || {
        let mut call = chat_call("other_c");
        call["extra_content"] = json!({"google": {"thought_signature": "sig-c"}});
        let message = json!({
            "role": "assistant", "content": null, "reasoning_content": "Other thoughts.",
            "tool_calls": [call],
        });
        Reply::message(message, "tool_calls")
    },
    says: |text| Reply::text(text),
    id: "other_c",
    conversation: |body| &body["messages"],
    expected: || {
        let mut own = chat_call("other_c");
        own["extra_content"] = json!({"google": {"thought_signature": "sig-c"}});
        let first = vec![
            json!({"role": "system", "content": INSTRUCTIONS}),
            user("go"),
            json!({
                "role": "assistant", "content": "One moment.",
                "tool_calls": [chat_call("call_a"), chat_call("call_b")],
                // Readable, and some gateways want it.
                "reasoning_content": "Plan.\n\nLooking.",
            }),
            chat_result("call_a"),
            chat_result("call_b"),
        ];
        let rest = vec![
            json!({"role": "assistant", "content": "", "tool_calls": [own],
                   "reasoning_content": "Other thoughts."}),
            chat_result("other_c"),
            json!({"role": "assistant", "content": "", "tool_calls": [chat_call("call_d")]}),
            chat_result("call_d"),
        ];
        (first, rest)
    },
};

// --- Claude --------------------------------------------------------------------------

fn claude_reply(content: Value, stop_reason: &str) -> Reply {
    whole(json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
        "content": content, "stop_reason": stop_reason, "stop_sequence": null,
        "usage": {"input_tokens": USAGE_IN, "output_tokens": USAGE_OUT},
    }))
}

fn claude_call(id: &str) -> Value {
    json!({"type": "tool_use", "id": id, "name": "lookup", "input": {"query": "x"}})
}

fn claude_result(id: &str) -> Value {
    json!({"type": "tool_result", "tool_use_id": id, "content": FOUND})
}

fn claude_thinking() -> Value {
    json!({"type": "thinking", "thinking": "Other thoughts.", "signature": "sig-c"})
}

const CLAUDE: Other = Other {
    name: "Claude",
    provider: |mut config| {
        config.model = "anthropic/claude-opus-5-6".into();
        Arc::new(AnthropicProvider::new(config))
    },
    asks: || {
        claude_reply(
            json!([claude_thinking(), claude_call("toolu_c")]),
            "tool_use",
        )
    },
    says: |text| claude_reply(json!([{"type": "text", "text": text}]), "end_turn"),
    id: "toolu_c",
    conversation: |body| &body["messages"],
    expected: || {
        let turn = |role: &str, content: Value| json!({"role": role, "content": content});
        let first = vec![
            turn("user", json!([{"type": "text", "text": "go"}])),
            turn(
                "assistant",
                json!([
                    {"type": "text", "text": "One moment."},
                    claude_call("call_a"),
                    claude_call("call_b"),
                ]),
            ),
            turn(
                "user",
                json!([claude_result("call_a"), claude_result("call_b")]),
            ),
        ];
        let rest = vec![
            turn(
                "assistant",
                json!([claude_thinking(), claude_call("toolu_c")]),
            ),
            turn("user", json!([claude_result("toolu_c")])),
            turn("assistant", json!([claude_call("call_d")])),
            turn("user", json!([claude_result("call_d")])),
        ];
        (first, rest)
    },
};

// --- Gemini --------------------------------------------------------------------------

fn gemini_reply(part: Value) -> Reply {
    whole(json!({
        "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": USAGE_IN, "candidatesTokenCount": USAGE_OUT,
            "totalTokenCount": USAGE_IN + USAGE_OUT,
        },
    }))
}

fn gemini_call(id: &str, signature: Option<&str>) -> Value {
    let mut part = json!({"functionCall": {"id": id, "name": "lookup", "args": {"query": "x"}}});
    if let Some(signature) = signature {
        part["thoughtSignature"] = json!(signature);
    }
    part
}

fn gemini_result(id: &str) -> Value {
    json!({"functionResponse": {"id": id, "name": "lookup", "response": {"output": FOUND}}})
}

/// Google's own stand-in for calls that Gemini did not make.
const FOREIGN: Option<&str> = Some("skip_thought_signature_validator");

const GEMINI: Other = Other {
    name: "Gemini",
    provider: |mut config| {
        config.model = "gemini/gemini-4-argon".into();
        Arc::new(GeminiProvider::new(config))
    },
    asks: || gemini_reply(gemini_call("gem_c", Some("sig-c"))),
    says: |text| gemini_reply(json!({ "text": text })),
    id: "gem_c",
    conversation: |body| &body["contents"],
    expected: || {
        let turn = |role: &str, parts: Value| json!({"role": role, "parts": parts});
        let first = vec![
            turn("user", json!([{"text": "go"}])),
            turn(
                "model",
                json!([
                    {"text": "One moment."},
                    gemini_call("call_a", FOREIGN),
                    gemini_call("call_b", None),
                ]),
            ),
            turn(
                "user",
                json!([gemini_result("call_a"), gemini_result("call_b")]),
            ),
        ];
        let rest = vec![
            turn("model", json!([gemini_call("gem_c", Some("sig-c"))])),
            turn("user", json!([gemini_result("gem_c")])),
            turn("model", json!([gemini_call("call_d", FOREIGN)])),
            turn("user", json!([gemini_result("call_d")])),
        ];
        (first, rest)
    },
};

const OTHERS: [&Other; 3] = [&CHAT, &CLAUDE, &GEMINI];

// --- the tests ------------------------------------------------------------------------

/// Within one turn: Responses, the other, Responses, the other. Then a new turn.
#[tokio::test]
async fn a_turn_moves_to_another_provider_and_back() {
    for other in OTHERS {
        for streams in MODES {
            let context = format!("{}, streams: {streams}", other.name);
            let first = [
                reasoning(1, &["Plan."]),
                in_phase("commentary", message(1, "Looking.")),
                message(2, "One moment."),
                call("call_a", "lookup", X),
                call("call_b", "lookup", X),
            ];
            let second = [reasoning(2, &[]), call("call_d", "lookup", X)];
            let openai = Mock::script(steps![
                answer(first.clone()),
                down(),
                answer(second.clone()),
                down(),
                says("again"),
            ]);
            let backup = Mock::script(steps![(other.asks)(), (other.says)("hello")]);
            let lookup = lookup();
            let agent = Agent::new()
                .instructions(INSTRUCTIONS)
                .llm_provider(failover(vec![
                    Arc::new(OpenAiResponsesProvider::new(llm(&openai.base_url))),
                    (other.provider)(llm(&backup.base_url)),
                ]))
                .tool(Arc::clone(&lookup))
                .build()
                .unwrap();
            let run = turn(&agent, streams, "go").await;
            let run = run.unwrap_or_else(|error| panic!("{context}: {error}"));
            assert_eq!((run.content.as_str(), run.iterations), ("hello", 4));
            assert_eq!(lookup.runs(), 4, "{context}");
            // Four replies, whoever gave them.
            let usage = run.usage.unwrap();
            assert_eq!(
                (usage.prompt_tokens, usage.completion_tokens),
                (4 * USAGE_IN, 4 * USAGE_OUT),
                "{context}"
            );
            let run = turn(&agent, streams, "more").await.unwrap();
            assert_eq!(run.content, "again");

            // The other one.
            let (mut conversation, rest) = (other.expected)();
            let sent = |index: usize| (other.conversation)(&backup.body(index)).clone();
            assert_eq!(sent(0), json!(conversation), "{context}");
            conversation.extend(rest);
            assert_eq!(sent(1), json!(conversation), "{context}");
            for request in backup.requests() {
                let sent = request.body.to_string();
                assert!(!sent.contains("secret-"), "{context}: {sent}");
            }

            // And back.
            let mut input = vec![user("go")];
            input.extend(all_back(&first));
            input.extend([output("call_a", FOUND), output("call_b", FOUND)]);
            assert_eq!(openai.input(1), json!(input), "{context}");
            input.push(back(&call(other.id, "lookup", X)));
            input.push(output(other.id, FOUND));
            assert_eq!(openai.input(2), json!(input), "{context}");
            input.extend(all_back(&second));
            input.push(output("call_d", FOUND));
            assert_eq!(openai.input(3), json!(input), "{context}");
            input.extend([assistant("hello"), user("more")]);
            assert_eq!(openai.input(4), json!(input), "{context}");
            for request in openai.requests() {
                let sent = request.body.to_string();
                for foreign in ["sig-c", "extra_content", "Other thoughts"] {
                    assert!(!sent.contains(foreign), "{context}: {sent}");
                }
            }
        }
    }
}

/// The conversation starts elsewhere, and this API is the backup.
#[tokio::test]
async fn a_turn_that_began_elsewhere_goes_on_here() {
    for other in OTHERS {
        for streams in MODES {
            let context = format!("{}, streams: {streams}", other.name);
            let first = Mock::script(steps![(other.asks)(), down(), (other.says)("again")]);
            let openai = Mock::script(steps![answer([
                reasoning(1, &["Easy."]),
                message(1, "hello")
            ])]);
            let agent = Agent::new()
                .instructions(INSTRUCTIONS)
                .llm_provider(failover(vec![
                    (other.provider)(llm(&first.base_url)),
                    Arc::new(OpenAiResponsesProvider::new(llm(&openai.base_url))),
                ]))
                .tool(lookup())
                .build()
                .unwrap();
            let run = turn(&agent, streams, "go").await.unwrap();
            assert_eq!(run.content, "hello", "{context}");
            assert_eq!(
                turn(&agent, streams, "more").await.unwrap().content,
                "again"
            );
            assert_eq!(
                openai.input(0),
                json!([
                    user("go"),
                    back(&call(other.id, "lookup", X)),
                    output(other.id, FOUND),
                ]),
                "{context}"
            );
        }
    }
}

/// A server that offers only Chat Completions keeps getting that, whatever the
/// name of the model.
#[tokio::test]
async fn other_servers_and_the_named_provider_stay_with_chat_completions() {
    let server = Mock::answering(|_| Reply::text("hello"));
    let config = || llm(&server.base_url);
    let mut profiles = FailoverManager::new(FailoverConfig::new());
    profiles.add_profile(
        AuthProfile::new("gateway", "openai", "sk-local-fake")
            .model(MODEL)
            .base_url(&server.base_url),
    );
    let agents = [
        Agent::new().llm_config(config()),
        Agent::new().llm_provider(praisonai::llm::provider_for(config())),
        Agent::new().llm_provider(Arc::new(OpenAiProvider::new(config()))),
        Agent::new().llm_provider(Arc::new(
            FailoverProvider::from_profiles(profiles, config()).unwrap(),
        )),
    ];
    let count = agents.len();
    for agent in agents {
        let run = agent.build().unwrap().execute("go").await.unwrap();
        assert_eq!(run.content, "hello");
    }
    let requests = server.requests();
    assert_eq!(requests.len(), count);
    for request in requests {
        assert!(request.head.starts_with("post /v1/chat/completions "));
    }
}
