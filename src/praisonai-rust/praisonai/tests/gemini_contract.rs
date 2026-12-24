//! An agent on Gemini's own API, over the wire. Every request is compared whole.

#[path = "support/mod.rs"]
mod support;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use praisonai::{
    async_trait, Agent, AgentEvent, GeminiProvider, LlmConfig, LlmErrorKind, LlmProvider,
    LlmRequest, Message, OpenAiProvider, OptimizerStrategy, OutputSchema, Result, RunOutput, Tool,
    ToolCall,
};
use serde_json::{json, Value};

use support::{Reply, Server};

fn llm(server: &Server) -> LlmConfig {
    LlmConfig::new("gemini/gemini-4-argon")
        .api_key("local-fake")
        .base_url(&server.base_url)
        .timeout(Duration::from_secs(20))
        .stream_idle_timeout(Duration::from_secs(20))
        .max_retries(0)
}

/// Counts its runs.
struct Weather(Arc<AtomicUsize>);

#[async_trait]
impl Tool for Weather {
    fn name(&self) -> &str {
        "weather"
    }

    fn description(&self) -> &str {
        "The weather in a city"
    }

    fn parameters_schema(&self) -> Value {
        json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})
    }

    async fn execute(&self, arguments: Value) -> Result<Value> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(json!({"city": arguments["city"], "sky": "clear"}))
    }
}

fn agent(provider: Arc<dyn LlmProvider>) -> (Agent, Arc<AtomicUsize>) {
    let runs = Arc::new(AtomicUsize::new(0));
    let agent = Agent::new()
        .instructions("Be brief")
        .llm_provider(provider)
        .tool(Weather(Arc::clone(&runs)))
        .build()
        .unwrap();
    (agent, runs)
}

/// A reply of these parts: at once, or one part per event.
fn reply(streams: bool, parts: &[Value], reason: &str) -> Reply {
    let usage = json!({
        "promptTokenCount": 7, "candidatesTokenCount": 3, "thoughtsTokenCount": 2,
        "totalTokenCount": 12,
    });
    if !streams {
        let body = json!({
            "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": reason}],
            "usageMetadata": usage,
        });
        return Reply::raw("200 OK", "application/json", [body.to_string()]);
    }
    let part = |part: &Value| {
        json!({"candidates": [{"content": {"role": "model", "parts": [part]}}],
               "usageMetadata": {"promptTokenCount": 7}})
    };
    let end = json!({"candidates": [{"finishReason": reason}], "usageMetadata": usage});
    let events = parts.iter().map(part).chain([end]);
    Reply::events(events.map(|event| event.to_string()))
}

async fn run(agent: &Agent, streams: bool, prompt: &str) -> Result<RunOutput> {
    if !streams {
        return agent.execute(prompt).await;
    }
    let mut events = agent.execute_stream(prompt);
    while let Some(event) = events.next().await {
        if let AgentEvent::Completed(output) = event? {
            return Ok(output);
        }
    }
    panic!("the stream ended without Completed");
}

fn call(id: &str, city: &str) -> Value {
    json!({"functionCall": {"id": id, "name": "weather", "args": {"city": city}}})
}

fn signed(mut part: Value, signature: &str) -> Value {
    part["thoughtSignature"] = json!(signature);
    part
}

fn result(id: &str, city: &str) -> Value {
    json!({"functionResponse": {
        "id": id, "name": "weather", "response": {"city": city, "sky": "clear"},
    }})
}

fn user(text: &str) -> Value {
    json!({"role": "user", "parts": [{"text": text}]})
}

#[tokio::test]
async fn signatures_and_ids_survive_the_tool_loop() {
    for streams in [false, true] {
        let first = [
            json!({"text": "I should look", "thought": true}),
            json!({"text": "Looking."}),
            signed(call("a", "Paris"), "sig-1"),
            call("b", "London"),
        ];
        let second = [signed(call("c", "Rome"), "sig-2")];
        let server = Server::script([
            reply(streams, &first, "STOP"),
            reply(streams, &second, "STOP"),
            reply(streams, &[json!({"text": "All clear"})], "STOP"),
            reply(streams, &[json!({"text": "Bye"})], "STOP"),
        ]);
        let (agent, runs) = agent(Arc::new(GeminiProvider::new(llm(&server))));
        let output = run(&agent, streams, "Weather?").await.unwrap();
        assert_eq!(output.content, "All clear");
        assert_eq!(output.finish_reason.as_deref(), Some("stop"));
        assert_eq!(runs.load(Ordering::SeqCst), 3);
        let usage = output.usage.unwrap();
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (21, 15));
        run(&agent, streams, "Thanks").await.unwrap();

        let mut contents = vec![
            user("Weather?"),
            json!({"role": "model", "parts": [
                {"text": "Looking."}, signed(call("a", "Paris"), "sig-1"), call("b", "London"),
            ]}),
            json!({"role": "user", "parts": [result("a", "Paris"), result("b", "London")]}),
            json!({"role": "model", "parts": [signed(call("c", "Rome"), "sig-2")]}),
            json!({"role": "user", "parts": [result("c", "Rome")]}),
            json!({"role": "model", "parts": [{"text": "All clear"}]}),
            user("Thanks"),
        ];
        let requests = server.requests();
        for (request, length) in requests.iter().zip([1, 3, 5, 7]).rev() {
            contents.truncate(length);
            let schema = json!({
                "type": "object", "properties": {"city": {"type": "string"}},
                "required": ["city"],
            });
            assert_eq!(
                request.body,
                json!({
                    "systemInstruction": {"parts": [{"text": "Be brief"}]},
                    "contents": contents,
                    "tools": [{"functionDeclarations": [{
                        "name": "weather", "description": "The weather in a city",
                        "parametersJsonSchema": schema,
                    }]}],
                })
            );
            let method = if streams {
                "streamgeneratecontent?alt=sse"
            } else {
                "generatecontent"
            };
            let path = format!("post /v1/models/gemini-4-argon:{method} http/1.1\r\n");
            assert!(request.head.starts_with(&path), "{}", request.head);
            assert!(request.head.contains("x-goog-api-key: local-fake\r\n"));
        }
        assert_eq!(requests.len(), 4);
    }
}

#[tokio::test]
async fn missing_ids_are_made_up_and_differ_between_turns() {
    for streams in [false, true] {
        let mut bare = call("", "Paris");
        bare["functionCall"].as_object_mut().unwrap().remove("id");
        let calls = [signed(bare.clone(), "s"), bare];
        let server = Server::script([
            reply(streams, &calls, "STOP"),
            reply(streams, &calls, "STOP"),
            reply(streams, &[json!({"text": "ok"})], "STOP"),
        ]);
        let (agent, _) = agent(Arc::new(GeminiProvider::new(llm(&server))));
        run(&agent, streams, "Weather?").await.unwrap();
        let body = &server.requests()[2].body;
        let ids = |content: usize, field: &str| -> Vec<String> {
            let parts = body["contents"][content]["parts"].as_array().unwrap();
            let id = |part: &Value| part[field]["id"].as_str().unwrap().to_string();
            parts.iter().map(id).collect()
        };
        let mut all = ids(1, "functionCall");
        assert_eq!(all, ids(2, "functionResponse"));
        all.extend(ids(3, "functionCall"));
        assert_eq!(all[2..], ids(4, "functionResponse"));
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 4);
    }
}

#[tokio::test]
async fn a_cut_or_malformed_call_does_not_run() {
    for streams in [false, true] {
        let calls = [signed(call("a", "Paris"), "s")];
        let server = Server::script([
            reply(streams, &calls, "MAX_TOKENS"),
            reply(streams, &[json!({"text": "ok"})], "STOP"),
            reply(streams, &calls, "MALFORMED_FUNCTION_CALL"),
        ]);
        let (agent, runs) = agent(Arc::new(GeminiProvider::new(llm(&server))));
        run(&agent, streams, "Weather?").await.unwrap();
        let error = run(&agent, streams, "Again?").await.unwrap_err();
        let failure = error.llm_failure().expect("a typed failure");
        assert_eq!(failure.kind, LlmErrorKind::InvalidResponse);
        assert_eq!(runs.load(Ordering::SeqCst), 0);
    }
}

/// Gemini 4 can stop at the limit of one request and offer to go on.
#[tokio::test]
async fn an_answer_that_needs_another_request_is_an_error_not_a_part() {
    for streams in [false, true] {
        let parts = [json!({"text": "half"}), signed(call("a", "Paris"), "s")];
        let server = Server::script([reply(streams, &parts, "CONTINUATION")]);
        let mut config = llm(&server);
        config.max_retries = 2;
        let (agent, runs) = agent(Arc::new(GeminiProvider::new(config)));
        let error = run(&agent, streams, "Write a book").await.unwrap_err();
        let failure = error.llm_failure().expect("a typed failure");
        assert_eq!(failure.kind, LlmErrorKind::InvalidResponse);
        for word in ["64K", "max_tokens", "CONTINUATION"] {
            assert!(failure.message.contains(word), "{failure}");
        }
        assert_eq!(runs.load(Ordering::SeqCst), 0);
        assert_eq!(server.requests().len(), 1);
    }
}

#[tokio::test]
async fn a_trimmed_history_still_starts_with_the_user() {
    let mut asks = Message::assistant("");
    asks.tool_calls = Some(vec![ToolCall::new("1", "weather", "{}")]);
    let history = [
        Message::user("long ".repeat(400)),
        asks,
        Message::tool("1", "clear"),
        Message::assistant("Clear"),
        Message::user("Thanks"),
    ];
    let trimmed = OptimizerStrategy::Truncate.fit(&history, 100).unwrap();
    assert_eq!(trimmed.len(), 4, "the call is now the first message");
    let server = Server::script([reply(false, &[json!({"text": "ok"})], "STOP")]);
    let provider = GeminiProvider::new(llm(&server));
    provider.chat(&trimmed, None).await.unwrap();
    let body = &server.requests()[0].body;
    let contents = body["contents"].as_array().unwrap();
    let roles: Vec<_> = contents.iter().map(|content| &content["role"]).collect();
    assert_eq!(roles, ["user", "model", "user", "model", "user"]);
}

/// Google's OpenAI-compatible API, and proxies, name the wait in the body too.
#[tokio::test]
async fn the_wait_in_an_error_body_counts_for_both_google_apis() {
    let limited = |quota: &str, delay: &str| {
        let body = json!({"error": {
            "code": 429, "message": "m", "status": "RESOURCE_EXHAUSTED", "details": [
                {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                 "violations": [{"quotaId": quota}]},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay},
            ],
        }});
        let status = "429 Too Many Requests";
        Reply::raw(status, "application/json", [body.to_string()])
    };
    let hour = Some(Duration::from_secs(3600));
    for native in [false, true] {
        for (quota, delay, kind, wait) in [
            ("PerMinute", "3600s", LlmErrorKind::RateLimited, hour),
            ("PerDay", "0.001s", LlmErrorKind::QuotaExceeded, None),
        ] {
            let quota = format!("GenerateRequests{quota}PerProjectPerModel-FreeTier");
            let server = Server::script([limited(&quota, delay)]);
            let mut config = llm(&server);
            config.max_retries = 2;
            let provider: Arc<dyn LlmProvider> = match native {
                true => Arc::new(GeminiProvider::new(config)),
                false => Arc::new(OpenAiProvider::new(config)),
            };
            let error = provider.chat(&[Message::user("Hi")], None).await;
            let error = error.unwrap_err();
            let failure = error.llm_failure().expect("a typed failure");
            assert_eq!((failure.kind, failure.retry_after), (kind, wait));
            assert_eq!(server.requests().len(), 1);
        }
    }
}

/// A turn that began on Google's OpenAI-compatible API goes on here, and back.
#[tokio::test]
async fn a_conversation_moves_between_both_google_apis() {
    let signed_call = json!({
        "id": "a", "type": "function", "function": {"name": "weather", "arguments": "{}"},
        "extra_content": {"google": {"thought_signature": "sig"}},
    });
    let message = json!({"role": "assistant", "content": null, "tool_calls": [signed_call]});
    let server = Server::script([
        Reply::message(message, "tool_calls"),
        reply(false, &[signed(call("b", "Rome"), "sig-2")], "STOP"),
        Reply::text("done"),
    ]);
    let compatible = OpenAiProvider::new(llm(&server));
    let native = GeminiProvider::new(llm(&server));
    let mut messages = vec![Message::user("Weather?")];
    let mut answer = |reply: praisonai::LlmResponse| {
        let id = reply.tool_calls[0].id.clone();
        let mut message = Message::assistant(reply.content);
        message.tool_calls = Some(reply.tool_calls);
        messages.extend([message, Message::tool(id, "clear")]);
        messages.clone()
    };
    let first = compatible.chat(&[Message::user("Weather?")], None).await;
    let conversation = answer(first.unwrap());
    let conversation = answer(native.chat(&conversation, None).await.unwrap());
    compatible.chat(&conversation, None).await.unwrap();

    let requests = server.requests();
    let sent = &requests[1].body["contents"][1]["parts"][0];
    assert_eq!(sent["thoughtSignature"], "sig");
    let sent = &requests[2].body["messages"][3]["tool_calls"][0];
    assert_eq!(
        sent["extra_content"],
        json!({"google": {"thought_signature": "sig-2"}})
    );
}

#[tokio::test]
async fn an_output_schema_goes_with_the_request() {
    let schema = json!({"type": "object", "properties": {"a": {"type": "integer"}}});
    let output = OutputSchema::new("answer", schema.clone());
    let hi = [Message::user("Hi")];
    let server = Server::script([
        reply(false, &[json!({"text": "{\"a\":1}"})], "STOP"),
        reply(
            true,
            &[json!({"text": "{\"a\":"}), json!({"text": "1}"})],
            "STOP",
        ),
    ]);
    let provider = GeminiProvider::new(llm(&server));
    let request = LlmRequest::new(&hi, None).with_output(&output);
    assert!(provider.supports_output_schema(&request));
    let whole = provider.respond(request).await.unwrap();
    assert_eq!(whole.content, "{\"a\":1}");
    let events = provider.respond_events(request).await.unwrap();
    assert_eq!(events.count().await, 3);
    for request in server.requests() {
        assert_eq!(
            request.body,
            json!({
                "contents": [user("Hi")],
                "generationConfig": {"responseFormat": {"text": {
                    "mimeType": "APPLICATION_JSON", "schema": schema,
                }}},
            })
        );
    }
}

/// Before Gemini 3 a schema and tools exclude each other in the API.
#[tokio::test]
async fn an_older_model_with_tools_is_asked_for_the_json_in_words() {
    let output = OutputSchema::new("answer", json!({"type": "object", "required": ["a"]}));
    for (model, native) in [("gemini-2.5-flash", false), ("gemini-3.5-flash", true)] {
        let server = Server::script([reply(false, &[json!({"text": "{\"a\":1}"})], "STOP")]);
        let mut config = llm(&server);
        config.model = model.into();
        let (agent, _) = agent(Arc::new(GeminiProvider::new(config)));
        let answer: (Value, _) = agent.execute_structured("Hi", &output).await.unwrap();
        assert_eq!(answer.0, json!({"a": 1}));
        let body = &server.requests()[0].body;
        let format = &body["generationConfig"]["responseFormat"];
        assert_eq!(!format.is_null(), native, "{model}");
        let system = body["systemInstruction"].to_string();
        assert_eq!(system.contains("JSON Schema"), !native, "{model}");
    }
}
