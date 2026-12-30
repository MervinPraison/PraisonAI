//! Does OpenAI still take what we send, and send what we read? Mostly its Responses
//! API, and for images Chat Completions too.
//! The tests only know a mock of it, so run this once before a release:
//!
//! `OPENAI_API_KEY=... cargo run -p praisonai --example openai_responses_check [model]`
//!
//! It makes 12 small requests, to the cheapest model unless you name another, and
//! prints PASS or FAIL for each check. The exit code is 1 if one of them failed.

use futures::StreamExt;
use praisonai::llm::*;
use praisonai::{Agent, ToolDefinition};
use serde_json::{json, Value};
use std::sync::Arc;

type Checked<T = String> = Result<T, Box<dyn std::error::Error>>;

/// What was seen, as an error if it is not right.
fn expect(is_right: bool, reply: &LlmResponse) -> Checked {
    let calls: Vec<_> = reply.tool_calls.iter().map(ToolCall::arguments).collect();
    let seen = format!("{:?} {calls:?}, {:?}", reply.content, reply.finish_reason);
    is_right.then_some(seen.clone()).ok_or(seen.into())
}

/// Stream a reply. Its pieces have to add up to its text.
async fn stream(config: &LlmConfig, request: LlmRequest<'_>) -> Checked<LlmResponse> {
    let llm = OpenAiResponsesProvider::new(config.clone());
    let mut events = llm.respond_events(request).await?;
    let mut pieces = Vec::new();
    while let Some(event) = events.next().await {
        match event? {
            LlmEvent::TextDelta(piece) => pieces.push(piece),
            LlmEvent::Completed(reply) => {
                let is_right = pieces.concat() == reply.content
                    && (pieces.len() > 1 || reply.content.len() < 50);
                let problem = format!("the text {:?} came as {pieces:?}", reply.content);
                return is_right.then_some(reply).ok_or(problem.into());
            }
            _ => {}
        }
    }
    Err("the stream has no end".into())
}

async fn a_text(config: &LlmConfig) -> Checked {
    let messages = [Message::user("Count from one to twenty, in words.")];
    let reply = stream(config, LlmRequest::new(&messages, None)).await?;
    expect(reply.content.to_lowercase().contains("twelve"), &reply)
}

/// Commentary before a call is not text of the answer. In the next request it
/// goes back, together with the reasoning, and the server checks both.
async fn a_tool_turn(config: &LlmConfig, tools: &[ToolDefinition]) -> Checked {
    let mut messages = vec![
        Message::system("Before you use a tool, say in one sentence what you will do."),
        Message::user("Is it warmer than 20 degrees in Paris now? Say how warm it is."),
    ];
    let reply = stream(config, LlmRequest::new(&messages, Some(tools))).await?;
    let note = reply.tool_calls.first().ok_or("no call")?;
    let note = note.extra_content.clone().unwrap_or_default().to_string();
    if !note.contains("encrypted_content") {
        return Err("the model gave no reasoning that could be sent back: run again".into());
    }
    let calls = reply.tool_calls.iter();
    let results: Vec<_> = calls.map(|c| Message::tool(&c.id, "21 degrees")).collect();
    let mut asks = Message::assistant(reply.content);
    asks.reasoning_content = reply.reasoning_content;
    asks.tool_calls = Some(reply.tool_calls);
    messages.push(asks);
    messages.extend(results);
    let reply = stream(config, LlmRequest::new(&messages, Some(tools))).await?;
    let seen = expect(reply.content.contains("21"), &reply)?;
    let commentary = note.contains("commentary");
    Ok(format!("commentary this time: {commentary}, then {seen}"))
}

/// A PNG of the number 4729, 512 pixels wide. Smaller pictures, and questions about
/// left and right, are hard for the cheapest model.
const PICTURE: &str = "data:image/png;base64,\
    iVBORw0KGgoAAAANSUhEUgAAAgAAAAEAAQAAAADt6/PKAAAAgUlEQVR42u3ZIQ7AIAwF0N7/0mAIydhEw2bo3jek\
    goer+ER7mQAAAAAAAFASiMGMM2YyIwAAqAzMXfE4rq8BAAAAAAAAAAAAAAAAAAB+BFy6pduNRBEFAACKALkNsv5Q\
    AQAAAAAAAAAAAAAAAAAAAB8XUQAA4DhgJwAAAAAAAMoBHWPOjk2wQndxAAAAAElFTkSuQmCC";

/// Show the picture to the model through this provider, and to an agent if asked.
async fn an_image(llm: Arc<dyn LlmProvider>, agent: bool) -> Checked {
    let question = "Which number is in the picture?";
    let picture = ImageInput::url(PICTURE)?;
    let answer = if agent {
        let agent = Agent::new().instructions("Be brief.").llm_provider(llm);
        let agent = agent.build()?;
        agent
            .execute_with_images(question, [picture])
            .await?
            .content
    } else {
        let messages = [Message::user(question).with_images([picture])];
        llm.respond(LlmRequest::new(&messages, None)).await?.content
    };
    let is_right = answer.replace([' ', ','], "").contains("4729");
    is_right.then_some(answer.clone()).ok_or(answer.into())
}

/// Make all checks, and return how many failed.
pub async fn run(config: LlmConfig) -> usize {
    let mut failed = 0;
    let mut show = |name: &str, checked: Checked| {
        let (word, seen) = match checked {
            Ok(seen) => ("PASS", seen),
            Err(error) => ("FAIL", error.to_string()),
        };
        failed += usize::from(word == "FAIL");
        // Errors do not have the key in them. This makes sure.
        let key = config.api_key.iter().filter(|key| !key.is_empty());
        let seen = key.fold(seen, |seen, key| seen.replace(key, "[key]"));
        println!("{word} {name}: {seen}");
    };
    let with = |change: fn(LlmConfig) -> LlmConfig| change(config.clone());
    let tools = [ToolDefinition {
        name: "weather".into(),
        description: "The current temperature in a city".into(),
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    }];
    let schema = json!({"type": "object", "properties": {"country": {"type": "string"}},
                        "required": ["country"], "additionalProperties": false});
    let place = OutputSchema::new("place", schema);

    let hot = Message::user("How warm is it in Paris now? Use the tool.");
    let poem = Message::user("Write a long poem about rain.");
    let paris = Message::user("In which country is the city of Paris?");
    let hello = Message::system("Greet the user with the word hello.");
    type IsRight = fn(&LlmResponse) -> bool;
    let calls: IsRight = |r| r.tool_calls.iter().any(|c| c.arguments().contains("Paris"));
    let is_cut: IsRight = |r| r.finish_reason.as_deref() == Some("length");
    let in_france: IsRight = |r| {
        let answer = serde_json::from_str::<Value>(&r.content).ok();
        answer == Some(json!({"country": "France"}))
    };
    let greets: IsRight = |r| r.content.to_lowercase().contains("hello");
    let no_effort = with(|c| c.reasoning_effort("none"));
    for (name, config, message, is_right) in [
        ("tools at the default effort", with(|c| c), &hot, calls),
        ("tools at effort none", no_effort, &hot, calls),
        ("max_tokens 16", with(|c| c.max_tokens(16)), &poem, is_cut),
        ("max_tokens 5", with(|c| c.max_tokens(5)), &poem, is_cut),
        ("structured answer", with(|c| c), &paris, in_france),
        ("system message alone", with(|c| c), &hello, greets),
    ] {
        let messages = std::slice::from_ref(message);
        let mut request = LlmRequest::new(messages, name.starts_with("tools").then_some(&tools));
        if name == "structured answer" {
            request = request.with_output(&place);
        }
        // This API takes no limit below 16: `provider_for` has to know that.
        let reply = match config.max_tokens {
            Some(..16) => provider_for(config).respond(request).await,
            _ => OpenAiResponsesProvider::new(config).respond(request).await,
        };
        let checked = reply.map_err(Into::into);
        let checked = checked.and_then(|reply| expect(is_right(&reply), &reply));
        show(name, checked);
    }
    show("streamed text", a_text(&config).await);
    let config = with(|c| c.reasoning_effort("high"));
    let turn = a_tool_turn(&config, &tools).await;
    show("streamed commentary, reasoning sent back", turn);
    let responses = Arc::new(OpenAiResponsesProvider::new(with(|c| c)));
    let chat = Arc::new(OpenAiProvider::new(with(|c| c)));
    show("an image", an_image(responses.clone(), false).await);
    show("an image to an agent", an_image(responses, true).await);
    show("an image to Chat Completions", an_image(chat, false).await);
    failed
}

#[tokio::main]
async fn main() {
    // Not `expect`, which would show a key that is not valid Unicode.
    let Ok(key) = std::env::var("OPENAI_API_KEY") else {
        eprintln!("OPENAI_API_KEY is not set");
        std::process::exit(2);
    };
    let model = std::env::args().nth(1).unwrap_or("gpt-6-luna".into());
    let is_other = std::env::var_os("OPENAI_BASE_URL").is_some();
    println!("Checking {model} with 12 requests (OPENAI_BASE_URL is set: {is_other})");
    // Without retries, so that it stays at that. The limit is for the costs.
    let config = LlmConfig::new(model).api_key(key.trim()).max_tokens(3000);
    let failed = run(config.max_retries(0)).await;
    println!("{failed} failed");
    std::process::exit(i32::from(failed > 0));
}
