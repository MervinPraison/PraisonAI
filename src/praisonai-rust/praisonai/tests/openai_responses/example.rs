//! The check that a person runs against OpenAI itself before a release, see
//! `examples/openai_responses_check.rs`. Here it meets the mock.

use super::server::*;
use super::support::{Reply, Request};
use super::*;

#[allow(dead_code)] // its `main`
#[path = "../../examples/openai_responses_check.rs"]
mod check;

/// As OpenAI should answer.
fn right(request: &Request) -> Reply {
    let image = "data:image/png;base64,";
    if request.body.to_string().contains(image) {
        let colours = "Red, then blue.";
        return match request.head.starts_with("post /v1/chat/completions ") {
            true => Reply::text(colours),
            false => says(colours).render(request.streams()),
        };
    }
    if request.head.starts_with("post /v1/chat/completions ") {
        return Reply::text("Drip").finish("length");
    }
    let body = &request.body;
    let input = body["input"].as_array().unwrap();
    let asked = input[0]["content"].as_str().unwrap();
    let weather = call("call_a", "weather", r#"{"city":"Paris"}"#);
    let reply = match input.last().unwrap()["type"] == "function_call_output" {
        true => says("Yes, it is 21 degrees."),
        false if body["max_output_tokens"] == 16 => says("Drip").incomplete("max_output_tokens"),
        false if body.get("text").is_some() => says(r#"{"country":"France"}"#),
        false if body.get("instructions").is_some() => answer([
            reasoning(1, &[]),
            in_phase("commentary", message(1, "I will look.")),
            weather,
        ]),
        false if body.get("tools").is_some() => answer([weather]),
        false if asked.contains("Count") => says("one, two, ... twelve, ... twenty"),
        false => says("Hello!"),
    };
    reply.render(request.streams())
}

#[tokio::test]
async fn the_check_before_a_release_passes_and_can_fail() {
    let server = Mock::answering(right);
    assert_eq!(check::run(llm(&server.base_url)).await, 0);
    assert_eq!(server.request_count(), 12);
    let efforts = [0, 1].map(|index| server.body(index)["reasoning"]["effort"].clone());
    assert_eq!(efforts, [Value::Null, json!("none")]);

    // Each check notices a wrong answer, and a server that refuses.
    let server = Mock::answering(|request| says("Bonjour").render(request.streams()));
    assert_eq!(check::run(llm(&server.base_url)).await, 11);
    let server = Mock::answering(|_| Reply::error("400 Bad Request", "Bad key sk-local-fake"));
    assert_eq!(check::run(llm(&server.base_url)).await, 11);
}
