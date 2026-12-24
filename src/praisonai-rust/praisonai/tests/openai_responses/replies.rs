//! What is made of a reply, over the wire. All ways of sending it must give the
//! same. Every way of cutting it into events is tested in `responses/reply.rs`.

use praisonai::{LlmEvent, LlmProvider, LlmResponse, Message};

use super::server::*;
use super::support::Reply;
use super::*;

/// The final reply of a stream, and the text and calls that came before it.
async fn collect(provider: &OpenAiResponsesProvider) -> Result<(LlmResponse, String, Vec<Value>)> {
    let mut events = provider.chat_events(&[Message::user("Hi")], None).await?;
    let (mut text, mut calls, mut end) = (String::new(), Vec::new(), None);
    while let Some(event) = events.next().await {
        assert!(end.is_none(), "an event after the end");
        match event? {
            LlmEvent::TextDelta(delta) => text.push_str(&delta),
            LlmEvent::ToolCallDelta {
                index,
                id,
                name,
                arguments,
            } => {
                assert!(index <= calls.len(), "a gap before call {index}");
                if index == calls.len() {
                    calls.push(json!({"id": null, "name": null, "arguments": ""}));
                }
                let call = &mut calls[index];
                for (field, new) in [("id", id), ("name", name)] {
                    if let Some(new) = new {
                        assert!(call[field].is_null(), "{field} came twice");
                        call[field] = new.into();
                    }
                }
                let before = call["arguments"].as_str().unwrap();
                call["arguments"] = format!("{before}{arguments}").into();
            }
            LlmEvent::Completed(reply) => end = Some(reply),
            _ => {}
        }
    }
    Ok((end.expect("Completed"), text, calls))
}

fn plain(reply: &LlmResponse) -> Value {
    json!({
        "content": reply.content, "calls": reply.tool_calls, "finish": reply.finish_reason,
        "usage": reply.usage, "reasoning": reply.reasoning_content,
    })
}

/// Read `answer` in every way in which it can come, and return the reply.
async fn read(answer: Answer) -> LlmResponse {
    let whole = {
        let server = Mock::script(steps![answer.clone()]);
        let provider = OpenAiResponsesProvider::new(llm(&server.base_url));
        provider.chat(&[Message::user("Hi")], None).await.unwrap()
    };
    let as_json = Reply::raw("200 OK", "application/json", [answer.body().to_string()]);
    let streams = [
        ("a stream", Step::from(answer.clone())),
        ("no names", answer.clone().unnamed().into()),
        ("an end without output", answer.clone().hollow().into()),
        ("both", answer.clone().hollow().unnamed().into()),
        ("JSON instead of a stream", as_json.into()),
    ];
    for (way, step) in streams {
        let server = Mock::script(vec![step]);
        let provider = OpenAiResponsesProvider::new(llm(&server.base_url));
        let (reply, text, calls) = collect(&provider).await.unwrap();
        assert_eq!(plain(&reply), plain(&whole), "{way}");
        assert_eq!(text, reply.content, "{way}");
        if way == "JSON instead of a stream" {
            // Calls are announced only while they are written, by any provider.
            assert!(calls.is_empty());
            continue;
        }
        let expected = reply.tool_calls.iter();
        let expected: Vec<_> = expected
            .map(|call| json!({"id": call.id, "name": call.name(), "arguments": call.arguments()}))
            .collect();
        assert_eq!(calls, expected, "{way}");
    }
    whole
}

/// One of everything. The form of the note is shared with the request side.
#[tokio::test]
async fn a_reply_is_the_same_however_it_comes() {
    let mut thought = reasoning(1, &["First.", "Then."]);
    thought["content"] = json!([{"type": "reasoning_text", "text": "Raw."}]);
    // Fields that nobody knows yet belong to the item too.
    thought["new_field"] = json!({"a": 1});
    let mut open = reasoning(2, &["Not encrypted."]);
    open.as_object_mut().unwrap().remove("encrypted_content");
    let mut two_parts = in_phase("final_answer", message(2, "Zwölf"));
    let parts = two_parts["content"].as_array_mut().unwrap();
    parts.push(json!({"type": "output_text", "text": " 🐈"}));
    let whole = answer([
        thought.clone(),
        in_phase("commentary", message(1, "Säge.")),
        call("call_a", "lookup", X),
        open.clone(),
        json!({"id": "x_1", "type": "hologram", "status": "completed", "data": [1]}),
        two_parts,
        message(3, "!"),
        call("call_b", "lookup", "{}"),
    ]);
    let whole = whole.usage(json!({"input_tokens": 5, "output_tokens": 2, "total_tokens": 8}));
    let reply = read(whole.clone()).await;

    assert_eq!(reply.content, "Zwölf 🐈!");
    assert_eq!(reply.finish_reason.as_deref(), Some("tool_calls"));
    // The order of summary and raw text within an item is not promised.
    let readable = reply.reasoning_content.unwrap();
    let mut readable: Vec<_> = readable.split("\n\n").collect();
    assert_eq!(readable.split_off(3), ["Säge.", "Not encrypted."]);
    readable.sort_unstable();
    assert_eq!(readable, ["First.", "Raw.", "Then."]);
    let usage = reply.usage.unwrap();
    let usage = [
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.total_tokens,
    ];
    assert_eq!(usage, [5, 2, 8]);

    let [first, second] = &reply.tool_calls[..] else {
        panic!("{:?}", reply.tool_calls);
    };
    // Not the `id` of the item.
    assert_eq!(
        (first.id.as_str(), first.name(), first.arguments()),
        ("call_a", "lookup", X)
    );
    assert_eq!(
        (second.id.as_str(), &second.extra_content),
        ("call_b", &None)
    );
    assert_eq!(
        first.extra_content.as_ref().unwrap()["praisonai_openai"]["items"],
        json!([
            back(&thought),
            {"type": "message", "phase": "commentary", "text": "Säge."},
            {"type": "function_call"},
            // Only for its text: it is not sent.
            back(&open),
            {"type": "message", "length": 11, "phase": "final_answer"},
            {"type": "message", "length": 1},
            {"type": "function_call"},
        ])
    );

    // The plain stream is the text of the answer and nothing else.
    let server = Mock::script(steps![whole]);
    let provider = OpenAiResponsesProvider::new(llm(&server.base_url));
    let hi = [Message::user("Hi")];
    let texts = provider.chat_stream(&hi, None).await.unwrap();
    let texts: Vec<_> = texts.map(|text| text.unwrap()).collect().await;
    assert_eq!(texts.concat(), reply.content);
}

#[tokio::test]
async fn commentary_alone_is_the_answer() {
    let only = in_phase("commentary", message(1, "All I have to say."));
    let reply = read(answer([reasoning(1, &["Hm."]), only])).await;
    assert_eq!(reply.content, "All I have to say.");
    assert_eq!(reply.reasoning_content.as_deref(), Some("Hm."));
    assert_eq!(reply.finish_reason.as_deref(), Some("stop"));
}

/// A caller can store the conversation, and change it. Without one of the calls
/// only the reasoning from before all of them still holds.
#[tokio::test]
async fn a_stored_reply_can_be_sent_back_without_one_of_its_calls() {
    let items = [
        reasoning(1, &["Plan."]),
        in_phase("commentary", message(1, "Looking.")),
        call("call_a", "lookup", X),
        reasoning(2, &[]),
        call("call_b", "lookup", X),
    ];
    let server = Mock::script(steps![answer(items.clone()), says("ok"), says("ok")]);
    let provider = OpenAiResponsesProvider::new(llm(&server.base_url));
    let go = Message::user("go");
    let reply = provider
        .chat(std::slice::from_ref(&go), None)
        .await
        .unwrap();
    let mut asks = Message::assistant(reply.content);
    asks.reasoning_content = reply.reasoning_content;
    asks.tool_calls = Some(reply.tool_calls);
    let outputs = ["call_a", "call_b"].map(|id| Message::tool(id, "ok"));
    let messages = [&[go, asks], &outputs[..]].concat();
    let stored = serde_json::to_string(&messages).unwrap();
    let mut messages: Vec<Message> = serde_json::from_str(&stored).unwrap();
    provider.chat(&messages, None).await.unwrap();
    messages[1].tool_calls.as_mut().unwrap().pop();
    messages.pop();
    provider.chat(&messages, None).await.unwrap();

    let mut all = vec![user("go")];
    all.extend(all_back(&items));
    all.extend(["call_a", "call_b"].map(|id| output(id, "ok")));
    assert_eq!(server.input(1), json!(all));
    let left = [
        user("go"),
        back(&items[0]),
        back(&items[2]),
        output("call_a", "ok"),
    ];
    assert_eq!(server.input(2), json!(left));
}
