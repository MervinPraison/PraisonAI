//! Answers that must match a JSON schema.
//!
//! `responses/request.rs` tests which schemas are sent how, and what follows when
//! a server refuses them. What happens to answers that were cut or refused is the
//! same for every API, see `engine_contract/structured.rs`.

use praisonai::OutputSchema;

use super::server::*;
use super::*;

const GOOD: &str = r#"{"city":"Paris","people":2}"#;
const BAD: &str = r#"{"city":"Paris","people":"two"}"#;

fn schema() -> OutputSchema {
    let schema = json!({
        "type": "object",
        "properties": {"city": {"type": "string"}, "people": {"type": "integer"}},
        "required": ["city", "people"],
        "additionalProperties": false,
    });
    OutputSchema::new("city", schema)
}

fn format() -> Value {
    json!({"format": {
        "type": "json_schema", "name": "city", "schema": schema().schema, "strict": true,
    }})
}

#[tokio::test]
async fn a_schema_is_sent_as_the_format_of_the_text() {
    for streams in MODES {
        let server = Mock::script(steps![says(GOOD)]);
        let agent = agent(&server).output_schema(schema()).build().unwrap();
        assert_eq!(turn(&agent, streams, "go").await.unwrap().content, GOOD);
        let mut expected = json!({
            "model": MODEL, "store": false, "instructions": INSTRUCTIONS,
            "input": [user("go")], "text": format(),
        });
        if streams {
            expected["stream"] = json!(true);
        }
        assert_eq!(server.body(0), expected);
    }
}

/// Tools, reasoning and a schema in one run, with an answer to correct.
#[tokio::test]
async fn a_wrong_answer_is_corrected_without_repeating_tools() {
    for streams in MODES {
        let first = [reasoning(1, &[]), call("call_a", "lookup", X)];
        let server = Mock::script(steps![
            answer(first.clone()),
            answer([reasoning(2, &[]), message(1, BAD)]),
            // Commentary would break the JSON.
            answer([
                in_phase("commentary", message(1, "Here it comes.")),
                in_phase("final_answer", message(2, GOOD)),
            ]),
            says(GOOD),
        ]);
        let lookup = lookup();
        let agent = agent(&server)
            .output_schema(schema())
            .tool(Arc::clone(&lookup))
            .build()
            .unwrap();
        let run = turn(&agent, streams, "go").await.unwrap();
        assert_eq!((run.content.as_str(), run.iterations), (GOOD, 3));
        assert_eq!(lookup.runs(), 1);
        for request in &server.requests() {
            assert_eq!(request.body["text"], format());
            assert_eq!(request.body["tools"][0]["strict"], false);
        }
        let input = server.input(2);
        assert_eq!(input[1], back(&first[0]));
        assert_eq!(input[4], assistant(BAD));
        let told = input[5]["content"].as_str().unwrap();
        assert!(told.contains("/people: must be of type integer"), "{told}");

        // The next turn has only the accepted answer.
        turn(&agent, streams, "more").await.unwrap();
        let mut expected = vec![user("go")];
        expected.extend(all_back(&first));
        expected.extend([output("call_a", FOUND), assistant(GOOD), user("more")]);
        assert_eq!(server.input(3), json!(expected));
    }
}

/// Reasoning from after a rejected answer holds only together with that answer,
/// which is not stored.
#[tokio::test]
async fn reasoning_from_after_a_rejected_answer_is_not_stored() {
    for streams in MODES {
        let asks = |n: u32, id: &str| answer([reasoning(n, &[]), call(id, "lookup", X)]);
        let server = Mock::script(steps![
            asks(1, "call_a"),
            says("nope"),
            asks(2, "call_b"),
            says(GOOD),
            says(GOOD),
        ]);
        let agent = agent(&server).output_schema(schema()).tool(lookup());
        let agent = agent.build().unwrap();
        turn(&agent, streams, "go").await.unwrap();
        turn(&agent, streams, "more").await.unwrap();
        let has = |index: usize, what: &str| server.input(index).to_string().contains(what);
        assert!(has(3, "nope") && has(3, "secret-1") && has(3, "secret-2"));
        assert!(has(4, "secret-1") && has(4, "call_b"));
        assert!(!has(4, "nope") && !has(4, "secret-2"));
    }
}
