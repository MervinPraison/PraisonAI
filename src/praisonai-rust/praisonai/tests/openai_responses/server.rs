//! OpenAI's Responses API as a script: a test says what the model gives back as
//! output items, and this renders them whole or as the events of a stream.
//!
//! Shapes are those of `openai/types/responses` in OpenAI's Python SDK.

use std::collections::VecDeque;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use super::support::{
    anthropic_problem, conversation_problem, End, Reply, Request, Server, USAGE_IN, USAGE_OUT,
};

// --- the server --------------------------------------------------------------

/// Makes the reply once it is known whether the request asked for a stream.
pub type Step = Box<dyn FnOnce(&Request) -> Reply + Send>;

impl From<Answer> for Step {
    fn from(answer: Answer) -> Self {
        Box::new(move |request| answer.render(request.streams()))
    }
}

impl From<Reply> for Step {
    fn from(reply: Reply) -> Self {
        Box::new(move |_| reply)
    }
}

/// Steps of different kinds in one list.
macro_rules! steps {
    ($($step:expr),* $(,)?) => {
        vec![$(Step::from($step)),*]
    };
}
pub(super) use steps;

/// [`Server`], with the rules of the Responses API for requests to it.
///
/// The server itself takes such a request for Chat Completions and would report
/// it when it is dropped, so it is not, and all requests are checked here.
pub struct Mock {
    server: ManuallyDrop<Server>,
    script: Arc<Mutex<VecDeque<Step>>>,
}

impl Mock {
    pub fn script(steps: Vec<Step>) -> Self {
        let script = Arc::new(Mutex::new(VecDeque::from(steps)));
        let next = Arc::clone(&script);
        let server = Server::answering(move |request| {
            let step = next.lock().unwrap().pop_front();
            match step {
                Some(step) => step(request),
                None => Reply::error("400 Bad Request", "the script has no reply for this"),
            }
        });
        Self::new(server, script)
    }

    pub fn answering(handler: impl Fn(&Request) -> Reply + Send + Sync + 'static) -> Self {
        Self::new(Server::answering(handler), Arc::default())
    }

    fn new(server: Server, script: Arc<Mutex<VecDeque<Step>>>) -> Self {
        let server = ManuallyDrop::new(server);
        Self { server, script }
    }

    /// Go on with these steps.
    pub fn then(&self, steps: Vec<Step>) {
        self.script.lock().unwrap().extend(steps);
    }

    /// The body of request `index`.
    pub fn body(&self, index: usize) -> Value {
        self.requests()[index].body.clone()
    }

    /// The `input` of request `index`.
    pub fn input(&self, index: usize) -> Value {
        self.requests()[index].body["input"].clone()
    }
}

impl Deref for Mock {
    type Target = Server;

    fn deref(&self) -> &Server {
        &self.server
    }
}

impl Drop for Mock {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        for (index, request) in self.requests().iter().enumerate() {
            if let Some(problem) = problem(request) {
                panic!(
                    "a provider would reject request {index}: {problem} in {:#}",
                    request.body
                );
            }
        }
    }
}

// --- what a request may look like ----------------------------------------------

fn problem(request: &Request) -> Option<String> {
    // Our own notes are for nobody else.
    if request.body.to_string().contains("praisonai_") {
        return Some("a key of ours was sent".into());
    }
    let path = request.head.split(' ').nth(1).unwrap_or_default();
    match path {
        "/v1/responses" => responses_problem(&request.body),
        "/v1/messages" => anthropic_problem(request.messages()),
        "/v1/chat/completions" => conversation_problem(request.messages()),
        _ if path.contains(":generatecontent") || path.contains(":streamgeneratecontent") => None,
        _ => Some(format!("unexpected path {path}")),
    }
}

/// The first key that is not in `known`.
fn unknown_key(value: &Value, known: &[&str]) -> Option<String> {
    let mut keys = value.as_object()?.keys();
    let key = keys.find(|key| !known.contains(&key.as_str()))?;
    Some(format!("unexpected key {key:?}"))
}

/// What OpenAI refuses, and what the design of the provider rules out.
pub fn responses_problem(body: &Value) -> Option<String> {
    let known = [
        "model",
        "instructions",
        "input",
        "tools",
        "store",
        "stream",
        "max_output_tokens",
        "reasoning",
        "temperature",
        "text",
    ];
    if let Some(problem) = unknown_key(body, &known) {
        return Some(problem);
    }
    if body["store"] != false {
        return Some("`store` is not false".into());
    }
    let is_text = |value: &Value| value.as_str().is_some_and(|text| !text.trim().is_empty());
    if !is_text(&body["model"]) {
        return Some("no model".into());
    }
    if body.get("instructions").is_some_and(|text| !is_text(text)) {
        return Some("blank instructions".into());
    }
    if let Some(tools) = body.get("tools") {
        let tools = tools.as_array().filter(|tools| !tools.is_empty());
        for tool in tools.into_iter().flatten() {
            let known = ["type", "name", "description", "parameters", "strict"];
            let is_right = unknown_key(tool, &known).is_none()
                && tool["type"] == "function"
                && is_text(&tool["name"])
                && tool["strict"] == false
                && tool["parameters"]["type"] == "object"
                && tool["parameters"]["properties"].is_object();
            if !is_right {
                return Some(format!("malformed tool {tool}"));
            }
        }
        if tools.is_none() {
            return Some("`tools` is not a filled list".into());
        }
    }
    if let Some(text) = body.get("text") {
        let format = &text["format"];
        let known = ["type", "name", "schema", "strict"];
        let is_right = unknown_key(text, &["format"]).is_none()
            && unknown_key(format, &known).is_none()
            && format["type"] == "json_schema"
            && is_text(&format["name"])
            && format["schema"]["type"] == "object"
            && format["strict"].is_boolean();
        if !is_right {
            return Some(format!("malformed `text` {text}"));
        }
    }
    if let Some(reasoning) = body.get("reasoning") {
        if unknown_key(reasoning, &["effort"]).is_some() || !is_text(&reasoning["effort"]) {
            return Some(format!("malformed `reasoning` {reasoning}"));
        }
    }
    input_problem(body["input"].as_array().map_or(&[], Vec::as_slice))
}

fn input_problem(input: &[Value]) -> Option<String> {
    // Instructions with nothing else are the input, as there has to be one.
    let is_system = |item: &Value| item["role"] == "system" && item["content"].is_string();
    if !input.is_empty() && input.iter().all(is_system) {
        return None;
    }
    let mut open: Vec<&str> = Vec::new();
    let mut answering = false;
    for (i, item) in input.iter().enumerate() {
        let wrong = |why: &str| Some(format!("input {i}: {why}: {item}"));
        let text = |name: &str| item[name].as_str().filter(|text| !text.is_empty());
        let kind = match (item["type"].as_str(), item["role"].as_str()) {
            (None | Some("message"), Some(role)) => role,
            (Some(kind), None) => kind,
            _ => return wrong("neither a message nor another item"),
        };
        if answering && !open.is_empty() && kind != "function_call_output" {
            return wrong("comes before all outputs of the calls");
        }
        answering = kind == "function_call_output";
        match kind {
            "user" => {
                if !open.is_empty() {
                    return wrong("a call has no output");
                }
                let known = ["type", "role", "content"];
                let is_part = |part: &Value| match part["type"].as_str() {
                    Some("input_text") => {
                        unknown_key(part, &["type", "text"]).is_none() && part["text"].is_string()
                    }
                    Some("input_image") => {
                        let known = ["type", "image_url", "detail"];
                        unknown_key(part, &known).is_none() && part["image_url"].is_string()
                    }
                    _ => false,
                };
                let is_right = match &item["content"] {
                    Value::Array(parts) => !parts.is_empty() && parts.iter().all(is_part),
                    content => content.is_string(),
                };
                if unknown_key(item, &known).is_some() || !is_right {
                    return wrong("malformed");
                }
            }
            "assistant" => {
                let known = ["type", "role", "content", "phase"];
                let phase = item.get("phase").is_none_or(|phase| {
                    ["commentary", "final_answer"].contains(&phase.as_str().unwrap_or_default())
                });
                if unknown_key(item, &known).is_some() || text("content").is_none() || !phase {
                    return wrong("malformed");
                }
            }
            "function_call" => {
                let known = ["type", "call_id", "name", "arguments"];
                let arguments = serde_json::from_str::<Value>(text("arguments").unwrap_or("-"));
                let Some(id) = text("call_id") else {
                    return wrong("no call_id");
                };
                if unknown_key(item, &known).is_some()
                    || text("name").is_none()
                    || !arguments.is_ok_and(|arguments| arguments.is_object())
                    || open.contains(&id)
                {
                    return wrong("malformed");
                }
                open.push(id);
            }
            "function_call_output" => {
                let known = ["type", "call_id", "output"];
                let id = text("call_id").unwrap_or_default();
                let Some(at) = open.iter().position(|known| *known == id) else {
                    return wrong("answers no open call");
                };
                open.remove(at);
                if unknown_key(item, &known).is_some() || !item["output"].is_string() {
                    return wrong("malformed");
                }
            }
            "reasoning" => {
                let is_right = text("id").is_some()
                    && text("encrypted_content").is_some()
                    && item["summary"].is_array()
                    && item.get("status").is_none();
                if !is_right {
                    return wrong("cannot be used");
                }
                // "... was provided without its required following item"
                let next = input[i..].iter().find(|item| item["type"] != "reasoning");
                let follows = next.is_some_and(|next| {
                    next["type"] == "function_call" || next["role"] == "assistant"
                });
                if !follows {
                    return wrong("nothing of the model follows");
                }
            }
            _ => return wrong("unexpected"),
        }
    }
    if !open.is_empty() {
        return Some(format!("no outputs for {open:?}"));
    }
    match input.last() {
        Some(last) if last["role"] == "user" || last["type"] == "function_call_output" => None,
        last => Some(format!("the last item is {last:?}")),
    }
}

// --- what the model gives back ---------------------------------------------------

/// A message. `n` numbers the items of a conversation, so that IDs differ.
pub fn message(n: u32, text: &str) -> Value {
    json!({
        "id": format!("msg_{n}"), "type": "message", "role": "assistant", "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}],
    })
}

pub fn in_phase(phase: &str, mut message: Value) -> Value {
    message["phase"] = json!(phase);
    message
}

pub fn refusal(n: u32, text: &str) -> Value {
    let mut item = message(n, "");
    item["content"] = json!([{"type": "refusal", "refusal": text}]);
    item
}

/// A tool call. Its `id` differs from its `call_id`, which is the one that counts.
pub fn call(call_id: &str, name: &str, arguments: &str) -> Value {
    json!({
        "id": format!("fc_{call_id}"), "type": "function_call", "status": "completed",
        "call_id": call_id, "name": name, "arguments": arguments,
    })
}

/// Reasoning with one part of a summary for each of `summary`.
pub fn reasoning(n: u32, summary: &[&str]) -> Value {
    let summary = summary.iter();
    let summary: Vec<_> = summary
        .map(|text| json!({"type": "summary_text", "text": text}))
        .collect();
    json!({
        "id": format!("rs_{n}"), "type": "reasoning", "status": "completed",
        "summary": summary, "encrypted_content": format!("secret-{n}"),
    })
}

/// A whole reply of the model.
#[derive(Clone)]
pub struct Answer {
    output: Vec<Value>,
    status: &'static str,
    incomplete: Value,
    error: Value,
    usage: Value,
    hollow: bool,
    unnamed: bool,
    unfinished: bool,
}

pub fn answer(output: impl IntoIterator<Item = Value>) -> Answer {
    Answer {
        output: output.into_iter().collect(),
        status: "completed",
        incomplete: Value::Null,
        error: Value::Null,
        usage: json!({
            "input_tokens": USAGE_IN, "output_tokens": USAGE_OUT,
            "total_tokens": USAGE_IN + USAGE_OUT,
            "input_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 1},
        }),
        hollow: false,
        unnamed: false,
        unfinished: false,
    }
}

/// Just this text.
pub fn says(text: &str) -> Answer {
    answer([message(9, text)])
}

impl Answer {
    /// Cut by the server, for this reason.
    pub fn incomplete(mut self, reason: &str) -> Self {
        self.status = "incomplete";
        self.incomplete = json!({ "reason": reason });
        self
    }

    /// Failed with this code, after whatever output there is.
    pub fn failed(mut self, code: &str, message: &str) -> Self {
        self.status = "failed";
        self.error = json!({"code": code, "message": message});
        self
    }

    pub fn usage(mut self, usage: Value) -> Self {
        self.usage = usage;
        self
    }

    /// As some gateways do: the terminal event has no output.
    pub fn hollow(mut self) -> Self {
        self.hollow = true;
        self
    }

    /// As some gateways do: `data:` lines only, and `[DONE]` at the end.
    pub fn unnamed(mut self) -> Self {
        self.unnamed = true;
        self
    }

    /// The stream ends in good order, but without a terminal event.
    pub fn unfinished(mut self) -> Self {
        self.unfinished = true;
        self
    }

    pub fn body(&self) -> Value {
        json!({
            "id": "resp_1", "object": "response", "created_at": 1, "model": "mock",
            "status": self.status, "error": self.error, "incomplete_details": self.incomplete,
            "output": self.output, "usage": self.usage, "store": false,
            "parallel_tool_calls": true, "tool_choice": "auto", "tools": [],
        })
    }

    pub fn events(&self) -> Vec<Value> {
        let mut started = self.body();
        started["status"] = json!("in_progress");
        started["output"] = json!([]);
        for field in ["usage", "error", "incomplete_details"] {
            started[field] = Value::Null;
        }
        let mut events = vec![
            json!({"type": "response.created", "response": started}),
            json!({"type": "response.in_progress", "response": started}),
        ];
        for (index, item) in self.output.iter().enumerate() {
            events.extend(item_events(index, item));
        }
        if !self.unfinished {
            let mut ended = self.body();
            if self.hollow {
                ended["output"] = json!([]);
            }
            let kind = format!("response.{}", self.status);
            events.push(json!({"type": kind, "response": ended}));
        }
        for (number, event) in events.iter_mut().enumerate() {
            event["sequence_number"] = json!(number);
        }
        events
    }

    pub fn render(&self, streams: bool) -> Reply {
        if !streams {
            return Reply::raw("200 OK", "application/json", [self.body().to_string()]);
        }
        stream(&self.events(), !self.unnamed)
    }

    /// Lose the connection, or stop talking, halfway.
    pub fn cut(self, end: End) -> Step {
        Box::new(move |request| self.render(request.streams()).cut(end))
    }
}

/// An event stream of these, with or without event names.
pub fn stream(events: &[Value], named: bool) -> Reply {
    let mut parts: Vec<String> = events
        .iter()
        .map(|event| match named {
            true => format!(
                "event: {}\ndata: {event}\n\n",
                event["type"].as_str().unwrap()
            ),
            false => format!("data: {event}\n\n"),
        })
        .collect();
    if !named {
        parts.push("data: [DONE]\n\n".into());
    }
    Reply::raw("200 OK", "text/event-stream", parts)
}

/// Two halves of a text.
fn halves(text: &str) -> [&str; 2] {
    let half = text.len() / 2;
    let half = (half..=text.len()).find(|at| text.is_char_boundary(*at));
    let (one, two) = text.split_at(half.unwrap_or(text.len()));
    [one, two]
}

/// What a stream says about one item, from `added` to `done`.
fn item_events(index: usize, item: &Value) -> Vec<Value> {
    let mut events = Vec::new();
    let mut say = |kind: String, more: Value| {
        let mut event = json!({"type": kind, "output_index": index});
        if !kind.starts_with("response.output_item") {
            event["item_id"] = item["id"].clone();
        }
        let more = more.as_object().unwrap().clone();
        event.as_object_mut().unwrap().extend(more);
        events.push(event);
    };
    let mut added = item.clone();
    added["status"] = json!("in_progress");
    // Lists fill up part by part, texts piece by piece.
    for (field, empty) in [
        ("content", json!([])),
        ("summary", json!([])),
        ("arguments", json!("")),
        // "may be incomplete"
        ("encrypted_content", json!("not yet whole")),
    ] {
        if added.get(field).is_some() {
            added[field] = empty;
        }
    }
    say("response.output_item.added".into(), json!({"item": added}));
    for (list, place) in [("summary", "summary_index"), ("content", "content_index")] {
        for (number, part) in item[list].as_array().into_iter().flatten().enumerate() {
            // The names of the part, of its text, and of the field with the text.
            let (part_name, name, field) = match part["type"].as_str().unwrap() {
                "output_text" => ("content_part", "output_text", "text"),
                "refusal" => ("content_part", "refusal", "refusal"),
                "summary_text" => ("reasoning_summary_part", "reasoning_summary_text", "text"),
                "reasoning_text" => ("content_part", "reasoning_text", "text"),
                kind => panic!("no events for {kind}"),
            };
            let whole = part[field].as_str().unwrap();
            let mut empty = part.clone();
            empty[field] = json!("");
            say(
                format!("response.{part_name}.added"),
                json!({place: number, "part": empty}),
            );
            for half in halves(whole) {
                say(
                    format!("response.{name}.delta"),
                    json!({place: number, "delta": half}),
                );
            }
            say(
                format!("response.{name}.done"),
                json!({place: number, field: whole}),
            );
            say(
                format!("response.{part_name}.done"),
                json!({place: number, "part": part}),
            );
        }
    }
    if let Some(arguments) = item["arguments"].as_str() {
        let kind = "response.function_call_arguments";
        for half in halves(arguments) {
            say(format!("{kind}.delta"), json!({"delta": half}));
        }
        let whole = json!({"arguments": arguments, "name": item["name"]});
        say(format!("{kind}.done"), whole);
    }
    say("response.output_item.done".into(), json!({"item": item}));
    events
}

// --- what has to be sent back ------------------------------------------------------

pub fn user(text: &str) -> Value {
    json!({"role": "user", "content": text})
}

pub fn assistant(text: &str) -> Value {
    json!({"role": "assistant", "content": text})
}

pub fn output(call_id: &str, output: &str) -> Value {
    json!({"type": "function_call_output", "call_id": call_id, "output": output})
}

/// An item of an answer in the form in which it goes back.
pub fn back(item: &Value) -> Value {
    let mut item = item.clone();
    let fields = item.as_object_mut().unwrap();
    fields.remove("status");
    match fields["type"].as_str().unwrap() {
        "reasoning" => {}
        "function_call" => {
            fields.remove("id");
        }
        "message" => {
            let mut message = assistant(item["content"][0]["text"].as_str().unwrap());
            if let Some(phase) = item.get("phase") {
                message["phase"] = phase.clone();
            }
            return message;
        }
        kind => panic!("{kind} does not go back"),
    }
    item
}

/// All items of an answer, as they go back.
pub fn all_back<'a>(items: impl IntoIterator<Item = &'a Value>) -> Vec<Value> {
    items.into_iter().map(back).collect()
}
