//! A scriptable OpenAI-compatible server on 127.0.0.1, for contract tests.
//!
//! A test says what the *model* does ([`Reply::text`], [`Reply::calls`]) and how
//! the *wire* fails ([`Reply::cut`], [`Reply::raw`]); the server renders a reply as
//! JSON or as an event stream, depending on what the request asked for, so one
//! script serves every way of running an agent.
//!
//! It runs on its own runtime, so it outlives and is shared by the runtimes under
//! test. Tests never sleep to synchronise: they await [`Server::arrived`] and
//! [`Server::hung_up`].
//!
//! Every request is checked against the rules providers enforce (see
//! [`conversation_problem`]); a violation fails the test when the server is dropped.

#![allow(dead_code)] // each test binary uses a part of it

use std::collections::VecDeque;
use std::future::Future;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::runtime::Runtime;
use tokio::sync::{watch, Barrier};
use tokio::task::{JoinHandle, JoinSet};

/// Token counts of every reply that does not say otherwise.
pub const USAGE_IN: u32 = 7;
pub const USAGE_OUT: u32 = 3;

/// Only reached when something is broken, so it can be generous.
const PATIENCE: Duration = Duration::from_secs(20);

/// Fail instead of hanging the test run.
pub async fn soon<T>(what: &str, work: impl Future<Output = T>) -> T {
    match tokio::time::timeout(PATIENCE, work).await {
        Ok(value) => value,
        Err(_) => panic!("{what} did not happen within {PATIENCE:?}"),
    }
}

// --- requests ----------------------------------------------------------------

#[derive(Debug)]
pub struct Request {
    /// Request line and headers, in lower case.
    pub head: String,
    pub body: Value,
    /// Number of the connection it came in on.
    pub connection: usize,
}

impl Request {
    pub fn messages(&self) -> &[Value] {
        self.body["messages"].as_array().map_or(&[], Vec::as_slice)
    }

    pub fn streams(&self) -> bool {
        self.body["stream"] == true
    }

    pub fn last_message(&self) -> &Value {
        self.messages().last().unwrap_or(&Value::Null)
    }

    /// The question this run is about.
    pub fn last_user(&self) -> &str {
        let users = self.with_role("user");
        users.last().copied().unwrap_or_default()
    }

    /// The contents of all messages with this role, in order.
    pub fn with_role(&self, role: &str) -> Vec<&str> {
        self.messages()
            .iter()
            .filter(|message| message["role"] == role)
            .filter_map(|message| message["content"].as_str())
            .collect()
    }
}

/// Text, or a list of text and image parts.
fn is_user_content(content: &Value) -> bool {
    let is_part = |part: &Value| match part["type"].as_str() {
        Some("text") => part["text"].is_string(),
        Some("image_url") => part["image_url"]["url"].is_string(),
        _ => false,
    };
    match content {
        Value::Array(parts) => !parts.is_empty() && parts.iter().all(is_part),
        content => content.is_string(),
    }
}

/// What a provider would reject about this conversation.
pub fn conversation_problem(messages: &[Value]) -> Option<String> {
    let mut open: Vec<&str> = Vec::new();
    for (i, message) in messages.iter().enumerate() {
        let role = message["role"].as_str().unwrap_or("no role");
        if role == "tool" {
            let id = message["tool_call_id"].as_str().unwrap_or_default();
            let Some(at) = open.iter().position(|known| *known == id) else {
                return Some(format!("message {i} answers {id:?}, which is not open"));
            };
            open.remove(at);
            if !message["content"].is_string() {
                return Some(format!("message {i}: a tool result without text"));
            }
            continue;
        }
        if !open.is_empty() {
            return Some(format!("message {i} comes before results for {open:?}"));
        }
        match role {
            "system" if i == 0 => {}
            "user" if is_user_content(&message["content"]) => {}
            "assistant" => {
                let calls = message["tool_calls"].as_array();
                if calls.is_none() && !message["content"].is_string() {
                    return Some(format!("message {i}: neither text nor tool calls"));
                }
                if calls.is_some_and(Vec::is_empty) {
                    return Some(format!("message {i}: an empty tool_calls list"));
                }
                for call in calls.into_iter().flatten() {
                    let arguments = call["function"]["arguments"].as_str().unwrap_or("none");
                    let is_object =
                        serde_json::from_str::<Value>(arguments).is_ok_and(|v| v.is_object());
                    let id = call["id"].as_str().unwrap_or_default();
                    if call["type"] != "function"
                        || call["function"]["name"].as_str().is_none_or(str::is_empty)
                        || !is_object
                        || id.is_empty()
                        || open.contains(&id)
                    {
                        return Some(format!("message {i}: malformed call {call}"));
                    }
                    open.push(id);
                }
            }
            _ => return Some(format!("message {i}: unexpected {message}")),
        }
    }
    if !open.is_empty() {
        return Some(format!("no results for {open:?}"));
    }
    match messages.last().and_then(|message| message["role"].as_str()) {
        Some("user" | "tool") => None,
        last => Some(format!("the last message is from {last:?}")),
    }
}

/// The same for the Messages API of Anthropic.
pub fn anthropic_problem(messages: &[Value]) -> Option<String> {
    let mut open: Vec<&str> = Vec::new();
    for (i, message) in messages.iter().enumerate() {
        let role = if i % 2 == 0 { "user" } else { "assistant" };
        let blocks = message["content"].as_array().map_or(&[][..], Vec::as_slice);
        if message["role"] != role || blocks.is_empty() {
            return Some(format!("message {i} should be from {role} and have blocks"));
        }
        for (at, block) in blocks.iter().enumerate() {
            let id = |name: &str| block[name].as_str().unwrap_or_default();
            match (role, block["type"].as_str().unwrap_or_default()) {
                ("user", "tool_result") => {
                    let id = id("tool_use_id");
                    // Results come first, so all blocks before it are results too.
                    if blocks[..at].iter().any(|b| b["type"] != "tool_result")
                        || !open.contains(&id)
                    {
                        return Some(format!("message {i}: misplaced result {id:?}"));
                    }
                    open.retain(|known| *known != id);
                }
                (_, "text") if !id("text").trim().is_empty() => {}
                ("assistant", "thinking") if !id("signature").is_empty() => {}
                ("assistant", "redacted_thinking") => {}
                ("assistant", "tool_use") if block["input"].is_object() => open.push(id("id")),
                _ => return Some(format!("message {i}: unexpected {block}")),
            }
        }
        if role == "user" && !open.is_empty() {
            return Some(format!("message {i} has no results for {open:?}"));
        }
    }
    messages.len().is_multiple_of(2).then(|| "the last message is not from the user".into())
}

// --- replies -----------------------------------------------------------------

/// What happens to the connection after a reply.
#[derive(Clone, Copy, PartialEq)]
pub enum End {
    KeepAlive,
    Close,
    /// TCP reset, as from a crashed server or a dropped NAT entry.
    Reset,
    /// Nothing more is sent, but the connection stays open.
    Hang,
}

enum Content {
    /// A model reply, rendered as the request asks.
    Model {
        message: Value,
        finish: Value,
        usage: Value,
    },
    /// These bytes, whatever was asked.
    Raw(Vec<Vec<u8>>),
    /// Bytes without end.
    Endless { head: Vec<u8>, block: Vec<u8> },
}

pub struct Reply {
    content: Content,
    headers: String,
    /// Send only the first half of the body, then do this.
    cut: Option<End>,
    end: End,
    pace: Option<Duration>,
    together: Option<Arc<Barrier>>,
}

impl Reply {
    fn new(content: Content) -> Self {
        Self {
            content,
            headers: String::new(),
            cut: None,
            end: End::KeepAlive,
            pace: None,
            together: None,
        }
    }

    pub fn message(message: Value, finish: &str) -> Self {
        Self::new(Content::Model {
            message,
            finish: json!(finish),
            usage: json!({
                "prompt_tokens": USAGE_IN,
                "completion_tokens": USAGE_OUT,
                "total_tokens": USAGE_IN + USAGE_OUT,
            }),
        })
    }

    pub fn text(text: impl AsRef<str>) -> Self {
        Self::message(
            json!({"role": "assistant", "content": text.as_ref()}),
            "stop",
        )
    }

    /// Tool calls as `(id, name, arguments as sent)`. `content` is null, as
    /// OpenAI sends it.
    pub fn calls<'a>(calls: impl IntoIterator<Item = (&'a str, &'a str, &'a str)>) -> Self {
        let calls: Vec<Value> = calls
            .into_iter()
            .map(|(id, name, arguments)| {
                json!({"id": id, "type": "function",
                       "function": {"name": name, "arguments": arguments}})
            })
            .collect();
        Self::message(
            json!({"role": "assistant", "content": null, "tool_calls": calls}),
            "tool_calls",
        )
    }

    pub fn finish(mut self, reason: &str) -> Self {
        if let Content::Model { finish, .. } = &mut self.content {
            *finish = json!(reason);
        }
        self
    }

    pub fn without_usage(mut self) -> Self {
        if let Content::Model { usage, .. } = &mut self.content {
            *usage = Value::Null;
        }
        self
    }

    /// An error answer that asks for a retry in 1 ms, to keep tests fast.
    pub fn error(status: &str, message: &str) -> Self {
        let body = json!({"error": {"message": message, "type": "server_error"}});
        Self::raw(status, "application/json", [body.to_string()]).header("retry-after-ms: 1")
    }

    /// A complete response with this body, in these pieces.
    pub fn raw<T: AsRef<[u8]>>(
        status: &str,
        content_type: &str,
        body: impl IntoIterator<Item = T>,
    ) -> Self {
        let body: Vec<Vec<u8>> = body.into_iter().map(|p| p.as_ref().to_vec()).collect();
        let length: usize = body.iter().map(Vec::len).sum();
        let mut parts = vec![format!(
            "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {length}\r\n"
        )
        .into_bytes()];
        parts.extend(body);
        Self::new(Content::Raw(parts))
    }

    /// An event stream of these `data:` payloads, ended by closing.
    pub fn events<T: AsRef<str>>(data: impl IntoIterator<Item = T>) -> Self {
        let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n";
        let mut parts = vec![head.as_bytes().to_vec()];
        parts.extend(
            data.into_iter()
                .map(|data| format!("data: {}\n\n", data.as_ref()).into_bytes()),
        );
        Self::new(Content::Raw(parts)).then(End::Close)
    }

    /// Repeats `block` until the client gives up.
    pub fn endless(content_type: &str, block: Vec<u8>) -> Self {
        let head =
            format!("HTTP/1.1 200 OK\r\ncontent-type: {content_type}\r\nconnection: close\r\n");
        Self::new(Content::Endless {
            head: head.into_bytes(),
            block,
        })
        .then(End::Close)
    }

    /// Accept the request and do only this.
    pub fn nothing(end: End) -> Self {
        Self::new(Content::Raw(Vec::new())).then(end)
    }

    /// One header line, without the line break.
    pub fn header(mut self, line: &str) -> Self {
        self.headers.push_str(line);
        self.headers.push_str("\r\n");
        self
    }

    pub fn cut(mut self, end: End) -> Self {
        self.cut = Some(end);
        self
    }

    pub fn then(mut self, end: End) -> Self {
        self.end = end;
        self
    }

    /// Wait this long between pieces: a slow server.
    pub fn slowly(mut self, pace: Duration) -> Self {
        self.pace = Some(pace);
        self
    }

    /// Answer only once this many requests are waiting here.
    pub fn together(mut self, barrier: &Arc<Barrier>) -> Self {
        self.together = Some(Arc::clone(barrier));
        self
    }

    /// Head (without its last line break), body pieces, and what follows.
    fn render(self, streams: bool) -> (Vec<Vec<u8>>, End) {
        let mut parts = match self.content {
            Content::Raw(parts) => parts,
            Content::Endless { head, .. } => vec![head],
            Content::Model {
                message,
                finish,
                usage,
            } => {
                let mut body = if streams {
                    stream_body(&message, finish, usage)
                } else {
                    let mut body = json!({
                        "id": "c1", "object": "chat.completion", "model": "mock",
                        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    });
                    if !usage.is_null() {
                        body["usage"] = usage;
                    }
                    vec![body.to_string().into_bytes()]
                };
                let kind = if streams {
                    "text/event-stream"
                } else {
                    "application/json"
                };
                let length: usize = body.iter().map(Vec::len).sum();
                let mut parts = vec![format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: {kind}\r\ncontent-length: {length}\r\n"
                )
                .into_bytes()];
                parts.append(&mut body);
                parts
            }
        };
        if let Some(head) = parts.first_mut() {
            head.extend_from_slice(self.headers.as_bytes());
            head.extend_from_slice(b"\r\n");
        }
        let Some(end) = self.cut else {
            return (parts, self.end);
        };
        if parts.len() == 2 {
            let half = parts[1].len() / 2;
            parts[1].truncate(half);
        } else {
            parts.truncate(1 + (parts.len() - 1) / 2);
        }
        (parts, end)
    }
}

/// The reply as OpenAI streams it: text in pieces, tool arguments in fragments
/// after a first chunk that names the call, usage in a chunk without choices.
fn stream_body(message: &Value, finish: Value, usage: Value) -> Vec<Vec<u8>> {
    let mut chunks = Vec::new();
    let mut push = |delta: Value, finish: Value| {
        chunks.push(json!({
            "id": "c1", "object": "chat.completion.chunk", "model": "mock",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }));
    };
    push(json!({"role": "assistant", "content": ""}), Value::Null);
    for piece in pieces(message["content"].as_str().unwrap_or_default()) {
        push(json!({"content": piece}), Value::Null);
    }
    for piece in pieces(message["reasoning_content"].as_str().unwrap_or_default()) {
        push(json!({"reasoning_content": piece}), Value::Null);
    }
    if let Some(refusal) = message["refusal"].as_str() {
        push(json!({"refusal": refusal}), Value::Null);
    }
    for (index, call) in message["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let mut first = call.clone();
        first["index"] = json!(index);
        first["function"]["arguments"] = json!("");
        push(json!({"tool_calls": [first]}), Value::Null);
        for piece in pieces(call["function"]["arguments"].as_str().unwrap_or_default()) {
            let fragment = json!({"index": index, "function": {"arguments": piece}});
            push(json!({"tool_calls": [fragment]}), Value::Null);
        }
    }
    push(json!({}), finish);
    if !usage.is_null() {
        chunks.push(json!({"id": "c1", "choices": [], "usage": usage}));
    }
    let mut body: Vec<Vec<u8>> = chunks
        .iter()
        .map(|chunk| format!("data: {chunk}\n\n").into_bytes())
        .collect();
    body.push(b"data: [DONE]\n\n".to_vec());
    body
}

/// Split a text in at most four pieces.
fn pieces(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let size = chars.len().div_ceil(4).max(1);
    chars
        .chunks(size)
        .map(|piece| piece.iter().collect())
        .collect()
}

// --- the server ----------------------------------------------------------------

type Handler = dyn Fn(&Request) -> Reply + Send + Sync;

struct Shared {
    handler: Box<Handler>,
    script: Mutex<VecDeque<Reply>>,
    requests: Mutex<Vec<Arc<Request>>>,
    problems: Mutex<Vec<String>>,
    arrived: watch::Sender<usize>,
    hung_up: watch::Sender<usize>,
}

pub struct Server {
    pub base_url: String,
    shared: Arc<Shared>,
    /// Owns the listener and all connections.
    accepting: JoinHandle<()>,
}

fn runtime() -> &'static Runtime {
    static RUNTIME: OnceLock<Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        // An HTTP client reads the root certificates of the system when it is built,
        // which takes it longer than most tests (macOS: 0.25 s). The servers here
        // speak plain HTTP, so give it an empty file. A server comes before its
        // clients, as they need its address.
        std::env::set_var(
            "SSL_CERT_FILE",
            if cfg!(windows) { "NUL" } else { "/dev/null" },
        );
        std::env::remove_var("SSL_CERT_DIR");
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap()
    })
}

impl Server {
    /// Answer every request with what `handler` returns for it.
    pub fn answering(handler: impl Fn(&Request) -> Reply + Send + Sync + 'static) -> Self {
        // Bound with std, so that tests without a runtime can use the server too.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
        let shared = Arc::new(Shared {
            handler: Box::new(handler),
            script: Mutex::default(),
            requests: Mutex::default(),
            problems: Mutex::default(),
            arrived: watch::channel(0).0,
            hung_up: watch::channel(0).0,
        });
        let state = Arc::clone(&shared);
        let accepting = runtime().spawn(async move {
            let listener = TcpListener::from_std(listener).unwrap();
            let mut connections = JoinSet::new();
            while let Ok((stream, _)) = listener.accept().await {
                let number = connections.len() + 1;
                connections.spawn(serve(stream, number, Arc::clone(&state)));
            }
        });
        Self {
            base_url,
            shared,
            accepting,
        }
    }

    /// Answer with these replies, in the order in which requests arrive. One
    /// request too many gets an error that names it and is not retried.
    pub fn script(replies: impl IntoIterator<Item = Reply>) -> Self {
        let server = Self::answering(|_| {
            Reply::error(
                "400 Bad Request",
                "the script has no reply for this request",
            )
        });
        server.then(replies);
        server
    }

    /// Add replies to the script. They come before those of a handler.
    pub fn then(&self, replies: impl IntoIterator<Item = Reply>) {
        self.shared.script.lock().unwrap().extend(replies);
    }

    pub fn requests(&self) -> Vec<Arc<Request>> {
        self.shared.requests.lock().unwrap().clone()
    }

    pub fn request_count(&self) -> usize {
        self.shared.requests.lock().unwrap().len()
    }

    /// Wait until `count` requests have come in.
    pub async fn arrived(&self, count: usize) {
        reached(&self.shared.arrived, count, "a request").await;
    }

    /// Wait until the client has closed `count` connections that were left
    /// hanging by [`End::Hang`].
    pub async fn hung_up(&self, count: usize) {
        reached(&self.shared.hung_up, count, "a closed connection").await;
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.accepting.abort();
        if !std::thread::panicking() {
            let problems = self.shared.problems.lock().unwrap();
            assert!(
                problems.is_empty(),
                "a provider would reject: {problems:#?}"
            );
        }
    }
}

async fn reached(count: &watch::Sender<usize>, wanted: usize, what: &str) {
    let mut count = count.subscribe();
    soon(what, count.wait_for(|now| *now >= wanted))
        .await
        .unwrap();
}

async fn serve(stream: TcpStream, connection: usize, shared: Arc<Shared>) {
    let _ = stream.set_nodelay(true);
    let mut stream = BufReader::new(stream);
    while let Some(request) = read_request(&mut stream, connection).await {
        let problem = if request.head.starts_with("post /v1/messages ") {
            anthropic_problem(request.messages())
        } else if request.body.get("contents").is_some() {
            // Gemini has rules of its own, see `gemini_contract.rs`.
            None
        } else {
            conversation_problem(request.messages())
        };
        if let Some(problem) = problem {
            let problem = format!("{problem} in {:#}", request.body["messages"]);
            shared.problems.lock().unwrap().push(problem);
        }
        let request = Arc::new(request);
        // The log and the script are taken together: reply n is for request n.
        let scripted = {
            let mut requests = shared.requests.lock().unwrap();
            requests.push(Arc::clone(&request));
            shared.script.lock().unwrap().pop_front()
        };
        let reply = scripted.unwrap_or_else(|| (shared.handler)(&request));
        shared.arrived.send_modify(|count| *count += 1);

        if let Some(barrier) = &reply.together {
            barrier.wait().await;
        }
        let pace = reply.pace;
        let block = match &reply.content {
            Content::Endless { block, .. } => Some(block.clone()),
            _ => None,
        };
        let (parts, end) = reply.render(request.streams());
        for part in parts {
            if stream.write_all(&part).await.is_err() {
                // The client gave up already.
                if end == End::Hang {
                    shared.hung_up.send_modify(|count| *count += 1);
                }
                return;
            }
            if let Some(pace) = pace {
                tokio::time::sleep(pace).await;
            }
        }
        if let Some(block) = block {
            while stream.write_all(&block).await.is_ok() {}
        }
        match end {
            End::KeepAlive => {}
            End::Close => return,
            End::Reset => {
                // Windows drops what the client has not read yet.
                tokio::time::sleep(Duration::from_millis(200)).await;
                let _ = stream.get_ref().set_zero_linger();
                return;
            }
            End::Hang => {
                let mut rest = [0; 1];
                while matches!(stream.read(&mut rest).await, Ok(n) if n > 0) {}
                shared.hung_up.send_modify(|count| *count += 1);
                return;
            }
        }
    }
}

/// The next request, or `None` when the client is done with the connection.
async fn read_request(stream: &mut BufReader<TcpStream>, connection: usize) -> Option<Request> {
    let mut head = String::new();
    while !head.ends_with("\r\n\r\n") {
        if stream.read_line(&mut head).await.ok()? == 0 {
            return None;
        }
    }
    let head = head.to_ascii_lowercase();
    let length = head
        .lines()
        .find_map(|line| line.strip_prefix("content-length:"))
        .and_then(|length| length.trim().parse().ok())?;
    let mut body = vec![0; length];
    stream.read_exact(&mut body).await.ok()?;
    Some(Request {
        head,
        body: serde_json::from_slice(&body).ok()?,
        connection,
    })
}
