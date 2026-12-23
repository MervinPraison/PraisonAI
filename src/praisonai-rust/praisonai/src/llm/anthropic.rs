//! Provider for Claude over Anthropic's own Messages API.

mod schema;

use async_trait::async_trait;
use serde_json::{json, Map, Value};

use super::driver::{Driver, Fallback, StreamReader, Wire};
use super::endpoint::Endpoint;
use super::failure::{failure_from_error, find_error};
use super::http::Service;
use super::reply::{invalid, PartialCall, Reply};
use super::{
    text_of, LlmConfig, LlmEvent, LlmEventStream, LlmProvider, LlmRequest, LlmResponse, Message,
    Role, ToolCall, Usage,
};
use crate::error::{self, LlmErrorKind, LlmFailure};
use crate::tools::ToolDefinition;

/// Claude, over Anthropic's Messages API
///
/// The key is [`LlmConfig::api_key`], else `ANTHROPIC_API_KEY`; the base URL
/// is [`LlmConfig::base_url`], else `ANTHROPIC_BASE_URL`, with or without a
/// final `/v1`. OpenAI's variables are never read. An `anthropic/` prefix is
/// removed from the model name.
///
/// - `max_tokens` is required by the API. Unset, it is 64,000 for a stream and
///   21,333 for a whole reply. Thinking counts towards it.
/// - The last message cannot be a blank one of the user after an answer.
/// - `reasoning_effort` is sent as the API's effort, with adaptive thinking.
/// - The API takes no temperature. One that the caller set is an error, except
///   1, which is what the API uses.
/// - [`LlmRequest::output`] is enforced by the API, apart from `minLength` and
///   `maxLength`. A schema that it cannot enforce is an error.
///
/// Thinking is kept for the next request in [`ToolCall::extra_content`] of the
/// first call of a reply. A conversation has to be stored with it. If something
/// before it changed, such as the instructions or the tools, the API can refuse
/// it; the request is then sent again without that of earlier turns, and if need
/// be without any. That costs one attempt for each request from then on, as the
/// stored conversation is not changed.
///
/// Failures are as for [`OpenAiProvider`](super::OpenAiProvider), and a refusal
/// is always a failure, as what came before it is not to be used.
pub struct AnthropicProvider(Driver<Messages>);

impl AnthropicProvider {
    /// Create a provider with this configuration
    pub fn new(config: LlmConfig) -> Self {
        Self(Driver::new(config))
    }
}

static ANTHROPIC: Service = Service {
    default_base_url: "https://api.anthropic.com",
    base_url_env: &["ANTHROPIC_BASE_URL"],
    key_env: &["ANTHROPIC_API_KEY"],
    key_header: "authorization",
    key_prefix: "Bearer ",
    headers: &[("anthropic-version", "2026-10-21")],
    host: "api.anthropic.com",
};

/// The most that every current model can write.
const MAX_TOKENS_STREAMED: u32 = 64_000;
/// The most that Anthropic's SDKs allow without a stream: ten minutes of
/// writing, which is also our default timeout.
const MAX_TOKENS_WHOLE: u32 = 21_333;

/// The key of ours in [`ToolCall::extra_content`]. A gateway has other names for
/// what it wants back.
pub(super) const EXTRA: &str = "praisonai_anthropic";

/// The `stop_reason` of a reply that does not match the schema, which is rare.
const SCHEMA_FAILED: &str = "schema_enforcement_failed";

/// The Messages API.
struct Messages;

impl Wire for Messages {
    const SERVICE: &'static Service = &ANTHROPIC;

    /// Models up to 4.5 think only with a budget.
    const FALLBACKS: &'static [Fallback] = &[Fallback {
        signs: &["adaptive thinking is not supported"],
        change: |_, body| body.remove("thinking").is_some(),
    }];

    /// Without its earlier thinking the model can still go on.
    const REPAIRS: &'static [Fallback] = &[Fallback {
        signs: &[
            "bound to a different conversation",
            "Invalid `signature` in `thinking` block",
            "blocks in the latest assistant message cannot be modified",
        ],
        change: |_, body| {
            let removed = remove_thinking(body);
            if removed {
                tracing::warn!(
                    "the conversation changed before earlier thinking of the model, so the \
                     request is sent without that thinking"
                );
            }
            removed
        },
    }];

    const SENT_ONCE_MORE: &'static [&'static str] = &[SCHEMA_FAILED];

    type Stream = Answer;

    fn path(config: &LlmConfig, _: bool) -> Vec<String> {
        let base = ANTHROPIC.base_url(config.base_url.as_deref());
        let path = base.split(['?', '#']).next().unwrap_or_default();
        let has_version = path.trim_end_matches('/').ends_with("/v1");
        let version = (!has_version).then(|| "v1".to_string());
        version.into_iter().chain(["messages".into()]).collect()
    }

    fn body(
        config: &LlmConfig,
        request: LlmRequest<'_>,
        endpoint: &Endpoint,
        stream: bool,
    ) -> Result<Value, LlmFailure> {
        let model = without_vendor(&config.model);
        if let (true, Some((provider, _))) = (endpoint.is_official(), model.split_once('/')) {
            return Err(refused(format!(
                "model {model:?} names the provider {provider:?}, but requests go to Anthropic \
                 ({}). Set base_url to a server that offers this model, or use a Claude model",
                endpoint.host()
            )));
        }
        let temperature = config.temperature;
        let is_one = (temperature - 1.0).abs() <= f32::EPSILON;
        if config.has_custom_temperature() && !is_one {
            return Err(refused(format!(
                "the Claude API takes no temperature, and {temperature} was set. Leave it unset"
            )));
        }

        let (system, messages) = conversation(request.messages)?;
        let max_tokens = config.max_tokens.unwrap_or(if stream {
            MAX_TOKENS_STREAMED
        } else {
            MAX_TOKENS_WHOLE
        });
        let mut body = json!({"model": model, "max_tokens": max_tokens});
        // Moved in: `json!` would copy the conversation.
        body["messages"] = messages.into();
        if !system.is_empty() {
            body["system"] = system.into();
        }
        if let Some(tools) = request.tools.filter(|tools| !tools.is_empty()) {
            body["tools"] = tools.iter().map(tool).collect();
        }
        if let Some(effort) = &config.reasoning_effort {
            body["output_config"]["effort"] = json!(effort);
            // Models 4.6 to 4.8 think only when asked. Later ones always do.
            body["thinking"] = json!({"type": "adaptive"});
        }
        if let Some(output) = request.output {
            let schema = schema::for_claude(&output.schema)?;
            body["output_config"]["format"] = json!({"type": "json_schema", "schema": schema});
        }
        if stream {
            body["stream"] = true.into();
        }
        Ok(body)
    }

    fn read(body: &[u8], may_be_empty: bool) -> Result<LlmResponse, LlmFailure> {
        let body: Value = serde_json::from_slice(body)
            .map_err(|e| invalid(format!("the reply is not valid JSON: {e}")))?;
        if let Some(error) = find_error(&body) {
            return Err(failure_from_error(error, None));
        }
        let mut answer = Answer::new(may_be_empty);
        for block in body["content"].as_array().into_iter().flatten() {
            answer.blocks.push(Block::new(None, block));
        }
        answer.add_ending(&body);
        answer.usage.update(&body["usage"]);
        answer.complete()
    }
}

fn refused(message: impl Into<String>) -> LlmFailure {
    LlmFailure::new(LlmErrorKind::InvalidRequest, message)
}

/// The model name without `anthropic/`, in any case, as routing reads it.
fn without_vendor(model: &str) -> &str {
    match model.split_once('/') {
        Some((vendor, name)) if vendor.eq_ignore_ascii_case("anthropic") => name,
        _ => model,
    }
}

// --- the request -------------------------------------------------------------

/// The system prompt, and the turns of the conversation.
fn conversation(messages: &[Message]) -> Result<(String, Vec<Value>), LlmFailure> {
    let mut system = Vec::new();
    let mut turns = Vec::<(&str, Vec<Value>)>::new();
    for message in messages {
        let (role, blocks) = match message.role {
            Role::System => {
                if !message.content.trim().is_empty() {
                    system.push(message.content.as_str());
                }
                continue;
            }
            Role::User => ("user", text_block(&message.content).into_iter().collect()),
            Role::Assistant => ("assistant", assistant_blocks(message)?),
            Role::Tool => ("user", vec![tool_result(message)]),
        };
        // An empty turn is refused, and says nothing.
        if blocks.is_empty() {
            continue;
        }
        match turns.last_mut() {
            Some((last, turn)) if *last == role => {
                if message.role == Role::Tool {
                    // Results have to come before any text.
                    let results = turn.iter().take_while(|b| b["type"] == "tool_result");
                    let at = results.count();
                    turn.splice(at..at, blocks);
                } else {
                    turn.extend(blocks);
                }
            }
            _ => turns.push((role, blocks)),
        }
    }
    if turns.is_empty() {
        return Err(refused("the conversation has no message with content"));
    }
    // Without the blank message the model would go on with its own last answer.
    let last = messages.iter().rfind(|m| m.role != Role::System);
    let asks_nothing = last.is_some_and(|m| m.role == Role::User && m.content.trim().is_empty());
    if asks_nothing && turns.last().is_some_and(|(role, _)| *role == "assistant") {
        return Err(refused("the last message of the user is blank"));
    }
    let turns = turns.into_iter();
    let turns = turns.map(|(role, content)| {
        let mut turn = json!({"role": role});
        turn["content"] = content.into();
        turn
    });
    Ok((system.join("\n\n"), turns.collect()))
}

/// The API refuses blank text.
fn text_block(text: &str) -> Option<Value> {
    (!text.trim().is_empty()).then(|| json!({"type": "text", "text": text}))
}

fn tool_result(message: &Message) -> Value {
    let id = message.tool_call_id.as_deref().unwrap_or_default();
    let mut result = json!({"type": "tool_result", "tool_use_id": wire_id(id)});
    if !message.content.trim().is_empty() {
        result["content"] = json!(message.content);
    }
    result
}

/// Other providers' IDs can have characters that this API refuses. Their codes
/// are sent instead, so that different IDs stay different.
fn wire_id(id: &str) -> String {
    let mut wire = String::with_capacity(id.len());
    for c in id.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
            wire.push(c);
        } else {
            wire.push_str(&format!("_{:x}_", u32::from(c)));
        }
    }
    wire
}

fn tool_use(call: &ToolCall) -> Result<Value, LlmFailure> {
    let arguments = match call.arguments().trim() {
        "" => "{}",
        arguments => arguments,
    };
    let input: Map<String, Value> = serde_json::from_str(arguments).map_err(|_| {
        refused(format!(
            "the arguments of the call {:?} of {:?} are not a JSON object",
            call.id,
            call.name()
        ))
    })?;
    let mut wire = json!({"type": "tool_use", "id": wire_id(&call.id), "name": call.name()});
    wire["input"] = input.into();
    Ok(wire)
}

/// The blocks of an earlier reply, in the order in which they came, as far as
/// [`Answer::complete`] noted it.
fn assistant_blocks(message: &Message) -> Result<Vec<Value>, LlmFailure> {
    let text = message.content.as_str();
    let calls = message.tool_calls.as_deref().unwrap_or_default();
    let uses: Vec<Value> = calls.iter().map(tool_use).collect::<Result<_, _>>()?;
    let noted = (calls.first())
        .and_then(|call| call.extra_content.as_ref()?.get(EXTRA)?.get("content"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        // Whoever changed the reasoning had a reason to. The agent forgets the
        // original then, but a caller with a history of its own may not.
        .filter(|noted| {
            let now = message.reasoning_content.as_deref();
            now.is_none_or(|now| now == readable_thinking(*noted))
        })
        .unwrap_or_default();

    if let Some(blocks) = in_order(noted, text, &uses) {
        return Ok(blocks);
    }
    // The text is not what the model wrote. Only thinking from before it holds.
    let leading = noted.iter().take_while(|block| is_thinking(block));
    let blocks = leading.cloned().chain(text_block(text)).chain(uses);
    Ok(blocks.collect())
}

/// `None` if the text and the calls are not the ones that were noted.
fn in_order(noted: &[Value], text: &str, uses: &[Value]) -> Option<Vec<Value>> {
    let (mut text, mut uses) = (text, uses.iter());
    let mut blocks = Vec::new();
    for block in noted {
        match block["type"].as_str()? {
            "text" => {
                let length = usize::try_from(block["length"].as_u64()?).ok()?;
                let (this, rest) = text.split_at_checked(length)?;
                blocks.extend(text_block(this));
                text = rest;
            }
            "tool_use" => blocks.push(uses.next()?.clone()),
            _ if is_thinking(block) => blocks.push(block.clone()),
            _ => return None,
        }
    }
    (text.is_empty() && uses.next().is_none()).then_some(blocks)
}

fn is_thinking(block: &Value) -> bool {
    matches!(
        block["type"].as_str(),
        Some("thinking" | "redacted_thinking")
    )
}

fn readable_thinking<'a>(blocks: impl IntoIterator<Item = &'a Value>) -> String {
    let texts = blocks.into_iter().filter_map(|b| b["thinking"].as_str());
    let texts: Vec<_> = texts.filter(|text| !text.is_empty()).collect();
    texts.join("\n\n")
}

/// Take the thinking that was noted in the calls of a message out of them.
pub(super) fn forget_thinking<'a>(calls: impl IntoIterator<Item = &'a mut ToolCall>) {
    for call in calls {
        if let Some(Value::Object(extra)) = &mut call.extra_content {
            extra.remove(EXTRA);
            if extra.is_empty() {
                call.extra_content = None;
            }
        }
    }
}

/// Take thinking out of a request: that from before the last words of the user,
/// or if there is none, the rest. The newest was often written after the change
/// that made the older one invalid, and the model needs it to go on with its
/// calls. A part from the middle would leave a gap, which the API refuses too.
fn remove_thinking(body: &mut Map<String, Value>) -> bool {
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return false;
    };
    let has_words = |message: &Value| {
        let mut blocks = message["content"].as_array().into_iter().flatten();
        message["role"] == "user" && blocks.any(|block| block["type"] == "text")
    };
    let turn = messages.iter().rposition(has_words).unwrap_or(0);
    let (earlier, current) = messages.split_at_mut(turn);
    take_thinking(earlier) || take_thinking(current)
}

fn take_thinking(messages: &mut [Value]) -> bool {
    let mut removed = false;
    for message in messages {
        if let Some(blocks) = message.get_mut("content").and_then(Value::as_array_mut) {
            let before = blocks.len();
            blocks.retain(|block| !is_thinking(block));
            removed |= blocks.len() < before;
        }
    }
    removed
}

fn tool(tool: &ToolDefinition) -> Value {
    let mut schema = tool.parameters.as_object().cloned().unwrap_or_default();
    // Required, and often left out by tools without parameters.
    schema.entry("type").or_insert_with(|| "object".into());
    let mut wire = json!({"name": tool.name});
    wire["input_schema"] = schema.into();
    if !tool.description.trim().is_empty() {
        wire["description"] = json!(tool.description);
    }
    wire
}

// --- the reply ---------------------------------------------------------------

/// A reply, whole or as far as it has been streamed.
#[derive(Default)]
struct Answer {
    blocks: Vec<Block>,
    stop_reason: Option<String>,
    stop_details: Value,
    usage: Counts,
    may_be_empty: bool,
    is_over: bool,
}

/// One content block.
struct Block {
    /// Its number in the stream.
    index: Option<u64>,
    data: Value,
    /// The input of a tool as JSON text, which can be cut or wrong.
    input: String,
}

impl Block {
    fn new(index: Option<u64>, data: &Value) -> Self {
        // A stream starts with `{}`, and the input follows. Anything that is not
        // an object is kept, so that the agent refuses the call.
        let input = match &data["input"] {
            Value::Null => String::new(),
            Value::Object(input) if input.is_empty() => String::new(),
            input => input.to_string(),
        };
        Self {
            index,
            input,
            data: data.clone(),
        }
    }

    fn is(&self, kind: &str) -> bool {
        self.data["type"] == kind
    }

    fn field(&self, name: &str) -> Option<String> {
        let text = self.data[name].as_str()?;
        (!text.trim().is_empty()).then(|| text.to_string())
    }

    fn append(&mut self, name: &str, more: &str) {
        match self.data.get_mut(name) {
            Some(Value::String(text)) => text.push_str(more),
            _ => {
                if let Some(data) = self.data.as_object_mut() {
                    data.insert(name.into(), more.into());
                }
            }
        }
    }
}

/// Token counts. Those of a stream are totals, of which later ones replace
/// earlier ones.
#[derive(Default)]
struct Counts {
    input: Option<u64>,
    cache_written: Option<u64>,
    cache_read: Option<u64>,
    output: Option<u64>,
}

impl Counts {
    fn update(&mut self, usage: &Value) {
        for (count, name) in [
            (&mut self.input, "input_tokens"),
            (&mut self.cache_written, "cache_creation_input_tokens"),
            (&mut self.cache_read, "cache_read_input_tokens"),
            (&mut self.output, "output_tokens"),
        ] {
            *count = usage[name].as_u64().or(*count);
        }
    }

    /// `input_tokens` leaves out what was read from or written to the cache.
    /// [`Usage`] has the whole prompt, as OpenAI counts it.
    fn total(&self) -> Option<Usage> {
        self.input.or(self.output)?;
        let sum = |counts: &[Option<u64>]| {
            let sum = (counts.iter().flatten()).fold(0u64, |sum, count| sum.saturating_add(*count));
            u32::try_from(sum).unwrap_or(u32::MAX)
        };
        let input = [self.input, self.cache_written, self.cache_read];
        let (prompt_tokens, completion_tokens) = (sum(&input), sum(&[self.output]));
        Some(Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
        })
    }
}

impl Answer {
    /// `from` has the `stop_reason`, if there is one yet.
    fn add_ending(&mut self, from: &Value) {
        if let Some(reason) = from["stop_reason"].as_str() {
            self.stop_reason = Some(reason.to_string());
            self.stop_details = from["stop_details"].clone();
        }
    }

    fn start_block(&mut self, event: &Value) -> Option<LlmEvent> {
        let block = Block::new(event["index"].as_u64(), &event["content_block"]);
        let started = if block.is("tool_use") {
            Some(LlmEvent::ToolCallDelta {
                index: self.blocks.iter().filter(|b| b.is("tool_use")).count(),
                id: block.field("id"),
                name: block.field("name"),
                arguments: block.input.clone(),
            })
        } else if block.is("text") {
            let text = block.data["text"].as_str().filter(|text| !text.is_empty());
            text.map(|text| LlmEvent::TextDelta(text.to_string()))
        } else {
            None
        };
        self.blocks.push(block);
        started
    }

    fn extend_block(&mut self, event: &Value) -> Option<LlmEvent> {
        let index = event["index"].as_u64();
        let at = self.blocks.iter().rposition(|b| b.index == index)?;
        let calls_before = self.blocks[..at].iter().filter(|b| b.is("tool_use"));
        let call = calls_before.count();
        let block = &mut self.blocks[at];
        let delta = &event["delta"];
        let more = |name: &str| delta[name].as_str().filter(|text| !text.is_empty());
        match delta["type"].as_str()? {
            "text_delta" if block.is("text") => {
                let text = more("text")?;
                block.append("text", text);
                Some(LlmEvent::TextDelta(text.to_string()))
            }
            "input_json_delta" if block.is("tool_use") => {
                let arguments = more("partial_json")?;
                block.input.push_str(arguments);
                Some(LlmEvent::ToolCallDelta {
                    index: call,
                    id: None,
                    name: None,
                    arguments: arguments.to_string(),
                })
            }
            "thinking_delta" if block.is("thinking") => {
                block.append("thinking", more("thinking")?);
                None
            }
            "signature_delta" if block.is("thinking") => {
                block.data["signature"] = more("signature")?.into();
                None
            }
            _ => None,
        }
    }
}

impl StreamReader for Answer {
    fn new(may_be_empty: bool) -> Self {
        Self {
            may_be_empty,
            ..Default::default()
        }
    }

    fn apply(&mut self, event: &Value) -> Result<Vec<LlmEvent>, LlmFailure> {
        let new = match event["type"].as_str() {
            Some("message_start") => {
                self.usage.update(&event["message"]["usage"]);
                None
            }
            Some("content_block_start") => self.start_block(event),
            Some("content_block_delta") => self.extend_block(event),
            Some("message_delta") => {
                self.add_ending(&event["delta"]);
                self.usage.update(&event["usage"]);
                None
            }
            Some("message_stop") => {
                self.is_over = true;
                None
            }
            // `ping`, `content_block_stop`, and events that are yet to be invented.
            _ => match find_error(event) {
                Some(error) => return Err(failure_from_error(error, None)),
                None => None,
            },
        };
        Ok(new.into_iter().collect())
    }

    fn is_done(&self) -> bool {
        self.is_over || self.stop_reason.is_some()
    }

    fn is_over(&self) -> bool {
        self.is_over
    }

    fn complete(&mut self) -> Result<LlmResponse, LlmFailure> {
        let answer = std::mem::take(self);
        let reason = answer.stop_reason.as_deref();
        match reason {
            Some("refusal") => return Err(refusal(&answer.stop_details)),
            Some(SCHEMA_FAILED) => {
                let mut failure = invalid("the model did not keep to the schema");
                failure.code = Some(SCHEMA_FAILED.into());
                return Err(failure);
            }
            // Only for tools that run at Anthropic, which are never offered.
            Some("pause_turn") => {
                return Err(invalid(
                    "the reply was paused for tools of the server, which are not supported",
                ))
            }
            _ => {}
        }

        let mut reply = Reply {
            usage: answer.usage.total(),
            may_be_empty: answer.may_be_empty,
            reasoning: readable_thinking(answer.blocks.iter().map(|block| &block.data)),
            ..Default::default()
        };
        // Thinking as it came, and the places of the rest.
        let mut noted = Vec::new();
        for block in answer.blocks {
            match block.data["type"].as_str() {
                Some("text") => {
                    let text = block.data["text"].as_str().unwrap_or_default();
                    noted.push(json!({"type": "text", "length": text.len()}));
                    reply.content.push_str(text);
                }
                Some("tool_use") => {
                    noted.push(json!({"type": "tool_use"}));
                    reply.calls.push(PartialCall {
                        id: block.field("id"),
                        name: block.field("name"),
                        arguments: block.input,
                        ..Default::default()
                    });
                }
                Some("redacted_thinking") => noted.push(block.data),
                // Without a signature it would be refused.
                Some("thinking") if block.field("signature").is_some() => noted.push(block.data),
                _ => {}
            }
        }
        if let (Some(call), true) = (reply.calls.first_mut(), noted.iter().any(is_thinking)) {
            call.extra_content = Some(json!({ EXTRA: { "content": noted } }));
        }

        let calls = !reply.calls.is_empty();
        reply.finish_reason = match reason {
            Some("tool_use") => Some("tool_calls".into()),
            // Calls can be incomplete after any other reason. This keeps them
            // from being run.
            _ if calls => Some("length".into()),
            Some("end_turn" | "stop_sequence") => Some("stop".into()),
            Some("max_tokens" | "model_context_window_exceeded") => Some("length".into()),
            other => other.map(str::to_string),
        };
        reply.finish()
    }
}

fn refusal(details: &Value) -> LlmFailure {
    let text = |name: &str| details[name].as_str().filter(|text| !text.is_empty());
    let message = text("explanation").unwrap_or("the model refused to answer");
    let mut failure = LlmFailure::new(LlmErrorKind::Refusal, message);
    failure.code = text("category").map(str::to_string);
    failure
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    async fn chat(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> error::Result<LlmResponse> {
        self.respond(LlmRequest::new(messages, tools)).await
    }

    /// The text of [`chat_events`](LlmProvider::chat_events), piece by piece.
    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> error::Result<Box<dyn futures::Stream<Item = error::Result<String>> + Send + Unpin>> {
        Ok(text_of(self.chat_events(messages, tools).await?))
    }

    async fn chat_events(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> error::Result<LlmEventStream> {
        self.respond_events(LlmRequest::new(messages, tools)).await
    }

    async fn respond(&self, request: LlmRequest<'_>) -> error::Result<LlmResponse> {
        self.0.respond(request).await
    }

    /// Returns once the first event has arrived. Failures before that point
    /// are retried and returned here; later ones end the stream with an error.
    async fn respond_events(&self, request: LlmRequest<'_>) -> error::Result<LlmEventStream> {
        self.0.respond_events(request).await
    }

    /// Not for schemas with keywords that Claude does not hold to.
    fn supports_output_schema(&self, request: &LlmRequest<'_>) -> bool {
        (request.output).is_none_or(|output| schema::for_claude(&output.schema).is_ok())
    }

    fn model(&self) -> &str {
        &self.0.config.model
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_server::{Reply as Answered, TestServer};
    use super::super::OutputSchema;
    use super::*;
    use crate::error::Error;
    use futures::StreamExt;
    use std::time::{Duration, Instant};
    use LlmErrorKind::*;

    fn config(base_url: &str) -> LlmConfig {
        LlmConfig::new("anthropic/claude-opus-5-6")
            .api_key("sk-ant-secret")
            .base_url(base_url)
            .timeout(Duration::from_secs(5))
            .stream_idle_timeout(Duration::from_secs(5))
    }

    const OFFICIAL: &str = "https://api.anthropic.com";

    fn prepare(config: LlmConfig, request: LlmRequest<'_>, stream: bool) -> (String, Value) {
        let path = Messages::path(&config, stream).join("/");
        let provider = AnthropicProvider::new(config);
        let call = provider.0.prepare(request, stream);
        (path, call.unwrap().body().unwrap())
    }

    /// The turns that are sent for these messages.
    fn turns(messages: &[Message]) -> Value {
        let request = LlmRequest::new(messages, None);
        prepare(config(OFFICIAL), request, false).1["messages"].take()
    }

    fn refusal_of(config: LlmConfig, messages: &[Message]) -> String {
        let provider = AnthropicProvider::new(config);
        let result = (provider.0.prepare(LlmRequest::new(messages, None), false))
            .and_then(|call| call.body());
        let failure = result.err().expect("should be refused");
        assert_eq!(failure.kind, InvalidRequest);
        failure.message
    }

    fn read(body: Value) -> Result<LlmResponse, LlmFailure> {
        Messages::read(body.to_string().as_bytes(), false)
    }

    fn reply(content: Value, stop_reason: &str) -> Value {
        json!({"type": "message", "role": "assistant", "content": content,
               "stop_reason": stop_reason, "usage": {"input_tokens": 5, "output_tokens": 2}})
    }

    fn call(id: &str, name: &str, input: Value) -> Value {
        json!({"type": "tool_use", "id": id, "name": name, "input": input})
    }

    fn text(text: &str) -> Value {
        json!({"type": "text", "text": text})
    }

    fn thinking(text: &str, signature: &str) -> Value {
        json!({"type": "thinking", "thinking": text, "signature": signature})
    }

    /// The reply as the agent keeps it.
    fn kept(reply: LlmResponse) -> Message {
        let mut message = Message::assistant(reply.content);
        message.tool_calls = Some(reply.tool_calls);
        message.reasoning_content = reply.reasoning_content;
        message
    }

    fn event(data: Value) -> String {
        format!(
            "event: {}\ndata: {data}\n\n",
            data["type"].as_str().unwrap()
        )
    }

    fn block(index: u32, start: Value, deltas: &[Value]) -> String {
        let mut events =
            event(json!({"type": "content_block_start", "index": index, "content_block": start}));
        for delta in deltas {
            events +=
                &event(json!({"type": "content_block_delta", "index": index, "delta": delta}));
        }
        events + &event(json!({"type": "content_block_stop", "index": index}))
    }

    fn start() -> String {
        event(json!({"type": "message_start", "message": {
            "content": [], "stop_reason": null,
            "usage": {"input_tokens": 5, "cache_read_input_tokens": 100, "output_tokens": 1}}}))
    }

    fn end(reason: &str) -> String {
        event(
            json!({"type": "message_delta", "delta": {"stop_reason": reason},
                     "usage": {"output_tokens": 9}}),
        ) + &event(json!({"type": "message_stop"}))
    }

    fn typed(error: Error) -> LlmFailure {
        error.llm_failure().expect("a typed failure").clone()
    }

    /// All events, and the failure if there was one.
    async fn stream(config: LlmConfig) -> (Vec<LlmEvent>, Option<LlmFailure>) {
        let provider = AnthropicProvider::new(config);
        let mut seen = Vec::new();
        let mut events = match provider.chat_events(&[Message::user("Hi")], None).await {
            Ok(events) => events,
            Err(error) => return (seen, Some(typed(error))),
        };
        while let Some(event) = events.next().await {
            match event {
                Ok(event) => seen.push(event),
                Err(error) => return (seen, Some(typed(error))),
            }
        }
        (seen, None)
    }

    async fn chat(config: LlmConfig) -> Result<LlmResponse, LlmFailure> {
        let provider = AnthropicProvider::new(config);
        let reply = provider.chat(&[Message::user("Hi")], None).await;
        reply.map_err(typed)
    }

    #[test]
    fn the_request_is_exactly_this() {
        let tools = [
            ToolDefinition {
                name: "f".into(),
                description: "does f".into(),
                parameters: json!({"type": "object", "properties": {"a": {"type": "integer"}}}),
            },
            ToolDefinition {
                name: "g".into(),
                description: String::new(),
                parameters: json!({}),
            },
        ];
        let messages = [
            Message::system("One"),
            Message::system(" "),
            Message::user("Hi"),
            Message::system("Two"),
        ];
        let mut config = config(OFFICIAL).max_tokens(100);
        config.reasoning_effort = Some("low".into());
        let schema = json!({"type": "object", "properties": {"x": {"type": "string"}}});
        let output = OutputSchema {
            name: "answer".into(),
            schema,
        };
        let request = LlmRequest::new(&messages, Some(&tools)).with_output(&output);
        let (path, body) = prepare(config, request, true);
        assert_eq!(path, "v1/messages");
        let expected = json!({
            "model": "claude-opus-5-6",
            "max_tokens": 100,
            "system": "One\n\nTwo",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
            "tools": [
                {"name": "f", "description": "does f", "input_schema":
                    {"type": "object", "properties": {"a": {"type": "integer"}}}},
                {"name": "g", "input_schema": {"type": "object"}},
            ],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema":
                {"type": "object", "properties": {"x": {"type": "string"}},
                 "additionalProperties": false}}},
            "stream": true,
        });
        assert_eq!(body, expected);
    }

    #[test]
    fn unset_options_are_left_out_and_max_tokens_has_a_default() {
        let messages = [Message::user("Hi")];
        for (stream, max_tokens) in [(false, 21_333), (true, 64_000)] {
            let request = LlmRequest::new(&messages, Some(&[]));
            let (path, body) = prepare(config("http://x.test/api/v1/"), request, stream);
            assert_eq!(path, "messages");
            let mut expected = json!({"model": "claude-opus-5-6", "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": [text("Hi")]}]});
            if stream {
                expected["stream"] = json!(true);
            }
            assert_eq!(body, expected);
        }
    }

    #[test]
    fn a_temperature_is_refused_unless_it_changes_nothing() {
        let hi = [Message::user("Hi")];
        for temperature in [0.0, 0.7, 1.5] {
            let message = refusal_of(config(OFFICIAL).temperature(temperature), &hi);
            assert!(message.contains("temperature"), "{message}");
        }
        let request = LlmRequest::new(&hi, None);
        let (_, body) = prepare(config(OFFICIAL).temperature(1.0), request, false);
        assert_eq!(body.get("temperature"), None);
    }

    #[test]
    fn requests_that_cannot_work_fail_early() {
        let hi = [Message::user("Hi")];
        let mut other = config(OFFICIAL);
        other.model = "openai/gpt-6-luna".into();
        assert!(refusal_of(other, &hi).contains("base_url"));
        let empty = [Message::system("s"), Message::user(" ")];
        assert!(refusal_of(config(OFFICIAL), &empty).contains("no message"));
        let blank = [
            Message::user("a"),
            Message::assistant("b"),
            Message::user(" "),
        ];
        assert!(refusal_of(config(OFFICIAL), &blank).contains("blank"));

        let provider = AnthropicProvider::new(config(OFFICIAL));
        let schema = json!({"type": "object", "properties": {"n": {"minimum": 0}}});
        let output = OutputSchema {
            name: "n".into(),
            schema,
        };
        let request = LlmRequest::new(&hi, None).with_output(&output);
        let failure = (provider.0.prepare(request, false))
            .and_then(|call| call.body())
            .err()
            .unwrap();
        assert_eq!(failure.kind, InvalidRequest);
        assert!(failure.message.contains("#/properties/n/minimum"));
    }

    #[test]
    fn the_prefix_is_removed_in_any_case() {
        for (name, sent) in [
            ("Anthropic/claude-opus-5-6", "claude-opus-5-6"),
            ("claude-opus-5-6", "claude-opus-5-6"),
            ("ANTHROPIC/a/b", "a/b"),
            ("other/anthropic/c", "other/anthropic/c"),
        ] {
            assert_eq!(without_vendor(name), sent);
        }
    }

    #[tokio::test]
    async fn only_anthropics_own_key_is_named_when_there_is_none() {
        let failure = chat(config(OFFICIAL).api_key(" ")).await.unwrap_err();
        assert_eq!(failure.kind, Authentication);
        assert!(failure.message.contains("ANTHROPIC_API_KEY not set"));
        assert_eq!(ANTHROPIC.key_env, ["ANTHROPIC_API_KEY"]);
        assert_eq!(ANTHROPIC.base_url_env, ["ANTHROPIC_BASE_URL"]);
    }

    #[test]
    fn results_of_tools_come_first_in_one_user_turn() {
        let mut asks = Message::assistant("");
        asks.tool_calls = Some(vec![
            ToolCall::new("a.1", "f", "{\"x\":1}"),
            ToolCall::new("b", "g", " "),
        ]);
        // State of another provider, which is none of Anthropic's business.
        asks.tool_calls.as_mut().unwrap()[0].extra_content =
            Some(json!({"google": {"thought_signature": "s"}}));
        asks.reasoning_content = Some("theirs".into());
        let messages = [
            Message::user("one"),
            Message::user("two"),
            asks,
            Message::tool("a.1", "ok"),
            Message::user("and"),
            Message::tool("b", ""),
            Message::assistant(" "),
        ];
        let expected = json!([
            {"role": "user", "content": [text("one"), text("two")]},
            {"role": "assistant", "content":
                [call("a_2e_1", "f", json!({"x": 1})), call("b", "g", json!({}))]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a_2e_1", "content": "ok"},
                {"type": "tool_result", "tool_use_id": "b"},
                text("and"),
            ]},
        ]);
        assert_eq!(turns(&messages), expected);

        let mut broken = Message::assistant("");
        broken.tool_calls = Some(vec![ToolCall::new("a", "f", "{\"x\"")]);
        let message = refusal_of(config(OFFICIAL), &[Message::user("Hi"), broken]);
        assert!(message.contains("not a JSON object"), "{message}");
    }

    #[test]
    fn thinking_comes_back_as_it_was_and_where_it_was() {
        let content = json!([
            thinking("a", "s1"),
            {"type": "redacted_thinking", "data": "x"},
            text("Hé"),
            thinking("", "s2"),
            call("c1", "f", json!({})),
            text("llo"),
            call("c2", "g", json!({"a": [1]})),
        ]);
        let answer = read(reply(content.clone(), "tool_use")).unwrap();
        assert_eq!(answer.content, "Héllo");
        assert_eq!(answer.reasoning_content.as_deref(), Some("a"));
        assert_eq!(answer.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(answer.tool_calls[1].extra_content, None);
        let message = kept(answer);
        // It survives being stored.
        let stored: Message =
            serde_json::from_value(serde_json::to_value(&message).unwrap()).unwrap();
        assert_eq!(turns(&[Message::user("Hi"), stored])[1]["content"], content);

        // A hook shortened the text: what came before it still holds.
        let mut shortened = message.clone();
        shortened.content = "H".into();
        let sent = turns(&[Message::user("Hi"), shortened]);
        let expected = json!([content[0], content[1], text("H"), content[4], content[6]]);
        assert_eq!(sent[1]["content"], expected);

        // A hook took something out of the reasoning.
        let mut redacted = message;
        redacted.reasoning_content = Some("[redacted]".into());
        let sent = turns(&[Message::user("Hi"), redacted]);
        let expected = json!([text("Héllo"), content[4], content[6]]);
        assert_eq!(sent[1]["content"], expected);
    }

    #[test]
    fn foreign_or_damaged_state_sends_nothing_unexpected() {
        for noted in [
            json!("x"),
            json!([{"type": "text", "length": 1}, {"type": "tool_use"}]),
            json!([{"type": "image"}, thinking("a", "s")]),
            json!([{"type": "tool_use"}, {"type": "tool_use"}, {"no": "type"}]),
        ] {
            let mut message = Message::assistant("é");
            let mut asks = ToolCall::new("c", "f", "{}");
            asks.extra_content = Some(json!({EXTRA: {"content": noted}}));
            message.tool_calls = Some(vec![asks]);
            let sent = turns(&[Message::user("Hi"), message]);
            let expected = json!([text("é"), call("c", "f", json!({}))]);
            assert_eq!(sent[1]["content"], expected);
        }
        // No signature, so it could not be sent.
        let content = json!([{"type": "thinking", "thinking": "a"}, call("c", "f", json!({}))]);
        let answer = read(reply(content, "tool_use")).unwrap();
        assert_eq!(answer.tool_calls[0].extra_content, None);
    }

    #[test]
    fn stop_reasons_are_those_that_the_agent_knows() {
        for (reason, known) in [
            ("end_turn", "stop"),
            ("stop_sequence", "stop"),
            ("max_tokens", "length"),
            ("model_context_window_exceeded", "length"),
            ("brand_new", "brand_new"),
        ] {
            let answer = read(reply(json!([text("a")]), reason)).unwrap();
            assert_eq!(answer.finish_reason.as_deref(), Some(known));
            // The agent runs no tool of a reply that was cut.
            let asks = json!([text("a"), call("c", "f", json!({}))]);
            let answer = read(reply(asks, reason)).unwrap();
            assert_eq!(answer.finish_reason.as_deref(), Some("length"), "{reason}");
        }
        for reason in ["pause_turn", "schema_enforcement_failed"] {
            let failure = read(reply(json!([text("a")]), reason)).unwrap_err();
            assert_eq!(failure.kind, InvalidResponse);
        }
        let mut refused = reply(json!([text("Sure, ")]), "refusal");
        assert_eq!(read(refused.clone()).unwrap_err().kind, Refusal);
        refused["stop_details"] = json!({"category": "cyber", "explanation": "No."});
        let failure = read(refused).unwrap_err();
        assert_eq!(failure.message, "No.");
        assert_eq!(failure.code.as_deref(), Some("cyber"));
    }

    #[test]
    fn usage_counts_the_whole_prompt() {
        let mut body = reply(json!([text("a")]), "end_turn");
        body["usage"] = json!({"input_tokens": 5, "cache_creation_input_tokens": 20,
                               "cache_read_input_tokens": 300, "output_tokens": 2});
        let usage = read(body.clone()).unwrap().usage.unwrap();
        assert_eq!((usage.prompt_tokens, usage.total_tokens), (325, 327));
        body["usage"] = Value::Null;
        assert!(read(body).unwrap().usage.is_none());
    }

    #[test]
    fn replies_that_are_none_are_invalid() {
        for body in [json!([]), json!({}), reply(json!([]), "end_turn")] {
            assert_eq!(read(body).unwrap_err().kind, InvalidResponse);
        }
        let error = json!({"type": "error", "error": {"type": "overloaded_error"}});
        assert_eq!(read(error).unwrap_err().kind, Server);
    }

    #[tokio::test]
    async fn a_stream_gives_every_part_and_ends_at_message_stop() {
        let json = |part: &str| json!({"type": "input_json_delta", "partial_json": part});
        let wire = [
            start(),
            event(json!({"type": "ping"})),
            block(
                0,
                json!({"type": "thinking", "thinking": "", "signature": ""}),
                &[
                    json!({"type": "thinking_delta", "thinking": "h"}),
                    json!({"type": "thinking_delta", "thinking": "m"}),
                    json!({"type": "signature_delta", "signature": "s1"}),
                ],
            ),
            event(json!({"type": "from_the_future", "index": 0})),
            block(
                1,
                text(""),
                &[
                    json!({"type": "text_delta", "text": "Hé"}),
                    json!({"type": "future_delta", "text": "?"}),
                    json!({"type": "text_delta", "text": "llo"}),
                ],
            ),
            block(2, json!({"type": "future_block"}), &[]),
            block(
                3,
                call("c1", "f", json!({})),
                &[json(""), json("{\"a\""), json(":1}")],
            ),
            block(4, call("c2", "g", json!({})), &[]),
            end("tool_use"),
        ]
        .concat();
        // The connection stays open, and nobody waits for it to close.
        let reply = Answered::sse(wire.as_bytes().chunks(50)).then_hang();
        let server = TestServer::start([reply]).await;
        let began = Instant::now();
        let (events, failure) = stream(config(&server.base_url)).await;
        assert!(began.elapsed() < Duration::from_secs(4));
        assert_eq!(failure, None);

        let mut seen = Vec::new();
        for event in &events {
            seen.push(match event {
                LlmEvent::TextDelta(text) => json!(text),
                LlmEvent::ToolCallDelta {
                    index,
                    id,
                    name,
                    arguments,
                } => json!([index, id, name, arguments]),
                _ => json!("end"),
            });
        }
        let expected = json!([
            "Hé",
            "llo",
            [0, "c1", "f", ""],
            [0, null, null, "{\"a\""],
            [0, null, null, ":1}"],
            [1, "c2", "g", ""],
            "end",
        ]);
        assert_eq!(json!(seen), expected);

        let Some(LlmEvent::Completed(answer)) = events.into_iter().last() else {
            panic!("no reply");
        };
        assert_eq!(answer.tool_calls[1].arguments(), "{}");
        let usage = answer.usage.clone().unwrap();
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (105, 9));
        assert_eq!(
            turns(&[Message::user("Hi"), kept(answer)])[1]["content"],
            json!([
                thinking("hm", "s1"),
                text("Héllo"),
                call("c1", "f", json!({"a": 1})),
                call("c2", "g", json!({})),
            ])
        );
    }

    #[tokio::test]
    async fn a_cut_call_is_marked_as_cut() {
        let cut = json!({"type": "input_json_delta", "partial_json": "{\"path\": \"/"});
        let wire = start() + &block(0, call("c", "rm", json!({})), &[cut]) + &end("max_tokens");
        let server = TestServer::start([Answered::sse([wire])]).await;
        let (events, _) = stream(config(&server.base_url)).await;
        let Some(LlmEvent::Completed(answer)) = events.last() else {
            panic!("no reply");
        };
        assert_eq!(answer.finish_reason.as_deref(), Some("length"));
    }

    #[tokio::test]
    async fn a_stream_that_fails_or_breaks_off_is_a_typed_failure() {
        let overloaded = event(json!({"type": "error",
            "error": {"type": "overloaded_error", "message": "Overloaded"}}));
        let unnamed = overloaded.split_once('\n').unwrap().1.to_string();
        let hello = || block(0, text("Hello"), &[]);
        for (rest, kind) in [
            (overloaded, Server),
            (unnamed, Server),
            (String::new(), Connection),
            (end("refusal"), Refusal),
        ] {
            let wire = start() + &hello() + &rest;
            let server = TestServer::start([Answered::sse([wire])]).await;
            let (events, failure) = stream(config(&server.base_url)).await;
            assert!(matches!(&events[..], [LlmEvent::TextDelta(t)] if t == "Hello"));
            assert_eq!(failure.unwrap().kind, kind);
        }
    }

    #[tokio::test]
    async fn error_answers_are_typed_and_passing_ones_are_retried() {
        let error = |status: &str, kind: &str| {
            let body = json!({"type": "error", "error": {"type": kind, "message": "no"}});
            let headers = "request-id: req_1\r\nretry-after-ms: 1\r\n";
            Answered::new(status, headers, &body.to_string())
        };
        let ok = || Answered::json(reply(json!([text("ok")]), "end_turn"));

        let server = TestServer::start([error("529 Overloaded", "overloaded_error"), ok()]).await;
        let answer = chat(config(&server.base_url)).await.unwrap();
        assert_eq!(answer.content, "ok");
        let head = server.requests()[0].head.clone();
        assert!(head.starts_with("post /v1/messages "));
        assert!(head.contains("anthropic-version: 2026-10-21\r\n"));
        assert!(head.contains("authorization: bearer sk-ant-secret\r\n"));

        for (status, name, kind) in [
            ("413 Too Large", "request_too_large", InvalidRequest),
            ("401 Unauthorized", "authentication_error", Authentication),
            ("402 Payment Required", "billing_error", QuotaExceeded),
        ] {
            let server = TestServer::start([error(status, name)]).await;
            let failure = chat(config(&server.base_url)).await.unwrap_err();
            assert_eq!(failure.kind, kind, "{status}");
            assert_eq!(failure.request_id.as_deref(), Some("req_1"));
        }
    }

    #[tokio::test]
    async fn thinking_that_no_longer_fits_is_left_out_of_that_request_only() {
        let refuses = |message: &str| {
            let body = json!({"type": "error",
                "error": {"type": "invalid_request_error", "message": message}});
            Answered::new("400 Bad Request", "", &body.to_string())
        };
        let ok = || Answered::json(reply(json!([text("ok")]), "end_turn"));
        let bound = "messages.1.content.0: The block is bound to a different conversation";
        let server = TestServer::start([refuses(bound), ok(), ok()]).await;
        let provider = AnthropicProvider::new(config(&server.base_url));

        let content = json!([thinking("a", "s"), call("c", "f", json!({}))]);
        let asks = kept(read(reply(content, "tool_use")).unwrap());
        let messages = [Message::user("Hi"), asks, Message::tool("c", "r")];
        for _ in 0..2 {
            provider.chat(&messages, None).await.unwrap();
        }
        let requests = server.requests();
        let sent = |i: usize| requests[i].body["messages"][1]["content"].clone();
        assert_eq!(sent(1), json!([call("c", "f", json!({}))]));
        assert_eq!(sent(0), sent(2));
        assert_eq!(sent(0)[0], thinking("a", "s"));
    }

    #[tokio::test]
    async fn a_model_without_adaptive_thinking_is_asked_without_it_from_then_on() {
        let body = json!({"error": {"type": "invalid_request_error",
            "message": "adaptive thinking is not supported on this model"}});
        let refuses = Answered::new("400 Bad Request", "", &body.to_string());
        let ok = || Answered::json(reply(json!([text("ok")]), "end_turn"));
        let server = TestServer::start([refuses, ok(), ok()]).await;
        let mut config = config(&server.base_url);
        config.reasoning_effort = Some("high".into());
        let provider = AnthropicProvider::new(config);
        for _ in 0..2 {
            provider.chat(&[Message::user("Hi")], None).await.unwrap();
        }
        let requests = server.requests();
        let asked = requests.iter().map(|r| r.body.get("thinking").is_some());
        assert_eq!(asked.collect::<Vec<_>>(), [true, false, false]);
        assert_eq!(requests[2].body["output_config"]["effort"], "high");
    }

    #[tokio::test]
    async fn new_thinking_is_kept_when_only_older_thinking_no_longer_fits() {
        let refuses = || {
            let message = "messages.1.content.0: The block is bound to a different conversation";
            let body = json!({"type": "error",
                "error": {"type": "invalid_request_error", "message": message}});
            Answered::new("400 Bad Request", "", &body.to_string())
        };
        let ok = Answered::json(reply(json!([text("ok")]), "end_turn"));
        let server = TestServer::start([refuses(), refuses(), ok]).await;
        let asks = |id: &str, signature: &str| {
            let content = json!([thinking("", signature), call(id, "f", json!({}))]);
            kept(read(reply(content, "tool_use")).unwrap())
        };
        let messages = [
            Message::user("one"),
            asks("a", "old"),
            Message::tool("a", "r"),
            Message::user("two"),
            asks("b", "new"),
            Message::tool("b", "r"),
        ];
        let provider = AnthropicProvider::new(config(&server.base_url));
        provider.chat(&messages, None).await.unwrap();
        let requests = server.requests();
        let sent = |i: usize| {
            let body = requests[i].body.to_string();
            ["old", "new"].map(|signature| body.contains(signature))
        };
        assert_eq!(
            [sent(0), sent(1), sent(2)],
            [[true, true], [false, true], [false, false]]
        );
    }

    #[test]
    fn forgetting_thinking_leaves_the_state_of_others() {
        let mut message = Message::assistant("");
        let mut both = ToolCall::new("a", "f", "{}");
        both.extra_content = Some(json!({EXTRA: {"content": []},
            "google": {"thought_signature": "s"}}));
        let mut ours = ToolCall::new("b", "f", "{}");
        ours.extra_content = Some(json!({EXTRA: {"content": []}}));
        message.tool_calls = Some(vec![both, ours]);
        forget_thinking(message.tool_calls.iter_mut().flatten());
        let calls = message.tool_calls.unwrap();
        let google = json!({"google": {"thought_signature": "s"}});
        assert_eq!(calls[0].extra_content, Some(google));
        assert_eq!(calls[1].extra_content, None);
    }

    #[tokio::test]
    async fn a_failure_is_not_retried_if_the_server_says_so() {
        let body = json!({"type": "error", "error": {"type": "api_error", "message": "no"}});
        for (header, attempts) in [("x-should-retry: false\r\n", 1), ("", 3)] {
            let headers = format!("retry-after-ms: 1\r\n{header}");
            let fails = || Answered::new("500 Internal Server Error", &headers, &body.to_string());
            let server = TestServer::start([fails(), fails(), fails()]).await;
            let provider = AnthropicProvider::new(config(&server.base_url));
            let error = provider.chat(&[Message::user("Hi")], None).await;
            let error = error.unwrap_err();
            assert_eq!(server.requests().len(), attempts);
            assert_eq!(error.llm_failure().unwrap().kind, Server);
            assert_eq!(error.is_retryable(), attempts > 1);
        }
    }

    #[test]
    fn input_that_is_not_an_object_stays_visible() {
        for (input, arguments) in [
            (json!([1]), "[1]"),
            (json!("x"), "\"x\""),
            (json!({}), "{}"),
            (json!(null), "{}"),
        ] {
            let body = reply(json!([call("a", "f", input)]), "tool_use");
            let reply = Messages::read(body.to_string().as_bytes(), false).unwrap();
            assert_eq!(reply.tool_calls[0].arguments(), arguments);
        }
    }

    #[tokio::test]
    async fn a_reply_that_misses_the_schema_is_asked_for_once_more() {
        let misses = || Answered::json(reply(json!([text("{")]), SCHEMA_FAILED));
        let ok = || Answered::json(reply(json!([text("ok")]), "end_turn"));

        let server = TestServer::start([misses(), ok()]).await;
        assert_eq!(chat(config(&server.base_url)).await.unwrap().content, "ok");
        let requests = server.requests();
        assert_eq!(requests[0].body, requests[1].body);

        let body = reply(json!([text("{")]), SCHEMA_FAILED).to_string();
        let gateway_says_no = Answered::new("200 OK", "x-should-retry: false\r\n", &body);
        let server = TestServer::start([gateway_says_no, ok()]).await;
        assert!(chat(config(&server.base_url)).await.is_err());
        assert_eq!(server.requests().len(), 1);

        for (retries, attempts) in [(2, 2), (0, 1)] {
            let server = TestServer::start([misses(), misses(), ok()]).await;
            let config = config(&server.base_url).max_retries(retries);
            let failure = chat(config).await.unwrap_err();
            assert_eq!(failure.kind, InvalidResponse);
            assert_eq!(server.requests().len(), attempts);
        }
    }
}
