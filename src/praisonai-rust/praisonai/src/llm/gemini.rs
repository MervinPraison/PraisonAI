//! Provider for Google's Gemini API (`generateContent`).
//!
//! Google recommends its newer Interactions API for new projects and keeps
//! `generateContent` "fully supported". This is the one that takes the whole
//! conversation with each request, as agents here do.

use serde_json::{json, Map, Value};

use super::driver::{impl_provider, Driver, StreamReader, Wire};
use super::endpoint::Endpoint;
use super::failure::{failure_from_error, find_error};
use super::http::Service;
use super::reply::{array, invalid, refused, PartialCall, Reply};
use super::{
    LlmConfig, LlmEvent, LlmRequest, LlmResponse, Message, OutputSchema, Role, ToolCall, Usage,
};
use crate::error::{LlmErrorKind, LlmFailure};
use crate::tools::ToolDefinition;

static GEMINI: Service = Service {
    default_base_url: "https://generativelanguage.googleapis.com/v1beta",
    base_url_env: &[],
    // Google's order: https://ai.google.dev/gemini-api/docs/api-key
    key_env: &["GOOGLE_API_KEY", "GEMINI_API_KEY"],
    key_header: "x-goog-api-key",
    key_prefix: "",
    headers: &[],
    host: "generativelanguage.googleapis.com",
};

/// Google Gemini, through its own API.
///
/// ```rust,no_run
/// use praisonai::{Agent, GeminiProvider, LlmConfig};
/// use std::sync::Arc;
///
/// # async fn demo() -> praisonai::Result<()> {
/// let gemini = GeminiProvider::new(LlmConfig::new("gemini-4-argon"));
/// let agent = Agent::new().llm_provider(Arc::new(gemini)).build()?;
/// println!("{}", agent.chat("Hello").await?);
/// # Ok(())
/// # }
/// ```
///
/// The key is [`LlmConfig::api_key`], else `GOOGLE_API_KEY`, else
/// `GEMINI_API_KEY`. The environment variables of OpenAI are not read. A model
/// can be written as `gemini-..`, `gemini/gemini-..` or `google/gemini-..`.
///
/// - A temperature is sent only if you set one: Google advises against it for
///   Gemini 3, and Gemini 4 ignores it.
/// - An [output schema](LlmRequest::output) together with tools needs Gemini 3
///   or later. A schema keyword that Gemini would ignore is an error.
/// - Thought signatures are kept in [`ToolCall::extra_content`], in the form
///   of Google's OpenAI-compatible API, so a conversation can move between both.
///   Signatures on text, which Google does not require, are not kept.
/// - Gemini 4 can continue an answer over several requests once
///   [`LlmConfig::max_tokens`] is above 65536. This provider does not: an answer
///   that would need it is an error of kind [`LlmErrorKind::InvalidResponse`].
pub struct GeminiProvider(Driver<GenerateContent>);

impl GeminiProvider {
    /// A provider with these settings. Problems show at the first call.
    pub fn new(config: LlmConfig) -> Self {
        Self(Driver::new(config))
    }
}

impl_provider!(GeminiProvider {
    /// Not for schemas with keywords that Gemini ignores, and before Gemini 3
    /// not beside tools.
    supports_output_schema
});

/// The `generateContent` API.
struct GenerateContent;

impl Wire for GenerateContent {
    const SERVICE: &'static Service = &GEMINI;
    const STREAM_QUERY: Option<(&'static str, &'static str)> = Some(("alt", "sse"));
    type Stream = StreamedReply;

    fn path(config: &LlmConfig, stream: bool) -> Vec<String> {
        let method = if stream {
            "streamGenerateContent"
        } else {
            "generateContent"
        };
        // `body` refuses names that are not one plain path segment.
        let model = bare_model(&config.model);
        vec!["models".into(), format!("{model}:{method}")]
    }

    fn body(
        config: &LlmConfig,
        request: LlmRequest<'_>,
        _: &Endpoint,
        _: bool,
    ) -> Result<Value, LlmFailure> {
        let model = bare_model(&config.model);
        let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
        if model.is_empty() || !model.chars().all(allowed) {
            return Err(refused(format!(
                "{:?} is not the name of a Gemini model",
                config.model
            )));
        }

        let mut body = Map::new();
        let system: Vec<Value> = (request.messages.iter())
            .filter(|message| message.role == Role::System && !message.content.is_empty())
            .map(|message| json!({"text": message.content}))
            .collect();
        if !system.is_empty() {
            body.insert("systemInstruction".into(), json!({"parts": system}));
        }
        let contents = contents(request.messages, needs_signatures(model))?;
        if contents.is_empty() {
            return Err(refused(
                "Gemini needs at least one message besides the system message",
            ));
        }
        body.insert("contents".into(), contents.into());

        let tools = request.tools.unwrap_or_default();
        if !tools.is_empty() {
            let declarations = (tools.iter())
                .map(declaration)
                .collect::<Result<Value, _>>()?;
            let mut declared = Map::new();
            declared.insert("functionDeclarations".into(), declarations);
            body.insert("tools".into(), vec![Value::from(declared)].into());
        }

        let mut generation = Map::new();
        if config.has_custom_temperature() {
            generation.insert("temperature".into(), json!(config.temperature));
        }
        if let Some(limit) = config.max_tokens {
            generation.insert("maxOutputTokens".into(), limit.into());
        }
        if let Some(effort) = &config.reasoning_effort {
            generation.insert("thinkingConfig".into(), thinking(model, effort)?);
        }
        if let Some(output) = request.output {
            if !tools.is_empty() && is_before_gemini_3(model) {
                return Err(refused(format!(
                    "{model} cannot take an output schema together with tools; that needs \
                     Gemini 3 or later. Leave one out, or ask for the JSON in the prompt"
                )));
            }
            generation.insert("responseFormat".into(), response_format(output)?);
        }
        if !generation.is_empty() {
            body.insert("generationConfig".into(), generation.into());
        }
        Ok(body.into())
    }

    fn read(body: &[u8], may_be_empty: bool) -> Result<LlmResponse, LlmFailure> {
        let body: Value = serde_json::from_slice(body)
            .map_err(|e| invalid(format!("the reply is not valid JSON: {e}")))?;
        let mut reply = StreamedReply::new(may_be_empty);
        // Without `alt=sse` a stream is an array of chunks. A gateway may drop it.
        match &body {
            Value::Array(chunks) => {
                for chunk in chunks {
                    reply.apply(chunk)?;
                }
            }
            whole => {
                reply.apply(whole)?;
            }
        }
        if !reply.is_done() {
            let why = "the reply has no finishReason, so it may be only a part";
            return Err(invalid(why));
        }
        reply.complete()
    }

    fn supports_output_schema(config: &LlmConfig, request: &LlmRequest<'_>) -> bool {
        let has_tools = request.tools.is_some_and(|tools| !tools.is_empty());
        let beside_tools = !has_tools || !is_before_gemini_3(bare_model(&config.model));
        beside_tools && (request.output).is_none_or(|output| response_format(output).is_ok())
    }
}

/// The model without the prefixes that tell providers apart. `models/` is how
/// the API itself lists them.
fn bare_model(model: &str) -> &str {
    let model = model.trim();
    let is_google = |vendor: &str| ["gemini", "google"].contains(&vendor);
    let model = match model.split_once('/') {
        Some((vendor, name)) if is_google(&vendor.to_ascii_lowercase()) => name,
        _ => model,
    };
    model.strip_prefix("models/").unwrap_or(model)
}

fn is_before_gemini_3(model: &str) -> bool {
    ["gemini-1.", "gemini-2."]
        .iter()
        .any(|family| model.starts_with(family))
}

/// Gemini 3 and later refuse a tool call that came without its signature.
fn needs_signatures(model: &str) -> bool {
    model.starts_with("gemini-") && !is_before_gemini_3(model)
}

/// Effort as a level, or as a number of tokens for Gemini 2.5. The numbers are
/// those of Google's OpenAI-compatible API.
fn thinking(model: &str, effort: &str) -> Result<Value, LlmFailure> {
    if !is_before_gemini_3(model) {
        return match effort {
            "none" => Err(refused(format!(
                "thinking cannot be turned off for {model}; the lowest reasoning effort \
                 is \"minimal\" or \"low\", depending on the model"
            ))),
            level => Ok(json!({"thinkingLevel": level})),
        };
    }
    let budget = match effort {
        "none" if model.starts_with("gemini-2.5-pro") => {
            return Err(refused(format!(
                "thinking cannot be turned off for {model}; the lowest reasoning effort \
                 is \"low\""
            )))
        }
        "none" => 0,
        "minimal" | "low" => 1024,
        "medium" => 8192,
        "high" => 24576,
        _ => {
            return Err(refused(format!(
                "{model} knows no reasoning effort {effort:?}; use none, minimal, low, \
                 medium or high"
            )))
        }
    };
    Ok(json!({"thinkingBudget": budget}))
}

// --- the conversation ----------------------------------------------------------

/// Google's stand-in for the signature of a call that Gemini did not make, such
/// as one from before a switch of providers. Without it such a turn is refused.
const NO_SIGNATURE: &str = "skip_thought_signature_validator";

/// Sent before a conversation that starts with the model.
const NO_START: &str = "(Earlier messages, if any, are not shown.)";

/// All messages but the system's. Every call needs exactly one result: Gemini
/// does not complain about a mismatch, it answers with nothing.
///
/// Gemini also wants the user to begin, and a call right after a user's turn. A
/// trimmed history may break both, so that is repaired here.
fn contents(messages: &[Message], needs_signatures: bool) -> Result<Vec<Value>, LlmFailure> {
    // Signatures are checked in the current turn only: since the last user text.
    let turn = messages.iter().rposition(|m| m.role == Role::User);
    let mut contents = Vec::new();
    // Calls without a result yet, and the results so far. They go into one content.
    let mut open: Vec<&ToolCall> = Vec::new();
    let mut results: Vec<Value> = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        if message.role == Role::System {
            continue;
        }
        if message.role == Role::Tool {
            let id = message.tool_call_id.as_deref().unwrap_or_default();
            let Some(at) = open.iter().position(|call| call.id == id) else {
                return Err(refused(format!(
                    "the tool result for {id:?} answers no open tool call of the \
                     assistant message before it"
                )));
            };
            let call = open.remove(at);
            results.push(json!({"functionResponse": {
                "id": call.id,
                "name": call.name(),
                "response": response(&message.content),
            }}));
            if open.is_empty() {
                contents.push(content("user", std::mem::take(&mut results)));
            }
            continue;
        }
        no_open_calls(&open)?;
        let mut parts = Vec::new();
        if !message.content.is_empty() {
            parts.push(json!({"text": message.content}));
        }
        for image in &message.images {
            let Some((mime, data)) = image.data() else {
                return Err(refused(
                    "Gemini gets the image itself, not a web address. Use ImageInput::load with \
                     a file, or ImageInput::bytes",
                ));
            };
            parts.push(json!({"inlineData": {"mimeType": mime, "data": data}}));
        }
        if message.role == Role::User {
            // An empty text is still the user's turn.
            if parts.is_empty() {
                parts.push(json!({"text": ""}));
            }
            contents.push(content("user", parts));
            continue;
        }
        open = message.tool_calls.iter().flatten().collect();
        let foreign = needs_signatures
            && turn.is_none_or(|turn| index > turn)
            && open.iter().all(|call| signature(call).is_none());
        for (position, call) in open.iter().enumerate() {
            let stand_in = (foreign && position == 0).then_some(NO_SIGNATURE);
            parts.push(call_part(call, signature(call).or(stand_in))?);
        }
        if !parts.is_empty() {
            add_model_turn(&mut contents, parts);
        }
    }
    no_open_calls(&open)?;
    Ok(contents)
}

/// Parts stay apart and in order, so each keeps its signature.
fn add_model_turn(contents: &mut Vec<Value>, mut parts: Vec<Value>) {
    match contents.last_mut() {
        Some(last) if last["role"] == "model" => {
            if let Some(before) = last["parts"].as_array_mut() {
                before.append(&mut parts);
            }
            return;
        }
        Some(_) => {}
        None => contents.push(content("user", vec![json!({"text": NO_START})])),
    }
    contents.push(content("model", parts));
}

fn no_open_calls(open: &[&ToolCall]) -> Result<(), LlmFailure> {
    match open.first() {
        None => Ok(()),
        Some(call) => Err(refused(format!(
            "the tool call {:?} of {:?} has no result",
            call.id,
            call.name()
        ))),
    }
}

fn content(role: &str, parts: Vec<Value>) -> Value {
    let mut content = json!({"role": role});
    // Moved in: `json!` would copy the parts.
    content["parts"] = parts.into();
    content
}

/// The only part of `extra_content` that is Google's.
fn signature(call: &ToolCall) -> Option<&str> {
    let google = call.extra_content.as_ref()?.get("google")?;
    let signature = google.get("thought_signature")?.as_str()?;
    Some(signature).filter(|signature| !signature.is_empty())
}

fn call_part(call: &ToolCall, signature: Option<&str>) -> Result<Value, LlmFailure> {
    let arguments = match call.arguments().trim() {
        "" => Map::new(),
        text => serde_json::from_str(text).map_err(|_| {
            refused(format!(
                "the arguments of the tool call {:?} are not a JSON object",
                call.id
            ))
        })?,
    };
    let mut part = json!({
        "functionCall": {"id": call.id, "name": call.name(), "args": arguments},
    });
    if let Some(signature) = signature {
        part["thoughtSignature"] = signature.into();
    }
    Ok(part)
}

/// A tool result as the object that the API demands. It gives `output` and
/// `error` a meaning, so an object that has one of its own is wrapped too.
fn response(result: &str) -> Value {
    match serde_json::from_str::<Map<String, Value>>(result) {
        Ok(fields) if !fields.contains_key("output") && !fields.contains_key("error") => {
            fields.into()
        }
        Ok(fields) => json!({"output": fields}),
        Err(_) => json!({"output": result}),
    }
}

// --- schemas -------------------------------------------------------------------

fn declaration(tool: &ToolDefinition) -> Result<Value, LlmFailure> {
    let name = tool.name.as_str();
    let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '-');
    let starts_well = name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_');
    if !starts_well || name.len() > 128 || !name.chars().all(allowed) {
        return Err(refused(format!(
            "Gemini does not take {name:?} as a tool name: it must start with a letter or \
             '_' and have at most 128 letters, digits, '_', '.', ':' or '-'"
        )));
    }
    let mut declaration = json!({"name": name, "description": tool.description});
    let mut schema = match &tool.parameters {
        Value::Object(fields) => fields.clone(),
        Value::Null => Map::new(),
        _ => return Err(refused(format!("the parameters of {name:?} are no schema"))),
    };
    // A tool without parameters leaves the field out.
    if !schema.is_empty() {
        let kind = schema.entry("type").or_insert_with(|| "object".into());
        if kind != "object" {
            return Err(refused(format!(
                "the parameters of {name:?} must be an object, not {kind}"
            )));
        }
        declaration["parametersJsonSchema"] = schema.into();
    }
    Ok(declaration)
}

fn response_format(output: &OutputSchema) -> Result<Value, LlmFailure> {
    check_schema(&output.schema, "#")?;
    Ok(json!({"text": {"mimeType": "APPLICATION_JSON", "schema": output.schema}}))
}

/// Refuse what Gemini would ignore, since its answers would then break the
/// schema. The keywords are those that Google lists for the output schema.
fn check_schema(schema: &Value, at: &str) -> Result<(), LlmFailure> {
    let no = |why: String| {
        Err(refused(format!(
            "Gemini cannot hold to this output schema: {why}, at {at}"
        )))
    };
    let Some(fields) = schema.as_object() else {
        return no(format!("{schema} is not a schema object"));
    };
    let is_ref = fields.contains_key("$ref");
    for (keyword, value) in fields {
        let at = format!("{at}/{keyword}");
        if is_ref && !keyword.starts_with('$') {
            return no(format!("{keyword:?} cannot stand beside \"$ref\""));
        }
        match keyword.as_str() {
            "$id" | "$ref" | "$anchor" | "type" | "title" | "description" | "minItems"
            | "maxItems" | "minimum" | "maximum" | "required" | "propertyOrdering" => {}
            // These say nothing about what is valid.
            "$schema" | "$comment" | "default" | "example" | "examples" | "deprecated"
            | "readOnly" | "writeOnly" => {}
            "$defs" | "properties" => {
                for (name, schema) in value.as_object().into_iter().flatten() {
                    check_schema(schema, &format!("{at}/{name}"))?;
                }
            }
            // `oneOf` is read as `anyOf`, which Google documents as support.
            "prefixItems" | "anyOf" | "oneOf" => {
                for (index, schema) in value.as_array().into_iter().flatten().enumerate() {
                    check_schema(schema, &format!("{at}/{index}"))?;
                }
            }
            "items" => check_schema(value, &at)?,
            "additionalProperties" if value.is_boolean() => {}
            "additionalProperties" => check_schema(value, &at)?,
            "enum" => {
                let plain = |value: &Value| value.is_string() || value.is_number();
                if !value.as_array().is_some_and(|all| all.iter().all(plain)) {
                    return no("\"enum\" can hold strings and numbers only".into());
                }
            }
            "format" => {
                // On numbers it only names a type, as in `int32`.
                let limits = match fields.get("type") {
                    None => true,
                    Some(Value::Array(types)) => types.iter().any(|t| t == "string"),
                    Some(kind) => kind == "string",
                };
                let known = ["date-time", "date", "time"].iter().any(|f| value == f);
                if limits && !known {
                    return no(format!("the format {value} is not supported"));
                }
            }
            "const" => return no("use \"enum\" with one value instead of \"const\"".into()),
            "definitions" => return no("use \"$defs\" instead of \"definitions\"".into()),
            _ => return no(format!("{keyword:?} is not supported")),
        }
    }
    Ok(())
}

// --- the reply -------------------------------------------------------------------

/// Builds up a reply. A whole reply is a stream of one chunk.
#[derive(Default)]
struct StreamedReply {
    reply: Reply,
    /// Google's own word for the end, with its explanation.
    ended: Option<String>,
}

impl StreamReader for StreamedReply {
    fn new(may_be_empty: bool) -> Self {
        let mut new = Self::default();
        new.reply.may_be_empty = may_be_empty;
        new
    }

    fn apply(&mut self, chunk: &Value) -> Result<Vec<LlmEvent>, LlmFailure> {
        if let Some(error) = find_error(chunk) {
            return Err(failure_from_error(error, None));
        }
        if let Some(usage) = usage(chunk) {
            self.reply.usage = Some(usage);
        }
        let mut events = Vec::new();
        let candidates = array(chunk.get("candidates"));
        let first = |c: &&Value| c.get("index").and_then(Value::as_u64).unwrap_or(0) == 0;
        let Some(candidate) = candidates.iter().find(first) else {
            let blocked = chunk.pointer("/promptFeedback/blockReason");
            return match blocked.and_then(Value::as_str) {
                Some(reason) => Err(LlmFailure::new(
                    LlmErrorKind::ContentFilter,
                    format!("Gemini blocked the prompt (blockReason: {reason})"),
                )),
                None => Ok(events),
            };
        };
        for part in array(candidate.pointer("/content/parts")) {
            if let Some(call) = part.get("functionCall") {
                events.push(self.add_call(call, part_signature(part)));
            } else if let Some(text) = string(part.get("text")) {
                if part.get("thought") == Some(&Value::Bool(true)) {
                    self.reply.reasoning.push_str(text);
                } else {
                    self.reply.content.push_str(text);
                    events.push(LlmEvent::TextDelta(text.to_string()));
                }
            }
        }
        if let Some(reason) = string(candidate.get("finishReason")) {
            let why = string(candidate.get("finishMessage"));
            let why = why.map(|why| format!(", {why}")).unwrap_or_default();
            self.ended = Some(format!("finishReason: {reason}{why}"));
            self.reply.finish_reason = Some(reason.to_string());
        }
        Ok(events)
    }

    fn is_done(&self) -> bool {
        self.ended.is_some()
    }

    fn complete(&mut self) -> Result<LlmResponse, LlmFailure> {
        let Self { mut reply, ended } = std::mem::take(self);
        let ended = ended.unwrap_or_default();
        let explain = |mut failure: LlmFailure| {
            if !ended.is_empty() {
                failure.message = format!("{} ({ended})", failure.message);
            }
            failure
        };
        let has_calls = !reply.calls.is_empty();
        if let Some(reason) = reply.finish_reason.take() {
            let reason = finish_reason(&reason, has_calls).map_err(explain)?;
            reply.finish_reason = Some(reason.to_string());
        }
        reply.finish().map_err(explain)
    }
}

impl StreamedReply {
    /// Calls arrive whole, also in a stream.
    fn add_call(&mut self, call: &Value, signature: Option<&str>) -> LlmEvent {
        let new = PartialCall {
            id: string(call.get("id")).map(str::to_string),
            name: string(call.get("name")).map(str::to_string),
            arguments: match call.get("args") {
                None | Some(Value::Null) => "{}".to_string(),
                Some(arguments) => arguments.to_string(),
            },
            extra_content: signature.map(|s| json!({"google": {"thought_signature": s}})),
            ..Default::default()
        };
        let event = LlmEvent::ToolCallDelta {
            index: self.reply.calls.len(),
            id: new.id.clone(),
            name: new.name.clone(),
            arguments: new.arguments.clone(),
        };
        self.reply.calls.push(new);
        event
    }
}

/// Why the reply ended, in the words that the agent knows. An error means that
/// what came is not an answer, even if there is text: only the reasons that are
/// known to leave something usable pass, so that no broken call can run.
fn finish_reason(reason: &str, has_calls: bool) -> Result<&'static str, LlmFailure> {
    Ok(match reason {
        "STOP" if has_calls => "tool_calls",
        "STOP" => "stop",
        "MAX_TOKENS" => "length",
        // Not `length`: the caller's own limit is not reached, so the caller would
        // not expect a part. See
        // https://ai.google.dev/gemini-api/docs/generate-content/long-decode
        "CONTINUATION" => {
            return Err(invalid(
                "the answer is longer than Gemini gives for one request (about 64K tokens \
                 streamed, 32K otherwise), and continuing it is not supported. Ask for it in \
                 parts, or set max_tokens to 65536 or less to get it cut there",
            ))
        }
        "SAFETY"
        | "RECITATION"
        | "LANGUAGE"
        | "BLOCKLIST"
        | "PROHIBITED_CONTENT"
        | "SPII"
        | "ESCALATION"
        | "MODEL_ARMOR"
        | "IMAGE_SAFETY"
        | "IMAGE_PROHIBITED_CONTENT"
        | "IMAGE_RECITATION" => "content_filter",
        "MALFORMED_FUNCTION_CALL" | "UNEXPECTED_TOOL_CALL" => {
            return Err(invalid("Gemini made a tool call that cannot be used"))
        }
        "MISSING_THOUGHT_SIGNATURE" => {
            return Err(refused("a tool call was sent without its signature"))
        }
        "PUP_LIMITED_DISABLED" => {
            return Err(LlmFailure::new(
                LlmErrorKind::PermissionDenied,
                "Google has limited this account",
            ))
        }
        _ => return Err(invalid("Gemini stopped before the reply was complete")),
    })
}

/// Google's examples use both spellings.
fn part_signature(part: &Value) -> Option<&str> {
    string(part.get("thoughtSignature")).or_else(|| string(part.get("thought_signature")))
}

/// The total is the sum of prompt, tool use, candidates and thoughts, so
/// thoughts are not among the candidates' tokens.
fn usage(chunk: &Value) -> Option<Usage> {
    let usage = chunk.get("usageMetadata")?.as_object()?;
    let count = |name: &str| {
        let count = usage.get(name)?.as_u64()?;
        Some(u32::try_from(count).unwrap_or(u32::MAX))
    };
    let prompt = count("promptTokenCount");
    let tool_use = count("toolUsePromptTokenCount");
    let candidates = count("candidatesTokenCount");
    let thoughts = count("thoughtsTokenCount");
    let total = count("totalTokenCount");
    prompt.or(tool_use).or(candidates).or(thoughts).or(total)?;
    let prompt_tokens = prompt.unwrap_or(0).saturating_add(tool_use.unwrap_or(0));
    let completion_tokens = candidates.unwrap_or(0).saturating_add(thoughts.unwrap_or(0));
    let total_tokens = total
        .filter(|&total| total > 0)
        .unwrap_or_else(|| prompt_tokens.saturating_add(completion_tokens));
    Some(Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens,
    })
}

fn string(value: Option<&Value>) -> Option<&str> {
    value?.as_str().filter(|text| !text.is_empty())
}

#[cfg(test)]
mod tests {
    use super::super::test_server::{Reply as Answer, TestServer};
    use super::super::LlmProvider;
    use super::*;
    use crate::error;
    use futures::StreamExt;
    use std::time::Duration;
    use LlmErrorKind::*;

    const MODEL: &str = "gemini-4-argon";

    fn config(model: &str) -> LlmConfig {
        LlmConfig::new(model)
            .api_key("AIza-secret")
            .timeout(Duration::from_secs(5))
            .stream_idle_timeout(Duration::from_secs(5))
    }

    fn body(config: LlmConfig, request: LlmRequest<'_>) -> Result<Value, LlmFailure> {
        let provider = GeminiProvider::new(config);
        provider.0.prepare(request, false)?.body()
    }

    fn sent(messages: &[Message]) -> Result<Value, LlmFailure> {
        body(config(MODEL), LlmRequest::new(messages, None))
    }

    fn read(reply: Value) -> Result<LlmResponse, LlmFailure> {
        GenerateContent::read(reply.to_string().as_bytes(), false)
    }

    fn candidate(parts: Value, reason: &str) -> Value {
        json!({"candidates": [{
            "content": {"role": "model", "parts": parts}, "finishReason": reason, "index": 0,
        }]})
    }

    #[test]
    fn a_reply_without_a_finish_reason_runs_no_calls() {
        let part = json!({"functionCall": {"name": "pay", "args": {}}});
        let chunk = json!({"candidates": [{"content": {"role": "model", "parts": [part]}}]});
        for body in [chunk.clone(), json!([chunk])] {
            let failure = GenerateContent::read(body.to_string().as_bytes(), false).unwrap_err();
            assert_eq!(failure.kind, LlmErrorKind::InvalidResponse);
            assert!(failure.message.contains("finishReason"), "{failure:?}");
        }
    }

    fn call(id: &str, name: &str, extra_content: Option<Value>) -> ToolCall {
        let mut call = ToolCall::new(id, name, r#"{"a":1}"#);
        call.extra_content = extra_content;
        call
    }

    fn asks(calls: Vec<ToolCall>) -> Message {
        let mut message = Message::assistant("");
        message.tool_calls = Some(calls);
        message
    }

    fn signed(signature: &str) -> Option<Value> {
        Some(json!({"google": {"thought_signature": signature}, "other": "private"}))
    }

    fn tool(name: &str, parameters: Value) -> ToolDefinition {
        ToolDefinition {
            name: name.into(),
            description: "d".into(),
            parameters,
        }
    }

    #[test]
    fn a_plain_request_has_only_what_was_asked_for() {
        let messages = [
            Message::system("Be brief"),
            Message::user("Hi"),
            Message::assistant("Hello"),
            Message::system("Be kind"),
            Message::user("Bye"),
        ];
        assert_eq!(
            sent(&messages).unwrap(),
            json!({
                "systemInstruction": {"parts": [{"text": "Be brief"}, {"text": "Be kind"}]},
                "contents": [
                    {"role": "user", "parts": [{"text": "Hi"}]},
                    {"role": "model", "parts": [{"text": "Hello"}]},
                    {"role": "user", "parts": [{"text": "Bye"}]},
                ],
            })
        );
        assert_eq!(sent(&messages[..1]).unwrap_err().kind, InvalidRequest);
    }

    #[test]
    fn settings_go_into_the_generation_config() {
        let hi = [Message::user("Hi")];
        let generation = |config: LlmConfig| {
            body(config, LlmRequest::new(&hi, None)).map(|b| b["generationConfig"].clone())
        };
        let set = config(MODEL).temperature(0.5).max_tokens(9);
        assert_eq!(
            generation(set.reasoning_effort("low")).unwrap(),
            json!({
                "temperature": 0.5, "maxOutputTokens": 9,
                "thinkingConfig": {"thinkingLevel": "low"},
            })
        );
        let budget = |effort| generation(config("gemini-2.5-flash").reasoning_effort(effort));
        for (effort, tokens) in [("none", 0), ("low", 1024), ("high", 24576)] {
            let expected = json!({"thinkingConfig": {"thinkingBudget": tokens}});
            assert_eq!(budget(effort).unwrap(), expected);
        }
        assert_eq!(budget("huge").unwrap_err().kind, InvalidRequest);
        // Gemini 2.5 Pro always thinks.
        let pro = |effort| generation(config("gemini-2.5-pro").reasoning_effort(effort));
        assert_eq!(pro("none").unwrap_err().kind, InvalidRequest);
        assert_eq!(
            pro("low").unwrap(),
            json!({"thinkingConfig": {"thinkingBudget": 1024}})
        );
        let off = generation(config(MODEL).reasoning_effort("none"));
        assert_eq!(off.unwrap_err().kind, InvalidRequest);
    }

    #[test]
    fn results_are_matched_to_calls_and_merged() {
        let messages = [
            Message::user("Hi"),
            asks(vec![
                call("1", "f", signed("sig")),
                call("2", "g", None),
                call("3", "h", None),
            ]),
            Message::tool("2", "plain"),
            Message::tool("1", r#"{"ok":true}"#),
            Message::tool("3", r#"{"output":"x","code":1}"#),
        ];
        assert_eq!(
            sent(&messages).unwrap()["contents"],
            json!([
                {"role": "user", "parts": [{"text": "Hi"}]},
                {"role": "model", "parts": [
                    {"functionCall": {"id": "1", "name": "f", "args": {"a": 1}},
                     "thoughtSignature": "sig"},
                    {"functionCall": {"id": "2", "name": "g", "args": {"a": 1}}},
                    {"functionCall": {"id": "3", "name": "h", "args": {"a": 1}}},
                ]},
                {"role": "user", "parts": [
                    {"functionResponse":
                        {"id": "2", "name": "g", "response": {"output": "plain"}}},
                    {"functionResponse": {"id": "1", "name": "f", "response": {"ok": true}}},
                    {"functionResponse": {"id": "3", "name": "h",
                        "response": {"output": {"output": "x", "code": 1}}}},
                ]},
            ])
        );
    }

    #[test]
    fn calls_and_results_that_do_not_fit_are_refused() {
        let user = || Message::user("Hi");
        let one = || asks(vec![call("1", "f", None)]);
        let mut broken = call("1", "f", None);
        broken.function.arguments = "[1]".into();
        for (messages, problem) in [
            (vec![user(), Message::tool("1", "x")], "no open tool call"),
            (
                vec![user(), one(), Message::tool("9", "x")],
                "no open tool call",
            ),
            (
                vec![
                    user(),
                    one(),
                    Message::tool("1", "x"),
                    Message::tool("1", "x"),
                ],
                "no open tool call",
            ),
            (vec![user(), one(), user()], "has no result"),
            (vec![user(), one()], "has no result"),
            (
                vec![user(), asks(vec![broken]), Message::tool("1", "x")],
                "not a JSON object",
            ),
        ] {
            let failure = sent(&messages).unwrap_err();
            assert_eq!(failure.kind, InvalidRequest);
            assert!(failure.message.contains(problem), "{failure}");
        }
    }

    #[test]
    fn calls_of_another_provider_get_the_stand_in_signature() {
        let foreign = Some(json!({"other": {"thought_signature": "private"}}));
        let messages = [
            Message::user("Hi"),
            asks(vec![call("1", "f", None)]),
            Message::tool("1", "x"),
            Message::user("Again"),
            asks(vec![call("2", "f", foreign), call("3", "f", None)]),
            Message::tool("2", "x"),
            Message::tool("3", "x"),
        ];
        let part = |body: &Value, content: usize, part: usize| {
            body["contents"][content]["parts"][part]["thoughtSignature"].clone()
        };
        let new = sent(&messages).unwrap();
        // Only the current turn is checked, and there only the first call.
        assert_eq!(part(&new, 1, 0), Value::Null);
        assert_eq!(part(&new, 4, 0), NO_SIGNATURE);
        assert_eq!(part(&new, 4, 1), Value::Null);
        assert!(!new.to_string().contains("private"));

        let request = LlmRequest::new(&messages, None);
        let old = body(config("gemini-2.5-pro"), request).unwrap();
        assert_eq!(part(&old, 4, 0), Value::Null);
    }

    #[test]
    fn a_history_without_its_start_begins_with_a_user_turn() {
        let messages = [
            asks(vec![call("1", "f", None)]),
            Message::tool("1", "x"),
            Message::assistant("Done"),
            Message::user("Next"),
        ];
        let contents = sent(&messages).unwrap()["contents"].clone();
        let roles: Vec<_> = (contents.as_array().unwrap().iter())
            .map(|content| content["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, ["user", "model", "user", "model", "user"]);
        assert_eq!(contents[0]["parts"], json!([{"text": NO_START}]));
    }

    #[test]
    fn model_turns_in_a_row_become_one_with_their_signatures() {
        let messages = [
            Message::user("Hi"),
            Message::assistant("Looking"),
            Message::system("Be brief"),
            asks(vec![call("1", "f", signed("sig")), call("2", "f", None)]),
            Message::tool("1", "x"),
            Message::tool("2", "x"),
        ];
        let contents = sent(&messages).unwrap()["contents"].clone();
        assert_eq!(contents.as_array().unwrap().len(), 3);
        assert_eq!(
            contents[1],
            json!({"role": "model", "parts": [
                {"text": "Looking"},
                {"functionCall": {"id": "1", "name": "f", "args": {"a": 1}},
                 "thoughtSignature": "sig"},
                {"functionCall": {"id": "2", "name": "f", "args": {"a": 1}}},
            ]})
        );
    }

    #[test]
    fn tool_schemas_are_sent_as_they_are() {
        let hi = [Message::user("Hi")];
        let tools = |tools: &[ToolDefinition]| {
            body(config(MODEL), LlmRequest::new(&hi, Some(tools))).map(|b| b["tools"].clone())
        };
        let schema = json!({
            "$schema": "x", "type": "object", "additionalProperties": false,
            "properties": {"a": {"type": "string", "pattern": "^x"}},
        });
        let loose = json!({"properties": {}});
        let all = [
            tool("f", schema.clone()),
            tool("mcp:g.h", loose),
            tool("n", json!({})),
        ];
        assert_eq!(
            tools(&all).unwrap(),
            json!([{"functionDeclarations": [
                {"name": "f", "description": "d", "parametersJsonSchema": schema},
                {"name": "mcp:g.h", "description": "d",
                 "parametersJsonSchema": {"type": "object", "properties": {}}},
                {"name": "n", "description": "d"},
            ]}])
        );
        for bad in [
            tool("1f", json!({})),
            tool("a b", json!({})),
            tool(&"a".repeat(129), json!({})),
            tool("f", json!({"type": "string"})),
            tool("f", json!([1])),
        ] {
            assert_eq!(tools(&[bad]).unwrap_err().kind, InvalidRequest);
        }
    }

    #[test]
    fn an_output_schema_is_sent_whole_or_refused() {
        let hi = [Message::user("Hi")];
        let tools = [tool("f", json!({}))];
        let ask = |model: &str, tools: Option<&[ToolDefinition]>, schema: Value| {
            let output = OutputSchema::new("answer", schema);
            let request = LlmRequest::new(&hi, tools).with_output(&output);
            body(config(model), request)
        };
        let schema = json!({
            "$schema": "x", "type": "object", "required": ["a"], "additionalProperties": false,
            "properties": {
                "a": {"type": ["string", "null"], "format": "date"},
                "b": {"type": "integer", "format": "uint8", "minimum": 0},
                "c": {"type": "array", "items": {"$ref": "#/$defs/D"}, "maxItems": 3},
                // A property may have the name of a keyword.
                "pattern": {"enum": ["x", 1]},
            },
            "$defs": {"D": {"anyOf": [{"type": "null"}, {"type": "boolean"}]}},
        });
        let body = ask(MODEL, Some(&tools), schema.clone()).unwrap();
        assert_eq!(
            body["generationConfig"],
            json!({"responseFormat": {"text": {"mimeType": "APPLICATION_JSON", "schema": schema}}})
        );

        assert!(ask("gemini-2.5-flash", None, schema.clone()).is_ok());
        let failure = ask("gemini-2.5-flash", Some(&tools), schema).unwrap_err();
        assert_eq!(failure.kind, InvalidRequest);
        assert!(failure.message.contains("Gemini 3"), "{failure}");

        for (inner, problem) in [
            (json!({"type": "string", "pattern": "^x"}), "pattern"),
            (json!({"type": "string", "format": "email"}), "email"),
            (json!({"allOf": []}), "allOf"),
            (json!({"const": 1}), "enum"),
            (json!({"enum": [true]}), "enum"),
            (json!({"$ref": "#", "description": "d"}), "$ref"),
            (json!(true), "not a schema object"),
        ] {
            let schema = json!({"type": "object", "properties": {"a": {"items": inner}}});
            let failure = ask(MODEL, None, schema).unwrap_err();
            assert_eq!(failure.kind, InvalidRequest);
            assert!(failure.message.contains(problem), "{failure}");
            assert!(failure.message.contains("#/properties/a/items"));
        }
    }

    #[test]
    fn a_model_name_cannot_change_the_url() {
        let hi = [Message::user("Hi")];
        for name in [
            "", "gemini/", "../files", "a/b", "a?key=x", "a#b", "a%2f", "a:b",
        ] {
            let failure = body(config(name), LlmRequest::new(&hi, None)).unwrap_err();
            assert_eq!(failure.kind, InvalidRequest, "{name}");
        }
        for name in [
            "gemini/m",
            "google/m",
            "Gemini/m",
            "GOOGLE/m",
            "models/m",
            "gemini/models/m",
            "m",
        ] {
            let path = GenerateContent::path(&config(name), true);
            assert_eq!(path, ["models", "m:streamGenerateContent"]);
        }
    }

    #[test]
    fn only_google_keys_are_read_from_the_environment() {
        assert_eq!(GEMINI.key_env, ["GOOGLE_API_KEY", "GEMINI_API_KEY"]);
        assert_eq!(GEMINI.base_url(None), GEMINI.default_base_url);
        // A blank key is no key. The host needs one.
        let hi = [Message::user("Hi")];
        let failure = body(config(MODEL).api_key(" "), LlmRequest::new(&hi, None)).unwrap_err();
        assert_eq!(failure.kind, Authentication);
        assert_eq!(failure.message, "GOOGLE_API_KEY or GEMINI_API_KEY not set");
    }

    #[test]
    fn a_reply_is_split_into_text_reasoning_and_calls() {
        let mut reply = candidate(
            json!([
                {"text": "hmm", "thought": true},
                {"text": "Let me "},
                {"text": "look", "thoughtSignature": "not kept"},
                {"functionCall": {"id": "i1", "name": "f", "args": {"a": 1}},
                 "thoughtSignature": "sig"},
                {"functionCall": {"name": "g"}},
                {"functionCall": {"name": "g"}},
            ]),
            "STOP",
        );
        reply["usageMetadata"] = json!({
            "promptTokenCount": 10, "toolUsePromptTokenCount": 1, "candidatesTokenCount": 5,
            "thoughtsTokenCount": 7, "totalTokenCount": 23,
        });
        let reply = read(reply).unwrap();
        assert_eq!(reply.content, "Let me look");
        assert_eq!(reply.reasoning_content.as_deref(), Some("hmm"));
        assert_eq!(reply.finish_reason.as_deref(), Some("tool_calls"));
        let usage = reply.usage.unwrap();
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (11, 12));
        assert_eq!(usage.total_tokens, 23);

        let [first, second, third] = &reply.tool_calls[..] else {
            panic!("{:?}", reply.tool_calls);
        };
        assert_eq!((first.id.as_str(), first.arguments()), ("i1", r#"{"a":1}"#));
        assert_eq!(
            first.extra_content,
            Some(json!({"google": {"thought_signature": "sig"}}))
        );
        assert_eq!(second.arguments(), "{}");
        assert!(second.extra_content.is_none());
        assert!(second.id.starts_with("call_") && second.id != third.id);
    }

    #[test]
    fn every_ending_has_a_meaning() {
        let text = || json!([{"text": "par"}]);
        let calls = || json!([{"functionCall": {"name": "f"}}]);
        let end = |parts: Value, reason: &str| {
            read(candidate(parts, reason))
                .map(|reply| reply.finish_reason.unwrap())
                .map_err(|failure| {
                    assert!(failure.message.contains(reason), "{failure}");
                    failure.kind
                })
        };
        for (parts, reason, expected) in [
            (text(), "STOP", Ok("stop")),
            (json!([]), "STOP", Err(InvalidResponse)),
            (json!([]), "MAX_TOKENS", Ok("length")),
            (text(), "CONTINUATION", Err(InvalidResponse)),
            (json!([]), "CONTINUATION", Err(InvalidResponse)),
            (calls(), "CONTINUATION", Err(InvalidResponse)),
            // The agent does not run calls that end so.
            (calls(), "MAX_TOKENS", Ok("length")),
            (calls(), "SAFETY", Ok("content_filter")),
            (text(), "RECITATION", Ok("content_filter")),
            (json!([]), "SAFETY", Err(ContentFilter)),
            (json!([]), "BLOCKLIST", Err(ContentFilter)),
            (json!([]), "PROHIBITED_CONTENT", Err(ContentFilter)),
            (json!([]), "MALFORMED_FUNCTION_CALL", Err(InvalidResponse)),
            (calls(), "MALFORMED_FUNCTION_CALL", Err(InvalidResponse)),
            (calls(), "OTHER", Err(InvalidResponse)),
            (calls(), "SOMETHING_NEW", Err(InvalidResponse)),
        ] {
            assert_eq!(end(parts, reason), expected.map(String::from), "{reason}");
        }

        let blocked = json!({"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {}});
        let failure = read(blocked).unwrap_err();
        assert_eq!(failure.kind, ContentFilter);
        assert!(failure.message.contains("blockReason: SAFETY"));
        assert_eq!(read(json!({})).unwrap_err().kind, InvalidResponse);

        let done = candidate(json!([]), "STOP").to_string();
        assert!(GenerateContent::read(done.as_bytes(), true).is_ok());
    }

    async fn collect(server: &TestServer) -> Result<Vec<LlmEvent>, LlmFailure> {
        let config = config("gemini/gemini-4-argon").base_url(&server.base_url);
        let provider = GeminiProvider::new(config);
        let typed = |e: error::Error| e.llm_failure().expect("a typed failure").clone();
        let events = provider.chat_events(&[Message::user("Hi")], None).await;
        let mut events = events.map_err(typed)?;
        let mut all = Vec::new();
        while let Some(event) = events.next().await {
            all.push(event.map_err(typed)?);
        }
        Ok(all)
    }

    fn data(chunk: &Value) -> String {
        format!("data: {chunk}\r\n\r\n")
    }

    #[tokio::test]
    async fn a_stream_is_read_as_it_comes() {
        let chunk = |parts: Value| json!({"candidates": [{"content": {"parts": parts}}]});
        let chunks = [
            chunk(json!([{"text": "hmm", "thought": true}])),
            chunk(json!([{"text": "Hé"}])),
            chunk(json!([{"functionCall": {"name": "f", "args": {}}, "thoughtSignature": "s"}])),
            candidate(json!([{"text": "", "thoughtSignature": "late"}]), "STOP"),
        ];
        let wire: String = chunks.iter().map(data).collect();
        let array = Answer::json(chunks.to_vec().into());
        for (reply, deltas) in [(Answer::sse(wire.as_bytes().chunks(7)), 2), (array, 1)] {
            let server = TestServer::start([reply]).await;
            let events = collect(&server).await.unwrap();
            assert_eq!(events.len(), deltas + 1, "{events:?}");
            let Some(LlmEvent::Completed(reply)) = events.last() else {
                panic!("{events:?}");
            };
            assert_eq!(reply.content, "Hé");
            assert_eq!(reply.finish_reason.as_deref(), Some("tool_calls"));
            assert_eq!(reply.reasoning_content.as_deref(), Some("hmm"));
            assert!(reply.tool_calls[0].extra_content.is_some());

            let requests = server.requests();
            let head = &requests[0].head;
            let path = "post /v1/models/gemini-4-argon:streamgeneratecontent?alt=sse http";
            assert!(head.starts_with(path), "{head}");
            assert!(head.contains("x-goog-api-key: aiza-secret\r\n"));
            assert!(!head.contains("authorization"));
        }
    }

    #[tokio::test]
    async fn an_empty_usage_metadata_chunk_does_not_overwrite_earlier_usage() {
        assert!(usage(&json!({"usageMetadata": {}})).is_none());

        let first = json!({
            "candidates": [{"content": {"parts": [{"text": "Hello"}]}}],
            "usageMetadata": {
                "promptTokenCount": 12,
                "candidatesTokenCount": 7,
                "thoughtsTokenCount": 3,
                "totalTokenCount": 22,
            },
        });
        let mut last = candidate(json!([{"text": " world"}]), "STOP");
        last["usageMetadata"] = json!({});

        let wire = data(&first) + &data(&last);
        let server = TestServer::start([Answer::sse([wire])]).await;
        let events = collect(&server).await.unwrap();
        let Some(LlmEvent::Completed(reply)) = events.last() else {
            panic!("{events:?}");
        };
        assert_eq!(reply.content, "Hello world");
        let usage = reply.usage.clone().expect("earlier usage must be preserved");
        assert_eq!(
            (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens),
            (12, 10, 22)
        );
    }

    #[tokio::test]
    async fn a_stream_that_is_cut_or_fails_is_no_reply() {
        let call =
            json!({"candidates": [{"content": {"parts": [{"functionCall": {"name": "f"}}]}}]});
        let error = json!({"error": {"code": 503, "message": "m", "status": "UNAVAILABLE"}});
        let empty = candidate(json!([]), "MALFORMED_FUNCTION_CALL");
        for (tail, kind) in [
            (String::new(), Connection),
            (data(&error), Server),
            (data(&empty), InvalidResponse),
        ] {
            let server = TestServer::start([Answer::sse([data(&call), tail])]).await;
            assert_eq!(collect(&server).await.unwrap_err().kind, kind);
        }
    }

    #[tokio::test]
    async fn google_errors_are_typed_and_waited_for() {
        let error = |code: u16, status: &str, detail: Value| {
            json!({"error": {
                "code": code, "message": "no: AIza-secret", "status": status, "details": [detail],
            }})
            .to_string()
        };
        let retry = |delay: &str| json!({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay});
        let busy = |delay: &str| {
            let body = error(429, "RESOURCE_EXHAUSTED", retry(delay));
            Answer::new("429 Too Many Requests", "", &body)
        };
        let fine = || Answer::json(candidate(json!([{"text": "ok"}]), "STOP"));

        let server = TestServer::start([busy("0.001s"), fine()]).await;
        assert!(collect(&server).await.is_ok());
        assert_eq!(server.requests().len(), 2);

        let server = TestServer::start([busy("3600s"), fine()]).await;
        let failure = collect(&server).await.unwrap_err();
        assert_eq!(failure.kind, RateLimited);
        assert_eq!(failure.retry_after, Some(Duration::from_secs(3600)));
        assert_eq!(failure.message, "no: [redacted]");

        let info = json!({"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"});
        let body = error(400, "INVALID_ARGUMENT", info);
        let server = TestServer::start([Answer::new("400 Bad Request", "", &body)]).await;
        let failure = collect(&server).await.unwrap_err();
        assert_eq!((failure.kind, failure.status), (Authentication, Some(400)));
    }
}
