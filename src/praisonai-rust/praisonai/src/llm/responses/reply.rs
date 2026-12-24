//! The reply of the Responses API, whole or streamed.
//!
//! A stream fills the same [`Item`]s that a whole reply has. What is new after
//! an event is found by comparing them with what was reported before. So it does
//! not matter in which of its events a server sends a text, or how often.

use serde::de::{Deserializer, IgnoredAny, MapAccess, Visitor};
use serde_json::{json, Map, Value};

use super::super::driver::StreamReader;
use super::super::failure::{failure_from_error, find_error};
use super::super::reply::{arguments, array, invalid, string, token_counts, PartialCall, Reply};
use super::super::{LlmEvent, LlmResponse, Usage};
use super::EXTRA;
use crate::error::{LlmErrorKind, LlmFailure};

/// Read a complete reply. `may_be_empty`: see [`Reply::finish`].
pub(super) fn read(body: &[u8], may_be_empty: bool) -> Result<LlmResponse, LlmFailure> {
    let mut json = serde_json::Deserializer::from_slice(body);
    let body = (json.deserialize_map(News))
        .and_then(|news| json.end().map(|_| news))
        .or_else(|_| serde_json::from_slice(body))
        .map_err(|e| invalid(format!("the reply is not valid JSON: {e}")))?;
    let mut answer = Answer::new(may_be_empty);
    answer.end(body["status"].as_str(), &body)?;
    if !body["output"].is_array() {
        return Err(invalid("no output in the reply"));
    }
    answer.complete()
}

/// Reads a response without what it repeats of the request: with tools, most of it.
struct News;

impl<'de> Visitor<'de> for News {
    type Value = Value;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a response")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut response: A) -> Result<Value, A::Error> {
        let mut news = Map::new();
        while let Some(name) = response.next_key::<String>()? {
            if matches!(name.as_str(), "instructions" | "tools" | "text") {
                response.next_value::<IgnoredAny>()?;
            } else {
                news.insert(name, response.next_value()?);
            }
        }
        Ok(news.into())
    }
}

/// The readable part of a reply's reasoning and commentary: what goes to
/// `reasoning_content`. Items that were noted give the same text.
pub(super) fn readable<'a>(items: impl IntoIterator<Item = &'a Value>) -> String {
    let mut texts = Vec::new();
    for item in items {
        let lists = ["summary", "content"].map(|name| array(item.get(name)));
        let parts = lists.into_iter().flatten().chain([item]);
        texts.extend(parts.filter_map(|part| part["text"].as_str()));
    }
    texts.retain(|text| !text.is_empty());
    texts.join("\n\n")
}

/// A reply, whole or as far as it has been streamed.
#[derive(Default)]
pub(super) struct Answer {
    items: Vec<Item>,
    /// Bytes of the answer text that were reported.
    told: usize,
    /// Why the reply ended, as Chat Completions names it. Set by the last event.
    finish_reason: Option<&'static str>,
    usage: Option<Usage>,
    may_be_empty: bool,
}

/// One item of the output that we know. Others are for tools that run at
/// OpenAI, which are never offered.
struct Item {
    kind: ItemKind,
    /// Its `output_index` in the stream.
    index: Option<u64>,
    data: Value,
    /// Its text. That of a reasoning item is here only until `data` is whole.
    parts: Vec<Part>,
    /// Whether `data` is whole.
    is_done: bool,
    /// The number and ID it was finished under. A repeated start changes the others.
    done_as: (Option<u64>, Option<String>),
    /// Whether this is a message that is not part of the answer.
    is_commentary: bool,
    /// What was reported of a tool call.
    told: ToldCall,
}

#[derive(Clone, Copy, PartialEq)]
enum ItemKind {
    Message,
    Reasoning,
    Call,
}

struct Part {
    kind: PartKind,
    /// Its `content_index` or `summary_index`.
    index: Option<u64>,
    text: String,
    is_done: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum PartKind {
    Text,
    Refusal,
    Arguments,
    Summary,
    Thought,
}

#[derive(Clone, Copy, Default)]
struct ToldCall {
    /// Its number among the calls.
    number: usize,
    id: bool,
    name: bool,
    /// Bytes.
    arguments: usize,
}

impl ToldCall {
    /// The arguments turned out to be `whole`. If that is not how `streamed`
    /// goes on, nothing can be taken back, so no more of them is reported. The
    /// call runs with what the finished reply has.
    fn settle(&mut self, streamed: &str, whole: &str) {
        if !whole.starts_with(streamed) {
            contradicted("the arguments of a call");
            self.arguments = whole.len();
        }
    }
}

impl Item {
    /// `None` for an item that we do not know.
    fn new(index: Option<u64>, data: &Value) -> Option<Self> {
        let kind = match data["type"].as_str()? {
            "message" => ItemKind::Message,
            "reasoning" => ItemKind::Reasoning,
            "function_call" => ItemKind::Call,
            _ => return None,
        };
        let part = |(index, part): (u64, &Value)| {
            let (kind, text) = match part["type"].as_str()? {
                "output_text" => (PartKind::Text, &part["text"]),
                "refusal" => (PartKind::Refusal, &part["refusal"]),
                _ => return None,
            };
            Some(Part {
                kind,
                index: Some(index),
                text: text.as_str().unwrap_or_default().to_string(),
                is_done: false,
            })
        };
        let parts = match kind {
            ItemKind::Message => (0..)
                .zip(array(data.get("content")))
                .filter_map(part)
                .collect(),
            ItemKind::Reasoning => Vec::new(),
            ItemKind::Call => vec![Part {
                kind: PartKind::Arguments,
                index: None,
                // Some start with `{}`, and the arguments follow.
                text: arguments(data.get("arguments").filter(|a| **a != json!({}))),
                is_done: false,
            }],
        };
        Some(Self {
            kind,
            index,
            parts,
            is_done: false,
            done_as: (index, string(data.get("id"))),
            is_commentary: data["phase"] == "commentary",
            told: ToldCall::default(),
            data: match kind {
                ItemKind::Reasoning => data.clone(),
                // The text is in `parts`.
                _ => ["id", "call_id", "name", "phase", "status"]
                    .into_iter()
                    .filter_map(|name| Some((name.to_string(), data.get(name)?.clone())))
                    .collect(),
            },
        })
    }

    fn text(&self, kind: PartKind) -> String {
        let parts = self.parts.iter().filter(|part| part.kind == kind);
        parts.map(|part| part.text.as_str()).collect()
    }

    fn field(&self, name: &str) -> Option<String> {
        string(self.data.get(name))
    }

    fn id(&self) -> Option<&str> {
        filled(&self.data["id"])
    }

    fn call_id(&self) -> Option<&str> {
        filled(&self.data["call_id"])
    }

    /// Add to a part, or replace it by the whole of it. `None` for the index
    /// means the newest part.
    fn extend(&mut self, kind: PartKind, index: Option<u64>, text: &str, is_whole: bool) {
        if self.is_done {
            return;
        }
        let is_it = |part: &Part| part.kind == kind && (index.is_none() || part.index == index);
        let at = self.parts.iter().rposition(is_it).unwrap_or_else(|| {
            self.parts.push(Part {
                kind,
                index,
                text: String::new(),
                is_done: false,
            });
            self.parts.len() - 1
        });
        let part = &mut self.parts[at];
        if part.is_done {
            return;
        }
        if !is_whole {
            part.text.push_str(text);
        } else if text.starts_with(&part.text) {
            part.text = text.to_string();
        } else if kind == PartKind::Arguments && !text.is_empty() {
            self.told.settle(&part.text, text);
            part.text = text.to_string();
        }
        part.is_done = is_whole;
    }

    /// Take the finished item. What was streamed before may have been reported,
    /// so it stays if the item says something else. Only arguments do not: a tool
    /// must not run with wrong ones.
    fn finish(&mut self, mut whole: Self) {
        use PartKind::*;
        let continues = |kind| whole.text(kind).starts_with(&self.text(kind));
        let is_same = [Text, Refusal].into_iter().all(continues);
        let arguments = whole.text(Arguments);
        let is_left_out = self.kind == ItemKind::Call && arguments.is_empty();
        let may_change = self.text(Text).is_empty();
        whole.is_commentary = self.is_commentary || (may_change && whole.is_commentary);
        if !is_same || is_left_out {
            whole.parts = std::mem::take(&mut self.parts);
        } else {
            self.told.settle(&self.text(Arguments), &arguments);
        }
        for name in ["call_id", "name"] {
            if let (ItemKind::Call, Some(known)) = (self.kind, self.field(name)) {
                whole.data[name] = known.into();
            }
        }
        whole.index = self.index;
        whole.told = self.told;
        whole.is_done = true;
        *self = whole;
    }

    /// A reasoning item as it can be sent back, or if it is not whole, the text
    /// that is known of it.
    fn reasoning(self) -> Value {
        let mut data = self.data;
        if self.is_done {
            if let Some(data) = data.as_object_mut() {
                // A field may be left out, but not all of them may be null.
                data.retain(|name, value| name != "status" && !value.is_null());
            }
            return data;
        }
        let texts = |kind| -> Value {
            let parts = self.parts.iter().filter(|part| part.kind == kind);
            parts.map(|part| json!({"text": part.text})).collect()
        };
        json!({
            "type": "reasoning",
            "summary": texts(PartKind::Summary),
            "content": texts(PartKind::Thought),
        })
    }
}

/// What an event with a piece of text is about.
struct Piece<'a> {
    item: ItemKind,
    part: PartKind,
    index: Option<u64>,
    text: &'a str,
    /// Whether this is all of the part, not the next piece of it.
    is_whole: bool,
}

impl<'a> Piece<'a> {
    fn of(event: &'a Value) -> Option<Self> {
        use {ItemKind::*, PartKind::*};
        let name = event["type"].as_str()?.strip_prefix("response.")?;
        let (name, end) = name.rsplit_once('.')?;
        let (item, part, index, whole) = match name {
            "output_text" => (Message, Text, "content_index", "text"),
            "refusal" => (Message, Refusal, "content_index", "refusal"),
            "function_call_arguments" => (Call, Arguments, "", "arguments"),
            "reasoning_summary_text" => (Reasoning, Summary, "summary_index", "text"),
            "reasoning_text" => (Reasoning, Thought, "content_index", "text"),
            _ => return None,
        };
        let is_whole = match end {
            "delta" => false,
            "done" => true,
            _ => return None,
        };
        Some(Self {
            item,
            part,
            index: event[index].as_u64(),
            text: event[if is_whole { whole } else { "delta" }].as_str()?,
            is_whole,
        })
    }
}

impl Answer {
    /// The item that an event is about. Servers are less strict than OpenAI: some
    /// number every item 0, some leave out numbers or IDs, or change the IDs. A
    /// call is the same one whenever its `call_id` is.
    fn find(&self, kind: ItemKind, event: &Value, id: &Value) -> Option<usize> {
        let index = event["output_index"].as_u64();
        let id = filled(id);
        let call_id = filled(&event["item"]["call_id"]);
        let same_call =
            |item: &Item| item.kind == kind && call_id.is_some() && item.call_id() == call_id;
        // Until a call is done, a new `call_id` may still be a changed one.
        let is_other_call =
            |item: &Item| item.is_done && call_id.is_some() && item.call_id().is_some();
        let same_id = |item: &Item| {
            let fits = index.is_none() || item.index.is_none() || item.index == index;
            let fits = fits && !is_other_call(item);
            item.kind == kind && id.is_some() && item.id() == id && fits
        };
        let same_place = |item: &Item| {
            let is_other = id.is_some() && item.id().is_some();
            let fits = match index {
                Some(_) => item.index == index && !(item.is_done && is_other),
                None => !item.is_done,
            };
            item.kind == kind && fits && !is_other_call(item)
        };
        let items = &self.items;
        (items.iter().rposition(same_call))
            .or_else(|| items.iter().rposition(same_id))
            .or_else(|| items.iter().rposition(same_place))
    }

    fn push(&mut self, mut item: Item) -> &mut Item {
        item.told.number = self.calls().count();
        self.items.push(item);
        let last = self.items.len() - 1;
        &mut self.items[last]
    }

    fn calls(&self) -> impl Iterator<Item = &Item> {
        self.items.iter().filter(|item| item.kind == ItemKind::Call)
    }

    fn finish_item(&mut self, event: &Value) {
        let data = &event["item"];
        let Some(mut item) = Item::new(event["output_index"].as_u64(), data) else {
            return;
        };
        let known = self.find(item.kind, event, &data["id"]);
        // Some use one `call_id` for all calls. Said twice, a call is the same.
        let is_other = |old: &Item| {
            let [was, now] = [old, &item].map(|item| item.text(PartKind::Arguments));
            let json = |text: &str| serde_json::from_str::<Value>(text).ok();
            let is_same = was == now || json(&was).is_some_and(|was| Some(was) == json(&now));
            old.done_as.0 != item.done_as.0
                && old.done_as.1 != item.done_as.1
                && !now.is_empty()
                && !(is_same && old.field("name") == item.field("name"))
        };
        let is_new = |at: usize| {
            let mut same = self.calls().filter(|old| old.call_id() == item.call_id());
            item.kind == ItemKind::Call && is_other(&self.items[at]) && same.all(is_other)
        };
        match known {
            Some(at) if self.items[at].is_done && !is_new(at) => {}
            Some(at) if !self.items[at].is_done => self.items[at].finish(item),
            _ => {
                item.is_done = true;
                self.push(item);
            }
        }
    }

    fn extend(&mut self, event: &Value, piece: Piece<'_>) {
        let item = match self.find(piece.item, event, &event["item_id"]) {
            Some(at) => &mut self.items[at],
            // Its start was left out.
            None => {
                let kind = match piece.item {
                    ItemKind::Message => "message",
                    ItemKind::Reasoning => "reasoning",
                    ItemKind::Call => "function_call",
                };
                let start = json!({"type": kind, "id": event["item_id"]});
                let Some(item) = Item::new(event["output_index"].as_u64(), &start) else {
                    return;
                };
                self.push(item)
            }
        };
        item.extend(piece.part, piece.index, piece.text, piece.is_whole);
    }

    /// The reply has ended with this status.
    fn end(&mut self, status: Option<&str>, response: &Value) -> Result<(), LlmFailure> {
        if let Some(error) = error_in(response) {
            return Err(failure_from_error(error, None));
        }
        let cut = filled(&response["incomplete_details"]["reason"]);
        let reason = match status {
            Some("completed") | None if cut.is_none() => "stop",
            Some("completed" | "incomplete") | None => match cut {
                Some("content_filter") => "content_filter",
                // Whatever the limit was, this is not all of it.
                _ => "length",
            },
            Some("failed") => {
                return Err(LlmFailure::new(
                    LlmErrorKind::Server,
                    "the provider failed to complete the reply",
                ))
            }
            Some(other) => {
                return Err(invalid(format!(
                    "the reply is not complete (status: {other})"
                )))
            }
        };
        self.usage = response
            .get("usage")
            .and_then(|usage| token_counts(usage, "input_tokens", "output_tokens"));
        // Some servers leave it empty after a stream.
        let output = array(response.get("output"));
        let output: Vec<_> = (output.iter())
            .filter_map(|data| Item::new(None, data))
            .collect();
        if !output.is_empty() {
            self.replace_items(output);
        }
        self.finish_reason = Some(reason);
        self.answer_with_commentary();
        Ok(())
    }

    /// Use the items of the finished response instead of the streamed ones, and
    /// carry over what was reported of those.
    fn replace_items(&mut self, output: Vec<Item>) {
        let settled = self.settled().concat();
        let told = settled.get(..self.told).unwrap_or(&settled);
        let streamed = std::mem::replace(&mut self.items, output);
        for item in &mut self.items {
            item.is_done = true;
        }
        self.keep_what_is_left_out(&streamed);

        let all_text = |items: &[Item], with_commentary: bool| -> String {
            let items = items.iter();
            let items = items.filter(|item| with_commentary || !item.is_commentary);
            items.map(|item| item.text(PartKind::Text)).collect()
        };
        if !all_text(&self.items, false).starts_with(told) {
            if all_text(&self.items, true).starts_with(told) {
                // It was not marked as commentary before it was reported.
                for item in &mut self.items {
                    item.is_commentary = false;
                }
            } else {
                contradicted("text");
                self.told = usize::MAX;
            }
        }

        // The same calls, by their IDs, else by their places.
        let calls = streamed.into_iter().filter(|i| i.kind == ItemKind::Call);
        let mut calls: Vec<_> = calls.map(Some).collect();
        let mut next = calls.len();
        let ids: Vec<_> = self.calls().filter_map(|c| c.field("call_id")).collect();
        let item_ids: Vec<_> = self.calls().filter_map(|c| c.field("id")).collect();
        let new = self.items.iter_mut().filter(|i| i.kind == ItemKind::Call);
        for (place, call) in new.enumerate() {
            let id = call.field("call_id");
            let id_of = |old: &Option<Item>| old.as_ref()?.field("call_id");
            let same = |old: &Option<Item>| id.is_some() && id_of(old) == id;
            let fits = |old: &Item| {
                let names = [old, &*call].map(|call| call.field("name"));
                old.field("call_id").is_none_or(|id| !ids.contains(&id))
                    && (names.contains(&None) || names[0] == names[1])
            };
            let has_id = |old: &Option<Item>| {
                let id = |old: &Item| match old.is_done {
                    true => old.done_as.1.clone(),
                    false => old.field("id"),
                };
                let id = old.as_ref().and_then(id);
                id.is_some() && id == call.field("id")
            };
            let same_item = |old: &Option<Item>| has_id(old) && old.as_ref().is_some_and(fits);
            let at_place = || {
                let old = calls.get(place)?.as_ref()?;
                let is_other = old.field("id").is_some_and(|id| item_ids.contains(&id));
                (fits(old) && !is_other).then_some(place)
            };
            let at = (calls.iter().position(|old| same(old) && has_id(old)))
                .or_else(|| calls.iter().position(same))
                .or_else(|| calls.iter().position(same_item))
                .or_else(at_place);
            match at.and_then(|at| calls[at].take()) {
                Some(old) => {
                    call.told = old.told;
                    // Some leave out here what they said before.
                    for name in ["call_id", "name", "status"] {
                        if let (None, Some(known)) = (call.field(name), old.field(name)) {
                            call.data[name] = known.into();
                        }
                    }
                    let [was, now] = [&old, &*call].map(|c| c.text(PartKind::Arguments));
                    if now.is_empty() {
                        call.parts = old.parts;
                    } else {
                        call.told.settle(&was, &now);
                    }
                }
                None => {
                    call.told.number = next;
                    next += 1;
                }
            }
        }
    }

    /// Some leave out of the finished response what they said before.
    fn keep_what_is_left_out(&mut self, streamed: &[Item]) {
        for kind in [ItemKind::Message, ItemKind::Reasoning] {
            let old: Vec<_> = streamed.iter().filter(|i| i.kind == kind).collect();
            let new = self.items.iter_mut().filter(|i| i.kind == kind);
            let new: Vec<_> = new.collect();
            let may_go_by_place = old.len() == new.len();
            let new_ids: Vec<_> = new.iter().map(|new| new.field("id")).collect();
            for (place, new) in new.into_iter().enumerate() {
                let same = |old: &&Item| new.id().is_some() && old.id() == new.id();
                let at_place = || {
                    let old = *old.get(place).filter(|_| may_go_by_place)?;
                    (old.id().is_none() || new.id().is_none() || same(&old)).then_some(old)
                };
                // Some use one ID for all, which then says nothing.
                let mut with_id = old.iter().copied().filter(same);
                let is_shared = new_ids.iter().filter(|id| **id == new_ids[place]).count() > 1;
                let by_id = with_id
                    .next()
                    .filter(|_| !is_shared && with_id.next().is_none());
                let words = new.text(PartKind::Text);
                let by_words = || {
                    let mut old = old.iter().copied();
                    old.find(|old| !words.is_empty() && old.text(PartKind::Text) == words)
                };
                let old = by_id.or_else(at_place).or_else(by_words);
                let Some(old) = old.filter(|old| old.is_done) else {
                    continue;
                };
                for name in ["id", "phase", "encrypted_content"] {
                    // OpenAI says to use the one of the finished item.
                    let is_better = name == "encrypted_content" || new.field(name).is_none();
                    if let (true, Some(known)) = (is_better, old.field(name)) {
                        new.data[name] = known.into();
                    }
                }
                new.is_commentary = new.data["phase"] == "commentary";
            }
        }
    }

    /// If there is nothing else, commentary is the answer.
    fn answer_with_commentary(&mut self) {
        let says_more = |item: &Item| match item.kind {
            ItemKind::Message => {
                let has = |part: &Part| part.kind == PartKind::Refusal || !part.text.is_empty();
                !item.is_commentary && item.parts.iter().any(has)
            }
            ItemKind::Reasoning => false,
            ItemKind::Call => true,
        };
        if self.items.iter().any(says_more) {
            return;
        }
        let mut is_first = true;
        for item in self.items.iter_mut().filter(|item| item.is_commentary) {
            item.is_commentary = false;
            // Each is a text of its own.
            if let Some(part) = item.parts.iter_mut().find(|part| !part.text.is_empty()) {
                if !std::mem::take(&mut is_first) {
                    part.text.insert_str(0, "\n\n");
                }
            }
        }
    }

    /// The answer text up to the first part that can still grow. What comes after
    /// that has to wait, so that it is reported in its order.
    fn settled(&self) -> Vec<&str> {
        let is_over = self.finish_reason.is_some();
        let mut texts = Vec::new();
        let messages = self.items.iter().filter(|i| i.kind == ItemKind::Message);
        for message in messages.filter(|message| !message.is_commentary) {
            let is_done = is_over || message.is_done;
            for part in message.parts.iter().filter(|p| p.kind == PartKind::Text) {
                texts.push(part.text.as_str());
                if !is_done && !part.is_done {
                    return texts;
                }
            }
            if !is_done {
                break;
            }
        }
        texts
    }

    /// What was not reported yet.
    fn news(&mut self) -> Vec<LlmEvent> {
        let mut events = Vec::new();
        let (mut skip, mut text) = (self.told, String::new());
        for part in self.settled() {
            text.push_str(part.get(skip..).unwrap_or_default());
            skip = skip.saturating_sub(part.len());
        }
        if !text.is_empty() {
            self.told += text.len();
            events.push(LlmEvent::TextDelta(text));
        }
        for item in &mut self.items {
            // It has one part.
            let (ItemKind::Call, Some(part)) = (item.kind, item.parts.first()) else {
                continue;
            };
            let told = item.told;
            let new = |name: &str, told: bool| (!told).then(|| item.field(name)).flatten();
            let (id, name) = (new("call_id", told.id), new("name", told.name));
            let arguments = part.text.get(told.arguments..).unwrap_or_default();
            if id.is_none() && name.is_none() && arguments.is_empty() {
                continue;
            }
            item.told = ToldCall {
                number: told.number,
                id: told.id || id.is_some(),
                name: told.name || name.is_some(),
                arguments: part.text.len(),
            };
            events.push(LlmEvent::ToolCallDelta {
                index: told.number,
                id,
                name,
                arguments: arguments.to_string(),
            });
        }
        events
    }
}

/// A string that is not blank.
fn filled(value: &Value) -> Option<&str> {
    value.as_str().filter(|text| !text.trim().is_empty())
}

/// The error in a response or an event, below `error` or at the top level.
fn error_in(value: &Value) -> Option<&Value> {
    find_error(value).or_else(|| (value["type"] == "error").then_some(value))
}

fn contradicted(what: &str) {
    tracing::warn!("the finished reply differs from what was streamed of it: {what}");
}

impl StreamReader for Answer {
    // The first two repeat the instructions and all tools of the request.
    const IGNORED: &'static [&'static str] = &[
        "response.created",
        "response.in_progress",
        "response.content_part.added",
        "response.content_part.done",
    ];

    fn new(may_be_empty: bool) -> Self {
        Self {
            may_be_empty,
            ..Default::default()
        }
    }

    fn apply(&mut self, event: &Value) -> Result<Vec<LlmEvent>, LlmFailure> {
        let response = &event["response"];
        match event["type"].as_str() {
            Some("response.output_item.added") => {
                let index = event["output_index"].as_u64();
                if let Some(item) = Item::new(index, &event["item"]) {
                    let known = self.find(item.kind, event, &event["item"]["id"]);
                    let same = |old: Option<&str>, new: Option<&str>| new.is_some() && old == new;
                    match known.map(|at| &mut self.items[at]) {
                        // Said twice. What follows may be under its new ID.
                        Some(old) if same(old.call_id(), item.call_id()) => {
                            old.index = index.or(old.index);
                            old.data["id"] = event["item"]["id"].clone();
                        }
                        Some(old) if same(old.id(), item.id()) => {}
                        _ => {
                            self.push(item);
                        }
                    }
                }
            }
            Some("response.output_item.done") => self.finish_item(event),
            Some("response.completed") => {
                // Not every server gets both right, and the worse one counts.
                let worse = response["status"].as_str();
                let worse =
                    worse.filter(|status| matches!(*status, "incomplete" | "failed" | "cancelled"));
                self.end(worse, response)?;
            }
            Some("response.incomplete") => self.end(Some("incomplete"), response)?,
            Some("response.failed") => self.end(Some("failed"), response)?,
            None | Some("error") => {
                if let Some(error) = error_in(event) {
                    return Err(failure_from_error(error, None));
                }
            }
            // Other events repeat what these say, or are yet to be invented.
            Some(_) => match Piece::of(event) {
                Some(piece) => self.extend(event, piece),
                None => return Ok(Vec::new()),
            },
        }
        Ok(self.news())
    }

    fn is_done(&self) -> bool {
        self.finish_reason.is_some()
    }

    /// The event that ends the reply has everything, also the usage.
    fn is_over(&self) -> bool {
        self.is_done()
    }

    fn complete(&mut self) -> Result<LlmResponse, LlmFailure> {
        let answer = std::mem::take(self);
        let Some(reason) = answer.finish_reason else {
            return Err(LlmFailure::new(
                LlmErrorKind::Connection,
                "the stream ended before the reply was complete",
            ));
        };
        let mut parts = answer.items.iter().flat_map(|item| &item.parts);
        if parts.any(|part| part.kind == PartKind::Refusal) {
            let refusals = answer.items.iter().map(|i| i.text(PartKind::Refusal));
            let mut refusal: String = refusals.collect();
            if refusal.trim().is_empty() {
                refusal = "the model refused to answer".into();
            }
            return Err(LlmFailure::new(LlmErrorKind::Refusal, refusal));
        }

        let is_cut =
            |item: &Item| item.kind == ItemKind::Call && item.data["status"] == "incomplete";
        let finish_reason = match reason {
            "stop" if answer.items.iter().any(is_cut) => "length",
            "stop" if answer.calls().next().is_some() => "tool_calls",
            // Calls of an incomplete reply are not run.
            other => other,
        };
        let mut reply = Reply {
            finish_reason: Some(finish_reason.into()),
            usage: answer.usage,
            may_be_empty: answer.may_be_empty,
            ..Default::default()
        };
        // Reasoning and commentary as they came, and the places of the rest.
        let mut noted = Vec::new();
        // How many of them end with something that reasoning can lead to.
        let mut led_to = 0;
        for item in answer.items {
            match item.kind {
                ItemKind::Reasoning => noted.push(item.reasoning()),
                ItemKind::Message => {
                    let text = item.text(PartKind::Text);
                    if text.is_empty() {
                        continue;
                    }
                    let mut message = json!({"type": "message"});
                    if let Some(phase) = item.field("phase") {
                        message["phase"] = phase.into();
                    }
                    let is_blank = text.trim().is_empty();
                    if item.is_commentary {
                        message["text"] = text.into();
                    } else {
                        message["length"] = text.len().into();
                        reply.content.push_str(&text);
                    }
                    noted.push(message);
                    if !is_blank {
                        led_to = noted.len();
                    }
                }
                ItemKind::Call => {
                    noted.push(json!({"type": "function_call"}));
                    led_to = noted.len();
                    reply.calls.push(PartialCall {
                        id: item.field("call_id"),
                        name: item.field("name"),
                        arguments: item.text(PartKind::Arguments),
                        ..Default::default()
                    });
                }
            }
        }
        reply.reasoning = readable(&noted);
        // OpenAI refuses reasoning that led to nothing. Such an item stays, without
        // what makes it one to send, because its text is in the reply too.
        for (at, item) in noted.iter_mut().enumerate() {
            if at >= led_to || string(item.get("encrypted_content")).is_none() {
                item.as_object_mut()
                    .and_then(|item| item.remove("encrypted_content"));
            }
        }
        let is_needed = |item: &Value| {
            string(item.get("encrypted_content")).is_some() || item["phase"].is_string()
        };
        if let (Some(call), true) = (reply.calls.first_mut(), noted.iter().any(is_needed)) {
            call.extra_content = Some(json!({ EXTRA: { "items": noted } }));
        }
        reply.finish()
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use futures::StreamExt;

    use super::super::super::driver::{Driver, Wire};
    use super::super::super::endpoint::Endpoint;
    use super::super::super::http::{Service, OPENAI};
    use super::super::super::test_server::{Reply as Answered, TestServer};
    use super::super::super::{LlmConfig, LlmRequest, Message};
    use super::*;
    use LlmErrorKind::*;

    #[test]
    fn what_a_response_repeats_of_the_request_does_not_matter() {
        let mut body = json!({"status": "completed", "output": [text("Hi")]});
        for repeated in [
            json!(null),
            json!("tools"),
            json!([{"text": {"tools": [1]}}]),
        ] {
            for name in ["instructions", "tools", "text"] {
                body[name] = repeated.clone();
            }
            let reply = super::read(body.to_string().as_bytes(), false).unwrap();
            assert_eq!(reply.content, "Hi");
        }
        // Whatever is not a response is reported as before.
        for (body, message) in [
            ("[{\"error\": {\"message\": \"busy\"}}]", "busy"),
            ("[]", "no output in the reply"),
            ("{\"tools\": [}", "not valid JSON"),
            ("{\"output\": []} {}", "not valid JSON"),
        ] {
            let failure = super::read(body.as_bytes(), false).unwrap_err();
            assert!(failure.message.contains(message), "{body}: {failure:?}");
        }
    }

    fn text(text: &str) -> Value {
        json!({"type": "message", "id": format!("msg_{text}"), "status": "completed",
               "role": "assistant",
               "content": [{"type": "output_text", "text": text, "annotations": []}]})
    }

    fn phase(phase: &str, words: &str) -> Value {
        let mut message = text(words);
        message["phase"] = json!(phase);
        message
    }

    fn refusal(words: &str) -> Value {
        json!({"type": "message", "id": "msg_no", "role": "assistant",
               "content": [{"type": "refusal", "refusal": words}]})
    }

    fn call(id: &str, name: &str, arguments: &str) -> Value {
        json!({"type": "function_call", "id": format!("fc_{id}"), "status": "completed",
               "call_id": id, "name": name, "arguments": arguments})
    }

    fn reasoning(id: &str, summary: &[&str], encrypted: Value) -> Value {
        let summary = summary
            .iter()
            .map(|s| json!({"type": "summary_text", "text": s}));
        json!({"type": "reasoning", "id": id, "status": "completed",
               "summary": summary.collect::<Vec<_>>(), "encrypted_content": encrypted})
    }

    fn response(output: Value) -> Value {
        json!({"id": "resp_1", "object": "response", "status": "completed", "error": null,
               "incomplete_details": null, "output": output,
               "usage": {"input_tokens": 5, "input_tokens_details": {"cached_tokens": 1},
                         "output_tokens": 3, "output_tokens_details": {"reasoning_tokens": 2},
                         "total_tokens": 8}})
    }

    fn incomplete(reason: Value, output: Value) -> Value {
        let mut response = response(output);
        response["status"] = json!("incomplete");
        response["incomplete_details"] = json!({ "reason": reason });
        response
    }

    fn failed(error: Value) -> Value {
        let mut response = response(json!([]));
        response["status"] = json!("failed");
        response["error"] = error;
        response
    }

    fn read(body: &Value) -> Result<LlmResponse, LlmFailure> {
        super::read(body.to_string().as_bytes(), false)
    }

    /// The events and the reply of a stream.
    fn feed(events: &[Value]) -> (Vec<LlmEvent>, Result<LlmResponse, LlmFailure>) {
        let mut answer = Answer::new(false);
        let mut news = Vec::new();
        for event in events {
            match answer.apply(event) {
                Ok(new) => news.extend(new),
                Err(failure) => return (news, Err(failure)),
            }
        }
        (news, answer.complete())
    }

    /// Events, short: a text, or `[index, id, name, arguments]`.
    fn short(events: &[LlmEvent]) -> Value {
        let short = events.iter().map(|event| match event {
            LlmEvent::TextDelta(text) => json!(text),
            LlmEvent::ToolCallDelta {
                index,
                id,
                name,
                arguments,
            } => json!([index, id, name, arguments]),
            _ => json!("end"),
        });
        short.collect()
    }

    /// What the events add up to: the text, and the calls.
    fn sum(events: &[LlmEvent]) -> (String, Vec<[String; 3]>) {
        let (mut content, mut calls) = (String::new(), Vec::<[String; 3]>::new());
        for event in events {
            match event {
                LlmEvent::TextDelta(text) => {
                    assert!(!text.is_empty());
                    content.push_str(text);
                }
                LlmEvent::ToolCallDelta {
                    index,
                    id,
                    name,
                    arguments,
                } => {
                    if calls.len() <= *index {
                        calls.resize(index + 1, Default::default());
                    }
                    let told = [id.as_deref(), name.as_deref(), Some(arguments)];
                    for (sum, more) in calls[*index].iter_mut().zip(told) {
                        sum.push_str(more.unwrap_or_default());
                    }
                }
                _ => {}
            }
        }
        (content, calls)
    }

    fn assert_adds_up(events: &[LlmEvent], reply: &LlmResponse, what: &str) {
        let calls = reply.tool_calls.iter();
        let calls = calls.map(|c| [c.id.clone(), c.name().into(), c.arguments().into()]);
        assert_eq!(
            sum(events),
            (reply.content.clone(), calls.collect()),
            "{what}"
        );
    }

    fn event(name: &str, at: usize, more: Value) -> Value {
        let mut event = json!({"type": format!("response.{name}"), "output_index": at});
        for (key, value) in more.as_object().unwrap() {
            event[key] = value.clone();
        }
        event
    }

    fn end(response: &Value) -> Value {
        let status = response["status"].as_str().unwrap();
        json!({"type": format!("response.{status}"), "response": response})
    }

    /// Which events a server sends of those that say the same.
    #[derive(Clone, Copy, Debug)]
    struct Server {
        added: bool,
        deltas: bool,
        parts_done: bool,
        items_done: bool,
        /// The last event has the output.
        output: bool,
        ids: bool,
        /// All items at once, piece by piece.
        interleaved: bool,
    }

    /// The events of one item, as OpenAI sends them.
    fn item_events(at: usize, item: &Value, server: Server) -> Vec<Value> {
        let mut events = Vec::new();
        let started = match item["type"].as_str().unwrap() {
            "message" => json!({"content": []}),
            "reasoning" => json!({"summary": [], "encrypted_content": "not all of it"}),
            _ => json!({"arguments": ""}),
        };
        let mut start = item.clone();
        start["status"] = json!("in_progress");
        for (key, value) in started.as_object().unwrap() {
            start[key] = value.clone();
        }
        if server.added {
            events.push(event("output_item.added", at, json!({ "item": start })));
        }
        let mut piece = |name: &str, place: Value, whole: &str, words: &str| {
            let mut say = |end: &str, key: &str, text: String| {
                let mut say = event(&format!("{name}.{end}"), at, place.clone());
                say[key] = json!(text);
                if server.ids {
                    say["item_id"] = item["id"].clone();
                }
                events.push(say);
            };
            if server.deltas {
                for c in words.chars() {
                    say("delta", "delta", c.to_string());
                }
            }
            if server.parts_done {
                say("done", whole, words.to_string());
            }
        };
        for (i, part) in array(item.get("content")).iter().enumerate() {
            let place = json!({ "content_index": i });
            match part["type"].as_str().unwrap() {
                "output_text" => {
                    piece("output_text", place, "text", part["text"].as_str().unwrap())
                }
                "refusal" => {
                    let words = part["refusal"].as_str().unwrap();
                    piece("refusal", place, "refusal", words)
                }
                _ => {
                    let words = part["text"].as_str().unwrap();
                    piece("reasoning_text", place, "text", words)
                }
            }
        }
        for (i, part) in array(item.get("summary")).iter().enumerate() {
            let place = json!({ "summary_index": i });
            let words = part["text"].as_str().unwrap();
            piece("reasoning_summary_text", place, "text", words);
        }
        if let Some(words) = item["arguments"].as_str() {
            piece("function_call_arguments", json!({}), "arguments", words);
        }
        if server.items_done {
            events.push(event("output_item.done", at, json!({ "item": item })));
        }
        events
    }

    fn stream_of(response: &Value, server: Server) -> Vec<Value> {
        let output = response["output"].as_array().unwrap();
        let mut events = vec![
            json!({"type": "response.created", "response": {"status": "in_progress", "output": []}}),
        ];
        let items = output.iter().enumerate();
        let mut items: Vec<_> = items
            .map(|(at, item)| item_events(at, item, server).into_iter())
            .collect();
        if server.interleaved {
            // They start in their order, and grow together.
            while items.iter().any(|item| item.len() > 0) {
                events.extend(items.iter_mut().filter_map(Iterator::next));
            }
        } else {
            events.extend(items.into_iter().flatten());
        }
        let mut last = response.clone();
        if !server.output {
            last["output"] = json!([]);
        }
        events.push(end(&last));
        events
    }

    const OPENAI_ITSELF: Server = Server {
        added: true,
        deltas: true,
        parts_done: true,
        items_done: true,
        output: true,
        ids: true,
        interleaved: false,
    };

    /// Replies with everything that there is.
    fn replies() -> Vec<Value> {
        let sealed = || json!("sealed");
        let thinks = |id: &str| reasoning(id, &["First.", "Thén."], sealed());
        let mut open = reasoning("rs_o", &[], json!(null));
        open["content"] = json!([{"type": "reasoning_text", "text": "In the open."}]);
        let mut two_parts = text("one ");
        two_parts["content"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type": "output_text", "text": "twö"}));
        let calls = || {
            vec![
                thinks("rs_1"),
                phase("commentary", "I look."),
                call("a", "f", "{\"x\":\"é\"}"),
                thinks("rs_2"),
                call("b", "f", "{\"x\":\"é\"}"),
                call("c", "g", "{}"),
            ]
        };
        vec![
            response(json!([text("Héllo")])),
            response(json!([open, two_parts, text("three")])),
            response(json!(calls())),
            response(json!([text("Let me see."), call("a", "f", "{}")])),
            response(json!([
                thinks("rs_1"),
                phase("commentary", "Hm."),
                phase("final_answer", "Yes.")
            ])),
            response(json!([
                phase("commentary", "A."),
                phase("commentary", "B.")
            ])),
            incomplete(json!("max_output_tokens"), json!([text("Hal")])),
            incomplete(json!("max_output_tokens"), json!(calls())),
            incomplete(json!("max_output_tokens"), json!([thinks("rs_1")])),
            incomplete(json!("content_filter"), json!([text("Hal")])),
            response(json!([text("a"), {"type": "web_search_call", "id": "ws"}, text("b")])),
        ]
    }

    #[test]
    fn a_streamed_reply_is_the_same_as_a_whole_one() {
        for reply in replies() {
            let whole = read(&reply).unwrap();
            for bits in 0..128u8 {
                let is = |bit: u8| bits & (1 << bit) != 0;
                let server = Server {
                    added: is(0),
                    deltas: is(1),
                    parts_done: is(2),
                    items_done: is(3),
                    output: is(4),
                    ids: is(5),
                    interleaved: is(6),
                };
                // Names, phases and what is encrypted are said only there.
                if !(server.items_done || server.output) {
                    continue;
                }
                let what = format!("{reply} {server:?}");
                let (events, streamed) = feed(&stream_of(&reply, server));
                let streamed = streamed.unwrap();
                assert_adds_up(&events, &streamed, &what);
                // Without its start, the text has gone out before the phase is known.
                let is_late = !server.added && (server.deltas || server.parts_done);
                if !(is_late && reply.to_string().contains("commentary")) {
                    assert_eq!(format!("{streamed:?}"), format!("{whole:?}"), "{what}");
                }
            }
        }
    }

    #[test]
    fn a_whole_reply_is_read() {
        let summary = ["Why.", "", "How."];
        let output = json!([
            reasoning("rs_1", &summary, json!("sealed")),
            phase("commentary", "I look."),
            phase("final_answer", "Hé"),
            call("a", "f", "{\"x\":1}"),
            call("b", "g", ""),
        ]);
        let reply = read(&response(output)).unwrap();
        assert_eq!(reply.content, "Hé");
        let readable = "Why.\n\nHow.\n\nI look.";
        assert_eq!(reply.reasoning_content.as_deref(), Some(readable));
        assert_eq!(reply.finish_reason.as_deref(), Some("tool_calls"));
        let usage = reply.usage.unwrap();
        let counts = [
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens,
        ];
        assert_eq!(counts, [5, 3, 8]);

        let [a, b] = &reply.tool_calls[..] else {
            panic!("not two calls");
        };
        // Not the `id` of the item.
        assert_eq!((a.id.as_str(), a.arguments()), ("a", "{\"x\":1}"));
        assert_eq!((b.id.as_str(), b.arguments()), ("b", "{}"));
        let mut thought = reasoning("rs_1", &summary, json!("sealed"));
        thought.as_object_mut().unwrap().remove("status");
        let noted = json!([
            thought,
            {"type": "message", "phase": "commentary", "text": "I look."},
            {"type": "message", "phase": "final_answer", "length": 3},
            {"type": "function_call"},
            {"type": "function_call"},
        ]);
        let extra = a.extra_content.as_ref().unwrap();
        assert_eq!(extra, &json!({EXTRA: {"items": noted}}));
        assert_eq!(super::readable(noted.as_array().unwrap()), readable);
        assert!(b.extra_content.is_none());
    }

    #[test]
    fn only_what_would_be_lost_is_noted() {
        let noted = |output: Value| {
            let reply = read(&response(output)).unwrap();
            let extra = reply.tool_calls.into_iter().find_map(|c| c.extra_content);
            extra.map(|extra| extra[EXTRA]["items"].clone())
        };
        let asks = || call("a", "f", "{}");
        assert_eq!(noted(json!([text("a"), asks()])), None);
        assert_eq!(
            noted(json!([reasoning("r", &["a"], json!(null)), asks()])),
            None
        );
        assert_eq!(
            noted(json!([reasoning("r", &["a"], json!("")), asks()])),
            None
        );
        // Nothing can follow a reply without calls that needs it.
        assert_eq!(
            noted(json!([reasoning("r", &[], json!("s")), text("a")])),
            None
        );
        let with_phase = noted(json!([
            reasoning("r", &["a"], json!(null)),
            phase("commentary", "b"),
            phase("commentary", ""),
            asks()
        ]));
        let kept = |id: &str, text: &str, encrypted: Option<&str>| {
            let mut item = json!({"type": "reasoning", "id": id,
                                  "summary": [{"type": "summary_text", "text": text}]});
            if let Some(encrypted) = encrypted {
                item["encrypted_content"] = json!(encrypted);
            }
            item
        };
        let expected = json!([
            kept("r", "a", None),
            {"type": "message", "phase": "commentary", "text": "b"},
            {"type": "function_call"},
        ]);
        assert_eq!(with_phase, Some(expected));
        // OpenAI refuses reasoning with nothing after it.
        let last = noted(json!([
            reasoning("r", &["a"], json!("s")),
            asks(),
            reasoning("l", &["b"], json!("s")),
            text(" "),
        ]));
        let expected = json!([
            kept("r", "a", Some("s")),
            {"type": "function_call"},
            kept("l", "b", None),
            {"type": "message", "length": 1},
        ]);
        assert_eq!(last, Some(expected));
    }

    #[test]
    fn commentary_is_the_answer_only_if_there_is_no_other() {
        let comments = || json!([phase("commentary", "A."), phase("commentary", "B.")]);
        let reply = read(&response(comments())).unwrap();
        assert_eq!(reply.content, "A.\n\nB.");
        assert_eq!(reply.reasoning_content, None);
        let (events, _) = feed(&stream_of(&response(comments()), OPENAI_ITSELF));
        assert_eq!(short(&events), json!(["A.\n\nB."]));

        for other in [phase("final_answer", "C."), call("a", "f", "{}")] {
            let mut output = comments();
            output.as_array_mut().unwrap().push(other);
            let reply = read(&response(output)).unwrap();
            assert_eq!(reply.reasoning_content.as_deref(), Some("A.\n\nB."));
        }
    }

    #[test]
    fn a_stream_reports_every_piece_when_it_comes() {
        let output = json!([
            reasoning("rs_1", &["Hm"], json!("sealed")),
            text("Hé"),
            call("a", "f", "{}"),
            call("b", "g", "{}"),
        ]);
        let (events, reply) = feed(&stream_of(&response(output), OPENAI_ITSELF));
        let expected = json!([
            "H",
            "é",
            [0, "a", "f", ""],
            [0, null, null, "{"],
            [0, null, null, "}"],
            [1, "b", "g", ""],
            [1, null, null, "{"],
            [1, null, null, "}"],
        ]);
        assert_eq!(short(&events), expected);
        // That of the start is not whole.
        let extra = reply.unwrap().tool_calls[0].extra_content.clone().unwrap();
        assert_eq!(extra[EXTRA]["items"][0]["encrypted_content"], "sealed");
    }

    #[test]
    fn interleaved_items_are_told_apart() {
        let added = |at, item: Value| event("output_item.added", at, json!({ "item": item }));
        let done = |at, item: Value| event("output_item.done", at, json!({ "item": item }));
        let more = |at, delta: &str| {
            event(
                "function_call_arguments.delta",
                at,
                json!({ "delta": delta }),
            )
        };
        let say = |at, delta: &str| {
            event(
                "output_text.delta",
                at,
                json!({"content_index": 0, "delta": delta}),
            )
        };
        let events = [
            added(0, call("a", "f", "")),
            added(1, text("")),
            added(2, call("b", "g", "")),
            added(3, text("")),
            more(2, "{\"y\""),
            // Its place is after a text that still grows.
            say(3, "third"),
            more(0, "{\"x\""),
            say(1, "first, "),
            more(2, ":2}"),
            say(1, "second, "),
            more(0, ":1}"),
            done(1, text("first, second, ")),
            end(&response(json!([]))),
        ];
        let (events, reply) = feed(&events);
        let expected = json!([
            [0, "a", "f", ""],
            [1, "b", "g", ""],
            [1, null, null, "{\"y\""],
            [0, null, null, "{\"x\""],
            "first, ",
            [1, null, null, ":2}"],
            "second, ",
            [0, null, null, ":1}"],
            "third",
        ]);
        assert_eq!(short(&events), expected);
        let reply = reply.unwrap();
        assert_eq!(reply.content, "first, second, third");
        assert_adds_up(&events, &reply, "interleaved");
    }

    #[test]
    fn servers_that_number_carelessly_are_understood() {
        // Every item is number 0, and has an ID that is right.
        let reply = response(json!([
            text("a"),
            call("a", "f", "{\"x\":1}"),
            call("b", "g", "{\"y\":2}")
        ]));
        for output in [true, false] {
            let server = Server {
                output,
                ..OPENAI_ITSELF
            };
            for change in [
                |event: &mut Value| event["output_index"] = json!(0),
                |event: &mut Value| event["output_index"] = json!(null),
                |event: &mut Value| event["output_index"] = json!(u64::MAX),
                // A new ID in every event.
                |event: &mut Value| {
                    if event["item_id"].is_string() {
                        event["item_id"] = json!(event.to_string());
                    }
                },
                |event: &mut Value| event["content_index"] = json!(null),
            ] {
                let mut events = stream_of(&reply, server);
                events.iter_mut().for_each(change);
                let (events, streamed) = feed(&events);
                let streamed = streamed.unwrap();
                assert_adds_up(&events, &streamed, "numbers");
                let whole = read(&reply).unwrap();
                assert_eq!(format!("{streamed:?}"), format!("{whole:?}"));
            }
        }
    }

    #[test]
    fn what_was_said_twice_counts_once() {
        let reply = response(json!([text("ab"), call("a", "f", "{}")]));
        let twice: Vec<Value> = stream_of(&reply, OPENAI_ITSELF)
            .into_iter()
            .flat_map(|event| {
                let is_delta = event["type"].as_str().unwrap().ends_with("delta");
                std::iter::repeat_n(event, if is_delta { 1 } else { 2 })
            })
            .collect();
        let (events, streamed) = feed(&twice[..twice.len() - 1]);
        assert_adds_up(&events, &streamed.unwrap(), "twice");
    }

    #[test]
    fn the_finished_response_is_the_truth() {
        let start = |words: &str, arguments: &str| {
            vec![
                event("output_text.delta", 0, json!({ "delta": words })),
                event(
                    "output_item.added",
                    1,
                    json!({"item": call("a", "f", arguments)}),
                ),
            ]
        };
        let truth = response(json!([text("right"), call("a", "f", "{\"x\":1}")]));
        let mut events = start("wrong", "{\"y");
        events.push(end(&truth));
        let (events, reply) = feed(&events);
        // Nothing can be taken back, and nothing is added to it.
        assert_eq!(short(&events), json!(["wrong", [0, "a", "f", "{\"y"]]));
        let reply = reply.unwrap();
        assert_eq!(reply.content, "right");
        assert_eq!(reply.tool_calls[0].arguments(), "{\"x\":1}");

        // The rest of both, and a call that was never streamed.
        let truth = response(json!([
            call("new", "g", "{}"),
            text("right"),
            call("a", "f", "{\"x\":1}")
        ]));
        let mut events = start("rig", "{\"x");
        events.push(end(&truth));
        let (events, reply) = feed(&events);
        let rest = short(&events[2..]);
        assert_eq!(
            rest,
            json!(["ht", [1, "new", "g", "{}"], [0, null, null, "\":1}"]])
        );
        assert_eq!(reply.unwrap().tool_calls.len(), 2);
    }

    /// Calls as `[id, arguments]`.
    fn ran(reply: &LlmResponse) -> Value {
        let calls = reply.tool_calls.iter();
        calls.map(|c| json!([c.id, c.arguments()])).collect()
    }

    #[test]
    fn whole_arguments_replace_those_that_were_streamed() {
        let more = |delta: &str| {
            let delta = json!({"item_id": "fc_a", "delta": delta});
            event("function_call_arguments.delta", 0, delta)
        };
        let part_done = |arguments: &str| {
            let whole = json!({"item_id": "fc_a", "arguments": arguments});
            event("function_call_arguments.done", 0, whole)
        };
        let item_done = |arguments: &str| {
            let item = json!({"item": call("a", "f", arguments)});
            event("output_item.done", 0, item)
        };
        let right = "{\"x\":1}";
        for (started, ends, expected) in [
            // The deltas repeat what the item started with.
            (right, vec![part_done(right)], right),
            (right, vec![item_done(right)], right),
            (right, vec![part_done(right), item_done(right)], right),
            // Something else, shorter or longer.
            ("{\"yy\":22", vec![part_done(right)], right),
            (
                "",
                vec![item_done("{\"x\":1, \"y\":[2, 3, 4]}")],
                "{\"x\":1, \"y\":[2, 3, 4]}",
            ),
            // The item has the last word.
            ("[", vec![part_done("{\"x\":2}"), item_done(right)], right),
            // It is left out, or continues what was streamed.
            ("", vec![part_done(""), item_done("")], right),
            ("", vec![part_done(right), item_done(right)], right),
        ] {
            let item = json!({"item": call("a", "f", started)});
            let mut events = vec![event("output_item.added", 0, item), more(right)];
            let (streamed, _) = feed(&events);
            events.extend(ends);
            // Late, and not told or added.
            events.push(more("late"));
            events.push(end(&response(json!([]))));
            let (told, reply) = feed(&events);
            let reply = reply.unwrap();
            assert_eq!(ran(&reply), json!([["a", expected]]), "{events:?}");
            // Nothing can be taken back, and nothing is added to it.
            if sum(&streamed).1[0][2] != expected {
                assert_eq!(short(&told), short(&streamed));
            } else {
                assert_adds_up(&told, &reply, "the same");
            }
        }
    }

    #[test]
    fn a_call_is_known_by_its_call_id() {
        let say = |name: &str, at: Value, item: &Value| {
            let mut say = event(name, 0, json!({ "item": item }));
            say["output_index"] = at;
            say
        };
        let done = |at: Value, item: &Value| say("output_item.done", at, item);
        let renamed = |id: Value, item: &Value| {
            let mut item = item.clone();
            item["id"] = id;
            item
        };
        let a = call("a", "f", "{\"x\":1}");
        let mut start = call("a", "f", "");
        start["status"] = json!("in_progress");
        for id in [json!("fc_other"), json!(null)] {
            let again = renamed(id.clone(), &a);
            let start_again = renamed(id.clone(), &start);
            for at in [json!(0), json!(1), json!(null)] {
                if at.is_null() && id.is_null() {
                    continue; // Nothing says whose arguments they are.
                }
                let mut more = event(
                    "function_call_arguments.delta",
                    0,
                    json!({"item_id": id, "delta": "{\"x\":1}"}),
                );
                more["output_index"] = at.clone();
                let last = || end(&response(json!([])));
                let first = || say("output_item.added", json!(0), &start);
                let second = || say("output_item.added", at.clone(), &start_again);
                for events in [
                    vec![done(json!(0), &a), done(at.clone(), &again), last()],
                    vec![first(), done(at.clone(), &again), last()],
                    vec![
                        first(),
                        done(json!(0), &a),
                        done(at.clone(), &again),
                        last(),
                    ],
                    // All of it again, or a new start before anything else.
                    vec![
                        first(),
                        done(json!(0), &a),
                        second(),
                        more.clone(),
                        done(at.clone(), &again),
                        last(),
                    ],
                    vec![first(), second(), more, done(at.clone(), &again), last()],
                ] {
                    let (told, reply) = feed(&events);
                    let reply = reply.unwrap();
                    assert_eq!(ran(&reply), json!([["a", "{\"x\":1}"]]), "{events:?}");
                    assert_adds_up(&told, &reply, "again");
                }
            }
        }
        // The same request twice is two calls, however carelessly they are numbered.
        let b = call("b", "f", "{\"x\":1}");
        let with_id = |id: Value| (renamed(id.clone(), &a), renamed(id, &b));
        for (a, b) in [
            (a.clone(), b.clone()),
            with_id(json!(null)),
            with_id(json!("fc")),
        ] {
            for at in [json!(0), json!(1), json!(null)] {
                let events = [done(json!(0), &a), done(at, &b), end(&response(json!([])))];
                let (told, reply) = feed(&events);
                let reply = reply.unwrap();
                let both = json!([["a", "{\"x\":1}"], ["b", "{\"x\":1}"]]);
                assert_eq!(ran(&reply), both, "{events:?}");
                assert_adds_up(&told, &reply, "two calls");
            }
        }
    }

    #[test]
    fn commentary_that_was_not_marked_in_time_stays_in_the_answer() {
        let output = json!([phase("commentary", "I look. "), call("a", "f", "{}")]);
        let server = Server {
            added: false,
            ..OPENAI_ITSELF
        };
        for output_at_end in [true, false] {
            let server = Server {
                output: output_at_end,
                ..server
            };
            let (events, reply) = feed(&stream_of(&response(output.clone()), server));
            let reply = reply.unwrap();
            assert_adds_up(&events, &reply, "late");
            assert_eq!(reply.content, "I look. ");
            assert_eq!(reply.reasoning_content, None);
            let extra = reply.tool_calls[0].extra_content.as_ref().unwrap();
            let expected = json!({"type": "message", "phase": "commentary", "length": 8});
            assert_eq!(extra[EXTRA]["items"][0], expected);
        }
    }

    #[test]
    fn a_refusal_is_a_failure() {
        for (output, message) in [
            (json!([refusal("I can't.")]), "I can't."),
            (json!([text("Sure, "), refusal("No.")]), "No."),
            (
                json!([refusal(""), call("a", "f", "{}")]),
                "the model refused to answer",
            ),
        ] {
            let reply = response(output);
            let whole = read(&reply).unwrap_err();
            assert_eq!((whole.kind, whole.message.as_str()), (Refusal, message));
            for output in [true, false] {
                let server = Server {
                    output,
                    ..OPENAI_ITSELF
                };
                let (_, streamed) = feed(&stream_of(&reply, server));
                assert_eq!(streamed.unwrap_err(), whole);
            }
        }
    }

    #[test]
    fn an_incomplete_reply_is_marked_and_its_calls_are_not_run() {
        let asks = || json!([call("a", "rm", "{\"path\": \"/")]);
        for (reason, output, known) in [
            ("max_output_tokens", json!([text("a")]), Ok("length")),
            ("max_output_tokens", asks(), Ok("length")),
            ("max_output_tokens", json!([]), Ok("length")),
            ("content_filter", json!([text("a")]), Ok("content_filter")),
            ("content_filter", asks(), Ok("content_filter")),
            ("content_filter", json!([]), Err(ContentFilter)),
            ("reasoning_deadline_exceeded", asks(), Ok("length")),
        ] {
            let reply = incomplete(json!(reason), output);
            let (_, streamed) = feed(&stream_of(&reply, OPENAI_ITSELF));
            for answer in [read(&reply), streamed] {
                let ended = answer.map(|answer| {
                    let reason = answer.finish_reason;
                    assert!(crate::agent::is_cut(reason.as_deref()));
                    reason.unwrap()
                });
                let ended = ended.as_deref().map_err(|failure| failure.kind);
                assert_eq!(ended, known, "{reason}");
            }
        }
        // Neither a reason nor the right event.
        let mut reply = incomplete(json!(null), asks());
        reply["incomplete_details"] = json!(null);
        let event = json!({"type": "response.completed", "response": reply});
        for answer in [read(&reply), feed(&[event]).1] {
            assert_eq!(answer.unwrap().finish_reason.as_deref(), Some("length"));
        }
        let mut asks = call("a", "f", "{}");
        asks["status"] = json!("incomplete");
        let answer = read(&response(json!([asks]))).unwrap();
        assert_eq!(answer.finish_reason.as_deref(), Some("length"));
    }

    #[test]
    fn failures_are_typed_by_their_code() {
        for (code, kind) in [
            (json!("server_error"), Server),
            (json!("rate_limit_exceeded"), RateLimited),
            (json!("insufficient_quota"), QuotaExceeded),
            (json!("context_length_exceeded"), ContextLength),
            (json!("vector_store_timeout"), Timeout),
            (json!("invalid_prompt"), InvalidRequest),
            (json!("image_too_large"), InvalidRequest),
            (json!("bio_policy"), ContentFilter),
            (json!("misalignment_policy_violation"), ContentFilter),
            (json!("from_the_future"), InvalidResponse),
            (json!(null), InvalidResponse),
        ] {
            let error = json!({"code": code, "message": "No.", "param": null});
            let mut top_level = error.clone();
            top_level["type"] = json!("error");
            let reply = failed(error.clone());
            for failure in [
                read(&reply).unwrap_err(),
                read(&json!({ "error": error })).unwrap_err(),
                read(&top_level).unwrap_err(),
                feed(&[end(&reply)]).1.unwrap_err(),
                feed(&[top_level]).1.unwrap_err(),
                feed(&[json!({"type": "error", "error": error})])
                    .1
                    .unwrap_err(),
                feed(&[json!({ "error": error })]).1.unwrap_err(),
            ] {
                assert_eq!((failure.kind, failure.message.as_str()), (kind, "No."));
                assert_eq!(failure.code.as_deref(), code.as_str());
            }
        }
        let silent = failed(json!(null));
        assert_eq!(read(&silent).unwrap_err().kind, Server);
        assert_eq!(feed(&[end(&silent)]).1.unwrap_err().kind, Server);
    }

    #[test]
    fn replies_that_are_none_are_failures() {
        let mut waiting = response(json!([text("a")]));
        waiting["status"] = json!("in_progress");
        for body in [
            json!([]),
            json!({}),
            json!("x"),
            response(json!(null)),
            waiting,
        ] {
            // An answer to tool results may be empty, but not missing.
            for may_be_empty in [true, false] {
                let failure = super::read(body.to_string().as_bytes(), may_be_empty);
                assert_eq!(failure.unwrap_err().kind, InvalidResponse, "{body}");
            }
        }
        assert_eq!(
            super::read(b"<html>", true).unwrap_err().kind,
            InvalidResponse
        );

        let empty = response(json!([]));
        assert_eq!(read(&empty).unwrap_err().kind, InvalidResponse);
        assert_eq!(feed(&[end(&empty)]).1.unwrap_err().kind, InvalidResponse);
        assert!(super::read(empty.to_string().as_bytes(), true).is_ok());
        let mut answer = Answer::new(true);
        answer.apply(&end(&empty)).unwrap();
        assert_eq!(answer.complete().unwrap().content, "");

        // Cut, also if a `[DONE]` follows.
        let (events, reply) = feed(&[event("output_text.delta", 0, json!({"delta": "a"}))]);
        assert_eq!(short(&events), json!(["a"]));
        assert_eq!(reply.unwrap_err().kind, Connection);
    }

    #[test]
    fn missing_usage_is_no_failure() {
        for (usage, expected) in [
            (json!(null), None),
            (json!({}), None),
            (json!({"input_tokens": 5}), Some((5, 0, 5))),
            (
                json!({"input_tokens": 5, "output_tokens": u64::MAX}),
                Some((5, u32::MAX, u32::MAX)),
            ),
        ] {
            let mut reply = response(json!([text("a")]));
            reply["usage"] = usage;
            for answer in [read(&reply), feed(&[end(&reply)]).1] {
                let usage = answer.unwrap().usage;
                let counts = usage.map(|u| (u.prompt_tokens, u.completion_tokens, u.total_tokens));
                assert_eq!(counts, expected);
            }
        }
    }

    #[test]
    fn unknown_items_and_events_are_passed_over() {
        let unknown = || json!({"type": "from_the_future", "id": "x", "text": "?"});
        let reply = response(json!([unknown(), text("a"), {"no": "type"}, null]));
        assert_eq!(read(&reply).unwrap().content, "a");
        let mut events = stream_of(&response(json!([text("a")])), OPENAI_ITSELF);
        for (at, other) in [
            event("output_item.added", 7, json!({"item": unknown()})),
            event("output_item.done", 7, json!({"item": unknown()})),
            event("from_the_future.delta", 0, json!({"delta": "?"})),
            event("output_text.annotation.added", 0, json!({"annotation": {}})),
            event(
                "mcp_call.failed",
                0,
                json!({"error": {"message": "not ours"}}),
            ),
            json!({"type": "keepalive", "sequence_number": 3}),
        ]
        .into_iter()
        .enumerate()
        {
            events.insert(1 + at, other);
        }
        let (events, reply) = feed(&events);
        assert_eq!(short(&events), json!(["a"]));
        assert_eq!(reply.unwrap().content, "a");
    }

    #[test]
    fn no_shape_of_input_panics() {
        let odd = [
            json!(null),
            json!(-1),
            json!(u64::MAX),
            json!("é"),
            json!([null, [], {}, 1]),
            json!({"type": "message", "content": "é"}),
            json!({"type": "function_call", "name": {}, "call_id": 1, "arguments": {"x": 1}}),
            json!({"type": "output_text", "text": 1}),
        ];
        let known = [
            "type",
            "response",
            "item",
            "output_index",
            "content_index",
            "summary_index",
            "item_id",
            "delta",
            "text",
            "arguments",
            "refusal",
            "output",
            "content",
            "summary",
            "status",
            "error",
            "usage",
            "phase",
            "call_id",
            "name",
            "id",
            "encrypted_content",
            "incomplete_details",
        ];
        fn spoil(value: &mut Value, name: &str, odd: &Value) {
            match value {
                Value::Object(fields) => {
                    for (key, field) in fields.iter_mut() {
                        match key == name {
                            true => *field = odd.clone(),
                            false => spoil(field, name, odd),
                        }
                    }
                }
                Value::Array(list) => list.iter_mut().for_each(|v| spoil(v, name, odd)),
                _ => {}
            }
        }
        for reply in replies() {
            for name in known {
                for odd in &odd {
                    let mut body = reply.clone();
                    spoil(&mut body, name, odd);
                    let _ = read(&body);
                    for output in [true, false] {
                        let server = Server {
                            output,
                            ..OPENAI_ITSELF
                        };
                        let whole = stream_of(&reply, server);
                        // All of the stream, or every other event.
                        for every in [1, 2] {
                            let mut events = whole.clone();
                            for event in events.iter_mut().step_by(every) {
                                spoil(event, name, odd);
                            }
                            let _ = feed(&events);
                        }
                    }
                }
            }
        }
        for value in &odd {
            let _ = read(value);
            let _ = feed(std::slice::from_ref(value));
        }
    }

    #[test]
    fn an_item_that_ends_differently_adds_up() {
        let done = |at, item: Value| event("output_item.done", at, json!({ "item": item }));
        let events = [
            event("output_text.delta", 0, json!({"delta": "wrong"})),
            done(0, text("right")),
            end(&response(json!([]))),
        ];
        let (events, reply) = feed(&events);
        assert_adds_up(&events, &reply.unwrap(), "contradiction");
    }

    #[test]
    fn a_call_id_that_changes_adds_up() {
        let done = |at, item: Value| event("output_item.done", at, json!({ "item": item }));
        let mut other = call("a", "f", "{}");
        other["call_id"] = json!("b");
        let events = [
            event("output_item.added", 0, json!({"item": call("a", "f", "")})),
            done(0, other),
            end(&response(json!([]))),
        ];
        let (events, reply) = feed(&events);
        assert_adds_up(&events, &reply.unwrap(), "call id");
    }

    #[test]
    fn parts_streamed_in_turn_add_up() {
        let say = |part: u32, delta: &str| {
            let piece = json!({"content_index": part, "delta": delta});
            event("output_text.delta", 0, piece)
        };
        let end = end(&response(json!([])));
        let events = [say(0, "a"), say(1, "c"), say(0, "b"), end];
        let (events, reply) = feed(&events);
        assert_adds_up(&events, &reply.unwrap(), "parts");
    }

    #[test]
    fn a_call_keeps_what_the_end_leaves_out() {
        let done = event(
            "output_item.done",
            0,
            json!({"item": call("a", "f", r#"{"x":1}"#)}),
        );
        for name in ["arguments", "name", "call_id"] {
            for left_out in [json!(null), json!("")] {
                let mut last = call("a", "f", r#"{"x":1}"#);
                last[name] = left_out;
                let (events, reply) = feed(&[done.clone(), end(&response(json!([last])))]);
                let reply = reply.unwrap();
                assert_adds_up(&events, &reply, name);
                let call = &reply.tool_calls[0];
                assert_eq!(call.function.arguments, r#"{"x":1}"#, "{name}");
                assert_eq!(call.function.name, "f", "{name}");
            }
        }
        // It was cut, and stays so.
        let mut cut = call("a", "f", r#"{"x":1}"#);
        cut["status"] = json!("incomplete");
        let mut last = cut.clone();
        last["status"] = json!(null);
        let done = event("output_item.done", 0, json!({ "item": cut }));
        let (_, reply) = feed(&[done, end(&response(json!([last])))]);
        assert_eq!(reply.unwrap().finish_reason.as_deref(), Some("length"));
    }

    #[test]
    fn notes_keep_what_the_end_leaves_out() {
        let done = |at, item: &Value| event("output_item.done", at, json!({"item": item}));
        let output = json!([
            reasoning("r", &["a"], json!("secret")),
            phase("commentary", "I look."),
            call("a", "f", "{}"),
        ]);
        let note = |last: Value| {
            let mut events: Vec<_> = (0..3).map(|at| done(at, &output[at])).collect();
            events.push(end(&response(last)));
            let reply = feed(&events).1.unwrap();
            (reply.content, reply.tool_calls[0].extra_content.clone())
        };
        let whole = note(output.clone());
        assert_eq!(whole.0, "");
        for (at, name) in [(0, "encrypted_content"), (0, "id"), (1, "phase")] {
            for left_out in [json!(null), json!("")] {
                let mut last = output.clone();
                last[at][name] = left_out;
                assert_eq!(note(last), whole, "{name}");
            }
        }
        // The finished item has the right one.
        let mut last = output.clone();
        last[0]["encrypted_content"] = json!("another");
        assert_eq!(note(last), whole);
        // One ID for all.
        let texts = json!([
            reasoning("r", &[], json!("one")),
            reasoning("r", &[], json!("two")),
            phase("commentary", "I look."),
            text("Answer"),
            call("a", "f", "{}"),
        ]);
        let mut events: Vec<_> = (0..5).map(|at| done(at, &texts[at])).collect();
        let mut last = texts.clone();
        for at in [2, 3] {
            last[at]["id"] = json!("m");
            events[at]["item"]["id"] = json!("m");
        }
        last[2]["phase"] = json!(null);
        events.push(end(&response(last)));
        let reply = feed(&events).1.unwrap();
        assert_eq!(reply.content, "Answer");
        let kept = reply.tool_calls[0]
            .extra_content
            .clone()
            .unwrap()
            .to_string();
        assert!(kept.contains("one") && kept.contains("two"), "{kept}");
        // Null is no list of texts, which is what the API expects there.
        let mut last = output.clone();
        last[0]["content"] = json!(null);
        assert_eq!(note(last), whole);
    }

    #[test]
    fn an_answer_with_the_id_of_the_commentary_stays_an_answer() {
        let done = |at, item: Value| event("output_item.done", at, json!({ "item": item }));
        let mut answer = text("Result.");
        answer["id"] = json!("msg_Checking.");
        let output = json!([text("Checking."), answer, call("a", "f", "{}")]);
        let (events, reply) = feed(&[
            done(0, phase("commentary", "Checking.")),
            done(1, phase("final_answer", "Result.")),
            done(2, call("a", "f", "{}")),
            end(&response(output.clone())),
        ]);
        let reply = reply.unwrap();
        assert_adds_up(&events, &reply, "one id for two messages");
        assert_eq!(reply.content, "Result.");

        // The answer comes only at the end.
        let mut output = output;
        output[1]["phase"] = json!("final_answer");
        let (events, reply) = feed(&[
            done(0, phase("commentary", "Checking.")),
            end(&response(output)),
        ]);
        let reply = reply.unwrap();
        assert_adds_up(&events, &reply, "a message more at the end");
        assert_eq!(reply.content, "Result.");
    }

    #[test]
    fn different_calls_with_one_call_id_both_stay() {
        let done = |at, id: &str, arguments: &str| {
            let mut item = call("a", "f", arguments);
            item["id"] = json!(id);
            event("output_item.done", at, json!({ "item": item }))
        };
        let count = |second: Value| {
            let events = [
                done(0, "fc_1", r#"{"x":1}"#),
                second,
                end(&response(json!([]))),
            ];
            let (events, reply) = feed(&events);
            let reply = reply.unwrap();
            assert_adds_up(&events, &reply, "one call id");
            reply.tool_calls.len()
        };
        assert_eq!(count(done(1, "fc_2", r#"{"x":2}"#)), 2);
        // The same call, said again.
        assert_eq!(count(done(1, "fc_2", r#"{"x":1}"#)), 1);
        assert_eq!(count(done(0, "fc_2", r#"{"x":1}"#)), 1);
    }

    #[test]
    fn a_reply_that_did_not_complete_runs_no_calls() {
        let mut cut = response(json!([call("a", "f", "{}")]));
        cut["incomplete_details"] = json!({"reason": "max_output_tokens"});
        for status in [json!("completed"), json!(null)] {
            cut["status"] = status;
            assert_eq!(read(&cut).unwrap().finish_reason.as_deref(), Some("length"));
            let (_, reply) = feed(&[json!({"type": "response.completed", "response": cut})]);
            assert_eq!(reply.unwrap().finish_reason.as_deref(), Some("length"));
        }
        let mut cancelled = response(json!([call("a", "f", "{}")]));
        cancelled["status"] = json!("cancelled");
        assert!(read(&cancelled).is_err());
        let completed = json!({"type": "response.completed", "response": cancelled});
        assert!(feed(&[completed]).1.is_err());
    }

    #[test]
    fn careless_calls_run_once_each_with_their_own_arguments() {
        let [x1, x2] = [r#"{"x":1}"#, r#"{"x":2}"#];
        let named = |id: Value, call_id: Value, name: &str, arguments: &str| {
            let mut item = call("a", name, arguments);
            item["id"] = id;
            item["call_id"] = call_id;
            item
        };
        let one =
            |id: &str, name: &str, arguments: &str| named(json!(id), json!("a"), name, arguments);
        let done = |at, item: Value| event("output_item.done", at, json!({ "item": item }));
        let ran = |mut events: Vec<Value>, output: Value| {
            events.push(end(&response(output)));
            let (told, reply) = feed(&events);
            let reply = reply.unwrap();
            let calls = reply.tool_calls.iter();
            let calls: Value = calls.map(|c| json!([c.name(), c.arguments()])).collect();
            (calls, sum(&told).1.len())
        };
        let started = |calls: Value| {
            let mut events = stream_of(&response(calls), OPENAI_ITSELF);
            events.pop();
            events
        };
        // One `call_id` for all calls.
        let both = (json!([["f", x1], ["f", x2]]), 2);
        let [a, b] = [one("fc_1", "f", x1), one("fc_2", "f", x2)];
        assert_eq!(ran(started(json!([a, b])), json!([])), both);
        let again = vec![done(0, a.clone()), done(1, b), done(0, a.clone())];
        assert_eq!(ran(again, json!([])), both);
        let names = vec![
            done(0, one("fc_1", "f", "{}")),
            done(1, one("fc_2", "g", "{}")),
        ];
        assert_eq!(
            ran(names, json!([])),
            (json!([["f", "{}"], ["g", "{}"]]), 2)
        );
        // The same call again: spaced differently, or without its `call_id`.
        for (at, other) in [
            (1, one("fc_2", "f", r#"{"x": 1}"#)),
            (0, named(json!("fc_1"), json!(null), "f", x1)),
        ] {
            let again = vec![done(0, a.clone()), done(at, other)];
            assert_eq!(ran(again, json!([])), (json!([["f", x1]]), 1));
        }
        // The end leaves out `call_id` and arguments, and has another order.
        let start = started(json!([call("a", "f", x1), call("b", "g", x2)]));
        let left = |id: &str, name: &str| named(json!(id), json!(null), name, "");
        let output = json!([left("fc_b", "g"), left("fc_a", "f")]);
        assert_eq!(ran(start, output), (json!([["g", x2], ["f", x1]]), 2));
        // Only the second was streamed, without its start.
        let piece = json!({"item_id": "fc_b", "delta": x2});
        let start = vec![event("function_call_arguments.delta", 1, piece)];
        let output = json!([call("a", "f", ""), call("b", "f", x2)]);
        assert_eq!(ran(start, output), (json!([["f", "{}"], ["f", x2]]), 2));
        // One `call_id` for all, and the end has another order and no arguments.
        let start = started(json!([one("fc_1", "f", x1), one("fc_2", "g", x2)]));
        let output = json!([one("fc_2", "g", ""), one("fc_1", "f", "")]);
        assert_eq!(ran(start, output), (json!([["g", x2], ["f", x1]]), 2));
        // Not a reason.
        let mut whole = response(json!([a]));
        whole["incomplete_details"] = json!({"reason": ""});
        let reason = read(&whole).unwrap().finish_reason;
        assert_eq!(reason.as_deref(), Some("tool_calls"));
    }

    // --- over HTTP -----------------------------------------------------------

    /// The Responses API without its requests.
    struct Asks;

    impl Wire for Asks {
        const SERVICE: &'static Service = &OPENAI;
        type Stream = Answer;

        fn path(_: &LlmConfig, _: bool) -> Vec<String> {
            vec!["responses".into()]
        }

        fn body(
            _: &LlmConfig,
            _: LlmRequest<'_>,
            _: &Endpoint,
            _: bool,
        ) -> Result<Value, LlmFailure> {
            Ok(json!({}))
        }

        fn read(body: &[u8], may_be_empty: bool) -> Result<LlmResponse, LlmFailure> {
            super::read(body, may_be_empty)
        }
    }

    fn sse(events: &[Value]) -> String {
        let events = events.iter().map(|event| {
            let name = event["type"].as_str().unwrap();
            format!("event: {name}\ndata: {event}\n\n")
        });
        events.collect()
    }

    /// What an agent gets of these answers, and the failure that ended it.
    async fn ask(answers: Vec<Answered>) -> (Vec<LlmEvent>, Option<LlmFailure>) {
        let server = TestServer::start(answers).await;
        let config = LlmConfig::new("m")
            .api_key("sk-secret-key")
            .base_url(&server.base_url)
            .timeout(Duration::from_secs(5));
        let driver = Driver::<Asks>::new(config);
        let messages = [Message::user("Hi")];
        let failure = |error: crate::error::Error| error.llm_failure().cloned();
        let request = LlmRequest::new(&messages, None);
        let mut stream = match driver.respond_events(request).await {
            Ok(stream) => stream,
            Err(error) => return (Vec::new(), failure(error)),
        };
        let mut events = Vec::new();
        while let Some(event) = stream.next().await {
            match event {
                Ok(event) => events.push(event),
                Err(error) => return (events, failure(error)),
            }
        }
        (events, None)
    }

    #[tokio::test]
    async fn a_stream_ends_with_its_last_event() {
        let reply = response(json!([text("Hé"), call("a", "f", "{}")]));
        let wire = sse(&stream_of(&reply, OPENAI_ITSELF));
        // There is no `[DONE]`, and nobody waits for the connection to close.
        let began = Instant::now();
        let answered = Answered::sse(wire.as_bytes().chunks(70)).then_hang();
        let (events, failure) = ask(vec![answered]).await;
        assert!(began.elapsed() < Duration::from_secs(4));
        assert_eq!(failure, None);
        let Some(LlmEvent::Completed(answer)) = events.last() else {
            panic!("no reply");
        };
        assert_adds_up(&events, answer, "http");

        // Some servers send the whole reply instead.
        let (events, failure) = ask(vec![Answered::json(reply)]).await;
        assert_eq!((short(&events), failure), (json!(["Hé", "end"]), None));
    }

    #[tokio::test]
    async fn a_stream_that_fails_or_breaks_off_is_a_typed_failure() {
        let start = sse(&[event("output_text.delta", 0, json!({"delta": "Hello"}))]);
        let error = json!({"type": "error", "code": "server_error", "message": "No.",
                           "param": null, "sequence_number": 3});
        let named = sse(std::slice::from_ref(&error));
        let unnamed = format!("data: {error}\n\n");
        let nested = sse(&[json!({"type": "error", "error": error})]);
        let failed = sse(&[end(&failed(json!({"code": "rate_limit_exceeded"})))]);
        for (rest, kind) in [
            (named, Server),
            (unnamed, Server),
            (nested, Server),
            (failed, RateLimited),
            (String::new(), Connection),
            ("data: [DONE]\n\n".into(), Connection),
            ("data: {\"type\": \"response.comp".into(), Connection),
            (sse(&[end(&response(json!([refusal("No.")])))]), Refusal),
        ] {
            let (events, failure) = ask(vec![Answered::sse([start.clone() + &rest])]).await;
            assert_eq!(short(&events), json!(["Hello"]), "{rest}");
            assert_eq!(failure.unwrap().kind, kind, "{rest}");
        }
    }

    #[tokio::test]
    async fn a_failure_before_the_first_word_is_retried() {
        let created = json!({"type": "response.created", "response": response(json!([]))});
        let fails = |code: &str| {
            let failed = end(&failed(json!({"code": code, "message": "No."})));
            Answered::sse([sse(&[created.clone(), failed])])
        };
        let ok = || Answered::sse([sse(&[end(&response(json!([text("ok")])))])]);
        let (events, _) = ask(vec![fails("server_error"), ok()]).await;
        assert_eq!(short(&events), json!(["ok", "end"]));
        let (events, failure) = ask(vec![fails("invalid_prompt"), ok()]).await;
        assert!(events.is_empty());
        assert_eq!(failure.unwrap().kind, InvalidRequest);
    }
}
