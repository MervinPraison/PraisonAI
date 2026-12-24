//! What a provider notes in the first call of a reply, to give the reply back
//! in the next request as it came. A [`Message`] has one text and a list of
//! calls. It does not say in which order they came, or what the model thought
//! in between.
//!
//! The notes are in [`ToolCall::extra_content`], under a key of ours for each
//! provider. Nobody else gets them.

use serde_json::Value;

use super::{Message, ToolCall};

/// All keys of ours start with this. Gateways have other names for what they
/// want back.
const OURS: &str = "praisonai_";

/// What one noted item stands for.
pub(super) enum Part {
    /// The next `length` bytes of the text.
    Text,
    /// The next call.
    Call,
    /// Reasoning, to be sent as it was noted.
    Reasoning,
    /// Something else that is only in the notes, as it is to be sent.
    Other(Value),
    /// Noted for [`Notes::readable`] only.
    Unsent,
}

/// The notes of one provider.
pub(super) trait Notes {
    /// The key in [`ToolCall::extra_content`]. It starts with `praisonai_`.
    const KEY: &'static str;
    /// The name of the list below that key.
    const LIST: &'static str;

    /// `None` for what this provider does not note.
    fn part(noted: &Value) -> Option<Part>;

    /// Text as it is sent, if it is worth sending. `noted` is what was noted
    /// about it.
    fn text(text: &str, noted: Option<&Value>) -> Option<Value>;

    /// What is in [`Message::reasoning_content`] for these notes.
    fn readable(noted: &[Value]) -> String;
}

/// An earlier reply as it came, as far as that was noted and still holds.
/// `calls` are its calls as they are sent.
pub(super) fn replay<N: Notes>(message: &Message, calls: Vec<Value>) -> Vec<Value> {
    let noted = (message.tool_calls.iter().flatten().next())
        .and_then(|call| call.extra_content.as_ref()?.get(N::KEY)?.get(N::LIST))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        // Whoever changed the reasoning had a reason to. The agent forgets the
        // original then, but a caller with a history of its own may not.
        .filter(|noted| {
            let now = message.reasoning_content.as_deref();
            now.is_none_or(|now| {
                let before = N::readable(noted);
                now.split_whitespace().eq(before.split_whitespace())
            })
        })
        .unwrap_or_default();

    let text = message.content.as_str();
    if let Some(parts) = in_order::<N>(noted, text, &calls) {
        return parts;
    }
    // The text is not what the model wrote. Only reasoning from before it holds.
    let leading = noted.iter().map_while(|noted| match N::part(noted) {
        Some(Part::Reasoning) => Some(Some(noted.clone())),
        Some(Part::Unsent) => Some(None),
        _ => None,
    });
    let leading = leading.flatten();
    leading.chain(N::text(text, None)).chain(calls).collect()
}

/// `None` if the text and the calls are not the ones that were noted.
fn in_order<N: Notes>(noted: &[Value], text: &str, calls: &[Value]) -> Option<Vec<Value>> {
    let (mut text, mut calls) = (text, calls.iter());
    let mut parts = Vec::new();
    for item in noted {
        match N::part(item)? {
            Part::Text => {
                let length = usize::try_from(item["length"].as_u64()?).ok()?;
                let (this, rest) = text.split_at_checked(length)?;
                parts.extend(N::text(this, Some(item)));
                text = rest;
            }
            Part::Call => parts.push(calls.next()?.clone()),
            Part::Reasoning => parts.push(item.clone()),
            Part::Other(part) => parts.push(part),
            Part::Unsent => {}
        }
    }
    (text.is_empty() && calls.next().is_none()).then_some(parts)
}

/// Take our notes out of the calls of a message.
pub(super) fn forget<'a>(calls: impl IntoIterator<Item = &'a mut ToolCall>) {
    for call in calls {
        call.extra_content = without_ours(call.extra_content.take());
    }
}

/// The part of `extra_content` that is not ours.
pub(super) fn without_ours(extra: Option<Value>) -> Option<Value> {
    let mut extra = extra?;
    if let Some(fields) = extra.as_object_mut() {
        let before = fields.len();
        fields.retain(|key, _| !key.starts_with(OURS));
        if fields.is_empty() && before > 0 {
            return None;
        }
    }
    Some(extra)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_what_is_ours_is_forgotten() {
        let google = json!({"google": {"thought_signature": "s"}});
        let mut both = google.clone();
        both["praisonai_anthropic"] = json!({"content": []});
        both["praisonai_openai"] = json!({"items": []});
        for (extra, left) in [
            (Some(both), Some(google.clone())),
            (Some(google.clone()), Some(google)),
            (Some(json!({"praisonai_anthropic": {}})), None),
            (Some(json!({"praisonai_openai": {}})), None),
            // A gateway's own business.
            (Some(json!({})), Some(json!({}))),
            (Some(json!("x")), Some(json!("x"))),
            (None, None),
        ] {
            let mut call = ToolCall::new("a", "f", "{}");
            call.extra_content = extra;
            forget([&mut call]);
            assert_eq!(call.extra_content, left);
        }
    }

    #[test]
    fn the_keys_of_all_providers_are_known_as_ours() {
        for key in [
            super::super::anthropic::EXTRA,
            super::super::responses::EXTRA,
        ] {
            assert!(key.starts_with(OURS), "{key}");
        }
    }
}
