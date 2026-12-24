//! One question to a model, one checked answer: shared by the agents that need
//! nothing but text (`CodeAgent`, `specialized_agents`, `eval::Judge`, ...).

use crate::agent::is_cut;
use crate::error::{LlmErrorKind, LlmFailure, Result};
use crate::llm::{LlmProvider, LlmResponse, Message};

/// Ask once, without tools. The answer is [`complete`].
pub(crate) async fn ask(
    provider: &dyn LlmProvider,
    instructions: impl Into<String>,
    request: impl Into<String>,
) -> Result<String> {
    let messages = [Message::system(instructions), Message::user(request)];
    let reply = complete(provider.chat(&messages, None).await?)?;
    Ok(reply.content.trim().to_string())
}

/// Refuse an empty answer and one that the provider stopped before its end:
/// half a program or half a list looks like a whole one.
pub(crate) fn complete(reply: LlmResponse) -> Result<LlmResponse> {
    let reason = reply.finish_reason.as_deref();
    if reason == Some("content_filter") {
        return Err(LlmFailure::new(
            LlmErrorKind::ContentFilter,
            "the provider's content filter stopped the answer",
        )
        .into());
    }
    if is_cut(reason) {
        return Err(unusable(
            "the answer was cut at the token limit; raise the model's max_tokens",
        ));
    }
    if reply.content.trim().is_empty() {
        return Err(unusable(format!(
            "the model returned no answer (finish reason: {})",
            reason.unwrap_or("unknown")
        )));
    }
    Ok(reply)
}

/// The error for an answer that does not have the form that was asked for.
pub(crate) fn unusable(message: impl Into<String>) -> crate::error::Error {
    LlmFailure::new(LlmErrorKind::InvalidResponse, message).into()
}

/// Replace each `{name}` in a template. One pass, so that a value which itself
/// contains `{name}` is left as it is.
pub(crate) fn fill(template: &str, values: &[(&str, &str)]) -> String {
    let mut filled = String::with_capacity(template.len());
    let mut rest = template;
    while let Some((before, after)) = rest.split_once('{') {
        filled.push_str(before);
        let value = values.iter().find_map(|(name, value)| {
            let tail = after.strip_prefix(name)?.strip_prefix('}')?;
            Some((value, tail))
        });
        match value {
            Some((value, tail)) => {
                filled.push_str(value);
                rest = tail;
            }
            None => {
                filled.push('{');
                rest = after;
            }
        }
    }
    filled.push_str(rest);
    filled
}

/// The code in an answer: the longest fenced block, or the whole answer when
/// there is none. The longest, because models like to add a one-line block
/// that shows how to install or run the program.
pub(crate) fn code_in(answer: &str) -> &str {
    let mut longest: Option<&str> = None;
    let mut open: Option<(usize, usize)> = None; // fence length, start of the code
    let mut at = 0;
    for line in answer.split_inclusive('\n') {
        let start = at;
        at += line.len();
        let text = line.trim();
        let ticks = text.len() - text.trim_start_matches('`').len();
        match open {
            // The opening fence can carry a language, never more backticks.
            None if ticks >= 3 && !text[ticks..].contains('`') => open = Some((ticks, at)),
            Some((fence, from)) if ticks >= fence && text.len() == ticks => {
                let code = &answer[from..start];
                match longest {
                    Some(best) if best.len() >= code.len() => {}
                    _ => longest = Some(code),
                }
                open = None;
            }
            _ => {}
        }
    }
    // A block that was never closed runs to the end.
    let unclosed = open.map(|(_, from)| &answer[from..]);
    longest.or(unclosed).unwrap_or(answer).trim_end()
}

/// The items of a list answer: a JSON array of strings, or one item per line
/// with or without numbers and bullets. Repeated items are dropped.
pub(crate) fn list_in(answer: &str) -> Vec<String> {
    let body = code_in(answer).trim();
    let items: Vec<String> = match serde_json::from_str::<Vec<String>>(body) {
        Ok(items) => items,
        Err(_) => list_lines(body),
    };
    let mut unique: Vec<String> = Vec::new();
    for item in items {
        let item = unquoted(&item);
        if !item.is_empty() && !unique.iter().any(|seen| seen == item) {
            unique.push(item.to_string());
        }
    }
    unique
}

fn list_lines(body: &str) -> Vec<String> {
    let lines: Vec<&str> = body
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let marked: Vec<Option<(Option<u32>, &str)>> = lines.iter().map(|l| list_item(l)).collect();
    let Some(first) = marked.iter().position(Option::is_some) else {
        return lines.iter().map(|line| line.to_string()).collect();
    };
    let mut items = Vec::new();
    // The prompt templates end in "1.", so some models go on without it.
    if let (Some(Some((Some(2), _))), Some(before)) = (
        marked.get(first),
        first.checked_sub(1).and_then(|i| lines.get(i)),
    ) {
        items.push(before.to_string());
    }
    // Lines without a marker are an introduction or a closing remark.
    items.extend(marked.iter().flatten().map(|(_, item)| item.to_string()));
    items
}

/// Split "2. text", "2) text", "- text", "* text" or "• text".
fn list_item(line: &str) -> Option<(Option<u32>, &str)> {
    for bullet in ["- ", "* ", "• "] {
        if let Some(item) = line.strip_prefix(bullet) {
            return Some((None, item.trim()));
        }
    }
    let digits = line.len() - line.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    let (number, rest) = line.split_at(digits);
    let number = number.parse().ok()?;
    let item = rest.strip_prefix(['.', ')'])?;
    // "3.5 GHz or 4 GHz?" is an item, not number 3.
    (!item.starts_with(|c: char| c.is_ascii_digit())).then(|| (Some(number), item.trim()))
}

/// The text without a pair of quotes around all of it.
pub(crate) fn unquoted(text: &str) -> &str {
    let text = text.trim();
    [('"', '"'), ('\'', '\''), ('“', '”')]
        .iter()
        .find_map(|(open, close)| text.strip_prefix(*open)?.strip_suffix(*close))
        .filter(|inner| !inner.contains(['"', '“', '”']))
        .map_or(text, str::trim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::MockLlmProvider;

    #[tokio::test]
    async fn an_empty_answer_is_a_failure() {
        let provider = MockLlmProvider::with_response("  \n");
        let error = ask(&provider, "s", "u").await.unwrap_err();
        assert_eq!(
            error.llm_failure().unwrap().kind,
            LlmErrorKind::InvalidResponse
        );
    }

    #[tokio::test]
    async fn a_cut_answer_is_a_failure() {
        use crate::llm::test_server::{Reply, TestServer};
        let server = TestServer::start([Reply::json(serde_json::json!({
            "choices": [{"message": {"content": "def f(:"}, "finish_reason": "length"}]
        }))])
        .await;
        let config = crate::llm::LlmConfig::new("m").base_url(&server.base_url);
        let provider = crate::llm::OpenAiProvider::new(config);
        let error = ask(&provider, "s", "u").await.unwrap_err();
        assert!(error.to_string().contains("max_tokens"), "{error}");
    }

    #[tokio::test]
    async fn an_answer_stopped_by_a_filter_is_a_failure() {
        use crate::llm::test_server::{Reply, TestServer};
        let server = TestServer::start([Reply::json(serde_json::json!({
            "choices": [{"message": {"content": "half"}, "finish_reason": "content_filter"}]
        }))])
        .await;
        let config = crate::llm::LlmConfig::new("m").base_url(&server.base_url);
        let provider = crate::llm::OpenAiProvider::new(config);
        let error = ask(&provider, "s", "u").await.unwrap_err();
        assert_eq!(
            error.llm_failure().unwrap().kind,
            LlmErrorKind::ContentFilter
        );
    }

    #[test]
    fn templates_are_filled_in_one_pass() {
        let filled = fill("{a}-{b}-{c}{", &[("a", "{b}"), ("b", "2")]);
        assert_eq!(filled, "{b}-2-{c}{");
    }

    #[test]
    fn code_is_taken_out_of_its_fence() {
        assert_eq!(code_in("x = 1\n"), "x = 1");
        assert_eq!(code_in("Here:\n```python\nx = 1\n```\nDone."), "x = 1");
        let two = "```sh\npip install x\n```\n```py\nimport x\nx.run(1)\n```";
        assert_eq!(code_in(two), "import x\nx.run(1)");
        assert_eq!(code_in("```\nunclosed é"), "unclosed é");
        assert_eq!(code_in("````md\n```\na\n```\n````"), "```\na\n```");
        assert_eq!(code_in("```inline```"), "```inline```");
    }

    #[test]
    fn lists_are_read_in_every_usual_form() {
        let cases = [
            (r#"["a", "b", "a", ""]"#, vec!["a", "b"]),
            ("```json\n[\"a\", \"b\"]\n```", vec!["a", "b"]),
            ("Sure:\n1. \"a\"\n2) b\n\nHope it helps!", vec!["a", "b"]),
            ("- a\n* b\n• é", vec!["a", "b", "é"]),
            // Goes on after the "1." at the end of the prompt.
            ("a\n2. b\n3. c", vec!["a", "b", "c"]),
            ("a\nb", vec!["a", "b"]),
            (
                "3.5 GHz or 4 GHz?\n2024 results",
                vec!["3.5 GHz or 4 GHz?", "2024 results"],
            ),
            ("99999999999999999999. a", vec!["99999999999999999999. a"]),
            ("", vec![]),
        ];
        for (answer, expected) in cases {
            assert_eq!(list_in(answer), expected, "{answer:?}");
        }
        assert_eq!(unquoted("\"a\" or \"b\""), "\"a\" or \"b\"");
    }
}
