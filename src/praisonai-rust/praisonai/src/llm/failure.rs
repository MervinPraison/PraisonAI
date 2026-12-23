//! From a provider's error answer to a typed [`LlmFailure`].

use std::time::Duration;

use reqwest::header::{HeaderMap, RETRY_AFTER};
use reqwest::{Response, StatusCode};
use serde_json::Value;

use super::http::read_error_body;
use crate::error::{LlmErrorKind, LlmFailure};

/// Longest provider message kept: some gateways answer with whole HTML pages.
const MAX_MESSAGE_CHARS: usize = 1000;

/// What the response headers say, kept for errors found later in the body.
#[derive(Debug, Clone)]
pub(super) struct ResponseMeta {
    status: StatusCode,
    retry_after: Option<Duration>,
    request_id: Option<String>,
}

impl ResponseMeta {
    pub fn new(response: &Response) -> Self {
        let headers = response.headers();
        Self {
            status: response.status(),
            retry_after: retry_after(headers),
            request_id: ["x-request-id", "request-id"]
                .iter()
                .find_map(|name| header(headers, name))
                .map(str::to_string),
        }
    }

    /// Add the header details to a failure.
    pub fn stamp(&self, mut failure: LlmFailure) -> LlmFailure {
        failure.status = Some(self.status.as_u16());
        failure.retry_after = self.retry_after;
        failure.request_id = self.request_id.clone();
        failure
    }
}

/// The failure for a response with a non-2xx status.
///
/// Waits at most `limit` for the body: the status is known, and must not turn
/// into a timeout.
pub(crate) async fn failure_from_response(mut response: Response, limit: Duration) -> LlmFailure {
    let meta = ResponseMeta::new(&response);
    let body = read_error_body(&mut response, limit).await;
    let text = String::from_utf8_lossy(&body);
    let failure = match serde_json::from_str::<Value>(&text) {
        Ok(json) => failure_from_error(find_error(&json).unwrap_or(&json), Some(meta.status)),
        Err(_) => describe(None, None, text.trim(), Some(meta.status)),
    };
    meta.stamp(failure)
}

/// The error inside a JSON body: `{"error": ..}`, or Gemini's `[{"error": ..}]`.
pub(crate) fn find_error(body: &Value) -> Option<&Value> {
    body.get("error")
        .or_else(|| body.get(0)?.get("error"))
        .filter(|error| match error {
            // Some servers always send the field, empty on success.
            Value::Object(fields) => !fields.is_empty(),
            Value::String(text) => !text.is_empty(),
            _ => false,
        })
}

/// The failure for a provider's error value. `status` is the HTTP status when
/// it was an error itself, and `None` for an error inside a 2xx reply.
pub(crate) fn failure_from_error(error: &Value, status: Option<StatusCode>) -> LlmFailure {
    let text = |name: &str| error.get(name)?.as_str().filter(|s| !s.is_empty());
    // LiteLLM writes the number as a string.
    let number = error
        .get("code")
        .and_then(|code| code.as_u64().or_else(|| code.as_str()?.parse().ok()));
    // Gateways put the upstream status in `code` of an error inside a 200.
    let status = status.or_else(|| {
        StatusCode::from_u16(u16::try_from(number?).ok()?)
            .ok()
            .filter(|s| s.is_client_error() || s.is_server_error())
    });
    // OpenAI: `message`. FastAPI servers such as vLLM: `detail`.
    let message = error
        .as_str()
        .or_else(|| text("message"))
        .or_else(|| text("detail"))
        .map_or_else(|| error.to_string(), str::to_string);
    let error_type = text("type").or_else(|| text("status"));
    let code = text("code").map(str::to_string);

    let mut failure = describe(code.as_deref(), error_type, &message, status);
    failure.code = code
        .or_else(|| error_type.map(str::to_string))
        .or_else(|| number.map(|n| n.to_string()));
    failure
}

fn describe(
    code: Option<&str>,
    error_type: Option<&str>,
    message: &str,
    status: Option<StatusCode>,
) -> LlmFailure {
    let kind = classify(code, error_type, message, status);
    if message.is_empty() {
        let reason = status.and_then(|s| s.canonical_reason()).unwrap_or("error");
        return LlmFailure::new(kind, format!("{reason} (the response had no body)"));
    }
    LlmFailure::new(kind, message)
}

/// Make a failure fit to show: see [`redact`], and cut to a readable length. In
/// that order, so that a cut cannot leave half a key behind.
pub(crate) fn sanitize(failure: LlmFailure, key: Option<&str>) -> LlmFailure {
    let mut failure = redact(failure, key);
    if let Some((end, _)) = failure.message.char_indices().nth(MAX_MESSAGE_CHARS) {
        failure.message.truncate(end);
        failure.message.push_str("...");
    }
    failure
}

/// Take out the API key, which some servers repeat in their answers.
pub(super) fn redact(mut failure: LlmFailure, key: Option<&str>) -> LlmFailure {
    // A shorter key is a placeholder for a local server ("none", "x"), and
    // replacing it would garble ordinary words.
    const MIN_SECRET_LEN: usize = 8;
    if let Some(key) = key.filter(|key| key.len() >= MIN_SECRET_LEN) {
        let clean = |text: String| text.replace(key, "[redacted]");
        failure.message = clean(failure.message);
        failure.code = failure.code.map(clean);
        failure.request_id = failure.request_id.map(clean);
    }
    failure
}

fn classify(
    code: Option<&str>,
    error_type: Option<&str>,
    message: &str,
    status: Option<StatusCode>,
) -> LlmErrorKind {
    use LlmErrorKind::*;
    // The provider's own code is more precise than the HTTP status.
    for name in [code, error_type].into_iter().flatten() {
        match name {
            "insufficient_quota" | "billing_hard_limit_reached" | "billing_not_active" => {
                return QuotaExceeded
            }
            "context_length_exceeded" | "exceed_context_size_error" => return ContextLength,
            "content_filter" | "content_policy_violation" => return ContentFilter,
            "invalid_api_key" => return Authentication,
            "model_not_found" => return NotFound,
            _ => {}
        }
    }
    match status.map(|s| s.as_u16()) {
        Some(401) => Authentication,
        Some(402) => QuotaExceeded,
        Some(403) => PermissionDenied,
        Some(404) => NotFound,
        Some(408 | 409) => Server,
        Some(429) => RateLimited,
        Some(400 | 413 | 422) if says_context_is_full(message) => ContextLength,
        Some(400..=499) => InvalidRequest,
        Some(500..) => Server,
        Some(_) => InvalidResponse,
        // An error inside a 2xx reply, with nothing but its type to go by.
        None => match code.or(error_type) {
            Some("rate_limit_exceeded" | "rate_limit_error") => RateLimited,
            Some("server_error" | "internal_error" | "api_error" | "overloaded_error") => Server,
            Some("authentication_error") => Authentication,
            Some("permission_error") => PermissionDenied,
            Some("not_found_error") => NotFound,
            _ if says_context_is_full(message) => ContextLength,
            Some("invalid_request_error") => InvalidRequest,
            _ => InvalidResponse,
        },
    }
}

/// Compatible servers often send no code for this, only a sentence.
fn says_context_is_full(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    [
        "maximum context length",
        "context length exceeded",
        "exceeds the context window",
        "exceeds the available context size",
        "prompt is too long",
        "exceeds the maximum number of tokens",
        // Anthropic and vLLM.
        "exceed context limit",
        "longer than the maximum model length",
    ]
    .iter()
    .any(|phrase| message.contains(phrase))
}

fn header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    let value = headers.get(name)?.to_str().ok()?.trim();
    (!value.is_empty()).then_some(value)
}

/// `retry-after-ms`, or `Retry-After` as seconds or as an HTTP date.
fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    // Callers may add this to a clock, so keep absurd values representable.
    const MAX_SECONDS: f64 = 365.0 * 24.0 * 3600.0;
    let wait = |value: &str, per_second: f64| {
        let number = value.parse::<f64>().ok().filter(|n| *n >= 0.0)?;
        Duration::try_from_secs_f64((number / per_second).min(MAX_SECONDS)).ok()
    };
    if let Some(wait) = header(headers, "retry-after-ms").and_then(|ms| wait(ms, 1000.0)) {
        return Some(wait);
    }
    let value = header(headers, RETRY_AFTER.as_str())?;
    wait(value, 1.0).or_else(|| {
        let when = chrono::DateTime::parse_from_rfc2822(value).ok()?;
        let wait = when.signed_duration_since(chrono::Utc::now());
        Some(wait.to_std().unwrap_or_default())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use LlmErrorKind::*;

    #[test]
    fn errors_are_classified_by_code_then_status_then_text() {
        let cases = [
            (Some(401), json!({"message": "bad key"}), Authentication),
            (
                Some(400),
                json!({"code": "invalid_api_key"}),
                Authentication,
            ),
            (Some(403), json!({"message": "no"}), PermissionDenied),
            (Some(404), json!({"code": "model_not_found"}), NotFound),
            (Some(408), json!({}), Server),
            (Some(409), json!({}), Server),
            (Some(503), json!("overloaded"), Server),
            (
                Some(429),
                json!({"code": "rate_limit_exceeded"}),
                RateLimited,
            ),
            (
                Some(429),
                json!({"type": "insufficient_quota"}),
                QuotaExceeded,
            ),
            (Some(402), json!({"message": "add credits"}), QuotaExceeded),
            (
                Some(400),
                json!({"message": "bad temperature"}),
                InvalidRequest,
            ),
            (
                Some(400),
                json!({"code": "context_length_exceeded"}),
                ContextLength,
            ),
            (
                Some(400),
                json!({"message": "This model's maximum context length is 4096 tokens"}),
                ContextLength,
            ),
            (Some(400), json!({"code": "content_filter"}), ContentFilter),
            (Some(302), json!({}), InvalidResponse),
            // Inside a 2xx reply.
            (
                None,
                json!({"code": 429, "message": "slow down"}),
                RateLimited,
            ),
            (None, json!({"code": 502, "message": "upstream"}), Server),
            (None, json!({"code": "502", "message": "upstream"}), Server),
            (None, json!({"type": "server_error"}), Server),
            (None, json!({"message": "?"}), InvalidResponse),
        ];
        for (status, error, expected) in cases {
            let status = status.map(|s| StatusCode::from_u16(s).unwrap());
            let failure = failure_from_error(&error, status);
            assert_eq!(failure.kind, expected, "{status:?} {error}");
        }
    }

    #[test]
    fn retry_after_reads_every_format() {
        let read = |name: &'static str, value: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(name, value.parse().unwrap());
            retry_after(&headers)
        };
        assert_eq!(read("retry-after", "7"), Some(Duration::from_secs(7)));
        assert_eq!(
            read("retry-after-ms", "250"),
            Some(Duration::from_millis(250))
        );
        assert_eq!(
            read("retry-after", "Wed, 21 Oct 2015 07:28:00 GMT"),
            Some(Duration::ZERO)
        );
        let soon = chrono::Utc::now() + chrono::Duration::seconds(30);
        let date = soon.format("%a, %d %b %Y %H:%M:%S GMT").to_string();
        let wait = read("retry-after", &date).unwrap();
        assert!((28..=30).contains(&wait.as_secs()), "{wait:?}");
        for bad in ["", "soon", "-1", "NaN"] {
            assert_eq!(read("retry-after", bad), None, "{bad}");
        }
        let year = Duration::from_secs(365 * 24 * 3600);
        assert_eq!(read("retry-after-ms", "31536000000"), Some(year));
        assert_eq!(read("retry-after-ms", "1e300"), Some(year));
        let huge = read("retry-after", "1e300").unwrap();
        assert!(std::time::Instant::now().checked_add(huge).is_some());
    }

    #[test]
    fn the_key_is_hidden_even_where_the_message_is_cut() {
        let message = format!("{}sk-secret", "a".repeat(MAX_MESSAGE_CHARS - 4));
        let shown = sanitize(LlmFailure::new(Server, message), Some("sk-secret"));
        assert!(!shown.message.contains("sk-"), "{}", shown.message);

        let mut echoed = LlmFailure::new(Server, "no");
        echoed.request_id = Some("req-sk-secret".into());
        let shown = redact(echoed, Some("sk-secret"));
        assert_eq!(shown.request_id.as_deref(), Some("req-[redacted]"));

        let plain = LlmFailure::new(Server, "next text");
        assert_eq!(sanitize(plain, Some("x")).message, "next text");
    }

    #[test]
    fn long_messages_are_cut_between_characters() {
        let failure = failure_from_error(&json!("é".repeat(5000)), None);
        let failure = sanitize(failure, None);
        assert_eq!(failure.message.chars().count(), MAX_MESSAGE_CHARS + 3);
    }
}
