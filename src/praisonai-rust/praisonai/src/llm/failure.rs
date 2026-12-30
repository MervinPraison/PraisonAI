//! From a provider's error answer to a typed [`LlmFailure`].

use std::time::Duration;

use reqwest::header::{HeaderMap, RETRY_AFTER};
use reqwest::{Response, StatusCode};
use serde_json::Value;

use super::http::{read_error_body, unfollowed_redirect};
use crate::error::{LlmErrorKind, LlmFailure};

/// Longest provider message kept: some gateways answer with whole HTML pages.
const MAX_MESSAGE_CHARS: usize = 1000;

/// What the response headers say, kept for errors found later in the body.
#[derive(Debug, Clone)]
pub(super) struct ResponseMeta {
    status: StatusCode,
    retry_after: Option<Duration>,
    request_id: Option<String>,
    no_retry: bool,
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
            // As the SDKs of OpenAI and Anthropic do. `true` is not followed:
            // the kind of failure says enough.
            no_retry: header(headers, "x-should-retry") == Some("false"),
        }
    }

    /// Add the header details to a failure.
    pub fn stamp(&self, mut failure: LlmFailure) -> LlmFailure {
        failure.status = Some(self.status.as_u16());
        // The body may name a wait too, as Google's does.
        failure.retry_after = self.retry_after.or(failure.retry_after);
        failure.request_id = self.request_id.clone();
        failure.no_retry = self.no_retry;
        failure
    }
}

/// The failure for a response with a non-2xx status.
///
/// Waits at most `limit` for the body: the status is known, and must not turn
/// into a timeout.
pub(crate) async fn failure_from_response(mut response: Response, limit: Duration) -> LlmFailure {
    let meta = ResponseMeta::new(&response);
    if let Some(failure) = unfollowed_redirect(&response) {
        return meta.stamp(failure);
    }
    let body = read_error_body(&mut response, limit).await;
    let text = String::from_utf8_lossy(&body);
    let failure = match serde_json::from_str::<Value>(&text) {
        Ok(json) => failure_from_error(find_error(&json).unwrap_or(&json), Some(meta.status)),
        Err(_) => describe(None, None, text.trim(), Some(meta.status)),
    };
    meta.stamp(failure)
}

/// The error inside a JSON body: `{"error": ..}`, or Gemini's `[{"error": ..}]`.
/// A body or event of the type `error` is one itself, if it has none inside.
pub(crate) fn find_error(body: &Value) -> Option<&Value> {
    body.get("error")
        .or_else(|| body.get(0)?.get("error"))
        .filter(|error| match error {
            // Some servers always send the field, empty or zero on success.
            Value::Object(fields) => fields
                .values()
                .any(|value| !(value.is_null() || value == "" || value.as_f64() == Some(0.0))),
            Value::String(text) => !text.is_empty(),
            _ => false,
        })
        .or_else(|| (body["type"] == "error").then_some(body))
}

/// The failure for a provider's error value. `status` is the HTTP status when
/// it was an error itself, and `None` for an error inside a 2xx reply.
///
/// Google's `RetryInfo` sets `retry_after` for every provider, not only for
/// Gemini's: Google's OpenAI-compatible API and proxies may pass it on too. A
/// `Retry-After` header goes before it.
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
    // An error event of the Responses API has only its own type, `error`.
    let error_type = text("type").filter(|name| *name != "error");
    let error_type = error_type.or_else(|| text("status"));
    // Anthropic: `details.error_code`, beside a type that is less precise.
    let precise = (error.get("details"))
        .and_then(|details| details.get("error_code")?.as_str())
        .filter(|code| !code.is_empty() && status.is_some());
    // Google keeps the precise reason below a broad `status`.
    let reason = detail_text(error, "ErrorInfo", "reason");
    let code = text("code").or(precise).or(reason).map(str::to_string);

    let mut failure = describe(code.as_deref(), error_type, &message, status);
    failure.retry_after = detail_text(error, "RetryInfo", "retryDelay").and_then(protobuf_duration);
    // Google names a wait of seconds even when the quota of the day is used up.
    if failure.kind == LlmErrorKind::RateLimited && is_daily_quota(error) {
        failure.kind = LlmErrorKind::QuotaExceeded;
        failure.retry_after = None;
    }
    failure.code = code
        .or_else(|| error_type.map(str::to_string))
        .or_else(|| number.map(|n| n.to_string()));
    failure
}

/// Whether a Google error is about a quota per day, such as
/// `GenerateRequestsPerDayPerProjectPerModel-FreeTier`.
fn is_daily_quota(error: &Value) -> bool {
    let violations = detail(error, "QuotaFailure", "violations").and_then(Value::as_array);
    violations.into_iter().flatten().any(|violation| {
        let id = violation.get("quotaId").and_then(Value::as_str);
        id.is_some_and(|id| id.contains("PerDay"))
    })
}

/// A text field of one of the typed `details`.
fn detail_text<'a>(error: &'a Value, kind: &str, field: &str) -> Option<&'a str> {
    let text = detail(error, kind, field)?.as_str()?;
    Some(text).filter(|text| !text.is_empty())
}

/// A field of one of the typed `details` in a Google error
/// (<https://google.aip.dev/193>).
fn detail<'a>(error: &'a Value, kind: &str, field: &str) -> Option<&'a Value> {
    let is_kind = |detail: &&Value| {
        let name = detail.get("@type").and_then(Value::as_str);
        name.is_some_and(|name| name.rsplit('.').next() == Some(kind))
    };
    let details = error.get("details")?.as_array()?;
    details.iter().find(is_kind)?.get(field)
}

/// A duration as protobuf writes it in JSON: `"3.5s"`.
fn protobuf_duration(text: &str) -> Option<Duration> {
    seconds(text.trim().strip_suffix('s')?, 1.0)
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
        failure.message = failure.message.replace(key, "[redacted]");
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
            "insufficient_quota"
            | "billing_hard_limit_reached"
            | "billing_not_active"
            | "enforced_spend_limit_reached"
            | "contract_spend_limit_reached" => return QuotaExceeded,
            "context_length_exceeded" | "exceed_context_size_error" => return ContextLength,
            "content_filter"
            | "content_policy_violation"
            | "image_content_policy_violation"
            | "bio_policy"
            | "cyber_policy"
            | "misalignment_policy_violation" => return ContentFilter,
            "invalid_api_key" | "API_KEY_INVALID" => return Authentication,
            "model_not_found" => return NotFound,
            // Whatever the status: OpenAI has used 429 and 503.
            "slow_down" => return RateLimited,
            _ => {}
        }
    }
    match status.map(|s| s.as_u16()) {
        Some(401) => Authentication,
        Some(402) => QuotaExceeded,
        Some(403) => PermissionDenied,
        // A part of the conversation, not the model.
        Some(404) if message.starts_with("Item with id") => InvalidRequest,
        Some(404) => NotFound,
        Some(408 | 409) => Server,
        Some(429) => RateLimited,
        Some(400 | 413 | 422) if says_context_is_full(message) => ContextLength,
        Some(400..=499) => InvalidRequest,
        Some(500..) => Server,
        Some(_) => InvalidResponse,
        // An error inside a 2xx reply, with nothing but its names to go by. Beside a
        // code that is not known here, the text says more than a broad type.
        None => match code.or(error_type).and_then(kind_of) {
            None | Some(InvalidRequest) if says_context_is_full(message) => ContextLength,
            kind => (kind.or_else(|| kind_of(error_type?))).unwrap_or(InvalidResponse),
        },
    }
}

/// What the name of an error says, if it says enough without a status.
fn kind_of(name: &str) -> Option<LlmErrorKind> {
    use LlmErrorKind::*;
    Some(match name {
        "rate_limit_exceeded" | "rate_limit_error" | "RESOURCE_EXHAUSTED" => RateLimited,
        "server_error"
        | "internal_error"
        | "api_error"
        | "overloaded_error"
        | "conflict_error"
        | "server_is_overloaded"
        | "service_unavailable_error"
        | "INTERNAL"
        | "UNAVAILABLE"
        | "DEADLINE_EXCEEDED" => Server,
        "timeout_error" | "vector_store_timeout" => Timeout,
        "billing_error" => QuotaExceeded,
        "authentication_error" | "UNAUTHENTICATED" => Authentication,
        "permission_error" | "PERMISSION_DENIED" => PermissionDenied,
        "not_found_error" | "NOT_FOUND" => NotFound,
        "invalid_request_error"
        | "request_too_large"
        | "INVALID_ARGUMENT"
        | "invalid_prompt"
        | "invalid_encrypted_content"
        | "data_residency_mismatch" => InvalidRequest,
        // OpenAI has more than ten for pictures that it cannot use, and one for
        // those that it cannot make: `image_generation_failed`.
        _ if name.contains("image") && !name.ends_with("_failed") => InvalidRequest,
        _ => return None,
    })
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

/// A number of which `per_second` make a second.
fn seconds(value: &str, per_second: f64) -> Option<Duration> {
    // Callers may add this to a clock, so keep absurd values representable.
    const MAX_SECONDS: f64 = 365.0 * 24.0 * 3600.0;
    let number = value.parse::<f64>().ok().filter(|n| *n >= 0.0)?;
    Duration::try_from_secs_f64((number / per_second).min(MAX_SECONDS)).ok()
}

/// `retry-after-ms`, or `Retry-After` as seconds or as an HTTP date.
fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    if let Some(wait) = header(headers, "retry-after-ms").and_then(|ms| seconds(ms, 1000.0)) {
        return Some(wait);
    }
    let value = header(headers, RETRY_AFTER.as_str())?;
    seconds(value, 1.0).or_else(|| {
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
    fn an_empty_error_field_is_no_error() {
        for error in [
            json!(null),
            json!({}),
            json!(""),
            json!({"code": 0, "message": ""}),
            json!({"code": 0.0, "message": null}),
        ] {
            assert_eq!(find_error(&json!({"error": error})), None);
        }
        for error in [json!("busy"), json!({"code": 429, "message": ""})] {
            assert!(find_error(&json!({"error": error})).is_some(), "{error}");
        }
        let event = json!({"type": "error", "error": {"code": 0, "message": ""}});
        assert_eq!(find_error(&event), Some(&event));
    }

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
            (Some(503), json!({"code": "slow_down"}), RateLimited),
            (None, json!({"code": "slow_down"}), RateLimited),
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
            // Anthropic.
            (Some(529), json!({"type": "overloaded_error"}), Server),
            (
                Some(413),
                json!({"type": "request_too_large"}),
                InvalidRequest,
            ),
            (
                Some(429),
                json!({"type": "rate_limit_error",
                       "details": {"error_code": "enforced_spend_limit_reached"}}),
                QuotaExceeded,
            ),
            (
                Some(429),
                json!({"type": "rate_limit_error",
                       "details": {"error_code": "contract_spend_limit_reached"}}),
                QuotaExceeded,
            ),
            (
                Some(429),
                json!({"type": "rate_limit_error",
                       "details": {"error_code": "schema_compilation_rate_limit_exceeded"}}),
                RateLimited,
            ),
            (None, json!({"type": "overloaded_error"}), Server),
            (
                None,
                json!({"type": "overloaded_error", "details": {"error_code": "new"}}),
                Server,
            ),
            (None, json!({"type": "timeout_error"}), Timeout),
            (None, json!({"type": "billing_error"}), QuotaExceeded),
            (None, json!({"type": "request_too_large"}), InvalidRequest),
            // OpenAI's Responses API. The last two are repaired by sending less.
            (Some(400), json!({"code": "bio_policy"}), ContentFilter),
            (
                None,
                json!({"code": "invalid_value", "type": "invalid_request_error"}),
                InvalidRequest,
            ),
            (
                None,
                json!({"code": "invalid_encrypted_content"}),
                InvalidRequest,
            ),
            (
                Some(404),
                json!({"message": "Item with id 'rs_1' not found."}),
                InvalidRequest,
            ),
        ];
        for (status, error, expected) in cases {
            let status = status.map(|s| StatusCode::from_u16(s).unwrap());
            let failure = failure_from_error(&error, status);
            assert_eq!(failure.kind, expected, "{status:?} {error}");
        }
    }

    /// Without a status, for the ways in which each provider names its errors.
    #[test]
    fn a_full_context_is_not_retried_because_of_a_broad_type() {
        let full = "This model's maximum context length is 4096 tokens";
        for (names, when_full, otherwise) in [
            // A code nobody knows, beside a type that says less than the text.
            (
                json!({"code": "new", "type": "server_error"}),
                ContextLength,
                Server,
            ),
            (
                json!({"code": "new", "type": "invalid_request_error"}),
                ContextLength,
                InvalidRequest,
            ),
            (
                json!({"code": "new", "type": "rate_limit_error"}),
                ContextLength,
                RateLimited,
            ),
            // Google, with the reason of `ErrorInfo`.
            (
                json!({"status": "INTERNAL", "details": [
                    {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "NEW"}]}),
                ContextLength,
                Server,
            ),
            // Nothing that is known.
            (json!({}), ContextLength, InvalidResponse),
            (json!({"code": "new"}), ContextLength, InvalidResponse),
            (json!({"type": "error"}), ContextLength, InvalidResponse),
            // Only that the request is wrong: OpenAI, Anthropic, Google.
            (
                json!({"type": "invalid_request_error"}),
                ContextLength,
                InvalidRequest,
            ),
            (
                json!({"type": "request_too_large"}),
                ContextLength,
                InvalidRequest,
            ),
            (
                json!({"status": "INVALID_ARGUMENT"}),
                ContextLength,
                InvalidRequest,
            ),
            (
                json!({"code": "image_generation_failed", "type": "server_error"}),
                ContextLength,
                Server,
            ),
            // The most precise name there is says something else.
            (json!({"code": "server_error"}), Server, Server),
            (json!({"type": "server_error"}), Server, Server),
            (json!({"type": "api_error"}), Server, Server),
            (json!({"type": "overloaded_error"}), Server, Server),
            (json!({"status": "UNAVAILABLE"}), Server, Server),
            (
                json!({"status": "RESOURCE_EXHAUSTED"}),
                RateLimited,
                RateLimited,
            ),
        ] {
            for (message, expected) in [(full, when_full), ("no", otherwise)] {
                let mut error = names.clone();
                error["message"] = message.into();
                let failure = failure_from_error(&error, None);
                assert_eq!(failure.kind, expected, "{error}");
            }
        }
    }

    #[test]
    fn google_errors_give_their_reason_and_wait() {
        let error = |status: &str, details: Value| json!({"code": 400, "message": "m", "status": status, "details": details});
        let status = |code| Some(StatusCode::from_u16(code).unwrap());
        let bad_key = json!([
            {"@type": "type.googleapis.com/google.rpc.LocalizedMessage", "reason": "no"},
            {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"},
        ]);
        let failure = failure_from_error(&error("INVALID_ARGUMENT", bad_key), status(400));
        assert_eq!(failure.kind, Authentication);
        assert_eq!(failure.code.as_deref(), Some("API_KEY_INVALID"));

        for (delay, wait) in [
            (json!("38s"), Some(Duration::from_secs(38))),
            (json!("0.5s"), Some(Duration::from_millis(500))),
            (json!("soon"), None),
            (json!("-1s"), None),
            (json!(7), None),
        ] {
            let wait_for =
                json!([{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}]);
            let failure = failure_from_error(&error("RESOURCE_EXHAUSTED", wait_for), status(429));
            assert_eq!((failure.kind, failure.retry_after), (RateLimited, wait));
            assert_eq!(failure.code.as_deref(), Some("RESOURCE_EXHAUSTED"));
        }
        // An empty prepaid balance has the same name and another number.
        let failure = failure_from_error(&error("RESOURCE_EXHAUSTED", json!([])), status(402));
        assert_eq!(failure.kind, QuotaExceeded);
        for (name, kind) in [("UNAVAILABLE", Server), ("NOT_FOUND", NotFound)] {
            assert_eq!(
                failure_from_error(&json!({"status": name}), None).kind,
                kind
            );
        }
    }

    #[test]
    fn a_used_up_daily_quota_is_not_a_rate_limit() {
        let error = |ids: &[&str]| {
            let violations: Vec<_> = ids.iter().map(|id| json!({"quotaId": id})).collect();
            json!({"code": 429, "message": "m", "status": "RESOURCE_EXHAUSTED", "details": [
                {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": violations},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "1s"},
            ]})
        };
        let minute = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier";
        let day = "GenerateRequestsPerDayPerProjectPerModel-FreeTier";
        let second = Some(Duration::from_secs(1));
        for (ids, kind, wait) in [
            (&[minute][..], RateLimited, second),
            (&[], RateLimited, second),
            (&[day], QuotaExceeded, None),
            (&[minute, day], QuotaExceeded, None),
        ] {
            for status in [Some(StatusCode::TOO_MANY_REQUESTS), None] {
                let failure = failure_from_error(&error(ids), status);
                assert_eq!((failure.kind, failure.retry_after), (kind, wait), "{ids:?}");
            }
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
