//! HTTP plumbing shared by the OpenAI-compatible calls: the client cache, base
//! URL rules, bounded body reads and transport error mapping.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

use reqwest::{Response, Url};

use crate::error::{LlmErrorKind, LlmFailure};

/// Longest wait for a connection to open, unless configured.
pub(crate) const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Most bytes accepted for one reply, so a broken server cannot exhaust memory.
pub(super) const MAX_REPLY_BYTES: usize = 64 * 1024 * 1024;

/// Default OpenAI-compatible API base URL.
pub(crate) const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// Shared HTTP client for the current Tokio runtime and connect timeout.
///
/// `reqwest::Client` holds a connection pool and TLS configuration; building
/// one per provider costs tens of milliseconds and about 1 MB each, and the
/// pools are never shared. One client is kept per runtime, because a pooled
/// connection is driven by the runtime that opened it and dies with it (for
/// example between `#[tokio::test]` cases, or `block_on` in a fresh runtime).
/// Cloning a client is cheap (it is an `Arc`).
///
/// It sets a connect timeout only, which belongs to the client and so to the
/// cache key: callers bound the request itself.
pub(crate) fn http_client(connect_timeout: Duration) -> reqwest::Result<reqwest::Client> {
    type Key = (Option<tokio::runtime::Id>, Duration);
    static CLIENTS: once_cell::sync::Lazy<Mutex<HashMap<Key, reqwest::Client>>> =
        once_cell::sync::Lazy::new(|| Mutex::new(HashMap::new()));

    let runtime = tokio::runtime::Handle::try_current().ok().map(|h| h.id());
    let key = (runtime, connect_timeout);
    if let Some(c) = CLIENTS.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(c.clone());
    }
    // Build outside the lock: loading the root store can take a while. A
    // failed build is returned, not cached, so a later call can retry.
    let built = reqwest::Client::builder()
        .connect_timeout(connect_timeout)
        .build()?;
    let mut clients = CLIENTS.lock().unwrap_or_else(|e| e.into_inner());
    Ok(client_for(&mut clients, key, built))
}

/// At most this many clients are cached. Runtimes that have ended
/// leave entries behind, so the map is cleared when it fills; live runtimes
/// then build a new client on their next request (in-flight clones stay valid).
const MAX_CACHED_CLIENTS: usize = 32;

fn client_for<K: std::hash::Hash + Eq>(
    clients: &mut HashMap<K, reqwest::Client>,
    key: K,
    built: reqwest::Client,
) -> reqwest::Client {
    if !clients.contains_key(&key) && clients.len() >= MAX_CACHED_CLIENTS {
        clients.clear();
    }
    clients.entry(key).or_insert(built).clone()
}

/// Resolve the API base URL: the explicit value, else `OPENAI_BASE_URL`, else
/// the legacy `OPENAI_API_BASE`, else [`DEFAULT_BASE_URL`]. Same order as the
/// Python SDK (TypeScript reads `OPENAI_BASE_URL` only). A trailing `/` is
/// removed so paths can be appended.
pub(crate) fn resolve_base_url(explicit: Option<&str>) -> String {
    resolve_base_url_with(explicit, |name| std::env::var(name).ok())
}

fn resolve_base_url_with(explicit: Option<&str>, env: impl Fn(&str) -> Option<String>) -> String {
    let non_empty = |name: &str| env(name).filter(|s| !s.trim().is_empty());
    base_url_from(
        explicit,
        non_empty("OPENAI_BASE_URL").or_else(|| non_empty("OPENAI_API_BASE")),
    )
}

fn base_url_from(explicit: Option<&str>, from_env: Option<String>) -> String {
    let url = explicit
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .or_else(|| from_env.filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());
    url.trim().trim_end_matches('/').to_string()
}

/// The URL of `path` under `base_url`. A query string on the base URL is kept,
/// as Azure needs its `api-version` there.
pub(super) fn api_url(base_url: &str, path: &[&str]) -> Result<Url, LlmFailure> {
    let invalid = |why: &str| {
        LlmFailure::new(
            LlmErrorKind::InvalidRequest,
            format!("the LLM base URL must be a full http:// or https:// URL: {why}"),
        )
    };
    let mut url = Url::parse(base_url).map_err(|e| invalid(&e.to_string()))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(invalid(&format!("found scheme {:?}", url.scheme())));
    }
    url.path_segments_mut()
        .map_err(|()| invalid("it has no path"))?
        .pop_if_empty()
        .extend(path);
    Ok(url)
}

/// Whether requests go to OpenAI itself, including its regional hosts.
pub(crate) fn is_openai_host(url: &Url) -> bool {
    url.host_str()
        .is_some_and(|host| host == "api.openai.com" || host.ends_with(".api.openai.com"))
}

/// A URL without the parts that can hold credentials.
pub(crate) fn printable_url(url: &str) -> String {
    let Ok(parsed) = Url::parse(url) else {
        return "[invalid URL]".to_string();
    };
    let host = parsed.host_str().unwrap_or_default();
    let port = parsed.port().map(|p| format!(":{p}")).unwrap_or_default();
    format!("{}://{host}{port}{}", parsed.scheme(), parsed.path())
}

/// Type a transport error. The URL is left out, since it can hold credentials.
pub(crate) fn transport_failure(error: reqwest::Error) -> LlmFailure {
    let kind = if error.is_timeout() {
        LlmErrorKind::Timeout
    } else if error.is_builder() {
        LlmErrorKind::InvalidRequest
    } else if error.is_redirect() {
        LlmErrorKind::InvalidResponse
    } else {
        LlmErrorKind::Connection
    };
    let error = error.without_url();
    // reqwest's own text is only "error sending request"; the reason is below.
    let mut message = error.to_string();
    let mut source = std::error::Error::source(&error);
    while let Some(cause) = source {
        message.push_str(": ");
        message.push_str(&cause.to_string());
        source = cause.source();
    }
    LlmFailure::new(kind, message)
}

/// Read a successful reply, up to [`MAX_REPLY_BYTES`].
pub(crate) async fn read_reply(mut response: Response) -> Result<Vec<u8>, LlmFailure> {
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(transport_failure)? {
        if body.len() + chunk.len() > MAX_REPLY_BYTES {
            return Err(reply_too_large());
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

pub(super) fn reply_too_large() -> LlmFailure {
    LlmFailure::new(
        LlmErrorKind::InvalidResponse,
        format!("the reply is larger than {MAX_REPLY_BYTES} bytes"),
    )
}

/// Warn about credentials that go over plain http to another host. They are not
/// refused: gateways on private networks are often set up so.
pub(crate) fn warn_if_unencrypted(url: &Url) {
    // Once per process, because some callers come here for every request.
    static WARNED: std::sync::Once = std::sync::Once::new();
    let host = url.host_str().unwrap_or_default();
    if url.scheme() == "http" && !is_loopback(host) {
        WARNED.call_once(|| {
            tracing::warn!(
                host,
                "credentials are sent without encryption; use https unless you trust the network"
            );
        });
    }
}

fn is_loopback(host: &str) -> bool {
    let address = host.trim_matches(['[', ']']).parse::<std::net::IpAddr>();
    host == "localhost" || address.is_ok_and(|ip| ip.is_loopback())
}

/// Read the start of an error body. Never fails: the status is already known,
/// so a body that is slow, cut or endless only costs detail.
pub(super) async fn read_error_body(response: &mut Response, limit: Duration) -> Vec<u8> {
    const MAX_BYTES: usize = 64 * 1024;
    const MAX_WAIT: Duration = Duration::from_secs(5);
    let mut body = Vec::new();
    let _ = tokio::time::timeout(MAX_WAIT.min(limit), async {
        while let Ok(Some(chunk)) = response.chunk().await {
            let room = MAX_BYTES - body.len();
            body.extend_from_slice(&chunk[..chunk.len().min(room)]);
            if body.len() == MAX_BYTES {
                break;
            }
        }
    })
    .await;
    body
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_this_machine_is_loopback() {
        for (url, expected) in [
            ("http://localhost:1/v1", true),
            ("http://127.0.0.1/", true),
            ("http://[::1]:8/", true),
            ("http://gateway.lan/", false),
            ("http://10.0.0.1/", false),
            ("http://localhost.example.com/", false),
        ] {
            let url = Url::parse(url).unwrap();
            assert_eq!(is_loopback(url.host_str().unwrap()), expected, "{url}");
        }
    }

    #[test]
    fn endpoint_is_built_from_the_base_url() {
        let url = |base: &str| api_url(base, &["chat", "completions"]).map(|u| u.to_string());
        assert_eq!(
            url("http://h:1/v1").unwrap(),
            "http://h:1/v1/chat/completions"
        );
        assert_eq!(
            url("https://h/openai/v1/?api-version=2").unwrap(),
            "https://h/openai/v1/chat/completions?api-version=2"
        );
        for bad in ["localhost:11434/v1", "/v1", "ftp://h/v1"] {
            let failure = url(bad).unwrap_err();
            assert_eq!(failure.kind, LlmErrorKind::InvalidRequest, "{bad}");
        }
    }

    #[test]
    fn only_openai_hosts_count_as_openai() {
        let is_openai = |base: &str| is_openai_host(&Url::parse(base).unwrap());
        assert!(is_openai(DEFAULT_BASE_URL));
        assert!(is_openai("https://eu.api.openai.com/v1"));
        assert!(!is_openai("https://api.openai.com.evil.test/v1"));
        assert!(!is_openai("https://notapi.openai.com/v1"));
        assert!(!is_openai("https://openrouter.ai/api/v1"));
    }

    #[test]
    fn base_url_prefers_explicit_then_env_then_default() {
        let env = Some("http://env.local/v1".to_string());
        assert_eq!(
            base_url_from(Some("http://cfg.local/v1/"), env.clone()),
            "http://cfg.local/v1"
        );
        assert_eq!(base_url_from(None, env), "http://env.local/v1");
        assert_eq!(
            base_url_from(Some("  "), Some(String::new())),
            DEFAULT_BASE_URL
        );
        assert_eq!(base_url_from(None, None), DEFAULT_BASE_URL);
    }

    #[test]
    fn base_url_reads_env_names_in_order() {
        let env = |vars: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                vars.iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| v.to_string())
            }
        };
        let both = env(&[
            ("OPENAI_BASE_URL", "http://new/v1"),
            ("OPENAI_API_BASE", "http://old/v1"),
        ]);
        assert_eq!(resolve_base_url_with(None, both), "http://new/v1");
        let legacy = env(&[
            ("OPENAI_BASE_URL", " "),
            ("OPENAI_API_BASE", "http://old/v1/"),
        ]);
        assert_eq!(resolve_base_url_with(None, legacy), "http://old/v1");
        let none = env(&[]);
        assert_eq!(resolve_base_url_with(None, none), DEFAULT_BASE_URL);
        let set = env(&[("OPENAI_BASE_URL", "http://new/v1")]);
        assert_eq!(
            resolve_base_url_with(Some("http://cfg/v1"), set),
            "http://cfg/v1"
        );
    }

    #[test]
    fn one_cached_client_per_runtime_and_bounded() {
        let mut map = std::collections::HashMap::new();
        client_for(&mut map, 1, reqwest::Client::new());
        client_for(&mut map, 1, reqwest::Client::new());
        assert_eq!(map.len(), 1);
        client_for(&mut map, 2, reqwest::Client::new());
        assert_eq!(map.len(), 2);
        for k in 3..=MAX_CACHED_CLIENTS + 1 {
            client_for(&mut map, k, reqwest::Client::new());
        }
        assert!(map.len() <= MAX_CACHED_CLIENTS);
    }
}
