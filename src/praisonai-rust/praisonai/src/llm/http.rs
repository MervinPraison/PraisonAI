//! HTTP plumbing shared by the OpenAI-compatible calls: the client cache, base
//! URL rules, bounded body reads and transport error mapping.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

use reqwest::header::LOCATION;
use reqwest::{Response, Url};

use crate::error::{LlmErrorKind, LlmFailure};

/// Longest wait for a connection to open, unless configured.
pub(crate) const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Most bytes accepted for one reply, so a broken server cannot exhaust memory.
pub(super) const MAX_REPLY_BYTES: usize = 64 * 1024 * 1024;

/// Default OpenAI-compatible API base URL.
pub(crate) const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// The runtime (`None`: outside of one), and the settings of the client.
type ClientKey = (Option<tokio::runtime::Id>, (Duration, bool));

static CLIENTS: once_cell::sync::Lazy<Mutex<HashMap<ClientKey, reqwest::Client>>> =
    once_cell::sync::Lazy::new(Mutex::default);

/// Drops the clients of a runtime when that ends. Tokio has no call that tells,
/// but it drops the tasks of a runtime then, so one of them holds this.
struct ForgetClients(tokio::runtime::Id);

impl Drop for ForgetClients {
    fn drop(&mut self) {
        let mut clients = CLIENTS.lock().unwrap_or_else(|e| e.into_inner());
        clients.retain(|key, _| key.0 != Some(self.0));
    }
}

/// Shared HTTP client for the current Tokio runtime and connect timeout.
///
/// `reqwest::Client` holds a connection pool and TLS configuration; building
/// one per provider reads the system's root certificates each time (1.3 ms and
/// 100 KB on Linux), and the pools are never shared. One client is kept per runtime, because a pooled
/// connection is driven by the runtime that opened it and dies with it (for
/// example between `#[tokio::test]` cases, or `block_on` in a fresh runtime).
/// Cloning a client is cheap (it is an `Arc`).
///
/// Without `http2` every call in flight has a connection of its own, see
/// [`LlmConfig::http2`](super::LlmConfig::http2).
///
/// A connection that nobody uses is closed after 4 seconds: many servers close
/// theirs after 5, and a request that meets the close halfway fails.
///
/// It sets a connect timeout only, which belongs to the client and so to the
/// cache key, like `http2`: callers bound the request itself.
pub(crate) fn http_client(
    connect_timeout: Duration,
    http2: bool,
) -> reqwest::Result<reqwest::Client> {
    let handle = tokio::runtime::Handle::try_current().ok();
    let runtime = handle.as_ref().map(|h| h.id());
    let key = (runtime, (connect_timeout, http2));
    if let Some(c) = CLIENTS.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(c.clone());
    }
    // Build outside the lock: loading the root store can take a while. A
    // failed build is returned, not cached, so a later call can retry.
    let mut builder = reqwest::Client::builder();
    if !http2 {
        builder = builder.http1_only();
    }
    let built = builder
        .connect_timeout(connect_timeout)
        .pool_idle_timeout(Duration::from_secs(4))
        .redirect(same_server_only())
        .build()?;
    let mut clients = CLIENTS.lock().unwrap_or_else(|e| e.into_inner());
    let first = clients.keys().all(|known| known.0 != runtime);
    let client = client_for(&mut clients, key, built);
    // Unlock first: a runtime that is ending drops a new task at once.
    drop(clients);
    if let (true, Some(handle)) = (first, handle) {
        let forget = ForgetClients(handle.id());
        handle.spawn(async move {
            let _forget = forget;
            std::future::pending::<()>().await
        });
    }
    Ok(client)
}

/// Follow redirects within one server only. On the way to another one, reqwest
/// drops `Authorization` but not other headers that hold a key, and an API has
/// no reason to send prompts elsewhere: the redirect itself is the answer.
fn same_server_only() -> reqwest::redirect::Policy {
    let server = |url: &Url| {
        let host = url.host_str().map(str::to_string);
        (url.scheme().to_string(), host, url.port_or_known_default())
    };
    reqwest::redirect::Policy::custom(move |attempt| {
        let from = attempt.previous().first().map(server);
        if from != Some(server(attempt.url())) {
            attempt.stop()
        } else if attempt.previous().len() > 10 {
            attempt.error("too many redirects")
        } else {
            attempt.follow()
        }
    })
}

/// The failure for a redirect that [`same_server_only`] did not follow. Only the
/// origin of the target is shown, as the rest can hold credentials.
pub(super) fn unfollowed_redirect(response: &Response) -> Option<LlmFailure> {
    if !response.status().is_redirection() {
        return None;
    }
    let target = response.headers().get(LOCATION)?.to_str().ok()?;
    let origin = response.url().join(target).ok()?.origin();
    if origin == response.url().origin() {
        return None;
    }
    let origin = origin.ascii_serialization();
    let message = format!(
        "the server redirects to another one, {origin}, and this was not followed, to keep the \
         API key and the prompt from it. If that server is right, set base_url to an address there"
    );
    Some(LlmFailure::new(LlmErrorKind::InvalidResponse, message))
}

/// At most this many clients are cached for one runtime, each with other
/// settings. Then they are dropped, and it builds new ones on its next requests
/// (in-flight clones stay valid). Other runtimes keep theirs.
const MAX_CACHED_CLIENTS: usize = 32;

fn client_for<R: std::hash::Hash + Eq + Copy, S: std::hash::Hash + Eq>(
    clients: &mut HashMap<(R, S), reqwest::Client>,
    key: (R, S),
    built: reqwest::Client,
) -> reqwest::Client {
    let runtime = key.0;
    let cached = clients.keys().filter(|known| known.0 == runtime).count();
    if !clients.contains_key(&key) && cached >= MAX_CACHED_CLIENTS {
        clients.retain(|known, _| known.0 != runtime);
    }
    clients.entry(key).or_insert(built).clone()
}

/// Resolve the API base URL: the explicit value, else `OPENAI_BASE_URL`, else
/// the legacy `OPENAI_API_BASE`, else [`DEFAULT_BASE_URL`]. Same order as the
/// Python SDK (TypeScript reads `OPENAI_BASE_URL` only). A trailing `/` is
/// removed so paths can be appended.
pub(crate) fn resolve_base_url(explicit: Option<&str>) -> String {
    OPENAI.base_url(explicit)
}

/// Where a model API is, and how to sign in to it.
pub(crate) struct Service {
    pub default_base_url: &'static str,
    /// Environment variables for another base URL, the first one set wins.
    pub base_url_env: &'static [&'static str],
    /// The same for the API key.
    pub key_env: &'static [&'static str],
    /// The header that carries the key, and what precedes the key in it.
    pub key_header: &'static str,
    pub key_prefix: &'static str,
    /// Sent with every request.
    pub headers: &'static [(&'static str, &'static str)],
    /// The service's own hosts, subdomains included. They need a key.
    pub host: &'static str,
}

pub(crate) static OPENAI: Service = Service {
    default_base_url: DEFAULT_BASE_URL,
    base_url_env: &["OPENAI_BASE_URL", "OPENAI_API_BASE"],
    key_env: &["OPENAI_API_KEY"],
    key_header: "authorization",
    key_prefix: "Bearer ",
    headers: &[],
    host: "api.openai.com",
};

/// A variable of the process environment.
pub(super) fn from_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

impl Service {
    /// The explicit base URL, else the one from the environment, else the
    /// service's own, without a trailing `/`.
    pub fn base_url(&self, explicit: Option<&str>) -> String {
        self.base_url_with(explicit, from_env)
    }

    fn base_url_with(
        &self,
        explicit: Option<&str>,
        env: impl Fn(&str) -> Option<String>,
    ) -> String {
        let url = self.configured_url_with(explicit, env);
        let url = url.unwrap_or_else(|| self.default_base_url.to_string());
        url.trim().trim_end_matches('/').to_string()
    }

    /// The base URL that is set, in code or in the environment, if any.
    pub fn configured_url_with(
        &self,
        explicit: Option<&str>,
        env: impl Fn(&str) -> Option<String>,
    ) -> Option<String> {
        let explicit = explicit.map(str::to_string).into_iter();
        explicit
            .chain(self.base_url_env.iter().filter_map(|name| env(name)))
            .find(|url| !url.trim().is_empty())
    }

    /// The API key: the explicit one, also if it is blank (no key), else the one
    /// from the environment.
    pub fn key(&self, explicit: Option<&str>) -> Option<String> {
        let key = match explicit {
            Some(key) => key.to_string(),
            None => (self.key_env.iter())
                .filter_map(|name| from_env(name))
                .find(|key| !key.trim().is_empty())?,
        };
        Some(key.trim().to_string()).filter(|key| !key.is_empty())
    }

    /// Whether `url` is the service itself and not a gateway or another server.
    pub fn is_at(&self, url: &Url) -> bool {
        url.host_str().is_some_and(|host| {
            host.strip_suffix(self.host)
                .is_some_and(|sub| sub.is_empty() || sub.ends_with('.'))
        })
    }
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
    OPENAI.is_at(url)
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
        let from = |explicit, env: Option<&'static str>| {
            OPENAI.base_url_with(explicit, |_| env.map(str::to_string))
        };
        let env = Some("http://env.local/v1");
        assert_eq!(
            from(Some("http://cfg.local/v1/"), env),
            "http://cfg.local/v1"
        );
        assert_eq!(from(None, env), "http://env.local/v1");
        assert_eq!(from(Some("  "), Some("")), DEFAULT_BASE_URL);
        assert_eq!(from(None, None), DEFAULT_BASE_URL);

        let is_set = |env: Option<&'static str>| {
            let url = OPENAI.configured_url_with(None, |_| env.map(str::to_string));
            url.is_some()
        };
        assert!(is_set(Some(DEFAULT_BASE_URL)));
        assert!(!is_set(Some(" ")) && !is_set(None));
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
        assert_eq!(OPENAI.base_url_with(None, both), "http://new/v1");
        let legacy = env(&[
            ("OPENAI_BASE_URL", " "),
            ("OPENAI_API_BASE", "http://old/v1/"),
        ]);
        assert_eq!(OPENAI.base_url_with(None, legacy), "http://old/v1");
        let none = env(&[]);
        assert_eq!(OPENAI.base_url_with(None, none), DEFAULT_BASE_URL);
        let set = env(&[("OPENAI_BASE_URL", "http://new/v1")]);
        assert_eq!(
            OPENAI.base_url_with(Some("http://cfg/v1"), set),
            "http://cfg/v1"
        );
    }

    #[test]
    fn one_cached_client_per_runtime_and_bounded() {
        let mut map = std::collections::HashMap::new();
        client_for(&mut map, (1, 1), reqwest::Client::new());
        client_for(&mut map, (1, 1), reqwest::Client::new());
        assert_eq!(map.len(), 1);
        client_for(&mut map, (2, 1), reqwest::Client::new());
        assert_eq!(map.len(), 2);
        for k in 2..=MAX_CACHED_CLIENTS + 1 {
            client_for(&mut map, (2, k), reqwest::Client::new());
        }
        assert!(map.len() <= MAX_CACHED_CLIENTS);
        assert!(map.contains_key(&(1, 1)), "of another runtime");
    }

    #[test]
    fn a_runtime_keeps_its_clients_until_it_ends() {
        let new_runtime = || {
            let mut builder = tokio::runtime::Builder::new_current_thread();
            builder.enable_all().build().unwrap()
        };
        let caches = |runtime: &tokio::runtime::Runtime| {
            runtime.block_on(async { http_client(DEFAULT_CONNECT_TIMEOUT, false).unwrap() });
        };
        let cached = |id| {
            let clients = CLIENTS.lock().unwrap_or_else(|e| e.into_inner());
            clients.keys().any(|key| key.0 == Some(id))
        };
        let runtime = new_runtime();
        caches(&runtime);
        let others: Vec<_> = (0..=MAX_CACHED_CLIENTS).map(|_| new_runtime()).collect();
        others.iter().for_each(caches);
        let ids: Vec<_> = others.iter().map(|other| other.handle().id()).collect();
        assert!(cached(runtime.handle().id()) && ids.iter().all(|id| cached(*id)));
        drop(others);
        assert!(!ids.iter().any(|id| cached(*id)));
        assert!(cached(runtime.handle().id()));
    }

    #[tokio::test]
    async fn https_servers_are_offered_http2_only_on_request() {
        use crate::llm::{LlmConfig, LlmProvider, Message, OpenAiProvider};
        use tokio::io::AsyncReadExt;
        for http2 in [false, true] {
            let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("https://{}/v1", server.local_addr().unwrap());
            let mut config = LlmConfig::new("m")
                .api_key("k")
                .base_url(url)
                .max_retries(0);
            if http2 {
                config = config.http2(true);
            }
            let hello = async {
                let (mut connection, _) = server.accept().await.unwrap();
                let mut header = [0; 5];
                connection.read_exact(&mut header).await.unwrap();
                let mut hello = vec![0; usize::from(u16::from_be_bytes([header[3], header[4]]))];
                connection.read_exact(&mut hello).await.unwrap();
                hello
            };
            // Protocols are offered in clear text, each after its length.
            let provider = OpenAiProvider::new(config);
            let messages = [Message::user("Hi")];
            let both = async { tokio::join!(provider.chat(&messages, None), hello).1 };
            let hello = tokio::time::timeout(Duration::from_secs(10), both).await;
            let hello = hello.unwrap();
            let offers = |name: &[u8]| hello.windows(name.len()).any(|part| part == name);
            assert!(offers(b"\x08http/1.1"));
            assert_eq!(offers(b"\x02h2"), http2);
        }
    }

    #[tokio::test]
    async fn a_key_does_not_follow_a_redirect_to_another_server() {
        use crate::llm::test_server::{Reply, TestServer};
        let ok = || Reply::json(serde_json::json!({}));
        let away = TestServer::start([ok()]).await;
        let location = format!("Location: {}/x\r\n", away.base_url);
        let moved = Reply::new("307 Temporary Redirect", &location, "");
        let within = Reply::new("307 Temporary Redirect", "Location: /v1/y\r\n", "");
        let server = TestServer::start([moved, within, ok()]).await;
        let client = http_client(DEFAULT_CONNECT_TIMEOUT, false).unwrap();
        let ask = || {
            let request = client.post(format!("{}/x", server.base_url));
            request.header("x-goog-api-key", "secret").body("{}").send()
        };
        assert_eq!(ask().await.unwrap().status(), 307);
        assert_eq!(away.requests().len(), 0);
        assert_eq!(ask().await.unwrap().status(), 200);
        assert!(server.requests()[2].head.contains("x-goog-api-key: secret"));
    }

    #[tokio::test]
    async fn a_redirect_to_another_server_says_where_to() {
        use crate::llm::test_server::{Reply, TestServer};
        use crate::llm::{LlmConfig, LlmProvider, Message, OpenAiProvider};
        let location = "Location: https://user:hunter2@gateway.test:8443/v1/x?key=q-secret\r\n";
        let moved = Reply::new("308 Permanent Redirect", location, "");
        let server = TestServer::start([moved]).await;
        let config = LlmConfig::new("m").api_key("k").base_url(&server.base_url);
        let asked = OpenAiProvider::new(config);
        let error = asked.chat(&[Message::user("Hi")], None).await.unwrap_err();
        let failure = error.llm_failure().unwrap();
        assert_eq!(failure.status, Some(308));
        assert!(!failure.kind.is_retryable());
        let text = &failure.message;
        assert!(
            text.contains("https://gateway.test:8443,") && text.contains("base_url"),
            "{text}"
        );
        assert!(
            !text.contains("hunter2") && !text.contains("q-secret"),
            "{text}"
        );
        assert_eq!(server.requests().len(), 1);
    }
}
