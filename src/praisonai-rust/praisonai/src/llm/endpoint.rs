//! One URL of a model API, with the credentials to call it. Used for model calls
//! and for embeddings.

use std::future::Future;
use std::time::{Duration, Instant};

use reqwest::header::{HeaderMap, HeaderName, HeaderValue, CONTENT_TYPE};
use reqwest::{Response, Url};

use super::failure::{failure_from_response, redact, sanitize, ResponseMeta};
use super::http::{
    api_url, http_client, read_reply, transport_failure, warn_if_unencrypted, Service, OPENAI,
};
use crate::error::{LlmErrorKind, LlmFailure};

pub(crate) struct Endpoint {
    client: reqwest::Client,
    service: &'static Service,
    url: Url,
    headers: HeaderMap,
    key: Option<String>,
}

impl Endpoint {
    /// An endpoint of OpenAI or a compatible server.
    ///
    /// `path` is appended to the base URL. Without an `api_key` the one in
    /// `OPENAI_API_KEY` is used, for any base URL (see [`LlmConfig::api_key`]).
    /// An explicit blank key means "no key" and does not fall back to the
    /// environment, so that key can be kept from a custom server. OpenAI
    /// itself needs a key.
    ///
    /// [`LlmConfig::api_key`]: super::LlmConfig::api_key
    pub fn new(
        base_url: Option<&str>,
        path: &[&str],
        api_key: Option<&str>,
        connect_timeout: Duration,
    ) -> Result<Self, LlmFailure> {
        // Few calls at a time, so the server may choose HTTP/2.
        Self::of(&OPENAI, base_url, path, api_key, connect_timeout, true)
    }

    /// Check the settings. Fails before any network use.
    pub fn of(
        service: &'static Service,
        base_url: Option<&str>,
        path: &[&str],
        api_key: Option<&str>,
        connect_timeout: Duration,
        http2: bool,
    ) -> Result<Self, LlmFailure> {
        let url = api_url(&service.base_url(base_url), path)?;
        let key = service.key(api_key);
        if service.is_at(&url) && key.is_none() {
            return Err(LlmFailure::new(
                LlmErrorKind::Authentication,
                format!("{} not set", service.key_env.join(" or ")),
            ));
        }
        let mut headers = HeaderMap::new();
        for (name, value) in service.headers {
            headers.insert(
                HeaderName::from_static(name),
                HeaderValue::from_static(value),
            );
        }
        if let Some(key) = &key {
            let value = HeaderValue::try_from(format!("{}{key}", service.key_prefix));
            let mut value = value.map_err(|_| {
                LlmFailure::new(
                    LlmErrorKind::Authentication,
                    "the API key contains characters that are not allowed in an HTTP \
                     header, such as a line break",
                )
            })?;
            value.set_sensitive(true);
            headers.insert(HeaderName::from_static(service.key_header), value);
            warn_if_unencrypted(&url);
        }
        Ok(Self {
            client: http_client(connect_timeout, http2).map_err(transport_failure)?,
            service,
            url,
            headers,
            key,
        })
    }

    /// Whether requests go to the service itself, not to a gateway.
    pub fn is_official(&self) -> bool {
        self.service.is_at(&self.url)
    }

    /// Add to the query of the URL, unless the base URL sets this already.
    pub fn add_query(&mut self, name: &str, value: &str) {
        if !self.url.query_pairs().any(|(known, _)| known == name) {
            self.url.query_pairs_mut().append_pair(name, value);
        }
    }

    pub fn host(&self) -> &str {
        self.url.host_str().unwrap_or_default()
    }

    #[cfg(test)]
    pub fn authorization(&self) -> Option<&HeaderValue> {
        self.headers.get(self.service.key_header)
    }

    /// The API key in use, to keep it out of messages.
    pub fn key(&self) -> Option<&str> {
        self.key.as_deref()
    }

    /// Make a failure fit to show. See [`sanitize`].
    pub fn sanitize(&self, failure: LlmFailure) -> LlmFailure {
        sanitize(failure, self.key())
    }

    /// Send `body`, which is JSON, and return the response once its headers are
    /// in. Failures do not contain the API key.
    pub async fn send(
        &self,
        body: Vec<u8>,
        deadline: Deadline,
        waiting_for: &str,
    ) -> Result<Response, LlmFailure> {
        let request = (self.client.post(self.url.clone()))
            .headers(self.headers.clone())
            .header(CONTENT_TYPE, "application/json")
            .body(body);
        let sent = async { request.send().await.map_err(transport_failure) };
        let response = deadline.enforce(waiting_for, sent).await?;
        if !response.status().is_success() {
            let failure = failure_from_response(response, deadline.left()).await;
            return Err(redact(failure, self.key()));
        }
        Ok(response)
    }

    /// Send the request and read the whole reply with `parse`. Failures do not
    /// contain the API key.
    pub async fn call<T>(
        &self,
        body: Vec<u8>,
        deadline: Deadline,
        parse: impl Fn(&[u8]) -> Result<T, LlmFailure>,
    ) -> Result<T, LlmFailure> {
        const WHAT: &str = "complete reply";
        let response = self.send(body, deadline, WHAT).await?;
        let reply = deadline.enforce(WHAT, read_whole(response, parse)).await;
        reply.map_err(|failure| redact(failure, self.key()))
    }
}

/// Read a reply, up to a size limit. Failures keep the response's details.
pub(super) async fn read_whole<T>(
    response: Response,
    parse: impl Fn(&[u8]) -> Result<T, LlmFailure>,
) -> Result<T, LlmFailure> {
    let meta = ResponseMeta::new(&response);
    let reply = read_reply(response).await.and_then(|bytes| parse(&bytes));
    reply.map_err(|failure| meta.stamp(failure))
}

/// The time that one attempt may take, with everything it has to send.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Deadline {
    started: Instant,
    limit: Duration,
}

impl Deadline {
    /// `limit` from now.
    pub fn after(limit: Duration) -> Self {
        Self {
            started: Instant::now(),
            limit,
        }
    }

    pub fn left(&self) -> Duration {
        self.limit.saturating_sub(self.started.elapsed())
    }

    pub async fn enforce<T>(
        &self,
        waiting_for: &str,
        work: impl Future<Output = Result<T, LlmFailure>>,
    ) -> Result<T, LlmFailure> {
        tokio::time::timeout(self.left(), work)
            .await
            .unwrap_or_else(|_| Err(timed_out(self.limit, waiting_for)))
    }
}

pub(super) fn timed_out(limit: Duration, waiting_for: &str) -> LlmFailure {
    LlmFailure::new(
        LlmErrorKind::Timeout,
        format!("no {waiting_for} within {limit:?}"),
    )
}
