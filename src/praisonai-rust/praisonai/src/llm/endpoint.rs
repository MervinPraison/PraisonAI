//! One URL of an OpenAI-compatible API, with the credentials to call it. Used
//! for chat completions and for embeddings.

use std::future::Future;
use std::time::Duration;

use reqwest::header::{HeaderValue, AUTHORIZATION};
use reqwest::{Response, Url};
use serde_json::Value;

use super::failure::{failure_from_response, sanitize, ResponseMeta};
use super::http::{
    api_url, http_client, is_openai_host, read_reply, resolve_base_url, transport_failure,
};
use crate::error::{LlmErrorKind, LlmFailure};

pub(crate) struct Endpoint {
    client: reqwest::Client,
    url: Url,
    authorization: Option<HeaderValue>,
    key: Option<String>,
}

impl Endpoint {
    /// Check the settings. Fails before any network use.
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
        let url = api_url(&resolve_base_url(base_url), path)?;
        let key = api_key
            .map(str::to_string)
            .or_else(|| std::env::var("OPENAI_API_KEY").ok())
            .map(|key| key.trim().to_string())
            .filter(|key| !key.is_empty());
        if is_openai_host(&url) && key.is_none() {
            return Err(LlmFailure::new(
                LlmErrorKind::Authentication,
                "OPENAI_API_KEY not set",
            ));
        }
        let authorization = match &key {
            None => None,
            Some(key) => {
                let mut value = HeaderValue::try_from(format!("Bearer {key}")).map_err(|_| {
                    LlmFailure::new(
                        LlmErrorKind::Authentication,
                        "the API key contains characters that are not allowed in an HTTP \
                         header, such as a line break",
                    )
                })?;
                value.set_sensitive(true);
                Some(value)
            }
        };
        Ok(Self {
            client: http_client(connect_timeout).map_err(transport_failure)?,
            url,
            authorization,
            key,
        })
    }

    /// Whether requests go to OpenAI itself.
    pub fn is_openai(&self) -> bool {
        is_openai_host(&self.url)
    }

    pub fn host(&self) -> &str {
        self.url.host_str().unwrap_or_default()
    }

    #[cfg(test)]
    pub fn authorization(&self) -> Option<&HeaderValue> {
        self.authorization.as_ref()
    }

    /// The API key in use, to keep it out of messages.
    pub fn key(&self) -> Option<&str> {
        self.key.as_deref()
    }

    /// Make a failure fit to show. See [`sanitize`].
    pub fn sanitize(&self, failure: LlmFailure) -> LlmFailure {
        sanitize(failure, self.key())
    }

    /// Send the request and return the response once its headers are in.
    pub async fn send(&self, body: &Value) -> Result<Response, LlmFailure> {
        let mut request = self.client.post(self.url.clone()).json(body);
        if let Some(value) = &self.authorization {
            request = request.header(AUTHORIZATION, value.clone());
        }
        let response = request.send().await.map_err(transport_failure)?;
        if !response.status().is_success() {
            return Err(failure_from_response(response).await);
        }
        Ok(response)
    }

    /// Send the request and read the whole reply with `parse`, within `limit`.
    pub async fn call<T>(
        &self,
        body: &Value,
        limit: Duration,
        parse: impl Fn(&[u8]) -> Result<T, LlmFailure>,
    ) -> Result<T, LlmFailure> {
        within(limit, "complete reply", async {
            read_whole(self.send(body).await?, parse).await
        })
        .await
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

pub(super) async fn within<T>(
    limit: Duration,
    waiting_for: &str,
    work: impl Future<Output = Result<T, LlmFailure>>,
) -> Result<T, LlmFailure> {
    tokio::time::timeout(limit, work)
        .await
        .unwrap_or_else(|_| Err(timed_out(limit, waiting_for)))
}

pub(super) fn timed_out(limit: Duration, waiting_for: &str) -> LlmFailure {
    LlmFailure::new(
        LlmErrorKind::Timeout,
        format!("no {waiting_for} within {limit:?}"),
    )
}
