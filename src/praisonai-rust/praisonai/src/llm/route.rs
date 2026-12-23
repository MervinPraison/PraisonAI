//! Which provider answers for a model.

use std::sync::Arc;

use super::http::{resolve_base_url, DEFAULT_BASE_URL};
use super::{AnthropicProvider, GeminiProvider, LlmConfig, LlmProvider, OpenAiProvider};

/// The provider for `config`, as an [`Agent`](crate::Agent) picks it.
///
/// `anthropic/…` and `gemini/…` (or `google/…`) models use the APIs of
/// Anthropic and Google with their own keys. Everything else is for OpenAI and
/// compatible servers. So is every model once a base URL is set, in `config` or
/// with `OPENAI_BASE_URL`: gateways have such names too.
///
/// An explicit `api_key` goes to the vendor that the prefix names, whoever
/// issued it: change both together.
pub fn provider_for(config: LlmConfig) -> Arc<dyn LlmProvider> {
    let has_server = has_base_url(&config) || resolve_base_url(None) != DEFAULT_BASE_URL;
    route(config, has_server)
}

fn route(config: LlmConfig, has_server: bool) -> Arc<dyn LlmProvider> {
    let vendor = config.model.split_once('/').map(|(vendor, _)| vendor);
    let native = vendor.filter(|_| !has_server);
    (native.and_then(|vendor| native_provider(vendor, &config)))
        .unwrap_or_else(|| Arc::new(OpenAiProvider::new(config)))
}

/// The provider for the API of `vendor` itself, if there is one besides OpenAI's.
pub(crate) fn native_provider(vendor: &str, config: &LlmConfig) -> Option<Arc<dyn LlmProvider>> {
    match vendor.to_ascii_lowercase().as_str() {
        "anthropic" => Some(Arc::new(AnthropicProvider::new(config.clone()))),
        "gemini" | "google" => Some(Arc::new(GeminiProvider::new(config.clone()))),
        _ => None,
    }
}

pub(crate) fn has_base_url(config: &LlmConfig) -> bool {
    let url = config.base_url.as_deref();
    url.is_some_and(|url| !url.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{LlmRequest, Message};

    /// Which key a provider without one asks for, or `None` if it has a server.
    async fn asks_for(model: &str, has_server: bool) -> String {
        let config = LlmConfig::new(model).api_key("");
        let messages = [Message::user("Hi")];
        let provider = route(config, has_server);
        let failure = provider.respond(LlmRequest::new(&messages, None)).await;
        failure.unwrap_err().to_string()
    }

    #[tokio::test]
    async fn the_model_prefix_picks_the_provider() {
        for (model, key) in [
            ("anthropic/claude-sonnet-5-6", "ANTHROPIC_API_KEY"),
            ("gemini/gemini-3.5-flash", "GEMINI_API_KEY"),
            ("google/gemini-3.5-flash", "GEMINI_API_KEY"),
        ] {
            let error = asks_for(model, false).await;
            assert!(error.contains(key), "{model}: {error}");
        }
        for model in ["gpt-6-luna", "openai/gpt-6-luna", "claude-sonnet-5-6"] {
            let provider = route(LlmConfig::new(model), false);
            assert_eq!(provider.model(), model);
        }
    }

    #[tokio::test]
    async fn a_gateway_gets_every_model() {
        use crate::llm::test_server::{Reply, TestServer};
        let server = TestServer::start([Reply::json(serde_json::json!({
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]
        }))])
        .await;
        let config = LlmConfig::new("anthropic/claude-sonnet-5-6").base_url(&server.base_url);
        let messages = [Message::user("Hi")];
        let request = LlmRequest::new(&messages, None);
        let reply = provider_for(config).respond(request).await.unwrap();
        assert_eq!(reply.content, "ok");
        let sent = server.requests();
        assert_eq!(sent[0].body["model"], "anthropic/claude-sonnet-5-6");
    }
}
