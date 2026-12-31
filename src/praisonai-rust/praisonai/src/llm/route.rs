//! Which API answers for a model.

use std::sync::Arc;

use reqwest::Url;

use super::http::{from_env, OPENAI};
use super::openai::in_family;
use super::{
    AnthropicProvider, GeminiProvider, LlmConfig, LlmProvider, OpenAiProvider,
    OpenAiResponsesProvider,
};

/// The provider for `config`, as an [`Agent`](crate::Agent) picks it.
///
/// `anthropic/…` and `gemini/…` (or `google/…`) models use the APIs of
/// Anthropic and Google with their own keys. Everything else is for OpenAI and
/// compatible servers. So is every model once a base URL is set, in `config` or
/// with `OPENAI_BASE_URL`: gateways have such names too.
///
/// OpenAI's own models use its Responses API ([`OpenAiResponsesProvider`]), also
/// with a base URL at OpenAI, such as that of a region. Other servers, and the
/// models that OpenAI offers for Chat Completions only, get Chat Completions
/// ([`OpenAiProvider`]). So does a `max_tokens` below 16, which only that takes.
/// To choose the API yourself, create that provider.
///
/// An explicit `api_key` goes to the vendor that the prefix names, whoever
/// issued it: change both together.
pub fn provider_for(config: LlmConfig) -> Arc<dyn LlmProvider> {
    Api::of_model(&config, from_env).provider(config)
}

/// The provider for a failover profile of `vendor`, or `None` if that has no
/// API here and no base URL. Unlike a model's prefix, `vendor` says whose key
/// this is, so `OPENAI_BASE_URL` counts for OpenAI only.
pub(crate) fn provider_of(vendor: &str, config: LlmConfig) -> Option<Arc<dyn LlmProvider>> {
    Some(Api::of_vendor(vendor, &config, from_env)?.provider(config))
}

/// Whether an agent may set its usual temperature, which the user did not choose,
/// for the provider of `config`. Never for Claude, whoever serves it.
pub(crate) fn takes_temperature(config: &LlmConfig) -> bool {
    match Api::of_model(config, from_env) {
        Api::Anthropic => false,
        Api::Gemini => true,
        Api::Responses | Api::ChatCompletions => {
            !super::openai::is_claude(&config.model) && super::openai::takes_temperature(config)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Api {
    Anthropic,
    Gemini,
    Responses,
    ChatCompletions,
}

impl Api {
    /// See [`provider_for`].
    fn of_model(config: &LlmConfig, env: impl Fn(&str) -> Option<String>) -> Self {
        let server = OPENAI.configured_url_with(config.base_url.as_deref(), env);
        let vendor = config.model.split_once('/').map(|(vendor, _)| vendor);
        (vendor.filter(|_| server.is_none()))
            .and_then(Self::native)
            .unwrap_or_else(|| Self::at(server.as_deref(), config))
    }

    /// See [`provider_of`].
    fn of_vendor(
        vendor: &str,
        config: &LlmConfig,
        env: impl Fn(&str) -> Option<String>,
    ) -> Option<Self> {
        let explicit = config.base_url.as_deref();
        let has_server = explicit.is_some_and(|url| !url.trim().is_empty());
        if has_server || vendor.eq_ignore_ascii_case("openai") {
            let server = OPENAI.configured_url_with(explicit, env);
            return Some(Self::at(server.as_deref(), config));
        }
        Self::native(vendor)
    }

    /// The API of `vendor` itself, if there is one besides OpenAI's.
    fn native(vendor: &str) -> Option<Self> {
        match vendor.to_ascii_lowercase().as_str() {
            "anthropic" => Some(Self::Anthropic),
            "gemini" | "google" => Some(Self::Gemini),
            _ => None,
        }
    }

    /// The API for a model at `server`, which is OpenAI itself if there is none.
    /// Few other servers have the Responses API, and all have Chat Completions.
    fn at(server: Option<&str>, config: &LlmConfig) -> Self {
        let at_openai =
            server.is_none_or(|url| Url::parse(url.trim()).is_ok_and(|url| OPENAI.is_at(&url)));
        let is_allowed = config
            .max_tokens
            .is_none_or(|limit| limit >= MIN_OUTPUT_TOKENS);
        if at_openai && is_allowed && has_responses_api(&config.model) {
            Self::Responses
        } else {
            Self::ChatCompletions
        }
    }

    fn provider(self, config: LlmConfig) -> Arc<dyn LlmProvider> {
        match self {
            Self::Anthropic => Arc::new(AnthropicProvider::new(config)),
            Self::Gemini => Arc::new(GeminiProvider::new(config)),
            Self::Responses => Arc::new(OpenAiResponsesProvider::new(config)),
            Self::ChatCompletions => Arc::new(OpenAiProvider::new(config)),
        }
    }
}

/// The Responses API refuses a lower limit. Chat Completions takes any.
const MIN_OUTPUT_TOKENS: u32 = 16;

/// Models that OpenAI offers through the Responses API: those of the Python SDK
/// (`_supports_responses_api`), and two families that have no other API.
const RESPONSES_MODELS: &[&str] = &[
    "gpt-4o",
    "gpt-4-turbo",
    "gpt-4.1",
    "gpt-4.5",
    "gpt-5",
    "gpt-6",
    "o1",
    "o3",
    "o4",
    "chat-latest",
    "chatgpt-4o",
    "gpt-daybreak",
    "gpt-rosalind",
];

/// Variants of these for Chat Completions only, such as `gpt-5-search-api` and
/// `gpt-4o-audio-preview`.
const CHAT_VARIANTS: &[&str] = &["-search", "-audio"];

/// Whether OpenAI offers `model` through its Responses API. An unknown name
/// says no and stays with Chat Completions.
fn has_responses_api(model: &str) -> bool {
    let model = model.strip_prefix("openai/").unwrap_or(model);
    let model = model.to_ascii_lowercase();
    // `ft:<base model>:<organization>:...`: the base model decides.
    let base = match model.strip_prefix("ft:") {
        Some(tuned) => tuned.split(':').next().unwrap_or(tuned),
        None => &model,
    };
    (RESPONSES_MODELS.iter()).any(|family| in_family(base, family))
        && !CHAT_VARIANTS.iter().any(|variant| base.contains(variant))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{LlmRequest, Message};

    const NO_ENV: fn(&str) -> Option<String> = |_| None;

    /// An environment with this `OPENAI_BASE_URL`.
    fn env(url: &'static str) -> impl Fn(&str) -> Option<String> {
        move |name| (name == "OPENAI_BASE_URL").then(|| url.to_string())
    }

    fn api(model: &str, base_url: Option<&str>) -> Api {
        let mut config = LlmConfig::new(model);
        config.base_url = base_url.map(str::to_string);
        Api::of_model(&config, NO_ENV)
    }

    /// Which key a provider without one asks for.
    async fn asks_for(model: &str) -> String {
        let config = LlmConfig::new(model).api_key("");
        let messages = [Message::user("Hi")];
        let provider = Api::of_model(&config, NO_ENV).provider(config);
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
            let error = asks_for(model).await;
            assert!(error.contains(key), "{model}: {error}");
        }
        for model in ["gpt-6-luna", "openai/gpt-6-luna", "claude-sonnet-5-6"] {
            let config = LlmConfig::new(model);
            let provider = Api::of_model(&config, NO_ENV).provider(config);
            assert_eq!(provider.model(), model);
        }
    }

    #[test]
    fn models_of_openai_use_the_responses_api() {
        for model in [
            "gpt-6-luna",
            "openai/gpt-6-luna",
            "gpt-6.3-astra",
            "gpt-5",
            "gpt-5.4-mini",
            "gpt-5.5-pro",
            "gpt-5.3-codex",
            "gpt-5-chat-latest",
            "gpt-4o-mini",
            "chat-latest",
            "gpt-4.1",
            "gpt-4-turbo",
            "o1-pro",
            "o3-deep-research",
            "o4-mini",
            "chatgpt-4o-latest",
            "gpt-daybreak-blue-latest",
            "gpt-rosalind-research",
            "ft:gpt-4.1-nano-2025-04-14:openai::BTz2REMH",
            // The organization and the suffix do not matter.
            "openai/ft:gpt-4o-mini-2024-07-18:my-audio-search:x-search:1",
        ] {
            assert_eq!(api(model, None), Api::Responses, "{model}");
        }
    }

    #[test]
    fn models_without_the_responses_api_keep_chat_completions() {
        for model in [
            "gpt-4o-search-preview",
            "gpt-4o-mini-search-preview-2025-03-11",
            "gpt-5-search-api",
            "gpt-4o-audio-preview",
            "openai/gpt-4o-mini-audio-preview",
            "gpt-audio-1.5",
            "gpt-3.5-turbo",
            "ft:gpt-3.5-turbo-0125:acme::1",
            "ft:my-model:gpt-6-luna::1",
            // Not OpenAI's. The provider says so when asked.
            "claude-sonnet-5-6",
            "azure/gpt-6-luna",
            "mistral/gpt-6-luna",
            "",
        ] {
            assert_eq!(api(model, None), Api::ChatCompletions, "{model}");
        }
    }

    #[test]
    fn a_limit_that_the_responses_api_refuses_goes_to_chat_completions() {
        for (limit, expected) in [(5, Api::ChatCompletions), (16, Api::Responses)] {
            let config = LlmConfig::new("gpt-4o-mini").max_tokens(limit);
            assert_eq!(Api::of_model(&config, NO_ENV), expected, "{limit}");
        }
    }

    const AT_OPENAI: [&str; 5] = [
        "https://api.openai.com/v1",
        " https://api.openai.com/v1/ ",
        "https://eu.api.openai.com/v1",
        "https://westus.privatelink.api.openai.com/v1",
        "https://API.OPENAI.COM/v1",
    ];

    const GATEWAYS: [&str; 6] = [
        "http://localhost:11434/v1",
        "https://openrouter.ai/api/v1",
        "https://me.openai.azure.com/openai/v1",
        "https://notapi.openai.com/v1",
        "https://api.openai.com.gateway.test/v1",
        "not a url",
    ];

    #[test]
    fn the_server_decides_wherever_it_is_set() {
        let set = |url: &'static str, expected| {
            let config = LlmConfig::new("gpt-6-luna");
            let explicit = config.clone().base_url(url);
            assert_eq!(Api::of_model(&explicit, NO_ENV), expected, "{url}");
            assert_eq!(Api::of_model(&config, env(url)), expected, "{url}");
            let legacy = |name: &str| (name == "OPENAI_API_BASE").then(|| url.to_string());
            assert_eq!(Api::of_model(&config, legacy), expected, "{url}");
        };
        for url in AT_OPENAI {
            set(url, Api::Responses);
        }
        for url in GATEWAYS {
            set(url, Api::ChatCompletions);
        }
        set(" ", Api::Responses); // blank is not set

        // Code goes before the environment.
        let config = LlmConfig::new("gpt-6-luna");
        let here = config.clone().base_url(AT_OPENAI[0]);
        assert_eq!(Api::of_model(&here, env(GATEWAYS[0])), Api::Responses);
        let away = config.base_url(GATEWAYS[0]);
        assert_eq!(
            Api::of_model(&away, env(AT_OPENAI[0])),
            Api::ChatCompletions
        );
    }

    #[test]
    fn a_base_url_turns_other_vendors_off() {
        for model in ["anthropic/claude-sonnet-5-6", "gemini/gemini-3.5-flash"] {
            for url in AT_OPENAI.iter().chain(&GATEWAYS) {
                assert_eq!(api(model, Some(url)), Api::ChatCompletions, "{model} {url}");
            }
        }
    }

    #[test]
    fn failover_profiles_follow_the_same_rule() {
        let of = |vendor: &str, model: &str, url: &str, env_url: &'static str| {
            let config = LlmConfig::new(model).base_url(url);
            Api::of_vendor(vendor, &config, env(env_url))
        };
        let (luna, gateway) = ("gpt-6-luna", GATEWAYS[0]);
        for (vendor, model, url, env_url, expected) in [
            ("openai", luna, "", "", Some(Api::Responses)),
            ("OpenAI", luna, AT_OPENAI[2], "", Some(Api::Responses)),
            ("openai", luna, "", gateway, Some(Api::ChatCompletions)),
            ("openai", luna, gateway, "", Some(Api::ChatCompletions)),
            ("openai", luna, AT_OPENAI[0], gateway, Some(Api::Responses)),
            (
                "openai",
                "gpt-5-search-api",
                "",
                "",
                Some(Api::ChatCompletions),
            ),
            // The environment's server is OpenAI's: not for the keys of others.
            (
                "anthropic",
                "claude-sonnet-5-6",
                "",
                gateway,
                Some(Api::Anthropic),
            ),
            ("Google", "gemini-3.5-flash", "", gateway, Some(Api::Gemini)),
            ("mistral", "mistral-large", "", gateway, None),
            (
                "mistral",
                "mistral-large",
                gateway,
                "",
                Some(Api::ChatCompletions),
            ),
        ] {
            let found = of(vendor, model, url, env_url);
            assert_eq!(found, expected, "{vendor} {model} {url:?} {env_url:?}");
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
