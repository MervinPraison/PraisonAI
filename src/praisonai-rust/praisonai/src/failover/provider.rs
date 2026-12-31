//! [`FailoverProvider`]: several models or keys behind one [`LlmProvider`].

use std::future::Future;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::StreamExt;

use super::{
    AuthProfile, FailoverConfig, FailoverManager, FailoverStatus, LimitState, PickResult,
    ProviderStatus,
};
use crate::error::{Error, LlmErrorKind, LlmFailure, Result};
use crate::llm::{
    jittered, provider_of, text_of, LlmConfig, LlmEvent, LlmEventStream, LlmProvider, LlmRequest,
    LlmResponse, Message, MAX_RETRY_AFTER,
};
use crate::sync::catch_panic;
use crate::tools::ToolDefinition;

/// Asks the first of several providers that is not in cooldown, and the next
/// one when it fails.
///
/// # When it switches
///
/// It switches when the cause lies with the provider, the key or the
/// connection: rate limit, quota, server error, timeout, lost connection,
/// rejected key, missing permission, unknown model, unusable reply. An error
/// without a typed reason ([`Error::Llm`], [`Error::Http`], [`Error::Io`])
/// counts as one of these.
///
/// It does not switch when the cause lies with the request: invalid request,
/// context length, content filter, refusal. Another provider does not repair
/// those, and asking around until one accepts is not for a library to decide.
/// They are returned at once and start no cooldown.
///
/// # Cooldown
///
/// A provider that failed is avoided for as long as it asked for
/// (`Retry-After`), else for [`FailoverConfig::cooldown_on_rate_limit`] or
/// [`FailoverConfig::cooldown_on_error`]. One in cooldown is asked only after
/// all others have failed. State is shared by all requests made through this
/// value, and is seen with [`status`](Self::status).
///
/// # Retries and total time
///
/// If every provider has failed, those that may recover (rate limit, server
/// error, lost connection, but not timeout) are asked again after a delay, up
/// to [`FailoverConfig::max_retries`] times.
///
/// Retries inside a provider multiply with this: each switch then waits for
/// them. [`from_profiles`](Self::from_profiles) turns them off. For
/// [`new`](Self::new), build the providers with
/// [`LlmConfig::max_retries(0)`](LlmConfig::max_retries). A server that says
/// nothing costs its full [`LlmConfig::timeout`] (10 minutes by default)
/// before the next one is asked, so set a shorter one here.
///
/// # Streams
///
/// It switches only before the first event of a stream. A stream that breaks
/// later ends with the error, since text was handed out already; the next
/// request then avoids that provider.
///
/// # Which model
///
/// [`model`](LlmProvider::model) is always the model of the first provider,
/// also while another one answers. Prompts are sized by it, so a backup with a
/// smaller context window can fail with `ContextLength`. If providers take turns,
/// put the one with the smallest window first.
pub struct FailoverProvider {
    model: String,
    providers: Vec<(String, Arc<dyn LlmProvider>)>,
    manager: Arc<Mutex<FailoverManager>>,
}

/// Whether another provider may succeed where this one failed.
fn is_worth_switching(error: &Error) -> bool {
    use LlmErrorKind::*;
    match error {
        // No wildcard, so that a new kind has to be decided on.
        Error::LlmFailure(failure) => match failure.kind {
            RateLimited | QuotaExceeded | Server | Timeout | Connection | Authentication
            | PermissionDenied | NotFound | InvalidResponse => true,
            InvalidRequest | ContextLength | ContentFilter | Refusal => false,
        },
        Error::WithContext { source, .. } => is_worth_switching(source),
        // From providers that do not type their errors.
        Error::Llm(_) | Error::Http(_) | Error::Io(_) => true,
        _ => false,
    }
}

/// How one provider failed during one request.
struct Attempts {
    name: String,
    count: u32,
    error: Error,
    /// Not to be asked again before this, or at all.
    again_at: Option<Instant>,
}

impl FailoverProvider {
    /// Use `providers` in this order, with the default [`FailoverConfig`].
    ///
    /// Build them with [`LlmConfig::max_retries(0)`](LlmConfig::max_retries),
    /// see [above](Self#retries-and-total-time).
    pub fn new(providers: Vec<Arc<dyn LlmProvider>>) -> Result<Self> {
        Self::with_config(providers, FailoverConfig::default())
    }

    /// Use `providers` in this order, or in turns with
    /// [`rotate_on_success`](FailoverConfig::rotate_on_success). In
    /// [`status`](Self::status) they are named by their model, numbered where
    /// that is not unique.
    pub fn with_config(
        providers: Vec<Arc<dyn LlmProvider>>,
        config: FailoverConfig,
    ) -> Result<Self> {
        // Only equals take turns. They still start in this order.
        let take_turns = config.rotate_on_success;
        let mut manager = FailoverManager::new(config);
        let mut named: Vec<(String, Arc<dyn LlmProvider>)> = Vec::new();
        for (position, provider) in providers.into_iter().enumerate() {
            let model = provider.model().to_string();
            let mut name = model.clone();
            let mut number = 2;
            while named.iter().any(|(taken, _)| *taken == name) {
                name = format!("{model} #{number}");
                number += 1;
            }
            let priority = match take_turns {
                true => 0,
                false => i32::try_from(position).unwrap_or(i32::MAX),
            };
            let profile = AuthProfile::new(name.clone(), "custom", "")
                .model(model)
                .priority(priority);
            manager.add_profile(profile);
            named.push((name, provider));
        }
        Self::build(manager, named)
    }

    /// One provider per profile of `manager`, for several
    /// keys, models or gateways. The manager's configuration, callbacks and
    /// cooldowns stay in use.
    ///
    /// `base` holds all other settings. A profile's key is always used, also
    /// when it is empty (no key); its model and base URL are used when set.
    /// `base.max_retries` is ignored, since the manager's configuration takes
    /// care of retries.
    ///
    /// With a base URL, a profile is for an OpenAI-compatible server. Without
    /// one, `openai`, `anthropic` and `gemini` (or `google`) use their own APIs.
    /// At OpenAI itself its own models use the Responses API, as with
    /// [`provider_for`](crate::llm::provider_for). For Chat Completions, give
    /// [`OpenAiProvider`](crate::llm::OpenAiProvider)s to [`new`](Self::new).
    /// Any other provider needs a base URL, so that its key is not sent to OpenAI.
    /// `OPENAI_BASE_URL` is for `openai` profiles only, for the same reason.
    pub fn from_profiles(manager: FailoverManager, base: LlmConfig) -> Result<Self> {
        let mut named: Vec<(String, Arc<dyn LlmProvider>)> = Vec::new();
        for profile in manager.list_profiles() {
            let mut config = base.clone().api_key(&profile.api_key).max_retries(0);
            if let Some(model) = &profile.model {
                config.model = model.clone();
            }
            if let Some(url) = &profile.base_url {
                config.base_url = Some(url.clone());
            }
            let vendor = profile.provider.as_str();
            let provider = provider_of(vendor, config).ok_or_else(|| {
                Error::config(format!(
                    "failover profile {:?} is for provider {vendor:?}: set the base_url of \
                     its OpenAI-compatible API",
                    profile.name
                ))
            })?;
            named.push((profile.name.clone(), provider));
        }
        Self::build(manager, named)
    }

    fn build(
        manager: FailoverManager,
        providers: Vec<(String, Arc<dyn LlmProvider>)>,
    ) -> Result<Self> {
        manager.config.validate()?;
        // Both lists are in the same order. That is not always the order of
        // priority, which may have been changed through `get_profile_mut`.
        let first = manager
            .list_profiles()
            .iter()
            .zip(&providers)
            .filter(|(profile, _)| profile.status != ProviderStatus::Disabled)
            .min_by_key(|(profile, _)| profile.priority);
        let Some((_, (_, first))) = first else {
            return Err(Error::config(
                "failover needs at least one enabled provider",
            ));
        };
        Ok(Self {
            model: first.model().to_string(),
            providers,
            manager: Arc::new(Mutex::new(manager)),
        })
    }

    /// The state of every provider.
    pub fn status(&self) -> FailoverStatus {
        lock(&self.manager).status()
    }

    /// The next provider to ask that `skip` does not rule out, for a request
    /// that has the given `turn`. Atomically records the RPM slot under the lock.
    fn pick(&self, turn: usize, skip: impl Fn(&str) -> bool) -> ProviderPick {
        let mut manager = lock(&self.manager);
        let name = match manager.pick_profile_except(turn, skip) {
            PickResult::Profile(profile) => profile.name.clone(),
            PickResult::RateLimited(wait) => return ProviderPick::RateLimited(wait),
            PickResult::None => return ProviderPick::None,
        };
        let Some(provider) = self
            .providers
            .iter()
            .find(|(candidate, _)| *candidate == name)
            .cloned()
        else {
            return ProviderPick::None;
        };
        manager.record_request(&name);
        ProviderPick::Ready(provider.0, provider.1)
    }

    /// Run `ask` with one provider after another until one succeeds. Returns
    /// its result, its name, and when it was asked.
    async fn first_success<T, F, Fut>(&self, ask: F) -> Result<(T, String, Instant)>
    where
        F: Fn(Arc<dyn LlmProvider>) -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        // One turn per request, taken before anyone is asked. Requests that
        // overlap would all get the same one if it were counted at the end.
        let (turn, max_retries, first_delay) = {
            let mut manager = lock(&self.manager);
            let turn = manager.take_turn();
            (turn, manager.config.max_retries, manager.get_retry_delay(0))
        };
        let mut delay = first_delay;
        let mut failed: Vec<Attempts> = Vec::new();
        let mut round = 0;
        loop {
            let round_started = Instant::now();
            let mut asked: Vec<String> = Vec::new();
            let mut left: Option<String> = None;
            let mut local_limit_wait: Option<Option<Duration>> = None;
            loop {
                let next = self.pick(turn, |name| {
                    asked.iter().any(|asked| asked == name)
                        || failed.iter().any(|f| {
                            f.name == name && f.again_at.is_none_or(|at| at > round_started)
                        })
                });
                let (name, provider) = match next {
                    ProviderPick::Ready(name, provider) => (name, provider),
                    ProviderPick::RateLimited(wait) => {
                        local_limit_wait = Some(wait);
                        break;
                    }
                    ProviderPick::None => break,
                };
                if let Some(from) = left.take() {
                    self.announce(&from, &name);
                }
                let started = Instant::now();
                let error = match ask(provider).await {
                    Ok(value) => return Ok((value, name, started)),
                    Err(error) => error,
                };
                if !is_worth_switching(&error) {
                    return Err(all_failed(failed, name, error));
                }
                note_failure(&self.manager, &name, &error);
                record(&mut failed, &name, error);
                asked.push(name.clone());
                left = Some(name);
            }

            // Everyone was asked or locally rate-limited. Wait for the first one that may recover.
            let wait = {
                let manager = lock(&self.manager);
                next_retry_wait(
                    &manager,
                    &failed,
                    local_limit_wait,
                    jittered(delay),
                    Instant::now(),
                )
            };
            match wait {
                Some(wait) if round < max_retries && wait <= MAX_RETRY_AFTER.max(delay) => {
                    round += 1;
                    tracing::warn!(
                        "every model unavailable, retry {round} of {max_retries} in {wait:?}"
                    );
                    tokio::time::sleep(wait).await;
                    delay = lock(&self.manager).get_retry_delay(round);
                }
                _ => {
                    if let Some(last) = failed.pop() {
                        return Err(all_failed(failed, describe(&last), last.error));
                    }
                    if let Some(retry_after) = local_limit_wait {
                        let mut failure = LlmFailure::new(
                            LlmErrorKind::RateLimited,
                            "all failover profiles reached their local rate limit",
                        );
                        failure.retry_after = retry_after;
                        return Err(failure.into());
                    }
                    // Only if every profile were disabled, which `build` refuses.
                    return Err(Error::config("no failover provider is enabled"));
                }
            }
        }
    }

    /// Refuse a schema that only some providers take, before one is asked.
    fn check(&self, request: &LlmRequest<'_>) -> Result<()> {
        if self.supports_output_schema(request) {
            return Ok(());
        }
        request.refuse_output(&self.model)
    }

    /// Log the switch and tell the callbacks, which may use this provider and
    /// so must not run under the lock.
    fn announce(&self, from: &str, to: &str) {
        tracing::warn!("model failover: {from} failed, asking {to}");
        let (from, to, callbacks) = {
            let manager = lock(&self.manager);
            if manager.callbacks.is_empty() {
                return;
            }
            let copy = |name: &str| manager.get_profile(name).cloned();
            (copy(from), copy(to), manager.callbacks.clone())
        };
        if let (Some(from), Some(to)) = (from, to) {
            for callback in callbacks {
                if let Err(error) = catch_panic(|| callback(&from, &to)) {
                    tracing::error!(%error, "failover callback failed");
                }
            }
        }
    }
}

enum ProviderPick {
    Ready(String, Arc<dyn LlmProvider>),
    RateLimited(Option<Duration>),
    None,
}

/// Earliest time any recoverable failed profile or locally rate-limited profile
/// can be asked again, respecting both failure backoff/Retry-After and local
/// RPM/TPM windows.
fn next_retry_wait(
    manager: &FailoverManager,
    failed: &[Attempts],
    local_limit_wait: Option<Option<Duration>>,
    base_delay: Duration,
    now: Instant,
) -> Option<Duration> {
    let failure_wait = failed
        .iter()
        .filter_map(|f| {
            let at = f.again_at?;
            let failure_wait = base_delay.max(at.saturating_duration_since(now));
            match manager.local_limit_state_for(&f.name) {
                LimitState::Blocked => None,
                LimitState::Wait(local_wait) => Some(failure_wait.max(local_wait)),
                LimitState::Allowed => Some(failure_wait),
            }
        })
        .min();
    let limit_wait = local_limit_wait.flatten();
    match (failure_wait, limit_wait) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn response_tokens(reply: &LlmResponse) -> u64 {
    match &reply.usage {
        Some(usage) if usage.total_tokens > 0 => u64::from(usage.total_tokens),
        Some(usage) => u64::from(usage.prompt_tokens) + u64::from(usage.completion_tokens),
        None => 0,
    }
}

/// Lock the manager, ignoring poisoning: its state is usable after a panic.
fn lock(manager: &Mutex<FailoverManager>) -> MutexGuard<'_, FailoverManager> {
    manager.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Start the cooldown for a failure.
fn note_failure(manager: &Mutex<FailoverManager>, name: &str, error: &Error) {
    let failure = error.llm_failure();
    let is_limit = failure.is_some_and(|failure| {
        matches!(
            failure.kind,
            LlmErrorKind::RateLimited | LlmErrorKind::QuotaExceeded
        )
    });
    let retry_after = failure.and_then(|failure| failure.retry_after);
    lock(manager).record_failure(name, &error.to_string(), is_limit, retry_after);
}

/// End a cooldown, unless another request failed after this one was sent, and record token usage.
fn note_success(manager: &Mutex<FailoverManager>, name: &str, started: Instant, tokens: u64) {
    let mut manager = lock(manager);
    manager.record_tokens(name, tokens);
    let failed_since = manager
        .get_profile(name)
        .and_then(|profile| profile.last_error_time)
        .is_some_and(|failed_at| failed_at > started);
    if failed_since {
        return;
    }
    if let Some(profile) = manager.get_profile_mut(name) {
        profile.recover();
    }
}

/// Add an attempt, keeping the latest failure at the end.
fn record(failed: &mut Vec<Attempts>, name: &str, error: Error) {
    let before = failed.iter().position(|f| f.name == name);
    let count = before.map_or(0, |at| failed.remove(at).count);
    let failure = error.llm_failure();
    // A timeout is not repeated: it may have cost minutes already.
    let may_recover = failure.is_some_and(|failure| {
        failure.is_retryable() && failure.kind != LlmErrorKind::Timeout
    });
    let asked_to_wait = failure
        .and_then(|failure| failure.retry_after)
        .unwrap_or(Duration::ZERO);
    failed.push(Attempts {
        name: name.to_string(),
        count: count + 1,
        again_at: may_recover.then(|| super::after(asked_to_wait)),
        error,
    });
}

fn describe(attempts: &Attempts) -> String {
    match attempts.count {
        1 => attempts.name.clone(),
        count => format!("{} ({count} attempts)", attempts.name),
    }
}

/// An error that names every attempt. The last one is its source, so
/// [`Error::llm_failure`] and [`Error::is_retryable`] look at that.
fn all_failed(before: Vec<Attempts>, last: String, error: Error) -> Error {
    if before.is_empty() {
        return error.with_context(last);
    }
    let mut text = String::from("every model that was asked failed: ");
    for attempts in &before {
        text.push_str(&format!("{}: {}; ", describe(attempts), attempts.error));
    }
    error.with_context(text + &last)
}

#[async_trait]
impl LlmProvider for FailoverProvider {
    async fn chat(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<LlmResponse> {
        self.respond(LlmRequest::new(messages, tools)).await
    }

    /// The text of [`chat_events`](LlmProvider::chat_events), piece by piece.
    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
        Ok(text_of(self.chat_events(messages, tools).await?))
    }

    /// Returns once the first event has arrived.
    async fn chat_events(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<LlmEventStream> {
        self.respond_events(LlmRequest::new(messages, tools)).await
    }

    async fn respond(&self, request: LlmRequest<'_>) -> Result<LlmResponse> {
        self.check(&request)?;
        let (reply, name, started) = self
            .first_success(|provider| async move { provider.respond(request).await })
            .await?;
        note_success(&self.manager, &name, started, response_tokens(&reply));
        Ok(reply)
    }

    /// Returns once the first event has arrived.
    async fn respond_events(&self, request: LlmRequest<'_>) -> Result<LlmEventStream> {
        self.check(&request)?;
        let ((first, rest), name, started) = self
            .first_success(|provider| async move {
                let mut events = provider.respond_events(request).await?;
                match events.next().await {
                    Some(first) => Ok((first?, events)),
                    None => Err(LlmFailure::new(
                        LlmErrorKind::Connection,
                        "the reply stream ended before its first event",
                    )
                    .into()),
                }
            })
            .await?;
        if let LlmEvent::Completed(ref reply) = first {
            note_success(&self.manager, &name, started, response_tokens(reply));
        }
        let manager = self.manager.clone();
        let rest = rest.inspect(move |event| match event {
            Ok(LlmEvent::Completed(reply)) => {
                note_success(&manager, &name, started, response_tokens(reply))
            }
            Err(error) if is_worth_switching(error) => note_failure(&manager, &name, error),
            Err(_) | Ok(_) => {}
        });
        let events = futures::stream::once(futures::future::ready(Ok(first))).chain(rest);
        Ok(Box::pin(events))
    }

    /// Whether all providers do that are not disabled: any of them may have to
    /// answer.
    fn supports_output_schema(&self, request: &LlmRequest<'_>) -> bool {
        let is_disabled = |name: &str| {
            let manager = lock(&self.manager);
            let profile = manager.get_profile(name);
            profile.is_some_and(|profile| profile.status == ProviderStatus::Disabled)
        };
        let mut providers = self.providers.iter();
        providers.all(|(name, provider)| {
            is_disabled(name) || provider.supports_output_schema(request)
        })
    }

    /// The model of the first provider, whichever one answers.
    fn model(&self) -> &str {
        &self.model
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::test_server::{Reply, TestServer};
    use crate::llm::{MockLlmProvider, OpenAiProvider, OutputSchema};
    use serde_json::json;
    use std::sync::atomic::{AtomicU32, Ordering};
    use LlmErrorKind::*;

    fn failure(kind: LlmErrorKind) -> Error {
        LlmFailure::new(kind, format!("{kind:?} happened")).into()
    }

    fn wait_for(kind: LlmErrorKind, wait: Duration) -> Error {
        let mut failure = LlmFailure::new(kind, "wait");
        failure.retry_after = Some(wait);
        failure.into()
    }

    /// One pass and no waiting, unless a test is about that.
    fn one_pass() -> FailoverConfig {
        FailoverConfig::new().max_retries(0)
    }

    type Mocks = Vec<Arc<MockLlmProvider>>;

    /// Providers that answer with "0", "1", ... once their errors are used up.
    fn pool(size: usize, config: FailoverConfig) -> (FailoverProvider, Mocks) {
        let mocks: Mocks = (0..size).map(|_| Arc::default()).collect();
        for (i, mock) in mocks.iter().enumerate() {
            for _ in 0..200 {
                mock.add_response(i.to_string());
            }
        }
        let providers = mocks.iter().map(|m| m.clone() as Arc<dyn LlmProvider>);
        let pool = FailoverProvider::with_config(providers.collect(), config).unwrap();
        (pool, mocks)
    }

    fn calls(mocks: &Mocks) -> Vec<usize> {
        mocks.iter().map(|m| m.requests().len()).collect()
    }

    async fn ask(pool: &FailoverProvider) -> Result<String> {
        let reply = pool.chat(&[Message::user("Hi")], None).await?;
        Ok(reply.content)
    }

    #[tokio::test]
    async fn it_switches_for_provider_faults_only() {
        for kind in [
            RateLimited,
            QuotaExceeded,
            Server,
            Timeout,
            Connection,
            Authentication,
            PermissionDenied,
            NotFound,
            InvalidResponse,
        ] {
            let (pool, mocks) = pool(2, one_pass());
            mocks[0].add_error(failure(kind).with_context("outer"));
            assert_eq!(ask(&pool).await.unwrap(), "1", "{kind:?}");
            // In cooldown, so the next request does not try it first.
            assert_eq!(ask(&pool).await.unwrap(), "1", "{kind:?}");
            assert_eq!(calls(&mocks), [1, 2], "{kind:?}");
        }
        for kind in [InvalidRequest, ContextLength, ContentFilter, Refusal] {
            let (pool, mocks) = pool(2, one_pass());
            mocks[0].add_error(failure(kind));
            let error = ask(&pool).await.unwrap_err();
            assert_eq!(error.llm_failure().unwrap().kind, kind);
            assert_eq!(calls(&mocks), [1, 0], "{kind:?}");
            assert_eq!(pool.status().available_profiles, 2, "{kind:?}");
        }
        // From a provider without typed errors, and from a wrong setup.
        let (pool, mocks) = pool(2, one_pass());
        mocks[0].add_error(Error::llm("down"));
        assert_eq!(ask(&pool).await.unwrap(), "1");
        mocks[1].add_error(Error::config("wrong"));
        assert!(ask(&pool).await.is_err());
        assert_eq!(calls(&mocks), [1, 2]);
    }

    #[tokio::test]
    async fn the_cooldown_is_what_the_provider_asked_for() {
        let (pool, mocks) = pool(2, one_pass());
        mocks[0].add_error(wait_for(RateLimited, Duration::from_millis(50)));
        assert_eq!(ask(&pool).await.unwrap(), "1");
        assert_eq!(ask(&pool).await.unwrap(), "1");
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(ask(&pool).await.unwrap(), "0", "back after its wait");

        // Longer than configured, and a date in the past.
        for (asked, expected) in [(3600, 3600), (0, 60)] {
            mocks[0].add_error(wait_for(RateLimited, Duration::from_secs(asked)));
            let before = Instant::now();
            ask(&pool).await.unwrap();
            let mut manager = lock(&pool.manager);
            let profile = manager.get_profile_mut("mock-model").unwrap();
            assert_eq!(profile.status, ProviderStatus::RateLimited);
            let cooldown = profile.cooldown_until.unwrap() - before;
            assert_eq!(cooldown.as_secs(), expected);
            profile.reset();
        }
    }

    #[tokio::test]
    async fn when_all_fail_the_error_names_each_and_keeps_the_last() {
        let (pool, mocks) = pool(3, one_pass());
        mocks[0].add_error(failure(Authentication));
        mocks[1].add_error(failure(Timeout));
        mocks[2].add_error(failure(Server));
        let error = ask(&pool).await.unwrap_err();
        assert_eq!(error.llm_failure().unwrap().kind, Server);
        assert!(error.is_retryable());
        let text = error.to_string();
        for part in [
            "mock-model: LLM error: Authentication",
            "mock-model #2: LLM error: Timeout",
            "mock-model #3: LLM error: Server",
        ] {
            assert_eq!(text.matches(part).count(), 1, "{part}: {text}");
        }
        assert_eq!(calls(&mocks), [1, 1, 1]);

        // All are in cooldown now. They are asked all the same.
        assert!(ask(&pool).await.is_ok());

        // An error of the request ends the search, and what came before stays.
        let (pool, mocks) = self::pool(3, one_pass());
        mocks[0].add_error(failure(Server));
        mocks[1].add_error(failure(ContextLength));
        let error = ask(&pool).await.unwrap_err();
        assert_eq!(error.llm_failure().unwrap().kind, ContextLength);
        assert!(error.to_string().contains("Server happened"), "{error}");
        assert_eq!(calls(&mocks), [1, 1, 0]);
    }

    #[tokio::test]
    async fn another_pass_asks_only_those_that_may_recover() {
        let config = FailoverConfig::new().max_retries(2).retry_delay(0.001);
        let (pool, mocks) = pool(4, config);
        mocks[0].add_error(failure(Authentication));
        mocks[1].add_error(failure(Timeout));
        for _ in 0..3 {
            mocks[2].add_error(failure(Server));
        }
        mocks[3].add_error(wait_for(RateLimited, Duration::from_secs(3600)));
        let error = ask(&pool).await.unwrap_err();
        assert_eq!(calls(&mocks), [1, 1, 3, 1]);
        assert!(error
            .to_string()
            .contains("mock-model #3 (3 attempts): LLM error: Server"));

        // Nobody may recover soon: no waiting.
        let (pool, mocks) = self::pool(1, FailoverConfig::new());
        mocks[0].add_error(wait_for(RateLimited, Duration::from_secs(3600)));
        assert!(ask(&pool).await.is_err());
        assert_eq!(calls(&mocks), [1]);
    }

    #[tokio::test]
    async fn callbacks_hear_of_a_switch_and_may_use_the_provider() {
        let (pool, mocks) = pool(2, one_pass());
        let pool = Arc::new(pool);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (log, weak) = (seen.clone(), Arc::downgrade(&pool));
        lock(&pool.manager).on_failover(Box::new(move |from, to| {
            let available = weak.upgrade().unwrap().status().available_profiles;
            log.lock()
                .unwrap()
                .push((from.name.clone(), to.name.clone(), available));
        }));
        mocks[0].add_error(failure(Server));
        ask(&pool).await.unwrap();
        ask(&pool).await.unwrap();
        let expected = ("mock-model".to_string(), "mock-model #2".to_string(), 1);
        assert_eq!(*seen.lock().unwrap(), [expected]);
    }

    #[tokio::test]
    async fn a_late_success_does_not_end_a_newer_cooldown() {
        let (pool, _) = pool(2, one_pass());
        let sent = Instant::now();
        note_failure(&pool.manager, "mock-model", &failure(RateLimited));
        note_success(&pool.manager, "mock-model", sent, 0);
        assert_eq!(pool.status().available_profiles, 1);
        note_success(&pool.manager, "mock-model", Instant::now(), 0);
        assert_eq!(pool.status().available_profiles, 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_requests_share_the_cooldown() {
        let (pool, mocks) = pool(2, one_pass());
        let pool = Arc::new(pool);
        for _ in 0..20 {
            mocks[0].add_error(failure(Server));
        }
        let tasks: Vec<_> = (0..20)
            .map(|_| {
                let pool = pool.clone();
                tokio::spawn(async move { ask(&pool).await })
            })
            .collect();
        for task in tasks {
            assert_eq!(task.await.unwrap().unwrap(), "1");
        }
        assert_eq!(ask(&pool).await.unwrap(), "1");
        assert_eq!(calls(&mocks)[1], 21);
        assert_eq!(pool.status().available_profiles, 1);
    }

    /// Streams the given events.
    struct Script(Mutex<Vec<Vec<Result<LlmEvent>>>>, AtomicU32);

    impl Script {
        fn new(streams: Vec<Vec<Result<LlmEvent>>>) -> Arc<Self> {
            Arc::new(Self(Mutex::new(streams), AtomicU32::new(0)))
        }
    }

    #[async_trait]
    impl LlmProvider for Script {
        async fn chat(&self, _: &[Message], _: Option<&[ToolDefinition]>) -> Result<LlmResponse> {
            Err(Error::unsupported("streams only"))
        }
        async fn chat_stream(
            &self,
            _: &[Message],
            _: Option<&[ToolDefinition]>,
        ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
            Err(Error::unsupported("events only"))
        }
        async fn chat_events(
            &self,
            _: &[Message],
            _: Option<&[ToolDefinition]>,
        ) -> Result<LlmEventStream> {
            self.1.fetch_add(1, Ordering::SeqCst);
            let events = self.0.lock().unwrap().remove(0);
            Ok(Box::pin(futures::stream::iter(events)))
        }
        fn model(&self) -> &str {
            "script"
        }
    }

    fn delta(text: &str) -> Result<LlmEvent> {
        Ok(LlmEvent::TextDelta(text.to_string()))
    }

    async fn texts(pool: &FailoverProvider) -> Vec<Result<String>> {
        let stream = pool.chat_stream(&[Message::user("Hi")], None).await;
        stream.unwrap().collect().await
    }

    #[tokio::test]
    async fn a_stream_switches_before_its_first_event_but_never_after() {
        // Fails at once, then is empty, then breaks after some text.
        let first = Script::new(vec![
            vec![Err(failure(Server))],
            vec![],
            vec![delta("par"), Err(failure(Connection))],
        ]);
        let backup = Arc::new(MockLlmProvider::with_response("ok"));
        backup.add_response("ok");
        backup.add_response("next");
        let config = one_pass().cooldown_on_error(0.0);
        let pool = |config| {
            let providers: Vec<Arc<dyn LlmProvider>> = vec![first.clone(), backup.clone()];
            FailoverProvider::with_config(providers, config).unwrap()
        };
        let no_cooldown = pool(config);
        for _ in 0..2 {
            let texts: Result<Vec<_>> = texts(&no_cooldown).await.into_iter().collect();
            assert_eq!(texts.unwrap(), ["ok"]);
        }

        let pool = pool(one_pass());
        let broken = texts(&pool).await;
        assert_eq!(broken.len(), 2);
        assert_eq!(broken[0].as_ref().unwrap(), "par");
        let error = broken[1].as_ref().unwrap_err();
        assert_eq!(error.llm_failure().unwrap().kind, Connection);
        assert_eq!(
            backup.requests().len(),
            2,
            "not asked for the broken stream"
        );

        // The break started a cooldown.
        assert_eq!(texts(&pool).await[0].as_ref().unwrap(), "next");
        assert_eq!(first.1.load(Ordering::SeqCst), 3);
    }

    fn answer(text: &str) -> Reply {
        Reply::json(json!({"choices": [{"message": {"content": text}}]}))
    }

    #[tokio::test]
    async fn profiles_bring_their_key_model_and_url() {
        let limited = Reply::new("429 Too Many Requests", "", "");
        let server = TestServer::start([limited, answer("ok")]).await;
        let mut manager = FailoverManager::new(one_pass());
        manager.add_profile(
            AuthProfile::new("spare", "anthropic", "sk-second")
                .base_url(&server.base_url)
                .model("other")
                .priority(1),
        );
        manager.add_profile(AuthProfile::new("main", "openai", "sk-first"));
        let base = LlmConfig::new("usual")
            .base_url(&server.base_url)
            .max_retries(5);
        let pool = FailoverProvider::from_profiles(manager, base).unwrap();
        assert_eq!(pool.model(), "usual");
        assert_eq!(ask(&pool).await.unwrap(), "ok");
        assert_eq!(pool.model(), "usual");

        let requests = server.requests();
        let sent: Vec<_> = requests
            .iter()
            .map(|r| (r.head.contains("bearer sk-first"), r.body["model"].clone()))
            .collect();
        // One attempt with the first key: no retries inside.
        assert_eq!(sent, [(true, json!("usual")), (false, json!("other"))]);
        assert!(requests[1].head.contains("bearer sk-second"));
    }

    #[tokio::test]
    async fn providers_take_turns_when_asked_to() {
        for (rotate, expected) in [(true, ["a", "b", "a"]), (false, ["a", "a", "a"])] {
            let providers = ["a", "b"].map(|name| {
                let provider = MockLlmProvider::new();
                (0..3).for_each(|_| provider.add_response(name));
                Arc::new(provider) as Arc<dyn LlmProvider>
            });
            let config = one_pass().rotate_on_success(rotate);
            let pool = FailoverProvider::with_config(providers.into(), config).unwrap();
            let mut answers = Vec::new();
            for _ in 0..3 {
                let reply = pool.chat(&[Message::user("Hi")], None).await.unwrap();
                answers.push(reply.content);
            }
            assert_eq!(answers, expected);
        }
    }

    #[test]
    fn unusable_setups_are_refused() {
        assert!(FailoverProvider::new(vec![]).is_err());
        let one = || vec![Arc::new(MockLlmProvider::new()) as Arc<dyn LlmProvider>];
        assert!(FailoverProvider::with_config(one(), one_pass().retry_delay(-1.0)).is_err());

        let build = |profile| {
            let mut manager = FailoverManager::default();
            manager.add_profile(profile);
            FailoverProvider::from_profiles(manager, LlmConfig::new("m")).map(|_| ())
        };
        // Its key would be sent to OpenAI.
        let error = build(AuthProfile::new("a", "mistral", "k")).unwrap_err();
        assert!(error.to_string().contains("base_url"), "{error}");
        let mut off = AuthProfile::new("a", "openai", "k");
        off.status = ProviderStatus::Disabled;
        assert!(build(off).is_err());
        assert!(build(AuthProfile::new("a", "OpenAI", "k")).is_ok());
    }

    /// Answers after a pause, so that requests overlap.
    struct Slow {
        asked: AtomicU32,
        refuses: bool,
    }

    #[async_trait]
    impl LlmProvider for Slow {
        async fn chat(&self, _: &[Message], _: Option<&[ToolDefinition]>) -> Result<LlmResponse> {
            self.asked.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(20)).await;
            if self.refuses {
                return Err(failure(ContentFilter));
            }
            Ok(LlmResponse {
                content: "ok".into(),
                finish_reason: Some("stop".into()),
                ..Default::default()
            })
        }
        async fn chat_stream(
            &self,
            _: &[Message],
            _: Option<&[ToolDefinition]>,
        ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
            Err(Error::unsupported("events only"))
        }
        fn model(&self) -> &str {
            "slow"
        }
    }

    #[tokio::test]
    async fn overlapping_requests_get_different_turns() {
        for refuses in [false, true] {
            for streams in [false, true] {
                let slow: Vec<_> = (0..2)
                    .map(|_| {
                        let asked = AtomicU32::new(0);
                        Arc::new(Slow { asked, refuses })
                    })
                    .collect();
                let providers = slow.iter().map(|p| p.clone() as Arc<dyn LlmProvider>);
                let config = one_pass().rotate_on_success(true);
                let pool = FailoverProvider::with_config(providers.collect(), config).unwrap();
                let ask = || async {
                    if streams {
                        // Read to the end, as an agent does.
                        if let Ok(events) = pool.chat_events(&[Message::user("Hi")], None).await {
                            events.collect::<Vec<_>>().await;
                        }
                    } else {
                        let _ = self::ask(&pool).await;
                    }
                };
                for _ in 0..3 {
                    tokio::join!(ask(), ask());
                }
                let asked: Vec<_> =
                    slow.iter().map(|p| p.asked.load(Ordering::SeqCst)).collect();
                assert_eq!(asked, [3, 3], "refuses: {refuses}, streams: {streams}");
            }
        }
    }

    #[tokio::test]
    async fn a_switch_takes_no_turn_of_its_own() {
        let config = one_pass().rotate_on_success(true).cooldown_on_error(0.0);
        let (pool, mocks) = pool(3, config);
        mocks[0].add_error(failure(Server));
        let mut answers = Vec::new();
        for _ in 0..4 {
            answers.push(ask(&pool).await.unwrap());
        }
        // The first request has turn 0, whose provider fails. The next has turn 1.
        assert_eq!(answers, ["1", "1", "2", "0"]);
    }

    #[tokio::test]
    async fn a_refusal_ends_the_turn() {
        let (pool, mocks) = pool(2, one_pass().rotate_on_success(true));
        mocks[0].add_error(failure(ContentFilter));
        assert!(ask(&pool).await.is_err());
        ask(&pool).await.unwrap();
        assert_eq!(calls(&mocks), [1, 1]);
    }

    #[test]
    fn the_model_is_that_of_the_best_priority() {
        let mut manager = FailoverManager::default();
        for (name, priority) in [("small", 1), ("big", 2)] {
            let profile = AuthProfile::new(name, "openai", "k").model(name);
            manager.add_profile(profile.priority(priority));
        }
        manager.get_profile_mut("big").unwrap().priority = 0;
        let pool = FailoverProvider::from_profiles(manager, LlmConfig::new("m")).unwrap();
        assert_eq!(pool.model(), "big");
    }

    /// Told by the key that each asks for, so nothing is sent.
    #[tokio::test]
    async fn profiles_of_other_vendors_use_their_own_api() {
        for (vendor, key) in [
            ("Anthropic", "ANTHROPIC_API_KEY"),
            ("gemini", "GEMINI_API_KEY"),
        ] {
            let mut manager = FailoverManager::default();
            manager.add_profile(AuthProfile::new("a", vendor, ""));
            let base = LlmConfig::new("some-model");
            let pool = FailoverProvider::from_profiles(manager, base).unwrap();
            let error = ask(&pool).await.unwrap_err();
            assert!(error.to_string().contains(key), "{error}");
        }
    }

    #[tokio::test]
    async fn an_agent_can_use_it() {
        let (pool, mocks) = pool(2, one_pass());
        mocks[0].add_error(failure(RateLimited));
        let agent = crate::Agent::new()
            .llm_provider(Arc::new(pool))
            .build()
            .unwrap();
        assert_eq!(agent.chat("Hi").await.unwrap(), "1");
    }

    #[tokio::test]
    async fn a_panicking_callback_does_not_stop_the_switch() {
        let (pool, mocks) = pool(2, one_pass());
        lock(&pool.manager).on_failover(Box::new(|_, _| panic!("callback bug")));
        mocks[0].add_error(failure(Server));
        assert_eq!(ask(&pool).await.unwrap(), "1");
    }

    #[tokio::test]
    async fn a_schema_goes_to_every_provider_or_to_none() {
        let limited = || Reply::new("429 Too Many Requests", "", "");
        let server = TestServer::start([limited(), answer("{}"), limited(), answer("{}")]).await;
        let openai = |model: &str| {
            let config = LlmConfig::new(model).api_key("k").max_retries(0);
            Arc::new(OpenAiProvider::new(config.base_url(&server.base_url))) as Arc<dyn LlmProvider>
        };
        let config = || one_pass().cooldown_on_rate_limit(0.0);
        let schema = OutputSchema::new("any", json!({"type": "object"}));
        let messages = [Message::user("Hi")];
        let request = LlmRequest::new(&messages, None).with_output(&schema);

        let pool = FailoverProvider::with_config(vec![openai("a"), openai("b")], config()).unwrap();
        assert!(pool.supports_output_schema(&request));
        assert_eq!(pool.respond(request).await.unwrap().content, "{}");
        let events: Vec<_> = pool.respond_events(request).await.unwrap().collect().await;
        assert!(matches!(events.last(), Some(Ok(LlmEvent::Completed(_)))));
        let sent: Vec<_> = (server.requests().iter())
            .map(|r| {
                (
                    r.body["model"].clone(),
                    r.body.get("response_format").is_some(),
                )
            })
            .collect();
        let both = [(json!("a"), true), (json!("b"), true)];
        assert_eq!(sent, [both.clone(), both].concat());

        let mock = Arc::new(MockLlmProvider::new());
        let mixed = FailoverProvider::new(vec![openai("a"), mock.clone()]).unwrap();
        assert!(!mixed.supports_output_schema(&request));
        assert!(matches!(
            mixed.respond(request).await,
            Err(Error::Unsupported(_))
        ));
        assert!(mixed.respond_events(request).await.is_err());
        assert_eq!((server.requests().len(), mock.requests().len()), (4, 0));

        // A disabled provider never answers, so it does not matter.
        let mut manager = FailoverManager::new(config());
        let mut unused = AuthProfile::new("claude", "anthropic", "k").model("claude-opus-5-6");
        unused.status = ProviderStatus::Disabled;
        manager.add_profile(unused);
        let used = AuthProfile::new("gpt", "openai", "k");
        manager.add_profile(used.base_url(&server.base_url));
        let pool = FailoverProvider::from_profiles(manager, LlmConfig::new("m")).unwrap();
        let schema = json!({"type": "object", "properties": {"n": {"minimum": 1}}});
        let schema = OutputSchema::new("any", schema);
        assert!(pool.supports_output_schema(&request.with_output(&schema)));
    }

    struct UsageMock {
        tag: String,
        usage: Option<crate::llm::Usage>,
        asked: AtomicU32,
    }

    impl UsageMock {
        fn new(tag: &str, usage: Option<crate::llm::Usage>) -> Arc<Self> {
            Arc::new(Self {
                tag: tag.to_string(),
                usage,
                asked: AtomicU32::new(0),
            })
        }

        fn calls(&self) -> u32 {
            self.asked.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl LlmProvider for UsageMock {
        async fn chat(&self, _: &[Message], _: Option<&[ToolDefinition]>) -> Result<LlmResponse> {
            self.asked.fetch_add(1, Ordering::SeqCst);
            Ok(LlmResponse {
                content: self.tag.clone(),
                usage: self.usage.clone(),
                finish_reason: Some("stop".into()),
                ..Default::default()
            })
        }

        async fn chat_stream(
            &self,
            _: &[Message],
            _: Option<&[ToolDefinition]>,
        ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
            Err(Error::unsupported("events only"))
        }

        async fn chat_events(
            &self,
            _: &[Message],
            _: Option<&[ToolDefinition]>,
        ) -> Result<LlmEventStream> {
            self.asked.fetch_add(1, Ordering::SeqCst);
            let reply = LlmResponse {
                content: self.tag.clone(),
                usage: self.usage.clone(),
                finish_reason: Some("stop".into()),
                ..Default::default()
            };
            Ok(Box::pin(futures::stream::iter(vec![
                Ok(LlmEvent::TextDelta(self.tag.clone())),
                Ok(LlmEvent::Completed(reply)),
            ])))
        }

        fn model(&self) -> &str {
            &self.tag
        }
    }

    #[tokio::test]
    async fn provider_enforces_rpm_and_tpm_with_fake_clock_and_streams() {
        let now = Arc::new(Mutex::new(Instant::now()));
        let clock_now = now.clone();
        let clock: super::super::Clock = Arc::new(move || *clock_now.lock().unwrap());

        let mut manager = FailoverManager::new(one_pass()).with_clock(clock);
        manager.add_profile(
            AuthProfile::new("primary", "custom", "")
                .priority(0)
                .rate_limit_rpm(2)
                .rate_limit_tpm(100),
        );
        manager.add_profile(
            AuthProfile::new("backup", "custom", "")
                .priority(1)
                .rate_limit_rpm(1),
        );

        let primary = UsageMock::new(
            "primary",
            Some(crate::llm::Usage {
                prompt_tokens: 30,
                completion_tokens: 30,
                total_tokens: 0, // tests fallback sum prompt + completion = 60
            }),
        );
        let backup = UsageMock::new("backup", None);
        let pool = FailoverProvider::build(
            manager,
            vec![
                ("primary".into(), primary.clone() as Arc<dyn LlmProvider>),
                ("backup".into(), backup.clone() as Arc<dyn LlmProvider>),
            ],
        )
        .unwrap();

        // 1st request (chat) -> primary (1 RPM, 60 TPM)
        assert_eq!(ask(&pool).await.unwrap(), "primary");
        // 2nd request (stream) -> primary (2 RPM, 120 TPM after Completed)
        let events: Vec<_> = pool
            .chat_events(&[Message::user("Hi")], None)
            .await
            .unwrap()
            .collect()
            .await;
        assert!(matches!(events.last(), Some(Ok(LlmEvent::Completed(_)))));
        // 3rd request -> primary capped (both RPM and TPM), switches to backup (1 RPM)
        assert_eq!(ask(&pool).await.unwrap(), "backup");
        assert_eq!((primary.calls(), backup.calls()), (2, 1));

        // 4th request -> all profiles locally capped: returns RateLimited with retry_after, sends nothing.
        let err = ask(&pool).await.unwrap_err();
        let failure = err.llm_failure().expect("typed rate-limit error");
        assert_eq!(failure.kind, RateLimited);
        assert!(failure.retry_after.is_some());
        assert_eq!((primary.calls(), backup.calls()), (2, 1));

        // Advance fake clock past 60s window: primary is eligible again.
        *now.lock().unwrap() += Duration::from_secs(60);
        assert_eq!(ask(&pool).await.unwrap(), "primary");
        assert_eq!((primary.calls(), backup.calls()), (3, 1));
    }

    #[tokio::test]
    async fn zero_rate_limit_returns_rate_limited_without_waiting() {
        let mut manager = FailoverManager::new(FailoverConfig::new().max_retries(3));
        manager.add_profile(AuthProfile::new("capped", "custom", "").rate_limit_rpm(0));
        let mock = UsageMock::new("capped", None);
        let pool = FailoverProvider::build(
            manager,
            vec![("capped".into(), mock.clone() as Arc<dyn LlmProvider>)],
        )
        .unwrap();

        let err = ask(&pool).await.unwrap_err();
        let failure = err.llm_failure().expect("typed rate-limit error");
        assert_eq!(failure.kind, RateLimited);
        assert_eq!(failure.retry_after, None);
        assert_eq!(mock.calls(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_requests_never_exceed_rpm_cap() {
        let mut manager = FailoverManager::new(one_pass());
        manager.add_profile(
            AuthProfile::new("primary", "custom", "")
                .priority(0)
                .rate_limit_rpm(2),
        );
        manager.add_profile(AuthProfile::new("backup", "custom", "").priority(1));
        let primary = UsageMock::new("primary", None);
        let backup = UsageMock::new("backup", None);
        let pool = Arc::new(
            FailoverProvider::build(
                manager,
                vec![
                    ("primary".into(), primary.clone() as Arc<dyn LlmProvider>),
                    ("backup".into(), backup.clone() as Arc<dyn LlmProvider>),
                ],
            )
            .unwrap(),
        );
        let tasks: Vec<_> = (0..6)
            .map(|_| {
                let pool = pool.clone();
                tokio::spawn(async move { ask(&pool).await.unwrap() })
            })
            .collect();
        for t in tasks {
            t.await.unwrap();
        }
        assert_eq!(primary.calls(), 2);
        assert_eq!(backup.calls(), 4);
    }

    #[test]
    fn next_retry_wait_accounts_for_local_limits_of_failed_profiles() {
        let now = Arc::new(Mutex::new(Instant::now()));
        let clock_now = now.clone();
        let clock: super::super::Clock = Arc::new(move || *clock_now.lock().unwrap());

        let mut manager = FailoverManager::default().with_clock(clock);
        manager.add_profile(AuthProfile::new("rpm1", "custom", "").rate_limit_rpm(1));
        manager.add_profile(AuthProfile::new("blocked", "custom", "").rate_limit_rpm(0));

        manager.record_request("rpm1");
        let t0 = *now.lock().unwrap();
        let failed_rpm1 = vec![Attempts {
            name: "rpm1".into(),
            count: 1,
            error: failure(Server),
            again_at: Some(t0),
        }];

        // RPM-capped failed profile waits for the 60s window instead of burning retries at 10ms.
        assert_eq!(
            next_retry_wait(&manager, &failed_rpm1, None, Duration::from_millis(10), t0),
            Some(Duration::from_secs(60))
        );

        // If another non-failed profile recovers sooner (e.g. 15s), take the min.
        assert_eq!(
            next_retry_wait(
                &manager,
                &failed_rpm1,
                Some(Some(Duration::from_secs(15))),
                Duration::from_millis(10),
                t0,
            ),
            Some(Duration::from_secs(15))
        );

        // Blocked failed profile is skipped (no retry wait).
        let failed_blocked = vec![Attempts {
            name: "blocked".into(),
            count: 1,
            error: failure(Server),
            again_at: Some(t0),
        }];
        assert_eq!(
            next_retry_wait(&manager, &failed_blocked, None, Duration::from_millis(10), t0),
            None
        );

        // Once the window expires, effective wait falls back to failure_wait.
        *now.lock().unwrap() += Duration::from_secs(60);
        assert_eq!(
            next_retry_wait(&manager, &failed_rpm1, None, Duration::from_millis(10), t0),
            Some(Duration::from_millis(10))
        );
    }

    #[tokio::test]
    async fn rpm_capped_profile_waits_for_window_instead_of_burning_retry() {
        // Real clock shifted forward by an offset so the RPM window expires in ~80ms
        // instead of sleeping 60 real seconds.
        struct FailOnceThenAdvance {
            offset: Arc<Mutex<Duration>>,
            calls: AtomicU32,
        }

        #[async_trait]
        impl LlmProvider for FailOnceThenAdvance {
            async fn chat(
                &self,
                _: &[Message],
                _: Option<&[ToolDefinition]>,
            ) -> Result<LlmResponse> {
                if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    *self.offset.lock().unwrap() = Duration::from_millis(59_920);
                    return Err(failure(Server));
                }
                Ok(LlmResponse {
                    content: "recovered".into(),
                    finish_reason: Some("stop".into()),
                    ..Default::default()
                })
            }

            async fn chat_stream(
                &self,
                _: &[Message],
                _: Option<&[ToolDefinition]>,
            ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
                Err(Error::unsupported("chat only"))
            }

            fn model(&self) -> &str {
                "fail-once"
            }
        }

        let offset = Arc::new(Mutex::new(Duration::ZERO));
        let clock_offset = offset.clone();
        let clock: super::super::Clock =
            Arc::new(move || Instant::now() + *clock_offset.lock().unwrap());

        let config = FailoverConfig::new().max_retries(1).retry_delay(0.001);
        let mut manager = FailoverManager::new(config).with_clock(clock);
        manager.add_profile(AuthProfile::new("primary", "custom", "").rate_limit_rpm(1));

        let mock = Arc::new(FailOnceThenAdvance {
            offset,
            calls: AtomicU32::new(0),
        });
        let pool = FailoverProvider::build(
            manager,
            vec![("primary".into(), mock.clone() as Arc<dyn LlmProvider>)],
        )
        .unwrap();

        let started = Instant::now();
        assert_eq!(ask(&pool).await.unwrap(), "recovered");
        assert_eq!(mock.calls.load(Ordering::SeqCst), 2);
        assert!(started.elapsed() >= Duration::from_millis(50));
    }

    #[tokio::test]
    async fn prefetched_completed_event_records_tpm_even_when_dropped_unpolled() {
        let reply = |total: u32| {
            LlmResponse {
                content: "done".into(),
                usage: Some(crate::llm::Usage {
                    prompt_tokens: total,
                    completion_tokens: 0,
                    total_tokens: total,
                }),
                finish_reason: Some("stop".into()),
                ..Default::default()
            }
        };

        // 1. Dropping a 1-event Completed stream unpolled still records its 100 tokens.
        let mut manager = FailoverManager::new(one_pass());
        manager.add_profile(
            AuthProfile::new("primary", "custom", "")
                .priority(0)
                .rate_limit_tpm(100),
        );
        manager.add_profile(AuthProfile::new("backup", "custom", "").priority(1));

        let primary = Script::new(vec![
            vec![Ok(LlmEvent::Completed(reply(100)))],
            vec![Ok(LlmEvent::Completed(reply(100)))],
        ]);
        let backup = UsageMock::new("backup", None);
        let pool = FailoverProvider::build(
            manager,
            vec![
                ("primary".into(), primary.clone() as Arc<dyn LlmProvider>),
                ("backup".into(), backup.clone() as Arc<dyn LlmProvider>),
            ],
        )
        .unwrap();

        let stream = pool.chat_events(&[Message::user("Hi")], None).await.unwrap();
        drop(stream);

        assert_eq!(pool.status().available_profiles, 1);
        assert_eq!(ask(&pool).await.unwrap(), "backup");
        assert_eq!(primary.1.load(Ordering::SeqCst), 1);
        assert_eq!(backup.calls(), 1);

        // 2. Polling a 1-event Completed stream does not double-count tokens (60 < 100 stays open).
        let mut manager = FailoverManager::new(one_pass());
        manager.add_profile(
            AuthProfile::new("primary", "custom", "")
                .priority(0)
                .rate_limit_tpm(100),
        );
        let primary = Script::new(vec![vec![Ok(LlmEvent::Completed(reply(60)))]]);
        let pool = FailoverProvider::build(
            manager,
            vec![("primary".into(), primary as Arc<dyn LlmProvider>)],
        )
        .unwrap();

        let events: Vec<_> = pool
            .chat_events(&[Message::user("Hi")], None)
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], Ok(LlmEvent::Completed(_))));
        assert_eq!(pool.status().available_profiles, 1);
    }

    #[tokio::test]
    async fn provider_enforces_tpm_only_on_chat() {
        let now = Arc::new(Mutex::new(Instant::now()));
        let clock_now = now.clone();
        let clock: super::super::Clock = Arc::new(move || *clock_now.lock().unwrap());

        let mut manager = FailoverManager::new(one_pass()).with_clock(clock);
        manager.add_profile(
            AuthProfile::new("primary", "custom", "")
                .priority(0)
                .rate_limit_tpm(100),
        );
        manager.add_profile(AuthProfile::new("backup", "custom", "").priority(1));

        let primary = UsageMock::new(
            "primary",
            Some(crate::llm::Usage {
                prompt_tokens: 40,
                completion_tokens: 20,
                total_tokens: 60,
            }),
        );
        let backup = UsageMock::new("backup", None);
        let pool = FailoverProvider::build(
            manager,
            vec![
                ("primary".into(), primary.clone() as Arc<dyn LlmProvider>),
                ("backup".into(), backup.clone() as Arc<dyn LlmProvider>),
            ],
        )
        .unwrap();

        assert_eq!(ask(&pool).await.unwrap(), "primary");
        assert_eq!(ask(&pool).await.unwrap(), "primary");
        assert_eq!(pool.status().available_profiles, 1);
        assert_eq!(ask(&pool).await.unwrap(), "backup");
        assert_eq!((primary.calls(), backup.calls()), (2, 1));

        *now.lock().unwrap() += Duration::from_secs(60);
        assert_eq!(ask(&pool).await.unwrap(), "primary");
        assert_eq!((primary.calls(), backup.calls()), (3, 1));
    }

    #[tokio::test]
    async fn provider_enforces_tpm_only_on_chat_events() {
        let now = Arc::new(Mutex::new(Instant::now()));
        let clock_now = now.clone();
        let clock: super::super::Clock = Arc::new(move || *clock_now.lock().unwrap());

        let mut manager = FailoverManager::new(one_pass()).with_clock(clock);
        manager.add_profile(
            AuthProfile::new("primary", "custom", "")
                .priority(0)
                .rate_limit_tpm(100),
        );
        manager.add_profile(AuthProfile::new("backup", "custom", "").priority(1));

        let primary = UsageMock::new(
            "primary",
            Some(crate::llm::Usage {
                prompt_tokens: 40,
                completion_tokens: 20,
                total_tokens: 60,
            }),
        );
        let backup = UsageMock::new("backup", None);
        let pool = FailoverProvider::build(
            manager,
            vec![
                ("primary".into(), primary.clone() as Arc<dyn LlmProvider>),
                ("backup".into(), backup.clone() as Arc<dyn LlmProvider>),
            ],
        )
        .unwrap();

        let stream_text = || async {
            let events: Vec<_> = pool
                .chat_events(&[Message::user("Hi")], None)
                .await
                .unwrap()
                .collect()
                .await;
            match events.last() {
                Some(Ok(LlmEvent::Completed(reply))) => reply.content.clone(),
                other => panic!("unexpected last event: {other:?}"),
            }
        };

        assert_eq!(stream_text().await, "primary");
        assert_eq!(stream_text().await, "primary");
        assert_eq!(pool.status().available_profiles, 1);
        assert_eq!(stream_text().await, "backup");
        assert_eq!((primary.calls(), backup.calls()), (2, 1));

        *now.lock().unwrap() += Duration::from_secs(60);
        assert_eq!(stream_text().await, "primary");
        assert_eq!((primary.calls(), backup.calls()), (3, 1));
    }
}
