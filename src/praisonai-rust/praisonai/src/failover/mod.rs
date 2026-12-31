//! Model Failover Module for PraisonAI Rust SDK
//!
//! Provides auth profile management and automatic failover between
//! LLM providers when rate limits or errors occur.
//!
//! [`FailoverProvider`] is the part to give to an agent. It uses a
//! [`FailoverManager`], which keeps the state of each profile and can also be
//! used alone.
//!
//! # Example
//!
//! ```rust,no_run
//! use std::sync::Arc;
//! use praisonai::{Agent, AuthProfile, FailoverManager, FailoverProvider, LlmConfig};
//!
//! # fn main() -> praisonai::Result<()> {
//! let mut keys = FailoverManager::default();
//! keys.add_profile(AuthProfile::new("main", "openai", "sk-..."));
//! keys.add_profile(AuthProfile::new("spare", "openai", "sk-...").priority(1));
//!
//! let llm = FailoverProvider::from_profiles(keys, LlmConfig::new("gpt-6-luna"))?;
//! let agent = Agent::new().llm_provider(Arc::new(llm)).build()?;
//! # Ok(())
//! # }
//! ```
//!
//! # The manager alone
//!
//! ```rust
//! use praisonai::{FailoverManager, AuthProfile, FailoverConfig};
//!
//! let mut manager = FailoverManager::new(FailoverConfig::default());
//! manager.add_profile(AuthProfile::new("openai-primary", "openai", "sk-..."));
//! manager.add_profile(AuthProfile::new("openai-backup", "openai", "sk-...").priority(1));
//!
//! // Get next available profile
//! if let Some(profile) = manager.get_next_profile() {
//!     println!("Using profile: {}", profile.name);
//! }
//! ```

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::error::{Error, LlmErrorKind, LlmFailure, Result};
use crate::llm::{printable_url, sanitize};

mod provider;

pub use provider::FailoverProvider;

/// Status of an LLM provider.
///
/// The name in JSON is that of `Display`. The names that 0.5.1 and earlier wrote,
/// such as `RateLimited`, can still be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ProviderStatus {
    /// Provider is available for use
    #[default]
    #[serde(alias = "Available")]
    Available,
    /// Provider is rate limited
    #[serde(alias = "RateLimited")]
    RateLimited,
    /// Provider encountered an error
    #[serde(alias = "Error")]
    Error,
    /// Provider is disabled
    #[serde(alias = "Disabled")]
    Disabled,
}

impl std::fmt::Display for ProviderStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Available => write!(f, "available"),
            Self::RateLimited => write!(f, "rate_limited"),
            Self::Error => write!(f, "error"),
            Self::Disabled => write!(f, "disabled"),
        }
    }
}

/// Authentication profile for an LLM provider.
///
/// `Debug`, [`to_dict`](Self::to_dict) and serialized output leave out the API
/// key, so a serialized profile needs its key added before it can be read back.
#[derive(Clone, Serialize, Deserialize)]
pub struct AuthProfile {
    /// Profile name for identification
    pub name: String,
    /// Provider name (openai, anthropic, google, etc.)
    pub provider: String,
    /// API key for authentication
    #[serde(skip_serializing)]
    pub api_key: String,
    /// Optional base URL override
    pub base_url: Option<String>,
    /// Default model for this profile
    pub model: Option<String>,
    /// Priority for failover (lower = higher priority)
    pub priority: i32,
    /// Requests per minute limit enforced over a 60-second sliding window.
    pub rate_limit_rpm: Option<u32>,
    /// Tokens per minute limit enforced over a 60-second sliding window.
    pub rate_limit_tpm: Option<u32>,
    /// Current status
    pub status: ProviderStatus,
    /// Last error message
    pub last_error: Option<String>,
    /// Last error timestamp
    #[serde(skip)]
    pub last_error_time: Option<Instant>,
    /// Cooldown until timestamp
    #[serde(skip)]
    pub cooldown_until: Option<Instant>,
    /// For your own use. Failover does not read it
    pub metadata: HashMap<String, String>,
}

/// Metadata is provider-specific and may hold secrets, so only names are shown.
impl std::fmt::Debug for AuthProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Destructured so that a new field cannot be forgotten here.
        let Self {
            name,
            provider,
            api_key: _,
            base_url,
            model,
            priority,
            rate_limit_rpm,
            rate_limit_tpm,
            status,
            last_error,
            last_error_time,
            cooldown_until,
            metadata,
        } = self;
        f.debug_struct("AuthProfile")
            .field("name", name)
            .field("provider", provider)
            .field("api_key", &"[redacted]")
            .field("base_url", &base_url.as_deref().map(printable_url))
            .field("model", model)
            .field("priority", priority)
            .field("rate_limit_rpm", rate_limit_rpm)
            .field("rate_limit_tpm", rate_limit_tpm)
            .field("status", status)
            .field("last_error", last_error)
            .field("last_error_time", last_error_time)
            .field("cooldown_until", cooldown_until)
            .field("metadata", &metadata.keys())
            .finish()
    }
}

/// A point in time `wait` from now. Far beyond any useful wait it is capped,
/// because adding to a clock panics when the result cannot be represented.
fn after(wait: Duration) -> Instant {
    let now = Instant::now();
    now.checked_add(wait.min(MAX_WAIT)).unwrap_or(now)
}

const MAX_WAIT: Duration = Duration::from_secs(365 * 24 * 3600);

/// A configured number of seconds. Negative and NaN count as 0.
fn seconds(value: f64) -> Duration {
    Duration::try_from_secs_f64(value.max(0.0)).map_or(MAX_WAIT, |wait| wait.min(MAX_WAIT))
}

impl AuthProfile {
    /// Create a new auth profile.
    pub fn new(name: impl Into<String>, provider: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            provider: provider.into(),
            api_key: api_key.into(),
            base_url: None,
            model: None,
            priority: 0,
            rate_limit_rpm: None,
            rate_limit_tpm: None,
            status: ProviderStatus::Available,
            last_error: None,
            last_error_time: None,
            cooldown_until: None,
            metadata: HashMap::new(),
        }
    }

    /// Set base URL
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// Set default model
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Set priority (lower = higher priority)
    pub fn priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Set a limit of requests per minute (enforced over a 60-second sliding window).
    pub fn rate_limit_rpm(mut self, rpm: u32) -> Self {
        self.rate_limit_rpm = Some(rpm);
        self
    }

    /// Set a limit of tokens per minute (enforced over a 60-second sliding window).
    pub fn rate_limit_tpm(mut self, tpm: u32) -> Self {
        self.rate_limit_tpm = Some(tpm);
        self
    }

    /// Add metadata for your own use. Failover does not read it.
    pub fn metadata(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Check if this profile is currently available.
    pub fn is_available(&self) -> bool {
        if self.status == ProviderStatus::Disabled {
            return false;
        }
        if let Some(cooldown_until) = self.cooldown_until {
            if Instant::now() < cooldown_until {
                return false;
            }
        }
        true
    }

    /// Mark this profile as rate limited.
    pub fn mark_rate_limited(&mut self, cooldown: Duration) {
        self.bench(ProviderStatus::RateLimited, "Rate limited", cooldown);
    }

    /// Mark this profile as having an error.
    pub fn mark_error(&mut self, error: impl Into<String>, cooldown: Duration) {
        self.bench(ProviderStatus::Error, error, cooldown);
    }

    /// Note a failure and stay away for `cooldown`. A longer cooldown that is
    /// already running is kept: a lost connection does not lift a rate limit.
    /// A disabled profile stays disabled.
    fn bench(&mut self, status: ProviderStatus, error: impl Into<String>, cooldown: Duration) {
        if self.status != ProviderStatus::Disabled {
            self.status = status;
        }
        self.cooldown_until = self.cooldown_until.max(Some(after(cooldown)));
        // Some servers repeat the key in their messages.
        let error = LlmFailure::new(LlmErrorKind::Server, error);
        self.last_error = Some(sanitize(error, Some(&self.api_key)).message);
        self.last_error_time = Some(Instant::now());
    }

    /// Leave a cooldown behind. A disabled profile stays disabled.
    fn recover(&mut self) {
        if self.status != ProviderStatus::Disabled {
            self.reset();
        }
    }

    /// Reset this profile to available status.
    pub fn reset(&mut self) {
        self.status = ProviderStatus::Available;
        self.cooldown_until = None;
        self.last_error = None;
        self.last_error_time = None;
    }

    /// Convert to dictionary (hides sensitive data).
    pub fn to_dict(&self) -> HashMap<String, serde_json::Value> {
        let mut map = HashMap::new();
        map.insert("name".to_string(), serde_json::json!(self.name));
        map.insert("provider".to_string(), serde_json::json!(self.provider));
        
        // Mask API key. The end is shown to tell keys apart, unless that would
        // be a large part of the key.
        let length = self.api_key.chars().count();
        let masked_key = if length >= 12 {
            let end: String = self.api_key.chars().skip(length - 4).collect();
            format!("***{end}")
        } else {
            "****".to_string()
        };
        map.insert("api_key".to_string(), serde_json::json!(masked_key));
        
        map.insert("base_url".to_string(), serde_json::json!(self.base_url.as_deref().map(printable_url)));
        map.insert("model".to_string(), serde_json::json!(self.model));
        map.insert("priority".to_string(), serde_json::json!(self.priority));
        map.insert("rate_limit_rpm".to_string(), serde_json::json!(self.rate_limit_rpm));
        map.insert("rate_limit_tpm".to_string(), serde_json::json!(self.rate_limit_tpm));
        map.insert("status".to_string(), serde_json::json!(self.status.to_string()));
        map.insert("last_error".to_string(), serde_json::json!(self.last_error));
        map
    }
}

/// Configuration for failover behavior.
///
/// Times that are negative or not a number count as 0 in a [`FailoverManager`]
/// and are refused by [`FailoverProvider`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailoverConfig {
    /// How often one request goes through the profiles again, after every one
    /// of them failed in a way that can pass
    pub max_retries: u32,
    /// Base delay before such a retry (seconds)
    pub retry_delay: f64,
    /// Whether to use exponential backoff
    pub exponential_backoff: bool,
    /// Maximum retry delay (seconds)
    pub max_retry_delay: f64,
    /// Cooldown duration for rate limits (seconds)
    pub cooldown_on_rate_limit: f64,
    /// Cooldown duration for errors (seconds)
    pub cooldown_on_error: f64,
    /// Whether profiles of equal priority take turns, one request each,
    /// instead of the first taking all requests
    pub rotate_on_success: bool,
}

impl Default for FailoverConfig {
    fn default() -> Self {
        Self {
            max_retries: 3,
            retry_delay: 1.0,
            exponential_backoff: true,
            max_retry_delay: 60.0,
            cooldown_on_rate_limit: 60.0,
            cooldown_on_error: 30.0,
            rotate_on_success: false,
        }
    }
}

impl FailoverConfig {
    /// Create a new config with defaults
    pub fn new() -> Self {
        Self::default()
    }

    /// Refuse times that cannot be meant.
    fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("retry_delay", self.retry_delay),
            ("max_retry_delay", self.max_retry_delay),
            ("cooldown_on_rate_limit", self.cooldown_on_rate_limit),
            ("cooldown_on_error", self.cooldown_on_error),
        ] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(Error::config(format!(
                    "failover {name} must be a number of seconds, 0 or more, not {value}"
                )));
            }
        }
        Ok(())
    }

    /// Set max retries
    pub fn max_retries(mut self, retries: u32) -> Self {
        self.max_retries = retries;
        self
    }

    /// Set retry delay
    pub fn retry_delay(mut self, delay: f64) -> Self {
        self.retry_delay = delay;
        self
    }

    /// Set exponential backoff
    pub fn exponential_backoff(mut self, enabled: bool) -> Self {
        self.exponential_backoff = enabled;
        self
    }

    /// Set max retry delay
    pub fn max_retry_delay(mut self, delay: f64) -> Self {
        self.max_retry_delay = delay;
        self
    }

    /// Set cooldown on rate limit
    pub fn cooldown_on_rate_limit(mut self, seconds: f64) -> Self {
        self.cooldown_on_rate_limit = seconds;
        self
    }

    /// Set cooldown on error
    pub fn cooldown_on_error(mut self, seconds: f64) -> Self {
        self.cooldown_on_error = seconds;
        self
    }

    /// Let profiles of equal priority take turns
    pub fn rotate_on_success(mut self, enabled: bool) -> Self {
        self.rotate_on_success = enabled;
        self
    }
}

/// Callback type for failover events.
pub type FailoverCallback = Box<dyn Fn(&AuthProfile, &AuthProfile) + Send + Sync>;

type SharedCallback = Arc<dyn Fn(&AuthProfile, &AuthProfile) + Send + Sync>;

const RATE_LIMIT_WINDOW: Duration = Duration::from_secs(60);

type Clock = Arc<dyn Fn() -> Instant + Send + Sync>;

#[derive(Debug, Default)]
struct ProfileUsage {
    requests: VecDeque<Instant>,
    tokens: VecDeque<(Instant, u64)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LimitState {
    Allowed,
    Wait(Duration),
    Blocked,
}

impl LimitState {
    fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Blocked, _) | (_, Self::Blocked) => Self::Blocked,
            (Self::Wait(a), Self::Wait(b)) => Self::Wait(a.max(b)),
            (Self::Wait(w), Self::Allowed) | (Self::Allowed, Self::Wait(w)) => Self::Wait(w),
            (Self::Allowed, Self::Allowed) => Self::Allowed,
        }
    }
}

impl ProfileUsage {
    fn prune(&mut self, now: Instant) {
        while self
            .requests
            .front()
            .is_some_and(|&ts| now.saturating_duration_since(ts) >= RATE_LIMIT_WINDOW)
        {
            self.requests.pop_front();
        }
        while self
            .tokens
            .front()
            .is_some_and(|&(ts, _)| now.saturating_duration_since(ts) >= RATE_LIMIT_WINDOW)
        {
            self.tokens.pop_front();
        }
    }

    fn record_request(&mut self, now: Instant) {
        self.prune(now);
        self.requests.push_back(now);
    }

    fn record_tokens(&mut self, now: Instant, tokens: u64) {
        if tokens == 0 {
            return;
        }
        self.prune(now);
        self.tokens.push_back((now, tokens));
    }

    fn rpm_state(&self, now: Instant, limit: u32) -> LimitState {
        if limit == 0 {
            return LimitState::Blocked;
        }
        let active: Vec<Instant> = self
            .requests
            .iter()
            .copied()
            .filter(|&ts| now.saturating_duration_since(ts) < RATE_LIMIT_WINDOW)
            .collect();
        let cap = limit as usize;
        if active.len() < cap {
            return LimitState::Allowed;
        }
        let freeing = active[active.len() - cap];
        let wait = RATE_LIMIT_WINDOW.saturating_sub(now.saturating_duration_since(freeing));
        LimitState::Wait(wait)
    }

    fn tpm_state(&self, now: Instant, limit: u32) -> LimitState {
        if limit == 0 {
            return LimitState::Blocked;
        }
        let cap = u128::from(limit);
        let active: Vec<(Instant, u64)> = self
            .tokens
            .iter()
            .copied()
            .filter(|&(ts, _)| now.saturating_duration_since(ts) < RATE_LIMIT_WINDOW)
            .collect();
        let mut total: u128 = active.iter().map(|&(_, tok)| u128::from(tok)).sum();
        if total < cap {
            return LimitState::Allowed;
        }
        for (ts, tok) in active {
            total -= u128::from(tok);
            if total < cap {
                let wait = RATE_LIMIT_WINDOW.saturating_sub(now.saturating_duration_since(ts));
                return LimitState::Wait(wait);
            }
        }
        LimitState::Blocked
    }
}

pub(super) enum PickResult<'a> {
    Profile(&'a AuthProfile),
    RateLimited(Option<Duration>),
    None,
}

/// Manages failover between multiple LLM auth profiles.
///
/// Provides automatic failover when rate limits or errors occur,
/// with configurable retry behavior and cooldown periods.
pub struct FailoverManager {
    /// Failover configuration
    pub config: FailoverConfig,
    /// Registered profiles
    profiles: Vec<AuthProfile>,
    /// Turns so far: calls of `mark_success`, and requests of a [`FailoverProvider`]
    current_index: usize,
    /// Failover callbacks. Shared, so that they can be called without a lock.
    callbacks: Vec<SharedCallback>,
    /// Sliding-window RPM/TPM usage per profile name.
    usage: HashMap<String, ProfileUsage>,
    /// Monotonic clock source (overridable in tests).
    clock: Clock,
}

impl FailoverManager {
    /// Create a new failover manager.
    pub fn new(config: FailoverConfig) -> Self {
        Self {
            config,
            profiles: Vec::new(),
            current_index: 0,
            callbacks: Vec::new(),
            usage: HashMap::new(),
            clock: Arc::new(Instant::now),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_clock(mut self, clock: Clock) -> Self {
        self.clock = clock;
        self
    }

    pub(super) fn now(&self) -> Instant {
        (self.clock)()
    }

    /// Create with default config.
    pub fn default_config() -> Self {
        Self::new(FailoverConfig::default())
    }

    /// Add an auth profile. It replaces one of the same name, since the name
    /// is what failures are recorded under.
    pub fn add_profile(&mut self, profile: AuthProfile) {
        self.remove_profile(&profile.name);
        self.profiles.push(profile);
        self.profiles.sort_by_key(|p| p.priority);
    }

    /// Remove a profile by name.
    pub fn remove_profile(&mut self, name: &str) -> bool {
        self.usage.remove(name);
        if let Some(pos) = self.profiles.iter().position(|p| p.name == name) {
            self.profiles.remove(pos);
            true
        } else {
            false
        }
    }

    /// Record a request against a profile's RPM sliding window.
    ///
    /// [`get_next_profile`](Self::get_next_profile) does not record usage on its own;
    /// callers using [`FailoverManager`] directly should call this when dispatching a
    /// request. Unknown profile names are ignored.
    ///
    /// # Example
    ///
    /// ```rust
    /// use praisonai::{AuthProfile, FailoverManager};
    ///
    /// let mut manager = FailoverManager::default();
    /// manager.add_profile(AuthProfile::new("main", "openai", "sk-...").rate_limit_rpm(1));
    /// manager.add_profile(AuthProfile::new("spare", "openai", "sk-...").priority(1));
    ///
    /// let name = manager.get_next_profile().unwrap().name.clone();
    /// manager.record_request(&name);
    /// assert_eq!(manager.get_next_profile().unwrap().name, "spare");
    /// ```
    pub fn record_request(&mut self, profile_name: &str) {
        if !self.profiles.iter().any(|p| p.name == profile_name) {
            return;
        }
        let now = self.now();
        self.usage
            .entry(profile_name.to_string())
            .or_default()
            .record_request(now);
    }

    /// Record consumed tokens against a profile's TPM sliding window.
    ///
    /// [`get_next_profile`](Self::get_next_profile) does not record usage on its own;
    /// callers using [`FailoverManager`] directly should call this after a response
    /// reports token usage. Zero-token calls and unknown profile names are ignored.
    ///
    /// # Example
    ///
    /// ```rust
    /// use praisonai::{AuthProfile, FailoverManager};
    ///
    /// let mut manager = FailoverManager::default();
    /// manager.add_profile(AuthProfile::new("main", "openai", "sk-...").rate_limit_tpm(100));
    /// manager.add_profile(AuthProfile::new("spare", "openai", "sk-...").priority(1));
    ///
    /// let name = manager.get_next_profile().unwrap().name.clone();
    /// manager.record_tokens(&name, 100);
    /// assert_eq!(manager.get_next_profile().unwrap().name, "spare");
    /// ```
    pub fn record_tokens(&mut self, profile_name: &str, tokens: u64) {
        if tokens == 0 || !self.profiles.iter().any(|p| p.name == profile_name) {
            return;
        }
        let now = self.now();
        self.usage
            .entry(profile_name.to_string())
            .or_default()
            .record_tokens(now, tokens);
    }

    pub(super) fn local_limit_state_for(&self, name: &str) -> LimitState {
        let now = self.now();
        match self.get_profile(name) {
            Some(profile) if profile.status != ProviderStatus::Disabled => {
                self.local_limit_state(profile, now)
            }
            _ => LimitState::Blocked,
        }
    }

    fn local_limit_state(&self, profile: &AuthProfile, now: Instant) -> LimitState {
        let usage = self.usage.get(&profile.name);
        let rpm = match profile.rate_limit_rpm {
            Some(0) => LimitState::Blocked,
            Some(limit) => usage.map_or(LimitState::Allowed, |u| u.rpm_state(now, limit)),
            None => LimitState::Allowed,
        };
        let tpm = match profile.rate_limit_tpm {
            Some(0) => LimitState::Blocked,
            Some(limit) => usage.map_or(LimitState::Allowed, |u| u.tpm_state(now, limit)),
            None => LimitState::Allowed,
        };
        rpm.combine(tpm)
    }

    /// Get a profile by name.
    pub fn get_profile(&self, name: &str) -> Option<&AuthProfile> {
        self.profiles.iter().find(|p| p.name == name)
    }

    /// Get a mutable profile by name.
    pub fn get_profile_mut(&mut self, name: &str) -> Option<&mut AuthProfile> {
        self.profiles.iter_mut().find(|p| p.name == name)
    }

    /// List all profiles.
    pub fn list_profiles(&self) -> &[AuthProfile] {
        &self.profiles
    }

    /// Get the next available profile.
    ///
    /// Returns profiles in priority order, skipping those that are disabled,
    /// over their local RPM/TPM limits, or in cooldown. If all remaining
    /// profiles are in server cooldown, it returns the one whose cooldown ends
    /// first; `None` means no enabled profile is within its local rate limits.
    /// This method does not record usage; call [`record_request`](Self::record_request)
    /// and [`record_tokens`](Self::record_tokens) when using the manager directly.
    pub fn get_next_profile(&mut self) -> Option<&AuthProfile> {
        self.next_profile_except(self.current_index, |_| false)
    }

    /// [`get_next_profile`](Self::get_next_profile) among the profiles whose
    /// name is not to be skipped, for the given turn.
    fn next_profile_except(
        &mut self,
        turn: usize,
        skip: impl Fn(&str) -> bool,
    ) -> Option<&AuthProfile> {
        match self.pick_profile_except(turn, skip) {
            PickResult::Profile(profile) => Some(profile),
            PickResult::RateLimited(_) | PickResult::None => None,
        }
    }

    /// Select the next eligible profile or report why none can be sent to right now.
    pub(super) fn pick_profile_except(
        &mut self,
        turn: usize,
        skip: impl Fn(&str) -> bool,
    ) -> PickResult<'_> {
        let now = self.now();
        for profile in &mut self.profiles {
            if profile.cooldown_until.is_some_and(|until| now >= until) {
                profile.recover();
            }
        }
        for usage in self.usage.values_mut() {
            usage.prune(now);
        }

        let mut eligible: Vec<&AuthProfile> = Vec::new();
        let mut saw_rate_limited = false;
        let mut soonest_wait: Option<Duration> = None;

        for profile in &self.profiles {
            if profile.status == ProviderStatus::Disabled || skip(&profile.name) {
                continue;
            }
            match self.local_limit_state(profile, now) {
                LimitState::Allowed => eligible.push(profile),
                LimitState::Wait(wait) => {
                    saw_rate_limited = true;
                    soonest_wait = Some(soonest_wait.map_or(wait, |prev| prev.min(wait)));
                }
                LimitState::Blocked => {
                    saw_rate_limited = true;
                }
            }
        }

        if eligible.is_empty() {
            return if saw_rate_limited {
                PickResult::RateLimited(soonest_wait)
            } else {
                PickResult::None
            };
        }

        // No cooldown sorts first. The priority may have been changed through
        // `get_profile_mut` since the profile was added.
        eligible.sort_by_key(|p| (p.cooldown_until, p.priority));
        let first = eligible[0];
        if !self.config.rotate_on_success || first.cooldown_until.is_some() {
            return PickResult::Profile(first);
        }
        let equals = eligible
            .iter()
            .take_while(|p| p.cooldown_until.is_none() && p.priority == first.priority)
            .count();
        match eligible.get(turn % equals.max(1)).copied() {
            Some(profile) => PickResult::Profile(profile),
            None => PickResult::None,
        }
    }

    /// Mark a profile as failed.
    pub fn mark_failure(&mut self, profile_name: &str, error: &str, is_rate_limit: bool) {
        self.record_failure(profile_name, error, is_rate_limit, None);

        // Notify callbacks
        let failed_profile = self.get_profile(profile_name).cloned();
        if let (Some(failed), Some(next)) = (failed_profile, self.get_next_profile().cloned()) {
            if failed.name != next.name {
                for callback in &self.callbacks {
                    callback(&failed, &next);
                }
            }
        }
    }

    /// Start a cooldown: as long as the provider asked for, or as configured.
    fn record_failure(
        &mut self,
        profile_name: &str,
        error: &str,
        is_rate_limit: bool,
        retry_after: Option<Duration>,
    ) {
        let (status, configured) = if is_rate_limit {
            (ProviderStatus::RateLimited, self.config.cooldown_on_rate_limit)
        } else {
            (ProviderStatus::Error, self.config.cooldown_on_error)
        };
        // Zero comes from a date in the past, and says nothing.
        let cooldown = retry_after
            .filter(|wait| !wait.is_zero())
            .unwrap_or_else(|| seconds(configured));
        if let Some(profile) = self.get_profile_mut(profile_name) {
            profile.bench(status, error, cooldown);
        }
    }

    /// Mark a profile as successful.
    pub fn mark_success(&mut self, profile_name: &str) {
        self.take_turn();
        if let Some(profile) = self.get_profile_mut(profile_name) {
            profile.recover();
        }
    }

    /// The current turn. The next caller gets the one after it, which with
    /// `rotate_on_success` belongs to the next profile.
    fn take_turn(&mut self) -> usize {
        let turn = self.current_index;
        self.current_index = turn.wrapping_add(1);
        turn
    }

    /// Register a callback for failover events.
    pub fn on_failover(&mut self, callback: FailoverCallback) {
        self.callbacks.push(Arc::from(callback));
    }

    /// Calculate retry delay for an attempt.
    pub fn get_retry_delay(&self, attempt: u32) -> Duration {
        let delay = if self.config.exponential_backoff {
            // From 1024 on the power is infinite, and 0 times that is NaN.
            self.config.retry_delay * 2.0_f64.powi(attempt.min(1023) as i32)
        } else {
            self.config.retry_delay
        };

        seconds(delay.min(self.config.max_retry_delay))
    }

    /// Get failover manager status.
    pub fn status(&self) -> FailoverStatus {
        let now = self.now();
        let available = self
            .profiles
            .iter()
            .filter(|p| {
                p.status != ProviderStatus::Disabled
                    && p.cooldown_until.is_none_or(|until| now >= until)
                    && self.local_limit_state(p, now) == LimitState::Allowed
            })
            .count();
        FailoverStatus {
            total_profiles: self.profiles.len(),
            available_profiles: available,
            profiles: self.profiles.iter().map(|p| p.to_dict()).collect(),
            config: self.config.clone(),
        }
    }

    /// Reset all profiles to available status and clear local rate-limit windows.
    pub fn reset_all(&mut self) {
        self.usage.clear();
        for profile in &mut self.profiles {
            profile.reset();
        }
    }

    /// Get the number of profiles.
    pub fn len(&self) -> usize {
        self.profiles.len()
    }

    /// Check if empty.
    pub fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }
}

impl Default for FailoverManager {
    fn default() -> Self {
        Self::default_config()
    }
}

/// Status information for the failover manager.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailoverStatus {
    /// Total number of profiles
    pub total_profiles: usize,
    /// Number of available profiles
    pub available_profiles: usize,
    /// Profile information
    pub profiles: Vec<HashMap<String, serde_json::Value>>,
    /// Configuration
    pub config: FailoverConfig,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_provider_status() {
        assert_eq!(ProviderStatus::default(), ProviderStatus::Available);
        assert_eq!(ProviderStatus::Available.to_string(), "available");
        assert_eq!(ProviderStatus::RateLimited.to_string(), "rate_limited");
    }

    #[test]
    fn a_status_has_one_name_and_the_old_one_can_be_read() {
        for (status, name, old) in [
            (ProviderStatus::Available, "available", "Available"),
            (ProviderStatus::RateLimited, "rate_limited", "RateLimited"),
            (ProviderStatus::Error, "error", "Error"),
            (ProviderStatus::Disabled, "disabled", "Disabled"),
        ] {
            assert_eq!(status.to_string(), name);
            assert_eq!(serde_json::json!(status), name);
            for written in [name, old] {
                let read: ProviderStatus = serde_json::from_value(written.into()).unwrap();
                assert_eq!(read, status, "{written}");
            }
        }
    }

    #[test]
    fn test_auth_profile_new() {
        let profile = AuthProfile::new("test", "openai", "sk-test123");
        assert_eq!(profile.name, "test");
        assert_eq!(profile.provider, "openai");
        assert_eq!(profile.api_key, "sk-test123");
        assert_eq!(profile.priority, 0);
        assert!(profile.is_available());
    }

    #[test]
    fn test_auth_profile_builder() {
        let profile = AuthProfile::new("test", "openai", "sk-test")
            .base_url("https://api.example.com")
            .model("gpt-4")
            .priority(1)
            .rate_limit_rpm(100);

        assert_eq!(profile.base_url, Some("https://api.example.com".to_string()));
        assert_eq!(profile.model, Some("gpt-4".to_string()));
        assert_eq!(profile.priority, 1);
        assert_eq!(profile.rate_limit_rpm, Some(100));
    }

    #[test]
    fn test_auth_profile_rate_limited() {
        let mut profile = AuthProfile::new("test", "openai", "sk-test");
        profile.mark_rate_limited(Duration::from_secs(60));

        assert_eq!(profile.status, ProviderStatus::RateLimited);
        assert!(!profile.is_available());
        assert!(profile.last_error.is_some());
    }

    #[test]
    fn test_auth_profile_error() {
        let mut profile = AuthProfile::new("test", "openai", "sk-test");
        profile.mark_error("Connection failed", Duration::from_secs(30));

        assert_eq!(profile.status, ProviderStatus::Error);
        assert!(!profile.is_available());
        assert_eq!(profile.last_error, Some("Connection failed".to_string()));
    }

    #[test]
    fn test_auth_profile_reset() {
        let mut profile = AuthProfile::new("test", "openai", "sk-test");
        profile.mark_error("Error", Duration::from_secs(30));
        profile.reset();

        assert_eq!(profile.status, ProviderStatus::Available);
        assert!(profile.is_available());
        assert!(profile.last_error.is_none());
    }

    #[test]
    fn test_auth_profile_to_dict() {
        let profile = AuthProfile::new("test", "openai", "sk-test123");
        let dict = profile.to_dict();

        assert_eq!(dict.get("name").unwrap(), "test");
        assert_eq!(dict.get("provider").unwrap(), "openai");
        // API key should be masked
        let api_key = dict.get("api_key").unwrap().as_str().unwrap();
        assert!(api_key.starts_with("***"));
    }

    #[test]
    fn test_failover_config_default() {
        let config = FailoverConfig::default();
        assert_eq!(config.max_retries, 3);
        assert_eq!(config.retry_delay, 1.0);
        assert!(config.exponential_backoff);
    }

    #[test]
    fn test_failover_config_builder() {
        let config = FailoverConfig::new()
            .max_retries(5)
            .retry_delay(2.0)
            .exponential_backoff(false);

        assert_eq!(config.max_retries, 5);
        assert_eq!(config.retry_delay, 2.0);
        assert!(!config.exponential_backoff);
    }

    #[test]
    fn test_failover_manager_new() {
        let manager = FailoverManager::default();
        assert!(manager.is_empty());
        assert_eq!(manager.len(), 0);
    }

    #[test]
    fn test_failover_manager_add_profile() {
        let mut manager = FailoverManager::default();
        manager.add_profile(AuthProfile::new("primary", "openai", "sk-1").priority(0));
        manager.add_profile(AuthProfile::new("backup", "openai", "sk-2").priority(1));

        assert_eq!(manager.len(), 2);
        assert!(!manager.is_empty());
    }

    #[test]
    fn test_failover_manager_get_profile() {
        let mut manager = FailoverManager::default();
        manager.add_profile(AuthProfile::new("test", "openai", "sk-test"));

        let profile = manager.get_profile("test");
        assert!(profile.is_some());
        assert_eq!(profile.unwrap().name, "test");

        let missing = manager.get_profile("missing");
        assert!(missing.is_none());
    }

    #[test]
    fn test_failover_manager_remove_profile() {
        let mut manager = FailoverManager::default();
        manager.add_profile(AuthProfile::new("test", "openai", "sk-test"));

        assert!(manager.remove_profile("test"));
        assert!(!manager.remove_profile("test"));
        assert!(manager.is_empty());
    }

    #[test]
    fn test_failover_manager_get_next_profile() {
        let mut manager = FailoverManager::default();
        manager.add_profile(AuthProfile::new("primary", "openai", "sk-1").priority(0));
        manager.add_profile(AuthProfile::new("backup", "openai", "sk-2").priority(1));

        let profile = manager.get_next_profile();
        assert!(profile.is_some());
        assert_eq!(profile.unwrap().name, "primary");
    }

    #[test]
    fn test_failover_manager_priority_order() {
        let mut manager = FailoverManager::default();
        // Add in reverse priority order
        manager.add_profile(AuthProfile::new("backup", "openai", "sk-2").priority(1));
        manager.add_profile(AuthProfile::new("primary", "openai", "sk-1").priority(0));

        // Should still get primary first due to sorting
        let profile = manager.get_next_profile();
        assert_eq!(profile.unwrap().name, "primary");
    }

    #[test]
    fn test_failover_manager_mark_failure() {
        let mut manager = FailoverManager::default();
        manager.add_profile(AuthProfile::new("primary", "openai", "sk-1").priority(0));
        manager.add_profile(AuthProfile::new("backup", "openai", "sk-2").priority(1));

        manager.mark_failure("primary", "Rate limit", true);

        // Should now get backup
        let profile = manager.get_next_profile();
        assert_eq!(profile.unwrap().name, "backup");
    }

    #[test]
    fn test_failover_manager_mark_success() {
        let mut manager = FailoverManager::default();
        manager.add_profile(AuthProfile::new("test", "openai", "sk-test"));
        manager.mark_failure("test", "Error", false);
        manager.mark_success("test");

        let profile = manager.get_profile("test").unwrap();
        assert_eq!(profile.status, ProviderStatus::Available);
    }

    #[test]
    fn test_failover_manager_retry_delay() {
        let manager = FailoverManager::new(
            FailoverConfig::new()
                .retry_delay(1.0)
                .exponential_backoff(true)
                .max_retry_delay(10.0)
        );

        assert_eq!(manager.get_retry_delay(0), Duration::from_secs(1));
        assert_eq!(manager.get_retry_delay(1), Duration::from_secs(2));
        assert_eq!(manager.get_retry_delay(2), Duration::from_secs(4));
        assert_eq!(manager.get_retry_delay(10), Duration::from_secs(10)); // Capped
    }

    #[test]
    fn test_failover_manager_retry_delay_no_backoff() {
        let manager = FailoverManager::new(
            FailoverConfig::new()
                .retry_delay(2.0)
                .exponential_backoff(false)
        );

        assert_eq!(manager.get_retry_delay(0), Duration::from_secs(2));
        assert_eq!(manager.get_retry_delay(1), Duration::from_secs(2));
        assert_eq!(manager.get_retry_delay(5), Duration::from_secs(2));
    }

    #[test]
    fn test_failover_manager_status() {
        let mut manager = FailoverManager::default();
        manager.add_profile(AuthProfile::new("primary", "openai", "sk-1"));
        manager.add_profile(AuthProfile::new("backup", "openai", "sk-2"));

        let status = manager.status();
        assert_eq!(status.total_profiles, 2);
        assert_eq!(status.available_profiles, 2);
    }

    #[test]
    fn test_failover_manager_reset_all() {
        let mut manager = FailoverManager::default();
        manager.add_profile(AuthProfile::new("primary", "openai", "sk-1"));
        manager.add_profile(AuthProfile::new("backup", "openai", "sk-2"));

        manager.mark_failure("primary", "Error", false);
        manager.mark_failure("backup", "Error", false);

        manager.reset_all();

        let status = manager.status();
        assert_eq!(status.available_profiles, 2);
    }

    #[test]
    fn no_time_setting_or_attempt_number_panics() {
        let odd = [f64::NAN, f64::INFINITY, -1.0, 0.0, 1e300];
        for value in odd {
            let config = FailoverConfig::new()
                .retry_delay(value)
                .max_retry_delay(value)
                .cooldown_on_rate_limit(value)
                .cooldown_on_error(value);
            let valid = value.is_finite() && value >= 0.0;
            assert_eq!(config.validate().is_ok(), valid, "{value}");

            let mut manager = FailoverManager::new(config);
            manager.add_profile(AuthProfile::new("a", "openai", "k"));
            manager.mark_failure("a", "e", true);
            manager.mark_failure("a", "e", false);
            assert!(manager.get_next_profile().is_some());
            for attempt in [0, 1, 1023, 1024, u32::MAX] {
                manager.get_retry_delay(attempt);
            }
        }
        let mut profile = AuthProfile::new("a", "openai", "k");
        profile.mark_rate_limited(Duration::MAX);
        assert!(!profile.is_available());

        let manager = FailoverManager::default();
        assert_eq!(manager.get_retry_delay(u32::MAX), Duration::from_secs(60));
    }

    #[test]
    fn a_shorter_cooldown_does_not_end_a_longer_one() {
        let mut profile = AuthProfile::new("a", "openai", "k");
        profile.mark_rate_limited(Duration::from_secs(3600));
        profile.mark_error("lost connection", Duration::ZERO);
        assert!(!profile.is_available());
    }

    #[test]
    fn a_disabled_profile_is_never_enabled_by_bookkeeping() {
        let mut manager = FailoverManager::new(FailoverConfig::new().cooldown_on_error(0.0));
        let mut profile = AuthProfile::new("off", "openai", "k");
        profile.status = ProviderStatus::Disabled;
        manager.add_profile(profile);
        manager.mark_success("off");
        assert!(manager.get_next_profile().is_none());
        manager.mark_failure("off", "e", false);
        assert!(manager.get_next_profile().is_none());
        assert_eq!(manager.status().available_profiles, 0);
    }

    #[test]
    fn with_all_in_cooldown_the_one_that_ends_first_is_next() {
        let mut manager = FailoverManager::default();
        manager.add_profile(AuthProfile::new("a", "openai", "k"));
        manager.add_profile(AuthProfile::new("b", "openai", "k").priority(1));
        manager.mark_failure("a", "busy", true);
        manager.mark_failure("b", "down", false);
        assert_eq!(manager.get_next_profile().unwrap().name, "b");
        let next = manager.next_profile_except(0, |name| name == "b");
        assert_eq!(next.unwrap().name, "a");
        assert_eq!(manager.get_profile("a").unwrap().last_error.as_deref(), Some("busy"));
    }

    #[test]
    fn equal_profiles_take_turns_when_asked_to() {
        let mut manager = FailoverManager::new(FailoverConfig::new().rotate_on_success(true));
        for (name, priority) in [("a", 0), ("b", 0), ("backup", 1)] {
            manager.add_profile(AuthProfile::new(name, "openai", "k").priority(priority));
        }
        let mut order = Vec::new();
        for _ in 0..4 {
            let name = manager.get_next_profile().unwrap().name.clone();
            manager.mark_success(&name);
            order.push(name);
        }
        assert_eq!(order, ["a", "b", "a", "b"]);
        manager.mark_failure("a", "e", false);
        assert_eq!(manager.get_next_profile().unwrap().name, "b");
        manager.mark_failure("b", "e", false);
        assert_eq!(manager.get_next_profile().unwrap().name, "backup");
    }

    #[test]
    fn a_priority_can_be_changed_later() {
        let mut manager = FailoverManager::default();
        manager.add_profile(AuthProfile::new("a", "openai", "k").priority(1));
        manager.add_profile(AuthProfile::new("b", "openai", "k").priority(2));
        manager.get_profile_mut("b").unwrap().priority = 0;
        assert_eq!(manager.get_next_profile().unwrap().name, "b");
    }

    #[test]
    fn a_name_has_one_profile() {
        let mut manager = FailoverManager::default();
        manager.add_profile(AuthProfile::new("a", "openai", "old"));
        manager.add_profile(AuthProfile::new("a", "openai", "new"));
        assert_eq!(manager.len(), 1);
        assert_eq!(manager.get_profile("a").unwrap().api_key, "new");
    }

    #[test]
    fn output_hides_secrets() {
        let mut manager = FailoverManager::default();
        manager.add_profile(
            AuthProfile::new("a", "openai", "sk-secret-123456")
                .base_url("https://me:hunter2@host/v1?key=q-secret")
                .metadata("token", "m-secret"),
        );
        manager.mark_failure("a", "bad key sk-secret-123456", false);
        let profile = manager.get_profile("a").unwrap();
        let shown = format!(
            "{profile:?} {} {:?}",
            serde_json::to_string(&profile.to_dict()).unwrap(),
            manager.status()
        );
        for secret in ["sk-secret", "hunter2", "q-secret", "m-secret"] {
            assert!(!shown.contains(secret), "{secret}: {shown}");
        }
        assert!(shown.contains("***3456") && shown.contains("https://host/v1"));

        // Cutting at a byte would panic here, and a short key would be shown.
        let masked = |key: &str| AuthProfile::new("a", "o", key).to_dict()["api_key"].clone();
        assert_eq!(masked("ключ-ключ-€€"), "***ч-€€");
        assert_eq!(masked("12345"), "****");
    }

    fn fake_clock() -> (Clock, Arc<std::sync::Mutex<Instant>>) {
        let now = Arc::new(std::sync::Mutex::new(Instant::now()));
        let handle = now.clone();
        let clock: Clock = Arc::new(move || *handle.lock().unwrap());
        (clock, now)
    }

    #[test]
    fn rpm_limit_skips_capped_profile_and_recovers_after_window() {
        let (clock, now) = fake_clock();
        let mut manager = FailoverManager::default().with_clock(clock);
        manager.add_profile(
            AuthProfile::new("primary", "openai", "k1")
                .priority(0)
                .rate_limit_rpm(2),
        );
        manager.add_profile(AuthProfile::new("backup", "openai", "k2").priority(1));

        assert_eq!(manager.get_next_profile().unwrap().name, "primary");
        manager.record_request("primary");
        assert_eq!(manager.get_next_profile().unwrap().name, "primary");
        manager.record_request("primary");

        // Primary hit 2 RPM: backup is chosen and available_profiles reflects it.
        assert_eq!(manager.status().available_profiles, 1);
        assert_eq!(manager.get_next_profile().unwrap().name, "backup");

        // Advancing 59s is still within the 60s window.
        *now.lock().unwrap() += Duration::from_secs(59);
        assert_eq!(manager.get_next_profile().unwrap().name, "backup");

        // Advancing 1 more second expires the oldest slot and restores primary.
        *now.lock().unwrap() += Duration::from_secs(1);
        assert_eq!(manager.status().available_profiles, 2);
        assert_eq!(manager.get_next_profile().unwrap().name, "primary");
    }

    #[test]
    fn tpm_limit_skips_capped_profile_and_resets_cleanly() {
        let (clock, now) = fake_clock();
        let mut manager = FailoverManager::default().with_clock(clock);
        manager.add_profile(
            AuthProfile::new("primary", "openai", "k1")
                .priority(0)
                .rate_limit_tpm(100),
        );
        manager.add_profile(AuthProfile::new("backup", "openai", "k2").priority(1));

        manager.record_tokens("primary", 60);
        assert_eq!(manager.get_next_profile().unwrap().name, "primary");
        manager.record_tokens("primary", 40);
        assert_eq!(manager.status().available_profiles, 1);
        assert_eq!(manager.get_next_profile().unwrap().name, "backup");

        // reset_all clears local usage windows.
        manager.reset_all();
        assert_eq!(manager.status().available_profiles, 2);
        assert_eq!(manager.get_next_profile().unwrap().name, "primary");

        // Zero limit blocks indefinitely.
        manager.add_profile(
            AuthProfile::new("zero", "openai", "k3")
                .priority(-1)
                .rate_limit_rpm(0),
        );
        assert_eq!(manager.get_next_profile().unwrap().name, "primary");
        *now.lock().unwrap() += Duration::from_secs(120);
        assert_eq!(manager.get_next_profile().unwrap().name, "primary");
    }

    #[test]
    fn tpm_state_does_not_distort_wait_on_u64_overflow() {
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(10);
        let now = t0 + Duration::from_secs(20);

        let mut usage = ProfileUsage::default();
        usage.record_tokens(t0, u64::MAX);
        usage.record_tokens(t1, 200);

        // Even after t0 expires, 200 tokens from t1 still exceed limit=100,
        // so recovery must wait for t1 (60s - 10s = 50s), not t0 (60s - 20s = 40s).
        assert_eq!(
            usage.tpm_state(now, 100),
            LimitState::Wait(Duration::from_secs(50))
        );
    }

    #[test]
    fn unknown_profile_usage_recordings_are_ignored() {
        let mut manager = FailoverManager::default();
        manager.add_profile(AuthProfile::new("known", "openai", "k1").rate_limit_rpm(5));

        manager.record_request("typo");
        manager.record_tokens("typo", 500);
        assert!(manager.usage.is_empty());

        manager.record_request("known");
        assert!(manager.usage.contains_key("known"));
        assert!(!manager.usage.contains_key("typo"));
    }
}
