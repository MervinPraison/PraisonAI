//! Repeats a failed call when that can help.

use std::future::Future;
use std::time::{Duration, Instant};

use crate::error::LlmFailure;

/// Retries after the first attempt, unless configured.
pub(crate) const DEFAULT_MAX_RETRIES: u32 = 2;

const FIRST_BACKOFF: Duration = Duration::from_millis(500);
const MAX_BACKOFF: Duration = Duration::from_secs(8);
/// If the provider asks for a longer wait than this, the failure is returned
/// at once with its `retry_after`: retrying sooner cannot work, and blocking
/// for minutes is the caller's decision.
pub(crate) const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);

/// Longest time spent on a call with its retries, unless one attempt alone may
/// take longer. Without it a silent server would hold a caller for
/// `max_retries + 1` full timeouts.
const TOTAL_TIME: Duration = Duration::from_secs(600);

/// Run `attempt`, and again up to `max_retries` times while it fails with a
/// retryable kind, the provider did not say that this is of no use, and there is
/// time left.
///
/// Each attempt is given its time limit: `timeout`, or what is left of the
/// total if that is less.
pub(crate) async fn with_retries<T, F, Fut>(
    max_retries: u32,
    timeout: Duration,
    attempt: F,
) -> Result<T, LlmFailure>
where
    F: FnMut(Duration) -> Fut,
    Fut: Future<Output = Result<T, LlmFailure>>,
{
    retry_within(TOTAL_TIME.max(timeout), max_retries, timeout, attempt).await
}

async fn retry_within<T, F, Fut>(
    total: Duration,
    max_retries: u32,
    timeout: Duration,
    mut attempt: F,
) -> Result<T, LlmFailure>
where
    F: FnMut(Duration) -> Fut,
    Fut: Future<Output = Result<T, LlmFailure>>,
{
    let started = Instant::now();
    let mut retries = 0;
    loop {
        let limit = match retries {
            0 => timeout,
            _ => timeout.min(total.saturating_sub(started.elapsed())),
        };
        let failure = match attempt(limit).await {
            Ok(value) => return Ok(value),
            Err(failure) => failure,
        };
        if retries >= max_retries || !failure.is_retryable() {
            return Err(failure);
        }
        let Some(wait) = delay(retries, failure.retry_after, random()) else {
            return Err(failure);
        };
        if started.elapsed().saturating_add(wait) >= total {
            return Err(failure);
        }
        retries += 1;
        tracing::warn!(
            kind = ?failure.kind,
            status = ?failure.status,
            request_id = ?failure.request_id,
            "model call failed, retry {retries} of {max_retries} in {wait:?}"
        );
        tokio::time::sleep(wait).await;
    }
}

/// How long to wait before retry number `retries` (from 0), or `None` if the
/// provider asked for too long a wait. `random` is in `0.0..=1.0`.
fn delay(retries: u32, retry_after: Option<Duration>, random: f64) -> Option<Duration> {
    match retry_after {
        Some(wait) if wait > MAX_RETRY_AFTER => None,
        // Never earlier than asked, and spread out so that callers limited
        // together do not all return together.
        Some(wait) if !wait.is_zero() => Some(wait.mul_f64(1.0 + 0.1 * random)),
        _ => {
            let backoff = FIRST_BACKOFF.saturating_mul(1 << retries.min(10));
            Some(spread(backoff.min(MAX_BACKOFF), random))
        }
    }
}

/// `wait` shortened by up to half, at random, so that callers that failed
/// together do not all return together.
pub(crate) fn jittered(wait: Duration) -> Duration {
    spread(wait, random())
}

fn spread(wait: Duration, random: f64) -> Duration {
    wait.mul_f64(0.5 + 0.5 * random)
}

/// A random number in `0.0..=1.0`, good enough for jitter.
fn random() -> f64 {
    let (high, _) = uuid::Uuid::new_v4().as_u64_pair();
    f64::from((high >> 32) as u32) / f64::from(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::LlmErrorKind;

    #[test]
    fn backoff_grows_to_a_cap_and_retry_after_wins() {
        let ms = |retries, after: Option<u64>, random| {
            delay(retries, after.map(Duration::from_millis), random).map(|d| d.as_millis())
        };
        assert_eq!(ms(0, None, 0.0), Some(250));
        assert_eq!(ms(0, None, 1.0), Some(500));
        assert_eq!(ms(1, None, 1.0), Some(1000));
        assert_eq!(ms(u32::MAX, None, 1.0), Some(8000));
        assert_eq!(ms(0, Some(0), 0.0), Some(250));
        assert_eq!(ms(0, Some(3000), 0.0), Some(3000));
        assert_eq!(ms(0, Some(3000), 1.0), Some(3300));
        assert_eq!(ms(0, Some(60_001), 0.0), None);
        assert!((0.0..=1.0).contains(&random()));
    }

    /// Runs attempts that use up their whole limit, and returns their limits.
    async fn limits_of_silent_attempts(total: u64, timeout: u64) -> Vec<u64> {
        let mut limits = Vec::new();
        let result: Result<(), _> = retry_within(
            Duration::from_millis(total),
            5,
            Duration::from_millis(timeout),
            |limit| {
                limits.push(limit.as_millis() as u64);
                async move {
                    tokio::time::sleep(limit).await;
                    let mut failure = LlmFailure::new(LlmErrorKind::Timeout, "silent");
                    failure.retry_after = Some(Duration::from_millis(1));
                    Err(failure)
                }
            },
        )
        .await;
        assert_eq!(result.unwrap_err().kind, LlmErrorKind::Timeout);
        limits
    }

    #[tokio::test]
    async fn all_attempts_together_stay_within_the_total_time() {
        // As with the defaults: one attempt may use all of the time.
        assert!(crate::llm::LlmConfig::default().timeout >= TOTAL_TIME);
        assert_eq!(limits_of_silent_attempts(100, 100).await, [100]);

        let started = Instant::now();
        let limits = limits_of_silent_attempts(500, 200).await;
        assert!(started.elapsed() < Duration::from_millis(800));
        assert_eq!(limits[..2], [200, 200]);
        assert!(limits.len() == 3 && limits[2] < 100, "{limits:?}");

        // Short timeouts are still retried as often as configured.
        assert_eq!(limits_of_silent_attempts(10_000, 1).await, [1; 6]);
    }
}
