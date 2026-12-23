//! Repeats a failed call when that can help.

use std::future::Future;
use std::time::Duration;

use crate::error::LlmFailure;

const FIRST_BACKOFF: Duration = Duration::from_millis(500);
const MAX_BACKOFF: Duration = Duration::from_secs(8);
/// If the provider asks for a longer wait than this, the failure is returned
/// at once with its `retry_after`: retrying sooner cannot work, and blocking
/// for minutes is the caller's decision.
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);

/// Run `attempt`, and again up to `max_retries` times while it fails with a
/// retryable kind.
pub(super) async fn with_retries<T, F, Fut>(
    max_retries: u32,
    mut attempt: F,
) -> Result<T, LlmFailure>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, LlmFailure>>,
{
    let mut retries = 0;
    loop {
        let failure = match attempt().await {
            Ok(value) => return Ok(value),
            Err(failure) => failure,
        };
        if retries >= max_retries || !failure.kind.is_retryable() {
            return Err(failure);
        }
        let Some(wait) = delay(retries, failure.retry_after, random()) else {
            return Err(failure);
        };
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
            Some(backoff.min(MAX_BACKOFF).mul_f64(0.5 + 0.5 * random))
        }
    }
}

/// A random number in `0.0..=1.0`, good enough for jitter.
fn random() -> f64 {
    let (high, _) = uuid::Uuid::new_v4().as_u64_pair();
    f64::from((high >> 32) as u32) / f64::from(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
