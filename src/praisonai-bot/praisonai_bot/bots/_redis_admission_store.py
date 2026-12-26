"""Redis store for ``gateway.admission.store``: one budget for all hosts (#7061)."""

from __future__ import annotations

from typing import Any, Optional

# Atomic fixed window. KEYS[1]=counter; ARGV[1]=window_ms. Returns {count, ttl_ms}.
# A counter without a TTL would block its user forever, so the TTL is repaired.
_HIT_LUA = """
local c = redis.call('INCR', KEYS[1])
if c == 1 or redis.call('PTTL', KEYS[1]) < 0 then
  redis.call('PEXPIRE', KEYS[1], ARGV[1])
end
return {c, redis.call('PTTL', KEYS[1])}
"""


class RedisAdmissionStore:
    """Per-identity request counts shared by every gateway replica.

    Drop-in for ``DeliveryControlStore.rate_window_hit``. Redis errors propagate:
    the admission gate rejects the turn instead of falling back to local counts.

    Args:
        client: Synchronous ``redis.Redis``-like client.
        prefix: Prefix of every key this store writes.
    """

    def __init__(self, client: Any, prefix: str = "praison:admission:") -> None:
        self._client = client
        self._prefix = prefix

    def rate_window_hit(
        self,
        scope: str,
        identity: str,
        *,
        now: float,
        max_requests: int,
        window_seconds: float,
    ) -> Optional[float]:
        """Count one request; return ``None`` if allowed, else seconds to wait.

        ``now`` is ignored: the TTL of the Redis key is the clock, so replicas
        with different clocks agree on when the window ends.
        """
        count, ttl_ms = self._client.eval(
            _HIT_LUA,
            1,
            f"{self._prefix}{scope}:{identity}",
            max(1, int(window_seconds * 1000)),
        )
        if int(count) > max_requests:
            return max(0.0, int(ttl_ms) / 1000.0)
        return None


__all__ = ["RedisAdmissionStore"]
