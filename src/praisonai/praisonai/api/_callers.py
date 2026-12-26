"""Named callers of the agent invoke API, read from ``PRAISONAI_CALL_CALLERS``.

The variable holds JSON and names the variables that hold the keys, never a key::

    {"n8n": {"key_env": "N8N_KEY", "agents": ["support"], "rate_per_minute": 60}}

``agents`` is required (``["*"]`` for every agent), ``rate_per_minute`` optional.
"""

import hashlib
import json
import math
import os
import threading
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from praisonai._errors import _WrapperError

_FIELDS = frozenset({"key_env", "agents", "rate_per_minute"})


class CallerConfigError(_WrapperError, ValueError):
    """``PRAISONAI_CALL_CALLERS`` is invalid. The text names the caller, never its key."""


@dataclass(frozen=True)
class Caller:
    """A named caller, the agents it may use and its invokes per minute."""

    name: str
    agents: Tuple[str, ...]
    rate_per_minute: Optional[int] = None

    def may_use(self, agent_id: str) -> bool:
        return "*" in self.agents or agent_id in self.agents

    def session_id(self, client_id: str) -> str:
        """This caller's own id for a client's session id.

        A digest, since conversation stores limit the length and characters of an id.
        """
        digest = hashlib.sha256(json.dumps([self.name, client_id]).encode()).hexdigest()
        return f"caller-{digest}"


def load_callers(shared_token: Optional[str]) -> Dict[str, Caller]:
    """Live-read the configured callers by key; one bad entry rejects them all."""
    raw = os.getenv("PRAISONAI_CALL_CALLERS", "")
    if not raw.strip():
        return {}
    try:
        config = json.loads(raw)
    except ValueError:
        raise CallerConfigError("PRAISONAI_CALL_CALLERS is not valid JSON") from None
    if not isinstance(config, dict):
        raise CallerConfigError("PRAISONAI_CALL_CALLERS must be a JSON object of callers")
    callers: Dict[str, Caller] = {}
    for name, entry in config.items():
        key, caller = _parse_caller(name, entry)
        if key == shared_token or key in callers:
            raise _invalid(name, "its key is also the shared token or another caller's key")
        callers[key] = caller
    return callers


def _invalid(name: str, reason: str) -> CallerConfigError:
    return CallerConfigError(f"PRAISONAI_CALL_CALLERS: caller {name!r} is invalid: {reason}")


def _parse_caller(name: str, entry: Any) -> Tuple[str, Caller]:
    # Never quote a value or field: a key may have been pasted there by mistake.
    if not name.strip():
        raise _invalid(name, "the name is empty")
    if not isinstance(entry, dict) or not _FIELDS.issuperset(entry):
        raise _invalid(name, f"expected an object with only {sorted(_FIELDS)}")
    agents = entry.get("agents")
    if not isinstance(agents, list) or not all(isinstance(a, str) and a for a in agents):
        raise _invalid(name, "'agents' must be a list of agent ids, or [\"*\"] for every agent")
    rate = entry.get("rate_per_minute")
    if rate is not None and (type(rate) is not int or rate < 1):
        raise _invalid(name, "'rate_per_minute' must be a whole number of at least 1")
    key_env = entry.get("key_env")
    key = os.getenv(key_env, "") if isinstance(key_env, str) else ""
    if not key.strip():
        raise _invalid(name, "'key_env' must name a variable that holds its key")
    return key, Caller(name, tuple(agents), rate)


# Caller name -> (rate, limiter). Kept across requests, per process.
_limiters: Dict[str, Tuple[int, Any]] = {}
_limiters_lock = threading.Lock()


def seconds_to_wait(caller: Caller) -> Optional[int]:
    """Count one invoke; None when it may run, else the seconds until the next."""
    rate = caller.rate_per_minute
    if rate is None:
        return None
    with _limiters_lock:
        known_rate, limiter = _limiters.get(caller.name, (None, None))
        if known_rate != rate:
            from praisonai_bot.gateway.rate_limiter import AuthRateLimiter

            limiter = AuthRateLimiter(max_attempts=rate, window_seconds=60, lockout_seconds=60)
            _limiters[caller.name] = (rate, limiter)
    if limiter.allow("invoke", caller.name):
        return None
    return max(1, math.ceil(limiter.time_until_allowed("invoke", caller.name)))
