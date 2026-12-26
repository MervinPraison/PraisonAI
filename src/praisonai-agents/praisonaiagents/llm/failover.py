"""
Model Failover for PraisonAI Agents.

Provides auth profile management and automatic failover between
LLM providers when rate limits or errors occur.

This module is lightweight and protocol-driven.
Heavy implementations live in the praisonai wrapper.
"""

from __future__ import annotations

from praisonaiagents._logging import get_logger
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    runtime_checkable,
)

if TYPE_CHECKING:
    from .quota import QuotaCoordinatorProtocol

logger = get_logger(__name__)

class ProviderStatus(str, Enum):
    """Status of an LLM provider."""
    
    AVAILABLE = "available"
    RATE_LIMITED = "rate_limited"
    ERROR = "error"
    DISABLED = "disabled"

@dataclass
class AuthProfile:
    """Authentication profile for an LLM provider.
    
    Attributes:
        name: Profile name for identification
        provider: Provider name (openai, anthropic, google, etc.)
        api_key: API key for authentication
        base_url: Optional base URL override
        model: Default model for this profile
        priority: Priority for failover (lower = higher priority)
        rate_limit_rpm: Requests per minute limit
        rate_limit_tpm: Tokens per minute limit
        status: Current status
        last_error: Last error message
        last_error_time: Timestamp of last error
        cooldown_until: Timestamp until which this profile is in cooldown
        metadata: Additional provider-specific configuration
    """
    
    name: str
    provider: str
    api_key: str
    base_url: Optional[str] = None
    model: Optional[str] = None
    priority: int = 0
    rate_limit_rpm: Optional[int] = None
    rate_limit_tpm: Optional[int] = None
    status: ProviderStatus = ProviderStatus.AVAILABLE
    last_error: Optional[str] = None
    last_error_time: Optional[float] = None
    cooldown_until: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (hides sensitive data)."""
        return {
            "name": self.name,
            "provider": self.provider,
            "api_key": "***" + self.api_key[-4:] if self.api_key else None,
            "base_url": self.base_url,
            "model": self.model,
            "priority": self.priority,
            "rate_limit_rpm": self.rate_limit_rpm,
            "rate_limit_tpm": self.rate_limit_tpm,
            "status": self.status.value,
            "last_error": self.last_error,
            "last_error_time": self.last_error_time,
            "cooldown_until": self.cooldown_until,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AuthProfile":
        """Create from dictionary."""
        status = data.get("status", "available")
        try:
            status = ProviderStatus(status)
        except ValueError:
            status = ProviderStatus.AVAILABLE
        
        return cls(
            name=data.get("name", "default"),
            provider=data.get("provider", "openai"),
            api_key=data.get("api_key", ""),
            base_url=data.get("base_url"),
            model=data.get("model"),
            priority=data.get("priority", 0),
            rate_limit_rpm=data.get("rate_limit_rpm"),
            rate_limit_tpm=data.get("rate_limit_tpm"),
            status=status,
            last_error=data.get("last_error"),
            last_error_time=data.get("last_error_time"),
            cooldown_until=data.get("cooldown_until"),
            metadata=data.get("metadata", {}),
        )
    
    @property
    def credential_id(self) -> str:
        """Stable, non-secret identity for cross-replica quota coordination.

        The coordinator keys benches by the *credential*, not the profile
        label. ``name`` is a local display label: two replicas may name the
        same key differently (breaking cooldown propagation) or reuse a name
        like ``"default"`` for different keys (benching an unrelated key).
        Derive a deterministic id from the fields that identify the credential
        (provider, api_key, base_url) using a short salted hash so the real key
        is never exposed. Falls back to ``name`` when no api_key is present.
        """
        if not self.api_key:
            return self.name
        import hashlib

        digest = hashlib.sha256(
            f"{self.provider}\x00{self.base_url or ''}\x00{self.api_key}".encode(
                "utf-8", "ignore"
            )
        ).hexdigest()[:16]
        return f"{self.provider}:{digest}"

    @property
    def is_available(self) -> bool:
        """Check if this profile is currently available."""
        if self.status == ProviderStatus.DISABLED:
            return False
        if self.cooldown_until and time.time() < self.cooldown_until:
            return False
        return True
    
    def mark_rate_limited(self, cooldown_seconds: float = 60.0) -> None:
        """Mark this profile as rate limited."""
        self.status = ProviderStatus.RATE_LIMITED
        self.cooldown_until = time.time() + cooldown_seconds
        self.last_error = "Rate limited"
        self.last_error_time = time.time()
    
    def mark_error(self, error: str, cooldown_seconds: float = 30.0) -> None:
        """Mark this profile as having an error."""
        self.status = ProviderStatus.ERROR
        self.cooldown_until = time.time() + cooldown_seconds
        self.last_error = error
        self.last_error_time = time.time()
    
    def reset(self) -> None:
        """Reset this profile to available status."""
        self.status = ProviderStatus.AVAILABLE
        self.cooldown_until = None
        self.last_error = None
        self.last_error_time = None

@dataclass
class FailoverConfig:
    """Configuration for failover behavior.
    
    Attributes:
        max_retries: Maximum retry attempts per request
        retry_delay: Base delay between retries (seconds)
        exponential_backoff: Whether to use exponential backoff
        max_retry_delay: Maximum retry delay (seconds)
        cooldown_on_rate_limit: Cooldown duration for rate limits (seconds)
        cooldown_on_error: Cooldown duration for errors (seconds)
        rotate_on_success: Whether to rotate profiles on success
    """
    
    max_retries: int = 3
    retry_delay: float = 1.0
    exponential_backoff: bool = True
    max_retry_delay: float = 60.0
    cooldown_on_rate_limit: float = 60.0
    cooldown_on_error: float = 30.0
    rotate_on_success: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "max_retries": self.max_retries,
            "retry_delay": self.retry_delay,
            "exponential_backoff": self.exponential_backoff,
            "max_retry_delay": self.max_retry_delay,
            "cooldown_on_rate_limit": self.cooldown_on_rate_limit,
            "cooldown_on_error": self.cooldown_on_error,
            "rotate_on_success": self.rotate_on_success,
        }

class FailoverManager:
    """Manages failover between multiple LLM auth profiles.
    
    Provides automatic failover when rate limits or errors occur,
    with configurable retry behavior and cooldown periods.
    
    Example:
        manager = FailoverManager()
        manager.add_profile(AuthProfile(
            name="openai-primary",
            provider="openai",
            api_key="sk-...",
            priority=0,
        ))
        manager.add_profile(AuthProfile(
            name="openai-backup",
            provider="openai",
            api_key="sk-...",
            priority=1,
        ))
        
        # Get next available profile
        profile = manager.get_next_profile()
        
        # On failure
        manager.mark_failure(profile, "Rate limit exceeded")
        
        # Get next profile (will return backup)
        profile = manager.get_next_profile()
    """
    
    def __init__(
        self,
        config: Optional[FailoverConfig] = None,
        coordinator: Optional["QuotaCoordinatorProtocol"] = None,
    ):
        """Initialize the failover manager.
        
        Args:
            config: Failover configuration
            coordinator: Optional shared quota coordinator. When supplied
                (e.g. a Redis-backed one wired by the gateway), credential
                benches/cooldowns are coordinated fleet-wide so a key benched
                by any replica is skipped by all replicas. Defaults to an
                in-memory local coordinator, keeping single-replica behaviour
                exactly as before with no new dependency and no hot-path cost.
        """
        self.config = config or FailoverConfig()
        if coordinator is None:
            from .quota import LocalQuotaCoordinator
            coordinator = LocalQuotaCoordinator()
        self._coordinator: "QuotaCoordinatorProtocol" = coordinator
        self._profiles: List[AuthProfile] = []
        self._current_index: int = 0
        self._on_failover_callbacks: List[Callable[[AuthProfile, AuthProfile], None]] = []
        # Re-entrant lock: FailoverManager is a shared credential pool by design
        # (one instance across many concurrent Agent/LLM instances), so every
        # read/mutation of _profiles and each AuthProfile status transition must
        # be synchronized. RLock allows methods like mark_failure to call
        # get_next_profile while already holding the lock.
        self._lock = threading.RLock()

    def __deepcopy__(self, memo):
        """One shared pool: copies of an Agent or LLM keep this manager and its profiles."""
        memo[id(self)] = self
        for profile in self.list_profiles():
            memo[id(profile)] = profile
        return self
    
    def add_profile(self, profile: AuthProfile) -> None:
        """Add an auth profile.
        
        Args:
            profile: The profile to add
        """
        with self._lock:
            self._profiles.append(profile)
            self._profiles.sort(key=lambda p: p.priority)
    
    def remove_profile(self, name: str) -> bool:
        """Remove a profile by name.
        
        Args:
            name: Profile name to remove
            
        Returns:
            True if removed, False if not found
        """
        with self._lock:
            for i, profile in enumerate(self._profiles):
                if profile.name == name:
                    self._profiles.pop(i)
                    return True
            return False
    
    def get_profile(self, name: str) -> Optional[AuthProfile]:
        """Get a profile by name.
        
        Args:
            name: Profile name
            
        Returns:
            The profile or None if not found
        """
        with self._lock:
            for profile in self._profiles:
                if profile.name == name:
                    return profile
            return None
    
    def list_profiles(self) -> List[AuthProfile]:
        """List all profiles.
        
        Returns:
            List of all profiles
        """
        with self._lock:
            return list(self._profiles)
    
    def _sync_bench_from_coordinator(
        self, profile: AuthProfile, now: Optional[float] = None
    ) -> None:
        """Apply a fleet-wide bench from the coordinator onto a local profile.

        If another replica benched this credential, reflect its cooldown here
        so this replica skips it too. Fail-open: never raise into failover.
        Callers already hold ``self._lock``.
        """
        try:
            until = self._coordinator.benched_until(profile.credential_id, now=now)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(
                f"Quota coordinator lookup failed for '{profile.name}': {e}; "
                f"using local cooldown state"
            )
            return
        if until is not None and (
            profile.cooldown_until is None or until > profile.cooldown_until
        ):
            if profile.status == ProviderStatus.AVAILABLE:
                profile.status = ProviderStatus.RATE_LIMITED
            profile.cooldown_until = until

    def get_next_profile(self, usable: Optional[Callable[[AuthProfile], bool]] = None) -> Optional[AuthProfile]:
        """Get the next available profile.
        
        Returns profiles in priority order, skipping those that are
        rate limited or in cooldown.
        
        Args:
            usable: Only profiles for which this returns True are considered
        
        Returns:
            The next available profile, or None if all are unavailable
        """
        with self._lock:
            if not self._profiles:
                return None
            
            # First, sync fleet-wide benches, then check if any cooldowns have expired.
            current_time = time.time()
            for profile in self._profiles:
                self._sync_bench_from_coordinator(profile, now=current_time)
                if profile.cooldown_until and current_time >= profile.cooldown_until:
                    profile.reset()
            
            # Find available profiles (already priority-sorted by add_profile).
            profiles = [p for p in self._profiles if usable is None or usable(p)]
            available = [p for p in profiles if p.is_available]
            if available:
                if self.config.rotate_on_success:
                    # Round-robin among the current highest-priority tier only,
                    # so equal-priority credentials configured to spread load
                    # actually share traffic instead of one absorbing all of it.
                    top_priority = available[0].priority
                    tier = [p for p in available if p.priority == top_priority]
                    return tier[self._current_index % len(tier)]
                return available[0]
            
            # If none available, return the one with shortest remaining cooldown
            available_profiles = [p for p in profiles if p.status != ProviderStatus.DISABLED]
            if available_profiles:
                return min(
                    available_profiles,
                    key=lambda p: p.cooldown_until or 0
                )
            
            return None
    
    def mark_failure(
        self,
        profile: AuthProfile,
        error: str,
        is_rate_limit: bool = False,
    ) -> None:
        """Mark a profile as failed.
        
        Args:
            profile: The profile that failed
            error: Error message
            is_rate_limit: Whether this is a rate limit error
        """
        with self._lock:
            if is_rate_limit:
                profile.mark_rate_limited(self.config.cooldown_on_rate_limit)
                logger.warning(
                    f"Profile '{profile.name}' rate limited, "
                    f"cooldown for {self.config.cooldown_on_rate_limit}s"
                )
                reason = "rate_limit"
            else:
                profile.mark_error(error, self.config.cooldown_on_error)
                logger.warning(
                    f"Profile '{profile.name}' error: {error}, "
                    f"cooldown for {self.config.cooldown_on_error}s"
                )
                reason = "error"

            # Share the bench fleet-wide so other replicas skip this key too.
            # Fail-open: a coordinator hiccup must never wedge failover.
            if profile.cooldown_until is not None:
                try:
                    self._coordinator.bench(
                        profile.credential_id,
                        until=profile.cooldown_until,
                        reason=reason,
                    )
                except Exception as e:  # pragma: no cover - defensive
                    logger.warning(
                        f"Quota coordinator bench failed for '{profile.name}': {e}; "
                        f"falling back to local cooldown only"
                    )
            
            # Resolve the target profile and snapshot callbacks while holding
            # the lock, but invoke them AFTER releasing it. User callbacks may
            # block or acquire external locks; running them under our shared
            # credential-pool lock would stall every concurrent agent and risks
            # lock-ordering deadlocks.
            next_profile = self.get_next_profile()
            callbacks = (
                list(self._on_failover_callbacks)
                if next_profile and next_profile != profile
                else []
            )

        for callback in callbacks:
            try:
                callback(profile, next_profile)
            except Exception as e:
                logger.error(f"Failover callback error: {e}")
    
    def mark_success(self, profile: AuthProfile) -> None:
        """Mark a profile as successful.
        
        Args:
            profile: The profile that succeeded
        """
        with self._lock:
            # Advance the round-robin cursor so the next get_next_profile()
            # hands work to a different equal-priority credential.
            if self.config.rotate_on_success:
                self._current_index += 1
            if profile.status != ProviderStatus.AVAILABLE:
                # Snapshot the cooldown this success is recovering from BEFORE
                # resetting, so we can avoid clobbering a newer fleet-wide bench.
                recovered_from = profile.cooldown_until
                profile.reset()
                logger.info(f"Profile '{profile.name}' recovered")
                cred_id = profile.credential_id
                try:
                    # A concurrent/other-replica failure may have benched this
                    # credential with a LATER expiry than the cooldown this
                    # (possibly stale, already in-flight) success is recovering
                    # from. Clearing unconditionally would resume a credential
                    # that is still rate-limited. Only clear when the shared
                    # bench is not newer than what we recovered from.
                    shared_until = self._coordinator.benched_until(cred_id)
                    if (
                        shared_until is None
                        or recovered_from is None
                        or shared_until <= recovered_from
                    ):
                        self._coordinator.clear(cred_id)
                except Exception as e:  # pragma: no cover - defensive
                    logger.warning(
                        f"Quota coordinator clear failed for '{profile.name}': {e}"
                    )
    
    def on_failover(
        self,
        callback: Callable[[AuthProfile, AuthProfile], None],
    ) -> None:
        """Register a callback for failover events.
        
        Args:
            callback: Function called with (failed_profile, new_profile)
        """
        with self._lock:
            self._on_failover_callbacks.append(callback)
    
    def get_retry_delay(self, attempt: int) -> float:
        """Calculate retry delay for an attempt.
        
        Args:
            attempt: Attempt number (0-indexed)
            
        Returns:
            Delay in seconds
        """
        if self.config.exponential_backoff:
            delay = self.config.retry_delay * (2 ** attempt)
        else:
            delay = self.config.retry_delay
        
        return min(delay, self.config.max_retry_delay)
    
    def status(self) -> Dict[str, Any]:
        """Get failover manager status.
        
        Returns:
            Status information
        """
        with self._lock:
            available = sum(1 for p in self._profiles if p.is_available)
            return {
                "total_profiles": len(self._profiles),
                "available_profiles": available,
                "profiles": [p.to_dict() for p in self._profiles],
                "config": self.config.to_dict(),
            }
    
    def reset_all(self) -> None:
        """Reset all profiles to available status.

        Clears both the local profile state and any retained coordinator
        benches. Without clearing the coordinator, a subsequent
        ``get_next_profile()`` would re-apply the old cooldown via
        ``_sync_bench_from_coordinator()`` and silently undo the reset.

        ``reset_all()`` is a deliberate, operator-initiated override that
        forces every credential back to AVAILABLE, so the coordinator bench is
        cleared unconditionally — unlike ``mark_success()``, which only
        recovers from a specific known cooldown and must not clobber a newer
        concurrent bench. On a shared coordinator this therefore also clears
        benches other replicas may have recorded; that is intended for an
        explicit reset.

        Fail-open with best-effort durability: a coordinator hiccup must never
        wedge the local reset, but a single transient ``clear()`` failure must
        not silently undo the reset either (the stale bench would be re-imported
        on the next ``get_next_profile()``). We therefore verify the clear and
        retry once before giving up and warning.
        """
        with self._lock:
            for profile in self._profiles:
                profile.reset()
                cred_id = profile.credential_id
                for attempt in range(2):
                    try:
                        self._coordinator.clear(cred_id)
                        if self._coordinator.benched_until(cred_id) is None:
                            break
                    except Exception as e:  # pragma: no cover - defensive
                        if attempt == 0:
                            continue
                        logger.warning(
                            f"Quota coordinator clear failed for '{profile.name}': {e}; "
                            f"local reset applied but shared bench may persist"
                        )


def manager_from_auth_profiles(profiles: Optional[List[Dict[str, Any]]]) -> Optional[FailoverManager]:
    """Build a FailoverManager from ``LLMConfig.auth_profiles`` dicts.

    ``api_key`` goes through ``resolve_secret`` (plaintext, ``${ENV}``, secret
    ref); a missing, empty or masked key raises ``ValueError`` without the key.
    """
    if not profiles:
        return None
    from ..secrets import resolve_secret

    manager = FailoverManager()
    for index, entry in enumerate(profiles, start=1):
        if not isinstance(entry, dict):
            raise TypeError(f"auth profile {index} must be a dict, got {type(entry).__name__}")
        data = dict(entry)
        data["provider"] = data.get("provider") or "openai"
        data["name"] = data.get("name") or f"{data['provider']}-{index}"
        resolution = resolve_secret(data.get("api_key") or "")
        if not resolution.available or not resolution.value or resolution.value.startswith("***"):
            raise ValueError(f"Cannot resolve auth profile api_key ({resolution.detail or f'profile {index}'})")
        data["api_key"] = resolution.value
        manager.add_profile(AuthProfile.from_dict(data))
    return manager


@runtime_checkable
class FailoverProtocol(Protocol):
    """Deprecated structural protocol for failover managers.

    Retained only for backward compatibility with code that imports the deep
    path ``praisonaiagents.llm.failover.FailoverProtocol`` or uses it for
    ``isinstance`` checks. ``FailoverManager`` already satisfies this shape.
    Prefer the public ``LLMFailoverProtocol`` (exported from
    ``praisonaiagents.llm``) for new code.
    """

    def get_next_profile(self) -> Optional[AuthProfile]:
        """Get the next available profile."""
        ...

    def mark_failure(self, profile: AuthProfile, error: str) -> None:
        """Mark a profile as failed."""
        ...

    def mark_success(self, profile: AuthProfile) -> None:
        """Mark a profile as successful."""
        ...
