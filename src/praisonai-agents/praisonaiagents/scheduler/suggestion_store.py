"""
Suggestion store — consent-first proposals for proactive automations.

This module provides a thread-safe, atomic JSON-backed store for
pending automation suggestions.  The framework may *propose* an
automation (e.g., after detecting a recurring manual ask), but it
only becomes a real scheduled job when the user explicitly accepts it.

**"Nothing is ever auto-created."**

The store enforces:

* **Max-pending cap** (default 20) — prevents flooding.
* **Dedup window** (24 h) — the same blueprint+slots won't be
  suggested twice within the window.
* **Dismissal latch** — once dismissed by a principal, the same
  blueprint+slots won't be suggested again to that principal.
* **Atomic writes** — write to temp file, then replace.

Storage location: ``~/.praisonai/suggestions.json``

Usage::

    from praisonaiagents.scheduler.suggestion_store import SuggestionStore, Suggestion

    store = SuggestionStore()
    store.add(Suggestion(
        id="sug_abc123",
        blueprint_name="morning-brief",
        slots={"hour": 8, "weekdays": "mon-fri"},
        reason="Daily request pattern detected",
    ))
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, asdict, field, fields
from typing import Any, Callable, Dict, List, Optional

from praisonaiagents._logging import get_logger

logger = get_logger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

MAX_PENDING_CAP: int = 20
"""Maximum number of pending (undismissed, unaccepted) suggestions."""

DEDUP_WINDOW_SEC: float = 3600 * 24
"""Dedup window: don't suggest the same thing twice within 24 hours."""

DEFAULT_TTL_SEC: float = 3600 * 24 * 3
"""Default TTL for a suggestion (3 days).  Expired suggestions are
pruned from the pending list."""


def _normalize_slots(value: Any) -> Any:
    """Normalize slot payloads so tuples and lists compare equal after JSON round-trips."""
    if isinstance(value, dict):
        return {k: _normalize_slots(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_slots(v) for v in value]
    return value


# ── Suggestion dataclass ─────────────────────────────────────────────────────


@dataclass
class Suggestion:
    """A proposed automation that the user has not yet acted on.

    Only becomes a real schedule job when the user accepts it via
    :meth:`SuggestionStore.accept`.
    """

    id: str
    """Unique suggestion identifier (e.g. ``"sug_<random>"``)."""

    blueprint_name: str
    """Which blueprint triggered this suggestion."""

    slots: Dict[str, Any] = field(default_factory=dict)
    """Filled-in slot values for the blueprint."""

    deliver: str = ""
    """Suggested delivery target."""

    reason: str = ""
    """Human-readable explanation of why this was suggested."""

    created_at: float = field(default_factory=time.time)
    """Unix timestamp when the suggestion was created."""

    expires_at: float = 0.0
    """Unix timestamp after which the suggestion auto-expires.
    ``0`` means no expiry."""

    dismissed: bool = False
    """True if the user explicitly dismissed this suggestion."""

    accepted: bool = False
    """True if the user accepted this suggestion (job has been created)."""

    principal: Optional[str] = None
    """Resolved canonical identity of the owner (from the gateway's
    identity resolver). ``None`` means the suggestion is global /
    single-tenant — preserving pre-scoping behaviour."""


# ── Suggestion store ─────────────────────────────────────────────────────────


class SuggestionStore:
    """Atomic JSON-backed store for pending automation suggestions.

    Suggestions are persisted to ``~/.praisonai/suggestions.json``. Each
    change reads the newest saved state, applies the change and writes the
    file atomically, all under a lock across threads and processes.
    """

    def __init__(self, path: Optional[str] = None):
        if path is None:
            from praisonaiagents.paths import get_data_dir
            path = str(get_data_dir() / "suggestions.json")
        self._path = path
        self._lock = threading.RLock()
        self._suggestions: Dict[str, Suggestion] = {}
        self._load()

    # -- persistence -----------------------------------------------------------

    def _load(self) -> None:
        """Load existing suggestions from disk (best-effort)."""
        if not os.path.exists(self._path):
            self._suggestions = {}
            return
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                document = json.load(f)
            self._validate_document(document)
            self._suggestions = self._parse(document)
        except (ValueError, OSError) as e:
            logger.warning("Cannot read the suggestions in %s: %s", self._path, e)
            self._suggestions = {}

    @staticmethod
    def _validate_document(data: Any) -> None:
        if not isinstance(data, dict):
            raise ValueError("it does not hold a JSON object")

    @staticmethod
    def _parse(data: Dict[str, Any]) -> Dict[str, Suggestion]:
        """The valid suggestions in ``data``; fields of a newer version are ignored."""
        known = {f.name for f in fields(Suggestion)}
        found = {}
        for sid, entry in data.items():
            if isinstance(entry, dict) and {"id", "blueprint_name"} <= entry.keys():
                found[sid] = Suggestion(**{k: v for k, v in entry.items() if k in known})
        return found

    def _change(self, change: Callable[[], Any]) -> Any:
        """Apply ``change`` to the newest saved suggestions, save, return its result.

        Entries and fields that this version does not know are kept. A file
        that does not hold a JSON object is moved aside to ``<path>.*.corrupt``.
        """
        from ..utils.atomic_io import update_json

        def mutate(data: Any) -> Any:
            loaded = self._parse(data)
            self._suggestions = dict(loaded)
            result = change()
            for sid in loaded.keys() - self._suggestions.keys():
                del data[sid]
            for sid, suggestion in self._suggestions.items():
                data[sid] = {**data.get(sid, {}), **asdict(suggestion)}
            return result

        os.makedirs(os.path.dirname(os.path.abspath(self._path)), exist_ok=True)
        with self._lock:
            return update_json(
                self._path, mutate, validate=self._validate_document, indent=2, ensure_ascii=False,
            )

    # -- public API ------------------------------------------------------------

    def add(self, suggestion: Suggestion) -> bool:
        """Add a suggestion to the store.

        The pending cap and dedup window are evaluated *within the
        suggestion's ``principal``* so one gateway user's pending queue
        cannot exhaust the cap or collide with another's. A suggestion with
        ``principal=None`` is measured against the global pool (pre-scoping
        single-tenant behaviour).

        Returns:
            ``True`` if the suggestion was added, ``False`` if it was
            rejected due to the (per-principal) dismissal latch, pending cap,
            or dedup window.
        """
        def change() -> bool:
            now = time.time()

            owner = suggestion.principal or None
            target_slots = _normalize_slots(suggestion.slots or {})

            # Dismissal latch: once a principal dismisses a blueprint+slots
            # suggestion, do not re-suggest the same automation to that
            # principal (persists across restarts, dedup windows, and expiry).
            for existing in self._suggestions.values():
                if (
                    existing.dismissed
                    and (existing.principal or None) == owner
                    and existing.blueprint_name == suggestion.blueprint_name
                    and _normalize_slots(existing.slots or {}) == target_slots
                ):
                    return False

            # Only count active (non-dismissed, non-accepted, non-expired)
            # suggestions toward the cap and dedup window. Scope both to the
            # incoming suggestion's owner so one tenant's pending queue cannot
            # exhaust the cap (or its dedup window collide) for another —
            # ``principal is None`` keeps the pre-scoping global pool.
            active = [
                s for s in self._suggestions.values()
                if not s.dismissed and not s.accepted
                and (s.expires_at == 0 or s.expires_at > now)
                and (owner is None or s.principal == owner)
            ]
            if len(active) >= MAX_PENDING_CAP:
                return False

            # Dedup check: same blueprint + same slots within the window
            for existing in active:
                if (
                    existing.blueprint_name == suggestion.blueprint_name
                    and _normalize_slots(existing.slots or {}) == target_slots
                    and (now - existing.created_at) < DEDUP_WINDOW_SEC
                ):
                    return False

            self._suggestions[suggestion.id] = suggestion
            return True

        return self._change(change)

    def get(self, suggestion_id: str) -> Optional[Suggestion]:
        """Return a suggestion by ID, or ``None``."""
        with self._lock:
            self._load()
            return self._suggestions.get(suggestion_id)

    def list_pending(self, principal: Optional[str] = None) -> List[Suggestion]:
        """Return all undismissed, unaccepted, non-expired suggestions.

        Args:
            principal: When provided, only suggestions owned by this
                resolved identity are returned (multi-user isolation).
                ``None`` returns everything — the pre-scoping global
                behaviour used by single-tenant deployments.
        """
        now = time.time()
        with self._lock:
            self._load()
            return [
                s for s in self._suggestions.values()
                if not s.dismissed and not s.accepted
                and (s.expires_at == 0 or s.expires_at > now)
                and (principal is None or s.principal == principal)
            ]

    def _mark(self, suggestion_id: str, principal: Optional[str], flag: str) -> bool:
        """Set ``flag`` on a suggestion; False if it is missing or belongs to someone else."""
        def change() -> bool:
            s = self._suggestions.get(suggestion_id)
            if s is None or (principal is not None and s.principal != principal):
                return False
            setattr(s, flag, True)
            return True

        return self._change(change)

    def accept(self, suggestion_id: str, principal: Optional[str] = None) -> bool:
        """Mark a suggestion as accepted.

        Args:
            suggestion_id: The suggestion to accept.
            principal: When provided, the call is refused (returns
                ``False``) unless the suggestion is owned by this
                identity — preventing one user from accepting another's.
                ``None`` skips the ownership check (global behaviour).

        Returns:
            ``False`` if the suggestion was not found or is owned by a
            different principal.
        """
        return self._mark(suggestion_id, principal, "accepted")

    def dismiss(self, suggestion_id: str, principal: Optional[str] = None) -> bool:
        """Mark a suggestion as dismissed (user declined).

        Args:
            suggestion_id: The suggestion to dismiss.
            principal: When provided, the call is refused (returns
                ``False``) unless the suggestion is owned by this
                identity. ``None`` skips the ownership check.

        Returns:
            ``False`` if the suggestion was not found or is owned by a
            different principal.
        """
        return self._mark(suggestion_id, principal, "dismissed")

    def prune_expired(self) -> int:
        """Remove expired unhandled suggestions.  Returns count of pruned entries.

        Dismissed suggestions are retained as tombstones so they continue to
        suppress re-proposing the same automation after expiry.
        """
        def change() -> int:
            now = time.time()
            before = len(self._suggestions)
            self._suggestions = {
                sid: s for sid, s in self._suggestions.items()
                if s.dismissed or s.expires_at == 0 or s.expires_at > now
            }
            return before - len(self._suggestions)

        return self._change(change)
