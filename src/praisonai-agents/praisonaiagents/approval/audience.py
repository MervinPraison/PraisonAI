"""Lineage-derived approval audience (adapter for :class:`ApprovalAudienceProtocol`).

The adapter does not own a session store. It walks two injected lookups so any
store (gateway session map, transcript store, scheduler) can supply lineage:

- ``parent_of(session_id)`` returns the session that spawned it, or ``None`` at
  the root;
- ``owners_of(session_id)`` returns the reviewer identities that currently own
  that session.

Fallback: if a parent lookup fails, the walk stops there and the sessions it
has already reached, always including the source session, still form the
audience. A failing owner lookup skips only that session.
"""

from __future__ import annotations

from typing import Callable, Iterable, List, Optional

from .._logging import get_logger
from .protocols import ApprovalAudience

logger = get_logger(__name__)

_MAX_LINEAGE_DEPTH = 32


class LineageAudienceAdapter:
    """Resolve an approval audience by walking session lineage to its root.

    Example::

        audience = LineageAudienceAdapter(
            parent_of=sessions.parent_of,
            owners_of=lambda sid: [sessions.lookup(sid)["user_id"]],
        )
        backend = GatewayApprovalBackend(audience=audience)
    """

    def __init__(
        self,
        parent_of: Callable[[str], Optional[str]],
        owners_of: Callable[[str], Iterable[str]],
    ) -> None:
        self._parent_of = parent_of
        self._owners_of = owners_of

    def _lineage(self, session_id: str) -> List[str]:
        chain = [session_id]
        while len(chain) < _MAX_LINEAGE_DEPTH:
            try:
                parent = self._parent_of(chain[-1])
            except Exception as exc:
                logger.warning("Lineage lookup failed at %s; using partial lineage: %s", chain[-1], exc)
                break
            if not parent or parent in chain:
                break
            chain.append(parent)
        return chain

    def resolve_audience(self, session_id: str, *, max_reviewers: int = 8) -> ApprovalAudience:
        reviewers: List[str] = []
        # Root (originating session) first so its owner is the primary.
        for sid in reversed(self._lineage(session_id)):
            try:
                owners = list(self._owners_of(sid) or ())
            except Exception as exc:
                logger.warning("Owner lookup failed for session %s: %s", sid, exc)
                continue
            for owner in owners:
                if owner and owner not in reviewers:
                    reviewers.append(owner)
            if len(reviewers) >= max_reviewers:
                break
        reviewers = reviewers[:max(0, max_reviewers)]
        return ApprovalAudience(reviewers=reviewers, primary=reviewers[0] if reviewers else None)

    def is_custody_current(self, session_id: str, reviewer: str) -> bool:
        # Re-resolve live: ownership may have changed since the request was raised.
        # Unbounded here; the bound applies when the audience is first chosen.
        audience = self.resolve_audience(session_id, max_reviewers=1 << 16)
        return bool(reviewer) and reviewer in audience.reviewers
