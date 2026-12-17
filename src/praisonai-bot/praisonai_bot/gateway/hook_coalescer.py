"""
Burst coalescing for inbound gateway hooks (Issue #5867).

Applies the core ``CoalesceConfig`` contract: deliveries that share a group key
are buffered and dispatched as **one** run carrying the latest payload, once
the group has been quiet for ``window_seconds`` or ``max_wait_seconds`` after
its first delivery — whichever comes first.

The legacy in-memory buffer runs on one event loop. SQLite admission and
claims instead run off-loop against the shared idempotency store (#7693).
The number of pending groups is capped at ``max_groups`` so a burst across many
distinct entities cannot grow the buffer without bound; ``submit`` then returns
``None`` and the gateway answers with a retryable 503.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from typing import Any, Awaitable, Callable, Dict, Optional, Set

logger = logging.getLogger(__name__)

# ``dispatch(hook, latest_payload, count)`` runs the coalesced turn.
Dispatch = Callable[[Any, Dict[str, Any], int], Awaitable[Any]]


def _policy(gateway, hook) -> str:
    """Bind accepted work to the original route, credentials and target."""
    from praisonaiagents.gateway.hooks import compute_idempotency_key

    policy = hook.to_dict()
    policy.pop("metadata", None)
    policy.update(auth=hook.auth, secret=hook.secret)
    if not hook.auth and not hook.signature_only:
        policy["gateway"] = gateway._auth_generation()
    if not hook.agent and hook.action == "agent" and not hook.deliver_only:
        policy["default_agent"] = next(iter(gateway._agents), None)
    return compute_idempotency_key(None, policy)


class _Group:
    __slots__ = ("hook", "payload", "count", "first_at", "last_at", "task")

    def __init__(self, hook: Any, payload: Dict[str, Any], now: float) -> None:
        self.hook = hook
        self.payload = payload
        self.count = 1
        self.first_at = now
        self.last_at = now
        self.task: Optional[asyncio.Task] = None


class HookCoalescer:
    """Debounce buffer keyed by ``HookConfig.resolve_coalesce_key``."""

    def __init__(
        self,
        dispatch: Dispatch,
        clock: Callable[[], float] = time.monotonic,
        max_groups: int = 10_000,
    ) -> None:
        self._dispatch = dispatch
        self._clock = clock
        self._max_groups = max_groups
        self._groups: Dict[str, _Group] = {}
        # Every timer/dispatch task, including groups already removed from
        # ``_groups`` whose run is in progress, so shutdown can cancel them.
        self._tasks: Set[asyncio.Task] = set()
        self._worker: asyncio.Task | None = None
        self._wake = asyncio.Event()
        self._closing = False

    def __len__(self) -> int:
        return len(self._groups)

    def submit(self, key: str, hook: Any, payload: Dict[str, Any]) -> Optional[int]:
        """Buffer a delivery; returns how many deliveries the group now holds.

        Returns ``None`` (nothing buffered) when a new group would exceed
        ``max_groups``.
        """
        now = self._clock()
        group = self._groups.get(key)
        if group is None:
            if len(self._groups) >= self._max_groups:
                return None
            group = _Group(hook, payload, now)
            self._groups[key] = group
            group.task = asyncio.ensure_future(self._fire_when_due(key, group))
            self._tasks.add(group.task)
            group.task.add_done_callback(self._tasks.discard)
        else:
            group.hook = hook
            group.payload = payload
            group.count += 1
            group.last_at = now
        return group.count

    async def _fire_when_due(self, key: str, group: _Group) -> None:
        cfg = group.hook.coalesce
        while True:
            remaining = cfg.deadline(group.first_at, group.last_at) - self._clock()
            if remaining <= 0:
                break
            await asyncio.sleep(remaining)
        if self._groups.get(key) is group:
            del self._groups[key]
        try:
            await self._dispatch(group.hook, group.payload, group.count)
        except Exception as e:  # noqa: BLE001 - never kill the loop
            logger.error(
                "Coalesced hook '%s' run failed: %s",
                getattr(group.hook, "path", "?"), e,
            )

    @staticmethod
    async def _store(gateway):
        from ..bots._idempotency import SqliteIdempotencyStore

        store = gateway._hook_idem
        if store is None:
            store = await asyncio.to_thread(gateway._get_hook_idem_store)
        if not isinstance(store, SqliteIdempotencyStore):
            # Ordinary hooks can fall back to memory. A durable 202 cannot.
            if gateway._hook_idem is store and gateway._sqlite_hooks():
                gateway._hook_idem = None
            raise sqlite3.OperationalError("SQLite hook store unavailable")
        return store

    async def submit_durable(
        self, gateway, key: str, group: str, hook, payload: dict,
    ) -> tuple[str, int | None, bool] | None:
        from praisonaiagents.gateway.hooks import compute_idempotency_key

        # Retain only what the configured templates consume, never the HTTP
        # body, headers, credentials or raw group key.
        policy = _policy(gateway, hook)
        group = compute_idempotency_key(None, {"group": group})
        session, message = gateway._prepare_hook(hook, payload)
        try:
            store = await self._store(gateway)
            receipt = await asyncio.to_thread(
                store.accept_hook, key, group, hook, policy, session, message, self._max_groups,
            )
        except (sqlite3.Error, OSError):
            logger.error("Could not persist coalesced hook admission")
            return None
        self.start_recovery(gateway)
        return receipt

    def start_recovery(self, gateway) -> None:
        if self._worker is None or self._worker.done():
            self._closing = False
            self._worker = asyncio.create_task(self._recover(gateway))
        self._wake.set()

    async def _recover(self, gateway) -> None:
        while not self._closing and gateway._sqlite_hooks():
            self._wake.clear()
            try:
                store = await self._store(gateway)
                item = await asyncio.to_thread(store.claim_due_hook)
                if item is None:
                    if self._wake.is_set():  # a submission raced the final scan
                        continue
                    return
                if isinstance(item, sqlite3.Row):
                    task = asyncio.create_task(self._execute(gateway, store, item))
                    self._tasks.add(task)
                    task.add_done_callback(self._tasks.discard)
                    continue
                delay = item
            except (sqlite3.Error, OSError):
                logger.error("Could not recover coalesced hooks; retrying")
                delay = 30.0
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=delay)
            except asyncio.TimeoutError:  # noqa: UP041 - distinct on Python 3.10
                continue

    async def _execute(self, gateway, store, work: sqlite3.Row) -> None:
        state = "uncertain"
        try:
            hook = gateway.get_hook(work["path"])
            if (
                not gateway._sqlite_hooks() or not hook or not hook.enabled
                or _policy(gateway, hook) != work["policy"]
            ):
                state = "failed"
                return
            result = await gateway._run_prepared_hook(
                hook, work["session"], work["message"], work["count"], durable=True,
            )
            if result.get("ok"):
                state = "completed"
            elif result.get("delivered") is not False:
                state = "failed"
        except Exception as exc:  # noqa: BLE001 - lost response, no automatic replay
            logger.warning("Coalesced hook execution interrupted: %s", type(exc).__name__)
        finally:
            if state != "completed":
                logger.warning("Coalesced hook batch %s: %s", work["batch"], state)
            try:
                await asyncio.to_thread(store.finish_hook, work["batch"], state)
            except (sqlite3.Error, OSError):
                logger.error("Coalesced hook receipt unavailable; outcome uncertain")

    async def aclose(self) -> None:
        """Cancel pending groups and in-progress runs (gateway shutdown)."""
        if self._worker is not None:
            self._closing = True
            self._wake.set()
            await self._worker
            self._worker = None
        pending = len(self._groups)
        self._groups.clear()
        tasks = list(self._tasks)
        if tasks:
            logger.warning(
                "Cancelling %d coalesced hook task(s) on shutdown "
                "(%d still pending, %d running)",
                len(tasks), pending, len(tasks) - pending,
            )
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
