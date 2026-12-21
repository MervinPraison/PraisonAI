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
from contextlib import AsyncExitStack
from typing import Any, Awaitable, Callable, Dict, Optional, Set

logger = logging.getLogger(__name__)
_MAX_RECOVERING = 4  # also bounds delivery-only hooks and gateways without an agent gate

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


async def _delivery_ready(gateway, deliver_to: str) -> bool:
    """Check local channel readiness only; never probe a provider or retry a send."""
    channel, _, target = deliver_to.partition(":")
    bot = gateway._resolve_channel_bot(channel.strip())
    if bot is None or getattr(bot, "is_running", True) is False:
        return False
    if getattr(bot, "platform", None) == "discord":
        # DiscordBot.get_channel reads the same cache as send_message.
        return await bot.get_channel(target.partition(":")[0].strip()) is not None
    return True


def _fits_render_budget(hook, payload: dict) -> bool:
    """Size substitutions with the SDK renderer before joining repeated fields."""
    from praisonaiagents.gateway.hooks import render_template
    from praisonaiagents.tools.trust import request_payload_notice

    from ..bots._idempotency import _MAX_PENDING_BYTES

    def fits(template: str, remaining: int, fence: bool = False) -> bool:
        prefix = (request_payload_notice() + "\n\n").encode() if fence else b""
        end = notice_size = 0
        sizes = {}
        while (start := template.find("{", end)) != -1:
            # Neither {x} nor {{ x }} can span a closing brace. Keep a
            # possible second brace and let the SDK interpret the fragment.
            close = template.find("}", start)
            if close == -1:
                break
            stop = close + 1
            if template.startswith("}", stop):
                stop += 1
            token = template[start:stop]
            if token not in sizes:
                rendered = render_template(token, payload, fence_values=fence).encode()
                sizes[token] = len(rendered)
                # Literal text before "{" is measured separately, so only the
                # SDK can prepend this notice. Charge it once per message.
                if fence and rendered.startswith(prefix):
                    notice_size = len(prefix)
                    sizes[token] -= notice_size
            remaining -= len(template[end:start].encode()) + sizes[token]
            if remaining < notice_size:
                return False
            end = stop
        return len(template[end:].encode()) + notice_size <= remaining

    # Bound the raw expansion before resolving the key. Only the trimmed key
    # (or the SDK's default for an empty result) counts against stored bytes.
    if hook.session_key and not fits(hook.session_key, _MAX_PENDING_BYTES):
        return False
    remaining = _MAX_PENDING_BYTES - len(hook.resolve_session_key(payload).encode())
    message = hook.message if hook.deliver_only or hook.action != "wake" else ""
    return fits(message or "", remaining, fence=not hook.deliver_only)


async def _renew_execution(store, work: sqlite3.Row) -> None:
    while True:
        await asyncio.sleep(max(0.01, store.inflight_lease_seconds / 3))
        try:
            if not await asyncio.to_thread(store.renew_hook, work):
                return
        except (sqlite3.Error, OSError):
            logger.warning("Could not renew coalesced hook execution lease")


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
        self._recovering: set[asyncio.Task] = set()
        self._ledger = None
        self._history_path = None
        self._intake = asyncio.Lock()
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

    async def submit_durable(
        self, gateway, store, key: str, group: str, hook, payload: dict, policy: str,
    ) -> tuple[str, int | None, bool] | None:
        from praisonaiagents.gateway.hooks import compute_idempotency_key

        # Retain only what the configured templates consume, never the HTTP
        # body, headers, credentials or raw group key.
        group = compute_idempotency_key(None, {"group": group})

        def admit():
            old = store.hook_receipt(key)
            if old:
                return old
            if not _fits_render_budget(hook, payload):
                return None
            session, message = gateway._prepare_hook(hook, payload)
            # accept_hook rechecks the key in its write transaction.
            return store.accept_hook(key, group, hook, policy, session, message, self._max_groups)

        # Bound concurrent expansions and let a hot switch wait for this commit.
        async with self._intake:
            if (gateway._hook_idem is not store or gateway.get_hook(hook.path) is not hook
                    or _policy(gateway, hook) != policy):
                return None
            self._ledger = store
            write = asyncio.create_task(asyncio.to_thread(admit))
            try:
                return await asyncio.shield(write)
            finally:
                # Disconnecting the HTTP client cannot stop the SQLite thread.
                # Keep the intake lock until a retry can see its committed result.
                await write
                self.start_recovery(gateway)

    async def retained_receipt(self, key: str):
        """Only a gateway that has used SQLite consults it after a backend switch."""
        if self._ledger is None and self._history_path is None:
            return None
        async with self._intake:
            if self._ledger is None:
                # A reload can race boot. Never treat an unopened ledger as empty.
                if self._worker is not None and not self._worker.done():
                    raise sqlite3.OperationalError("Previous hook receipts not yet available")
                from ..bots._idempotency import SqliteIdempotencyStore

                self._ledger = await asyncio.to_thread(SqliteIdempotencyStore, self._history_path)
            return await asyncio.to_thread(self._ledger.hook_receipt, key, groups_only=True)

    def reopen(self) -> None:
        """Only gateway startup may undo aclose(), never a configuration reload."""
        self._closing = False

    def begin_close(self) -> None:
        """Stop admitting recovery work while active gateway sessions drain."""
        self._closing = True

    def start_recovery(self, gateway, history_path=None) -> None:
        if self._closing:
            return
        if history_path is not None:
            self._history_path = history_path
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._recover(gateway))
        self._wake.set()

    def _finished(self, task: asyncio.Task) -> None:
        self._recovering.discard(task)
        self._wake.set()

    async def _recover(self, gateway) -> None:
        from ..bots._idempotency import SqliteIdempotencyStore

        while not self._closing and gateway._sqlite_hooks():
            self._wake.clear()
            if len(self._recovering) >= _MAX_RECOVERING:
                await self._wake.wait()
                continue
            try:
                store = await gateway._sqlite_hook_store()
                if not isinstance(store, SqliteIdempotencyStore):
                    raise sqlite3.OperationalError("SQLite hook store unavailable")
                self._ledger = store
                item = await asyncio.to_thread(store.claim_due_hook)
                if item is None:
                    if self._wake.is_set():  # a submission raced the final scan
                        continue
                    return
                if isinstance(item, sqlite3.Row):
                    if self._closing or gateway._hook_idem is not store:
                        await asyncio.to_thread(store.finish_hook, item, "accepted")
                        continue  # a reload may already have woken this worker
                    task = asyncio.create_task(self._execute(gateway, store, item))
                    self._recovering.add(task)
                    task.add_done_callback(self._finished)
                    continue
                delay = item
            except (sqlite3.Error, OSError):
                if self._closing or not gateway._sqlite_hooks():
                    return
                logger.error("Could not recover coalesced hooks; retrying")
                delay = 30.0
            timer = asyncio.get_running_loop().call_later(delay, self._wake.set)
            try:
                await self._wake.wait()
            finally:
                timer.cancel()

    async def _execute(self, gateway, store, work: sqlite3.Row) -> None:
        from ..bots._admission import AdmissionRejected

        state, delay = "accepted", 0.0
        renewal = None
        try:
            hook = gateway.get_hook(work["path"])
            if not hook or not hook.enabled or _policy(gateway, hook) != work["policy"]:
                state = "failed"
                return
            async with AsyncExitStack() as stack:
                gate = getattr(gateway, "_admission_gate", None)
                if hook.action == "agent" and not hook.deliver_only and gate and gate.enabled:
                    try:
                        await stack.enter_async_context(gate.admit(session_id=work["session"]))
                    except AdmissionRejected as exc:
                        delay = exc.retry_after or 1.0
                        return
                sends = bool(work["message"].strip()) if hook.deliver_only else hook.action == "agent"
                if sends and hook.deliver_to and not await _delivery_ready(gateway, hook.deliver_to):
                    delay = 1.0
                    return
                if self._closing or gateway._hook_idem is not store:
                    return
                async def begin_effect() -> bool:
                    nonlocal state, renewal
                    if self._closing or gateway._hook_idem is not store:
                        return False
                    if not await asyncio.to_thread(store.begin_hook, work):
                        return False  # a different worker owns the claim now
                    if self._closing or gateway._hook_idem is not store:
                        return False
                    current = gateway.get_hook(work["path"])
                    if not current or not current.enabled or _policy(gateway, current) != work["policy"]:
                        state = "failed"
                        return False
                    state = "uncertain"
                    renewal = asyncio.create_task(_renew_execution(store, work))
                    return True

                # An agent obtains its effect claim only at the front of the queue.
                boundary = {}
                if hook.action == "agent" and not hook.deliver_only:
                    boundary["before_effect"] = begin_effect
                elif not await begin_effect():
                    return
                result = await gateway._run_prepared_hook(
                    hook, work["session"], work["message"], work["count"],
                    policy=work["policy"], **boundary,
                )
                if result.get("ok"):
                    state = "completed"
                elif (
                    result.get("state") != "uncertain"
                    and result.get("delivered") is not False
                    and (state == "uncertain" or not result.get("configuration_changed"))
                ):
                    state = "failed"
        except Exception as exc:  # noqa: BLE001 - never replay an attempted effect
            delay = 30.0
            logger.warning("Coalesced hook execution interrupted: %s", type(exc).__name__)
        finally:
            if renewal is not None:
                renewal.cancel()
                await asyncio.gather(renewal, return_exceptions=True)
            if state in ("failed", "uncertain"):
                logger.warning("Coalesced hook batch %s: %s", work["batch"], state)
            try:
                await asyncio.to_thread(store.finish_hook, work, state, delay)
            except (sqlite3.Error, OSError):
                logger.error("Coalesced hook receipt unavailable; outcome uncertain")

    async def aclose(self) -> None:
        """Cancel pending groups and in-progress runs (gateway shutdown)."""
        self.begin_close()
        if self._worker is not None:
            self._wake.set()
            await self._worker
            self._worker = None
        pending = len(self._groups)
        self._groups.clear()
        tasks = list(self._tasks | self._recovering)
        if tasks:
            logger.warning(
                "Cancelling %d coalesced hook task(s) on shutdown "
                "(%d still pending, %d running)",
                len(tasks), pending, len(tasks) - pending,
            )
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
