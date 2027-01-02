"""
Gateway-wide inbound admission control (Issue #2454).

The gateway protects the *outbound* path (slow-consumer eviction, bounded send
queues, send-rate limiting) and serialises runs *per user*, but it has no
gateway-wide ceiling on concurrent inbound agent runs. A burst of inbound
traffic from many distinct users therefore translates directly into a burst of
concurrent provider calls — risking ``429`` storms, latency collapse and OOM,
with no graceful shed path.

``AdmissionGate`` is the wrapper-side enforcement of the core
``GatewayConcurrencyPolicyProtocol`` decision contract. It owns the live
mechanism — an :class:`asyncio.Semaphore` concurrency ceiling plus a bounded
wait queue — that the pure policy cannot (it needs the running event loop).
Each inbound turn asks the policy whether to admit, queue, or reject; the gate
then either runs immediately, waits for a slot (bounded), or sheds with a busy
acknowledgement.

The gate is intentionally lightweight and reuses the exact primitive already
proven for the background task runner
(``praisonaiagents/background/runner.py``: ``asyncio.Semaphore``). When no
ceiling is configured (``max_concurrent_runs <= 0``) the gate is a transparent
no-op so legacy behaviour is preserved bit-for-bit.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import math
import sys
import time
from contextlib import asynccontextmanager
from typing import Dict, Optional

try:
    # ``resource`` is Unix-only; on Windows the stdlib fallback is unavailable
    # and the sampler self-disables (psutil, if installed, still works).
    import resource  # type: ignore
except ImportError:  # pragma: no cover - Windows / platforms without resource
    resource = None  # type: ignore

logger = logging.getLogger(__name__)


class _RssSampler:
    """Lightweight, dependency-free RSS sampler for admission pressure checks.

    Reads the process resident-set size, preferring ``psutil`` (a live,
    monotonic RSS) when installed and falling back to stdlib
    ``resource.getrusage`` (``ru_maxrss`` — a *peak*, good enough to catch a
    climbing leak). If the platform can report neither, it self-disables after
    a single warning so the monitor never crashes the gateway it protects.
    """

    def __init__(self) -> None:
        self._psutil_proc = None
        self._disabled = False
        self._warned = False
        try:
            import psutil  # type: ignore

            self._psutil_proc = psutil.Process()
        except Exception:  # psutil optional — fall back to stdlib.
            self._psutil_proc = None

    def read(self):
        """Return a :class:`ResourceSample`; ``rss_mb=None`` if unavailable."""
        from praisonaiagents.gateway import ResourceSample

        if self._disabled:
            return ResourceSample(rss_mb=None)
        rss_mb = self._read_rss_mb()
        if rss_mb is None and not self._warned:
            self._warned = True
            self._disabled = True
            logger.warning(
                "AdmissionGate: resource sampling unavailable on this "
                "platform; memory-pressure admission disabled."
            )
        return ResourceSample(rss_mb=rss_mb)

    def _read_rss_mb(self) -> Optional[float]:
        proc = self._psutil_proc
        if proc is not None:
            try:
                return proc.memory_info().rss / (1024.0 * 1024.0)
            except Exception:  # pragma: no cover — defensive
                self._psutil_proc = None
        try:  # Linux: the memory in use now. The peak below never goes down again.
            with open("/proc/self/statm", encoding="ascii") as statm:
                return int(statm.read().split()[1]) * resource.getpagesize() / (1024.0 * 1024.0)
        except (OSError, ValueError, IndexError, AttributeError):
            pass
        if resource is None:  # Windows / no stdlib ``resource`` and no psutil.
            return None
        try:
            maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        except Exception:  # pragma: no cover — platform without getrusage
            return None
        if not maxrss:
            return None
        # ru_maxrss is kilobytes on Linux, bytes on macOS/BSD.
        divisor = 1024.0 if sys.platform == "darwin" else 1.0
        return maxrss / divisor / 1024.0


class AdmissionRejected(Exception):
    """Raised when an inbound turn is shed because the gateway is at capacity.

    Carries a model-readable :attr:`message` so the caller can surface a clean
    busy acknowledgement to the user instead of an opaque error.
    """

    def __init__(
        self,
        message: str = "Busy right now — please resend in a moment.",
        retry_after: Optional[float] = None,
    ):
        super().__init__(message)
        self.message = message
        self.retry_after = retry_after


PAUSED_MESSAGE = "The operator has paused new work here. Please try again later."


class _TurnSlot:
    """The run slot held by one admitted turn, lent back during human waits.

    Issue #5912: a turn blocked on a human approval consumes no compute, so
    while it waits its slot is released to other turns. Resuming never blocks:
    the turn takes a free slot or, when none is free, borrows one that the next
    released slot repays. A sync approval parked in a pool worker therefore
    cannot deadlock against a turn waiting for that worker, and every parallel
    approval branch returns already holding the slot. All state transitions run
    on the gate's event loop and never suspend; a sync approval in a worker
    thread hops onto it.
    """

    def __init__(self, gate: "AdmissionGate", sem: asyncio.Semaphore, scope: str):
        self._gate = gate
        self._sem = sem
        self._scope = scope
        self._loop = asyncio.get_running_loop()
        self._waits = 0
        self.held = True
        self.closed = False

    def human_wait(self) -> "_HumanWait":
        return _HumanWait(self)

    async def _suspend(self) -> None:
        self._waits += 1
        if self._waits == 1 and self.held and not self.closed:
            self.held = False
            self._gate.awaiting_human += 1
            self._gate._give_slot(self._scope)
            self._gate._release(self._sem)

    async def _resume(self) -> None:
        self._waits -= 1
        if self.held or self.closed:
            return
        if self._sem.locked():
            self._gate._debt += 1  # borrow; repaid by the next released slot
        else:
            await self._sem.acquire()  # a permit is free: returns without suspending
        self.held = True
        self._gate.awaiting_human -= 1
        self._gate._take_slot(self._scope)

    def close(self) -> None:
        """End the turn: free the slot if held, else drop the human-wait count."""
        self.closed = True
        if self.held:
            self.held = False
            self._gate._give_slot(self._scope)
            self._gate._release(self._sem)
        else:
            self._gate.awaiting_human -= 1

    def _run_blocking(self, coro) -> bool:
        """Run ``coro`` on the gate loop from another thread; ``False`` if unsafe."""
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop or self._loop.is_closed():
            # On the gate loop itself we cannot block; leave the slot held.
            coro.close()
            return False
        try:
            asyncio.run_coroutine_threadsafe(coro, self._loop).result()
            return True
        except Exception as e:  # pragma: no cover — never break the approval
            logger.debug("AdmissionGate: human-wait slot transfer failed: %s", e)
            return False


class _HumanWait:
    """Sync + async context manager entered around one human approval wait."""

    def __init__(self, slot: _TurnSlot):
        self._slot = slot
        self._entered = False

    def __enter__(self) -> "_HumanWait":
        self._entered = self._slot._run_blocking(self._slot._suspend())
        return self

    def __exit__(self, *exc) -> None:
        if self._entered:
            self._slot._run_blocking(self._slot._resume())

    async def __aenter__(self) -> "_HumanWait":
        slot = self._slot
        if asyncio.get_running_loop() is slot._loop:
            await slot._suspend()
            self._entered = True
        else:
            self._entered = slot._run_blocking(slot._suspend())
        return self

    async def __aexit__(self, *exc) -> None:
        if not self._entered:
            return
        slot = self._slot
        if asyncio.get_running_loop() is slot._loop:
            await slot._resume()
        else:
            slot._run_blocking(slot._resume())


class AdmissionGate:
    """Gateway-wide admission gate enforcing a concurrency ceiling + wait queue.

    Wraps a :class:`GatewayConcurrencyPolicyProtocol` (typically
    :class:`praisonaiagents.gateway.ConcurrencyLimitPolicy`). The policy owns
    the *decision* (admit / queue / reject); this owns the *mechanism*:

    * an :class:`asyncio.Semaphore` bounding simultaneously-running turns to
      ``max_concurrent_runs``, and
    * a counter of turns currently waiting for a slot, bounded by
      ``queue_depth``.

    Observability counters (:attr:`in_flight`, :attr:`queued`, :attr:`admitted`,
    :attr:`rejected`) are surfaced for health/metrics.

    Usage::

        gate = AdmissionGate(policy)
        async with gate.admit(session_id=user_id):
            return await run_the_turn()

    When the policy rejects, :meth:`admit` raises :class:`AdmissionRejected`
    before the body runs, so the caller can return a busy ack.
    """

    def __init__(
        self,
        policy: Optional[object],
        *,
        resource_policy: Optional[object] = None,
        resource_sampler: Optional[object] = None,
        rate_limit_policy: Optional[object] = None,
        estop: Optional[object] = None,
    ):
        self._policy = policy
        # The operator's pause (a core ``EmergencyStopProtocol``): while it is
        # engaged no turn starts, and running turns finish.
        self._estop = estop
        # Issue #6215: optional per-identity request-rate ceiling (a core
        # ``RateLimitPolicyProtocol``, e.g. ``SlidingWindowRateLimitPolicy``)
        # checked before a turn is admitted, keyed by the caller's rate key
        # (defaults to the session id).
        self._rate_limit_policy = rate_limit_policy
        self.rate_limited = 0
        self._rate_prune_after = 0.0
        # Optional memory/resource-pressure policy (Issue #3445). When set, a
        # lightweight RSS sample is folded into each admit decision so the gate
        # queues under soft pressure and sheds under hard pressure before the
        # OOM killer fires. A ``None`` policy (or one that reports no threshold)
        # leaves admission concurrency-only, bit-for-bit as before.
        self._resource_policy = resource_policy
        self._resource_sampler = (
            resource_sampler
            if resource_sampler is not None
            else (_RssSampler() if resource_policy is not None else None)
        )
        # Lazily-created so the gate can be constructed off the event loop
        # (e.g. during BotOS.__init__) and bound to whichever loop runs it.
        self._sem: Optional[asyncio.Semaphore] = None
        self._max = int(getattr(policy, "max_concurrent_runs", 0) or 0)
        self._queue_depth = int(getattr(policy, "queue_depth", 0) or 0)
        self._overflow = str(getattr(policy, "overflow_policy", "reject") or "reject")
        # Issue #5168: per-tenant/per-scope sub-limit within the global ceiling.
        # 0 (the default) disables per-scope fairness so behaviour is unchanged.
        self._max_per_scope = int(
            getattr(policy, "max_concurrent_runs_per_scope", 0) or 0
        )
        # Live counters.
        self._in_flight = 0
        self._queued = 0
        # Admitted turns parked on a human approval, not holding a slot (#5912).
        self.awaiting_human = 0
        # Slots borrowed by resumed turns when none was free; repaid first (#5912).
        self._debt = 0
        # Live per-scope counters (only populated when the sub-limit is active),
        # keyed by the caller-supplied scope (the session_id at the call sites).
        self._scope_in_flight: "Dict[str, int]" = {}
        self._scope_queued: "Dict[str, int]" = {}
        # Cumulative observability.
        self.admitted = 0
        self.rejected = 0
        self.shed = 0
        # FIFO registry of in-progress waiters, keyed by monotonic ticket, used
        # to evict the *oldest* waiter under the ``shed_oldest`` overflow policy.
        self._waiters: "Dict[int, asyncio.Event]" = {}
        self._ticket = itertools.count()

    @property
    def _resource_enabled(self) -> bool:
        """Whether a resource-pressure policy with a live threshold is set."""
        pol = self._resource_policy
        if pol is None or self._resource_sampler is None:
            return False
        # A policy exposing ``enabled`` self-reports whether a threshold is set;
        # otherwise assume active (it was explicitly supplied).
        return bool(getattr(pol, "enabled", True))

    def set_rate_limit_policy(self, policy: Optional[object]) -> None:
        """Swap the per-identity rate budget in place (config hot-reload)."""
        self._rate_limit_policy = policy
        self._rate_prune_after = 0.0

    @property
    def _rate_limit_enabled(self) -> bool:
        pol = self._rate_limit_policy
        return pol is not None and bool(getattr(pol, "enabled", True))

    @property
    def enabled(self) -> bool:
        """Whether the gate is active.

        Active when a concurrency ceiling is set (a positive ``max``) or a
        resource-pressure policy with a live threshold is configured, so a
        memory-only deployment (no CPU ceiling) still sheds under RSS pressure.
        """
        if self._policy is not None and self._max > 0:
            return True
        return (
            self._resource_enabled or self._rate_limit_enabled or self._estop is not None
        )

    def _refuse_if_paused(self) -> None:
        if self._estop is not None and self._estop.is_engaged():
            self.rejected += 1
            raise AdmissionRejected(PAUSED_MESSAGE)

    @property
    def in_flight(self) -> int:
        """Number of turns currently running."""
        return self._in_flight

    @property
    def queued(self) -> int:
        """Number of turns currently waiting for a slot."""
        return self._queued

    def stats(self) -> dict:
        """Return a snapshot of admission counters for health/metrics."""
        return {
            "max_concurrent_runs": self._max,
            "max_concurrent_runs_per_scope": self._max_per_scope,
            "queue_depth": self._queue_depth,
            "in_flight": self._in_flight,
            "queued": self._queued,
            "awaiting_human": self.awaiting_human,
            "admitted": self.admitted,
            "rejected": self.rejected,
            "shed": self.shed,
            "per_user_per_minute": int(
                getattr(self._rate_limit_policy, "max_requests", 0) or 0
            ),
            "rate_limited": self.rate_limited,
            "max_rss_mb": float(
                getattr(self._resource_policy, "hard_rss_mb", 0.0) or 0.0
            ),
        }

    def _ensure_sem(self) -> asyncio.Semaphore:
        if self._sem is None:
            # A resource-only gate (no concurrency ceiling, ``_max == 0``) still
            # needs a working semaphore for the shed path, so fall back to a
            # large-but-finite ceiling that never blocks on concurrency alone —
            # only the resource policy sheds there.
            #
            # Note (soft pressure, resource-only): with no concurrency ceiling
            # there is no slot to wait on, so a soft-pressure QUEUE degrades to
            # ADMIT here (it cannot delay a turn on its own). Real wait-queue
            # backpressure needs a concurrency ceiling (``max_concurrent_runs``)
            # alongside ``max_rss_mb``; the OOM-critical hard threshold always
            # REJECTs regardless. This is intentional: we do not spin a timer
            # loop to poll RSS (scope creep) — hard shedding is what prevents the
            # OOM kill, and soft pressure is advisory unless a ceiling exists.
            ceiling = self._max if self._max > 0 else 2**31 - 1
            self._sem = asyncio.Semaphore(ceiling)
        return self._sem

    @asynccontextmanager
    async def admit(self, *, session_id: str = "", rate_key: Optional[str] = None):
        """Admit (or shed) an inbound turn, holding a slot for its duration.

        ``rate_key`` is the identity charged against the per-user request
        budget. It defaults to ``session_id``; surfaces where the session id is
        client-chosen (API headers, WebSocket sessions) pass a stable caller
        identity instead so a new conversation cannot reset the budget.

        Yields when capacity is available (immediately or after waiting in the
        bounded queue). Raises :class:`AdmissionRejected` when the policy sheds
        the turn. A no-op pass-through when the gate is disabled.
        """
        if not self.enabled:
            # Disabled: preserve legacy always-admit behaviour with no overhead.
            yield
            return

        self._refuse_if_paused()
        await self._check_rate_limit(rate_key or session_id)

        # Issue #5168: the scope key is the caller-supplied session_id (the
        # per-user/per-tenant storage key at the call sites). Only tracked when
        # a per-scope sub-limit is active, so the unscoped path is unchanged.
        scope = session_id if self._max_per_scope > 0 else ""

        decision = self._decide(session_id=session_id, scope=scope)

        # Local import keeps core optional and avoids a hard import cycle.
        from praisonaiagents.gateway import AdmissionDecision

        if decision is AdmissionDecision.REJECT:
            self.rejected += 1
            logger.info(
                "AdmissionGate: rejecting turn (in_flight=%d queued=%d max=%d) "
                "session=%s",
                self._in_flight,
                self._queued,
                self._max,
                session_id or "-",
            )
            raise AdmissionRejected()

        sem = self._ensure_sem()
        waited = decision is AdmissionDecision.QUEUE
        shed_event: Optional[asyncio.Event] = None
        ticket: Optional[int] = None
        if waited:
            # Under ``shed_oldest``, a newcomer arriving at a full queue evicts
            # the oldest in-progress waiter so the queue can't grow unbounded.
            # If no live waiter can actually be shed (e.g. every queued waiter is
            # already signalled but still mid-cleanup), there is no slot to free,
            # so reject the newcomer rather than letting the wait set grow past
            # ``queue_depth``.
            if self._overflow == "shed_oldest" and self._queued >= self._queue_depth:
                if not self._shed_oldest_waiter():
                    self.rejected += 1
                    raise AdmissionRejected()
            self._queued += 1
            if scope:
                self._scope_queued[scope] = self._scope_queued.get(scope, 0) + 1
            ticket = next(self._ticket)
            shed_event = asyncio.Event()
            self._waiters[ticket] = shed_event

        from ._debounce import acquire_with_turn_handoff

        try:
            if shed_event is not None:
                # Race the slot acquisition against an eviction signal. Whichever
                # resolves first wins; the loser is cancelled cleanly.
                acquire_task = asyncio.ensure_future(acquire_with_turn_handoff(sem))
                shed_task = asyncio.ensure_future(shed_event.wait())
                try:
                    done, pending = await asyncio.wait(
                        {acquire_task, shed_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                except asyncio.CancelledError:
                    # asyncio.wait doesn't cancel its children. A stopped
                    # waiter must not consume the next slot after it exits.
                    acquire_task.cancel()
                    shed_task.cancel()
                    acquired, _ = await asyncio.gather(acquire_task, shed_task, return_exceptions=True)
                    if acquired is True:
                        self._release(sem)
                    raise
                for t in pending:
                    t.cancel()
                # The eviction signal takes priority: if we were shed we must
                # NOT run, even in the race where the slot also became available
                # in the same wakeup. Release any acquired slot and reject.
                if shed_event.is_set():
                    if acquire_task in pending:
                        results = await asyncio.gather(
                            acquire_task, return_exceptions=True
                        )
                        if results[0] is True:
                            self._release(sem)
                    elif (
                        not acquire_task.cancelled()
                        and acquire_task.exception() is None
                        and acquire_task.result() is True
                    ):
                        self._release(sem)
                    self.shed += 1
                    raise AdmissionRejected()
                # Not evicted: ensure we hold a slot (consume the settled task or
                # acquire if it was still pending when shed lost the race).
                if acquire_task in pending:
                    await acquire_with_turn_handoff(sem)
            else:
                await acquire_with_turn_handoff(sem)
        finally:
            if ticket is not None:
                self._waiters.pop(ticket, None)
                self._queued -= 1
                if scope:
                    self._dec_scope(self._scope_queued, scope)

        if waited:  # a pause, or memory over the limit, may have come while queued
            try:
                self._refuse_if_paused()
                if self._resource_decide() is AdmissionDecision.REJECT:
                    self.rejected += 1
                    raise AdmissionRejected()
            except AdmissionRejected:
                self._release(sem)
                raise
        self._take_slot(scope)
        self.admitted += 1
        # Issue #5912: lend the slot back while the turn is parked on a human
        # approval, so pending approvals cannot starve the ceiling.
        slot = _TurnSlot(self, sem, scope)
        token = None
        try:
            from praisonaiagents.approval.registry import HUMAN_WAIT_SCOPE
        except ImportError:  # pragma: no cover — older core without the hook
            HUMAN_WAIT_SCOPE = None
        if HUMAN_WAIT_SCOPE is not None:
            token = HUMAN_WAIT_SCOPE.set(slot.human_wait)
        try:
            yield
        finally:
            if token is not None:
                try:
                    HUMAN_WAIT_SCOPE.reset(token)
                except ValueError:  # pragma: no cover — exited in another context
                    pass
            slot.close()

    async def _check_rate_limit(self, session_id: str) -> None:
        """Shed the turn if *session_id* is over its request-rate budget (#6215)."""
        if not self._rate_limit_enabled:
            return
        pol = self._rate_limit_policy
        now = time.monotonic()
        identity = session_id or "-"
        try:
            if isinstance(pol, SharedRateLimitPolicy):
                # The store call blocks: a SQLite lock wait or a Redis round trip.
                decision = await asyncio.to_thread(pol.check, identity=identity, scope="ingress", now=now)
            else:
                decision = pol.check(identity=identity, scope="ingress", now=now)
        except Exception as e:
            if isinstance(pol, SharedRateLimitPolicy):
                logger.warning("AdmissionGate: shared rate check unavailable (%s)", e)
                raise AdmissionRejected(
                    "Rate check temporarily unavailable — please retry.", retry_after=1.0
                ) from e
            logger.warning("AdmissionGate: rate-limit policy failed (%s); admitting", e)
            return
        finally:
            # Bounded cadence: a burst of distinct callers must not trigger a
            # full scan on every request while their windows are still live.
            if now >= self._rate_prune_after:
                self._rate_prune_after = now + _RATE_PRUNE_INTERVAL
                self._prune_rate_limit_state(pol, now)
        if decision.allowed:
            return
        self.rate_limited += 1
        retry = decision.retry_after_seconds
        wait = max(1, math.ceil(retry)) if retry is not None else None
        logger.info("AdmissionGate: rate-limited session=%s retry_after=%s", session_id or "-", wait)
        if wait is None:
            raise AdmissionRejected("Rate limit reached — please try again later.")
        raise AdmissionRejected(
            f"Rate limit reached — please try again in {wait}s.", retry_after=float(wait)
        )

    @staticmethod
    def _prune_rate_limit_state(pol: object, now: float, cap: int = 4096) -> None:
        """Drop expired per-identity entries so an open bot cannot grow them forever.

        ``SlidingWindowRateLimitPolicy`` reclaims a key only when that key is
        checked again and leaves reclamation of an unbounded identity space to
        the wrapper; inbound users are such a space.
        """
        windows = getattr(pol, "_windows", None)
        lockouts = getattr(pol, "_lockouts", None)
        if not isinstance(windows, dict) or len(windows) + len(lockouts or {}) <= cap:
            return
        span = float(getattr(pol, "window_seconds", 0) or 0)
        for key in [k for k, (start, _) in windows.items() if now - start >= span]:
            windows.pop(key, None)
        if isinstance(lockouts, dict):
            for key in [k for k, until in lockouts.items() if now >= until]:
                lockouts.pop(key, None)

    def _take_slot(self, scope: str) -> None:
        self._in_flight += 1
        if scope:
            self._scope_in_flight[scope] = self._scope_in_flight.get(scope, 0) + 1

    def _give_slot(self, scope: str) -> None:
        self._in_flight -= 1
        if scope:
            self._dec_scope(self._scope_in_flight, scope)

    def _release(self, sem: asyncio.Semaphore) -> None:
        """Return a slot permit, first repaying any slot borrowed on resume."""
        if self._debt:
            self._debt -= 1
        else:
            sem.release()

    @staticmethod
    def _dec_scope(counter: "Dict[str, int]", scope: str) -> None:
        """Decrement a per-scope counter, pruning the key at zero (no leak)."""
        remaining = counter.get(scope, 0) - 1
        if remaining > 0:
            counter[scope] = remaining
        else:
            counter.pop(scope, None)

    def _shed_oldest_waiter(self) -> bool:
        """Signal the oldest in-progress waiter to shed, freeing a queue slot.

        Returns ``True`` if a live (not-yet-signalled) waiter was evicted, or
        ``False`` when no waiter could be shed (every queued waiter is already
        signalled and mid-cleanup), so the caller knows no slot was actually
        freed and must not enqueue past ``queue_depth``.
        """
        for ticket in list(self._waiters):
            event = self._waiters.get(ticket)
            if event is not None and not event.is_set():
                event.set()
                return True
        return False

    def _decide(self, *, session_id: str, scope: str = ""):
        from praisonaiagents.gateway import AdmissionDecision

        decision = AdmissionDecision.ADMIT
        decide = getattr(self._policy, "decide", None)
        if decide is not None:
            try:
                decision = decide(
                    in_flight=self._in_flight,
                    queued=self._queued,
                    session_id=session_id,
                    scope=scope,
                    scope_in_flight=self._scope_in_flight.get(scope, 0),
                    scope_queued=self._scope_queued.get(scope, 0),
                )
            except Exception as e:  # pragma: no cover — defensive: never block on policy error
                logger.warning(
                    "AdmissionGate: policy.decide failed (%s); admitting", e
                )
                decision = AdmissionDecision.ADMIT

        # Fold in memory/resource pressure (Issue #3445): take the more
        # restrictive of the concurrency and resource decisions so a soft RSS
        # breach queues and a hard breach sheds, before the OOM killer fires.
        resource_decision = self._resource_decide()
        return self._escalate(decision, resource_decision)

    def _resource_decide(self):
        from praisonaiagents.gateway import AdmissionDecision

        if not self._resource_enabled:
            return AdmissionDecision.ADMIT
        try:
            sample = self._resource_sampler.read()
            return self._resource_policy.evaluate(sample)
        except Exception as e:  # pragma: no cover — never crash the gateway to monitor it
            logger.warning(
                "AdmissionGate: resource policy failed (%s); admitting", e
            )
            return AdmissionDecision.ADMIT

    @staticmethod
    def _escalate(a, b):
        """Return the more restrictive of two decisions (REJECT > QUEUE > ADMIT)."""
        from praisonaiagents.gateway import AdmissionDecision

        rank = {
            AdmissionDecision.ADMIT: 0,
            AdmissionDecision.QUEUE: 1,
            AdmissionDecision.REJECT: 2,
        }
        return a if rank.get(a, 0) >= rank.get(b, 0) else b


def build_memory_pressure_policy(
    max_rss_mb: float = 0.0,
    soft_ratio: float = 0.9,
) -> Optional[object]:
    """Build a :class:`MemoryPressurePolicy` from a single ``max_rss_mb`` knob.

    Keeps the production surface to one number: the *hard* RSS ceiling above
    which turns are shed. The soft (queue/backpressure) threshold is derived as
    ``soft_ratio`` of the ceiling (90% by default) so a single flag/config value
    yields the full ADMIT/QUEUE/REJECT ladder without exposing three knobs.

    Returns ``None`` when no ceiling is configured (``max_rss_mb <= 0``), so
    admission stays concurrency-only and legacy behaviour is preserved.
    """
    try:
        hard = float(max_rss_mb or 0.0)
    except (TypeError, ValueError):
        return None
    if hard <= 0:
        return None
    try:
        from praisonaiagents.gateway import MemoryPressurePolicy
    except ImportError:  # pragma: no cover — core always present in wrapper
        return None
    soft = max(0.0, min(1.0, soft_ratio)) * hard
    return MemoryPressurePolicy(soft_rss_mb=soft, hard_rss_mb=hard)


_RATE_PRUNE_INTERVAL = 5.0


class SharedRateLimitPolicy:
    """Per-identity request budget shared by gateway processes (#7061).

    Implements core's ``RateLimitPolicyProtocol`` over a store from
    :func:`build_admission_store`, so ``per_user_per_minute`` is one budget per
    user across all workers on the same SQLite file, or all replicas on the
    same Redis, instead of one budget per process. The caller's ``now`` (a
    per-process monotonic clock) is ignored: the SQLite store gets wall-clock
    time and the Redis store uses the TTL of its keys.
    """

    def __init__(
        self, store: object, max_requests: int, window_seconds: float = 60.0
    ) -> None:
        self._store = store
        self.max_requests = int(max_requests)
        self.window_seconds = float(window_seconds)

    @property
    def enabled(self) -> bool:
        return self.max_requests > 0

    def check(self, *, identity: str, scope: str, now: float) -> object:
        from praisonaiagents.gateway import RateLimitDecision

        if self.max_requests <= 0:
            return RateLimitDecision(allowed=True)
        retry = self._store.rate_window_hit(
            scope,
            identity,
            now=time.time(),
            max_requests=self.max_requests,
            window_seconds=self.window_seconds,
        )
        if retry is None:
            return RateLimitDecision(allowed=True)
        return RateLimitDecision(allowed=False, retry_after_seconds=retry)


def build_admission_store(admission_cfg: object) -> Optional[object]:
    """Build the shared admission store from ``gateway.admission`` (#7061).

    ``None`` or a mapping without a ``store`` key returns ``None``: state stays
    in-process, exactly as before. ``{store: {backend: sqlite, path: ...}}``
    (or the shorthand ``{store: "<path>"}``) returns a
    :class:`DeliveryControlStore` on that file; use the same local file for workers
    on one host. SQLite WAL does not support multi-host network filesystems.
    ``{store: {backend: redis, url: "redis://..."}}`` returns a
    :class:`RedisAdmissionStore` for replicas on different hosts. Redis is not
    contacted here, and its errors leave out the URL: it can hold a password.
    A failed store check rejects the turn until storage recovers.
    """
    if admission_cfg is None:
        return None
    if not isinstance(admission_cfg, dict):
        raise ValueError(
            f"gateway.admission must be a mapping, got {type(admission_cfg).__name__}"
        )
    unknown = set(admission_cfg) - {"store"}
    if unknown:
        raise ValueError(f"gateway.admission: unknown keys {sorted(unknown)}")
    if "store" not in admission_cfg:
        return None
    store_cfg = admission_cfg["store"]
    if isinstance(store_cfg, str):
        store_cfg = {"backend": "sqlite", "path": store_cfg}
    if not isinstance(store_cfg, dict):
        raise ValueError(
            "gateway.admission.store must be a mapping or path, "
            f"got {type(store_cfg).__name__}"
        )
    backend = str(store_cfg.get("backend", "sqlite")).lower()
    if backend == "redis":
        url = store_cfg.get("url")
        if not isinstance(url, str) or not url.strip():
            raise ValueError("gateway.admission.store.url is required for redis")
        try:
            import redis
        except ImportError:
            raise ValueError(
                "gateway.admission.store with backend redis needs the redis package. "
                'Install with: pip install "praisonai-bot[gateway]"'
            ) from None
        try:
            client = redis.Redis.from_url(
                url.strip(),
                decode_responses=True,
                socket_timeout=0.5,
                socket_connect_timeout=0.5,
            )
        except Exception:
            # The parser's own message can quote the password, so it is dropped.
            raise ValueError(
                "gateway.admission.store.url is not a valid Redis URL"
            ) from None
        from ._redis_admission_store import RedisAdmissionStore

        return RedisAdmissionStore(client)
    if backend != "sqlite":
        raise ValueError(
            "gateway.admission.store.backend is not supported; use 'sqlite' with a "
            "path on local storage shared by workers on one host, or 'redis' with a url for replicas on different hosts"
        )
    path = store_cfg.get("path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("gateway.admission.store.path is required for sqlite")
    if path.strip().lower().startswith(("redis://", "rediss://")):
        # SQLite would create a folder named after the password.
        raise ValueError(
            "gateway.admission.store: a Redis URL needs {backend: redis, url: ...}"
        )
    from sqlite3 import Error as SQLiteError

    from ._delivery_control_store import DeliveryControlStore

    try:
        return DeliveryControlStore(path)
    except (OSError, SQLiteError) as exc:
        raise ValueError(f"gateway.admission.store could not open the SQLite database: {exc}") from exc


def build_rate_limit_policy(
    per_user_per_minute: object, store: Optional[object] = None
) -> Optional[object]:
    """Return a per-user request budget policy, or ``None`` when unlimited.

    Accepts a non-negative whole number (``0``/``None`` = unlimited). Fractional,
    boolean, negative or non-numeric values raise ``ValueError`` so a typo never
    silently disables the budget the operator asked for.

    With a shared ``store`` (see :func:`build_admission_store`) the budget is
    enforced across every worker or replica using that SQLite file or Redis
    (#7061); without one it is the in-process ``SlidingWindowRateLimitPolicy`` as before.
    """
    value = per_user_per_minute
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(
            f"per_user_per_minute must be a non-negative integer, got {value!r}"
        )
    try:
        if isinstance(value, float):
            if not value.is_integer():
                raise ValueError
            value = int(value)
        else:
            value = int(value)
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"per_user_per_minute must be a non-negative integer, "
            f"got {per_user_per_minute!r}"
        ) from err
    if value < 0:
        raise ValueError(
            f"per_user_per_minute must be >= 0, got {per_user_per_minute!r}"
        )
    if value == 0:
        return None
    if store is not None:
        return SharedRateLimitPolicy(store, max_requests=value, window_seconds=60.0)
    from praisonaiagents.gateway import SlidingWindowRateLimitPolicy

    return SlidingWindowRateLimitPolicy(max_requests=value, window_seconds=60.0)


def build_admission_gate(
    max_concurrent_runs: int = 0,
    queue_depth: int = 0,
    overflow_policy: str = "reject",
    policy: Optional[object] = None,
    resource_policy: Optional[object] = None,
    max_concurrent_runs_per_scope: int = 0,
    per_user_per_minute: int = 0,
    admission_store: Optional[object] = None,
    estop: Optional[object] = None,
) -> Optional[AdmissionGate]:
    """Construct an :class:`AdmissionGate` from config, or return ``None``.

    Returns ``None`` (no gate, legacy behaviour) when admission control is not
    configured — i.e. no explicit ``policy``/``resource_policy`` and
    ``max_concurrent_runs == 0``. A *negative* ``max_concurrent_runs`` is a
    misconfiguration (not "disabled") and is forwarded to
    :class:`ConcurrencyLimitPolicy`, which raises ``ValueError`` so startup
    fails fast instead of silently dropping the gate. Otherwise builds a
    :class:`ConcurrencyLimitPolicy` from the supplied config (unless an
    explicit ``policy`` is given) and wraps it in a gate.

    ``resource_policy`` (Issue #3445) wires an optional memory/resource-pressure
    policy (e.g. :class:`praisonaiagents.gateway.MemoryPressurePolicy`) into the
    gate so it queues under soft RSS pressure and sheds under hard pressure. A
    gate is built when *either* a concurrency ceiling *or* a resource policy is
    configured, so a memory-only deployment still gets backpressure.

    ``per_user_per_minute`` (Issue #6215) caps how many turns one identity may
    start per minute; ``0`` (the default) leaves ingress unlimited. Over the cap
    the turn is refused with a ``retry_after`` hint before any work starts.
    ``admission_store`` (Issue #7061, from :func:`build_admission_store`) makes
    that budget shared across workers or replicas; ``None`` keeps it in-process.

    ``estop`` is the operator's pause (``gateway.control``): while it is engaged
    the gate refuses every new turn.
    """
    # Raises ValueError on a negative / non-integer value (fail fast).
    rate_limit_policy = build_rate_limit_policy(
        per_user_per_minute, store=admission_store
    )
    if policy is None:
        # Only an explicit ``0`` (or ``None``) disables admission control. A
        # *negative* ceiling is a misconfiguration, not "disabled": fall through
        # to ``ConcurrencyLimitPolicy`` so it fails fast with a clear
        # ``ValueError`` instead of silently dropping overload protection.
        try:
            ceiling = int(max_concurrent_runs or 0)
        except (TypeError, ValueError):
            ceiling = -1  # non-int → let the policy raise the precise error
        no_ceiling = max_concurrent_runs in (None, 0, "0") or ceiling == 0
        if no_ceiling:
            if max_concurrent_runs_per_scope not in (None, 0, "0"):
                logger.warning(
                    "max_concurrent_runs_per_scope has no effect without "
                    "max_concurrent_runs; set both"
                )
            # No concurrency ceiling: build a resource-only gate when a
            # resource policy is supplied, else no gate (legacy behaviour).
            if any(p is not None for p in (resource_policy, rate_limit_policy, estop)):
                return AdmissionGate(
                    None,
                    resource_policy=resource_policy,
                    rate_limit_policy=rate_limit_policy,
                    estop=estop,
                )
            return None
        try:
            from praisonaiagents.gateway import ConcurrencyLimitPolicy
        except ImportError:  # pragma: no cover — core always present in wrapper
            return None
        policy = ConcurrencyLimitPolicy(
            max_concurrent_runs=max_concurrent_runs,
            queue_depth=queue_depth,
            overflow_policy=overflow_policy,
            max_concurrent_runs_per_scope=max_concurrent_runs_per_scope,
        )
    return AdmissionGate(
        policy, resource_policy=resource_policy, rate_limit_policy=rate_limit_policy,
        estop=estop,
    )
