"""Issue #4655 — the distributed turn lock honours ``turn_lock.backend``.

``gateway.turn_lock.backend="redis"`` must actually serialise turns for a
resolved session across replicas, not be silently inert. These tests drive the
wrapper-side ``RedisTurnLock`` / ``build_turn_lock`` with an in-memory fake Redis
(so no server is needed) and verify:

* the factory returns a plain ``LockMap`` for the default ``local`` backend,
* it returns a ``RedisTurnLock`` for ``redis`` and serialises across two
  *independent* lock instances sharing one Redis (the cross-replica case),
* a Redis outage fails *open* (local serialisation + a degraded record) rather
  than wedging a live turn.
"""
from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager

import pytest

from praisonai_bot._lockmap import LockMap
from praisonai_bot.bots import _session
from praisonai_bot.bots._commands import handle_stop_command
from praisonai_bot.bots._redis_turn_lock import RedisTurnLock, TurnLockUnavailableError, build_turn_lock
from praisonai_bot.bots._session import BotSessionManager
from praisonaiagents.gateway import TurnLockConfig


class FakeRedis:
    """Minimal async Redis supporting SET NX PX, GET, DEL, PEXPIRE and EVAL.

    Models per-key TTL expiry (``px``) so a lease that is never renewed becomes
    reclaimable, and shared by multiple ``RedisTurnLock`` instances to model
    separate replicas talking to one Redis.
    """

    def __init__(self, clock=None) -> None:
        self.store: dict = {}
        self._expiry: dict = {}
        self.eval_calls: list = []
        self._clock = clock or time.monotonic

    def _expire_if_stale(self, key):
        exp = self._expiry.get(key)
        if exp is not None and self._clock() >= exp:
            self.store.pop(key, None)
            self._expiry.pop(key, None)

    async def set(self, key, value, nx=False, px=None):
        self._expire_if_stale(key)
        if nx and key in self.store:
            return None
        self.store[key] = value
        if px is not None:
            self._expiry[key] = self._clock() + (px / 1000.0)
        else:
            self._expiry.pop(key, None)
        return True

    async def get(self, key):
        self._expire_if_stale(key)
        return self.store.get(key)

    async def delete(self, key):
        self.store.pop(key, None)
        self._expiry.pop(key, None)
        return 1

    async def pexpire(self, key, px):
        self._expire_if_stale(key)
        if key not in self.store:
            return 0
        self._expiry[key] = self._clock() + (px / 1000.0)
        return 1

    async def eval(self, script, numkeys, key, *args):
        self.eval_calls.append((script, key, args))
        self._expire_if_stale(key)
        arg = args[0]
        if "pexpire" in script:
            if self.store.get(key) == arg:
                self._expiry[key] = self._clock() + (int(args[1]) / 1000.0)
                return 1
            return 0
        # compare-and-del
        if self.store.get(key) == arg:
            self.store.pop(key, None)
            self._expiry.pop(key, None)
            return 1
        return 0


class BoomRedis:
    async def set(self, *a, **k):
        raise RuntimeError("redis down")


@pytest.mark.parametrize("ttl", [0, -1, -0.001])
def test_redis_turn_lock_rejects_nonpositive_ttl(ttl):
    """Invalid lease lifetimes fail before acquisition or renewal can start."""
    redis = FakeRedis()
    with pytest.raises(ValueError, match="ttl must be positive"):
        RedisTurnLock(redis, ttl=ttl)
    assert redis.store == {}
    assert redis.eval_calls == []


@pytest.mark.parametrize("ttl", [0.001, 0.03, 0.06, 60])
def test_redis_turn_lock_preserves_positive_ttl(ttl):
    """Small positive lifetimes retain the existing configured expiry contract."""
    lock = RedisTurnLock(FakeRedis(), ttl=ttl)
    assert lock._ttl == ttl


def test_build_turn_lock_local_returns_lockmap():
    lock = build_turn_lock(TurnLockConfig())  # default local
    assert isinstance(lock, LockMap)


def test_build_turn_lock_none_returns_lockmap():
    assert isinstance(build_turn_lock(None), LockMap)


def test_build_turn_lock_redis_without_config_degrades_to_local():
    registry_marks = []

    class Reg:
        def mark(self, owner):
            registry_marks.append(owner)

        def clear(self, *a):
            pass

    lock = build_turn_lock(
        TurnLockConfig(backend="redis"), None, degraded_registry=Reg()
    )
    # No Redis available -> fail open to a local map, and record the degradation.
    assert isinstance(lock, LockMap)
    assert registry_marks  # a degraded entry was recorded


@pytest.mark.asyncio
async def test_redis_turn_lock_serialises_across_instances():
    """Two independent RedisTurnLocks over one Redis serialise a shared key."""
    redis = FakeRedis()
    a = RedisTurnLock(redis, ttl=5.0, poll_interval=0.01)
    b = RedisTurnLock(redis, ttl=5.0, poll_interval=0.01)

    order = []

    async def worker(lock, label):
        async with lock.get("session-1"):
            order.append(f"{label}-enter")
            await asyncio.sleep(0.05)
            order.append(f"{label}-exit")

    await asyncio.gather(worker(a, "A"), worker(b, "B"))

    # Whoever ran first must fully finish before the other enters.
    assert order[0].endswith("enter")
    assert order[1].endswith("exit")
    first = order[0].split("-")[0]
    second = order[2].split("-")[0]
    assert first != second
    # Lease is released back to Redis after both turns.
    assert redis.store == {}


@pytest.mark.asyncio
async def test_redis_turn_lock_release_is_compare_and_del():
    redis = FakeRedis()
    lock = RedisTurnLock(redis, ttl=5.0, poll_interval=0.01)
    async with lock.get("k"):
        # While held, the key exists under our namespaced prefix.
        assert any("turnlock" in key or key.endswith("k") for key in redis.store)
    assert redis.store == {}


@pytest.mark.asyncio
async def test_redis_turn_lock_release_leaves_other_owner_key():
    """Release is owner-checked: a lease reclaimed by another replica survives."""
    redis = FakeRedis()
    lock = RedisTurnLock(redis, ttl=5.0, poll_interval=0.01)
    async with lock.get("k"):
        # Simulate another replica reclaiming the expired lease mid-turn.
        (redis_key,) = list(redis.store)
        redis.store[redis_key] = "other-owner-token"
    # Our compare-and-del must NOT delete a key we no longer own.
    assert redis.store.get(redis_key) == "other-owner-token"
    # And the release went through the atomic EVAL path.
    assert redis.eval_calls


@pytest.mark.asyncio
async def test_redis_turn_lock_renews_lease_during_long_turn(monkeypatch):
    """A turn longer than ttl keeps the lease via owner-checked renewal."""
    from types import SimpleNamespace
    from praisonai_bot.bots import _redis_turn_lock

    now = [0.0]
    redis = FakeRedis(clock=lambda: now[0])

    async def advance_clock(delay):
        now[0] += delay
        await asyncio.sleep(0)

    # Advance only this module's renewal sleeps and the fake Redis TTL clock.
    # The event loop retains its real clock, so runner pauses cannot expire
    # a 60 ms test lease before the renewal task gets CPU time.
    monkeypatch.setattr(_redis_turn_lock, 'asyncio', SimpleNamespace(
        sleep=advance_clock, ensure_future=asyncio.ensure_future,
        CancelledError=asyncio.CancelledError,
    ))
    lock = RedisTurnLock(redis, ttl=0.06, poll_interval=0.01)
    async with lock.get("k"):
        (redis_key,) = list(redis.store)
        first = redis.store[redis_key]

        async def wait_for_renewals():
            while len(redis.eval_calls) < 12 or now[0] <= 3 * lock._ttl:
                await asyncio.sleep(0)

        await asyncio.wait_for(wait_for_renewals(), timeout=5)
        assert now[0] > 3 * lock._ttl
        # GET applies expiry too; stale dictionary contents cannot pass.
        assert await redis.get(redis_key) == first


@pytest.mark.asyncio
async def test_redis_turn_lock_reclaims_expired_lease():
    """An unrenewed, expired lease becomes reclaimable (no permanent wedge)."""
    redis = FakeRedis()
    a = RedisTurnLock(redis, ttl=0.05, poll_interval=0.01)
    # Manually plant an expiring lease from a "crashed" holder.
    redis_key = a._redis_key("k")
    await redis.set(redis_key, "dead-holder", nx=True, px=50)
    b = RedisTurnLock(redis, ttl=5.0, poll_interval=0.01)
    # b must be able to acquire once the dead holder's lease expires.
    async with b.get("k"):
        assert redis.store.get(redis_key) != "dead-holder"


@pytest.mark.asyncio
@pytest.mark.parametrize('ttl,poll_interval', [(0.03, 0.05), (0.03, 0.5), (0.3, 0.05)])
async def test_renewal_keeps_owner_when_acquisition_poll_is_slow(monkeypatch, ttl, poll_interval):
    """Waiting replicas' polling cadence must not make the holder renew too late."""
    import sys
    from types import SimpleNamespace
    from praisonai_bot.bots import _redis_turn_lock

    now = [0.0]
    # Only this fake Redis uses virtual time; the event-loop clock is unchanged.
    monkeypatch.setattr(sys.modules[__name__], 'time', SimpleNamespace(monotonic=lambda: now[0]))
    redis = FakeRedis()

    async def advance_clock(delay):
        now[0] += delay
        await asyncio.sleep(0)

    monkeypatch.setattr(_redis_turn_lock, 'asyncio', SimpleNamespace(
        sleep=advance_clock, ensure_future=asyncio.ensure_future,
        CancelledError=asyncio.CancelledError,
    ))
    lock = RedisTurnLock(redis, ttl=ttl, poll_interval=poll_interval)
    async with lock.get('session'):
        (key,) = list(redis.store)
        owner = redis.store[key]

        async def wait_for_renewals():
            while len(redis.eval_calls) < 12:
                await asyncio.sleep(0)

        await asyncio.wait_for(wait_for_renewals(), timeout=5)
        assert now[0] > 3 * ttl
        assert await redis.get(key) == owner


@pytest.mark.asyncio
async def test_redis_turn_lock_fails_open_and_serialises_on_outage():
    """A Redis outage must not wedge a turn and must still serialise in-process."""
    marks = []

    class Reg:
        def mark(self, owner):
            marks.append(owner)

        def clear(self, *a):
            pass

    lock = RedisTurnLock(BoomRedis(), ttl=5.0, poll_interval=0.01, degraded_registry=Reg())

    events = []

    async def worker(label):
        async with lock.get("k"):
            events.append(f"{label}-enter")
            await asyncio.sleep(0.03)
            events.append(f"{label}-exit")

    await asyncio.gather(worker("A"), worker("B"))

    # Even with Redis down, the local lock serialises the two turns.
    assert events[0].endswith("enter")
    assert events[1].endswith("exit")
    assert events[0].split("-")[0] != events[2].split("-")[0]
    assert marks  # degradation surfaced


# /stop on a replica that does not run the turn (#6893).

NOTHING_TO_STOP = "ℹ️ No active task to cancel."
SENT_TO_OTHERS = (
    "⏳ No task runs on this gateway replica. A stop request was sent to the others."
)


class StoppableAgent:
    """Works until it is released or its token is set."""

    name = "a"

    def __init__(self):
        self.chat_history = []
        self.started, self.release = threading.Event(), threading.Event()
        self.stopped = None
        self.ignores_stop = False

    def chat(self, prompt, cancel_token=None):
        self.started.set()
        deadline = time.monotonic() + 10
        while not self.release.is_set() and time.monotonic() < deadline:
            if cancel_token is not None and cancel_token.is_set() and not self.ignores_stop:
                self.stopped = cancel_token.reason
                break
            time.sleep(0.005)
        return "answer"


@asynccontextmanager
async def running(manager, user="5", chat="7"):
    """A turn of ``user`` that runs on ``manager`` until the block ends."""
    agent = StoppableAgent()
    turn = asyncio.create_task(manager.chat(agent, user, "hi", chat_id=chat))
    try:
        assert await asyncio.to_thread(agent.started.wait, 10)
        yield agent, turn
    finally:
        agent.release.set()
        await asyncio.wait_for(turn, 10)


async def until(check):
    for _ in range(1000):
        if check():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("timed out")


def stop_keys(redis):
    return [key for key in redis.store if "-stop:" in key]


@pytest.fixture
def replicas(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    # A bot turn changes this process-wide switch; put it back afterwards.
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", True)
    monkeypatch.setattr(_session, "_REMOTE_STOP_POLL_SECONDS", 0.01)
    redis = FakeRedis()
    a, b = (
        BotSessionManager(platform="telegram", turn_lock_map=RedisTurnLock(redis))
        for _ in range(2)
    )
    return redis, a, b


@pytest.mark.asyncio
async def test_stop_request_is_taken_once_and_never_uses_a_lease_key():
    now = [0.0]
    redis = FakeRedis(clock=lambda: now[0])
    lock = RedisTurnLock(redis)
    assert await lock.take_stop("s") is None
    for chat_id in ("7", ""):
        await lock.request_stop("s", chat_id)
        (key,) = redis.store
        assert not key.startswith(lock._prefix)
        assert await lock.take_stop("s") == chat_id
        assert await lock.take_stop("s") is None
    await lock.request_stop("s")
    now[0] = 10.0
    assert await lock.take_stop("s") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_id", ["7", ""])  # some channels name no chat
async def test_stop_on_another_replica_ends_the_run(replicas, chat_id):
    redis, a, b = replicas
    async with running(a) as (agent, turn):
        assert handle_stop_command(b, "5", chat_id) == SENT_TO_OTHERS
        await asyncio.wait_for(asyncio.shield(turn), 5)
        assert agent.stopped == "user_stop_command"
    assert not stop_keys(redis)


@pytest.mark.asyncio
async def test_stop_prefers_the_run_in_its_chat_on_any_replica(replicas, monkeypatch):
    monkeypatch.setattr(_session, "_REMOTE_STOP_POLL_SECONDS", 0.1)
    redis, a, b = replicas
    c = BotSessionManager(platform="telegram", turn_lock_map=RedisTurnLock(redis))
    a._session_scope = c._session_scope = "per_chat"
    async with running(a, chat="-1008") as (other, other_turn), running(c, chat="-1007") as (agent, turn):
        await asyncio.sleep(0.05)  # both runs dropped old requests; ``a`` reads first
        handle_stop_command(b, "5", "-1007")
        await asyncio.wait_for(asyncio.shield(turn), 5)
        assert agent.stopped == "user_stop_command"
        await asyncio.sleep(0.3)
        assert not other_turn.done()
        # No run in the named chat: the sender's other run is cancelled, as locally.
        handle_stop_command(b, "5", "-1009")
        await asyncio.wait_for(asyncio.shield(other_turn), 5)
        assert other.stopped == "user_stop_command"


@pytest.mark.asyncio
async def test_stop_for_another_chat_stays_in_redis_for_the_replica_that_runs_it(replicas, monkeypatch):
    """Not taken out and written again: a failed write would lose it."""
    monkeypatch.setattr(_session, "_REMOTE_STOP_POLL_SECONDS", 0.1)
    redis, a, b = replicas
    async with running(a, chat="-1008") as (other, other_turn):
        await asyncio.sleep(0.05)  # the run dropped old requests
        handle_stop_command(b, "5", "-1009")
        await until(lambda: stop_keys(redis))
        sent = time.monotonic()

        async def failing_set(*args, **kwargs):
            raise RuntimeError("redis down")

        monkeypatch.setattr(redis, "set", failing_set)
        while time.monotonic() < sent + 0.15:  # one poll at least
            assert stop_keys(redis)
            await asyncio.sleep(0.005)
        await asyncio.wait_for(asyncio.shield(other_turn), 5)
        # Every other replica looked at least once before the run in another chat ends.
        assert time.monotonic() - sent >= 0.2
        assert other.stopped == "user_stop_command"
    assert not stop_keys(redis)


@pytest.mark.asyncio
async def test_stop_from_before_the_run_does_not_end_it(replicas):
    redis, a, b = replicas
    assert handle_stop_command(b, "5", "7") == SENT_TO_OTHERS
    await until(lambda: stop_keys(redis))
    async with running(a) as (agent, turn):
        await until(lambda: not stop_keys(redis))
        await asyncio.sleep(0.1)
        assert not turn.done()
    assert agent.stopped is None


@pytest.mark.asyncio
@pytest.mark.parametrize("user,bot_key", [("6", ""), ("5", "other-bot")])
async def test_stop_of_another_user_or_bot_does_not_end_the_run(replicas, user, bot_key):
    redis, a, b = replicas
    b._bot_key = bot_key
    async with running(a) as (agent, turn):
        assert handle_stop_command(b, user, "7") == SENT_TO_OTHERS
        await asyncio.sleep(0.1)
        assert len(stop_keys(redis)) == 1  # nobody took it
        assert not turn.done()
    assert agent.stopped is None


@pytest.mark.asyncio
async def test_local_run_is_cancelled_without_a_redis_request(replicas, monkeypatch):
    _, a, _ = replicas
    sent = []

    async def request_stop(self, scope, chat_id=""):
        sent.append(scope)

    monkeypatch.setattr(RedisTurnLock, "request_stop", request_stop)
    async with running(a) as (agent, turn):
        assert handle_stop_command(a, "5", "7").startswith("✅ Current task cancelled.")
        await asyncio.wait_for(asyncio.shield(turn), 5)
        assert agent.stopped == "user_stop_command"
    assert sent == []


@pytest.mark.asyncio
async def test_local_lock_has_no_watcher_and_keeps_its_answer(replicas):
    manager = BotSessionManager(platform="telegram", turn_lock_map=LockMap())
    async with running(manager):
        assert handle_stop_command(manager, "6", "7") == NOTHING_TO_STOP
        assert not manager._remote_stop_tasks


@pytest.mark.asyncio
async def test_degraded_lock_sends_no_stop_request(replicas):
    redis, _, b = replicas
    b._locks._mark_degraded("redis down")
    assert handle_stop_command(b, "5", "7") == NOTHING_TO_STOP
    assert not b._remote_stop_tasks and not redis.store


def test_stop_without_an_event_loop_sends_no_request(replicas):
    _, _, b = replicas
    assert handle_stop_command(b, "5", "7") == NOTHING_TO_STOP


@pytest.mark.asyncio
async def test_watcher_ends_with_its_run(replicas):
    redis, a, b = replicas
    async with running(a):
        assert len(a._remote_stop_tasks) == 1
    await until(lambda: not a._remote_stop_tasks)
    assert handle_stop_command(b, "5", "7") == SENT_TO_OTHERS
    await asyncio.sleep(0.1)
    assert len(stop_keys(redis)) == 1  # nobody listens any more


@pytest.mark.asyncio
async def test_cancelled_run_that_still_works_takes_no_more_stops(replicas):
    redis, a, b = replicas
    async with running(a) as (agent, turn):
        agent.ignores_stop = True
        handle_stop_command(a, "5", "7")
        await until(lambda: not a._remote_stop_tasks)
        assert handle_stop_command(b, "5", "7") == SENT_TO_OTHERS
        await asyncio.sleep(0.1)
        assert len(stop_keys(redis)) == 1  # left for a run on another replica
        assert not turn.done()


@pytest.mark.asyncio
async def test_watcher_ends_when_redis_hangs(replicas, monkeypatch):
    redis, a, _ = replicas
    monkeypatch.setattr(_session, "_REMOTE_STOP_TIMEOUT_SECONDS", 0.01)

    async def hanging_get(key):
        await asyncio.Event().wait()

    monkeypatch.setattr(redis, "get", hanging_get)
    async with running(a):
        assert len(a._remote_stop_tasks) == 1
    await until(lambda: not a._remote_stop_tasks)


@pytest.mark.asyncio
async def test_watcher_survives_a_redis_error(replicas, monkeypatch):
    redis, a, b = replicas
    reads, get = [], redis.get

    async def flaky_get(key):
        reads.append(key)
        if len(reads) <= 2:
            raise RuntimeError("redis down")
        return await get(key)

    monkeypatch.setattr(redis, "get", flaky_get)
    async with running(a) as (agent, turn):
        await until(lambda: len(reads) > 3)
        assert handle_stop_command(b, "5", "7") == SENT_TO_OTHERS
        await asyncio.wait_for(asyncio.shield(turn), 5)
        assert agent.stopped == "user_stop_command"


@pytest.mark.asyncio
async def test_failed_stop_request_is_logged(replicas, monkeypatch, caplog):
    redis, _, b = replicas

    async def failing_set(*args, **kwargs):
        raise RuntimeError("redis down")

    monkeypatch.setattr(redis, "set", failing_set)
    with caplog.at_level("WARNING", logger=_session.__name__):
        assert handle_stop_command(b, "5", "7") == SENT_TO_OTHERS
        await until(lambda: not b._remote_stop_tasks)
    assert "Failed to send a stop request" in caplog.text


# Issue #9204 — configurable degrade posture for the distributed turn lock.


def test_turn_lock_config_degrade_mode_roundtrip_and_validation():
    default = TurnLockConfig.from_dict({})
    assert default.degrade_mode == "fail_open"
    assert default.fail_closed_wait == 5.0

    parsed = TurnLockConfig.from_dict(
        {"backend": "redis", "degrade_mode": "fail_closed", "fail_closed_wait": 2.5}
    )
    assert parsed.degrade_mode == "fail_closed"
    assert parsed.fail_closed_wait == 2.5
    assert parsed.to_dict()["degrade_mode"] == "fail_closed"
    assert parsed.to_dict()["fail_closed_wait"] == 2.5

    with pytest.raises(ValueError, match="degrade_mode"):
        TurnLockConfig(degrade_mode="sometimes")
    with pytest.raises(ValueError, match="fail_closed_wait"):
        TurnLockConfig(fail_closed_wait=-1)


def test_build_turn_lock_fail_closed_without_redis_refuses():
    marks = []

    class Reg:
        def mark(self, owner):
            marks.append(owner)

        def clear(self, *a):
            pass

    lock = build_turn_lock(
        TurnLockConfig(backend="redis", degrade_mode="fail_closed"),
        None,
        degraded_registry=Reg(),
    )
    assert isinstance(lock, RedisTurnLock)
    assert marks

    async def run():
        with pytest.raises(TurnLockUnavailableError, match="turn lock"):
            async with lock.get("k"):
                pass

    asyncio.run(run())


@pytest.mark.asyncio
async def test_redis_turn_lock_fail_closed_refuses_after_bounded_wait():
    marks = []
    clears = []

    class Reg:
        def mark(self, owner):
            marks.append(owner)

        def clear(self, *a):
            clears.append(a)

    lock = RedisTurnLock(
        BoomRedis(),
        ttl=5.0,
        poll_interval=0.01,
        degraded_registry=Reg(),
        degrade_mode="fail_closed",
        fail_closed_wait=0.0,
        clock=lambda: 100.0,
    )
    with pytest.raises(TurnLockUnavailableError, match="distributed turn lock unavailable"):
        async with lock.get("k"):
            pass

    assert marks and not clears
    # The in-process lock was released, so a later attempt is not wedged.
    assert not lock._local.get("k").locked()


@pytest.mark.asyncio
async def test_redis_turn_lock_fail_closed_recovers_within_wait():
    class FlakyRedis(FakeRedis):
        def __init__(self, failures):
            super().__init__()
            self.failures = failures

        async def set(self, *a, **k):
            if self.failures:
                self.failures -= 1
                raise RuntimeError("redis down")
            return await super().set(*a, **k)

    clears = []

    class Reg:
        def mark(self, owner):
            pass

        def clear(self, *a):
            clears.append(a)

    redis = FlakyRedis(2)
    ticks = iter(range(1000))
    lock = RedisTurnLock(
        redis,
        ttl=5.0,
        poll_interval=0.001,
        degraded_registry=Reg(),
        degrade_mode="fail_closed",
        fail_closed_wait=10.0,
        clock=lambda: float(next(ticks)),
    )
    async with lock.get("k") as lease:
        assert lease.degraded is False
        assert redis.store
    assert clears  # degradation cleared once Redis recovered
    assert not redis.store  # lease released


@pytest.mark.asyncio
async def test_fail_open_lease_reports_degraded_flag():
    lock = RedisTurnLock(BoomRedis(), ttl=5.0, poll_interval=0.01)
    async with lock.get("k") as lease:
        assert lease.degraded is True
    assert lock._degraded

    healthy = RedisTurnLock(FakeRedis(), ttl=5.0, poll_interval=0.01)
    async with healthy.get("k") as lease:
        assert lease.degraded is False
    assert not healthy._degraded


def test_turn_lock_config_and_lock_reject_non_finite_wait():
    for bad in (float("inf"), float("nan"), float("-inf")):
        with pytest.raises(ValueError, match="fail_closed_wait"):
            TurnLockConfig(fail_closed_wait=bad)
        with pytest.raises(ValueError, match="fail_closed_wait"):
            TurnLockConfig.from_dict({"fail_closed_wait": bad})
        with pytest.raises(ValueError, match="fail_closed_wait"):
            RedisTurnLock(FakeRedis(), fail_closed_wait=bad)
    # Zero stays valid for an immediate refusal.
    assert TurnLockConfig(fail_closed_wait=0.0).fail_closed_wait == 0.0


@pytest.mark.asyncio
async def test_fail_closed_outage_budget_starts_at_first_error():
    class Clock:
        now = 0.0

        def __call__(self):
            return self.now

    class ScriptedRedis(FakeRedis):
        def __init__(self, clock):
            super().__init__()
            self.clock = clock
            self.actions = ["busy", "error", "ok"]

        async def set(self, key, value, nx=False, px=None):
            action = self.actions.pop(0)
            if action == "busy":
                # Healthy contention for another replica takes longer than the
                # outage wait before Redis errors for the first time.
                self.clock.now += 6.0
                return None
            if action == "error":
                raise RuntimeError("redis down")
            return await super().set(key, value, nx=nx, px=px)

    clock = Clock()
    redis = ScriptedRedis(clock)
    lock = RedisTurnLock(
        redis,
        ttl=5.0,
        poll_interval=0.001,
        degrade_mode="fail_closed",
        fail_closed_wait=5.0,
        clock=clock,
    )

    async with lock.get("k") as lease:
        assert lease.degraded is False
    assert redis.actions == []


@pytest.mark.asyncio
async def test_fail_closed_recovers_own_lease_after_lost_set_reply():
    class LostReplyRedis(FakeRedis):
        def __init__(self):
            super().__init__()
            self.lost = True

        async def set(self, key, value, nx=False, px=None):
            if self.lost:
                self.lost = False
                await super().set(key, value, nx=nx, px=px)
                raise RuntimeError("connection lost after SET")
            return await super().set(key, value, nx=nx, px=px)

    lock = RedisTurnLock(
        LostReplyRedis(),
        ttl=5.0,
        poll_interval=0.001,
        degrade_mode="fail_closed",
        fail_closed_wait=1.0,
    )

    async def acquire():
        async with lock.get("k") as lease:
            return lease.degraded

    # Recovering the token we already wrote must not wait out the 5s TTL.
    assert await asyncio.wait_for(acquire(), timeout=0.5) is False


@pytest.mark.asyncio
async def test_fail_closed_schedule_append_retries_after_refusal():
    class FailOnceRedis(FakeRedis):
        def __init__(self):
            super().__init__()
            self.fail = True

        async def set(self, key, value, nx=False, px=None):
            if self.fail:
                self.fail = False
                raise RuntimeError("redis down")
            return await super().set(key, value, nx=nx, px=px)

    redis = FailOnceRedis()
    lock = RedisTurnLock(
        redis,
        ttl=5.0,
        poll_interval=0.001,
        degrade_mode="fail_closed",
        fail_closed_wait=0.0,
    )
    manager = BotSessionManager(platform="telegram", turn_lock_map=lock)
    manager._APPEND_RETRY_INITIAL_SECONDS = 0.001
    manager._APPEND_RETRY_MAX_SECONDS = 0.005

    await manager._append_delivered_exchange("user-1", "question", "reply")
    assert manager._pending_append_tasks  # refusal scheduled a retry
    tasks = list(manager._pending_append_tasks)
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)

    history = manager._read_exported_history("user-1")
    assert [row["role"] for row in history] == ["user", "assistant"]
    assert history[0]["content"] == "question"
    assert history[1]["content"] == "reply"


@pytest.mark.asyncio
async def test_fail_closed_outage_budget_resets_after_redis_answers():
    class Clock:
        now = 0.0

        def __call__(self):
            return self.now

    class ScriptedRedis(FakeRedis):
        def __init__(self, clock):
            super().__init__()
            self.clock = clock
            self.actions = ["error", "busy", "error", "ok"]

        async def set(self, key, value, nx=False, px=None):
            action = self.actions.pop(0)
            if action == "error":
                raise RuntimeError("redis down")
            if action == "busy":
                # Redis answers, then healthy contention outlasts the wait.
                self.clock.now += 10.0
                return None
            return await super().set(key, value, nx=nx, px=px)

    clock = Clock()
    redis = ScriptedRedis(clock)
    lock = RedisTurnLock(
        redis,
        ttl=5.0,
        poll_interval=0.001,
        degrade_mode="fail_closed",
        fail_closed_wait=5.0,
        clock=clock,
    )

    async with lock.get("k") as lease:
        assert lease.degraded is False
    assert redis.actions == []


@pytest.mark.asyncio
async def test_renew_remote_reports_whether_lease_is_still_owned():
    redis = FakeRedis()
    lock = RedisTurnLock(redis, ttl=5.0)
    key = lock._redis_key("k")

    assert await lock._renew_remote(key, "me", 1000) is False
    redis.store[key] = "me"
    redis._expiry[key] = redis._clock() + 5
    assert await lock._renew_remote(key, "me", 1000) is True
    redis.store[key] = "other"
    assert await lock._renew_remote(key, "me", 1000) is False

    class NoEvalRedis:
        def __init__(self):
            self.store = {}

        async def eval(self, *args):
            raise RuntimeError("eval unsupported")

        async def get(self, key):
            return self.store.get(key)

        async def set(self, key, value, nx=False, px=None):
            if nx and key in self.store:
                return None
            self.store[key] = value
            return True

    fallback = NoEvalRedis()
    fallback_lock = RedisTurnLock(fallback, ttl=5.0)
    assert await fallback_lock._renew_remote("k", "me", 1000) is False
    fallback.store["k"] = "me"
    assert await fallback_lock._renew_remote("k", "me", 1000) is True


@pytest.mark.asyncio
async def test_fail_closed_schedule_append_discarded_after_reset():
    class FailOnceRedis(FakeRedis):
        def __init__(self):
            super().__init__()
            self.fail = True

        async def set(self, key, value, nx=False, px=None):
            if self.fail:
                self.fail = False
                raise RuntimeError("redis down")
            return await super().set(key, value, nx=nx, px=px)

    lock = RedisTurnLock(
        FailOnceRedis(),
        ttl=5.0,
        poll_interval=0.001,
        degrade_mode="fail_closed",
        fail_closed_wait=0.0,
    )
    manager = BotSessionManager(platform="telegram", turn_lock_map=lock)
    manager._APPEND_RETRY_INITIAL_SECONDS = 0.01
    manager._APPEND_RETRY_MAX_SECONDS = 0.01
    key = manager._storage_key("user-1")

    await manager._append_delivered_exchange(key, "question", "reply")
    assert manager._pending_append_tasks
    tasks = list(manager._pending_append_tasks)
    manager.reset("user-1")
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)

    assert manager._read_exported_history(key) == []


@pytest.mark.asyncio
async def test_recover_own_lease_requires_atomic_eval():
    redis = FakeRedis()
    lock = RedisTurnLock(redis, ttl=5.0)
    lease = lock.get("k")
    key = lease._redis_key

    assert await lease._recover_own_lease(1000) is False
    redis.store[key] = lease._token
    redis._expiry[key] = redis._clock() + 5
    assert await lease._recover_own_lease(1000) is True

    class NoEvalRedis:
        def __init__(self, token):
            self.store = {key: token}

        async def eval(self, *args):
            raise RuntimeError("EVAL unavailable")

        async def get(self, redis_key):
            return self.store.get(redis_key)

        async def set(self, redis_key, value, nx=False, px=None):
            self.store[redis_key] = value
            return True

    noeval_lease = RedisTurnLock(NoEvalRedis(""), ttl=5.0).get("k")
    noeval_lease._lock._client.store[key] = noeval_lease._token
    assert await noeval_lease._recover_own_lease(1000) is False


@pytest.mark.asyncio
async def test_append_discarded_when_reset_during_acquisition():
    manager = BotSessionManager(platform="telegram")
    key = manager._storage_key("user-1")

    class ResetOnEnterLock:
        def get(self, _key):
            return self

        async def __aenter__(self):
            manager.reset("user-1")
            return self

        async def __aexit__(self, *exc):
            return None

    manager._locks = ResetOnEnterLock()
    await manager._append_delivered_exchange(key, "question", "reply")
    assert manager._read_exported_history(key) == []


@pytest.mark.asyncio
async def test_refused_appends_preserve_order_while_worker_recovers():
    class FailOnceRedis(FakeRedis):
        def __init__(self):
            super().__init__()
            self.fail = True

        async def set(self, key, value, nx=False, px=None):
            if self.fail:
                self.fail = False
                raise RuntimeError("redis down")
            return await super().set(key, value, nx=nx, px=px)

    lock = RedisTurnLock(
        FailOnceRedis(),
        ttl=5.0,
        poll_interval=0.001,
        degrade_mode="fail_closed",
        fail_closed_wait=0.0,
    )
    manager = BotSessionManager(platform="telegram", turn_lock_map=lock)
    manager._APPEND_RETRY_INITIAL_SECONDS = 0.01
    manager._APPEND_RETRY_MAX_SECONDS = 0.01
    key = manager._storage_key("user-1")

    await manager._append_delivered_exchange(key, "older", "old-reply")
    assert manager._pending_append_tasks
    tasks = list(manager._pending_append_tasks)
    await manager._append_delivered_exchange(key, "newer", "new-reply")
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)

    history = manager._read_exported_history(key)
    assert [row["content"] for row in history] == [
        "older",
        "old-reply",
        "newer",
        "new-reply",
    ]


@pytest.mark.asyncio
async def test_overlapping_append_reserves_order_before_first_wait():
    from praisonai_bot.bots._redis_turn_lock import TurnLockUnavailableError

    entered = asyncio.Event()
    release = asyncio.Event()

    class FirstRefusesLock:
        def __init__(self):
            self.calls = 0

        def get(self, _key):
            return self

        async def __aenter__(self):
            self.calls += 1
            if self.calls == 1:
                entered.set()
                await release.wait()
                raise TurnLockUnavailableError("turn lock unavailable")
            return self

        async def __aexit__(self, *exc):
            return None

    manager = BotSessionManager(platform="telegram", turn_lock_map=FirstRefusesLock())
    manager._APPEND_RETRY_INITIAL_SECONDS = 0.001
    manager._APPEND_RETRY_MAX_SECONDS = 0.001
    key = manager._storage_key("user-1")

    older = asyncio.create_task(manager._append_delivered_exchange(key, "older", "old-reply"))
    await asyncio.wait_for(entered.wait(), timeout=1.0)  # older is waiting in acquisition
    newer = asyncio.create_task(manager._append_delivered_exchange(key, "newer", "new-reply"))
    await asyncio.wait_for(newer, timeout=1.0)  # newer is queued behind older
    release.set()
    await asyncio.wait_for(older, timeout=1.0)
    tasks = list(manager._pending_append_tasks)
    if tasks:
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)

    history = manager._read_exported_history(key)
    assert [row["content"] for row in history] == [
        "older",
        "old-reply",
        "newer",
        "new-reply",
    ]


@pytest.mark.asyncio
async def test_failed_queued_head_keeps_later_exchange():
    class FailOnceRedis(FakeRedis):
        def __init__(self):
            super().__init__()
            self.fail = True

        async def set(self, key, value, nx=False, px=None):
            if self.fail:
                self.fail = False
                raise RuntimeError("redis down")
            return await super().set(key, value, nx=nx, px=px)

    lock = RedisTurnLock(
        FailOnceRedis(),
        ttl=5.0,
        poll_interval=0.001,
        degrade_mode="fail_closed",
        fail_closed_wait=0.0,
    )
    manager = BotSessionManager(platform="telegram", turn_lock_map=lock)
    manager._APPEND_RETRY_INITIAL_SECONDS = 0.01
    manager._APPEND_RETRY_MAX_SECONDS = 0.01
    key = manager._storage_key("user-1")

    original = manager._append_delivered_exchange_locked
    calls = {"older": 0}

    async def fail_first_head(k, prompt, result, token=None):
        if prompt == "older":
            calls["older"] += 1
            if calls["older"] == 2:  # the initial attempt refuses on Redis first
                raise OSError("history store unavailable")
        return await original(k, prompt, result, token)

    manager._append_delivered_exchange_locked = fail_first_head

    await manager._append_delivered_exchange(key, "older", "old-reply")
    assert manager._pending_append_tasks
    tasks = list(manager._pending_append_tasks)
    await manager._append_delivered_exchange(key, "newer", "new-reply")
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)

    history = manager._read_exported_history(key)
    assert [row["content"] for row in history] == ["newer", "new-reply"]


@pytest.mark.asyncio
async def test_drain_stops_pending_append_workers():
    class DownRedis:
        async def set(self, *args, **kwargs):
            raise RuntimeError("redis down")

    lock = RedisTurnLock(
        DownRedis(),
        ttl=5.0,
        poll_interval=0.001,
        degrade_mode="fail_closed",
        fail_closed_wait=0.0,
    )
    manager = BotSessionManager(platform="telegram", turn_lock_map=lock)
    manager._APPEND_RETRY_INITIAL_SECONDS = 0.01
    manager._APPEND_RETRY_MAX_SECONDS = 0.01
    key = manager._storage_key("user-1")

    await manager._append_delivered_exchange(key, "question", "reply")
    assert manager._pending_append_tasks
    await manager.drain(timeout=0.05)

    assert not manager._pending_append_tasks
    assert not manager._pending_append_queues
    assert manager._read_exported_history(key) == []


@pytest.mark.asyncio
async def test_queued_exchange_survives_initial_append_error():
    entered = asyncio.Event()
    release = asyncio.Event()

    class FirstFailsHardLock:
        def __init__(self):
            self.calls = 0

        def get(self, _key):
            return self

        async def __aenter__(self):
            self.calls += 1
            if self.calls == 1:
                entered.set()
                await release.wait()
                raise OSError("history store unavailable")
            return self

        async def __aexit__(self, *exc):
            return None

    manager = BotSessionManager(platform="telegram", turn_lock_map=FirstFailsHardLock())
    manager._APPEND_RETRY_INITIAL_SECONDS = 0.001
    manager._APPEND_RETRY_MAX_SECONDS = 0.001
    key = manager._storage_key("user-1")

    older = asyncio.create_task(manager._append_delivered_exchange(key, "older", "old-reply"))
    await asyncio.wait_for(entered.wait(), timeout=1.0)
    newer = asyncio.create_task(manager._append_delivered_exchange(key, "newer", "new-reply"))
    await asyncio.wait_for(newer, timeout=1.0)
    release.set()
    with pytest.raises(OSError):
        await asyncio.wait_for(older, timeout=1.0)
    tasks = list(manager._pending_append_tasks)
    if tasks:
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)

    history = manager._read_exported_history(key)
    assert [row["content"] for row in history] == ["newer", "new-reply"]
