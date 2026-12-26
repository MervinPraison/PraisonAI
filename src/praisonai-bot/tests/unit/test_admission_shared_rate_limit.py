"""Per-user budget shared across gateway replicas via a SQLite or Redis store (#7061)."""

import asyncio
import sqlite3
import sys
import threading
import time
import traceback
import types

import pytest

from praisonai_bot.bots._admission import (
    AdmissionRejected,
    SharedRateLimitPolicy,
    build_admission_gate,
    build_admission_store,
    build_rate_limit_policy,
)
from praisonai_bot.bots._delivery_control_store import DeliveryControlStore


async def _turn(gate, user):
    async with gate.admit(session_id=user):
        return "ran"


def _run_turns(gate, user, n):
    async def run():
        ok = 0
        for _ in range(n):
            try:
                await _turn(gate, user)
                ok += 1
            except AdmissionRejected:
                pass
        return ok

    return asyncio.run(run())


def test_no_store_keeps_in_process_policy():
    from praisonaiagents.gateway import SlidingWindowRateLimitPolicy

    assert build_admission_store(None) is None
    assert build_admission_store({}) is None
    pol = build_rate_limit_policy(3)
    assert isinstance(pol, SlidingWindowRateLimitPolicy)


def test_two_gates_on_one_store_share_one_budget(tmp_path):
    db = str(tmp_path / "admission.sqlite")
    # Two "replicas": independent gates, each with its own store handle.
    gate_a = build_admission_gate(
        per_user_per_minute=3, admission_store=build_admission_store({"store": db})
    )
    gate_b = build_admission_gate(
        per_user_per_minute=3,
        admission_store=build_admission_store(
            {"store": {"backend": "sqlite", "path": db}}
        ),
    )
    assert isinstance(gate_a._rate_limit_policy, SharedRateLimitPolicy)

    assert _run_turns(gate_a, "alice", 2) == 2
    # Replica B sees alice's spent budget: only one more is allowed.
    assert _run_turns(gate_b, "alice", 3) == 1
    assert _run_turns(gate_a, "alice", 1) == 0
    # Other users keep their own budget.
    assert _run_turns(gate_b, "bob", 1) == 1
    assert gate_b.stats()["per_user_per_minute"] == 3


def test_rejection_carries_retry_after(tmp_path):
    store = DeliveryControlStore(tmp_path / "a.sqlite")
    gate = build_admission_gate(per_user_per_minute=1, admission_store=store)

    async def run():
        await _turn(gate, "u")
        with pytest.raises(AdmissionRejected) as exc:
            await _turn(gate, "u")
        return exc.value

    rej = asyncio.run(run())
    assert rej.retry_after is not None and 1 <= rej.retry_after <= 60


@pytest.mark.asyncio
async def test_shared_store_check_runs_off_the_event_loop(tmp_path, monkeypatch):
    store = DeliveryControlStore(tmp_path / "admission.sqlite")
    gate = build_admission_gate(per_user_per_minute=1, admission_store=store)
    checks = []
    original = store.rate_window_hit

    def record_thread(*args, **kwargs):
        checks.append(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "rate_window_hit", record_thread)
    assert await _turn(gate, "user") == "ran"
    with pytest.raises(AdmissionRejected):
        await _turn(gate, "user")
    assert len(checks) == 2
    assert all(thread_id != threading.get_ident() for thread_id in checks)


def test_window_resets_and_expired_rows_are_reclaimed(tmp_path):
    store = DeliveryControlStore(tmp_path / "a.sqlite")
    hit = store.rate_window_hit
    assert hit("ingress", "u", now=100.0, max_requests=1, window_seconds=60) is None
    retry = hit("ingress", "u", now=110.0, max_requests=1, window_seconds=60)
    assert retry == pytest.approx(50.0)
    # After the window, the user is allowed again and old rows are swept.
    hit("ingress", "other", now=100.0, max_requests=1, window_seconds=60)
    assert hit("ingress", "u", now=160.0, max_requests=1, window_seconds=60) is None
    conn = sqlite3.connect(str(store.path))
    try:
        rows = conn.execute("SELECT identity FROM admission_rate_window").fetchall()
    finally:
        conn.close()
    assert rows == [("u",)]


def test_budget_is_atomic_across_store_handles(tmp_path):
    # Each "replica" has its own store instance (own in-process lock), so only
    # SQLite's BEGIN IMMEDIATE serialises them, as across processes.
    db = str(tmp_path / "shared.sqlite")
    stores = [DeliveryControlStore(db) for _ in range(3)]
    results = []

    def worker(store):
        allowed = 0
        for _ in range(8):
            if store.rate_window_hit(
                "ingress", "alice", now=1000.0, max_requests=10, window_seconds=60
            ) is None:
                allowed += 1
        results.append(allowed)

    threads = [threading.Thread(target=worker, args=(s,)) for s in stores]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert sum(results) == 10


@pytest.mark.parametrize(
    "cfg",
    [
        "not-a-mapping",
        False,
        {"bogus": 1},
        {"store": None},
        {"store": ""},
        {"store": " "},
        {"store": {}},
        {"store": {"backend": "redis"}},
        {"store": {"backend": "sqlite"}},
        {"store": 5},
    ],
)
def test_invalid_admission_config_fails_fast(cfg):
    with pytest.raises(ValueError):
        build_admission_store(cfg)


def test_invalid_admission_database_surfaces_as_config_error(tmp_path):
    with pytest.raises(ValueError, match="gateway.admission.store"):
        build_admission_store({"store": str(tmp_path)})


@pytest.mark.asyncio
async def test_store_outage_refuses_work_and_recovers(tmp_path, monkeypatch):
    store = DeliveryControlStore(tmp_path / "admission.sqlite")
    gate = build_admission_gate(per_user_per_minute=1, admission_store=store)

    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(store, "rate_window_hit", unavailable)
        with pytest.raises(AdmissionRejected, match="temporarily unavailable"):
            await _turn(gate, "alice")
    assert await _turn(gate, "alice") == "ran"
    with pytest.raises(AdmissionRejected, match="Rate limit reached"):
        await _turn(gate, "alice")


# ── Redis store: one budget for replicas on different hosts ──────────

REDIS_URL = "redis://:s3cret@cache.internal:6379/0"


class FakeRedis:
    """In-memory result of the store's Lua script; the script itself is not run."""

    def __init__(self):
        self.data = {}  # key -> (count, expires_at)
        self.fail = False
        self.connects = []  # (url, options) of each from_url call

    def from_url(self, url, **options):
        self.connects.append((url, options))
        return self

    def eval(self, script, numkeys, key, window_ms):
        assert numkeys == 1
        if self.fail:
            raise ConnectionError("redis down")
        now = time.time()
        count, expires_at = self.data.get(key, (0, 0.0))
        if now >= expires_at:
            count, expires_at = 0, now + int(window_ms) / 1000
        self.data[key] = (count + 1, expires_at)
        return [count + 1, int((expires_at - now) * 1000)]


@pytest.fixture
def fake_redis(monkeypatch):
    """Stand in for the optional ``redis`` package, installed or not."""
    fake = FakeRedis()
    module = types.ModuleType("redis")
    module.Redis = fake
    monkeypatch.setitem(sys.modules, "redis", module)
    return fake


def _redis_gate(limit):
    store = build_admission_store({"store": {"backend": "redis", "url": REDIS_URL}})
    return build_admission_gate(per_user_per_minute=limit, admission_store=store)


def _redis_config_error(cfg):
    """The message of the config error; the URL must not show in its traceback."""
    with pytest.raises(ValueError, match=r"^gateway\.admission\.store") as exc:
        build_admission_store({"store": cfg})
    shown = "".join(traceback.format_exception(exc.value))
    assert "s3cret" not in shown and "cache.internal" not in shown
    return str(exc.value)


def test_redis_replicas_share_one_budget(fake_redis):
    gate_a, gate_b = _redis_gate(3), _redis_gate(3)
    assert isinstance(gate_a._rate_limit_policy, SharedRateLimitPolicy)
    assert gate_a._rate_limit_policy._store is not gate_b._rate_limit_policy._store

    assert _run_turns(gate_a, "alice", 2) == 2
    assert _run_turns(gate_b, "alice", 3) == 1
    assert _run_turns(gate_a, "alice", 1) == 0
    # Other users keep their own budget.
    assert _run_turns(gate_b, "bob", 1) == 1
    assert set(fake_redis.data) == {
        "praison:admission:ingress:alice",
        "praison:admission:ingress:bob",
    }
    # A hung server must not hold a turn for long.
    options = {"decode_responses": True, "socket_timeout": 0.5, "socket_connect_timeout": 0.5}
    assert fake_redis.connects == [(REDIS_URL, options)] * 2


@pytest.mark.asyncio
async def test_redis_rejection_has_retry_after_and_window_reopens(fake_redis, advance_time):
    gate = _redis_gate(1)
    assert await _turn(gate, "u") == "ran"
    advance_time(20)
    with pytest.raises(AdmissionRejected, match="Rate limit reached") as exc:
        await _turn(gate, "u")
    assert 30 <= exc.value.retry_after <= 40
    advance_time(41)
    assert await _turn(gate, "u") == "ran"


@pytest.mark.parametrize("ttl_ms, retry", [(1500, 1.5), (0, 0.0)])
def test_redis_store_returns_seconds_until_the_window_ends(ttl_ms, retry):
    from praisonai_bot.bots._redis_admission_store import RedisAdmissionStore

    client = types.SimpleNamespace(eval=lambda *args: [2, ttl_ms])
    hit = RedisAdmissionStore(client).rate_window_hit
    # 0.0 is still a rejection: only ``None`` means allowed.
    assert hit("ingress", "u", now=0.0, max_requests=1, window_seconds=60) == retry
    assert hit("ingress", "u", now=0.0, max_requests=2, window_seconds=60) is None


@pytest.mark.asyncio
async def test_redis_outage_refuses_work_and_recovers(fake_redis):
    fake_redis.fail = True
    gate = _redis_gate(1)  # Redis is not contacted at start.
    with pytest.raises(AdmissionRejected, match="temporarily unavailable"):
        await _turn(gate, "alice")
    fake_redis.fail = False
    assert await _turn(gate, "alice") == "ran"
    with pytest.raises(AdmissionRejected, match="Rate limit reached"):
        await _turn(gate, "alice")


@pytest.mark.parametrize("url", [None, "", " ", 5])
def test_redis_store_needs_a_url(fake_redis, url):
    assert "url is required" in _redis_config_error({"backend": "redis", "url": url})


def test_redis_missing_package_is_a_config_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "redis", None)  # makes the import fail
    message = _redis_config_error({"backend": "redis", "url": REDIS_URL})
    assert 'pip install "praisonai-bot[gateway]"' in message


def test_redis_invalid_url_is_a_config_error_without_the_url(fake_redis, monkeypatch):
    def from_url(url, **options):
        raise ValueError(f"cannot parse {url}")

    monkeypatch.setattr(fake_redis, "from_url", from_url)
    assert "not a valid" in _redis_config_error({"backend": "redis", "url": REDIS_URL})


@pytest.mark.parametrize(
    "cfg", [REDIS_URL, f" {REDIS_URL.replace('redis', 'REDISS')}", {"path": REDIS_URL}]
)
def test_redis_url_is_not_a_sqlite_path(tmp_path, monkeypatch, cfg):
    monkeypatch.chdir(tmp_path)
    assert "backend: redis" in _redis_config_error(cfg)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("cfg", [{"backend": REDIS_URL}, [REDIS_URL]])
def test_misplaced_redis_url_is_not_echoed(cfg):
    _redis_config_error(cfg)


def test_unsupported_backend_names_both_backends():
    message = _redis_config_error({"backend": "memcached"})
    assert "'sqlite'" in message and "'redis'" in message
