"""The async client belongs to one event loop: one per loop, closed with it, no orphan aclose tasks (#5858)."""

import asyncio
import copy
import gc
import json
import os
import subprocess
import sys
import threading
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("openai")

from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.utils.async_bridge import run_coroutine_from_any_context

_COMPLETION = json.dumps({
    "id": "x", "object": "chat.completion", "created": 0, "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "hi"}}],
}).encode()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive so pooled connections stay open

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(_COMPLETION)))
        self.end_headers()
        self.wfile.write(_COMPLETION)

    def log_message(self, *args):
        pass


@pytest.fixture
def client():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield OpenAIClient(api_key="k", base_url=f"http://127.0.0.1:{server.server_port}/v1")
    finally:
        server.shutdown()
        server.server_close()


def test_sync_calls_across_loops_leave_no_orphan_aclose_task(client):
    errors = []
    gc.collect()  # clients that earlier tests left would close on this test's loop

    async def call():
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, ctx: errors.append(ctx)
        )
        # Accessing async_client on a new loop drops the client bound to the
        # previous (closed) loop; collecting it must not schedule aclose here.
        async_client = client.async_client
        gc.collect()
        await asyncio.sleep(0.05)
        r = await async_client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "x"}]
        )
        return r.choices[0].message.content

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)
        for _ in range(3):
            assert run_coroutine_from_any_context(call()) == "hi"
            gc.collect()
    assert errors == []


def test_sync_close_does_not_create_unawaited_coroutine(client):
    async def touch():
        return client.async_client

    run_coroutine_from_any_context(touch())
    # Record rather than raise: an unawaited-coroutine warning is emitted from
    # the coroutine finaliser, where "error" is routed to sys.unraisablehook
    # and would not fail the test.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        client.close()
        gc.collect()
    assert not [w for w in caught if "never awaited" in str(w.message)]
    assert client._async_client is None


@pytest.fixture(params=["sdk", "native"])
def any_client(client, request, monkeypatch):
    """The shared client on both routes; ``built`` counts the async clients it makes."""
    from praisonaiagents.llm import openai_client as module
    monkeypatch.setenv("PRAISONAI_NATIVE", "1" if request.param == "native" else "0")
    real, client.built = module._fast_or_sdk, []

    def counting(owner, build, is_async):
        made = real(owner, build, is_async)
        if is_async:
            client.built.append(made)
        return made
    monkeypatch.setattr(module, "_fast_or_sdk", counting)
    return client


async def _ask(client):
    r = await client.async_client.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "x"}])
    return r.choices[0].message.content


async def _get(client):
    return client.async_client


class _LoopThread:
    """A thread with one long-lived event loop, as each thread that calls ``agent.chat()`` has."""

    def __enter__(self):
        self.loop, self._pool = asyncio.new_event_loop(), ThreadPoolExecutor(1)
        return self

    def __exit__(self, *exc_info):
        self._pool.submit(self.loop.run_until_complete, self.loop.shutdown_asyncgens()).result()
        self._pool.submit(self.loop.close).result()
        self._pool.shutdown()

    def run(self, coro):
        return self._pool.submit(self.loop.run_until_complete, coro).result(30)


def test_threads_taking_turns_build_one_async_client_each(any_client):
    with _LoopThread() as one, _LoopThread() as two:
        for _ in range(5):
            assert one.run(_ask(any_client)) == two.run(_ask(any_client)) == "hi"
        asyncio.run(_ask(any_client))  # a loop that comes and goes costs the others nothing
        assert one.run(_ask(any_client)) == two.run(_ask(any_client)) == "hi"
        assert one.run(_get(any_client)) is not two.run(_get(any_client))
    assert len(any_client.built) == 3


def test_a_loop_closes_its_client_when_it_shuts_down(any_client):
    with _LoopThread() as other:
        others = other.run(_get(any_client))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(3):
                assert asyncio.run(_ask(any_client)) == "hi"
            gc.collect()
        assert [c.is_closed() for c in any_client.built] == [False, True, True, True]
        assert other.run(_get(any_client)) is others
    assert others.is_closed()
    assert not [str(w.message) for w in caught if "unclosed" in str(w.message) or "never" in str(w.message)]


def test_a_client_first_read_outside_a_loop_is_kept_and_closed_too(any_client):
    first = any_client.async_client
    with _LoopThread() as one, _LoopThread() as two:
        assert one.run(_get(any_client)) is first
        assert two.run(_get(any_client)) is not first
        assert one.run(_get(any_client)) is first
    assert first.is_closed()


def test_an_ended_thread_and_a_dropped_client_are_not_kept(client):
    loops, noise = [], []

    def turn():  # ends without closing its loop
        loop = asyncio.new_event_loop()
        loops.append(weakref.ref(loop))
        assert loop.run_until_complete(_ask(client)) == "hi"

    with warnings.catch_warnings(record=True) as caught, _LoopThread() as live:
        warnings.simplefilter("always", RuntimeWarning)
        hook, sys.unraisablehook = sys.unraisablehook, noise.append
        try:
            for _ in range(3):
                thread = threading.Thread(target=turn)
                thread.start()
                thread.join()
            live.run(_ask(client))  # now the last loop used is the live one
            gc.collect()
            assert [ref() for ref in loops] == [None] * 3

            other = OpenAIClient(api_key="k", base_url=client.base_url)
            theirs = weakref.ref(live.run(_get(other)))
            del other
            gc.collect()
            assert theirs() is None
        finally:
            sys.unraisablehook = hook
    assert not noise and not [w for w in caught if "never awaited" in str(w.message)]


def test_close_retires_the_clients_of_every_loop_without_breaking_a_running_call(any_client):
    with _LoopThread() as one, _LoopThread() as two:
        old_one, old_two = one.run(_get(any_client)), two.run(_get(any_client))

        async def closed_meanwhile():
            held = any_client.async_client
            await asyncio.to_thread(any_client.close)  # another agent that shares the client ends
            r = await held.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
            return r.choices[0].message.content

        assert two.run(closed_meanwhile()) == "hi"
        assert one.run(_get(any_client)) is not old_one
        assert two.run(_get(any_client)) is not old_two
        assert one.run(_ask(any_client)) == two.run(_ask(any_client)) == "hi"
        assert len(any_client.built) == 4


def test_an_injected_async_client_serves_every_loop_and_is_never_closed(any_client):
    class Mine:
        closed = False

        async def close(self):
            self.closed = True

    any_client._async_client = mine = Mine()
    with _LoopThread() as one, _LoopThread() as two:
        assert one.run(_get(any_client)) is two.run(_get(any_client)) is one.run(_get(any_client)) is mine
    assert asyncio.run(_get(any_client)) is mine
    assert not mine.closed and not any_client.built


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_uses_its_own_client_and_leaves_the_parents_open(client):
    script = f"""if True:
        import os, sys, threading
        from praisonaiagents.llm.openai_client import OpenAIClient
        from praisonaiagents.utils.async_bridge import run_coroutine_on_thread_loop as run
        long_lived = sys.version_info >= (3, 11)  # 3.10 has a new loop for every call
        client = OpenAIClient(api_key="k", base_url={client.base_url!r})
        async def ask():
            mine = client.async_client
            r = await mine.chat.completions.create(model="m", messages=[dict(role="user", content="x")])
            assert r.choices[0].message.content == "hi"
            return mine
        parents = run(ask(), None)
        thread = threading.Thread(target=run, args=(ask(), None)); thread.start(); thread.join()
        pid = os.fork()
        if not pid:
            mine = run(ask(), None)
            assert mine is not parents and (not long_lived or run(ask(), None) is mine)
        else:
            assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
            assert not long_lived or (run(ask(), None) is parents and not parents.is_closed())
            print("ok")
    """
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": root})
    assert (done.returncode, done.stdout.strip()) == (0, "ok"), done.stderr[-2000:]
    for noise in ("Event loop is closed", "Task was destroyed", "never retrieved", "never awaited", "Traceback"):
        assert noise not in done.stderr, done.stderr[-2000:]


def test_close_lets_go_of_the_clients_idle_loops_keep(client):
    with _LoopThread() as one, _LoopThread() as two:
        kept = [weakref.ref(thread.run(_get(client))) for thread in (one, two)]
        client.close()
        gc.collect()
        assert [ref() for ref in kept] == [None, None]


def test_aclose_closes_the_running_loops_client_and_lets_go_of_the_others(any_client):
    async def used_and_closed():
        mine = any_client.async_client
        await any_client.aclose()
        return mine

    with _LoopThread() as one, _LoopThread() as two:
        mine, others = one.run(_get(any_client)), two.run(_get(any_client))
        assert one.run(used_and_closed()) is mine and mine.is_closed()
        assert two.run(_get(any_client)) is not others
        assert one.run(_ask(any_client)) == two.run(_ask(any_client)) == "hi"


def test_aclose_accepts_a_client_put_in_that_cannot_be_closed(client):
    client._async_client = object()
    asyncio.run(client.aclose())
    assert client._async_client is None


def test_aclose_accepts_a_client_put_in_whose_close_is_synchronous(client):
    class Mine:
        closed = 0

        def close(self):
            self.closed += 1

    client._async_client = mine = Mine()
    asyncio.run(client.aclose())
    assert mine.closed == 1 and client._async_client is None


@pytest.mark.parametrize("name, value", [
    ("api_key", "other"), ("base_url", "http://127.0.0.1:9/v1"), ("max_retries", 7), ("timeout", 3.5)])
def test_a_changed_setting_takes_effect_on_every_loop(any_client, name, value):
    with _LoopThread() as one, _LoopThread() as two:
        before = [one.run(_get(any_client)), two.run(_get(any_client)), any_client.sync_client]
        setattr(any_client, name, value)
        after = [one.run(_get(any_client)), two.run(_get(any_client)), any_client.sync_client]
        for old, new in zip(before, after):
            assert new is not old
            assert str(getattr(new, name)).rstrip("/") == str(value)
        assert [one.run(_get(any_client)), two.run(_get(any_client)), any_client.sync_client] == after


def test_a_client_put_in_after_use_is_used(any_client):
    with _LoopThread() as one:
        one.run(_ask(any_client))
        mine = any_client._async_client = object()
        assert one.run(_get(any_client)) is mine


def test_close_may_run_inside_the_client_lock(client):
    """As a finaliser that the garbage collector starts there does."""
    done = threading.Event()

    def nested():
        with client._async_client_lock:
            client.close()
        done.set()

    threading.Thread(target=nested, daemon=True).start()
    assert done.wait(10)


def test_a_shallow_copy_keeps_working_when_the_original_is_closed(any_client):
    with _LoopThread() as one:
        one.run(_ask(any_client))
        twin = copy.copy(any_client)
        any_client.close()
        assert one.run(_ask(twin)) == one.run(_ask(any_client)) == "hi"


def test_a_client_put_in_after_close_is_used_on_every_loop(any_client):
    with _LoopThread() as one, _LoopThread() as two:
        one.run(_ask(any_client))
        any_client.close()
        mine = any_client._async_client = object()
        assert one.run(_get(any_client)) is two.run(_get(any_client)) is mine
