"""The async client belongs to one event loop: one per loop, closed with it, no orphan aclose tasks (#5858)."""

import asyncio
import copy
import gc
import json
import os
import subprocess
import sys
import threading
import time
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

    def counting(settings, build, is_async):
        made = real(settings, build, is_async)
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


def test_a_client_put_in_after_use_is_kept_when_a_setting_or_the_loop_changes(any_client):
    with _LoopThread() as one, _LoopThread() as two:
        one.run(_get(any_client)), any_client.sync_client
        mine = any_client._async_client = any_client._sync_client = object()
        any_client.timeout = 3.5
        assert one.run(_get(any_client)) is two.run(_get(any_client)) is any_client.sync_client is mine


def test_a_thread_never_gets_the_sync_client_of_other_settings(client):
    """One thread is held just after it stored its client; another one changes a setting."""
    stored, resume = threading.Event(), threading.Event()

    class Held(OpenAIClient):
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "_sync_client" and threading.current_thread() is first:
                stored.set()
                resume.wait(1)

    returned = []
    first = threading.Thread(target=lambda: returned.append(held.sync_client))
    held = Held(api_key="k", base_url=client.base_url)
    held.timeout = 60
    first.start()
    assert stored.wait(10)
    held.timeout = 3.5
    assert held.sync_client.timeout == 3.5
    resume.set()
    first.join(10)
    assert held.sync_client.timeout == 3.5
    assert returned and returned[0].timeout != 3.5


@pytest.mark.parametrize("kind", ["sync_client", "async_client"])
def test_a_native_client_gets_the_settings_that_were_checked(client, monkeypatch, kind):
    """A setting that changes while the client is built belongs to the next client."""
    from praisonaiagents.llm import _fast_client
    monkeypatch.setenv("PRAISONAI_NATIVE", "1")
    real = _fast_client.get_llm_transport

    def changes_meanwhile():
        client.api_key = "new"
        return real()

    monkeypatch.setattr(_fast_client, "get_llm_transport", changes_meanwhile)
    first = getattr(client, kind)
    assert isinstance(first, _fast_client._FastClientBase) and first.api_key == "k"
    assert getattr(client, kind).api_key == "new"


def test_aclose_reads_and_drops_the_client_in_one_step(client):
    """A client put in by a thread that holds the lock is the one that is closed."""
    class Mine:
        closed = 0

        async def close(self):
            self.closed += 1

    old, new = Mine(), Mine()
    client._async_client = old

    class Lock:
        """The client's lock, which reports that somebody asks for it."""
        real, asked = client._async_client_lock, threading.Event()

        def __enter__(self):
            self.asked.set()
            return self.real.__enter__()

        def __exit__(self, *exc):
            return self.real.__exit__(*exc)

    client._async_client_lock = Lock()

    async def swapped_meanwhile():
        locked = threading.Event()

        def swap():
            with Lock.real:
                locked.set()
                Lock.asked.wait(10)  # aclose() runs into the lock
                client._async_client = new

        thread = threading.Thread(target=swap)
        thread.start()
        locked.wait(10)
        await client.aclose()
        thread.join(10)

    asyncio.run(swapped_meanwhile())
    assert (old.closed, new.closed) == (0, 1) and client._async_client is None


_CLOSES = pytest.mark.parametrize(
    "close", [OpenAIClient.close, lambda c: asyncio.run(c.aclose())], ids=["close", "aclose"])


_STREAM = b'data: {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": [{"index": 0, \
"delta": {"content": "hi"}, "finish_reason": null}]}\n\n' * 2 + b"data: [DONE]\n\n"


def _ask_sync(client):
    return client.sync_client.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "x"}]).choices[0].message.content


@_CLOSES
def test_a_sync_request_works_after_another_agent_closed_the_shared_client(any_client, close):
    old = any_client.sync_client
    assert _ask_sync(any_client) == "hi"
    close(any_client)
    assert _ask_sync(any_client) == "hi" and any_client.sync_client is not old


def test_an_agent_still_streams_after_another_agent_was_closed(client, monkeypatch):
    from praisonaiagents import Agent
    from praisonaiagents.llm import openai_client as module
    streamed = []

    def reply(handler):
        streamed.append(json.loads(handler.rfile.read(int(handler.headers["Content-Length"]))).get("stream"))
        body = _STREAM if streamed[-1] else _COMPLETION
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream" if streamed[-1] else "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    monkeypatch.setattr(_Handler, "do_POST", reply)
    monkeypatch.setattr(module, "_global_client", None)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_BASE_URL", client.base_url)
    one, other = (Agent(instructions="x", model="gpt-4o-mini", output="silent") for _ in range(2))
    assert one._openai_client is other._openai_client
    assert "".join(other.start("hello", stream=True)) == "hihi"
    other.close()
    assert "".join(one.start("hello", stream=True)) == "hihi"
    assert streamed == [True, True]  # not asked again without streaming


@_CLOSES
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "stream"])
def test_close_lets_a_sync_request_of_another_thread_end(any_client, monkeypatch, close, stream):
    """The server holds the answer back until the shared client was closed."""
    asked, answer = threading.Event(), threading.Event()

    def held(handler):
        handler.rfile.read(int(handler.headers["Content-Length"]))
        body = _STREAM if stream else _COMPLETION
        first = body.index(b"\n\n") + 2 if stream else 0
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream" if stream else "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body[:first])
        asked.set()
        answer.wait(20)
        handler.wfile.write(body[first:])

    def ask():
        if not stream:
            return _ask_sync(any_client)
        chunks = any_client.sync_client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "x"}], stream=True)
        return "".join(c.choices[0].delta.content for c in chunks)

    monkeypatch.setattr(_Handler, "do_POST", held)
    any_client.max_retries = 0
    with ThreadPoolExecutor(2) as pool:
        reply = pool.submit(ask)
        try:
            assert asked.wait(10)
            pool.submit(close, any_client).result(10)  # returns although the request still runs
            gc.collect()
            assert not reply.done()
        finally:
            answer.set()
        assert reply.result(10) == ("hihi" if stream else "hi")


@_CLOSES
def test_a_sync_client_made_here_is_freed_and_disconnected_after_close(client, close, monkeypatch):
    monkeypatch.delenv("PRAISONAI_NATIVE", raising=False)  # it looks into the SDK's client
    old = client.sync_client
    assert _ask_sync(client) == "hi"
    http, ref = old._client, weakref.ref(old)
    pool = http._transport._pool
    assert pool.connections
    del old, http
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)
        close(client)
        gc.collect()
    assert ref() is None and not pool.connections


@_CLOSES
def test_a_sync_client_put_in_is_closed_and_stays(any_client, close):
    class Mine:
        closed = 0

        def close(self):
            self.closed += 1

    any_client.sync_client  # one was made here before
    mine = any_client._sync_client = Mine()
    close(any_client)
    assert mine.closed == 1 and any_client.sync_client is mine


@pytest.mark.parametrize("kind", ["sync_client", "async_client"])
def test_a_client_replaced_from_outside_is_not_kept_alive(any_client, kind):
    old = weakref.ref(getattr(any_client, kind))
    any_client.built.clear()
    mine = object()
    setattr(any_client, f"_{kind}", mine)
    assert getattr(any_client, kind) is mine
    gc.collect()
    assert old() is None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("kind", ["sync_client", "async_client"])
def test_a_child_forked_while_another_thread_builds_a_client_can_build_its_own(kind):
    script = f"""if True:
        import copy, os, signal, threading
        from praisonaiagents.llm import openai_client as module
        module._get_openai_classes()  # the import of the SDK has a lock of its own
        client = module.OpenAIClient(api_key="k", base_url="http://127.0.0.1:9/v1")
        twin = copy.copy(client)
        real, building, go_on = module._fast_or_sdk, threading.Event(), threading.Event()
        def held(*args, **kwargs):
            building.set()
            go_on.wait(30)
            return real(*args, **kwargs)
        module._fast_or_sdk = held
        thread = threading.Thread(target=lambda: client.{kind})
        thread.start()
        assert building.wait(20)
        pid = os.fork()
        if not pid:
            signal.alarm(10)  # ends a child that waits for ever
            module._fast_or_sdk = real
            os._exit(0 if client.{kind} is not None and twin.{kind} is not None else 1)
        status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        go_on.set()
        thread.join()
        assert client.{kind} is not None
        print("child", status)
    """
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": root})
    assert (done.returncode, done.stdout.strip()) == (0, "child 0"), done.stderr[-2000:]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("held, call", [
    ("client.OpenAIClient", "client.get_openai_client"),
    ("fast._load_default_transport", "fast.get_llm_transport")], ids=["shared client", "native transport"])
def test_a_child_forked_while_another_thread_makes_a_shared_object_can_make_it_too(held, call):
    script = f"""if True:
        import os, signal, threading
        from praisonaiagents.llm import _fast_client as fast, openai_client as client
        making, go_on, real = threading.Event(), threading.Event(), {held}
        def hold(*args, **kwargs):
            making.set()
            go_on.wait(30)
            return real(*args, **kwargs)
        {held} = hold
        thread = threading.Thread(target={call})
        thread.start()
        assert making.wait(20)
        pid = os.fork()
        if not pid:
            signal.alarm(10)  # ends a child that waits for ever
            {held} = lambda *args, **kwargs: "made"
            os._exit(0 if {call}() == "made" else 1)
        status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        go_on.set()
        thread.join()
        print("child", status)
    """
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": root, "PRAISONAI_NATIVE": "1", "OPENAI_API_KEY": "k"})
    assert (done.returncode, done.stdout.strip()) == (0, "child 0"), done.stderr[-2000:]
