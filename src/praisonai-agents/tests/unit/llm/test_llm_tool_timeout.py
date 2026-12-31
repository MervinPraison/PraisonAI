import asyncio
import json
import time
from contextvars import ContextVar

import pytest

from praisonaiagents.model_harness.scripted import ScriptedModel
from praisonaiagents.llm import llm as llm_module
from praisonaiagents.llm.llm import _dispatch_async_tool


@pytest.fixture(autouse=True)
def isolate_tool_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def lookup(value: int) -> int:
    """Look up a value."""
    return value


def test_timed_sync_callback_in_async_loop_inherits_context():
    context = ContextVar("fixture_context", default=None)
    context.set("current turn")

    def callback(name, args, **kwargs):
        return context.get()

    assert asyncio.run(_dispatch_async_tool(callback, "lookup", {}, "id", 0, 1000)) == "current turn"


@pytest.mark.asyncio
async def test_timeout_returns_before_cancellation_cleanup_finishes():
    cleanup = asyncio.Event()
    cancelled = asyncio.Event()

    async def callback(name, args, **kwargs):
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            await cleanup.wait()
        return "late success"

    dispatch = asyncio.create_task(_dispatch_async_tool(callback, "lookup", {}, "id", 0, 30))
    try:
        result = await asyncio.wait_for(asyncio.shield(dispatch), timeout=2)
        assert result == {"error": "timeout", "timeout_ms": 30, "tool": "lookup"}
        await asyncio.wait_for(cancelled.wait(), timeout=1)
    finally:
        cleanup.set()
        await dispatch


@pytest.mark.asyncio
async def test_cancelled_dispatch_does_not_start_a_queued_sync_callback(monkeypatch):
    queued = asyncio.Event()
    release = asyncio.Event()
    drained = asyncio.Event()
    calls = []
    to_thread = asyncio.to_thread

    async def queued_to_thread(callback):
        queued.set()
        await release.wait()
        try:
            return await to_thread(callback)
        finally:
            drained.set()

    def callback(name, args, **kwargs):
        calls.append(name)

    monkeypatch.setattr(asyncio, "to_thread", queued_to_thread)
    dispatch = asyncio.create_task(_dispatch_async_tool(callback, "lookup", {}, "id", 0, 5000))
    try:
        await asyncio.wait_for(queued.wait(), timeout=1)
        dispatch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await dispatch
    finally:
        release.set()
        await asyncio.wait_for(drained.wait(), timeout=1)

    assert calls == []


@pytest.mark.asyncio
async def test_refused_call_is_marked_as_without_a_result(monkeypatch):
    def refuse(*args):
        raise llm_module.ToolCapacityError("too many timed-out tool workers")

    monkeypatch.setattr(llm_module, "_run_with_timeout", refuse)
    skipped = set()
    result = await _dispatch_async_tool(lambda *a, **k: "ok", "lookup", {}, "id", 0, 1000, skipped)
    assert (result, skipped) == ({"error": "capacity", "tool": "lookup"}, {"id"})


@pytest.mark.asyncio
async def test_expired_dispatch_does_not_start_an_async_callback(monkeypatch):
    loop = asyncio.get_running_loop()
    clock = loop.time
    wait = asyncio.wait
    elapsed = 0
    calls = []

    async def wait_after_deadline(*args, **kwargs):
        nonlocal elapsed
        elapsed = 1
        return await wait(*args, **kwargs)

    async def callback(name, args, **kwargs):
        calls.append(name)

    monkeypatch.setattr(loop, "time", lambda: clock() + elapsed)
    monkeypatch.setattr(asyncio, "wait", wait_after_deadline)

    result = await _dispatch_async_tool(callback, "lookup", {}, "id", 0, 100)

    assert result == {"error": "timeout", "timeout_ms": 100, "tool": "lookup"}
    assert calls == []


@pytest.mark.parametrize("mode", ["sync", "stream-fallback", "async-sync", "async-coroutine", "async-factory"])
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("timeout_ms", [None, 20])
def test_tool_timeout_reaches_chat_completions(mode, parallel, timeout_ms, monkeypatch):
    model = ScriptedModel(
        [ScriptedModel.tool_calls(
            {"name": "lookup", "arguments": {"value": 1}},
            {"name": "lookup", "arguments": {"value": 2}},
        ), "finished"],
        model="anthropic/claude-3-5-sonnet",
        tool_timeout_ms=timeout_ms,
    )

    def execute(name, args, *, tool_call_id=None):
        time.sleep(0.08)
        return lookup(**args)

    async def execute_async(name, args, *, tool_call_id):
        await asyncio.sleep(0.08)
        return lookup(**args)

    def execute_factory(name, args, *, tool_call_id):
        return execute_async(name, args, tool_call_id=tool_call_id)

    options = dict(tools=[lookup], stream=False, parallel_tool_calls=parallel)
    if mode == "sync":
        model.get_response("look up both", execute_tool_fn=execute, **options)
    elif mode == "stream-fallback":
        monkeypatch.setattr(model, "_supports_streaming_tools", lambda: False)
        options.pop("stream")
        assert "".join(model.get_response_stream(
            "look up both", execute_tool_fn=execute, **options
        )) == "finished"
    else:
        callback = {
            "async-sync": execute,
            "async-coroutine": execute_async,
            "async-factory": execute_factory,
        }[mode]
        asyncio.run(model.get_response_async("look up both", execute_tool_fn=callback, **options))

    results = [msg["content"] for msg in model.requests[-1].messages if msg["role"] == "tool"]
    if timeout_ms is None:
        assert [json.loads(result) for result in results] == [1, 2]
    else:
        assert len(results) == 2
        assert all(result.startswith("Error: timeout.") for result in results)
