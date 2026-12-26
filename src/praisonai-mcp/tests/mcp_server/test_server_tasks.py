"""MCPServer serves the MCP 2025-11-25 task methods for ``tools/call``."""

import asyncio
import os
import subprocess
import sys
import threading

import pytest

from praisonai_mcp.mcp_server import server as server_module
from praisonai_mcp.mcp_server.registry import MCPToolRegistry
from praisonai_mcp.mcp_server.server import MCPServer

INVALID_PARAMS = -32602
RELATED_TASK = "io.modelcontextprotocol/related-task"


def _greet(name: str) -> str:
    return f"Hello {name}"


def _explode() -> str:
    raise RuntimeError("boom")


def _server(**tools):
    registry = MCPToolRegistry()
    for name, handler in tools.items():
        registry.register(name, handler)
    return MCPServer(name="t", tool_registry=registry)


async def _rpc(server, method, params=None, **kwargs):
    message = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    return await asyncio.wait_for(server.handle_message(message, **kwargs), timeout=5)


async def _start(server, tool, arguments=None, task=None, **kwargs):
    """Call ``tool`` as a task and return the created task."""
    params = {"name": tool, "arguments": arguments or {}, "task": task or {}}
    response = await _rpc(server, "tools/call", params, **kwargs)
    return response["result"]["task"]


async def _get(server, task_id, **kwargs):
    return await _rpc(server, "tasks/get", {"taskId": task_id}, **kwargs)


@pytest.fixture
def gate():
    """An event that slow tools wait for; released at the end of the test."""
    event = threading.Event()
    yield event
    event.set()


def test_slow_synchronous_tool_leaves_the_server_answering(gate):
    server = _server(slow=lambda: "done" if gate.wait(5) else "timeout")

    async def scenario():
        try:
            task = await _start(server, "slow", task={"ttl": 60000})
            assert task["status"] == "working"
            assert task["ttl"] == 60000
            assert (await _get(server, task["taskId"]))["result"]["status"] == "working"
            assert (await _rpc(server, "ping"))["result"] == {}

            waiting = asyncio.ensure_future(_rpc(server, "tasks/result", {"taskId": task["taskId"]}))
            await asyncio.sleep(0)
            gate.set()
            assert (await waiting)["result"]["content"] == [{"type": "text", "text": "done"}]
            assert (await _get(server, task["taskId"]))["result"]["status"] == "completed"
        finally:
            gate.set()

    asyncio.run(scenario())


async def _greet_async(name: str) -> str:
    return _greet(name)


@pytest.mark.parametrize("handler", [_greet, _greet_async])
def test_result_is_the_inline_result_plus_meta(handler):
    server = _server(greet=handler)

    async def scenario():
        inline = await _rpc(server, "tools/call", {"name": "greet", "arguments": {"name": "Ada"}})
        task = await _start(server, "greet", {"name": "Ada"})
        result = (await _rpc(server, "tasks/result", {"taskId": task["taskId"]}))["result"]
        assert result.pop("_meta") == {RELATED_TASK: {"taskId": task["taskId"]}}
        assert result == inline["result"]

    asyncio.run(scenario())


@pytest.mark.parametrize("handler", [_explode, lambda: "Error: boom"])
def test_failing_tool_makes_the_task_failed(handler):
    server = _server(bad=handler)

    async def scenario():
        task_id = (await _start(server, "bad"))["taskId"]
        result = (await _rpc(server, "tasks/result", {"taskId": task_id}))["result"]
        assert result["isError"] is True
        assert result["content"] == [{"type": "text", "text": "Error: boom"}]
        assert (await _get(server, task_id))["result"]["status"] == "failed"

    asyncio.run(scenario())


def test_cancel(gate):
    server = _server(slow=lambda: str(gate.wait(5)))

    async def scenario():
        try:
            task_id = (await _start(server, "slow"))["taskId"]
            cancelled = await _rpc(server, "tasks/cancel", {"taskId": task_id})
            assert cancelled["result"]["taskId"] == task_id
            assert cancelled["result"]["status"] == "cancelled"
            result = await _rpc(server, "tasks/result", {"taskId": task_id})
            assert "cancelled" in result["error"]["message"]
            await server._task_manager.wait_for_task(task_id)  # the slot is free again
            assert server._task_manager.running_count == 0
        finally:
            gate.set()

    asyncio.run(scenario())


def test_cancel_wins_over_a_tool_that_ignores_it():
    async def scenario():
        release = asyncio.Event()

        async def stubborn():
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
            return "finished anyway"

        server = _server(stubborn=stubborn)
        task_id = (await _start(server, "stubborn"))["taskId"]
        await asyncio.sleep(0)
        cancelled = await _rpc(server, "tasks/cancel", {"taskId": task_id})
        assert cancelled["result"]["status"] == "cancelled"
        assert cancelled["result"]["ttl"] is None  # the spec requires the field
        release.set()
        await server._task_manager.wait_for_task(task_id)
        assert (await _get(server, task_id))["result"]["status"] == "cancelled"

    asyncio.run(scenario())


def test_cancelling_the_wait_keeps_the_task_running():
    async def scenario():
        release = asyncio.Event()

        async def slow():
            await release.wait()
            return "done"

        server = _server(slow=slow)
        task_id = (await _start(server, "slow"))["taskId"]
        message = {"jsonrpc": "2.0", "id": "wait", "method": "tasks/result", "params": {"taskId": task_id}}
        waiting = asyncio.ensure_future(server.handle_message(message))
        await asyncio.sleep(0.01)
        await server.handle_message(
            {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": "wait"}}
        )
        assert (await asyncio.wait_for(waiting, 5))["error"]["message"] == "Request cancelled"
        assert (await _get(server, task_id))["result"]["status"] == "working"
        release.set()
        result = await _rpc(server, "tasks/result", {"taskId": task_id})
        assert result["result"]["content"][0]["text"] == "done"

    asyncio.run(scenario())


def test_cancel_after_the_end_is_refused():
    server = _server(greet=_greet)

    async def scenario():
        task_id = (await _start(server, "greet", {"name": "Ada"}))["taskId"]
        await _rpc(server, "tasks/result", {"taskId": task_id})
        response = await _rpc(server, "tasks/cancel", {"taskId": task_id})
        assert response["error"]["code"] == INVALID_PARAMS
        assert (await _get(server, task_id))["result"]["status"] == "completed"

    asyncio.run(scenario())


@pytest.mark.parametrize("method", ["tasks/get", "tasks/result", "tasks/cancel"])
def test_unknown_or_missing_task_id(method):
    server = _server(greet=_greet)

    async def scenario():
        for with_task in (False, True):  # before and after the first task
            if with_task:
                await _start(server, "greet", {"name": "Ada"})
            for params in ({}, {"taskId": "task-unknown"}, {"taskId": ["x"]}):
                response = await _rpc(server, method, params)
                assert response["error"]["code"] == INVALID_PARAMS

    asyncio.run(scenario())


@pytest.mark.parametrize("task", ["x", [], {"ttl": 0}, {"ttl": -1}, {"ttl": "10"}, {"ttl": 1.5}, {"ttl": True}])
def test_bad_task_field(task):
    calls = []
    server = _server(record=lambda: str(calls.append(1)))
    response = asyncio.run(_rpc(server, "tools/call", {"name": "record", "arguments": {}, "task": task}))
    assert response["error"]["code"] == INVALID_PARAMS
    assert calls == []


def test_unknown_tool_fails_before_a_task_exists():
    server = _server()
    response = asyncio.run(_rpc(server, "tools/call", {"name": "missing", "task": {}}))
    assert "Tool not found" in response["error"]["message"]
    assert server._task_manager is None


def test_ended_task_expires():
    server = _server(greet=_greet)

    async def scenario():
        task_id = (await _start(server, "greet", {"name": "Ada"}, task={"ttl": 60000}))["taskId"]
        await _rpc(server, "tasks/result", {"taskId": task_id})
        task = server._task_manager.get_task(task_id)
        assert task is not None
        task.created_at = "2020-01-01T00:00:00Z"
        assert (await _get(server, task_id))["error"]["code"] == INVALID_PARAMS

    asyncio.run(scenario())


def test_running_task_does_not_expire(gate):
    server = _server(slow=lambda: str(gate.wait(5)))

    async def scenario():
        try:
            task_id = (await _start(server, "slow", task={"ttl": 1}))["taskId"]
            server._task_manager.get_task(task_id).created_at = "2020-01-01T00:00:00Z"
            assert (await _get(server, task_id))["result"]["status"] == "working"
        finally:
            gate.set()

    asyncio.run(scenario())


def test_task_of_another_session_is_unknown():
    server = _server(greet=_greet)

    async def scenario():
        task_id = (await _start(server, "greet", {"name": "Ada"}, session_id="a"))["taskId"]
        for method in ("tasks/get", "tasks/result", "tasks/cancel"):
            unknown = await _rpc(server, method, {"taskId": "task-unknown"}, session_id="b")
            for other in ("b", None):
                assert await _rpc(server, method, {"taskId": task_id}, session_id=other) == unknown
        assert (await _get(server, task_id, session_id="a"))["result"]["taskId"] == task_id

    asyncio.run(scenario())


def test_limit_of_running_tasks(monkeypatch):
    assert server_module.MAX_RUNNING_TASKS == 100
    monkeypatch.setattr(server_module, "MAX_RUNNING_TASKS", 2)

    async def scenario():
        release = asyncio.Event()

        async def slow():
            await release.wait()
            return "done"

        server = _server(slow=slow)
        first = await _start(server, "slow")
        await _start(server, "slow")
        refused = await _rpc(server, "tools/call", {"name": "slow", "task": {}})
        assert "Too many running tasks" in refused["error"]["message"]
        release.set()
        await _rpc(server, "tasks/result", {"taskId": first["taskId"]})
        assert (await _start(server, "slow"))["status"] == "working"

    asyncio.run(scenario())


def test_scopes():
    server = _server(greet=_greet)

    async def scenario():
        task_id = (await _start(server, "greet", {"name": "Ada"}, granted_scopes=["tools:call"]))["taskId"]
        params = {"taskId": task_id}
        for method in ("tasks/get", "tasks/result", "tasks/cancel"):
            refused = await _rpc(server, method, params, granted_scopes=["tools:call"])
            assert refused["error"]["message"] == "insufficient_scope"
        assert "result" in await _rpc(server, "tasks/result", params, granted_scopes=["tasks:read"])
        refused = await _rpc(server, "tasks/cancel", params, granted_scopes=["tasks:read"])
        assert refused["error"]["message"] == "insufficient_scope"

    asyncio.run(scenario())


def test_tool_in_a_task_finds_a_running_loop_as_it_does_inline():
    """``require_approval`` asks on the console where no loop is running."""
    from praisonaiagents.utils.async_bridge import is_async_context

    server = _server(where=lambda: f"loop running: {is_async_context()}")

    async def scenario():
        inline = await _rpc(server, "tools/call", {"name": "where", "arguments": {}})
        task_id = (await _start(server, "where"))["taskId"]
        result = (await _rpc(server, "tasks/result", {"taskId": task_id}))["result"]
        assert result["content"] == inline["result"]["content"]
        assert result["content"][0]["text"] == "loop running: True"

    asyncio.run(scenario())


def test_stop_iteration_in_a_tool_ends_the_task():
    server = _server(first=lambda: next(iter([])))

    async def scenario():
        task_id = (await _start(server, "first"))["taskId"]
        result = (await _rpc(server, "tasks/result", {"taskId": task_id}))["result"]
        assert result["isError"] is True

    asyncio.run(scenario())


def test_full_store_drops_the_oldest_ended_task():
    from praisonai_mcp.mcp_server.tasks import TaskStatus, TaskStore

    store = TaskStore(max_tasks=3)
    running, old, new = (store.create("tools/call", {}) for _ in range(3))
    for task in (old, new):
        store.update(task.id, status=TaskStatus.COMPLETED)
    added = store.create("tools/call", {})
    assert store.get(old.id) is None
    assert all(store.get(task.id) is task for task in (running, new, added))


def test_two_turns_of_one_agent_session_do_not_block_the_server():
    from praisonai_mcp.mcp_server.agent_adapter import register_agents

    async def scenario():
        release = asyncio.Event()

        class SlowAgent:
            name, chat_history = "support", []

            async def achat(self, message):
                await release.wait()
                return message

        server = _server()
        register_agents(server, [SlowAgent()])
        ids = [
            (await _start(server, "ask_support", {"message": text, "session_id": "s"}))["taskId"]
            for text in ("one", "two")
        ]
        await asyncio.sleep(0.05)
        assert (await _get(server, ids[1]))["result"]["status"] == "working"
        release.set()
        for task_id in ids:
            await _rpc(server, "tasks/result", {"taskId": task_id})
            assert (await _get(server, task_id))["result"]["status"] == "completed"

    asyncio.run(scenario())


def test_recipe_run_as_a_task_leaves_the_server_answering(monkeypatch, gate):
    from praisonai_mcp import _wrapper_bridge
    from praisonai_mcp.mcp_server.recipe_adapter import RecipeMCPAdapter

    def recipe_run(**kwargs):
        return {"name": kwargs["name"], "released": gate.wait(5)}

    monkeypatch.setattr(_wrapper_bridge, "wrapper_callable", lambda module, name: recipe_run)
    adapter = RecipeMCPAdapter("demo")
    adapter._recipe_config = {}
    adapter._register_run_tool()
    server = MCPServer(name="t", tool_registry=adapter.get_tool_registry())

    async def scenario():
        try:
            task = await _start(server, "demo.run")
            assert task["status"] == "working"
            assert (await _get(server, task["taskId"]))["result"]["status"] == "working"
            gate.set()
            result = await _rpc(server, "tasks/result", {"taskId": task["taskId"]})
            assert '"released": true' in result["result"]["content"][0]["text"]
        finally:
            gate.set()

    asyncio.run(scenario())


def test_computer_tools_do_not_overlap(monkeypatch, gate):
    import types

    from praisonai_mcp import computer_tools

    entered = threading.Event()

    class FakeComputerTools:
        def __init__(self, mode="guide"):
            self.mode = mode

        def act(self, verb):
            entered.set()
            gate.wait(5)
            return {"mode": self.mode}

        def set_mode(self, mode):
            self.mode = mode
            return {"mode": mode}

        def stop(self, reason=None):
            return {"stopped": True}

    fake = types.SimpleNamespace(ComputerTools=FakeComputerTools)
    # Only this module sees the fake, not every user of ``importlib``.
    monkeypatch.setattr(computer_tools, "importlib", types.SimpleNamespace(import_module=lambda name: fake))
    server = _server()
    computer_tools.register_computer_mcp_tools(server, mode="guide", max_mode="review")

    async def scenario():
        async def call(name, **arguments):
            response = await _rpc(server, "tools/call", {"name": name, "arguments": arguments})
            return response["result"]

        try:
            task_id = (await _start(server, "computer_act", {"verb": "click"}))["taskId"]
            assert await asyncio.to_thread(entered.wait, 5)
            busy = await call("computer_set_mode", mode="review")
            assert busy["isError"] is True and "still running" in busy["content"][0]["text"]
            assert (await call("computer_stop"))["isError"] is False
            gate.set()
            result = await _rpc(server, "tasks/result", {"taskId": task_id})
            assert '"guide"' in result["result"]["content"][0]["text"]
            assert (await call("computer_set_mode", mode="review"))["isError"] is False
        finally:
            gate.set()

    asyncio.run(scenario())


def test_call_without_task_is_unchanged():
    threads = []

    def where() -> str:
        threads.append(threading.current_thread())
        return "here"

    server = _server(where=where)
    response = asyncio.run(_rpc(server, "tools/call", {"name": "where", "arguments": {}}))
    assert response["result"] == {"content": [{"type": "text", "text": "here"}], "isError": False}
    assert threads == [threading.current_thread()]
    assert server._task_manager is None


def test_tasks_module_is_not_imported_before_the_first_task():
    code = (
        "import asyncio, sys\n"
        "from praisonai_mcp.mcp_server.server import MCPServer\n"
        "message = {'jsonrpc': '2.0', 'id': 1, 'method': 'tasks/get', 'params': {'taskId': 'x'}}\n"
        "asyncio.run(MCPServer().handle_message(message))\n"
        "assert 'praisonai_mcp.mcp_server.tasks' not in sys.modules\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    subprocess.run([sys.executable, "-c", code], check=True, env=env, timeout=60)


def test_tasks_are_advertised():
    server = _server(greet=_greet)
    assert server.get_capabilities()["tasks"] == {"cancel": {}, "requests": {"tools": {"call": {}}}}
    tool = asyncio.run(_rpc(server, "tools/list"))["result"]["tools"][0]
    assert tool["execution"] == {"taskSupport": "optional"}


def test_http_binds_a_task_to_the_session_header():
    pytest.importorskip("starlette")
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    from praisonai_mcp.mcp_server.transports.http_stream import HTTPStreamTransport

    app = HTTPStreamTransport(server=_server(greet=_greet))._create_app()

    # ``with`` keeps one event loop for all requests, as a real server does.
    with TestClient(app) as client:

        def post(method, params, session=None):
            headers = {"MCP-Session-Id": session} if session else {}
            body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
            return client.post("/mcp", json=body, headers=headers)

        first, second = (post("initialize", {}).headers["MCP-Session-Id"] for _ in range(2))
        call = {"name": "greet", "arguments": {"name": "Ada"}, "task": {}}
        params = {"taskId": post("tools/call", call, first).json()["result"]["task"]["taskId"]}
        assert post("tasks/result", params, second).json()["error"]["code"] == INVALID_PARAMS
        result = post("tasks/result", params, first).json()["result"]
        assert result["content"] == [{"type": "text", "text": "Hello Ada"}]
