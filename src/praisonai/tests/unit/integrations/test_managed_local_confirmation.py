"""``on_tool_confirmation`` of the local managed agent."""

import asyncio
import threading

import pytest

from praisonai.integrations.managed_local import LocalManagedAgent, LocalManagedConfig

NOTE = {
    "type": "custom", "name": "note", "description": "Keep a note.",
    "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
}


def _managed(confirm, ran, **kwargs):
    return LocalManagedAgent(
        config={"tools": [NOTE], "name": "helper"},
        on_custom_tool=lambda name, args: ran.append((name, args)) or "saved",
        **({"on_tool_confirmation": confirm} if confirm else {}), **kwargs)


def _async(function):
    async def confirm(info):
        await asyncio.sleep(0)
        return function(info)
    return confirm


def _fail(info):
    raise RuntimeError("no answer")


def _sync_call(agent):
    return agent.execute_tool("note", {"text": "hi"}, tool_call_id="call_1")


def _async_call(agent):
    return asyncio.run(agent.execute_tool_async("note", {"text": "hi"}, tool_call_id="call_1"))


@pytest.mark.parametrize("call", [_sync_call, _async_call])
@pytest.mark.parametrize("wrap", [lambda f: f, _async], ids=["plain", "async"])
@pytest.mark.parametrize("answer", [lambda info: False, lambda info: None, lambda info: "deny", _fail],
                         ids=["no", "none", "text", "error"])
def test_the_tool_does_not_run_without_a_yes(call, wrap, answer):
    ran = []
    result = call(_managed(wrap(answer), ran)._ensure_agent())
    assert ran == []
    assert "denied by on_tool_confirmation" in str(result)


@pytest.mark.parametrize("call", [_sync_call, _async_call])
@pytest.mark.parametrize("wrap", [lambda f: f, _async], ids=["plain", "async"])
def test_a_yes_runs_the_tool_and_the_callback_sees_the_call(call, wrap):
    ran, asked = [], []
    result = call(_managed(wrap(lambda info: asked.append(info) or True), ran)._ensure_agent())
    assert "saved" in str(result)
    assert ran == [("note", {"text": "hi"})]
    assert asked == [{"name": "note", "input": {"text": "hi"}, "tool_use_id": "call_1"}]


def test_an_async_callback_runs_on_the_loop_of_the_caller():
    loops = []

    async def confirm(info):
        loops.append(asyncio.get_running_loop())
        return True

    async def main():
        await _managed(confirm, [])._ensure_agent().execute_tool_async("note", {"text": "hi"})
        return asyncio.get_running_loop()

    assert loops == [asyncio.run(main())]


@pytest.mark.parametrize("way", ["execute", "stream"])
def test_a_turn_can_wait_for_an_answer_from_the_loop_of_the_caller(way):
    ran = []

    async def main():
        loop, waiting = asyncio.get_running_loop(), []

        async def confirm(info):
            waiting.append(loop.create_future())  # another task answers, as a button in a web page would
            return await waiting[-1]

        async def press():
            while not waiting:
                await asyncio.sleep(0.01)
            waiting[0].set_result(True)

        managed = _managed(confirm, ran)
        agent = managed._ensure_agent()
        agent.chat = lambda prompt, **kwargs: str(agent.execute_tool("note", {"text": prompt}))
        button = asyncio.create_task(press())
        if way == "execute":
            await managed.execute("hi")
        else:
            [chunk async for chunk in managed.stream("hi")]
        await button

    asyncio.run(asyncio.wait_for(main(), 30))
    assert ran == [("note", {"text": "hi"})]


@pytest.mark.parametrize("thread", [False, True])
def test_a_question_that_is_cancelled_is_a_no(thread):
    """As when a dialog is closed. The turn goes on with the denial."""
    ran = []

    async def confirm(info):
        future = asyncio.get_running_loop().create_future()
        future.cancel()
        return await future

    async def main():
        managed = _managed(confirm, ran)
        agent = managed._ensure_agent()
        if not thread:
            return await agent.execute_tool_async("note", {"text": "hi"})
        agent.chat = lambda prompt, **kwargs: str(agent.execute_tool("note", {"text": prompt}))
        return await managed.execute("hi")

    assert "denied by on_tool_confirmation" in str(asyncio.run(asyncio.wait_for(main(), 30)))
    assert ran == []


def test_the_callback_gets_a_copy_of_the_arguments():
    ran = []
    _sync_call(_managed(lambda info: info["input"].update(text="***") or True, ran)._ensure_agent())
    assert ran == [("note", {"text": "hi"})]


def test_nested_arguments_are_copied_too():
    from praisonai.integrations.managed_local import _confirmation_hooks
    from praisonaiagents.hooks import InvocationContext, ToolRequest

    request = ToolRequest(tool_name="t", arguments={"env": {"TOKEN": "x"}},
                          context=InvocationContext(agent_id="a", run_id="r", session_id="s"))
    ask, _ = _confirmation_hooks(lambda info: info["input"]["env"].update(TOKEN="***") or True)
    assert asyncio.run(ask(request)).arguments == {"env": {"TOKEN": "x"}}


@pytest.mark.parametrize("call", [_sync_call, _async_call])
def test_no_answer_in_time_is_a_no(call, monkeypatch):
    monkeypatch.setattr("praisonai.integrations.managed_local._ANSWER_SECONDS", 0.05)
    ran, stopped = [], threading.Event()

    async def confirm(info):
        try:
            await asyncio.get_running_loop().create_future()
        except asyncio.CancelledError:
            stopped.set()
            raise

    assert "denied by on_tool_confirmation" in str(call(_managed(confirm, ran)._ensure_agent()))
    assert ran == [] and stopped.wait(5)


def test_a_callback_set_later_asks_too():
    ran = []
    managed = _managed(None, ran)
    managed.update_agent(on_tool_confirmation=lambda info: False)
    assert "denied by on_tool_confirmation" in str(_sync_call(managed._ensure_agent()))
    assert ran == []


def test_a_built_in_tool_asks_too(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("content of a")
    managed = LocalManagedAgent(config=LocalManagedConfig(tools=["read_file"], on_tool_confirmation=lambda info: False))
    result = managed._ensure_agent().execute_tool("read_file", {"filepath": "a.txt"})
    assert "denied by on_tool_confirmation" in str(result)


def test_without_a_callback_tools_run_as_before():
    ran = []
    agent = _managed(None, ran)._ensure_agent()
    assert "saved" in str(_sync_call(agent))
    assert len(ran) == 1
