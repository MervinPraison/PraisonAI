"""``output_file`` holds the answer of start() and astart(), streamed or not."""

import asyncio

import pytest

from praisonaiagents import OutputConfig
from praisonaiagents.hooks import HookEvent, HookResult
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    ROUTES, STATE, _agent, stub,
)


def lookup(query: str) -> str:
    """Look something up."""
    return "found it"


def _start(agent, stream):
    out = agent.start("go", stream=stream)
    return out if isinstance(out, str) else "".join(out)


WAYS = {
    "start": lambda agent: _start(agent, False),
    "start-stream": lambda agent: _start(agent, True),
    "astart": lambda agent: asyncio.run(agent.astart("go", stream=False)),
    "astart-stream": lambda agent: asyncio.run(agent.astart("go", stream=True)),
}


@pytest.fixture
def out(stub, tmp_path):  # the stub fixture made tmp_path the working folder
    file = tmp_path / "out.txt"
    file.write_text("old")
    return file


def _writer(route, stub, **kwargs):
    return _agent(route, stub, output=OutputConfig(output_file="out.txt", verbose=False), **kwargs)


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("tools", [[], [lookup]], ids=["no-tool", "tool"])
def test_the_answer_is_saved_once(stub, out, monkeypatch, route, way, tools):
    agent, saved = _writer(route, stub, tools=tools), []
    save = agent._save_output_to_file
    monkeypatch.setattr(agent, "_save_output_to_file", lambda text: saved.append(text) or save(text))
    assert WAYS[way](agent) == "hello"
    assert saved == ["hello"]
    assert out.read_text() == "hello"


@pytest.mark.parametrize("route", ROUTES)
def test_the_file_is_written_when_the_stream_ends(stub, out, route):
    stream = _writer(route, stub).start("go", stream=True)
    assert out.read_text() == "old"
    assert next(stream) == "hello"
    assert out.read_text() == "old"
    assert list(stream) == []
    assert out.read_text() == "hello"


@pytest.mark.parametrize("route", ROUTES)
def test_a_stream_the_caller_stops_keeps_the_old_file(stub, out, route):
    stream = _writer(route, stub).start("go", stream=True)
    next(stream)
    stream.close()
    assert out.read_text() == "old"


@pytest.mark.parametrize("route", ROUTES)
def test_a_failed_stream_keeps_the_old_file(stub, out, route):
    STATE["fail"] = True
    try:
        _start(_writer(route, stub), True)
    except Exception:
        pass  # some routes raise, others return nothing: the file is the point here
    assert out.read_text() == "old"


@pytest.mark.parametrize("answer, saved", [("changed", "changed"), ("", "old")])
@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("route", ROUTES)
def test_an_answer_that_a_hook_changed_is_saved_as_changed(stub, out, route, way, answer, saved):
    agent = _writer(route, stub)
    registry = agent._hook_runner.registry

    def change(data):
        data.response = answer
        return HookResult.allow()
    hook = registry.register_function(HookEvent.AFTER_AGENT, change)
    try:
        WAYS[way](agent)
    finally:
        registry.unregister(hook)
    assert out.read_text() == saved


@pytest.mark.parametrize("route", ROUTES)
def test_the_session_is_saved_after_the_stream(stub, monkeypatch, route):
    agent, seen = _agent(route, stub), []
    monkeypatch.setattr(agent, "_auto_save_session",
                        lambda: seen.append([m["content"] for m in agent.chat_history]))
    assert _start(agent, True) == "hello"
    assert seen == [["go", "hello"]]


@pytest.mark.parametrize("route", ROUTES)
def test_a_stream_outside_the_history_saves_its_own_answer(stub, out, route):
    agent = _writer(route, stub)
    agent.chat_history.extend([{"role": "user", "content": "a"}, {"role": "assistant", "content": "earlier"}])
    with agent.ephemeral():
        assert _start(agent, True) == "hello"
    assert out.read_text() == "hello"
