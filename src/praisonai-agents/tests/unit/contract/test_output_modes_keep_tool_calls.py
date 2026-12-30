"""A provider that cannot stream together with tools (Claude, Gemini, Ollama) runs its tools in every output mode."""

import pytest

from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, _agent, _tool_outputs, _turn, stub,
)


def lookup(query: str) -> str:
    """Look something up."""
    return f"found {query}"


@pytest.fixture(autouse=True)
def _reset_output():
    from praisonaiagents.output.editor import disable_editor_output
    from praisonaiagents.output.status import disable_status_output
    from praisonaiagents.output.trace import disable_trace_output

    def reset():  # an output mode is global, and one that another test left on keeps the next one off
        disable_editor_output()
        disable_status_output()
        disable_trace_output()

    reset()
    yield
    reset()


@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("output", ["silent", "verbose", "stream", "editor"])
@pytest.mark.parametrize("streams_tools", [False, True])
def test_the_tool_runs_and_the_answer_arrives(stub, monkeypatch, capsys, mode, output, streams_tools):  # noqa: F811
    agent = _agent("litellm_chat", stub, output=output, tools=[lookup])
    adapter = agent.llm_instance._provider_adapter
    monkeypatch.setattr(adapter, "supports_streaming_with_tools", lambda: streams_tools)
    assert _turn(agent, mode) == "hello"
    assert len(_tool_outputs()) == 1 and "found x" in _tool_outputs()[0]
    assert len(REQUESTS) == 2
    if mode == "chat" or not streams_tools:
        streamed = streams_tools and output != "silent"
        assert [bool(request.get("stream")) for _, request in REQUESTS] == [streamed] * 2


@pytest.mark.parametrize("output", ["verbose", "stream", "editor"])
def test_the_answer_is_shown_once(stub, monkeypatch, capsys, output):  # noqa: F811
    agent = _agent("litellm_chat", stub, output=output, tools=[lookup])
    monkeypatch.setattr(agent.llm_instance._provider_adapter, "supports_streaming_with_tools", lambda: False)
    assert _turn(agent, "chat") == "hello"
    assert capsys.readouterr().out.count("hello") == 1


def test_verbose_still_streams_without_tools(stub, monkeypatch):  # noqa: F811
    agent = _agent("litellm_chat", stub, output="verbose")
    monkeypatch.setattr(agent.llm_instance._provider_adapter, "supports_streaming_with_tools", lambda: False)
    assert _turn(agent, "chat") == "hello"
    assert [request.get("stream") for _, request in REQUESTS] == [True]
