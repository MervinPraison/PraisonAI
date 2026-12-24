"""A stream without an answer takes back its own prompt and nothing else."""
import pytest

from praisonaiagents import Agent
from praisonaiagents.errors import ToolExecutionError


@pytest.fixture
def agent(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    return Agent(instructions="test", llm="openai/gpt-4o-mini", output="silent")


@pytest.mark.parametrize("error", [None, RuntimeError("connection lost")])
def test_messages_added_by_others_during_the_stream_are_kept(agent, monkeypatch, error):
    late = {"role": "user", "content": "result of a deferred tool"}

    def respond(**kwargs):
        agent.chat_history.append(late)
        if error:
            raise error
        yield ""

    monkeypatch.setattr(agent, "llm_instance", agent.llm_instance)
    monkeypatch.setattr(agent.llm_instance, "get_response_stream", respond)
    monkeypatch.setattr(agent, "_stream_fallback_chat", lambda *args: None)
    list(agent.iter_stream("question"))

    assert agent.chat_history == [late]


@pytest.mark.parametrize("error", [RuntimeError, ToolExecutionError, InterruptedError])
def test_a_failure_after_a_tool_ran_tells_callers_not_to_replay(agent, monkeypatch, error):
    def respond(**kwargs):
        kwargs["execute_tool_fn"]("lookup", {})
        raise error("connection lost")
        yield

    monkeypatch.setattr(agent.llm_instance, "get_response_stream", respond)
    monkeypatch.setattr(agent, "execute_tool", lambda *args, **kwargs: "found")
    with pytest.raises(error, match="connection lost") as caught:
        list(agent.iter_stream("question"))
    assert caught.value._praisonai_tools_ran is True


@pytest.mark.parametrize("error", [RuntimeError, ToolExecutionError])
def test_a_failed_fallback_chat_tells_callers_not_to_replay(agent, monkeypatch, error):
    def respond(**kwargs):
        raise RuntimeError("no stream")
        yield

    def chat(*args, **kwargs):
        raise error("connection lost")

    monkeypatch.setattr(agent.llm_instance, "get_response_stream", respond)
    monkeypatch.setattr(agent, "chat", chat)
    with pytest.raises(error, match="connection lost") as caught:
        list(agent.iter_stream("question"))
    assert caught.value._praisonai_tools_ran is True
