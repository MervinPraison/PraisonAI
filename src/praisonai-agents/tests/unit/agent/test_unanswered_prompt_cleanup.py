"""A stream without a reply takes back its own prompt and nobody else's."""
import pytest

from praisonaiagents import Agent


def _agent(monkeypatch, fail_with):
    agent = Agent(instructions="x", llm="openai/gpt-4o-mini")

    def stream(**_kwargs):
        # Another turn on the same agent stores the same text while this one runs.
        agent.chat_history.append({"role": "assistant", "content": "earlier reply"})
        agent.chat_history.append({"role": "user", "content": "hi"})
        if fail_with:
            raise fail_with
        yield ""

    monkeypatch.setattr(agent.llm_instance, "get_response_stream", stream)
    monkeypatch.setattr(agent, "_stream_fallback_chat", lambda *_args: None)
    return agent


@pytest.mark.parametrize("error", [None, InterruptedError("stop"), RuntimeError("boom")])
def test_a_matching_prompt_of_another_turn_stays(monkeypatch, error):
    agent = _agent(monkeypatch, error)
    # The other turn's identical prompt is already there, so the stream adds none.
    agent.chat_history.append({"role": "user", "content": "hi"})
    before = agent.chat_history[0]
    try:
        list(agent.iter_stream("hi"))
    except (InterruptedError, RuntimeError):
        pass
    assert agent.chat_history[0] is before
    assert [m["content"] for m in agent.chat_history] == ["hi", "earlier reply", "hi"]


def test_an_earlier_rollback_does_not_leave_the_prompt_behind():
    agent = Agent(instructions="x", llm="openai/gpt-4o-mini")
    agent.chat_history.append({"role": "user", "content": "other turn"})
    own = agent._add_to_chat_history_if_not_duplicate("user", "hi")
    del agent.chat_history[0]
    agent._remove_unanswered_prompt(own)
    assert agent.chat_history == []


def test_an_earlier_prompt_with_the_same_text_stays():
    agent = Agent(instructions="x", llm="openai/gpt-4o-mini")
    agent.chat_history += [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "earlier reply"}]
    before = list(agent.chat_history)
    agent._remove_unanswered_prompt(agent._add_to_chat_history_if_not_duplicate("user", "hi"))
    assert agent.chat_history == before
