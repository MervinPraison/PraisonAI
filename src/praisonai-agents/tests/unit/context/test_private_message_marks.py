"""The optimizer marks the messages it cut (``_pruned``, ``_summarized``); a provider never sees the marks."""

import asyncio
import copy

import pytest

from tests.unit.contract.test_chat_path_contract import MODES, REQUESTS, _agent, _turn, stub  # noqa: F401  (fixture)


def _private_keys(messages):
    return {key for m in messages for key in m if key.startswith("_")}


def _long_history():
    history = []
    for i in range(12):
        call = {"id": f"c{i}", "type": "function", "function": {"name": "look", "arguments": "{}"}}
        history += [{"role": "user", "content": f"q{i}"},
                    {"role": "assistant", "content": None, "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": f"c{i}", "name": "look", "content": f"{i} " + "word " * 12000},
                    {"role": "assistant", "content": f"a{i}"}]
    return history


@pytest.mark.parametrize("llm_summarize", [False, True])
@pytest.mark.parametrize("route", ["openai_client", "litellm_chat"])
@pytest.mark.parametrize("mode", MODES)
def test_marks_are_not_sent(stub, mode, route, llm_summarize):  # noqa: F811
    agent = _agent(route, stub, context={"llm_summarize": llm_summarize})
    agent.chat_history = _long_history()
    stored = copy.deepcopy(agent.chat_history)
    optimized = agent.context_manager.process(messages=copy.deepcopy(stored), trigger="turn")["messages"]
    assert _private_keys(optimized)  # the optimizer still marks what it cut
    REQUESTS.clear()

    assert _turn(agent, mode) == "hello"

    sent = REQUESTS[-1][1]["messages"]
    assert len(str(sent)) < len(str(stored))
    assert not _private_keys(sent)
    assert agent.chat_history[:len(stored)] == stored


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_marks_are_not_sent_for_a_reflection(stub, mode):  # noqa: F811
    from praisonaiagents.config import ReflectionConfig

    agent = _agent("openai_client", stub, context=True, reflection=ReflectionConfig(min_iterations=1, max_iterations=1))
    agent.chat_history = _long_history()

    _turn(agent, mode)

    assert [req for _, req in REQUESTS if "response_format" in req]
    assert not any(_private_keys(req["messages"]) for _, req in REQUESTS)


def test_marks_are_not_sent_without_the_tool_loop(stub):  # noqa: F811
    agent = _agent("openai_client", stub, context=True)
    agent._use_unified_llm_dispatch = False
    agent.chat_history = _long_history()

    assert _turn(agent, "achat") == "hello"

    assert len(str(REQUESTS[-1][1]["messages"])) < len(str(_long_history()))
    assert not _private_keys(REQUESTS[-1][1]["messages"])


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_marks_are_not_sent_when_a_refused_stream_is_repeated_without_streaming(stub, monkeypatch, is_async):  # noqa: F811
    """An organization that is not verified may not stream: the request is repeated without."""
    from praisonaiagents.llm.llm import LLM

    llm = LLM(model="openai/local-model", base_url=stub, api_key="sk")
    name = "_call_with_retry_async" if is_async else "_call_with_retry"
    send, tries = getattr(llm, name), []

    def first_refused(func, **params):
        tries.append(params["stream"])
        if len(tries) == 1:
            raise RuntimeError("Your organization must be verified to stream this model")
        return send(func, **params)
    monkeypatch.setattr(llm, name, first_refused)
    request = dict(model="openai/local-model", messages=[{"role": "user", "content": "q", "_pruned": True}],
                   api_key="sk", base_url=stub, stream=True)

    async def read():
        return [chunk async for chunk in await llm._acompletion_with_retry(**request)]
    asyncio.run(read()) if is_async else list(llm._completion_with_retry(**request))

    assert tries == [True, False]
    assert [req["messages"] for _, req in REQUESTS] == [[{"role": "user", "content": "q"}]]


def test_overflow_recovery_still_shrinks_the_callers_list(stub, monkeypatch):  # noqa: F811
    """The rest of the turn keeps the smaller context, with the marks of what was cut."""
    from praisonaiagents.compaction import ContextCompactor
    from praisonaiagents.llm.llm import LLM

    llm = LLM(model="openai/local-model", base_url=stub, api_key="sk")
    messages = [{"role": "user", "content": "old", "_pruned": True}, {"role": "user", "content": "new"}]
    shrunk = [{"role": "system", "content": "cut", "_compacted": True}, {"role": "user", "content": "new"}]
    monkeypatch.setattr(ContextCompactor, "shrink_to_fit", lambda self, _messages, _target: list(shrunk))
    monkeypatch.setattr(ContextCompactor, "count_total_tokens", lambda self, m: 5 if m[0]["content"] == "cut" else 10)
    send, sent = llm._call_with_retry, []

    def first_overflows(func, **params):
        sent.append(params["messages"])
        if len(sent) == 1:
            raise RuntimeError("maximum context length exceeded")
        return send(func, **params)
    monkeypatch.setattr(llm, "_call_with_retry", first_overflows)

    llm._completion_with_retry(model="openai/local-model", messages=messages, api_key="sk", base_url=stub)

    assert messages == shrunk
    assert REQUESTS[-1][1]["messages"] == [{"role": "system", "content": "cut"}, {"role": "user", "content": "new"}]


def test_messages_without_marks_are_sent_as_they_are():
    from praisonaiagents.llm.openai_client import _drop_private_keys

    messages = [{"role": "user", "content": "q"}]
    assert _drop_private_keys({"messages": messages})["messages"] is messages
