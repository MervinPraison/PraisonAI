"""A streamed turn says that a hook refused it and sends each agent hook once, as chat() does (#7479)."""
import pytest

from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401
    REQUESTS, STATE, _agent, stub,
)

ROUTES = ["openai_client", "litellm_chat"]
REFUSAL = "[LLM request blocked by hook: policy]"


def lookup(query: str) -> str:
    """Look something up."""
    return "found it"


def _hooks(refuse_at=None):
    """A registry that records the agent hooks and refuses model request number ``refuse_at``."""
    registry, sent, gates = HookRegistry(), [], []

    def record(data):
        sent.append((data.event_name, getattr(data, "response", None)))
        return HookResult.allow()

    def gate(data):
        gates.append(1)
        return HookResult.deny("policy") if len(gates) == refuse_at else HookResult.allow()

    for event in (HookEvent.BEFORE_AGENT, HookEvent.AFTER_AGENT, HookEvent.ON_ERROR):
        registry.register_function(event, record)
    registry.register_function(HookEvent.BEFORE_LLM, gate)
    return registry, sent


@pytest.mark.parametrize("start", ["iter_stream", "start"])
@pytest.mark.parametrize("route", ROUTES)
def test_a_refused_stream_says_so_once(stub, route, start):  # noqa: F811
    registry, sent = _hooks(refuse_at=1)
    agent = _agent(route, stub, hooks=registry)
    chunks = agent.iter_stream("go") if start == "iter_stream" else agent.start("go", stream=True)
    assert list(chunks) == [REFUSAL]
    assert sent == [(HookEvent.BEFORE_AGENT, None), (HookEvent.AFTER_AGENT, REFUSAL)]
    assert REQUESTS == [] and agent.chat_history == []
    assert agent.last_stop_reason == "error"

    chat_registry, chat_sent = _hooks(refuse_at=1)
    assert _agent(route, stub, hooks=chat_registry).chat("go", stream=False) == REFUSAL
    assert sent == chat_sent


@pytest.mark.parametrize("route", ROUTES)
def test_after_agent_can_change_the_refusal(stub, route):  # noqa: F811
    registry, _ = _hooks(refuse_at=1)

    def reword(data):
        data.response = "Not allowed."
        return HookResult.allow()

    registry.register_function(HookEvent.AFTER_AGENT, reword)
    agent = _agent(route, stub, hooks=registry)
    earlier = {"role": "assistant", "content": REFUSAL}
    agent.chat_history.append(earlier.copy())

    assert list(agent.iter_stream("go")) == ["Not allowed."]
    assert agent.chat_history == [earlier]


def test_a_refusal_after_a_tool_is_shown(stub):  # noqa: F811
    registry, sent = _hooks(refuse_at=2)
    agent = _agent("openai_client", stub, hooks=registry, tools=[lookup])
    assert list(agent.iter_stream("go")) == [REFUSAL]
    assert sent == [(HookEvent.BEFORE_AGENT, None), (HookEvent.AFTER_AGENT, REFUSAL)]
    assert len(REQUESTS) == 1


@pytest.mark.parametrize("route", ROUTES)
def test_a_failing_stream_sends_each_hook_once(stub, route):  # noqa: F811
    STATE["fail"] = True
    registry, sent = _hooks()
    assert list(_agent(route, stub, hooks=registry).iter_stream("go")) == []
    assert [event for event, _ in sent] == [HookEvent.BEFORE_AGENT, HookEvent.ON_ERROR]


@pytest.mark.parametrize("route", ROUTES)
def test_the_answer_without_streaming_gets_the_prompt_changed_once(stub, route):  # noqa: F811
    STATE.update(reject_stream=True, tool_rounds=0)
    registry = HookRegistry()

    def add_note(data):
        return HookResult(decision="allow", modified_input={"prompt": "Be brief. " + data.prompt})

    registry.register_function(HookEvent.BEFORE_AGENT, add_note)
    agent = _agent(route, stub, hooks=registry)
    assert "".join(agent.iter_stream("go")) == "hello"
    assert REQUESTS[-1][1]["messages"][-1]["content"] == "Be brief. go"
    assert "".join(agent.iter_stream("more")) == "hello"  # the next turn sends the hook again
    assert REQUESTS[-1][1]["messages"][-1]["content"] == "Be brief. more"
