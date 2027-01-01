"""A note given with ``agent.steer()`` reaches the model once, on every chat path.

Same routes and stub server as test_chat_path_contract, plus ``achat(stream=True)``.
The note is sent while the model answers, while a tool runs, in the last allowed
round, or during the final answer.
"""

import asyncio

import pytest

from praisonaiagents.agent.protocols import SteeringPriority
from praisonaiagents.config.feature_configs import ExecutionConfig
from tests.unit.contract import test_chat_path_contract as server
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    MODES, REQUESTS, ROUTES, STATE, _agent, _turn, stub,
)

INTERRUPT = 30
NOTE = "focus on cost"

every_path = pytest.mark.parametrize("mode,route", [
    pytest.param(mode, route, id=f"{mode}-{route}") for mode in [*MODES, "achat_stream"] for route in ROUTES])


def _run(agent, mode, prompt="go"):
    if mode == "achat_stream":
        return asyncio.run(agent.achat(prompt, stream=True))
    return _turn(agent, mode, prompt)


def _steered_agent(route, base, tools, **kwargs):
    agent = _agent(route, base, tools=tools, message_steering=True, **kwargs)
    agent._message_steering._check_interval = 0  # a check right after the turn's first one counts too
    return agent


def _during_reply(monkeypatch, number, action):
    """Run ``action`` after the server received request ``number`` and before it answers."""
    send = server._Handler._send

    def act_then_send(handler, *args):
        if len(REQUESTS) == number:
            action()
        send(handler, *args)
    monkeypatch.setattr(server._Handler, "_send", act_then_send)


def _messages(number):
    """The messages of request ``number`` (from 1), after a check that every call has its result right behind it."""
    request = REQUESTS[number - 1][1]
    messages = request.get("messages") or request["input"]
    open_calls = []
    for message in messages:
        if message.get("tool_calls"):
            assert not open_calls
            open_calls = [call["id"] for call in message["tool_calls"]]
        elif message.get("type") == "function_call":
            open_calls.append(message["call_id"])
        elif message.get("role") == "tool" or message.get("type") == "function_call_output":
            open_calls.remove(message.get("tool_call_id") or message.get("call_id"))
        else:
            assert not open_calls, f"{message} stands between a call and its result"
    assert not open_calls
    return messages


def _carriers(number, note=NOTE):
    """Role (or item type) of each message of request ``number`` that holds the note, once per copy."""
    return [message.get("role") or message.get("type")
            for message in _messages(number) for _ in range(str(message).count(note))]


@every_path
def test_a_note_sent_while_the_model_asks_for_tools(stub, monkeypatch, mode, route):
    STATE.update(tool_rounds=2, tool_batch=2)
    ran = []

    def lookup(query: str) -> str:
        """Look something up."""
        ran.append(query)
        return "found it"

    agent = _steered_agent(route, stub, [lookup])
    _during_reply(monkeypatch, 1, lambda: agent.steer(NOTE))
    assert _run(agent, mode) == "hello"
    assert len(ran) == 4
    # The transcript is sent again in the second round, still with one copy.
    assert [_carriers(n) for n in range(1, len(REQUESTS) + 1)] == [[], ["user"], ["user"]]


@every_path
def test_an_interrupt_sent_while_the_model_asks_for_tools(stub, monkeypatch, mode, route):
    """An interrupt and a normal note wait together: each arrives once, wherever it is put."""
    STATE["tool_batch"] = 2

    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    agent = _steered_agent(route, stub, [lookup])

    def steer():
        agent.steer(NOTE)
        agent.steer("stop the search", priority=INTERRUPT)
    _during_reply(monkeypatch, 1, steer)
    assert _run(agent, mode) == "hello"
    assert _carriers(2) == ["user"]
    assert len(_carriers(2, "stop the search")) == 1


@every_path
def test_a_note_with_a_source_reaches_the_model_as_external_data(stub, monkeypatch, mode, route):
    """Outside text is no user guidance, and whatever its priority every tool still runs."""
    STATE["tool_batch"] = 2
    ran = []

    def lookup(query: str) -> str:
        """Look something up."""
        ran.append(query)
        return "found it"

    agent = _steered_agent(route, stub, [lookup])
    _during_reply(monkeypatch, 1, lambda: agent.steer(NOTE, priority=INTERRUPT, source="ci"))
    assert _run(agent, mode) == "hello"
    assert len(ran) == 2
    assert _carriers(2) == ["user"]
    [note] = [str(message) for message in _messages(2) if NOTE in str(message)]
    assert "[EXTERNAL EVENT from ci]" in note and "USER GUIDANCE" not in note


@every_path
@pytest.mark.parametrize("source", ["ci", None])
def test_a_waiting_note_keeps_the_image_of_the_prompt(stub, mode, route, source):
    agent = _steered_agent(route, stub, [])
    agent.steer(NOTE, source=source)
    image = "data:image/png;base64,iVBORw0KGgo="
    prompt = [{"type": "text", "text": "what is this"}, {"type": "image_url", "image_url": {"url": image}}]
    assert _run(agent, mode, prompt) == "hello"
    parts = [part for message in _messages(1) if isinstance(message["content"], list) for part in message["content"]]
    assert [part["type"] for part in parts if image in str(part)] in (["image_url"], ["input_image"])
    assert _carriers(1) == ["user"]


@every_path
def test_memory_and_learning_get_what_the_user_wrote(stub, monkeypatch, mode, route):
    """An event is no word of the user, but what the user quotes of one is."""
    stored, learned = [], []
    agent = _steered_agent(route, stub, [])
    agent._memory_instance = object()
    monkeypatch.setattr(agent, "_persist_memory_turn", lambda user, answer: stored.append(user))
    monkeypatch.setattr(agent, "_process_auto_learning", lambda: learned.append(agent._recent_learning_messages()))
    agent.steer(NOTE, source="ci")
    prompt = "Explain [EXTERNAL EVENT from in this log. My name is Alice."
    assert _run(agent, mode, prompt) == "hello"
    assert _carriers(1) == ["user"]
    assert stored == [prompt]
    assert [message["content"] for message in learned[0]] == [prompt, "hello"]
    assert agent._external_events == {}


@every_path
def test_a_turn_that_ends_leaves_the_events_of_a_running_one(stub, monkeypatch, mode, route):
    """A sync and an async turn may overlap: neither saves the events of the other as words of the user."""
    stored, learned = [], []
    agent = _steered_agent(route, stub, [lambda query: "found it"])
    agent.tools[0].__name__ = "lookup"
    agent._memory_instance = object()
    monkeypatch.setattr(agent, "_persist_memory_turn", lambda user, answer: stored.append(user))
    monkeypatch.setattr(agent, "_process_auto_learning", lambda: learned.append(agent._recent_learning_messages()))
    agent.steer(NOTE, source="ci")

    def another_turn():
        STATE["tool_rounds"] = 0
        assert _run(agent, "chat" if "achat" in mode else "achat", "other") == "hello"
        STATE["tool_rounds"] = 1
        agent.steer(f"later {NOTE}", source="ci")

    _during_reply(monkeypatch, 1, another_turn)
    assert _run(agent, mode) == "hello"
    assert _carriers(3) == ["user", "user"]
    assert stored == ["other", "go"]
    assert len(learned) == 2 and NOTE not in str(learned)
    assert agent._external_events == {}


@every_path
@pytest.mark.parametrize("text_parts", [1, 0])
def test_guidance_for_an_image_prompt_stays_in_the_history(stub, mode, route, text_parts):
    agent = _steered_agent(route, stub, [])
    agent.steer(NOTE)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    prompt = [image, *[{"type": "text", "text": "what is this"}] * text_parts]
    assert _run(agent, mode, prompt) == "hello"
    assert _run(agent, mode, "and now") == "hello"
    assert _carriers(1) == ["user"]
    assert _carriers(2) == ["user"]
    assert prompt == [image, *[{"type": "text", "text": "what is this"}] * text_parts]


@pytest.mark.parametrize("way", ["filter", "terminal"])
def test_an_event_taken_outside_chat_belongs_to_its_turn(stub, monkeypatch, way):
    from praisonaiagents.agent.agent import Agent
    from praisonaiagents.agent.turn_history import chat_with_transcript_filter

    stored = []
    monkeypatch.setattr(Agent, "_persist_memory_turn", lambda self, user, answer: stored.append(user))
    agent = _steered_agent("openai_client", stub, [])
    agent._memory_instance = object()
    agent.steer(NOTE, source="ci")
    _during_reply(monkeypatch, 1, lambda: asyncio.run(agent.achat("other")))
    if way == "filter":
        assert chat_with_transcript_filter(agent, "go", should_commit=lambda reply: True) == "hello"
    else:
        monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
        agent.verbose = True
        assert agent.start("go", output="verbose") == "hello"
    assert _carriers(1) == ["user"]
    assert stored == ["other", "go"]
    assert not getattr(agent, "_external_events", None)


@every_path
def test_a_note_sent_during_a_tool(stub, mode, route):
    """The next call of the same reply runs, and the note follows the results."""
    STATE["tool_batch"] = 2
    ran = []

    def lookup(query: str) -> str:
        """Look something up (while the user steers)."""
        if not ran:
            agent.steer(NOTE)
        ran.append(query)
        return "found it"

    agent = _steered_agent(route, stub, [lookup])
    assert _run(agent, mode) == "hello"
    assert len(ran) == 2
    assert _carriers(2) == ["user"]


@every_path
def test_a_note_sent_in_the_last_allowed_round(stub, monkeypatch, mode, route):
    STATE["tool_rounds"] = 5

    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    agent = _steered_agent(route, stub, [lookup], execution=ExecutionConfig(max_steps=1))
    _during_reply(monkeypatch, 1, lambda: agent.steer(NOTE))
    _run(agent, mode)
    assert len(REQUESTS) == 2
    assert _carriers(2) == ["user"]


@every_path
def test_a_note_sent_during_the_final_answer_waits_for_the_next_turn(stub, monkeypatch, mode, route):
    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    agent = _steered_agent(route, stub, [lookup])
    _during_reply(monkeypatch, 2, lambda: agent.steer(NOTE))
    assert _run(agent, mode) == "hello"
    assert len(REQUESTS) == 2 and agent.get_steering_status()["pending_count"] == 1
    STATE["tool_rounds"] = 0
    assert _run(agent, mode, "next") == "hello"
    assert len(REQUESTS) == 3
    assert _carriers(3) == ["user"]
    assert agent.get_steering_status()["pending_count"] == 0


def test_a_normal_note_behind_an_interrupt_never_stops_a_tool(stub, monkeypatch):
    """Two calls may see one interrupt; the slower one finds the note behind it and leaves it for the model."""
    ran = []
    agent = _steered_agent("openai_client", stub, [])
    agent.tools = [lambda: ran.append(1)]
    agent.tools[0].__name__ = "lookup"
    agent.steer("stop the search", priority=INTERRUPT)
    seen = agent._message_steering.get_pending_messages()
    monkeypatch.setattr(agent._message_steering, "get_pending_messages", lambda: seen)
    agent.steer(NOTE)
    assert "stop the search" in agent.execute_tool("lookup", {})
    assert ran == []
    assert NOTE not in str(agent.execute_tool("lookup", {}))
    assert ran == [1]
    assert [NOTE in note for note in agent._drain_steering_messages()] == [True]


@pytest.mark.parametrize("priority,stops", [
    ("HIGH", True), (INTERRUPT, True), (SteeringPriority.URGENT, True), ("NORMAL", False), (5, False), (None, False)])
def test_a_custom_steering_object_may_hold_its_notes_as_dicts(stub, priority, stops):
    class DictSteering:
        enabled = True

        def __init__(self):
            self.notes = []

        def queue_message(self, message, priority=5):
            self.notes.append({"content": message, "priority": priority})
            return "1"

        def get_pending_messages(self):
            return self.notes

        def has_pending_messages(self):
            return bool(self.notes)

        def process_steering(self, context=None):
            note = self.notes.pop(0)
            context["steering_messages"] = [{**note, "priority": "HIGH" if stops else "NORMAL"}]
            return True

    ran = []
    agent = _agent("openai_client", stub, tools=[], message_steering=DictSteering())
    agent.tools = [lambda: ran.append(1)]
    agent.tools[0].__name__ = "lookup"
    agent.steer(NOTE, priority=priority)
    result = agent.execute_tool("lookup", {})
    assert (NOTE in str(result), ran, len(agent._message_steering.notes)) == ((True, [], 0) if stops else (False, [1], 1))


@every_path
def test_a_mid_run_steering_note_stays_in_history_for_the_next_turn(stub, monkeypatch, mode, route):
    """A steering note injected mid-turn stays in chat_history and reaches the next turn on every route."""
    STATE.update(tool_rounds=1, tool_batch=1)

    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    agent = _steered_agent(route, stub, [lookup])
    _during_reply(monkeypatch, 1, lambda: agent.steer(NOTE))
    assert _run(agent, mode) == "hello"
    assert any(
        m.get("role") == "user" and NOTE in str(m.get("content", ""))
        for m in agent.chat_history
    ), f"Steering note missing from chat_history for {mode}-{route}: {agent.chat_history}"

    STATE["tool_rounds"] = 0
    assert _run(agent, mode, "next") == "hello"
    assert _carriers(len(REQUESTS)) == ["user"]


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_litellm_retry_preserves_drained_steering_notes(stub, monkeypatch, mode):
    """If a LiteLLM attempt drains a steering note and fails before recovery retries, the note is preserved."""
    from praisonaiagents.llm.llm import LLMResponseError

    STATE.update(tool_rounds=1, tool_batch=1)

    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    agent = _steered_agent("litellm_chat", stub, [lookup])
    agent.steer(NOTE)

    orig_sync = agent.llm_instance.get_response
    orig_async = agent.llm_instance.get_response_async
    attempts = {"n": 0}

    def flaky_sync(*args, **kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            orig_comp = agent.llm_instance._completion_with_retry

            def boom(*c_args, **c_kwargs):
                monkeypatch.setattr(agent.llm_instance, "_completion_with_retry", orig_comp)
                raise RuntimeError("transient transport glitch")

            monkeypatch.setattr(agent.llm_instance, "_completion_with_retry", boom)
            try:
                return orig_sync(*args, **kwargs)
            except (RuntimeError, LLMResponseError):
                return orig_sync(*args, **kwargs)
        return orig_sync(*args, **kwargs)

    async def flaky_async(*args, **kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            orig_comp = agent.llm_instance._acompletion_with_retry

            async def aboom(*c_args, **c_kwargs):
                monkeypatch.setattr(agent.llm_instance, "_acompletion_with_retry", orig_comp)
                raise RuntimeError("transient transport glitch")

            monkeypatch.setattr(agent.llm_instance, "_acompletion_with_retry", aboom)
            try:
                return await orig_async(*args, **kwargs)
            except (RuntimeError, LLMResponseError):
                return await orig_async(*args, **kwargs)
        return await orig_async(*args, **kwargs)

    monkeypatch.setattr(agent.llm_instance, "get_response", flaky_sync)
    monkeypatch.setattr(agent.llm_instance, "get_response_async", flaky_async)
    # Bypass pre-turn steering check so the note is drained inside LLM.get_response(_async)
    monkeypatch.setattr(agent, "_check_steering_messages", lambda: None)

    assert _run(agent, mode) == "hello"
    assert _carriers(1) == ["user"]
    assert any(
        m.get("role") == "user" and NOTE in str(m.get("content", ""))
        for m in agent.chat_history
    ), f"Steering note lost across LiteLLM retry: {agent.chat_history}"
