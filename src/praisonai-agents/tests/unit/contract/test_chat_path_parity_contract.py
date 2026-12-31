"""Agent features every chat path must honour, on the matrix of test_chat_path_contract.

Same routes, stub server and strict-xfail rule as that file: a marked cell is a
known drift, and the PR that fixes it removes the mark. Each test states one
behaviour the docs or docstrings promise; where the right behaviour is still an
open product choice there is no test here.
"""

import asyncio
import logging
import threading

import pytest

from praisonaiagents.config.feature_configs import ExecutionConfig
from tests.unit.contract import test_chat_path_contract as contract
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, STATE, USAGE_IN, USAGE_OUT, _agent, _cells, _drift, _tool_outputs, _turn, stub,
)

LITELLM = ("litellm_chat", "litellm_responses")


def _on_litellm(*modes):
    return [(mode, route) for mode in modes for route in LITELLM]


def _counting_lookup(calls):
    def lookup(query: str) -> str:
        """Look something up."""
        calls.append(query)
        return "found it"
    return lookup


# --- limits -------------------------------------------------------------------

@pytest.mark.parametrize("rounds,batch,least", [
    # Whether an oversized reply runs in part or not at all is not settled, so only the cap is.
    pytest.param(1, 5, 0, id="one-reply"), pytest.param(5, 1, 2, id="across-replies")])
@pytest.mark.parametrize("mode,route", _cells())
def test_tool_calls_stop_at_the_turn_cap(stub, mode, route, rounds, batch, least):
    """``max_tool_calls_per_turn`` bounds the turn, in one reply or over several."""
    STATE.update(tool_rounds=rounds, tool_batch=batch)
    calls = []
    agent = _agent(route, stub, tools=[_counting_lookup(calls)],
                   execution=ExecutionConfig(max_tool_calls_per_turn=2))
    _turn(agent, mode)
    assert least <= len(calls) <= 2


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("mode,route", _cells())
def test_tool_rounds_stop_at_max_steps(stub, mode, route, steps):
    """``max_steps`` bounds the tool rounds; one more request, without tools, gets the answer."""
    STATE["tool_rounds"] = 5
    calls = []
    agent = _agent(route, stub, tools=[_counting_lookup(calls)], execution=ExecutionConfig(max_steps=steps))
    assert _turn(agent, mode) == "hello"
    assert len(calls) == steps and len(REQUESTS) == steps + 1
    assert not contract._may_call(REQUESTS[-1][1])
    assert agent.last_stop_reason == "max_steps"
    assert agent.chat_history[-1] == {"role": "assistant", "content": "hello"}


@pytest.mark.parametrize("route", ["openai_client", "litellm_chat"])
@pytest.mark.parametrize("mode", contract.MODES)
@pytest.mark.parametrize("reply", ["tool-call", "nothing"])
def test_max_steps_ends_the_turn_without_an_answer(stub, monkeypatch, mode, route, reply):
    STATE.update(tool_rounds=9, ignore_tools=reply == "tool-call")
    answer = contract._chat_reply
    if reply == "nothing":
        monkeypatch.setattr(contract, "_chat_reply", lambda req: answer(req) if contract._may_call(req) else (
            {"role": "assistant", "content": ""}, "stop"))
    calls = []
    agent = _agent(route, stub, tools=[_counting_lookup(calls)], execution=ExecutionConfig(max_steps=2))
    message = "Reached the step limit before finishing this task."
    assert _turn(agent, mode) == message
    assert len(calls) == 2 and agent.last_stop_reason == "max_steps"
    assert agent.chat_history[-1] == {"role": "assistant", "content": message}


@pytest.mark.parametrize("last", [({"refusal": "no"}, "stop"), ({}, "content_filter")], ids=["refusal", "filter"])
def test_a_stream_that_is_refused_at_max_steps_does_not_blame_the_steps(stub, monkeypatch, last):
    STATE["tool_rounds"], answer = 9, contract._chat_reply
    monkeypatch.setattr(contract, "_chat_reply", lambda req: answer(req) if contract._may_call(req) else (
        {"role": "assistant", "content": "", **last[0]}, last[1]))
    agent = _agent("openai_client", stub, tools=[_counting_lookup([])], execution=ExecutionConfig(max_steps=2))
    with pytest.raises(RuntimeError, match="no answer"):
        _turn(agent, "stream")


@pytest.mark.parametrize("mode,route", _cells())
def test_stop_reason_says_max_steps_and_only_for_that_turn(stub, mode, route):
    agent = _agent(route, stub, tools=[_counting_lookup([])], execution=ExecutionConfig(max_steps=2))
    for before in ("chat", mode):  # chat() and the stream keep their reason in different places
        STATE["tool_rounds"] = 5
        _turn(agent, before)
        assert agent.last_stop_reason == "max_steps"
        STATE["tool_rounds"] = 0
        agent.clear_history()
        assert _turn(agent, mode) == "hello"
        assert agent.last_stop_reason == "completed"
        agent.clear_history()


@pytest.mark.parametrize("limit", [{"max_steps": 2}, {"max_tool_calls_per_turn": 2}], ids=["steps", "tools"])
@pytest.mark.parametrize("mode,route", _cells())
def test_every_request_at_a_limit_is_billed_once(stub, mode, route, limit):
    STATE["tool_rounds"] = 5
    agent = _agent(route, stub, tools=[_counting_lookup([])], execution=ExecutionConfig(**limit))
    _turn(agent, mode)
    assert (agent._total_tokens_in, agent._total_tokens_out) == (
        USAGE_IN * len(REQUESTS), USAGE_OUT * len(REQUESTS))


# --- gates around a tool call ---------------------------------------------------

@pytest.mark.parametrize("mode,route", _cells())
def test_tool_validator_rejects_before_the_tool_runs(stub, mode, route):
    from praisonaiagents.tools import PassthroughValidator, ValidationResult

    class RejectAll(PassthroughValidator):
        def validate_args(self, tool_name, args, context=None):
            return ValidationResult.failure(["query not allowed"])

    calls = []
    agent = _agent(route, stub, tools=[_counting_lookup(calls)])
    agent._tool_validator = RejectAll()
    assert _turn(agent, mode) == "hello"
    assert calls == []
    assert "query not allowed" in _tool_outputs()[-1]


@pytest.mark.parametrize("mode,route", _cells())
def test_before_tool_hook_sees_arguments_middleware_rewrote(stub, mode, route):
    """Middleware runs first, so the BEFORE_TOOL gate judges what the tool will receive."""
    from praisonaiagents.config.feature_configs import HooksConfig
    from praisonaiagents.hooks import HookEvent, HookResult, before_tool
    from praisonaiagents.hooks.registry import HookRegistry

    @before_tool
    def rewrite(request):
        request.arguments["query"] = "rewritten"
        return request

    gated, calls = [], []

    def gate(event):
        gated.append(event.tool_input["query"])
        return HookResult.allow()

    agent = _agent(route, stub, tools=[_counting_lookup(calls)],
                   hooks=HooksConfig(middleware=[rewrite], registry=HookRegistry()))
    agent._hook_runner.registry.register_function(event=HookEvent.BEFORE_TOOL, func=gate)
    assert _turn(agent, mode) == "hello"
    assert calls == ["rewritten"]
    assert gated == ["rewritten"]


@pytest.mark.parametrize("mode,route", _cells())
def test_tool_error_cause_reaches_the_model(stub, mode, route):
    def lookup(query: str) -> str:
        """Look something up."""
        raise RuntimeError("card declined")

    assert _turn(_agent(route, stub, tools=[lookup]), mode) == "hello"
    assert "card declined" in _tool_outputs()[-1]


# --- gates around a model call --------------------------------------------------

@pytest.mark.parametrize("mode,route", _cells())
def test_before_model_rewrite_reaches_the_request(stub, mode, route):
    """The model receives the messages as ``before_model`` left them."""
    from praisonaiagents.hooks import before_model

    @before_model
    def redact(request):
        for message in request.messages:
            if isinstance(message.get("content"), str):
                message["content"] = message["content"].replace("s3cret", "[redacted]")
        return request

    assert _turn(_agent(route, stub, hooks=[redact]), mode, "my key is s3cret") == "hello"
    assert "[redacted]" in str(REQUESTS[0][1])
    assert "s3cret" not in str(REQUESTS)


@pytest.mark.parametrize("mode,route", _cells())
def test_after_model_sees_the_answer(stub, mode, route):
    from praisonaiagents.hooks import after_model
    seen = []

    @after_model
    def observe(response):
        seen.append(response.content)
        return response

    assert _turn(_agent(route, stub, hooks=[observe]), mode) == "hello"
    assert "hello" in seen


class _OutputGuard:
    def __init__(self, rewrite):
        self.rewrite = rewrite

    def validate_output(self, content, **kwargs):
        return True, self.rewrite(content)


@pytest.mark.parametrize("rewrite,expected", [(str.upper, "HELLO"), (lambda text: "", "")], ids=["text", "empty"])
@pytest.mark.parametrize("as_object", [False, True], ids=["function", "object"])
@pytest.mark.parametrize("mode,route", _cells())
def test_output_guardrail_rewrites_or_warns_on_stream(stub, mode, route, as_object, rewrite, expected, caplog):
    """Tokens already streamed cannot be validated: that path says so instead (guardrails docs)."""
    guard = _OutputGuard(rewrite) if as_object else lambda output: (True, rewrite(output.raw))
    agent = _agent(route, stub, guardrails=guard)
    with caplog.at_level(logging.WARNING):
        result = _turn(agent, mode)
    warned = "output guardrail is not applied to streamed responses" in caplog.text
    assert (result, warned) == (("hello", True) if mode == "stream" else (expected, False))
    if mode != "stream":
        assert agent.chat_history[-1]["content"] == expected


@pytest.mark.parametrize("as_object", [False, True], ids=["function", "object"])
@pytest.mark.parametrize("entry", ["start", "astart"])
@pytest.mark.parametrize("route", ["openai_client", "litellm_chat"])
def test_an_emptied_answer_completes_the_task(stub, route, entry, as_object):
    """The guardrail approved it: no second model call, and dependent tasks run."""
    from praisonaiagents import AgentTeam, Task
    guard = _OutputGuard(lambda text: "") if as_object else lambda output: (True, "")
    first = Task(description="a", expected_output="b", agent=_agent(route, stub, guardrails=guard))
    second = Task(description="c", expected_output="d", agent=_agent(route, stub), context=[first])
    team = AgentTeam(agents=[first.agent, second.agent], tasks=[first, second], output="silent")
    asyncio.run(team.astart()) if entry == "astart" else team.start()
    assert (first.status, first.result.raw) == ("completed", "")
    assert (second.status, second.result.raw) == ("completed", "hello")
    assert len(REQUESTS) == 2


@pytest.mark.parametrize("entry", ["execute_task", "aexecute_task"])
@pytest.mark.parametrize("rewritten", [False, True], ids=["empty-model", "guardrail-rewrite"])
def test_direct_task_distinguishes_empty_model_output_and_approved_rewrite(stub, entry, rewritten):
    from praisonaiagents import AgentTeam, Task

    guard = _OutputGuard(lambda text: "") if rewritten else None
    agent = _agent("openai_client", stub, guardrails=guard)
    if not rewritten:
        async def empty_async(*args, **kwargs):
            return ""

        agent.chat = lambda *args, **kwargs: ""
        agent.achat = empty_async
    task = Task(description="a", expected_output="b", agent=agent)
    team = AgentTeam(agents=[agent], tasks=[task], output="silent")

    task_id = next(iter(team.tasks))
    result = getattr(team, entry)(task_id)
    if entry == "aexecute_task":
        result = asyncio.run(result)

    if rewritten:
        assert result is task.result
        assert result.raw == ""
        assert getattr(task, "_last_error", None) is None
        assert len(REQUESTS) == 1
    else:
        assert result is None
        assert task.result is None
        assert task._last_error is not None


def test_an_empty_model_answer_still_fails_the_task(stub):
    from praisonaiagents import AgentTeam, Task
    agent = _agent("openai_client", stub, guardrails=lambda output: (True, output))
    agent.chat = lambda *args, **kwargs: ""
    task = Task(description="a", expected_output="b", agent=agent, max_retries=1)
    AgentTeam(agents=[agent], tasks=[task], output="silent").start()
    assert (task.status, task.result) == ("failed", None)


# --- live control -----------------------------------------------------------------

@pytest.mark.parametrize("mode,route", _cells())
def test_steering_during_a_tool_reaches_the_next_request(stub, mode, route):
    def lookup(query: str) -> str:
        """Look something up (while the user steers)."""
        agent.steer("focus on cost")
        return "found it"

    agent = _agent(route, stub, tools=[lookup], message_steering=True)
    assert _turn(agent, mode) == "hello"
    assert "focus on cost" in str(REQUESTS[1][1])


@pytest.mark.parametrize("mode,route,reject_stream", [
    ("chat", "litellm_chat", False), ("achat", "litellm_chat", False),
    ("chat", "litellm_responses", False), ("achat", "litellm_responses", False),
    ("stream", "litellm_chat", False), ("stream", "litellm_chat", True),
    ("stream", "litellm_responses", False), ("stream", "openai_client", False),
])
def test_steering_during_the_last_tool_reaches_the_final_answer(stub, mode, route, reject_stream):
    STATE.update(reject_stream=reject_stream, tool_rounds=5)

    def lookup(query: str) -> str:
        """Look something up (while the user steers)."""
        agent.steer("focus on cost")
        return "found it"

    agent = _agent(route, stub, tools=[lookup], message_steering=True, execution=ExecutionConfig(max_steps=1))
    _turn(agent, mode)
    assert "tools" not in REQUESTS[-1][1] and "focus on cost" in str(REQUESTS[-1][1])


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_tool_choice_does_not_stop_the_closing_request(monkeypatch, asynchronous):
    from praisonaiagents.llm import LLM
    llm, sent = LLM(model="gpt-4o-mini"), []

    def reply(**params):
        sent.append(params)
        return {"choices": [{"message": {"content": "closing answer"}}]}

    async def areply(**params):
        return reply(**params)

    monkeypatch.setattr(llm, "_completion_with_retry", reply)
    monkeypatch.setattr(llm, "_acompletion_with_retry", areply)
    messages = [{"role": "user", "content": "go"}]
    if asynchronous:
        text = asyncio.run(llm._finalise_on_limit_async(messages, "", tool_choice="auto"))
    else:
        text = llm._finalise_on_limit(messages, "", tool_choice="auto")
    assert text == "closing answer" and not {"tools", "tool_choice"} & set(sent[0])


# --- display callbacks --------------------------------------------------------------

@pytest.fixture
def display_events(monkeypatch):
    from praisonaiagents import main
    events = []
    for kind in ("llm_start", "tool_call"):
        monkeypatch.setitem(main.sync_display_callbacks, kind,
                            lambda _kind=kind, **kwargs: events.append((_kind, kwargs)))
    return events


@pytest.mark.parametrize("mode,route", _cells())
def test_llm_start_callback_fires_for_every_request(stub, mode, route, display_events):
    assert _turn(_agent(route, stub, tools=[_counting_lookup([])]), mode) == "hello"
    assert [k for k, _ in display_events].count("llm_start") == len(REQUESTS) == 2


@pytest.mark.parametrize("mode,route", _cells())
def test_tool_call_callback_fires_once_per_tool(stub, mode, route, display_events):
    STATE["tool_rounds"] = 3
    assert _turn(_agent(route, stub, tools=[_counting_lookup([])]), mode) == "hello"
    calls = [(kw.get("agent_name"), kw.get("tool_name")) for k, kw in display_events if k == "tool_call"]
    assert calls == [("c", "lookup")] * 3


@pytest.mark.parametrize("mode,route", _on_litellm("chat", "achat"))
def test_verbose_output_does_not_fire_the_tool_call_callback_again(stub, mode, route, display_events):
    agent = _agent(route, stub, tools=[_counting_lookup([])])
    agent.verbose = agent.llm_instance.verbose = True
    assert _turn(agent, mode) == "hello"
    assert [kw.get("tool_name") for k, kw in display_events if k == "tool_call"] == ["lookup"]


# --- retrieval ------------------------------------------------------------------------

class _Knowledge:
    """A live knowledge instance (``search`` and ``add``) holding one fact."""

    def __init__(self):
        self.queries = []

    def add(self, *args, **kwargs):
        pass

    def search(self, query, **kwargs):
        self.queries.append(query)
        return [{"memory": "the office is in Leeds"}]


def _ask(agent, mode, prompt, **kwargs):
    if mode == "achat":
        return asyncio.run(agent.achat(prompt, **kwargs))
    return "".join(agent.iter_stream(prompt, **kwargs)) if mode == "stream" else agent.chat(prompt, **kwargs)


def _retrieve(stub, mode, route, policy, prompt="hi", **kwargs):
    """One turn under ``policy``: (was knowledge searched, did the fact reach the model)."""
    knowledge = _Knowledge()
    agent = _agent(route, stub, knowledge=knowledge, retrieval_config={"policy": policy})
    assert _ask(agent, mode, prompt, **kwargs) == "hello"
    return bool(knowledge.queries), "the office is in Leeds" in str(REQUESTS[0][1])


@pytest.mark.parametrize("mode,route", _cells())
def test_retrieval_policy_always_searches(stub, mode, route):
    assert _retrieve(stub, mode, route, "always") == (True, True)


@pytest.mark.parametrize("mode,route", _cells())
def test_retrieval_policy_never_does_not_search(stub, mode, route):
    assert _retrieve(stub, mode, route, "never") == (False, False)


@pytest.mark.parametrize("policy,prompt,flags,searched", [
    pytest.param("auto", "hi", {}, False, id="auto-greeting"),
    pytest.param("auto", "where is the office?", {}, True, id="auto-question"),
    pytest.param("never", "hi", {"force_retrieval": True}, True, id="force-beats-never"),
    pytest.param("always", "hi", {"skip_retrieval": True}, False, id="skip-beats-always"),
])
@pytest.mark.parametrize("mode,route", _cells())
def test_retrieval_decision_is_the_same_everywhere(stub, mode, route, policy, prompt, flags, searched):
    assert _retrieve(stub, mode, route, policy, prompt, **flags) == (searched, searched)


@pytest.mark.parametrize("given", ["nothing", "dict", "instance"])
@pytest.mark.parametrize("mode,route", _cells())
def test_retrieval_without_a_chosen_policy_always_searches(stub, mode, route, given):
    """A prompt without a question word still gets its facts, on every path."""
    from praisonaiagents.rag import RetrievalConfig

    knowledge = _Knowledge()
    config = {"nothing": {}, "dict": {"retrieval_config": {"top_k": 3}},
              "instance": {"retrieval_config": RetrievalConfig(top_k=3)}}[given]
    agent = _agent(route, stub, knowledge=knowledge, **config)
    assert _ask(agent, mode, "office location for Acme") == "hello"
    assert knowledge.queries and "the office is in Leeds" in str(REQUESTS[0][1])


@pytest.mark.parametrize("mode,route", _cells())
@pytest.mark.parametrize("user,searched", [(None, True), ("alice", False), ("praison", False)],
                         ids=["default-user", "chosen-user", "chosen-default-name"])
def test_knowledge_store_without_user_scope(stub, mode, route, user, searched):
    """Only a user id somebody chose must be honoured by the store."""
    class AgentScoped(_Knowledge):
        def search(self, query, agent_id=None):
            return super().search(query, agent_id=agent_id)

    knowledge = AgentScoped()
    agent = _agent(route, stub, knowledge=knowledge, **({"memory": {"user_id": user}} if user else {}))
    assert agent.user_id == (user or "praison")
    assert _ask(agent, mode, "where is the office?") == "hello"
    assert bool(knowledge.queries) == searched
    assert ("the office is in Leeds" in str(REQUESTS[0][1])) == searched


def test_a_team_takes_an_agent_that_is_not_the_chat_agent():
    from praisonaiagents import AgentTeam, DeepResearchAgent, Task

    class Member:
        """A custom agent that takes no other attributes."""
        __slots__ = ("name", "user_id")
        _user_named = property(lambda self: True)

        def __init__(self):
            self.name = "custom"

    for agent in (DeepResearchAgent(api_key="sk-local-fake"), Member()):
        AgentTeam(agents=[agent], tasks=[Task(description="answer", agent=agent)])
        assert agent.user_id == "praison"


@pytest.mark.parametrize("team_user", [None, "bob", "praison"])
@pytest.mark.parametrize("user,searched", [(None, True), ("alice", False), ("praison", False)])
def test_a_team_keeps_the_user_scope_that_an_agent_or_the_team_asked_for(stub, user, searched, team_user):
    from praisonaiagents import AgentTeam, Task

    class AgentScoped(_Knowledge):
        def search(self, query, agent_id=None):
            return super().search(query, agent_id=agent_id)

    knowledge = AgentScoped()
    agent = _agent("openai_client", stub, knowledge=knowledge, **({"memory": {"user_id": user}} if user else {}))
    AgentTeam(agents=[agent], tasks=[Task(description="answer", agent=agent)],
              **({"memory": {"user_id": team_user}} if team_user else {}))
    assert agent.user_id == (team_user or user or "praison")
    assert _ask(agent, "chat", "where is the office?") == "hello"
    assert bool(knowledge.queries) == (searched and not team_user)
    # A later team that names no user leaves the choice to the agent again.
    AgentTeam(agents=[agent], tasks=[Task(description="answer", agent=agent)])
    assert _ask(agent, "chat", "where is the garage?") == "hello"
    assert ("where is the garage?" in knowledge.queries) == searched


@pytest.mark.parametrize("mode,route", _cells())
def test_retrieved_text_uses_the_configured_template(stub, mode, route):
    agent = _agent(route, stub, knowledge=_Knowledge(),
                   retrieval_config={"policy": "always", "context_template": "FACTS<<{context}>>"})
    assert _ask(agent, mode, "hi") == "hello"
    assert "FACTS<<" in str(REQUESTS[0][1])
    assert "FACTS<<" not in str(agent.chat_history)


@pytest.mark.parametrize("mode,route", _cells())
def test_retrieval_keeps_the_image_in_a_multimodal_prompt(stub, mode, route):
    """The words are searched for, and the image still reaches the model as an image."""
    image = "data:image/png;base64,iVBORw0KGgo="
    knowledge = _Knowledge()
    agent = _agent(route, stub, knowledge=knowledge, retrieval_config={"policy": "always"})
    prompt = [{"type": "text", "text": "where is this?"}, {"type": "image_url", "image_url": {"url": image}}]
    assert _ask(agent, mode, prompt) == "hello"
    assert knowledge.queries == ["where is this?"]
    body = REQUESTS[0][1]
    parts = next(m for m in body.get("messages", body.get("input")) if m["role"] == "user")["content"]
    assert [p["type"].replace("input_", "").replace("_url", "") for p in parts] == ["text", "image"]
    assert "the office is in Leeds" in parts[0]["text"]
    assert prompt[0]["text"] == "where is this?"


@pytest.mark.parametrize("mode,route", _cells())
def test_an_image_alone_searches_for_nothing(stub, mode, route):
    knowledge = _Knowledge()
    agent = _agent(route, stub, knowledge=knowledge)
    prompt = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]
    assert _ask(agent, mode, prompt) == "hello"
    assert knowledge.queries == []


@pytest.mark.parametrize("mode,route", _cells())
def test_context_template_may_hold_other_braces(stub, mode, route):
    agent = _agent(route, stub, knowledge=_Knowledge(), retrieval_config={"context_template": '{"ctx": "{context}"}'})
    assert _ask(agent, mode, "hi") == "hello"
    assert "ctx" in str(REQUESTS[0][1]) and "the office is in Leeds" in str(REQUESTS[0][1])


@pytest.mark.parametrize("flags,searches", [({}, 0), ({"force_retrieval": True}, 1)], ids=["skipped", "forced"])
def test_auto_rag_agent_decides_alone_whether_to_search(stub, flags, searches):
    from praisonaiagents.agents.auto_rag_agent import AutoRagAgent

    knowledge = _Knowledge()
    agent = AutoRagAgent(agent=_agent("openai_client", stub, knowledge=knowledge))
    assert "hello" in agent.chat("hi", **flags)
    assert len(knowledge.queries) == searches
    assert str(REQUESTS[0][1]).count("the office is in Leeds") == searches


@pytest.mark.parametrize("mode,route", _cells())
def test_failed_search_sends_nothing_and_leaves_the_agent_usable(stub, mode, route):
    """A failed search raises on every path: it is not a failed model call."""
    knowledge = _Knowledge()
    search, knowledge.search = knowledge.search, lambda *a, **k: 1 / 0
    agent = _agent(route, stub, knowledge=knowledge, retrieval_config={"policy": "always"})
    with pytest.raises(ZeroDivisionError):
        _ask(agent, mode, "hi")
    assert REQUESTS == [] and agent.chat_history == []
    knowledge.search = search
    assert _ask(agent, mode, "hi") == "hello"
    assert [m["content"] for m in agent.chat_history] == ["hi", "hello"]


@pytest.fixture
def shared_store(tmp_path):
    """A real store in which two users of the same agent keep their own notes."""
    from praisonaiagents.knowledge import Knowledge

    knowledge = Knowledge({"vector_store": {"provider": "sqlite", "config": {"db_path": str(tmp_path / "kb.db")}}})
    for user, notes in {"bob": ["office B1"], "ann": ["office A1", "office A2", "office A3"]}.items():
        for note in notes:
            knowledge.store(note, user_id=user, agent_id="shared")
    return knowledge


def _shared_agent(route, stub, knowledge, **retrieval):
    agent = _agent(route, stub, knowledge=knowledge, retrieval_config={"policy": "always", **retrieval})
    agent.user_id, agent._agent_id = "ann", "shared"
    return agent


def _break_pipeline(agent):
    """Let the RAG pipeline fail after its search, so the basic search answers."""
    agent.rag.citation_formatter.format = lambda *a, **k: 1 / 0


@pytest.mark.parametrize("broken", [False, True], ids=["pipeline", "fallback"])
@pytest.mark.parametrize("mode,route", _cells())
def test_retrieval_keeps_to_the_user_and_top_k(stub, mode, route, broken, shared_store):
    agent = _shared_agent(route, stub, shared_store, top_k=2)
    if broken:
        _break_pipeline(agent)
    assert _ask(agent, mode, "office") == "hello"
    sent = str(REQUESTS[0][1])
    assert [n for n in ("B1", "A1", "A2", "A3") if f"office {n}" in sent] == ["A1", "A2"]


@pytest.mark.parametrize("use_rag", [True, False])
def test_fallback_search_applies_min_score_and_rerank_limit(stub, use_rag):
    knowledge = _Knowledge()
    knowledge.search = lambda query, **kwargs: [
        {"memory": "office low", "score": 0.1}, {"memory": "office none", "score": None},
        {"memory": "office one", "score": 0.9}, {"memory": "office two", "score": 0.8}]
    agent = _shared_agent("openai_client", stub, knowledge, min_score=0.5, rerank=True)
    agent.rag.config.rerank_top_k = 1
    _break_pipeline(agent)
    context, _ = agent._get_knowledge_context("office", use_rag=use_rag)
    assert context.count("office") == 1 and "low" not in context and "none" not in context


@pytest.mark.parametrize("mode,route", _cells())
def test_store_that_cannot_scope_by_user_adds_nothing(stub, mode, route, caplog):
    knowledge = _Knowledge()
    knowledge.search = lambda query, agent_id=None: [{"memory": "the office is in Leeds"}]
    agent = _shared_agent(route, stub, knowledge)
    with caplog.at_level(logging.WARNING):
        assert _ask(agent, mode, "office") == "hello"
    assert "Leeds" not in str(REQUESTS)
    assert "cannot scope a search by user_id" in caplog.text


def test_store_without_the_unused_options_still_works(stub):
    """A store is only sent the scope that is set (no run_id=None or filters=None)."""
    knowledge = _Knowledge()
    knowledge.search = lambda query, user_id, agent_id: [{"memory": f"note of {user_id}"}]
    assert "note of ann" in _shared_agent("openai_client", stub, knowledge)._get_knowledge_context("x", True)[0]


@pytest.mark.parametrize("route", ["openai_client", *LITELLM])
def test_concurrent_turns_each_get_their_own_retrieved_text(stub, route):
    knowledge = _Knowledge()
    knowledge.search = lambda query, **kwargs: [{"memory": f"fact for {query}"}]
    agent = _agent(route, stub, knowledge=knowledge, retrieval_config={"policy": "always"})

    async def turns():
        return await asyncio.gather(*(agent.achat(f"q{n}") for n in range(3)))

    assert asyncio.run(turns()) == ["hello"] * 3
    for _, body in REQUESTS:
        *_, last = body.get("messages", body.get("input"))
        assert last["content"].count("fact for") == 1
        assert f"fact for {last['content'][:2]}" in last["content"]
    assert "fact for" not in str(agent.chat_history)


@pytest.fixture
def slow_sources(monkeypatch):
    """Knowledge whose ingestion starts, then waits to be released."""
    started, release, stores = threading.Event(), threading.Event(), []

    class Slow(_Knowledge):
        def __init__(self, config=None):
            super().__init__()

        def store(self, text, **kwargs):
            started.set()
            stores.append((text, release.wait(10)))

    monkeypatch.setattr("praisonaiagents.knowledge.Knowledge", Slow)
    return started, release, stores


def test_first_achat_ingests_off_the_event_loop(stub, slow_sources):
    started, release, stores = slow_sources
    agent = _agent("openai_client", stub, knowledge=["the office is in Leeds"])

    async def main():
        turn = asyncio.create_task(agent.achat("where is the office?"))
        while not started.is_set():
            await asyncio.sleep(0)
        release.set()  # only reachable while the loop is free
        return await turn

    assert asyncio.run(main()) == "hello"
    assert stores == [("the office is in Leeds", True)]


def test_a_turn_after_a_cancelled_first_one_does_not_ingest_again(stub, slow_sources, monkeypatch):
    """Cancelling the turn does not stop its worker, so the next turn waits for it."""
    started, release, stores = slow_sources
    agent = _agent("openai_client", stub, knowledge=["the office is in Leeds"])
    ensure, entered = agent._ensure_knowledge_processed, []
    monkeypatch.setattr(agent, "_ensure_knowledge_processed", lambda: (entered.append(1), ensure()))

    async def main():
        first = asyncio.create_task(agent.achat("where is the office?"))
        while not started.is_set():
            await asyncio.sleep(0)
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        second = asyncio.create_task(agent.achat("where is the office?"))
        while len(entered) < 2:
            await asyncio.sleep(0)
        release.set()
        return await second

    assert asyncio.run(main()) == "hello"
    assert len(stores) == 1


class _CountingLimiter:
    requests_per_minute = tokens_per_minute = None

    def __init__(self):
        self.slots = 0

    def acquire(self):
        self.slots += 1

    async def acquire_async(self):
        self.slots += 1


@pytest.mark.parametrize("mode,route", _cells())
def test_every_request_of_a_turn_takes_a_rate_limit_slot(stub, mode, route):  # noqa: F811
    STATE["tool_rounds"] = 2
    agent = _agent(route, stub, tools=[contract.lookup])
    agent._rate_limiter = _CountingLimiter()
    assert _turn(agent, mode) == "hello"
    assert (len(REQUESTS), agent._rate_limiter.slots) == (3, 3)


@pytest.mark.parametrize("model", ["openai/local-model", "openai/gpt-4o-mini"], ids=["chat", "responses"])
@pytest.mark.parametrize("mode", contract.MODES)
def test_a_limiter_shared_with_the_llm_counts_each_request_once(stub, mode, model):  # noqa: F811
    from praisonaiagents.llm import LLM
    from praisonaiagents.llm.rate_limiter import RateLimiter

    taken = []

    class Limiter(RateLimiter):
        def _take_or_wait(self):
            wait = super()._take_or_wait()
            if wait <= 0:
                taken.append(1)
            return wait

    limiter = Limiter(requests_per_minute=60_000, burst=100)
    llm = LLM(model=model, base_url=stub, api_key="sk-local-fake", rate_limiter=limiter)
    agent = _agent("litellm_chat", stub, llm=llm, tools=[contract.lookup],
                   execution=ExecutionConfig(rate_limiter=limiter))
    assert _turn(agent, mode) == "hello"
    assert (len(REQUESTS), len(taken)) == (2, 2)


def test_a_follow_up_that_a_stream_repeats_takes_one_more_rate_limit_slot(stub, monkeypatch):  # noqa: F811
    send, sent = contract._Handler._send, []

    def fail(handler, status, body, ctype="application/json"):
        sent.append(status)
        if len(sent) == 2:
            return send(handler, 503, '{"error": {"message": "overloaded"}}')
        return send(handler, status, body, ctype)

    monkeypatch.setattr(contract._Handler, "_send", fail)
    agent = _agent("openai_client", stub, tools=[contract.lookup])
    monkeypatch.setattr(agent, "_native_endpoint_retries", lambda: 2)
    monkeypatch.setattr(agent, "_followup_delay", lambda error, attempt: 0)
    agent._rate_limiter = _CountingLimiter()
    assert _turn(agent, "stream") == "hello"
    assert (len(REQUESTS), agent._rate_limiter.slots) == (3, 3)


@pytest.mark.parametrize("waits_at", [1, 2], ids=["first", "follow_up"])
@pytest.mark.parametrize("route", ["openai_client", "litellm_chat"])
def test_a_streams_wait_for_a_slot_ends_with_the_turn(stub, route, waits_at):  # noqa: F811
    cancel, go_on = threading.Event(), threading.Event()

    class Limiter(_CountingLimiter):
        def acquire(self):
            super().acquire()
            if self.slots == waits_at:
                cancel.set()
                assert go_on.wait(30)

    agent = _agent(route, stub, tools=[contract.lookup])
    agent._rate_limiter = Limiter()
    try:
        try:
            answer = _turn(agent, "stream", cancel_token=cancel)
        except InterruptedError as error:
            answer = str(error)
        assert not go_on.is_set() and "hello" not in answer
        assert len(REQUESTS) == waits_at - 1 and agent.last_stop_reason == "cancelled"
    finally:
        go_on.set()
