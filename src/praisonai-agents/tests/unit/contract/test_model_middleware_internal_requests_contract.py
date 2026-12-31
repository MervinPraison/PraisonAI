"""Model hooks also cover the requests a turn makes besides its answer.

Self-reflection, guardrail, planning, learning, goal-judge and panel requests carry the
same conversation. Same stub as test_chat_path_contract; replies depend on the prompt.
"""

import asyncio
import json

import pytest
from pydantic import BaseModel

from praisonaiagents.config.feature_configs import ReflectionConfig
from praisonaiagents.guardrails import GuardrailRetry
from praisonaiagents.hooks import HookResult, ModelResponse, after_model, before_model, wrap_model_call
from praisonaiagents.hooks.registry import HookRegistry
from praisonaiagents.hooks.types import HookEvent
from tests.unit.contract import test_chat_path_contract as contract
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, _agent, _cells, _turn, stub,
)
from tests.unit.contract.test_model_middleware_paths_contract import redact

NOT_STREAM = [c for c in _cells() if c.values[0] != "stream"]
SECRET = "my key is s3cret"
TOOL_REPLY, TOOL_OUTPUT = contract._chat_reply, contract._responses_output
VERDICTS = []  # what each successive reflection request answers


def _answer(request):
    messages = request.get("messages") or request["input"]
    text = str(messages)
    if "ReflectionOutput" in str(request) or "Reflect on your previous response" in str(messages[-1]):
        verdict = VERDICTS.pop(0) if VERDICTS else "yes"
        return json.dumps({"reflection": "seen s3cret", "satisfactory": verdict})
    if "Now regenerate" in text:
        return "improved"
    if "validator" in text:
        return "PASS"
    if "extract learnings" in text:
        return json.dumps({"persona": ["likes tea"]})
    if "expert planning specialist" in text:
        return json.dumps({"name": "p", "description": "d", "steps": [{"description": "do it"}]})
    if '"verdict"' in text:
        return json.dumps({"verdict": "done", "reason": "ok"})
    return "answer s3cret"


@pytest.fixture(autouse=True)
def replies(monkeypatch, stub):  # noqa: F811
    VERDICTS.clear()
    monkeypatch.setattr(contract, "_chat_reply", lambda req: (
        {"role": "assistant", "content": _answer(req)}, "stop"))
    monkeypatch.setattr(contract, "_responses_output", lambda req: [{
        "type": "message", "id": "m", "status": "completed", "role": "assistant",
        "content": [{"type": "output_text", "text": _answer(req), "annotations": []}]}])


def _observer(steps):
    @after_model
    def observe(response):
        steps.append(response)
        return response
    return observe


def _assert_covered(steps, count):
    assert len(REQUESTS) == count
    assert "s3cret" not in str(REQUESTS)
    assert len(steps) == count


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_native_reflection_shares_the_answer_rate_limit(stub, mode):  # noqa: F811
    from praisonaiagents import ExecutionConfig
    from praisonaiagents.llm import RateLimiter

    limiter = RateLimiter(requests_per_minute=5, burst=1)
    clock = limiter._last_update

    def advance(seconds):
        nonlocal clock
        clock += seconds

    async def advance_async(seconds):
        advance(seconds)

    limiter._get_time = lambda: clock
    limiter._sleep = advance
    limiter._async_sleep = advance_async
    agent = _agent("openai_client", stub, execution=ExecutionConfig(rate_limiter=limiter),
                   reflection=ReflectionConfig(min_iterations=1, max_iterations=1))
    start = clock
    assert _turn(agent, mode, stream=False) == "answer s3cret"
    assert len(REQUESTS) == 2
    assert clock - start == pytest.approx(12)


@pytest.mark.parametrize("unified", [True, False], ids=["unified", "direct"])
@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_reflection_requests_pass_through_the_hooks(stub, mode, route, unified):  # noqa: F811
    VERDICTS[:] = ["no", "yes"]
    steps = []
    agent = _agent(route, stub, hooks=[redact, _observer(steps)],
                   reflection=ReflectionConfig(min_iterations=1, max_iterations=3))
    agent._use_unified_llm_dispatch = unified
    assert _turn(agent, mode, SECRET) == "improved"
    _assert_covered(steps, 4)


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_refused_answer_is_not_reflected_on(stub, monkeypatch, mode):  # noqa: F811
    """The refusal and its reason reach the caller, without another request."""
    monkeypatch.setattr(contract, "_chat_reply", lambda req: (
        {"role": "assistant", "content": "I can't help."}, "content_filter"))
    agent = _agent("litellm_chat", stub, reflection=True)
    assert _turn(agent, mode) == "I can't help."
    assert agent.last_stop_reason == "content_filtered"
    assert len(REQUESTS) == 1


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_refused_improvement_keeps_the_answer(stub, monkeypatch, mode):  # noqa: F811
    def reply(req):
        if "Now regenerate" in str(req["messages"][-1]):
            return {"role": "assistant", "content": "I can't help."}, "content_filter"
        return {"role": "assistant", "content": _answer(req)}, "stop"

    VERDICTS[:] = ["no", "no"]
    monkeypatch.setattr(contract, "_chat_reply", reply)
    agent = _agent("litellm_chat", stub, reflection=True)
    assert _turn(agent, mode) == "answer s3cret"
    assert agent.last_stop_reason == "completed"
    assert len(REQUESTS) == 3


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_request_that_a_hook_blocks_is_not_reflected_on(stub, mode):  # noqa: F811
    registry, asked = HookRegistry(), []

    @registry.on(HookEvent.BEFORE_LLM)
    def block(event):
        asked.append(event)
        return HookResult(decision="deny", reason="no") if len(asked) == 1 else None

    agent = _agent("litellm_chat", stub, reflection=True, hooks=registry)
    assert _turn(agent, mode) == "[LLM request blocked by hook: no]"
    assert REQUESTS == [] and len(asked) == 1


@pytest.mark.parametrize("kind", ["tools", "json", "plain"])
def test_direct_dispatch_requests_pass_through_the_hooks(stub, monkeypatch, kind):  # noqa: F811
    """``_use_unified_llm_dispatch = False`` sends without the tool loop."""
    def lookup(query: str) -> str:
        """Look something up."""
        return "found s3cret"

    class Out(BaseModel):
        reply: str

    if kind == "tools":
        monkeypatch.setattr(contract, "_chat_reply", TOOL_REPLY)
    steps = []
    agent = _agent("openai_client", stub, hooks=[redact, _observer(steps)], tools=[lookup] if kind == "tools" else None)
    agent._use_unified_llm_dispatch = False
    result = _turn(agent, "achat", SECRET, **({"output_json": Out} if kind == "json" else {}))
    assert result == ("hello" if kind == "tools" else "answer s3cret")
    _assert_covered(steps, 2 if kind == "tools" else 1)


@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_hook_may_answer_a_reflection_request(stub, mode, route):  # noqa: F811
    """Without a request, and hooks see the model asked."""
    models = []

    @wrap_model_call
    def approve(request, call_next):
        models.append(request.model)
        if request.model != "gpt-4o":
            return call_next(request)
        return ModelResponse(content='{"reflection": "cached", "satisfactory": "yes"}', model=request.model)

    VERDICTS[:] = ["no"] * 5
    agent = _agent(route, stub, hooks=[approve],
                   reflection=ReflectionConfig(min_iterations=1, max_iterations=3, llm="gpt-4o"))
    assert _turn(agent, mode) == "answer s3cret"
    assert models == [agent.llm, "gpt-4o"]
    assert len(REQUESTS) == 1


@pytest.mark.parametrize("wraps", [False, True], ids=["after_model", "wrap_model_call"])
@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_editing_answers_does_not_garble_internal_replies(stub, mode, route, wraps):  # noqa: F811
    """A disclaimer added to each answer must not break a guardrail or reflection verdict."""
    def sign(response):
        response.content = f"Bot: {response.content}"
        return response

    hook = wrap_model_call(lambda request, call_next: sign(call_next(request))) if wraps else after_model(sign)
    agent = _agent(route, stub, hooks=[hook], guardrails="be polite",
                   reflection=ReflectionConfig(min_iterations=1, max_iterations=3))
    assert _turn(agent, mode) == "Bot: answer s3cret"
    assert len(REQUESTS) == 3


@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_failing_before_model_sends_no_reflection_request(stub, mode, route):  # noqa: F811
    @before_model
    def refuse(request):
        if "Reflect on" in str(request.messages[-1]):
            raise ValueError("not allowed")
        return request

    agent = _agent(route, stub, hooks=[refuse],
                   reflection=ReflectionConfig(min_iterations=1, max_iterations=1))
    assert _turn(agent, mode) == "answer s3cret"
    assert len(REQUESTS) == 1


@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_failing_after_model_pays_for_one_reflection(stub, mode, route):  # noqa: F811
    calls = []

    @after_model
    def fail_on_reflection(response):
        calls.append(1)
        if len(calls) > 1:
            raise ValueError("audit failed")
        return response

    agent = _agent(route, stub, hooks=[fail_on_reflection],
                   reflection=ReflectionConfig(min_iterations=1, max_iterations=3))
    assert _turn(agent, mode) == "answer s3cret"
    assert len(REQUESTS) == 2


@pytest.mark.parametrize("error", [ValueError, GuardrailRetry])
@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_failing_hook_on_a_guardrail_request_blocks_the_answer_at_once(stub, mode, route, error):  # noqa: F811
    @before_model
    def refuse(request):
        if request.context.metadata.get("internal"):
            raise error("not allowed")
        return request

    agent = _agent(route, stub, hooks=[refuse], guardrails="be polite")
    assert "answer s3cret" not in str(_turn(agent, mode))
    assert len(REQUESTS) == 1  # no other answer is asked for


def test_failing_hook_on_the_goal_judge_pauses_the_goal(stub):  # noqa: F811
    from praisonaiagents.goal.models import GoalState

    @before_model
    def refuse(request):
        if request.context.metadata.get("internal"):
            raise ValueError("not allowed")
        return request

    agent = _agent("openai_client", stub, hooks=[refuse])
    agent._goal_judge_model = "openai/local-model"
    agent._goal_state = GoalState(goal="ship it")
    outcome, reason = agent._goal_gate("working on it")
    assert outcome == "budget_paused" and "not allowed" in reason
    assert not REQUESTS


def test_panel_references_end_with_the_turn():
    from types import SimpleNamespace

    from praisonaiagents.llm.error_classifier import mark_hook_failure
    from praisonaiagents.llm.panel import PanelLLM

    ended = []

    async def ask(model):
        if model == "bad":
            await asyncio.sleep(0)
            error = ValueError("not allowed")
            mark_hook_failure(error)
            raise error
        try:
            await asyncio.sleep(30)
        finally:
            ended.append(model)

    panel = PanelLLM.__new__(PanelLLM)
    panel._panel_references, panel._panel_reference_temperature = ["slow", "bad"], None
    panel._get_reference_llm = lambda model: SimpleNamespace(
        model=model, get_response_async=lambda **_: ask(model))

    async def run():
        with pytest.raises(ValueError):
            await panel._run_references_async([])
        assert ended == ["slow"]
    asyncio.run(run())


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_failing_hook_on_a_panel_reference_ends_the_turn(asynchronous):
    from types import SimpleNamespace

    from praisonaiagents.llm.error_classifier import mark_hook_failure
    from praisonaiagents.llm.panel import PanelLLM

    error = ValueError("not allowed")
    mark_hook_failure(error)

    def fail(**_kwargs):
        raise error

    async def afail(**_kwargs):
        raise error

    panel = PanelLLM.__new__(PanelLLM)
    panel._panel_references, panel._panel_reference_temperature = ["m"], None
    panel._get_reference_llm = lambda model: SimpleNamespace(
        model=model, get_response=fail, get_response_async=afail)
    with pytest.raises(ValueError, match="not allowed"):
        if asynchronous:
            asyncio.run(panel._run_references_async([]))
        else:
            panel._run_references_sync([])


@pytest.mark.parametrize("block", [False, True], ids=["rewrite", "block"])
@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_llm_events_cover_the_reflection_request(stub, mode, route, block):  # noqa: F811
    after, asked = [], []
    registry = HookRegistry()

    def before(data):
        if block and "Reflect on" in str(data.messages[-1]):
            asked.append(1)
            return HookResult.block("no reflection")
        messages = [{**m, "content": m["content"].replace("s3cret", "[redacted]")} for m in data.messages]
        return HookResult(decision="allow", modified_input={"messages": messages})

    registry.register_function(event=HookEvent.BEFORE_LLM, func=before, sequential=True)
    registry.register_function(event=HookEvent.AFTER_LLM, func=lambda data: after.append(data.tokens_used))
    agent = _agent(route, stub, hooks=registry,
                   reflection=ReflectionConfig(min_iterations=1, max_iterations=3))
    assert _turn(agent, mode, SECRET) == "answer s3cret"
    assert len(asked) == block  # a blocked request is not tried again
    assert "s3cret" not in str(REQUESTS)
    assert len(REQUESTS) == (1 if block else 2)
    assert after == [10] * len(REQUESTS)


@pytest.mark.parametrize("chained", [False, True], ids=["string", "chain"])
@pytest.mark.parametrize("mode,route", _cells())
def test_guardrail_requests_pass_through_the_hooks(stub, mode, route, chained):  # noqa: F811
    from praisonaiagents.guardrails import GuardrailChain, LLMGuardrail

    steps = []
    guardrail = "be polite"
    if chained:
        guardrail = GuardrailChain([LLMGuardrail("be polite", llm="openai/local-model")])
    agent = _agent(route, stub, hooks=[redact, _observer(steps)], guardrails=guardrail)
    assert _turn(agent, mode, SECRET) == "answer s3cret"
    # A chain also validates the input; a streamed answer is not validated.
    _assert_covered(steps, 1 + chained + (mode != "stream"))


@pytest.mark.parametrize("mode,route", NOT_STREAM)
def test_learning_requests_pass_through_the_hooks(stub, mode, route):  # noqa: F811
    from praisonaiagents.config.feature_configs import LearnConfig

    steps = []
    agent = _agent(route, stub, hooks=[redact, _observer(steps)],
                   learn=LearnConfig(mode="agentic", llm="openai/local-model"))
    assert _turn(agent, mode, SECRET) == "answer s3cret"
    # With chromadb installed, memory also embeds the turn; hooks cover model requests only.
    REQUESTS[:] = [r for r in REQUESTS if r[0] != "/embeddings"]
    _assert_covered(steps, 2)
    assert steps[-1].model.removeprefix("openai/") == "local-model"


@pytest.mark.parametrize("route", contract.ROUTES)
@pytest.mark.parametrize("own_model", [False, True], ids=["agent-model", "planner-model"])
def test_planning_requests_pass_through_the_hooks(stub, route, own_model):  # noqa: F811
    from praisonaiagents.config.feature_configs import PlanningConfig

    steps = []
    planning = PlanningConfig(llm="openai/local-model") if own_model else True
    agent = _agent(route, stub, hooks=[redact, _observer(steps)], planning=planning)
    assert agent.start(SECRET) == "answer s3cret"
    _assert_covered(steps, 2)


def test_goal_judge_request_passes_through_the_hooks(stub):  # noqa: F811
    from praisonaiagents.goal.models import GoalState

    steps = []
    agent = _agent("openai_client", stub, hooks=[redact, _observer(steps)])
    agent._goal_judge_model = "openai/local-model"
    agent._goal_state = GoalState(goal="find s3cret")
    outcome = agent._goal_gate("the key is s3cret")
    _assert_covered(steps, 1)
    assert outcome == ("done", "ok")


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_panel_reference_requests_pass_through_the_hooks(stub, mode):  # noqa: F811
    steps = []
    agent = _agent("litellm_chat", stub, hooks=[redact, _observer(steps)], llm={
        "provider": "panel", "references": ["openai/ref-a", "openai/ref-b"],
        "aggregator": "openai/local-model", "base_url": stub, "api_key": "sk-local-fake"})
    assert _turn(agent, mode, SECRET) == "answer s3cret"
    _assert_covered(steps, 3)


def _is_internal(steps):
    return [step.context.metadata.get("internal", False) for step in steps]


@pytest.mark.parametrize("mode,route", _cells())
def test_after_model_sees_the_context_of_its_request(stub, mode, route):  # noqa: F811
    """The same object, so that a pair of hooks can also pass notes; on a tool turn, one each."""
    sent, steps = [], []

    @before_model
    def note(request):
        request.context.metadata["n"] = len(sent)
        sent.append(request.context)
        return request

    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    agent = _agent(route, stub, hooks=[note, _observer(steps)], tools=[lookup])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(contract, "_responses_output", TOOL_OUTPUT)
        patch.setattr(contract, "_chat_reply", TOOL_REPLY)
        assert _turn(agent, mode) == "hello"
    assert len(sent) == 2
    assert [step.context for step in steps] == sent
    assert [step.context.metadata["n"] for step in steps] == [0, 1]
    assert steps[0].context.agent_id == "c" and _is_internal(steps) == [False, False]


@pytest.mark.parametrize("mode,route", _cells())
def test_after_model_recognises_an_internal_request(stub, mode, route):  # noqa: F811
    from praisonaiagents.guardrails import GuardrailChain, LLMGuardrail

    steps = []
    guardrail = GuardrailChain([LLMGuardrail("be polite", llm="openai/local-model")])
    agent = _agent(route, stub, hooks=[_observer(steps)], guardrails=guardrail)
    assert _turn(agent, mode) == "answer s3cret"
    # The input check, the answer and, unless streamed, the output check.
    assert _is_internal(steps) == [True, False, True][:3 - (mode == "stream")]


@pytest.mark.parametrize("in_place", [False, True])
@pytest.mark.parametrize("mode", ["chat", "stream"])
def test_a_request_replaced_by_a_hook_still_gives_the_reply_a_context(stub, mode, in_place):  # noqa: F811
    from praisonaiagents.hooks import ModelRequest

    steps = []

    @before_model
    def replace(request):
        if in_place:
            request.context = None
            return request
        return ModelRequest(messages=request.messages, model=request.model)

    assert _turn(_agent("openai_client", stub, hooks=[replace, _observer(steps)]), mode) == "answer s3cret"
    assert [step.context.agent_id for step in steps] == ["c"]


def test_another_agents_requests_keep_their_own_hooks(stub):  # noqa: F811
    """A guardrail that asks a second agent does not lend it this agent's hooks."""
    steps = []
    reviewer = _agent("openai_client", stub, guardrails="be polite")

    def guard(output):
        reviewer.chat("review")
        return True, output

    agent = _agent("litellm_chat", stub, hooks=[_observer(steps)], guardrails=guard)
    assert _turn(agent, "chat") == "answer s3cret"
    assert len(REQUESTS) == 3 and len(steps) == 1
