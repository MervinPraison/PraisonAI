"""At the per-turn tool-call limit the gathered tool results must not be lost.

Before the fix the loop broke out with a canned "Tool call limit reached"
string and every tool result was dropped. Now one bounded follow-up call
(tools disabled via tool_choice="none") asks the model for a final answer from
those results; if that call fails, the results are returned with the notice.
"""
import asyncio
import json
import re

import pytest

pytest.importorskip("litellm")


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)


def _litellm():
    import litellm
    return litellm


def _resp(message):
    return _litellm().ModelResponse(
        choices=[{"message": message, "finish_reason": "stop", "index": 0}])


def _lookup(n: int) -> str:
    "lookup"
    return f"fact{n}"


def _install(monkeypatch, final_call_fails=False):
    calls = []

    def respond(kwargs):
        calls.append(kwargs)
        if kwargs.get("tool_choice") == "none":
            if final_call_fails:
                raise RuntimeError("provider down")
            seen = [m["content"] for m in kwargs["messages"] if m.get("role") == "tool"]
            return _resp({"role": "assistant", "content": "ANSWER from " + ",".join(seen)})
        n = len(calls)
        return _resp({"role": "assistant", "content": "", "tool_calls": [{
            "id": f"c{n}", "type": "function",
            "function": {"name": "_lookup", "arguments": json.dumps({"n": n})}}]})

    async def arespond(*a, **k):
        return respond(k)

    monkeypatch.setattr(_litellm(), "completion", lambda *a, **k: respond(k))
    monkeypatch.setattr(_litellm(), "acompletion", arespond)
    return calls


def test_budget_stop_is_not_swallowed(monkeypatch):
    from praisonaiagents.errors import BudgetExceededError
    from praisonaiagents.llm.llm import LLM
    llm = LLM(model="anthropic/claude-3-haiku-20240307")

    def boom(**params):
        raise BudgetExceededError("over budget")

    monkeypatch.setattr(llm, "_completion_with_retry", boom)
    with pytest.raises(BudgetExceededError):
        llm._answer_after_tool_limit(
            [{"role": "tool", "content": "fact1"}], 10, 10, None, None, {})


def test_final_call_keeps_schema_and_counts_usage_once(monkeypatch):
    from praisonaiagents.llm.llm import LLM
    llm = LLM(model="anthropic/claude-3-haiku-20240307")
    seen = {}

    def fake(**params):
        seen.update(params)
        return {"choices": [{"message": {"content": "{}"}}]}

    tracked = []
    monkeypatch.setattr(llm, "_completion_with_retry", fake)
    monkeypatch.setattr(llm, "_track_token_usage", lambda *a, **k: tracked.append(a))
    real_build = llm._build_completion_params

    def build(**params):
        seen["built_with"] = params.get("output_pydantic")
        return real_build(**params)

    monkeypatch.setattr(llm, "_build_completion_params", build)

    class Schema:
        pass

    llm._answer_after_tool_limit([{"role": "tool", "content": "x"}], 10, 10, None, None,
                                 {"output_pydantic": Schema})
    assert tracked == []  # the retry wrapper records usage; no second count
    assert seen["built_with"] is Schema  # same schema handling as every other call


def _run(mode):
    from praisonaiagents import Agent
    agent = Agent(instructions="x", model="anthropic/claude-3-haiku-20240307",
                  tools=[_lookup], output="silent")
    return agent.start("go") if mode == "sync" else asyncio.run(agent.astart("go"))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_limit_asks_model_for_final_answer_from_results(monkeypatch, mode):
    calls = _install(monkeypatch)
    result = _run(mode)
    assert result.startswith("ANSWER from")
    for n in range(1, 11):  # every gathered result reached the model
        assert re.search(rf"\bfact{n}\b", result), n
    assert "Tool call limit reached" not in result
    final = [c for c in calls if c.get("tool_choice") == "none"]
    assert len(final) == 1  # bounded: exactly one extra call


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_failed_final_call_returns_gathered_results(monkeypatch, mode):
    _install(monkeypatch, final_call_fails=True)
    result = _run(mode)
    assert "Tool call limit reached" in result
    for n in range(1, 11):
        assert re.search(rf"\bfact{n}\b", result), n
