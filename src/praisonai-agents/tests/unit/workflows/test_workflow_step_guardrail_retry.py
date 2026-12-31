"""Workflow step guardrails honour GuardrailRetry and GuardrailResult."""

from praisonaiagents import GuardrailRetry
from praisonaiagents.guardrails import GuardrailResult
from praisonaiagents.workflows import AgentFlow, Task, when


def _drafts():
    calls = []

    def write(ctx):
        calls.append(ctx.variables.get("validation_feedback"))
        return "draft" if len(calls) == 1 else "final"

    return write, calls


def _raise_retry(result):
    if result.output == "draft":
        raise GuardrailRetry("say final")
    return True, result.output


def _return_result(result):
    if result.output == "draft":
        return GuardrailResult(success=False, result=None, error="say final")
    return GuardrailResult(success=True, result=result.output)


def _run(steps):
    return AgentFlow(steps=steps).run("go")


def test_guardrail_retry_rejects_top_level_step():
    write, calls = _drafts()
    out = _run([Task(name="write", handler=write, guardrails=_raise_retry, max_retries=2)])
    assert calls == [None, "say final"]
    assert out["output"] == "final"


def test_guardrail_result_rejects_top_level_step():
    write, calls = _drafts()
    out = _run([Task(name="write", handler=write, guardrails=_return_result, max_retries=2)])
    assert calls == [None, "say final"]
    assert out["output"] == "final"


def test_guardrail_retry_rejects_nested_step():
    write, calls = _drafts()
    step = Task(name="write", handler=write, guardrails=_raise_retry, max_retries=2)
    out = _run([when("{{input}} == go", then_steps=[step])])
    assert calls[0] is None and calls[1:] == ["say final"]
    assert out["output"] == "final"


def test_guardrail_retry_exhausted_fails_step():
    step = Task(name="write", handler=lambda ctx: "draft", guardrails=_raise_retry, max_retries=1)
    out = _run([step])
    assert out["status"] == "failed"
