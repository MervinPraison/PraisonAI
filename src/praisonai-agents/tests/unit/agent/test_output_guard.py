"""Stream boundaries must not affect the guard's verdict."""

import pytest

from praisonaiagents.agent.output_guard import OutputGuard, OutputGuardConfig
from praisonaiagents.config.feature_configs import ExecutionConfig
from praisonaiagents.errors import OutputDegenerateError


@pytest.mark.parametrize("cut", [1, 2, 3, 5, 13, 50])
def test_repetition_can_start_and_end_in_the_middle_of_a_delta(cut):
    guard = OutputGuard(OutputGuardConfig(repeat_threshold=3, repeat_window_chars=12))
    text = "prelude" + "　猫a!" * 3 + "more"
    with pytest.raises(OutputDegenerateError, match="repet"):
        for i in range(0, len(text), cut):
            guard.feed(text[i:i + cut])


def test_whitespace_has_its_own_inclusive_limit_and_resets():
    guard = OutputGuard(OutputGuardConfig(max_whitespace_run=10, repeat_threshold=3))
    guard.feed(" " * 10 + "x" + "\n" * 9)
    guard.feed("\t")
    with pytest.raises(OutputDegenerateError, match="whitespace"):
        guard.feed("\u2003")


def test_no_false_alarm_on_interrupted_patterns_or_repeats_outside_the_window():
    guard = OutputGuard(OutputGuardConfig(repeat_threshold=3, repeat_window_chars=9))
    for chunk in ("a", "bcabc", "acc", "1234" * 5, ""):
        guard.feed(chunk)


@pytest.mark.parametrize("options", [
    {"repeat_threshold": 1}, {"max_whitespace_run": -1}, {"repeat_window_chars": 3},
    {"repeat_threshold": 3.0}, {"max_whitespace_run": True}, {"enabled": "no"},
])
def test_invalid_thresholds_are_rejected_at_config_load(options):
    with pytest.raises(ValueError):
        ExecutionConfig(output_guard=options)


def test_guard_config_survives_serialization():
    config = ExecutionConfig(output_guard={"max_whitespace_run": 8})
    assert ExecutionConfig.from_dict(config.to_dict()).output_guard == OutputGuardConfig(max_whitespace_run=8)
    assert ExecutionConfig(output_guard=True).output_guard == OutputGuardConfig()
    assert not ExecutionConfig().output_guard


@pytest.mark.parametrize("api", ["run", "astart"])
@pytest.mark.parametrize("case", ["ok", "repeat", "read_error", "empty"])
def test_guarded_run_closes_the_provider_and_reports_the_outcome(tmp_path, monkeypatch, api, case):
    import asyncio
    from types import SimpleNamespace

    from openai.types.chat import ChatCompletionChunk
    from praisonaiagents import Agent
    from praisonaiagents.hooks import HookEvent, HookResult
    from praisonaiagents.llm.openai_client import OpenAIClient

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    calls, reads, closed, errors = [], [], [], []

    effects = []

    def apply_update(n: int) -> str:
        effects.append(n)
        return "updated"

    def chunk(delta, finish=None):
        return ChatCompletionChunk.model_validate({
            "id": "offline", "object": "chat.completion.chunk", "model": "gpt-4o-mini",
            "created": 0, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })

    async def chunks():
        try:
            if case in ("read_error", "empty"):
                if len(calls) == 1:
                    yield chunk({"tool_calls": [{
                        "index": 0, "id": "c1", "type": "function",
                        "function": {"name": "apply_update", "arguments": '{"n":7}'},
                    }]}, "tool_calls")
                elif case == "read_error":
                    raise RuntimeError("stream interrupted")
                return
            parts = ("hello", "ab", "abab", "unread") if case == "repeat" else ("hello", " world")
            for text in parts:
                reads.append(text)
                yield chunk({"content": text})
        finally:
            closed.append(True)

    sources = []

    async def create(**params):
        calls.append(params)
        sources.append(chunks())
        return sources[-1]

    def on_error(data):
        errors.append(data)
        return HookResult.allow()

    agent = Agent(
        name="guarded", instructions="x", model="gpt-4o-mini", tools=[apply_update],
        execution={"output_guard": {"repeat_threshold": 3}},
    )
    client = OpenAIClient(api_key="sk-test", base_url="http://127.0.0.1:1/v1")
    client._async_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)), responses=None,
    )
    agent._Agent__openai_client = client
    agent._unified_dispatcher = None
    handle = agent._hook_runner.registry.register_function(HookEvent.ON_ERROR, on_error)
    try:
        if api == "astart":
            outcome = asyncio.run(agent.astart("hi", stream=True, return_outcome=True))
        else:
            outcome = agent.run("hi", stream=True, return_outcome=True)
        assert all(c["stream"] and "_output_guard" not in c and "output_guard" not in c for c in calls)
        assert len(closed) == len(calls)
        if case in ("read_error", "empty"):
            assert len(calls) == 2 and effects == [7]
            assert outcome.reason == "failed"
            assert [event.error_type for event in errors] == ["GuardedStreamError"]
            return
        assert len(calls) == 1
        if case == "ok":
            assert outcome.reason == "completed" and outcome.output == "hello world"
            assert not errors
            return
        assert reads == ["hello", "ab", "abab"]
        assert "guarded" in outcome.error
        assert outcome.reason == "failed" and "repet" in outcome.error
        assert [event.error_type for event in errors] == ["OutputDegenerateError"]
    finally:
        agent._hook_runner.registry.unregister(handle)
        for source in sources:
            asyncio.run(source.aclose())


def test_cleanup_error_does_not_mask_the_guard():
    class BrokenClose:
        def __iter__(self):
            return iter(["abcd" * 3])

        def close(self):
            raise OSError("provider failed to close")

    guard = OutputGuard(OutputGuardConfig(repeat_threshold=3))
    with pytest.raises(OutputDegenerateError):
        next(guard.checked(BrokenClose()))


def test_workflow_yaml_enables_the_same_guard(tmp_path, monkeypatch):
    from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    workflow = YAMLWorkflowParser().parse_string("""
workflow:
  name: guarded
  output: stream
agents:
  writer:
    instructions: Write one paragraph
    llm: gpt-4o-mini
    execution:
      output_guard:
        max_whitespace_run: 17
steps:
  - agent: writer
    action: Write
""")
    assert workflow.stream
    assert workflow.steps[0].agent.execution.output_guard.max_whitespace_run == 17
