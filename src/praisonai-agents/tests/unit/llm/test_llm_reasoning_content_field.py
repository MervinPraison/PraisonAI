"""``reasoning_steps=True`` reads the reasoning LiteLLM puts on the message.

LiteLLM keeps ``reasoning_content`` as a field of the message itself; it is not
copied into ``provider_specific_fields``.
"""
import io
import json

import pytest

from praisonaiagents.llm.llm import LLM

ModelResponse = pytest.importorskip("litellm").ModelResponse


def _response(content, reasoning="Count the apples first."):
    return ModelResponse(
        model="deepseek-reasoner",
        choices=[{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": content, "reasoning_content": reasoning},
        }],
    )


def _reasoning_events(events):
    return [e.content for e in events if getattr(e, "is_reasoning", False)]


def test_message_keeps_reasoning_out_of_provider_specific_fields():
    message = _response("3").choices[0].message
    assert message.reasoning_content == "Count the apples first."
    assert "reasoning_content" not in (message.provider_specific_fields or {})


def test_get_response_reasoning_steps_emits_reasoning(monkeypatch):
    llm = LLM(model="deepseek/deepseek-reasoner", verbose=False)
    monkeypatch.setattr(llm, "_completion_with_retry", lambda **kwargs: _response("3"))
    events = []

    result = llm.get_response(
        "How many apples?", reasoning_steps=True, verbose=False,
        stream_callback=events.append, emit_events=True,
    )

    assert result == "3"
    assert _reasoning_events(events) == ["Count the apples first."]


@pytest.mark.asyncio
async def test_get_response_async_reasoning_steps_shows_reasoning(monkeypatch):
    llm = LLM(model="deepseek/deepseek-reasoner", verbose=False)

    async def fake_acompletion(**kwargs):
        return _response("3")

    monkeypatch.setattr(llm, "_acompletion_with_retry", fake_acompletion)
    shown = []
    from praisonaiagents.llm import llm as llm_module
    real = llm_module._get_display_functions()
    fake = dict(real, display_interaction=lambda prompt, text, **kw: shown.append(kw.get("_display_prefix", "") + text))
    monkeypatch.setattr(llm_module, "_get_display_functions", lambda: fake)

    result = await llm.get_response_async("How many apples?", reasoning_steps=True, verbose=True)

    assert result == "3"
    assert any("Count the apples first." in text for text in shown)


def test_self_reflection_reads_reasoning(monkeypatch):
    llm = LLM(model="deepseek/deepseek-reasoner", verbose=False, self_reflect=True)
    responses = iter([
        _response(""),
        _response(json.dumps({"reflection": "fine", "satisfactory": "yes"}), "Check the count."),
    ])
    monkeypatch.setattr(llm, "_completion_with_retry", lambda **kwargs: next(responses))
    shown = []
    from praisonaiagents.llm import llm as llm_module
    real = llm_module._get_display_functions()
    fake = dict(real, display_interaction=lambda prompt, text, **kw: shown.append(kw.get("_display_prefix", "") + text))
    monkeypatch.setattr(llm_module, "_get_display_functions", lambda: fake)

    llm.get_response(
        "How many apples?", reasoning_steps=True, self_reflect=True,
        max_reflect=1, min_reflect=1, verbose=True,
    )

    assert any("Check the count." in text for text in shown)



@pytest.fixture
def status_jsonl(monkeypatch):
    from praisonaiagents import main
    from praisonaiagents.output import status

    monkeypatch.setattr(main, "sync_display_callbacks", main.sync_display_callbacks.copy())
    monkeypatch.setattr(status, "_status_output_enabled", False)
    monkeypatch.setattr(status, "_status_output", None)
    monkeypatch.setattr(status, "_ai_call_count", 0)
    output = io.StringIO()
    status.enable_status_output(file=output, format="jsonl")
    return output


def _status_responses(output):
    events = [json.loads(line) for line in output.getvalue().splitlines()]
    return [event["content"] for event in events if event["event"] == "output"]


@pytest.mark.parametrize("verbose", [False, True])
@pytest.mark.parametrize(
    "reasoning",
    ["Count the apples first.", "Count the apples first. " * 40, "Count the apples first. " * 1000],
    ids=["short", "long", "over-display-limit"],
)
def test_reasoning_display_preserves_sync_jsonl_answer(monkeypatch, status_jsonl, verbose, reasoning):
    from rich.console import Console

    answer = '{"count":3}'
    terminal = io.StringIO()
    llm = LLM(model="deepseek/deepseek-reasoner", verbose=False)
    monkeypatch.setattr(llm, "_console", Console(file=terminal, width=100))
    monkeypatch.setattr(llm, "_completion_with_retry", lambda **kwargs: _response(answer, reasoning))

    assert llm.get_response("Return JSON", reasoning_steps=True, stream=False, verbose=verbose) == answer
    assert _status_responses(status_jsonl) == [answer]
    assert ("Count the apples first." in terminal.getvalue()) == verbose
    assert (answer in terminal.getvalue()) == verbose


@pytest.mark.asyncio
async def test_reasoning_display_preserves_async_jsonl_answer(monkeypatch, status_jsonl):
    from rich.console import Console

    answer = '{"count":3}'
    terminal = io.StringIO()
    llm = LLM(model="deepseek/deepseek-reasoner", verbose=False)

    async def fake_acompletion(**kwargs):
        return _response(answer, "Count the apples first. " * 1000)

    monkeypatch.setattr(llm, "_console", Console(file=terminal, width=100))
    monkeypatch.setattr(llm, "_acompletion_with_retry", fake_acompletion)

    assert await llm.get_response_async("Return JSON", reasoning_steps=True, stream=False, verbose=True) == answer
    assert _status_responses(status_jsonl) == [answer]
    assert "Count the apples first." in terminal.getvalue()
    assert answer in terminal.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("reasoning", ["Check the count.", None], ids=["reasoning", "no-reasoning"])
@pytest.mark.parametrize("observer", ["jsonl", "callback"])
async def test_intermediate_reflection_display_and_callbacks(
    monkeypatch, status_jsonl, asynchronous, reasoning, observer
):
    from praisonaiagents import register_display_callback
    from rich.console import Console

    interactions = []

    def on_interaction(message, response):
        interactions.append((message, response))

    if observer == "callback":
        register_display_callback("interaction", on_interaction)

    # The sync tool loop returns directly for a nonempty first answer.
    answer = '{"count":3}' if asynchronous else ""
    terminal = io.StringIO()
    llm = LLM(model="deepseek/deepseek-reasoner", verbose=False)
    monkeypatch.setattr(llm, "_console", Console(file=terminal, width=100))
    reflection = json.dumps({"reflection": "Looks good.", "satisfactory": "yes"})
    responses = iter([_response(answer), _response(reflection, reasoning)])

    async def fake_acompletion(**kwargs):
        return next(responses)

    options = {"reasoning_steps": True, "stream": False, "verbose": True,
               "self_reflect": True, "max_reflect": 1, "min_reflect": 1}
    if asynchronous:
        monkeypatch.setattr(llm, "_acompletion_with_retry", fake_acompletion)
        result = await llm.get_response_async("Return JSON", **options)
    else:
        monkeypatch.setattr(llm, "_completion_with_retry", lambda **kwargs: next(responses))
        result = llm.get_response("Return JSON", **options)

    assert result == answer
    heading = "Reflection reasoning:" if reasoning else "Self-reflection (non-streaming):"
    if observer == "jsonl":
        assert _status_responses(status_jsonl) == ([answer] if answer else [])
    else:
        expected = f"{reasoning}\n\nReflection result:\n{reflection}" if reasoning else reflection
        assert (heading, expected) in interactions
    assert heading in terminal.getvalue()
