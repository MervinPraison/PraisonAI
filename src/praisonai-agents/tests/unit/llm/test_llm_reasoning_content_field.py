"""``reasoning_steps=True`` reads the reasoning LiteLLM puts on the message.

LiteLLM keeps ``reasoning_content`` as a field of the message itself; it is not
copied into ``provider_specific_fields``.
"""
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
    fake = dict(real, display_interaction=lambda prompt, text, **kw: shown.append(text))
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
    fake = dict(real, display_interaction=lambda prompt, text, **kw: shown.append(text))
    monkeypatch.setattr(llm_module, "_get_display_functions", lambda: fake)

    llm.get_response(
        "How many apples?", reasoning_steps=True, self_reflect=True,
        max_reflect=1, min_reflect=1, verbose=True,
    )

    assert any("Check the count." in text for text in shown)
