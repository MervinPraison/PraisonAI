import json
import sys
from types import SimpleNamespace

import pytest
from praisonaiagents.llm.llm import LLM


@pytest.fixture(autouse=True)
def _stub_litellm(monkeypatch):
    stub = SimpleNamespace(
        suppress_debug_info=False,
        set_verbose=False,
        drop_params=False,
    )
    monkeypatch.setitem(sys.modules, "litellm", stub)
    monkeypatch.setattr(LLM, "_litellm_module", stub)
    monkeypatch.setattr(LLM, "_litellm_configured", False)
    monkeypatch.setattr(LLM, "_logging_configured", True)
    yield
    # The stub isn't a module, so find_spec("litellm") fails while it is in
    # sys.modules and the cached bundled model data is empty: drop it.
    from praisonaiagents.context import budgeter
    budgeter._bundled_model_cost.cache_clear()


def _make_response(content: str, provider_specific_fields=None, usage=None):
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                    "provider_specific_fields": provider_specific_fields,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
    }


def test_get_response_reasoning_steps_handles_null_provider_fields_and_usage(
    monkeypatch,
):
    llm = LLM(model="deepseek/deepseek-reasoner", verbose=False)
    monkeypatch.setattr(
        llm,
        "_completion_with_retry",
        lambda **kwargs: _make_response(
            "ok", provider_specific_fields=None, usage=None
        ),
    )

    result = llm.get_response("hello", reasoning_steps=True, verbose=False)
    assert result == "ok"


def test_get_response_self_reflect_reasoning_steps_handles_null_provider_fields(
    monkeypatch,
):
    llm = LLM(model="deepseek/deepseek-reasoner", verbose=False, self_reflect=True)
    responses = iter(
        [
            # An empty initial answer reaches the synchronous reflection path.
            _make_response("", provider_specific_fields=None, usage=None),
            _make_response(
                json.dumps({"reflection": "looks good", "satisfactory": "yes"}),
                provider_specific_fields=None,
                usage=None,
            ),
        ]
    )
    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return next(responses)

    monkeypatch.setattr(llm, "_completion_with_retry", fake_completion)

    result = llm.get_response(
        "hello",
        reasoning_steps=True,
        self_reflect=True,
        max_reflect=1,
        min_reflect=1,
        verbose=False,
    )
    assert result == ""
    assert len(calls) == 2
    assert calls[1]["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_get_response_async_reasoning_steps_handles_null_provider_fields(
    monkeypatch,
):
    llm = LLM(model="deepseek/deepseek-reasoner", verbose=False)

    async def fake_acompletion(**kwargs):
        return _make_response("async ok", provider_specific_fields=None, usage=None)

    monkeypatch.setattr(llm, "_acompletion_with_retry", fake_acompletion)

    result = await llm.get_response_async("hello", reasoning_steps=True, verbose=False)
    assert result == "async ok"


@pytest.mark.asyncio
async def test_get_response_async_self_reflect_reasoning_steps_handles_null_provider_fields(
    monkeypatch,
):
    llm = LLM(model="deepseek/deepseek-reasoner", verbose=False, self_reflect=True)
    responses = iter(
        [
            _make_response("async draft", provider_specific_fields=None, usage=None),
            _make_response(
                json.dumps({"reflection": "looks good", "satisfactory": "yes"}),
                provider_specific_fields=None,
                usage=None,
            ),
        ]
    )

    calls = []

    async def fake_acompletion(**kwargs):
        calls.append(kwargs)
        return next(responses)

    monkeypatch.setattr(llm, "_acompletion_with_retry", fake_acompletion)

    result = await llm.get_response_async(
        "hello",
        reasoning_steps=True,
        self_reflect=True,
        max_reflect=1,
        min_reflect=1,
        verbose=False,
    )
    assert result == "async draft"
    assert len(calls) == 2
    assert calls[1]["response_format"] == {"type": "json_object"}
