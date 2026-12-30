"""Non-streaming LiteLLM responses distinguish empty choices from empty text."""

import asyncio
import sys
import types
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonaiagents.llm import LLM
from praisonaiagents.llm.llm import LLMResponseError


def _dummy_tool() -> str:
    """Return a fixed string."""
    return "ok"


@pytest.fixture
def _stub_litellm(monkeypatch):
    fake = types.ModuleType("litellm")
    fake.suppress_debug_info = False
    fake.drop_params = False
    fake.set_verbose = False
    fake.completion = MagicMock()
    fake.acompletion = AsyncMock()
    monkeypatch.setitem(sys.modules, "litellm", fake)
    monkeypatch.setattr(LLM, "_litellm_module", fake)
    monkeypatch.setattr(LLM, "_litellm_configured", False)
    monkeypatch.setattr(LLM, "_logging_configured", True)
    yield
    # The stub has no __spec__, so find_spec("litellm") fails while it is in
    # sys.modules and the cached bundled model data is empty: drop it.
    from praisonaiagents.context import budgeter
    budgeter._bundled_model_cost.cache_clear()


@pytest.mark.parametrize("verbose", [False, True])
@pytest.mark.parametrize("choices", [[], None])
@pytest.mark.parametrize("reasoning_steps", [False, True])
def test_get_response_empty_choices_raises(
    _stub_litellm, verbose, choices, reasoning_steps
):
    llm = LLM(model="gemini/gemini-2.0-flash", verbose=verbose)
    llm._completion_with_retry = MagicMock(return_value={"choices": choices})

    with pytest.raises(LLMResponseError, match="returned no choices"):
        llm.get_response(
            prompt="hello",
            tools=[_dummy_tool],
            stream=False,
            verbose=verbose,
            reasoning_steps=reasoning_steps,
        )


@pytest.mark.parametrize("choices", [[], None])
@pytest.mark.parametrize("reasoning_steps", [False, True])
def test_get_response_async_empty_choices_raises(_stub_litellm, choices, reasoning_steps):
    llm = LLM(model="gemini/gemini-2.0-flash", verbose=False)
    llm._acompletion_with_retry = AsyncMock(
        return_value=types.SimpleNamespace(choices=choices)
    )

    with pytest.raises(LLMResponseError, match="returned no choices"):
        asyncio.run(
            llm.get_response_async(
                prompt="hello",
                tools=[_dummy_tool],
                stream=False,
                verbose=False,
                reasoning_steps=reasoning_steps,
            )
        )


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("message", "finish_reason", "expected_text", "expected_stop"),
    [
        ({"content": "hello"}, "stop", "hello", "completed"),
        ({"content": ""}, "stop", "", "completed"),
        ({"content": None, "refusal": "declined"}, "stop", "", "refused"),
        ({"content": None}, "content_filter", "", "content_filtered"),
    ],
)
def test_get_response_preserves_text_and_blocked_outcomes(
    _stub_litellm, use_async, message, finish_reason, expected_text, expected_stop
):
    llm = LLM(model="gemini/gemini-2.0-flash", verbose=False)
    response = {"choices": [{"message": message, "finish_reason": finish_reason}]}
    options = {"prompt": "hello", "tools": [_dummy_tool], "stream": False, "verbose": False}
    if use_async:
        llm._acompletion_with_retry = AsyncMock(return_value=response)
        result = asyncio.run(llm.get_response_async(**options))
    else:
        llm._completion_with_retry = MagicMock(return_value=response)
        result = llm.get_response(**options)

    assert result == expected_text
    assert llm._last_stop_reason == expected_stop


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("reasoning_steps", [False, True])
@pytest.mark.parametrize("return_token_usage", [False, True])
def test_recognized_provider_block_can_omit_choices(
    _stub_litellm, use_async, reasoning_steps, return_token_usage,
):
    llm = LLM(model="gemini/gemini-2.0-flash", verbose=False)
    response = {
        "choices": [],
        "status": "incomplete",
        "incomplete_details": {"reason": "content_filter"},
    }
    options = {
        "prompt": "hello", "tools": [_dummy_tool], "stream": False, "verbose": False,
        "reasoning_steps": reasoning_steps, "return_token_usage": return_token_usage,
    }
    if use_async:
        llm._acompletion_with_retry = AsyncMock(return_value=response)
        result = asyncio.run(llm.get_response_async(**options))
    else:
        llm._completion_with_retry = MagicMock(return_value=response)
        result = llm.get_response(**options)

    assert (result[0] if return_token_usage else result) == ""
    assert llm._last_stop_reason == "content_filtered"


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("choice", [{"finish_reason": "stop"}, {"message": None}])
def test_malformed_choice_without_message_raises(_stub_litellm, use_async, choice):
    llm = LLM(model="gemini/gemini-2.0-flash", verbose=False)
    response = {"choices": [choice]}
    options = {"prompt": "hello", "tools": [_dummy_tool], "stream": False, "verbose": False}
    with pytest.raises(LLMResponseError, match="choice without a message"):
        if use_async:
            llm._acompletion_with_retry = AsyncMock(return_value=response)
            asyncio.run(llm.get_response_async(**options))
        else:
            llm._completion_with_retry = MagicMock(return_value=response)
            llm.get_response(**options)
