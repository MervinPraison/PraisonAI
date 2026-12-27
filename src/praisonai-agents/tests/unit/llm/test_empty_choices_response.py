"""Non-streaming responses with empty choices must not raise IndexError.

Providers (e.g. Gemini safety filters or OpenAI-compatible gateways) can
return a completion whose ``choices`` list is empty (or ``None``). Both
``LLM.get_response`` and ``LLM.get_response_async`` should treat that as an
empty reply with no tool calls instead of crashing with ``IndexError``.
"""

import asyncio
import sys
import types
from unittest.mock import AsyncMock, MagicMock

import pytest
from praisonaiagents.llm import LLM


def _dummy_tool() -> str:
    """Return a fixed string."""
    return "ok"


@pytest.fixture
def _stub_litellm(monkeypatch):
    if "litellm" not in sys.modules:
        fake = types.ModuleType("litellm")
        fake.suppress_debug_info = False
        fake.drop_params = False
        fake.set_verbose = False
        fake.completion = MagicMock()
        fake.acompletion = AsyncMock()
        monkeypatch.setitem(sys.modules, "litellm", fake)


@pytest.mark.parametrize("verbose", [False, True])
@pytest.mark.parametrize("choices", [[], None])
def test_get_response_empty_choices_returns_empty_string(
    _stub_litellm, verbose, choices
):
    llm = LLM(model="gemini/gemini-2.0-flash", verbose=verbose)
    llm._completion_with_retry = MagicMock(return_value={"choices": choices})

    result = llm.get_response(
        prompt="hello",
        tools=[_dummy_tool],
        stream=False,
        verbose=verbose,
    )

    assert result == ""


@pytest.mark.parametrize("choices", [[], None])
def test_get_response_async_empty_choices_returns_empty_string(_stub_litellm, choices):
    llm = LLM(model="gemini/gemini-2.0-flash", verbose=False)
    llm._acompletion_with_retry = AsyncMock(
        return_value=types.SimpleNamespace(choices=choices)
    )

    result = asyncio.run(
        llm.get_response_async(
            prompt="hello",
            tools=[_dummy_tool],
            stream=False,
            verbose=False,
        )
    )

    assert result == ""
