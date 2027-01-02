"""Where each capability check asks LiteLLM, and what it answers without an answer."""
from types import SimpleNamespace as NS

import pytest

import praisonaiagents.llm.model_capabilities as mc

TOP, UTILS = "top", "utils"
CHECKS = {
    "supports_structured_outputs": ("supports_response_schema", [TOP]),
    "supports_function_calling": ("supports_function_calling", [TOP]),
    "supports_parallel_function_calling": ("supports_parallel_function_calling", [TOP]),
    "supports_web_search": ("supports_web_search", [TOP]),
    "supports_prompt_caching": ("supports_prompt_caching", [UTILS]),
    "supports_vision": ("supports_vision", [TOP]),
    "supports_pdf_input": ("supports_pdf_input", [TOP, UTILS]),
    "supports_audio_input": ("supports_audio_input", [TOP, UTILS]),
}


@pytest.fixture(params=sorted(CHECKS))
def check(request):
    getattr(mc, request.param).cache_clear()
    yield request.param
    getattr(mc, request.param).cache_clear()


def ask(monkeypatch, check, litellm, model="some/model"):
    getattr(mc, check).cache_clear()
    monkeypatch.setattr(mc, "_get_litellm", lambda: litellm)
    monkeypatch.setattr(mc, "_fallback_" + check, lambda model: ("static", model))
    return getattr(mc, check)(model)


@pytest.mark.parametrize("place", [TOP, UTILS])
def test_place(monkeypatch, check, place):
    name, places = CHECKS[check]

    def answer(*, model):
        return ("litellm", model)

    litellm = NS(utils=NS())
    setattr(litellm if place == TOP else litellm.utils, name, answer)
    expected = ("litellm", "some/model") if place in places else False
    assert ask(monkeypatch, check, litellm) == expected


def test_no_answer(monkeypatch, check):
    assert ask(monkeypatch, check, NS()) is False
    assert ask(monkeypatch, check, None) == ("static", "some/model")
    assert ask(monkeypatch, check, None, model="") is False
    assert ask(monkeypatch, check, None, model=None) is False

    def broken():
        raise RuntimeError("no import")

    getattr(mc, check).cache_clear()
    monkeypatch.setattr(mc, "_get_litellm", broken)
    assert getattr(mc, check)("some/model") == ("static", "some/model")


def test_top_level_wins(monkeypatch, check):
    name, places = CHECKS[check]
    litellm = NS(utils=NS(**{name: lambda model: "utils"}), **{name: lambda model: "top"})
    assert ask(monkeypatch, check, litellm) == places[0]
