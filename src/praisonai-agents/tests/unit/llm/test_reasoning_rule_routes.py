"""The LiteLLM route and the native OpenAI route apply one reasoning-model rule."""

import pytest

from praisonaiagents.llm.llm import LLM
from praisonaiagents.llm.openai_client import _normalize_chat_params

MESSAGES = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}]
MODELS = ("gpt-4o", "o3-mini", "gpt-5-mini", "gpt-6-luna", "openai/gpt-6-luna")
OPTIONS = {
    "nothing": {},
    "temperature 0.3": {"temperature": 0.3},
    "temperature 1.0": {"temperature": 1.0},
    "top_p": {"top_p": 0.5},
    "logprobs": {"logprobs": True},
    "top_logprobs": {"top_logprobs": 2},
    "max_tokens": {"max_tokens": 10},
    "both limits": {"max_tokens": 10, "max_completion_tokens": 20},
    "effort": {"reasoning_effort": "high"},
    "effort in extra_body": {"extra_body": {"reasoning_effort": "high"}},
}
COMPARED = (
    "temperature", "top_p", "presence_penalty", "frequency_penalty", "logit_bias",
    "logprobs", "top_logprobs", "max_tokens", "max_completion_tokens",
    "reasoning_effort", "extra_body",
)
LUNA = ("gpt-6-luna", "openai/gpt-6-luna")


def _rule(params):
    return {key: params[key] for key in COMPARED if key in params}


def _differs(model, name, tools):
    """Where the LiteLLM route differs from the shared rule."""
    if model in LUNA and name == "top_logprobs" and not tools:
        return True  # its own copy of the rule does not count top_logprobs
    if model in LUNA and name == "effort in extra_body" and tools:
        return True  # the shared rule does not look in extra_body
    # Not part of the rule: LiteLLM's route drops an effort the model has no control for.
    return model == "gpt-4o" and name == "effort"


@pytest.mark.parametrize("tools", [False, True], ids=["alone", "with tools"])
@pytest.mark.parametrize("name", OPTIONS)
@pytest.mark.parametrize("model", MODELS)
def test_routes_agree(model, name, tools):
    options = dict(OPTIONS[name], **({"tools": TOOLS} if tools else {}))
    litellm_route = _rule(LLM(model=model)._build_completion_params(messages=MESSAGES, **options))
    shared = _rule(_normalize_chat_params({"model": model, "messages": MESSAGES, **options}))
    if _differs(model, name, tools):
        assert litellm_route != shared
    else:
        assert litellm_route == shared


@pytest.mark.parametrize("model", MODELS)
def test_litellm_route_keeps_a_tool_choice_for_a_tool_added_later(model, monkeypatch):
    """The web fetch tool is added after the rule, so a caller's choice must survive it."""
    llm = LLM(model=model, web_fetch=True)
    monkeypatch.setattr(llm, "_supports_web_fetch", lambda: True)
    params = llm._build_completion_params(messages=MESSAGES, tool_choice="required")
    assert params["tool_choice"] == "required"
