"""A YAML agent with a bare OpenAI model name uses the client that Python uses.

``Agent(llm="gpt-4o-mini")`` calls OpenAI with its own client. The YAML runner
wrapped the same name in ``{"model": ..., "max_tokens": 16384}``. A dict goes to
LiteLLM, which takes seconds to import, calls another endpoint and got an
output limit that nobody asked for.
"""

import pytest

from praisonai.framework_adapters.praisonai_adapter import PraisonAIAdapter


def _agent(details, default_model="gpt-5.5"):
    config = {"roles": {"writer": {
        "role": "Writer", "goal": "Write", "backstory": "B",
        "tasks": {"t": {"description": "D", "expected_output": "E"}},
        **details,
    }}}
    agents, _ = PraisonAIAdapter()._build_agents_and_tasks(
        config, "topic", {}, None, None, default_model,
    )
    return next(iter(agents.values()))


@pytest.fixture(autouse=True)
def _dummy_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")


@pytest.mark.parametrize("details, model", [
    ({"llm": "gpt-4o-mini"}, "gpt-4o-mini"),
    ({"llm": {"model": "gpt-4o-mini"}}, "gpt-4o-mini"),
    ({}, "gpt-5.5"),
])
def test_a_bare_openai_name_uses_the_builtin_client(details, model):
    agent = _agent(details)
    assert agent._using_custom_llm is False
    assert agent.llm == model


@pytest.mark.parametrize("details", [
    {"llm": "gpt-4o-mini", "max_tokens": 500},
    {"llm": {"model": "gpt-4o-mini", "temperature": 0.1}},
    {"llm": {"model": "gpt-4o-mini", "base_url": "http://localhost:1/v1"}},
    {"llm": "openai/gpt-4o-mini"},
    {"llm": "claude-sonnet-4-5"},
])
def test_other_specs_still_go_through_litellm(details):
    assert _agent(details)._using_custom_llm is True


def test_a_requested_output_limit_is_kept():
    assert _agent({"llm": "gpt-4o-mini", "max_tokens": 500}).llm_instance.max_tokens == 500
