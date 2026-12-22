"""Public agent defaults use the existing cross-SDK model settings."""

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import loader
from praisonaiagents.llm.model_providers import DEFAULT_MODEL


@pytest.mark.parametrize(
    ("openai", "product", "expected"),
    [
        (None, " gpt-4o-mini ", "gpt-4o-mini"),
        ("gpt-4o", "gpt-4o-mini", "gpt-4o"),
        ("  ", "gpt-4o-mini", "gpt-4o-mini"),
        (None, "  ", DEFAULT_MODEL),
        (None, "ollama/test", "ollama/test"),
    ],
)
def test_agent_uses_model_environment_precedence(monkeypatch, openai, product, expected):
    monkeypatch.setattr(loader, "_defaults_has_any_values", lambda: False)
    monkeypatch.setattr(Agent, "_default_model_checked", False)
    monkeypatch.setattr(Agent, "_default_model", None)
    if openai is None:
        monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)
    else:
        monkeypatch.setenv("OPENAI_MODEL_NAME", openai)
    monkeypatch.setenv("PRAISONAI_MODEL", product)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    assert Agent(instructions="Reply clearly.").llm == expected
    assert Agent(model="gpt-4.1", instructions="Reply clearly.").llm == "gpt-4.1"
