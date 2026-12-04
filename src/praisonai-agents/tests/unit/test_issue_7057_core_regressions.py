"""Regressions for #7057: session resume duplication, reasoning-model
classification of hybrid-thinking models, and shared HandoffConfig leakage."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import praisonaiagents.llm.model_capabilities as mc


# --- 1. Resuming an auto-saved session must not re-append restored turns ---

def _fake_completion(text):
    msg = SimpleNamespace(content=text, tool_calls=None, role="assistant", reasoning_content=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason="stop", index=0)],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        model="gpt-4o-mini",
    )


def test_history_resume_does_not_duplicate_transcript(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)
    from praisonaiagents import Agent, MemoryConfig
    from praisonaiagents.session import DefaultSessionStore

    store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
    for run, q in enumerate(["q1", "q2", "q3"], 1):  # each loop = a fresh process
        agent = Agent(
            name="a", instructions="x", llm="gpt-4o-mini",
            memory=MemoryConfig(history=True, auto_save="s1", user_id="u1"),
        )
        agent._session_store = store
        with patch.object(agent, "_chat_completion", return_value=_fake_completion("A" + q[1:])):
            agent.start(q, stream=False)
        contents = [m.content for m in store.get_session("s1").messages]
        assert len(contents) == 2 * run, contents

    assert contents == ["q1", "A1", "q2", "A2", "q3", "A3"]


# --- 2. Hybrid-thinking models are not o-series reasoning models ---

class _FakeLitellm:
    _PROVIDERS = {
        "anthropic/claude-sonnet-4-5": "anthropic",
        "claude-sonnet-4-5": "anthropic",
        "gemini/gemini-2.5-flash": "gemini",
        "mistral/magistral-medium-latest": "mistral",
        "xai/grok-3-mini": "xai",
    }

    def supports_reasoning(self, model):
        return model in self._PROVIDERS

    def get_llm_provider(self, model):
        return model, self._PROVIDERS[model], None, None


@pytest.fixture
def fake_litellm(monkeypatch):
    monkeypatch.setattr(mc, "_get_litellm", lambda: _FakeLitellm())
    mc.is_reasoning_model.cache_clear()
    yield
    mc.is_reasoning_model.cache_clear()


@pytest.mark.parametrize("model,expected", [
    ("anthropic/claude-sonnet-4-5", False),
    ("claude-sonnet-4-5", False),
    ("gemini/gemini-2.5-flash", False),
    ("mistral/magistral-medium-latest", False),
    ("gpt-4o", False),
    ("xai/grok-3-mini", True),
    ("o3-mini", True),
    ("openai/gpt-5", True),
    ("azure/o4-mini", True),
])
def test_is_reasoning_model_only_for_sampling_strict_models(fake_litellm, model, expected):
    assert mc.is_reasoning_model(model) is expected


# --- 3. A shared HandoffConfig is a template, not shared mutable state ---

def test_shared_handoff_config_does_not_leak():
    from praisonaiagents.agent.handoff import ContextPolicy, HandoffConfig, handoff

    target_a = SimpleNamespace(name="Sandbox")
    target_b = SimpleNamespace(name="Billing")
    shared = HandoffConfig(timeout_seconds=60)
    calls = []

    h_a = handoff(target_a, config=shared, tool_policy_mode="passthrough",
                  context_policy="none", on_handoff=lambda: calls.append("a"))
    h_b = handoff(target_b, config=shared, on_handoff=lambda: calls.append("b"))

    assert h_a.config.tool_policy.mode == "passthrough"
    assert h_a.config.context_policy is ContextPolicy.NONE
    assert h_b.config.tool_policy.mode == "intersect"
    assert h_b.config.context_policy is ContextPolicy.SUMMARY
    assert h_b.config.timeout_seconds == 60
    assert h_a.config is not h_b.config

    # The shared template is untouched.
    assert shared.tool_policy.mode == "intersect"
    assert shared.context_policy is ContextPolicy.SUMMARY
    assert shared.on_handoff is None

    # Each handoff resolves only its own callback.
    (h_b.config.on_handoff or h_b.on_handoff)()
    (h_a.config.on_handoff or h_a.on_handoff)()
    assert calls == ["b", "a"]


def test_handoff_owns_its_nested_tool_policy():
    from praisonaiagents.agent.handoff import HandoffConfig, HandoffToolPolicy, handoff

    target = SimpleNamespace(name="target")
    template = HandoffConfig(tool_policy=HandoffToolPolicy(blocked_tools=["fixture"]))
    first = handoff(target, config=template, tool_policy_mode="passthrough")
    second = handoff(target, config=template)

    first.config.tool_policy.blocked_tools.append("first_only")
    second.config.tool_policy.mode = "passthrough"

    assert template.tool_policy.mode == "intersect"
    assert template.tool_policy.blocked_tools == ["fixture"]
    assert second.config.tool_policy.blocked_tools == ["fixture"]
