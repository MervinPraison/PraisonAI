"""Tests that auxiliary/internal LLM calls route through the configured
``small_model`` (issue #3494).

Covers the two live auxiliary call sites that previously always used the
primary agent model:

* the compaction/summarisation function built by
  ``Agent._create_llm_summarize_fn``; and
* LLM guardrail construction on both ``Agent`` and ``Task``.

Behaviour stays backward-compatible: when no ``small_model`` is configured the
primary model is used, exactly as before.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from praisonaiagents.agent.agent import Agent
from praisonaiagents.llm.openai_client import OpenAIClient


class _StubDefaults:
    def __init__(self, small_model=None, model=None):
        self.small_model = small_model
        self.model = model


def _patch_small_model(monkeypatch, small_model):
    """Force ``get_small_model`` config lookups to return ``small_model``."""
    from praisonaiagents.config import loader

    monkeypatch.setattr(
        loader, "get_default",
        lambda key, default=None: small_model if key == "small_model" else default,
    )
    monkeypatch.setattr(loader, "_agent_section_value", lambda key: None)


class TestSummarizeFnRouting:
    def test_uses_small_model_when_configured(self, monkeypatch):
        _patch_small_model(monkeypatch, "cheap-model")
        agent = Agent(instructions="test", llm="primary-model")

        captured = {}
        fake_client = MagicMock()

        def _create(model, **kwargs):
            captured["model"] = model
            resp = MagicMock()
            resp.choices[0].message.content = "summary"
            return resp

        fake_client.chat.completions.create.side_effect = _create

        with patch(
            "praisonaiagents.agent.agent._get_llm_functions",
            return_value={"get_openai_client": lambda *a, **k: fake_client},
        ):
            fn = agent._create_llm_summarize_fn()
            fn([{"role": "user", "content": "hello"}])

        assert captured["model"] == "cheap-model"

    def test_falls_back_to_primary_when_unset(self, monkeypatch):
        _patch_small_model(monkeypatch, None)
        agent = Agent(instructions="test", llm="primary-model")

        captured = {}
        fake_client = MagicMock()

        def _create(model, **kwargs):
            captured["model"] = model
            resp = MagicMock()
            resp.choices[0].message.content = "summary"
            return resp

        fake_client.chat.completions.create.side_effect = _create

        with patch(
            "praisonaiagents.agent.agent._get_llm_functions",
            return_value={"get_openai_client": lambda *a, **k: fake_client},
        ):
            fn = agent._create_llm_summarize_fn()
            fn([{"role": "user", "content": "hello"}])

        assert captured["model"] == "primary-model"


def _models_judging(agent, guardrail_fn, base_url="http://compatible.example/v1", api="chat"):
    """The models a text guardrail asks for on the agent's own client."""
    sdk = MagicMock()
    sdk.chat.completions.create.return_value.choices[0].message.content = "PASS"
    reply = SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="PASS")])
    sdk.responses.create.return_value = SimpleNamespace(
        id="r", model="m", status="completed", output=[reply], output_text="PASS", usage=None, error=None)
    client = OpenAIClient(api_key="agent-key", base_url=base_url)
    client._sync_client = sdk
    agent._Agent__openai_client = client
    assert guardrail_fn("hello") == (True, "hello")
    used, unused = (sdk.responses, sdk.chat.completions) if api == "responses" else (sdk.chat.completions, sdk.responses)
    unused.create.assert_not_called()
    return [call.kwargs["model"] for call in used.create.call_args_list]


@pytest.fixture
def llm_class():
    with patch("praisonaiagents.llm.LLM") as cls:
        cls.return_value.get_response.return_value = "PASS"
        yield cls


@pytest.fixture(autouse=True)
def _no_env_endpoint(monkeypatch):
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)


class TestGuardrailRouting:
    @pytest.mark.parametrize("small,asked", [("cheap-model", "cheap-model"), (None, "primary-model")])
    def test_agent_guardrail_model(self, monkeypatch, small, asked):
        _patch_small_model(monkeypatch, small)
        agent = Agent(instructions="test", llm="primary-model", guardrails="be nice")
        assert _models_judging(agent, agent._guardrail_fn) == [asked]

    def test_a_model_of_the_responses_api_is_asked_there(self, monkeypatch):
        _patch_small_model(monkeypatch, None)
        agent = Agent(instructions="test", llm="gpt-5-pro", guardrails="be nice")
        assert _models_judging(agent, agent._guardrail_fn, base_url=None, api="responses") == ["gpt-5-pro"]

    @pytest.mark.parametrize("agent_model", ["gpt-4o", "claude-compatible"])
    @pytest.mark.parametrize("small,settings", [
        ("claude-haiku-4-5", {}), ("anthropic/claude-haiku-4-5", {}),
        ("gpt-5-pro", {"api_key": "agent-key"}), ("openai/gpt-4o-mini", {"api_key": "agent-key"})])
    def test_small_model_goes_to_its_provider(self, monkeypatch, llm_class, agent_model, small, settings):
        pytest.importorskip("litellm")
        _patch_small_model(monkeypatch, small)
        agent = Agent(instructions="test", llm=agent_model, guardrails="be nice")
        assert _models_judging(agent, agent._guardrail_fn) == []
        llm_class.assert_called_once_with(model=small, **settings)

    @pytest.mark.parametrize("key", ["env-key", None])
    @pytest.mark.parametrize("small", ["anthropic/claude-haiku-4-5", "gpt-4o-mini"])
    def test_small_model_keeps_its_route_when_a_container_sets_the_model(self, monkeypatch, llm_class, small, key):
        pytest.importorskip("litellm")
        _patch_small_model(monkeypatch, small)
        monkeypatch.setenv("OPENAI_API_KEY", key) if key else monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        agent = Agent(instructions="test", guardrails="be nice")
        agent._apply_default_llm("anthropic/claude-sonnet-4-5")
        assert agent._guardrail_fn("hello") == (True, "hello")
        settings = {"api_key": key} if key and small == "gpt-4o-mini" else {}
        llm_class.assert_called_once_with(model=small, **settings)


class TestTaskGuardrailRouting:
    def test_task_guardrail_uses_small_model_for_string_llm(self, monkeypatch):
        _patch_small_model(monkeypatch, "cheap-model")

        from praisonaiagents.task.task import Task

        agent = Agent(instructions="test", llm="primary-model")
        task = Task(description="d", expected_output="o", agent=agent, guardrail="be nice")
        assert _models_judging(agent, task._guardrail_fn) == ["cheap-model"]

    def test_task_guardrail_prefers_llm_instance(self, monkeypatch):
        """A configured LLM instance (with endpoint/api-key) must win over the
        bare model-name string and must NOT be rerouted to small_model."""
        _patch_small_model(monkeypatch, "cheap-model")

        from praisonaiagents.task.task import Task

        captured = {}

        class _StubGuardrail:
            def __init__(self, description, llm=None):
                captured["llm"] = llm

        agent = Agent(instructions="test", llm="primary-model")
        sentinel_instance = object()
        agent.llm_instance = sentinel_instance

        with patch("praisonaiagents.guardrails.LLMGuardrail", _StubGuardrail):
            Task(description="d", expected_output="o", agent=agent, guardrail="be nice")

        assert captured["llm"] is sentinel_instance


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
