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

from unittest.mock import MagicMock, patch

import pytest

from praisonaiagents.agent.agent import Agent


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


def _models_judging(agent, guardrail_fn):
    """The models a text guardrail asks for on the agent's own client."""
    client = MagicMock()
    client.sync_client.chat.completions.create.return_value.choices[0].message.content = "PASS"
    agent._Agent__openai_client = client
    assert guardrail_fn("hello") == (True, "hello")
    return [call.kwargs["model"] for call in client.sync_client.chat.completions.create.call_args_list]


class TestGuardrailRouting:
    @pytest.mark.parametrize("small,asked", [
        ("cheap-model", "cheap-model"), ("openai/gpt-4o-mini", "gpt-4o-mini"), (None, "primary-model")])
    def test_agent_guardrail_model(self, monkeypatch, small, asked):
        _patch_small_model(monkeypatch, small)
        agent = Agent(instructions="test", llm="primary-model", guardrails="be nice")
        assert _models_judging(agent, agent._guardrail_fn) == [asked]

    @pytest.mark.parametrize("small", ["claude-haiku-4-5", "anthropic/claude-haiku-4-5"])
    def test_small_model_of_another_provider_keeps_its_route(self, monkeypatch, small):
        _patch_small_model(monkeypatch, small)
        agent = Agent(instructions="test", llm="gpt-4o", guardrails="be nice")
        with patch("praisonaiagents.llm.LLM") as llm_class:
            llm_class.return_value.get_response.return_value = "PASS"
            assert _models_judging(agent, agent._guardrail_fn) == []
        llm_class.assert_called_once_with(model=small)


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
