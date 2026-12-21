"""Regression tests for issue #7570, section 3: conditions and {{variables}}.

3a (condition operator parsing) and 3b (caller variables beat built-in
providers) are pinned here so the fixed behaviour cannot regress. 3c is the
live fix: runtime user prompts keep their literal ``{{...}}`` text on every
entry point unless the agent opts in with ``expand_prompt_variables=True``.
"""

import pytest

from praisonaiagents.conditions.evaluator import evaluate_condition
from praisonaiagents.utils.variables import substitute_variables


class TestConditionOperatorParsing:
    """3a — the operator comes from the template, never from a substituted value."""

    def test_contains_with_prose_value(self):
        assert evaluate_condition(
            "{{previous_output}} contains success",
            {},
            previous_output="Task completed in 5 seconds: success",
        )

    def test_contains_with_in_inside_value(self):
        assert evaluate_condition(
            "{{r}} contains approved",
            {"r": "The draft is approved. Nothing in it needs changes."},
        )

    def test_inequality_with_operator_inside_value(self):
        assert evaluate_condition("{{r}} != rejected", {"r": "if x == 1 then rejected"})

    def test_zero_is_not_truthy(self):
        assert not evaluate_condition("{{count}}", {"count": 0})

    def test_compound_conditions_warn_and_fail_safe(self, caplog):
        with caplog.at_level("WARNING"):
            assert not evaluate_condition("{{a}} > 5 and {{b}} < 3", {"a": 9, "b": 1})
        assert any("Compound conditions" in record.message for record in caplog.records)


class TestVariablePrecedence:
    """3b — the caller's own variables beat the built-in providers."""

    def test_caller_variables_win(self):
        out = substitute_variables(
            "Report for {{year}}/{{month}} on {{date}} id={{uuid}}",
            {"year": 1999, "month": "March", "date": "1999-03-01", "uuid": "order-42"},
        )
        assert out == "Report for 1999/March on 1999-03-01 id=order-42"

    def test_unknown_names_still_fall_back_to_providers(self):
        out = substitute_variables("today is {{today}}", {})
        assert out != "today is {{today}}"


class _Recorder:
    """Capture the user prompt a stubbed model call receives."""

    def __init__(self):
        self.seen: list[str] = []

    def __call__(self, messages, *args, **kwargs):
        from openai.types.chat import ChatCompletion

        users = [m["content"] for m in messages if m.get("role") == "user"]
        self.seen.append(users[-1])
        return ChatCompletion(
            id="x", created=0, model="m", object="chat.completion",
            choices=[{"index": 0, "finish_reason": "stop",
                      "message": {"role": "assistant", "content": "ok"}}],
        )


PROMPT = "In my Helm chart, what does `image: {{uuid}}` render to?"


class TestRuntimePromptExpansion:
    """3c — one shared decision for every entry point."""

    @pytest.fixture(autouse=True)
    def _api_key(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    def _agent(self, **kwargs):
        from praisonaiagents import Agent

        return Agent(name="a", instructions="x", model="gpt-4o-mini", output="silent", **kwargs)

    def test_start_keeps_literal_prompt_by_default(self, monkeypatch):
        recorder = _Recorder()
        agent = self._agent()
        monkeypatch.setattr(agent, "_chat_completion", recorder)
        agent.start(PROMPT)
        assert recorder.seen == [PROMPT]

    def test_start_expands_when_opted_in(self, monkeypatch):
        recorder = _Recorder()
        agent = self._agent(expand_prompt_variables=True)
        monkeypatch.setattr(agent, "_chat_completion", recorder)
        agent.start(PROMPT)
        assert recorder.seen != [PROMPT]
        assert "{{uuid}}" not in recorder.seen[0]

    def test_chat_keeps_literal_prompt_by_default(self, monkeypatch):
        recorder = _Recorder()
        agent = self._agent()
        monkeypatch.setattr(agent, "_chat_completion", recorder)
        agent.chat(PROMPT)
        assert recorder.seen == [PROMPT]

    def test_chat_expands_when_opted_in(self, monkeypatch):
        recorder = _Recorder()
        agent = self._agent(expand_prompt_variables=True)
        monkeypatch.setattr(agent, "_chat_completion", recorder)
        agent.chat(PROMPT)
        assert recorder.seen != [PROMPT]
        assert "{{uuid}}" not in recorder.seen[0]

    def test_start_and_chat_agree_by_default(self, monkeypatch):
        start_recorder, chat_recorder = _Recorder(), _Recorder()
        agent = self._agent()
        monkeypatch.setattr(agent, "_chat_completion", start_recorder)
        agent.start(PROMPT)
        monkeypatch.setattr(agent, "_chat_completion", chat_recorder)
        agent.chat(PROMPT)
        assert start_recorder.seen == chat_recorder.seen == [PROMPT]
