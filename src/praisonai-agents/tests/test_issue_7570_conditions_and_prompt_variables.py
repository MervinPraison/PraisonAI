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
    """3c — one shared decision for every entry point.

    The historical behaviour (runtime prompt variables expand before the model
    sees them) stays the default on every entry point; ``expand_prompt_variables=False``
    opts out to keep the prompt literal.
    """

    @pytest.fixture(autouse=True)
    def _api_key(self, monkeypatch, tmp_path):
        # Isolate runtime state before tests construct an Agent: a scratch
        # PRAISONAI_HOME and working directory keep cached config and any
        # files the agent touches out of the real home (Issue #7570 review).
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)

    def _agent(self, **kwargs):
        from praisonaiagents import Agent

        kwargs.setdefault("instructions", "x")
        return Agent(name="a", model="gpt-4o-mini", output="silent", **kwargs)

    def test_start_expands_by_default(self, monkeypatch):
        recorder = _Recorder()
        agent = self._agent()
        monkeypatch.setattr(agent, "_chat_completion", recorder)
        agent.start(PROMPT)
        assert recorder.seen != [PROMPT]
        assert "{{uuid}}" not in recorder.seen[0]

    def test_start_keeps_literal_when_opted_out(self, monkeypatch):
        recorder = _Recorder()
        agent = self._agent(expand_prompt_variables=False)
        monkeypatch.setattr(agent, "_chat_completion", recorder)
        agent.start(PROMPT)
        assert recorder.seen == [PROMPT]

    def test_chat_expands_by_default(self, monkeypatch):
        recorder = _Recorder()
        agent = self._agent()
        monkeypatch.setattr(agent, "_chat_completion", recorder)
        agent.chat(PROMPT)
        assert recorder.seen != [PROMPT]
        assert "{{uuid}}" not in recorder.seen[0]

    def test_chat_keeps_literal_when_opted_out(self, monkeypatch):
        recorder = _Recorder()
        agent = self._agent(expand_prompt_variables=False)
        monkeypatch.setattr(agent, "_chat_completion", recorder)
        agent.chat(PROMPT)
        assert recorder.seen == [PROMPT]

    def test_all_entry_points_agree_by_default(self, monkeypatch):
        # Every entry point makes the same expansion decision (one shared
        # place), including chat() which used to leave the text alone.
        from praisonaiagents.agent.execution_mixin import _expand_runtime_prompt
        from praisonaiagents.utils.variables import DateProvider

        monkeypatch.setattr(DateProvider, "get_value", lambda self: "2026-01-02")
        prompt = "Report for {{date}}"
        agent = self._agent()
        start_recorder, chat_recorder = _Recorder(), _Recorder()
        monkeypatch.setattr(agent, "_chat_completion", start_recorder)
        agent.start(prompt)
        monkeypatch.setattr(agent, "_chat_completion", chat_recorder)
        agent.chat(prompt)
        assert start_recorder.seen == chat_recorder.seen == ["Report for 2026-01-02"]

        literal_agent = self._agent(expand_prompt_variables=False)
        assert _expand_runtime_prompt(literal_agent, prompt) == prompt

    def test_run_expands_exactly_once(self, monkeypatch):
        # run() expands the entry prompt and delegates to chat(); the marked
        # prompt must not be expanded a second time (Issue #7570 review).
        import praisonaiagents.utils.variables as variables_module

        calls = []
        real_substitute = variables_module.substitute_variables

        def counting_substitute(text, vars):
            calls.append(text)
            return real_substitute(text, vars)

        monkeypatch.setattr(variables_module, "substitute_variables", counting_substitute)

        recorder = _Recorder()
        agent = self._agent()
        monkeypatch.setattr(agent, "_chat_completion", recorder)
        agent.run(PROMPT)
        assert len(calls) == 1, f"expected one expansion pass, got {len(calls)}: {calls}"
        assert "{{uuid}}" not in recorder.seen[0]

    def test_instructions_fallback_expands_regardless_of_option(self, monkeypatch):
        # The instructions fallback is developer-authored text: it expands
        # even when runtime prompts are opted out (Issue #7570 review).
        # Pin the date provider so the assertion is independent of the clock.
        from praisonaiagents.utils.variables import DateProvider

        monkeypatch.setattr(DateProvider, "get_value", lambda self: "2026-01-02")
        recorder = _Recorder()
        agent = self._agent(instructions="Task with {{date}}", expand_prompt_variables=False)
        monkeypatch.setattr(agent, "_chat_completion", recorder)
        agent.start()
        assert recorder.seen == ["Task with 2026-01-02"]

    def test_structured_prompt_is_not_coerced(self, monkeypatch):
        # A multimodal prompt is structured content, not a template: the
        # expansion must return it unchanged instead of wrapping it in
        # a string subclass (Issue #7570 review).
        from praisonaiagents.agent.execution_mixin import _expand_runtime_prompt

        agent = self._agent()
        structured = [{"type": "text", "text": "see {{date}}"}]
        assert _expand_runtime_prompt(agent, structured) == structured
        assert isinstance(_expand_runtime_prompt(agent, structured), list)

    @pytest.mark.asyncio
    async def test_direct_achat_expands_by_default(self, monkeypatch):
        seen = []

        async def fake_impl(prompt, **kwargs):
            seen.append(prompt)
            return "ok"

        agent = self._agent()
        monkeypatch.setattr(agent, "_achat_impl", fake_impl)
        await agent.achat(PROMPT)
        assert len(seen) == 1 and "{{uuid}}" not in seen[0]

    @pytest.mark.asyncio
    async def test_direct_achat_keeps_literal_when_opted_out(self, monkeypatch):
        seen = []

        async def fake_impl(prompt, **kwargs):
            seen.append(prompt)
            return "ok"

        agent = self._agent(expand_prompt_variables=False)
        monkeypatch.setattr(agent, "_achat_impl", fake_impl)
        await agent.achat(PROMPT)
        assert seen == [PROMPT]

    def test_iter_stream_expands_by_default(self, monkeypatch):
        seen = []

        def fake_start_stream(prompt, **kwargs):
            seen.append(prompt)
            return iter(())

        agent = self._agent()
        monkeypatch.setattr(agent, "_start_stream", fake_start_stream)
        list(agent.iter_stream(PROMPT))
        assert len(seen) == 1 and "{{uuid}}" not in seen[0]

    def test_steering_append_preserves_expanded_marker(self):
        # Appending steering text must not drop the marker, or chat() would
        # expand an already-expanded prompt a second time (review).
        from praisonaiagents.agent.execution_mixin import (
            _ExpandedPrompt,
            _append_steering_text,
        )

        marked = _ExpandedPrompt("Request ID abc")
        combined = _append_steering_text(marked, "stop soon")
        assert isinstance(combined, _ExpandedPrompt)
        assert combined == "Request ID abc\n\nstop soon"
        plain = _append_steering_text("Request ID abc", "stop soon")
        assert not isinstance(plain, _ExpandedPrompt)

    def test_iter_stream_keeps_literal_when_opted_out(self, monkeypatch):
        seen = []

        def fake_start_stream(prompt, **kwargs):
            seen.append(prompt)
            return iter(())

        agent = self._agent(expand_prompt_variables=False)
        monkeypatch.setattr(agent, "_start_stream", fake_start_stream)
        list(agent.iter_stream(PROMPT))
        assert seen == [PROMPT]

    def test_run_and_chat_hand_managed_backend_the_same_prompt(self, monkeypatch):
        # Greptile: chat() expanded the prompt before the managed backend saw
        # it, while run() handed the backend the literal template. Both entry
        # points now expand first and give the backend identical text.
        from praisonaiagents.utils.variables import DateProvider

        monkeypatch.setattr(DateProvider, "get_value", lambda self: "2026-01-02")
        prompt = "Report for {{date}}"
        expected = "Report for 2026-01-02"
        seen = []

        class RecordingBackend:
            async def execute(self, prompt, **kwargs):
                seen.append(prompt)
                return "ok"

        agent = self._agent(backend=RecordingBackend())
        assert agent.run(prompt) == "ok"
        chat_agent = self._agent(backend=RecordingBackend())
        assert chat_agent.chat(prompt) == "ok"
        assert seen == [expected, expected]

    @pytest.mark.asyncio
    async def test_arun_and_achat_hand_managed_backend_the_same_prompt(self, monkeypatch):
        from praisonaiagents.utils.variables import DateProvider

        monkeypatch.setattr(DateProvider, "get_value", lambda self: "2026-01-02")
        prompt = "Report for {{date}}"
        expected = "Report for 2026-01-02"
        seen = []

        class RecordingBackend:
            async def execute(self, prompt, **kwargs):
                seen.append(prompt)
                return "ok"

        agent = self._agent(backend=RecordingBackend())
        assert await agent.arun(prompt) == "ok"
        chat_agent = self._agent(backend=RecordingBackend())
        assert await chat_agent.achat(prompt) == "ok"
        assert seen == [expected, expected]
