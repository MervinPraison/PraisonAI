"""Replay judge completions go through the core LLM client, not raw litellm."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest


def _model_answer(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


@pytest.fixture
def complete(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    with (
        patch("praisonaiagents.llm.LLM._completion_with_retry", autospec=True) as complete,
        patch("litellm.completion", side_effect=AssertionError("raw litellm.completion must not be called")),
    ):
        yield complete


def test_read_image_for_judge_url_uses_core_llm(complete):
    from praisonai.replay.judge import _read_image_for_judge

    complete.return_value = _model_answer("A red square on a white background.")

    result = _read_image_for_judge("https://example.com/pic.png", model="openai/gpt-4o-mini")

    assert result == "[IMAGE DESCRIPTION: A red square on a white background.]"
    complete.assert_called_once()
    (llm,), options = complete.call_args
    assert llm.model == "openai/gpt-4o-mini"
    assert options["max_tokens"] == 500
    assert options["stream"] is False
    assert "temperature" not in options
    messages = options["messages"]
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    content = messages[0]["content"]
    assert isinstance(content, list)
    assert content[0]["type"] == "text"
    assert content[1] == {"type": "image_url", "image_url": {"url": "https://example.com/pic.png"}}


def test_read_image_for_judge_local_file_uses_core_llm(complete, tmp_path):
    from praisonai.replay.judge import _read_image_for_judge

    img = tmp_path / "sample.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    complete.return_value = _model_answer("A sample PNG image.")

    result = _read_image_for_judge(str(img), model="openai/gpt-4o-mini")

    assert result == "[IMAGE DESCRIPTION: A sample PNG image.]"
    complete.assert_called_once()
    _, options = complete.call_args
    image_part = options["messages"][0]["content"][1]
    assert image_part["type"] == "image_url"
    assert image_part["image_url"]["url"].startswith("data:image/png;base64,")


def test_read_image_for_judge_falls_back_on_error(complete):
    from praisonai.replay.judge import _read_image_for_judge

    complete.side_effect = RuntimeError("vision error")

    result = _read_image_for_judge("https://example.com/pic.png", model="openai/gpt-4o-mini")

    complete.assert_called_once()
    assert result.startswith("[Failed to read image: vision error")


def test_llm_summarize_uses_core_llm(complete):
    from praisonai.replay.judge import _llm_summarize

    complete.return_value = _model_answer("Key facts preserved.")
    long_text = "x" * 3000

    result = _llm_summarize(long_text, max_chars=900, model="openai/gpt-4o-mini", context="agent output")

    assert result == "[LLM SUMMARY of 3,000 chars]\nKey facts preserved."
    complete.assert_called_once()
    (llm,), options = complete.call_args
    assert llm.model == "openai/gpt-4o-mini"
    assert options["temperature"] == 0.1
    assert options["max_tokens"] == 300
    assert options["stream"] is False


def test_llm_summarize_falls_back_to_smart_truncate_on_error(complete):
    from praisonai.replay.judge import _llm_summarize

    complete.side_effect = RuntimeError("provider down")
    long_text = "A" * 500 + "B" * 500

    result = _llm_summarize(long_text, max_chars=200, model="openai/gpt-4o-mini")

    complete.assert_called_once()
    assert "TRUNCATED" in result
    assert result.startswith("A")
    assert result.endswith("B")


def test_chunked_evaluator_uses_core_llm(complete):
    from praisonai.replay.judge import ChunkedEvaluator

    complete.return_value = _model_answer("SCORE: 8.5\nWell structured chunk.")
    evaluator = ChunkedEvaluator(model="openai/gpt-4o-mini", temperature=0.2, max_tokens=600)

    with patch.object(evaluator, "_get_litellm", side_effect=AssertionError("_get_litellm must not be called")):
        result = evaluator.evaluate_chunk(
            chunk="Chunk body",
            chunk_index=1,
            total_chunks=3,
            prompt_template="Evaluate: {output}",
        )

    assert result["score"] == 8.5
    assert result["chunk_index"] == 1
    assert result["chunk_size"] == len("Chunk body")
    complete.assert_called_once()
    (llm,), options = complete.call_args
    assert llm.model == "openai/gpt-4o-mini"
    assert options["temperature"] == 0.2
    assert options["max_tokens"] == 600
    assert options["stream"] is False


def test_evaluate_tool_call_uses_core_llm(complete, tmp_path):
    from praisonai.replay.judge import ContextEffectivenessJudge

    complete.return_value = _model_answer(
        "INPUT_SCORE: 9\nOUTPUT_SCORE: 8\nCOMPLETENESS_SCORE: 10\nISSUES: none\nREASONING: Clean call"
    )
    judge = ContextEffectivenessJudge(model="openai/gpt-4o-mini", reports_dir=tmp_path)

    with patch.object(judge, "_get_litellm", side_effect=AssertionError("_get_litellm must not be called")):
        evaluation = judge._evaluate_tool_call(
            {"tool_name": "search_web", "agent_name": "researcher", "result": "ok", "was_truncated": False}
        )

    assert evaluation.input_quality_score == 9.0
    assert evaluation.output_utilization_score == 8.0
    assert evaluation.result_completeness == 10.0
    assert evaluation.reasoning == "Clean call"
    complete.assert_called_once()
    (llm,), options = complete.call_args
    assert llm.model == "openai/gpt-4o-mini"
    assert options["temperature"] == 0.1
    assert options["max_tokens"] == 300
    assert options["stream"] is False


def test_judge_agent_uses_core_llm(complete, tmp_path):
    from praisonai.replay.judge import ContextEffectivenessJudge

    complete.return_value = _model_answer(
        "TASK_SCORE: 9\nCONTEXT_SCORE: 8\nQUALITY_SCORE: 9\nINSTRUCTION_SCORE: 8\n"
        "HALLUCINATION_SCORE: 10\nERROR_SCORE: 10\nFAILURE_DETECTED: false\n"
        "REASONING: Solid\nSUGGESTIONS:\n- Keep it up"
    )
    judge = ContextEffectivenessJudge(
        model="openai/gpt-4o-mini", temperature=0.15, max_tokens=750, reports_dir=tmp_path
    )
    agent_info = {
        "inputs": ["Summarize"],
        "outputs": ["Summary"],
        "context": ["Context"],
        "tool_calls": [],
        "prompt_tokens": 50,
        "completion_tokens": 25,
    }

    with patch.object(judge, "_get_litellm", side_effect=AssertionError("_get_litellm must not be called")):
        score = judge._judge_agent("writer", agent_info)

    assert score.task_achievement_score == 9.0
    assert score.context_utilization_score == 8.0
    assert score.output_quality_score == 9.0
    complete.assert_called_once()
    (llm,), options = complete.call_args
    assert llm.model == "openai/gpt-4o-mini"
    assert options["temperature"] == 0.15
    assert options["max_tokens"] == 750
    assert options["stream"] is False


def test_judge_agent_chunked_uses_core_llm(complete, tmp_path):
    from praisonai.replay.judge import ContextEffectivenessJudge

    complete.return_value = _model_answer(
        "TASK_SCORE: 8\nCONTEXT_SCORE: 8\nQUALITY_SCORE: 8\nINSTRUCTION_SCORE: 8\n"
        "HALLUCINATION_SCORE: 9\nERROR_SCORE: 9\nFAILURE_DETECTED: false\n"
        "REASONING: Good chunk"
    )
    judge = ContextEffectivenessJudge(
        model="openai/gpt-4o-mini",
        temperature=0.1,
        max_tokens=700,
        chunked=True,
        chunk_size=1000,
        reports_dir=tmp_path,
    )
    agent_info = {
        "inputs": ["Analyze"],
        "outputs": ["A" * 3500],
        "context": ["Context"],
        "tool_calls": [],
        "prompt_tokens": 100,
        "completion_tokens": 500,
    }

    with patch.object(judge, "_get_litellm", side_effect=AssertionError("_get_litellm must not be called")):
        score = judge._judge_agent("analyst", agent_info)

    assert complete.call_count >= 2
    assert score.task_achievement_score == 8.0
    for call in complete.call_args_list:
        (llm,), options = call
        assert llm.model == "openai/gpt-4o-mini"
        assert options["temperature"] == 0.1
        assert options["max_tokens"] == 700
        assert options["stream"] is False


def test_first_core_llm_keeps_application_litellm_callbacks(complete, monkeypatch):
    import litellm
    from praisonaiagents.llm import LLM
    from praisonai.replay.judge import _llm_summarize

    def app_logger(*args, **kwargs):
        pass

    # The judge is the first core LLM user in this process.
    monkeypatch.setattr(LLM, "_logging_configured", False)
    monkeypatch.setattr(litellm, "callbacks", [app_logger])
    monkeypatch.setattr(litellm, "success_callback", [app_logger])
    monkeypatch.setattr(litellm, "_async_success_callback", [app_logger])
    complete.return_value = _model_answer("Key facts preserved.")

    _llm_summarize("x" * 3000, max_chars=900, model="openai/gpt-4o-mini", context="agent output")

    complete.assert_called_once()
    assert LLM._logging_configured is True
    assert app_logger in litellm.callbacks
    assert app_logger in litellm.success_callback
    assert app_logger in litellm._async_success_callback


def test_first_core_llm_keeps_callbacks_registered_meanwhile(monkeypatch):
    import litellm
    from praisonaiagents.llm import LLM

    def app_logger(*args, **kwargs):
        pass

    def other_thread_handler(*args, **kwargs):
        pass

    configure = LLM._configure_logging

    def configure_then_register():
        configure()
        # Another instance registers its events right after the reset.
        litellm.success_callback.append(other_thread_handler)
        litellm.callbacks.append(other_thread_handler)

    monkeypatch.setattr(LLM, "_logging_configured", False)
    monkeypatch.setattr(LLM, "_configure_logging", staticmethod(configure_then_register))
    monkeypatch.setattr(litellm, "callbacks", [app_logger])
    monkeypatch.setattr(litellm, "success_callback", [app_logger])
    monkeypatch.setattr(litellm, "_async_success_callback", [app_logger])

    LLM.ensure_configured(keep_callbacks=True)

    for name in ("callbacks", "success_callback"):
        live = getattr(litellm, name)
        assert app_logger in live and other_thread_handler in live, (name, live)
    assert app_logger in litellm._async_success_callback


def test_first_use_setup_runs_once_while_another_llm_is_built(monkeypatch):
    import threading

    import litellm
    from praisonaiagents.llm import LLM

    def app_logger(*args, **kwargs):
        pass

    configure = LLM._configure_logging
    calls = []
    other = {}

    def slow_configure():
        calls.append(threading.current_thread().name)
        if len(calls) == 1:
            # A plain LLM is built while the judge's first-use setup runs.
            other["thread"] = threading.Thread(
                target=lambda: LLM(model="openai/gpt-4o-mini"), name="other"
            )
            other["thread"].start()
            other["thread"].join(timeout=0.3)
        configure()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(LLM, "_logging_configured", False)
    monkeypatch.setattr(LLM, "_configure_logging", staticmethod(slow_configure))
    monkeypatch.setattr(litellm, "callbacks", [app_logger])
    monkeypatch.setattr(litellm, "success_callback", [app_logger])
    monkeypatch.setattr(litellm, "_async_success_callback", [])

    LLM.ensure_configured(keep_callbacks=True)
    other["thread"].join(timeout=5)

    assert not other["thread"].is_alive()
    assert calls == ["MainThread"]
    assert app_logger in litellm.callbacks
    assert app_logger in litellm.success_callback


def test_handled_provider_failure_prints_nothing(monkeypatch, capsys):
    from praisonai.replay.judge import _llm_summarize, _read_image_for_judge

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    # Skip the core client's retry back-off; the retries themselves still run.
    monkeypatch.setattr("praisonaiagents.llm.llm.time.sleep", lambda _seconds: None)
    with patch("litellm.completion", side_effect=RuntimeError("provider down")) as completion:
        summary = _llm_summarize("A" * 500 + "B" * 500, max_chars=200, model="openai/gpt-4o-mini")
        image = _read_image_for_judge("https://example.com/pic.png", model="openai/gpt-4o-mini")

    assert completion.called
    assert "TRUNCATED" in summary
    assert image.startswith("[Failed to read image: provider down")
    assert capsys.readouterr().out == ""
