"""Provider error text is logged and displayed with credentials masked."""
import asyncio
import importlib
import io
import json
import logging
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonaiagents import main
from praisonaiagents._logging import StructuredFormatter, get_logger
from praisonaiagents.secrets import redact_outbound

KEY = "sk-proj-" + "Ab12" * 8


@pytest.mark.parametrize("name", [
    "agent.chat_mixin", "agent.execution_mixin", "agent.skill_review",
    "agents.autoagents", "compaction.compactor", "context.conversation", "knowledge.adapters.factories",
    "llm.llm", "llm.openai_client", "llm.failover", "memory.learn.manager", "process.process",
    "agent.tool_execution", "agent.memory_mixin", "agent.unified_execution_mixin", "context.optimizer",
    "compaction.memory_flush", "session.title", "tools.call_executor", "tools.base",
    "gateway.adapters.recipe_adapter",
])
def test_module_loggers_mask_credentials(name, caplog):
    logger = importlib.import_module(f"praisonaiagents.{name}").logger
    logger.error(f"failed: {KEY}")
    logger.error("failed: %s", Exception(KEY))
    assert KEY not in caplog.text
    assert caplog.messages[-2:] == ["failed: [REDACTED]"] * 2


def test_compressor_masks_credentials(caplog):
    from praisonaiagents.context.compressor import ContextCompressor

    llm = MagicMock(spec=["achat"], achat=AsyncMock(side_effect=RuntimeError(KEY)))
    asyncio.run(ContextCompressor(llm)._summarize_with_llm([{"role": "user", "content": "hi"}], 10))
    assert "LLM summarization failed: [REDACTED]" in caplog.text


@pytest.mark.parametrize("call,message", [
    ("generate", "Error generating image"), ("edit", "Error editing image"),
    ("variation", "Error generating variations"),
    ("chat", "Failed to generate image"), ("achat", "Failed to generate image"),
])
def test_image_agent_errors_are_masked(call, message, caplog, monkeypatch):
    import litellm
    from praisonaiagents import ImageAgent

    fail = MagicMock(side_effect=RuntimeError(f"401 {KEY}"))
    monkeypatch.setattr(litellm, "image_edit", fail)
    monkeypatch.setattr(litellm, "image_variation", fail)
    console = MagicMock()
    monkeypatch.setattr(ImageAgent, "console", console)
    agent = ImageAgent(llm="openai/gpt-image-1")
    agent._litellm, agent.verbose = fail, True
    try:
        result = getattr(agent, call)(*["cat.png", "add a hat"][:2 if call == "edit" else 1])
        if call == "achat":
            asyncio.run(result)
    except RuntimeError:
        pass
    printed = str(console.print.call_args_list)
    assert f"{message}: 401 [REDACTED]" in printed
    assert KEY not in printed + caplog.text


def test_redaction_does_not_wait_for_the_registry_lock(monkeypatch):
    # A finalizer or signal handler can log while its own thread holds the lock.
    lock = threading.Lock()
    monkeypatch.setattr("praisonaiagents.secrets._redaction_lock", lock)
    result = []
    with lock:
        thread = threading.Thread(target=lambda: result.append(redact_outbound(f"at {KEY}")), daemon=True)
        thread.start()
        thread.join(5)
        assert result == ["at [REDACTED]"]


@pytest.mark.parametrize("formatter", [logging.Formatter(), StructuredFormatter()])
def test_tracebacks_are_masked(formatter, caplog):
    try:
        raise ValueError(f"401 {KEY}")
    except ValueError:
        get_logger("log_redaction_test").error("call failed", exc_info=True)
    out = formatter.format(caplog.records[-1])
    assert KEY not in out
    assert "ValueError: 401 [REDACTED]" in out


def _log_error(error, caplog):
    try:
        try:
            raise ValueError(f"inner {KEY}")
        except ValueError as inner:
            raise error from inner
    except Exception:
        get_logger("log_redaction_test").error("call failed", exc_info=True)
    return caplog.records[-1]


@pytest.mark.parametrize("error,message", [
    (ValueError(f"401 {KEY}"), "401 [REDACTED]"),
    (FileNotFoundError(2, f"no {KEY}"), "[Errno 2] no [REDACTED]"),
    (RuntimeError("outer"), "outer"),
])
def test_masked_record_keeps_exception_type_and_traceback(error, message, caplog):
    original = str(error)
    record = _log_error(error, caplog)
    kind, masked, tb = record.exc_info
    assert (kind, str(masked), tb) == (type(error), message, error.__traceback__)
    assert masked.__cause__ is None and str(error) == original
    for formatter in (logging.Formatter(), StructuredFormatter()):
        out = formatter.format(record)
        assert "ValueError: inner [REDACTED]" in out and message in out and KEY not in out


def test_exception_that_needs_more_than_a_message_is_logged_as_text(caplog):
    class ProviderError(Exception):
        def __init__(self, *, body):
            self.body = body

        def __str__(self):
            return f"body {self.body}"

    record = _log_error(ProviderError(body=KEY), caplog)
    assert record.exc_info is None
    assert "ProviderError: body [REDACTED]" in record.exc_text and KEY not in record.exc_text


def test_records_without_credentials_are_untouched(caplog, monkeypatch):
    # A value found only in a stack frame (here, this file's name) is no credential.
    monkeypatch.setattr("praisonaiagents.secrets._redaction_values", {"test_log_redaction"})
    error = ValueError("plain")
    try:
        raise error
    except ValueError:
        get_logger("log_redaction_test").error("call %s failed", "x", exc_info=True)
    record = caplog.records[-1]
    assert (record.msg, record.args, record.exc_info[1]) == ("call %s failed", ("x",), error)


def test_adapter_logger_masks_credentials(caplog):
    get_logger("log_redaction_test", extra_data={"a": 1}).error("failed: %s", KEY)
    assert caplog.messages[-1] == "failed: [REDACTED]"
    assert json.loads(StructuredFormatter().format(caplog.records[-1]))["a"] == 1


@pytest.mark.parametrize("is_async", [False, True])
def test_display_error_masks_credentials(is_async):
    from rich.console import Console

    out = io.StringIO()
    console = Console(file=out, width=200)
    if is_async:
        asyncio.run(main.adisplay_error(f"401 {KEY}", console=console))
    else:
        main.display_error(f"401 {KEY}", console=console)
    assert "401 [REDACTED]" in out.getvalue()
    assert KEY not in out.getvalue()
    assert main.error_logs[-1] == "401 [REDACTED]"


@pytest.mark.parametrize("is_async", [False, True])
def test_structured_output_error_is_masked_in_log(is_async, caplog):
    from praisonaiagents.llm.openai_client import OpenAIClient

    client = OpenAIClient(api_key="not-a-key")
    error = RuntimeError(f"401 {KEY}")
    with pytest.raises(RuntimeError) as raised:
        if is_async:
            client._async_client = MagicMock()
            client._async_client.beta.chat.completions.parse = AsyncMock(side_effect=error)
            asyncio.run(client.aparse_structured_output([], dict))
        else:
            client._sync_client = MagicMock()
            client._sync_client.beta.chat.completions.parse.side_effect = error
            client.parse_structured_output([], dict)
    assert raised.value is error
    assert "401 [REDACTED]" in caplog.text
    assert KEY not in caplog.text
