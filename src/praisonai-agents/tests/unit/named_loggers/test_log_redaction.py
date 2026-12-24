"""Provider error text is logged and displayed with credentials masked."""
import asyncio
import importlib
import io
import json
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonaiagents import main
from praisonaiagents._logging import StructuredFormatter, get_logger

KEY = "sk-proj-" + "Ab12" * 8


@pytest.mark.parametrize("name", [
    "main", "agent.chat_mixin", "agent.execution_mixin", "agent.image_agent", "agent.skill_review",
    "agents.autoagents", "compaction.compactor", "context.conversation", "knowledge.adapters.factories",
    "llm.llm", "llm.openai_client", "llm.failover", "memory.learn.manager", "process.process",
])
def test_module_loggers_mask_credentials(name, caplog):
    logger = importlib.import_module(f"praisonaiagents.{name}").logger
    logger.error(f"failed: {KEY}")
    logger.error("failed: %s", Exception(KEY))
    assert KEY not in caplog.text
    assert caplog.messages[-2:] == ["failed: [REDACTED]"] * 2


@pytest.mark.parametrize("formatter", [logging.Formatter(), StructuredFormatter()])
def test_tracebacks_are_masked(formatter, caplog):
    try:
        raise ValueError(f"401 {KEY}")
    except ValueError:
        get_logger("log_redaction_test").error("call failed", exc_info=True)
    out = formatter.format(caplog.records[-1])
    assert KEY not in out
    assert "ValueError: 401 [REDACTED]" in out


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
