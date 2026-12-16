"""Provider auth errors must not echo API key material into logs or the error panel."""

import io
import logging
import types
from collections import deque

import pytest

from praisonaiagents.secrets import redact_outbound

# Synthetic key fragment shaped like OpenAI's partly masked 401 echo.
_FAKE_TAIL = "ZQ9fakeTAIL"
_BODY = (
    "Error code: 401 - {'error': {'message': 'Incorrect API key provided: "
    f"sk-proj-AbCdfake********************{_FAKE_TAIL}. You can find your API key at "
    "https://platform.openai.com/account/api-keys.', 'type': 'invalid_request_error', "
    "'code': 'invalid_api_key'}}"
)


def _assert_no_key(text: str) -> None:
    assert "sk-proj-AbCd" not in text
    assert _FAKE_TAIL not in text


def test_redact_outbound_masks_partly_masked_key_echo():
    out = redact_outbound(_BODY)
    _assert_no_key(out)
    # The useful, non-secret parts survive.
    assert "invalid_api_key" in out
    assert "https://platform.openai.com/account/api-keys" in out


def test_redact_outbound_masks_ellipsis_masked_key():
    out = redact_outbound("Incorrect API key provided: sk-proj-***...***WXYZ.")
    assert "WXYZ" not in out
    assert out.endswith(".")


def test_redact_outbound_masks_tail_after_long_visible_prefix():
    out = redact_outbound("key sk-proj-AbCdEfGhIjKlMnOpQrSt****TAIL9 rejected")
    assert "TAIL9" not in out and "AbCdEf" not in out
    assert out.endswith(" rejected")


def test_redact_outbound_keeps_ordinary_asterisk_text():
    text = "Use the sk- prefix; ratings: ***** and 2*3=6"
    assert redact_outbound(text) == text


def test_display_error_panel_redacts_key(monkeypatch):
    from rich.console import Console

    import praisonaiagents.main as main_mod

    buf = io.StringIO()
    console = Console(file=buf, width=400, force_terminal=False)
    error_logs = deque(maxlen=main_mod.error_logs.maxlen)
    monkeypatch.setattr(main_mod, "error_logs", error_logs)
    main_mod.display_error(f"Unexpected error in chat: {_BODY}", console=console)
    _assert_no_key(buf.getvalue())
    _assert_no_key(error_logs[-1])


def test_openai_client_error_logs_redact_key(monkeypatch, caplog):
    from praisonaiagents.llm.openai_client import OpenAIClient

    def _raise(**kwargs):
        raise RuntimeError(_BODY)

    client = OpenAIClient(api_key="sk-not-a-real-key")
    client._sync_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_raise)),
        responses=types.SimpleNamespace(create=_raise),
    )
    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, model: True)

    caplog.set_level(logging.WARNING)
    with pytest.raises(RuntimeError):
        client.create_completion(
            messages=[{"role": "user", "content": "ping"}], model="gpt-4o-mini"
        )

    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "Responses API failed" in logged
    assert "Error creating completion" in logged
    _assert_no_key(logged)
