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

    caplog.set_level(logging.ERROR)
    with pytest.raises(RuntimeError):
        client.create_completion(
            messages=[{"role": "user", "content": "ping"}], model="gpt-4o-mini"
        )

    logged = "\n".join(r.getMessage() for r in caplog.records)
    # 401 / invalid_api_key must not fall through to Chat Completions.
    assert "Responses API request refused" in logged
    assert "falling back to Chat Completions" not in logged
    assert "Error creating completion" not in logged
    _assert_no_key(logged)


def test_responses_auth_error_does_not_call_chat_completions(monkeypatch):
    from praisonaiagents.llm.openai_client import OpenAIClient

    calls = {"responses": 0, "chat": 0}

    def _raise_auth(**kwargs):
        calls["responses"] += 1
        raise RuntimeError(_BODY)

    def _chat(**kwargs):
        calls["chat"] += 1
        raise AssertionError("chat completions must not run after an auth failure")

    client = OpenAIClient(api_key="sk-not-a-real-key")
    client._sync_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_chat)),
        responses=types.SimpleNamespace(create=_raise_auth),
    )
    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, model: True)

    with pytest.raises(RuntimeError):
        client.create_completion(
            messages=[{"role": "user", "content": "ping"}], model="gpt-4o-mini"
        )

    assert calls["responses"] == 1
    assert calls["chat"] == 0


@pytest.mark.parametrize("status_code, detail", [
    (None, "Responses API is not supported for this model"),
    (400, "Unsupported parameter (request ID req_1401)"),
])
def test_responses_compat_error_still_falls_back(monkeypatch, status_code, detail):
    from praisonaiagents.llm.openai_client import OpenAIClient

    calls = {"responses": 0, "chat": 0}

    def _raise_compat(**kwargs):
        calls["responses"] += 1
        error = RuntimeError(detail)
        error.status_code = status_code
        raise error

    def _chat(**kwargs):
        calls["chat"] += 1
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="ok"))]
        )

    client = OpenAIClient(api_key="sk-not-a-real-key")
    client._sync_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_chat)),
        responses=types.SimpleNamespace(create=_raise_compat),
    )
    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, model: True)

    result = client.create_completion(
        messages=[{"role": "user", "content": "ping"}], model="gpt-4o-mini"
    )
    assert calls["responses"] == 1
    assert calls["chat"] == 1
    assert result.choices[0].message.content == "ok"


@pytest.mark.asyncio
async def test_async_responses_auth_error_does_not_call_chat_completions(monkeypatch):
    from praisonaiagents.llm.openai_client import OpenAIClient

    calls = {"responses": 0, "chat": 0}

    async def _raise_auth(**kwargs):
        calls["responses"] += 1
        raise RuntimeError(_BODY)

    async def _chat(**kwargs):
        calls["chat"] += 1
        raise AssertionError("chat completions must not run after an auth failure")

    client = OpenAIClient(api_key="sk-not-a-real-key")
    client._async_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_chat)),
        responses=types.SimpleNamespace(create=_raise_auth),
    )
    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, model: True)

    with pytest.raises(RuntimeError):
        await client.acreate_completion(
            messages=[{"role": "user", "content": "ping"}], model="gpt-4o-mini"
        )

    assert calls["responses"] == 1
    assert calls["chat"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_stream_auth_error_logs_redact_key(monkeypatch, caplog, use_async):
    from praisonaiagents.llm.openai_client import OpenAIClient

    def _raise(**kwargs):
        raise RuntimeError(_BODY)

    async def _araise(**kwargs):
        _raise()

    create = _araise if use_async else _raise
    client = OpenAIClient(api_key="sk-not-a-real-key")
    client._sync_client = client._async_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)),
        responses=types.SimpleNamespace(create=create),
    )
    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, model: True)

    caplog.set_level(logging.DEBUG)
    messages = [{"role": "user", "content": "ping"}]
    if use_async:
        await client.process_stream_response_async(messages, model="gpt-4o-mini")
    else:
        client.process_stream_response(messages, model="gpt-4o-mini")

    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "invalid_api_key" in logged
    assert "falling back" not in logged
    _assert_no_key(logged)


def test_start_stream_auth_error_logs_redact_key(monkeypatch, caplog):
    from praisonaiagents import Agent

    def _raise(**kwargs):
        raise RuntimeError(_BODY)

    async def _araise(**kwargs):
        _raise()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    agent = Agent(instructions="x", model="gpt-4o-mini", output="silent")
    for name, create in (("_sync_client", _raise), ("_async_client", _araise)):
        setattr(agent._openai_client, name, types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)),
            responses=types.SimpleNamespace(create=create),
        ))

    caplog.set_level(logging.WARNING)
    assert list(agent.start("ping", stream=True)) == []
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "OpenAI streaming error" in logged and "invalid_api_key" in logged
    _assert_no_key(logged)
