"""Unit tests for GA Realtime protocol handling in ``praisonai.api.call``."""

from __future__ import annotations

import asyncio
import base64
import importlib
import json
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def call_mod():
    return importlib.import_module("praisonai.api.call")


def test_realtime_endpoint_ga_omits_beta_header_and_preview_keeps_it(monkeypatch, call_mod):
    monkeypatch.delenv("PRAISONAI_REALTIME_URL", raising=False)
    monkeypatch.delenv("PRAISONAI_REALTIME_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    monkeypatch.delenv("PRAISONAI_REALTIME_MODEL", raising=False)
    url, headers = call_mod._resolve_realtime_endpoint()
    assert url == "wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1"
    assert headers == {"Authorization": "Bearer sk-test"}
    assert "OpenAI-Beta" not in headers

    monkeypatch.setenv("PRAISONAI_REALTIME_MODEL", "gpt-4o-realtime-preview-2024-12-17")
    url_preview, headers_preview = call_mod._resolve_realtime_endpoint()
    assert "preview" in url_preview
    assert headers_preview["OpenAI-Beta"] == "realtime=v1"


def test_send_session_update_ga_vs_preview_payload(monkeypatch, call_mod):
    monkeypatch.delenv("PRAISONAI_REALTIME_URL", raising=False)
    monkeypatch.delenv("PRAISONAI_REALTIME_MODEL", raising=False)
    state = call_mod.CallAppState()
    sent = []

    class _FakeWS:
        async def send(self, msg):
            sent.append(json.loads(msg))

    asyncio.run(call_mod.send_session_update(state, _FakeWS()))
    assert len(sent) == 1
    ga_session = sent[0]["session"]
    assert sent[0]["type"] == "session.update"
    assert ga_session["type"] == "realtime"
    assert ga_session["output_modalities"] == ["audio"]
    assert ga_session["audio"]["input"]["format"] == {"type": "audio/pcmu"}
    assert ga_session["audio"]["input"]["turn_detection"]["type"] == "server_vad"
    assert ga_session["audio"]["output"]["format"] == {"type": "audio/pcmu"}
    assert ga_session["audio"]["output"]["voice"] == call_mod.VOICE
    assert "input_audio_format" not in ga_session
    assert "modalities" not in ga_session
    assert "temperature" not in ga_session

    sent.clear()
    asyncio.run(
        call_mod.send_session_update(
            state,
            _FakeWS(),
            realtime_url="wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview",
        )
    )
    assert len(sent) == 1
    beta_session = sent[0]["session"]
    assert "type" not in beta_session
    assert beta_session["input_audio_format"] == "g711_ulaw"
    assert beta_session["output_audio_format"] == "g711_ulaw"
    assert beta_session["modalities"] == ["text", "audio"]


def test_handle_media_stream_forwards_ga_and_legacy_audio_deltas(monkeypatch, call_mod):
    pytest.importorskip("fastapi")
    monkeypatch.delenv("PRAISONAI_REALTIME_URL", raising=False)
    monkeypatch.delenv("PRAISONAI_REALTIME_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("CALL_SERVER_TOKEN", "secret-token")

    state = call_mod.CallAppState()
    ga_b64 = base64.b64encode(b"ga-audio").decode("utf-8")
    legacy_b64 = base64.b64encode(b"legacy-audio").decode("utf-8")
    sent_to_openai = []
    sent_to_twilio = []
    connect_calls = []

    class _FakeOpenAIWS:
        open = True

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def send(self, msg):
            sent_to_openai.append(json.loads(msg))

        async def close(self):
            self.open = False

        def __aiter__(self):
            async def _gen():
                yield json.dumps({"type": "response.output_audio.delta", "delta": ga_b64})
                yield json.dumps({"type": "response.audio.delta", "delta": legacy_b64})
            return _gen()

    def _fake_connect(url, **kwargs):
        connect_calls.append((url, kwargs))
        return _FakeOpenAIWS()

    monkeypatch.setitem(sys.modules, "websockets", SimpleNamespace(connect=_fake_connect))

    class _FakeTwilioWS:
        def __init__(self):
            self.app = SimpleNamespace(state=SimpleNamespace(call_state=state))
            self.query_params = {}
            self.headers = {"x-call-token": "secret-token"}
            self.client = SimpleNamespace(host="127.0.0.1")
            self.accepted = False

        async def accept(self):
            self.accepted = True

        async def close(self, code=1000, reason=""):
            pass

        async def iter_text(self):
            yield json.dumps({"event": "start", "start": {"streamSid": "MZ123"}})

        async def send_json(self, payload):
            sent_to_twilio.append(payload)

    ws = _FakeTwilioWS()
    asyncio.run(call_mod.handle_media_stream(ws))

    assert ws.accepted is True
    assert len(connect_calls) == 1
    assert connect_calls[0][0] == "wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1"
    assert "OpenAI-Beta" not in connect_calls[0][1]["extra_headers"]
    assert sent_to_openai[0]["session"]["type"] == "realtime"
    assert [m["media"]["payload"] for m in sent_to_twilio] == [ga_b64, legacy_b64]
