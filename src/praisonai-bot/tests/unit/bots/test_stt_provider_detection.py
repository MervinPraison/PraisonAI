"""Inbound STT picks an available provider and reports when none exists (Issue #7628)."""

import sys

import pytest

from praisonai_bot.bots import _stt
from praisonai_bot.bots._session import durability_degraded_owners
from praisonai_bot.bots._stt import _resolve_stt_model, transcribe_media_path

_KEYS = [env for env, _ in _stt._STT_MODELS_BY_KEY]


@pytest.fixture(autouse=True)
def _no_stt_keys(monkeypatch):
    for env in _KEYS:
        monkeypatch.delenv(env, raising=False)
    _stt._clear_stt_degraded()
    yield
    _stt._clear_stt_degraded()


def _stt_owner():
    return [
        o for o in durability_degraded_owners()
        if (o.owner_kind, o.owner_id) == _stt._STT_OWNER
    ]


def test_explicit_model_wins(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert _resolve_stt_model("deepgram/nova-2") == "deepgram/nova-2"


def test_auto_detects_provider_from_available_key(monkeypatch):
    assert _resolve_stt_model() is None
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert _resolve_stt_model() == "groq/whisper-large-v3"
    monkeypatch.setenv("OPENAI_API_KEY", "o")
    assert _resolve_stt_model() == "openai/gpt-transcribe"


def test_no_provider_records_degraded_after_default_failure(tmp_path, monkeypatch):
    audio = tmp_path / "v.ogg"
    audio.write_bytes(b"OggS")
    import praisonai_bot.tools.audio as audio_mod

    def _unavailable(path, language=None, model=None):
        assert model is None
        return {"success": False, "error": "provider unavailable"}

    monkeypatch.setattr(audio_mod, "stt_tool", _unavailable)
    assert transcribe_media_path(str(audio)) is None
    owners = _stt_owner()
    assert len(owners) == 1
    assert "gateway status --json" in owners[0].retry_hint


def test_success_uses_detected_model_and_clears_degraded(tmp_path, monkeypatch):
    audio = tmp_path / "v.ogg"
    audio.write_bytes(b"OggS")
    import praisonai_bot.tools.audio as audio_mod

    monkeypatch.setattr(audio_mod, "stt_tool", lambda *a, **kw: {"success": False})
    transcribe_media_path(str(audio))
    assert _stt_owner()

    seen = {}

    def _fake(path, language=None, model=None):
        seen["model"] = model
        return {"success": True, "text": "call me back"}

    monkeypatch.setattr(audio_mod, "stt_tool", _fake)
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert transcribe_media_path(str(audio)) == "call me back"
    assert seen["model"] == "groq/whisper-large-v3"
    assert not _stt_owner()


def test_explicit_model_keeps_default_provider_warning(tmp_path, monkeypatch):
    audio = tmp_path / "v.ogg"
    audio.write_bytes(b"OggS")
    import praisonai_bot.tools.audio as audio_mod

    monkeypatch.setattr(audio_mod, "stt_tool", lambda *a, **kw: {"success": False})
    assert transcribe_media_path(str(audio)) is None
    monkeypatch.setattr(audio_mod, "stt_tool", lambda *a, **kw: {
        "success": True, "text": "call me back",
    })
    assert transcribe_media_path(str(audio), model="custom/transcribe") == "call me back"
    assert _stt_owner()


def test_no_detected_key_keeps_existing_provider_resolution(tmp_path, monkeypatch):
    audio = tmp_path / "v.ogg"
    audio.write_bytes(b"OggS")
    import praisonai_bot.tools.audio as audio_mod

    def _configured_backend(path, language=None, model=None):
        assert model is None
        return {"success": True, "text": "local backend"}

    monkeypatch.setattr(audio_mod, "stt_tool", _configured_backend)
    assert transcribe_media_path(str(audio)) == "local backend"
    assert not _stt_owner()


@pytest.mark.asyncio
async def test_automatic_stt_failure_and_recovery_appear_in_gateway_health(monkeypatch):
    from praisonaiagents.bots import BotConfig
    from praisonai_bot.gateway.server import WebSocketGateway
    from praisonai_bot.tools import audio as audio_mod

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    gateway = WebSocketGateway()
    attempted = []

    def refused(path, *, language, model):
        attempted.append(model)
        return {"success": False, "error": "provider rejected the request"}

    monkeypatch.setattr(audio_mod, "stt_tool", refused)
    assert await _stt.transcribe_audio_bytes(b"OggS", BotConfig()) == _stt.DEFAULT_VOICE_PLACEHOLDER
    assert attempted == ["groq/whisper-large-v3"]
    owner, = [
        owner for owner in gateway.health().get("degraded_owners", [])
        if (owner["owner_kind"], owner["owner_id"]) == _stt._STT_OWNER
    ]
    assert "groq/whisper-large-v3" in owner["retry_hint"]

    monkeypatch.setattr(audio_mod, "stt_tool", lambda *args, **kwargs: {"success": True, "text": "hello"})
    assert await _stt.transcribe_audio_bytes(b"OggS", BotConfig()) == "hello"
    assert not any(
        (owner["owner_kind"], owner["owner_id"]) == _stt._STT_OWNER
        for owner in gateway.health().get("degraded_owners", [])
    )


@pytest.mark.parametrize("failure", ["missing_tool", "exception"])
def test_unavailable_automatic_transcription_is_reported(tmp_path, monkeypatch, failure):
    from praisonai_bot.tools import audio as audio_mod

    if failure == "missing_tool":
        monkeypatch.setitem(sys.modules, audio_mod.__name__, None)
    else:
        def unavailable(*args, **kwargs):
            raise RuntimeError("provider not available")

        monkeypatch.setattr(audio_mod, "stt_tool", unavailable)
    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"OggS")

    assert transcribe_media_path(str(audio)) is None
    owner, = _stt_owner()
    assert "OPENAI_API_KEY" in owner.retry_hint


def test_cli_stt_model_reaches_voice_notes_and_the_tool(tmp_path, monkeypatch):
    """``--stt-model`` applies to both; the default would replace it otherwise."""
    from praisonai_bot.cli.features.bots_cli import BotCapabilities, BotHandler
    from praisonai_bot.tools import audio as audio_mod

    used = []
    monkeypatch.setattr(audio_mod, "_get_audio_agent", lambda: type("Agent", (), {
        "transcribe": lambda self, path, model=None: used.append(model) or "hi"})())
    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"OggS")

    caps = BotCapabilities(
        stt=True, stt_model="openai/whisper-1", access={"admin_users": ["7"]})
    config = BotHandler._policy_config("t", caps)
    assert config.metadata["admin_users"] == ["7"]
    assert _stt.resolve_stt_config(config) == _stt.SttConfig(model="openai/whisper-1")

    tool, = [t for t in BotHandler()._build_tools(caps) if getattr(t, "name", "") == "stt"]
    assert tool(str(audio)) == "hi"
    assert used == ["openai/whisper-1"]
