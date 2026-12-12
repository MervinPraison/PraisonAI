"""Check the Gemini speech example with a synthetic provider response."""

import base64
import io
import runpy
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest


def test_gemini_example_keeps_provider_wav(monkeypatch, tmp_path):
    litellm = pytest.importorskip("litellm")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "sk-test")

    samples = b"\x01\x00\x02\x00"
    provider_audio = io.BytesIO()
    with wave.open(provider_audio, "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        audio.writeframes(samples)
    wav = provider_audio.getvalue()
    response = litellm.ModelResponse(
        model="gemini-3.8-flash-tts",
        choices=[{"message": {"role": "assistant", "audio": {
            "id": "test",
            "data": base64.b64encode(wav).decode(),
            "transcript": "Hello world!",
            "expires_at": 0,
        }}}],
    )
    completion = Mock(return_value=response)
    monkeypatch.setattr(litellm, "completion", completion)

    example = Path(__file__).resolve().parents[4] / "examples/python/audio/tts_gemini.py"
    runpy.run_path(str(example))

    assert completion.call_args.kwargs["model"] == "gemini-3.8-flash-tts"
    assert (tmp_path / "hello.wav").read_bytes() == wav
