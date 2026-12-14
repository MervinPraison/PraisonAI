"""Check the Gemini speech example with a synthetic provider response."""

import base64
import io
import runpy
import wave
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from unittest.mock import Mock

import pytest

from praisonaiagents._logging import get_logger

_FRAMES = 2400
_SAMPLES = b"".join(i.to_bytes(2, "little", signed=True) for i in range(-1200, 1200))


def _wav(samples):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        audio.writeframes(samples)
    return buffer.getvalue()


def _litellm_version():
    parts = []
    for part in version("litellm").split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts)


@pytest.mark.parametrize("provider_audio", [_SAMPLES, _wav(_SAMPLES)], ids=["raw_pcm", "wav"])
def test_gemini_example_writes_single_valid_wav(monkeypatch, tmp_path, provider_audio):
    litellm = pytest.importorskip("litellm")
    if _litellm_version() < (1, 113, 3):
        pytest.skip("Gemini WAV output is verified on litellm>=1.113.3")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "sk-test")

    response = litellm.ModelResponse(
        model="gemini-3.8-flash-tts",
        choices=[{"message": {"role": "assistant", "audio": {
            "id": "test",
            "data": base64.b64encode(provider_audio).decode(),
            "transcript": "Hello world!",
            "expires_at": 0,
        }}}],
    )
    completion = Mock(return_value=response)
    monkeypatch.setattr(litellm, "completion", completion)
    for name in ("telemetry", "success_callback"):
        monkeypatch.setattr(litellm, name, getattr(litellm, name, None), raising=False)

    example = Path(__file__).resolve().parents[4] / "examples/python/audio/tts_gemini.py"
    with ExitStack() as cleanup:
        for name in ("litellm", "httpx"):
            logger = get_logger(name)
            cleanup.callback(logger.setLevel, logger.level)
        runpy.run_path(str(example))

    assert completion.call_args.kwargs["model"] == "gemini-3.8-flash-tts"
    data = (tmp_path / "hello.wav").read_bytes()
    assert data.count(b"RIFF") == 1
    with wave.open(io.BytesIO(data), "rb") as audio:
        assert audio.getnchannels() == 1
        assert audio.getsampwidth() == 2
        assert audio.getframerate() == 24000
        assert audio.getnframes() == _FRAMES
        assert audio.readframes(_FRAMES) == _SAMPLES
