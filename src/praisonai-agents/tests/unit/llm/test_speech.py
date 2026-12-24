"""Text-to-speech through chat models with audio output (praisonaiagents.llm.speech)."""
import asyncio
import base64
import logging
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonaiagents import AudioAgent
from praisonaiagents.llm import speech as speech_module


@pytest.fixture(autouse=True)
def _openai_endpoint(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("USE_LITELLM_PROXY", raising=False)
    monkeypatch.setitem(sys.modules, "litellm", None)
    speech_module._warn_retiring.cache_clear()


def _reply(transcript="Hello world", data=b"AUDIO", finish_reason="stop", content=None):
    audio = data and SimpleNamespace(data=base64.b64encode(data).decode(), transcript=transcript)
    message = SimpleNamespace(audio=audio, content=content, refusal=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])


def _agent(reply=None, **kwargs):
    agent = AudioAgent(verbose=False, **kwargs)
    agent._litellm = MagicMock()
    agent._litellm.completion.return_value = reply or _reply()
    agent._litellm.acompletion = AsyncMock(return_value=reply or _reply())
    agent._litellm.aspeech = AsyncMock()
    return agent


@pytest.mark.parametrize("use_async", [False, True])
def test_default_model_reads_the_text_through_chat(tmp_path, use_async):
    agent = _agent()
    output = tmp_path / "hello.mp3"
    if use_async:
        response = asyncio.run(agent.aspeech("Hello world", output=str(output)))
        request = agent._litellm.acompletion.call_args.kwargs
    else:
        response = agent.speech("Hello world", output=str(output))
        request = agent._litellm.completion.call_args.kwargs

    assert response.content == output.read_bytes() == b"AUDIO"
    assert request["model"] == "openai/gpt-audio-1.5"
    assert request["modalities"] == ["text", "audio"]
    assert request["audio"] == {"voice": "alloy", "format": "mp3"}
    assert request["extra_body"] == {"store": False}
    assert request["messages"][-1] == {"role": "user", "content": "<read>Hello world</read>"}
    # These belong to /audio/speech. A chat completion refuses them.
    assert not {"input", "voice", "speed", "response_format"} & set(request)
    agent._litellm.speech.assert_not_called()
    agent._litellm.aspeech.assert_not_called()


@pytest.mark.parametrize("asked, sent", [("ogg", "opus"), ("pcm", "pcm16"), ("wav", "wav")])
def test_formats_use_the_chat_names(asked, sent):
    agent = _agent()
    agent.speech("Hello world", response_format=asked)
    assert agent._litellm.completion.call_args.kwargs["audio"]["format"] == sent


def test_speed_and_instructions_reach_the_model():
    agent = _agent()
    agent.speech("Hello world", voice="nova", speed=1.5, instructions="Sound cheerful.")
    request = agent._litellm.completion.call_args.kwargs
    prompt = request["messages"][0]["content"]
    assert "1.5 times" in prompt and "Sound cheerful." in prompt
    assert request["audio"]["voice"] == "nova"
    assert "instructions" not in request


def test_caller_extra_body_and_store_are_kept():
    agent = _agent()
    agent.speech("Hello world", store=True)
    assert agent._litellm.completion.call_args.kwargs["extra_body"] == {"store": True}
    agent.speech("Hello world", extra_body={"seed": 1})
    assert agent._litellm.completion.call_args.kwargs["extra_body"] == {"store": False, "seed": 1}


@pytest.mark.parametrize("model", ["openai/tts-1", "elevenlabs/eleven_multilingual_v2", "azure/tts-1"])
def test_speech_endpoint_models_are_unchanged(model):
    agent = _agent(llm=model)
    agent.speech("Hello world", speed=1.2)
    assert agent._litellm.speech.call_args.kwargs == {
        "model": model, "input": "Hello world", "voice": "alloy", "speed": 1.2,
    }
    agent._litellm.completion.assert_not_called()


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("how", ["agent", "api_base", "base_url", "environment", "litellm", "proxy"])
def test_other_servers_keep_the_speech_endpoint(monkeypatch, how, use_async):
    url = "http://localhost:8880/v1"
    if how == "environment":
        monkeypatch.setenv("OPENAI_BASE_URL", url)
    elif how == "litellm":
        monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(api_base=url))
    elif how == "proxy":
        monkeypatch.setenv("USE_LITELLM_PROXY", "True")
    agent = _agent(base_url=url if how == "agent" else None)
    kwargs = {how: url} if how in ("api_base", "base_url") else {}
    if use_async:
        asyncio.run(agent.aspeech("Hello world", **kwargs))
        sent = agent._litellm.aspeech.call_args.kwargs
    else:
        agent.speech("Hello world", **kwargs)
        sent = agent._litellm.speech.call_args.kwargs
    assert sent["model"] == "openai/tts-1"
    assert sent.get("api_base") == (url if how in ("agent", "api_base", "base_url") else None)


def test_another_litellm_provider_keeps_its_speech_endpoint(caplog):
    agent = _agent()
    agent.speech("Hello world", custom_llm_provider="azure")
    asyncio.run(agent.aspeech("Hello world", custom_llm_provider="azure"))
    assert agent._litellm.speech.call_args.kwargs["model"] == "tts-1"
    assert agent._litellm.aspeech.call_args.kwargs["model"] == "tts-1"
    assert "turns off" not in caplog.text
    agent.speech("Hello world", custom_llm_provider="openai")
    assert agent._litellm.completion.call_args.kwargs["model"] == "openai/gpt-audio-1.5"


def test_bare_chat_model_gets_its_provider():
    agent = _agent()
    agent.speech("Hello world", model="gpt-audio-1.5")
    assert agent._litellm.completion.call_args.kwargs["model"] == "openai/gpt-audio-1.5"


def test_async_uses_the_configured_format():
    agent = _agent(audio={"response_format": "wav"})
    asyncio.run(agent.aspeech("Hello world"))
    assert agent._litellm.acompletion.call_args.kwargs["audio"]["format"] == "wav"


def test_openai_regional_host_counts_as_openai():
    assert speech_module.default_speech_model("https://eu.api.openai.com/v1") == "openai/gpt-audio-1.5"
    assert speech_module.default_speech_model("https://openai.com.example.org/v1") == "openai/tts-1"


def test_subclass_default_model_wins():
    class Custom(AudioAgent):
        DEFAULT_TTS_MODEL = "elevenlabs/eleven_multilingual_v2"

    agent = Custom(verbose=False, base_url="http://localhost:8880/v1")
    agent._litellm = MagicMock()
    agent.speech("Hello world")
    assert agent._litellm.speech.call_args.kwargs["model"] == Custom.DEFAULT_TTS_MODEL


def test_retiring_model_warns_once(caplog):
    agent = _agent(llm="openai/tts-1")
    with caplog.at_level(logging.WARNING, logger=speech_module.logger.name):
        agent.speech("One")
        agent.speech("Two")
    assert [r.getMessage() for r in caplog.records] == [
        "OpenAI turns off openai/tts-1 on January 6, 2027. Use openai/gpt-audio-1.5 instead."
    ]


def test_realtime_model_is_refused_with_a_hint():
    with pytest.raises(ValueError, match="RealtimeAgent"):
        _agent().speech("Hello", model="openai/gpt-realtime-2.1-mini")


@pytest.mark.parametrize(
    "text, transcript, warns",
    [
        ("What time is it?", "What time is it", False),
        ("What time is it?", "It is a quarter past nine.", True),
        ("One two three four five six seven eight.", "One two three four five.", True),
        ("今日はいい天気ですね。散歩に行きましょう。", "今日は、いい天気ですね。散歩に行きましょう", False),
        ("இன்று வானிலை நன்றாக உள்ளது", "The weather is nice today", True),
        ("no " * 5000, "no " * 5000, False),
    ],
)
def test_warns_when_the_audio_is_not_the_text(caplog, text, transcript, warns):
    with caplog.at_level(logging.WARNING, logger=speech_module.logger.name):
        assert speech_module.chat_audio_bytes(_reply(transcript), text) == b"AUDIO"
    assert ("may differ from the text" in caplog.text) is warns
    assert "quarter" not in caplog.text  # never log what was said


@pytest.mark.parametrize(
    "reply",
    [
        _reply(data=None, content="Your code is hunter2"),
        _reply("Your code is hunter2", finish_reason="length"),
        _reply("Your code is hunter2", finish_reason="content_filter"),
    ],
)
def test_missing_or_cut_audio_is_an_error_without_the_text(reply):
    with pytest.raises(RuntimeError) as error:
        speech_module.chat_audio_bytes(reply, "Your code is hunter2")
    assert "hunter2" not in str(error.value)


@pytest.mark.parametrize("text", ["", "  \n"])
def test_empty_text_is_an_error(text):
    with pytest.raises(ValueError, match="no text"):
        _agent().speech(text)
