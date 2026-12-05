"""text_completion() must not default to the shut-down gpt-3.5-turbo-instruct."""

from types import SimpleNamespace

import litellm

from praisonai.capabilities import completions
from praisonai.endpoints.providers.openai_compat import OpenAICompatProvider

RETIRED = "gpt-3.5-turbo-instruct"


def _fake_response(model):
    choice = SimpleNamespace(text="ok", finish_reason="stop")
    return SimpleNamespace(id="cmpl-1", choices=[choice], usage=None, model=model)


def test_text_completion_default_model(monkeypatch):
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return _fake_response(kwargs["model"])

    monkeypatch.setattr(litellm, "text_completion", fake)
    completions.text_completion("Say hi")
    assert seen["model"] == "gpt-5.6-terra"
    assert seen["temperature"] == 1.0


async def test_atext_completion_default_model(monkeypatch):
    seen = {}

    async def fake(**kwargs):
        seen.update(kwargs)
        return _fake_response(kwargs["model"])

    monkeypatch.setattr(litellm, "atext_completion", fake)
    await completions.atext_completion("Say hi")
    assert seen["model"] == "gpt-5.6-terra"


def test_openai_compat_completions_default_model(monkeypatch):
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return _fake_response(kwargs["model"])

    monkeypatch.setattr(litellm, "text_completion", fake)
    provider = OpenAICompatProvider()
    result = provider._handle_completions({"prompt": "Say hi"})
    assert result.ok, result.error
    assert seen["model"] == "gpt-5.6-terra"
    assert result.data["model"] == "gpt-5.6-terra"


def test_openai_compat_completions_schema_default():
    provider = OpenAICompatProvider()
    defaults = [
        ep.input_schema["properties"]["model"].get("default")
        for ep in provider.list_endpoints()
        if ep.input_schema and "model" in ep.input_schema.get("properties", {})
    ]
    assert RETIRED not in defaults
