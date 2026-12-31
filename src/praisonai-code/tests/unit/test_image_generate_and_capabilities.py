"""Unit tests for ImageGenerateHandler openai/ prefix normalization and capabilities --quality."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from praisonai_code.cli.features import capabilities as cap_mod
from praisonai_code.cli.features.image import (
    DEFAULT_IMAGE_GEN_MODEL,
    ImageGenerateHandler,
    _resolve_image_gen_model,
)


def test_resolve_image_gen_model_prefixes_bare_gpt_image():
    assert _resolve_image_gen_model("gpt-image-2.5-flare") == "openai/gpt-image-2.5-flare"
    assert _resolve_image_gen_model("gpt-image-2.6-flare") == "openai/gpt-image-2.6-flare"
    assert _resolve_image_gen_model("openai/gpt-image-2.5-flare") == "openai/gpt-image-2.5-flare"
    assert _resolve_image_gen_model("dall-e-3") == "dall-e-3"


def test_image_generate_handler_passes_openai_prefixed_model(monkeypatch):
    seen = {}

    class _FakeImageAgent:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def chat(self, prompt):
            return {"data": [{"b64_json": "AAAA"}], "prompt": prompt}

    import praisonaiagents

    monkeypatch.setattr(praisonaiagents, "ImageAgent", _FakeImageAgent)
    handler = ImageGenerateHandler()

    # Default model
    res = handler.generate_image("a sunset")
    assert "error" not in res
    assert seen["llm"] == f"openai/{DEFAULT_IMAGE_GEN_MODEL}"

    # Explicit prefixed model is also accepted
    seen.clear()
    res2 = handler.generate_image("a sunset", llm="openai/gpt-image-2.5-flare")
    assert "error" not in res2
    assert seen["llm"] == "openai/gpt-image-2.5-flare"

    # Invalid model still fails cleanly
    res3 = handler.generate_image("a sunset", llm="unknown-model")
    assert "error" in res3


@pytest.mark.parametrize("quality", ["auto", "low", "medium", "high", "standard", "hd"])
def test_capabilities_images_generate_accepts_quality_choices(monkeypatch, tmp_path, quality):
    captured = {}

    def fake_image_generate(**kwargs):
        captured.update(kwargs)
        return [SimpleNamespace(save=MagicMock())]

    monkeypatch.setattr(cap_mod, "_cap", lambda mod, name: fake_image_generate)
    out = tmp_path / "img.png"
    rc = cap_mod.CapabilitiesHandler._handle_images_generate(
        None,
        ["a red cube", "--quality", quality, "--output", str(out)],
    )
    assert rc == 0
    assert captured["model"] == "gpt-image-2.5-flare"
    assert captured["quality"] == quality


def test_capabilities_images_generate_omits_quality_when_unspecified(monkeypatch, tmp_path):
    captured = {}

    def fake_image_generate(**kwargs):
        captured.update(kwargs)
        return [SimpleNamespace(save=MagicMock())]

    monkeypatch.setattr(cap_mod, "_cap", lambda mod, name: fake_image_generate)
    out = tmp_path / "img.png"
    rc = cap_mod.CapabilitiesHandler._handle_images_generate(
        None,
        ["a blue sphere", "--output", str(out)],
    )
    assert rc == 0
    assert captured["model"] == "gpt-image-2.5-flare"
    assert "quality" not in captured


@pytest.mark.parametrize("model, accepted", [
    (None, True), ("openai/gpt-image-2.6-flare", True), ("gpt-image-3", True),
    ("dall-e-3", False), ("openai/gpt-image-1", False), ("gpt-6-luna", False),
])
def test_image_command_refuses_ended_models_and_takes_new_ones(monkeypatch, model, accepted):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    assert _image_command_asks(monkeypatch, model) is accepted


def test_image_command_leaves_an_ended_name_to_a_server_of_its_own(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    assert _image_command_asks(monkeypatch, "dall-e-3") is True


def _image_command_asks(monkeypatch, model):
    """Whether the command builds an image agent for ``model``."""
    import praisonaiagents
    from praisonai_code.cli.features.image import ImageGenerateHandler

    asked = []

    class FakeImageAgent:
        def __init__(self, **kwargs):
            asked.append(kwargs)

        def chat(self, *args, **kwargs):
            return {"data": []}

        generate_image = generate = start = chat

    monkeypatch.setattr(praisonaiagents, "ImageAgent", FakeImageAgent, raising=False)
    result = ImageGenerateHandler().generate_image("a cat", llm=model)
    assert ("Invalid model" in str(result)) is not bool(asked)
    return bool(asked)


def test_short_model_list_offers_no_retiring_openai_model(monkeypatch):
    import inspect

    from praisonai_code.cli.commands import models

    assert "gpt-4o" not in inspect.getsource(models)
