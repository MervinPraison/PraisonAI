"""Set-up shared by the four media agents: config, LiteLLM loader, request parameters."""
import builtins

import pytest

from praisonaiagents.agent.audio_agent import AudioAgent, AudioConfig
from praisonaiagents.agent.embedding_agent import EmbeddingAgent, EmbeddingConfig
from praisonaiagents.agent.ocr_agent import OCRAgent, OCRConfig
from praisonaiagents.agent.vision_agent import VisionAgent, VisionConfig

AGENTS = [
    (AudioAgent, AudioConfig, "audio", {"voice": "echo"}, "audio processing"),
    (OCRAgent, OCRConfig, "ocr", {"image_limit": 2}, "OCR"),
    (VisionAgent, VisionConfig, "vision", {"detail": "low"}, "vision processing"),
    (EmbeddingAgent, EmbeddingConfig, "embedding", {"dimensions": 8}, "embedding generation"),
]


@pytest.mark.parametrize("cls, config, option, values, phrase", AGENTS)
def test_config_values(cls, config, option, values, phrase):
    resolve = getattr(cls(model="m"), f"_resolve_{option}_config")
    for value in (None, True, False, "text", 3):
        assert resolve(value) == config()
    given = config(**values)
    assert resolve(given) is given
    assert resolve(values) == given
    with pytest.raises(TypeError):
        resolve({"no_such_option": 1})


@pytest.mark.parametrize("cls, config, option, values, phrase", AGENTS)
def test_missing_litellm(cls, config, option, values, phrase, monkeypatch):
    real = builtins.__import__

    def no_litellm(name, *args, **kwargs):
        if name == "litellm":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    agent = cls(model="m")
    monkeypatch.setattr(builtins, "__import__", no_litellm)
    with pytest.raises(ImportError) as error:
        agent.litellm
    assert str(error.value) == (
        f"litellm is required for {phrase}. Please install with: pip install litellm")


def test_embedding_request_parameters():
    agent = EmbeddingAgent(model="m", api_key="k", base_url="http://local/v1",
                           embedding={"dimensions": 8, "encoding_format": "base64"})
    assert list(agent._get_model_params("other").items()) == [
        ("model", "other"), ("api_key", "k"), ("api_base", "http://local/v1"),
        ("dimensions", 8), ("encoding_format", "base64")]
    bare = EmbeddingAgent(model="m")
    assert bare._get_model_params() == {"model": "m"}
    assert bare._console is None and bare.console is bare.console
