"""The media agents take a model dict, or an LLMConfig, as Agent does."""

import pytest

from praisonaiagents import (
    AudioAgent, EmbeddingAgent, ImageAgent, OCRAgent, VideoAgent, VisionAgent,
)
from praisonaiagents.config import LLMConfig

URL = "http://localhost:9/v1"
CALLS = {
    ImageAgent: ("image_generation", lambda agent: agent.generate("x")),
    AudioAgent: ("transcription", lambda agent: agent.transcribe(__file__)),
    EmbeddingAgent: ("embedding", lambda agent: agent.embed("x")),
    OCRAgent: ("ocr", lambda agent: agent.extract("http://localhost/a.pdf")),
    VisionAgent: ("completion", lambda agent: agent.describe("http://localhost/a.png")),
}
CHOICES = {
    "api_base": {"model": "openai/some-model", "api_base": URL, "api_key": "own-key"},
    "base_url": {"model": "openai/some-model", "base_url": URL, "api_key": "own-key"},
    "LLMConfig": LLMConfig(model="openai/some-model", base_url=URL, api_key="own-key"),
}


class _Stop(Exception):
    pass


def _request(monkeypatch, agent_class, **kwargs):
    litellm = pytest.importorskip("litellm")
    sent = {}

    def record(**params):
        sent.update(params)
        raise _Stop

    name, call = CALLS[agent_class]
    monkeypatch.setattr(litellm, name, record, raising=False)
    with pytest.raises(_Stop):
        call(agent_class(verbose=False, **kwargs))
    return sent.get("model"), sent.get("api_base"), sent.get("api_key")


@pytest.mark.parametrize("choice", CHOICES.values(), ids=CHOICES)
@pytest.mark.parametrize("name", ["llm", "model"])
@pytest.mark.parametrize("agent_class", CALLS)
def test_request_goes_to_the_server_of_the_model(monkeypatch, agent_class, name, choice):
    assert _request(monkeypatch, agent_class, **{name: choice}) == ("openai/some-model", URL, "own-key")


@pytest.mark.parametrize("agent_class", CALLS)
def test_own_arguments_win(monkeypatch, agent_class):
    sent = _request(monkeypatch, agent_class, llm=CHOICES["api_base"],
                    base_url="http://localhost:8/v1", api_key="other-key")
    assert sent == ("openai/some-model", "http://localhost:8/v1", "other-key")


def test_video_agent_and_a_dict_without_a_model(monkeypatch):
    params = VideoAgent(llm=CHOICES["api_base"], verbose=False)._get_model_params()
    assert (params["model"], params["api_base"], params["api_key"]) == ("openai/some-model", URL, "own-key")

    default = _request(monkeypatch, ImageAgent)[0]
    assert _request(monkeypatch, ImageAgent, llm={"api_base": URL}) == (default, URL, None)
