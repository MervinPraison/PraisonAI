"""The media agents take the same ``llm`` dict as ``Agent``."""
import asyncio
import logging
from types import SimpleNamespace

import pytest

from praisonaiagents import (
    AudioAgent, EmbeddingAgent, ImageAgent, OCRAgent, VideoAgent, VisionAgent,
)
from praisonaiagents.config import LLMConfig

URL = "http://127.0.0.1:9/v1"
KEY = "key-from-dict"
SETTINGS = {"model": "openai/my-model", "api_base": URL, "api_key": KEY}


class FakeLiteLLM:
    """Records the parameters of every request, sync and async."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        message = SimpleNamespace(message=SimpleNamespace(content="text"))
        answer = SimpleNamespace(
            text="text", pages=[], choices=[message], data=[{"embedding": [1.0]}]
        )

        def call(**params):
            self.calls.append(params)
            return answer

        async def acall(**params):
            return call(**params)

        is_async = name in {
            "aspeech", "atranscription", "aembedding", "aocr", "acompletion", "avideo_generation",
        }
        return acall if is_async else call

    def __getitem__(self, name):  # the video agent keeps its functions in a dict
        return getattr(self, name)

    def get_supported_openai_params(self, *args, **kwargs):
        return ["max_tokens"]


REQUESTS = [
    pytest.param(AudioAgent, lambda a: a.speech("hi"), id="speech"),
    pytest.param(AudioAgent, lambda a: a.aspeech("hi"), id="aspeech"),
    pytest.param(AudioAgent, lambda a: a.transcribe(b"sound"), id="transcribe"),
    pytest.param(AudioAgent, lambda a: a.atranscribe(b"sound"), id="atranscribe"),
    pytest.param(OCRAgent, lambda a: a.extract("https://example.com/a.pdf"), id="ocr"),
    pytest.param(OCRAgent, lambda a: a.aextract("https://example.com/a.pdf"), id="aocr"),
    pytest.param(EmbeddingAgent, lambda a: a.embed("hi"), id="embed"),
    pytest.param(EmbeddingAgent, lambda a: a.aembed("hi"), id="aembed"),
    pytest.param(VisionAgent, lambda a: a.analyze("https://example.com/a.png"), id="vision"),
    pytest.param(VisionAgent, lambda a: a.aanalyze("https://example.com/a.png"), id="avision"),
    pytest.param(VideoAgent, lambda a: a.generate("a cat"), id="video"),
    pytest.param(VideoAgent, lambda a: a.agenerate("a cat"), id="avideo"),
]
CLASSES = [AudioAgent, OCRAgent, EmbeddingAgent, VisionAgent, VideoAgent]


def _request(agent, use):
    fake = FakeLiteLLM()
    agent._litellm = agent._litellm_video = fake
    result = use(agent)
    if asyncio.iscoroutine(result):
        asyncio.run(result)
    assert len(fake.calls) == 1
    return fake.calls[0]


@pytest.mark.parametrize("argument", ["llm", "model"])
@pytest.mark.parametrize("cls, use", REQUESTS)
def test_request_gets_model_address_and_key_of_the_dict(cls, use, argument):
    sent = _request(cls(verbose=False, **{argument: dict(SETTINGS)}), use)

    assert sent["model"] == "openai/my-model"
    assert sent["api_base"] == URL
    assert sent["api_key"] == KEY


@pytest.mark.parametrize("cls", CLASSES)
def test_arguments_beside_the_dict_win(cls):
    settings = dict(SETTINGS)
    agent = cls(llm=settings, base_url="http://127.0.0.1:8/v1", api_key="own", verbose=False)

    assert (agent.llm, agent.base_url, agent.api_key) == (
        "openai/my-model", "http://127.0.0.1:8/v1", "own",
    )
    assert settings == SETTINGS, "the caller's dict must not change"


@pytest.mark.parametrize("cls", CLASSES)
def test_dict_without_model_uses_the_class_default(cls):
    agent = cls(llm={"base_url": URL, "api_key": KEY}, verbose=False)

    assert agent.llm == cls(verbose=False).llm
    assert (agent.base_url, agent.api_key) == (URL, KEY)


@pytest.mark.parametrize("cls", CLASSES)
def test_llm_config_keeps_its_address_and_key(cls):
    agent = cls(llm=LLMConfig(model="openai/my-model", base_url=URL, api_key=KEY), verbose=False)

    assert (agent.llm, agent.base_url, agent.api_key) == ("openai/my-model", URL, KEY)


def test_video_agent_takes_the_api_version_of_the_dict():
    agent = VideoAgent(llm={**SETTINGS, "api_version": "2025-04-01"}, verbose=False)

    assert agent.api_version == "2025-04-01"


@pytest.mark.parametrize("cls", CLASSES)
def test_an_api_version_that_an_agent_does_not_use_is_named(cls, caplog):
    cls(llm={**SETTINGS, "api_version": "2025-04-01"}, verbose=False)

    warned = "ignores these llm settings: api_version" in caplog.text
    assert warned == (cls.__name__ not in ("VideoAgent", "ImageAgent"))


def test_image_agent_sends_the_address_and_key_of_the_dict():
    calls = []

    def generate(**params):
        calls.append(params)
        return {"data": [{"url": "https://example.com/a.png"}]}

    agent = ImageAgent(llm=dict(SETTINGS), verbose=False)
    agent._litellm = generate
    agent.generate_image("a cat")

    assert calls[0]["model"] == "openai/my-model"
    assert (calls[0]["api_base"], calls[0]["api_key"]) == (URL, KEY)


def test_image_agent_arguments_beside_the_dict_win():
    agent = ImageAgent(
        llm=dict(SETTINGS), api_base="http://127.0.0.1:8/v1", api_key="own", verbose=False
    )

    assert agent.image_config.api_base == "http://127.0.0.1:8/v1"
    assert agent.image_config.api_key == "own"


def test_a_setting_without_effect_is_named_but_its_value_is_not(caplog):
    with caplog.at_level(logging.WARNING):
        OCRAgent(llm={**SETTINGS, "temperature": "do-not-log-me"}, verbose=False)

    assert "OCRAgent ignores these llm settings: temperature" in caplog.text
    assert "do-not-log-me" not in caplog.text
    assert KEY not in caplog.text


@pytest.mark.parametrize("cls", CLASSES)
def test_both_names_are_still_refused(cls):
    with pytest.raises(TypeError, match="both llm= and model="):
        cls(llm=dict(SETTINGS), model="openai/other")


@pytest.mark.parametrize("how", ["edit", "variation"])
def test_image_edits_send_the_api_version_of_the_dict(how, tmp_path, monkeypatch):
    calls = []

    def edit(**params):
        calls.append(params)
        return {"data": [{"url": "https://example.com/a.png"}]}

    picture = tmp_path / "a.png"
    picture.write_bytes(b"\x89PNG")
    agent = ImageAgent(llm={**SETTINGS, "api_version": "2025-04-01"}, verbose=False)
    litellm = pytest.importorskip("litellm")
    monkeypatch.setattr(litellm, "image_edit", edit)
    if how == "edit":
        agent.edit(str(picture), "make it blue")
    else:
        agent.variation(str(picture))

    assert calls[0]["api_version"] == "2025-04-01"
