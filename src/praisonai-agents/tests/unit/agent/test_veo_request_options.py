"""Veo's own options must reach Vertex AI instead of being dropped by LiteLLM."""
import asyncio
import base64
import io

import pytest

from praisonaiagents import VideoAgent
from praisonaiagents.agent.video_agent import veo_request_options

VEO = "vertex_ai/veo-3.1-generate-001"
PNG = b"\x89PNG\r\n\x1a\nrest"
JPEG = b"\xff\xd8\xffrest"


def encoded(data, kind):
    return {"bytesBase64Encoded": base64.b64encode(data).decode(), "mimeType": kind}


@pytest.fixture
def sent(monkeypatch):
    """The JSON bodies that LiteLLM would post to Google, sync and async."""
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("litellm")
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
    from litellm.llms.vertex_ai.videos.transformation import VertexAIVideoConfig

    bodies = []

    def answer(url, **kwargs):
        bodies.append(kwargs["json"])
        name = "projects/p/locations/l/publishers/google/models/m/operations/1"
        return httpx.Response(200, json={"name": name}, request=httpx.Request("POST", url))

    async def async_answer(url, **kwargs):
        return answer(url, **kwargs)

    monkeypatch.setenv("VERTEXAI_PROJECT", "p")
    monkeypatch.setenv("VERTEXAI_LOCATION", "us-central1")
    monkeypatch.setattr(
        VertexAIVideoConfig, "validate_environment", lambda self, headers, *a, **k: dict(headers)
    )
    monkeypatch.setattr(HTTPHandler, "post", lambda self, url, **k: answer(url, **k))
    monkeypatch.setattr(AsyncHTTPHandler, "post", lambda self, url, **k: async_answer(url, **k))
    return bodies


def generate(use_async, **options):
    agent = VideoAgent(llm=VEO, verbose=False)
    if use_async:
        return asyncio.run(agent.agenerate("sunrise", **options))
    return agent.generate("sunrise", **options)


@pytest.mark.parametrize("use_async", [False, True])
def test_named_options_reach_google(sent, use_async):
    generate(use_async, aspect_ratio="9:16", generate_audio=False, negative_prompt="rain", seed=7)
    assert sent[0]["instances"] == [{"prompt": "sunrise"}]
    assert sent[0]["parameters"] == {
        "aspectRatio": "9:16", "generateAudio": False, "negativePrompt": "rain",
        "seed": 7, "durationSeconds": 8,
    }


@pytest.mark.parametrize("use_async", [False, True])
def test_frames_and_reference_pictures_reach_google(sent, tmp_path, use_async):
    last = tmp_path / "last.jpg"
    last.write_bytes(JPEG)
    generate(use_async, input_reference=io.BytesIO(PNG), last_frame=str(last), reference_images=[PNG])
    assert sent[0]["instances"] == [{
        "prompt": "sunrise",
        "image": encoded(PNG, "image/png"),
        "lastFrame": encoded(JPEG, "image/jpeg"),
        "referenceImages": [{"referenceType": "asset", "image": encoded(PNG, "image/png")}],
    }]
    assert sent[0]["parameters"] == {"durationSeconds": 8}


@pytest.mark.parametrize("as_path", [False, True])
def test_a_first_frame_alone_can_be_a_path_or_an_open_file(sent, tmp_path, as_path):
    first = tmp_path / "first.png"
    first.write_bytes(PNG)
    with open(first, "rb") as opened:
        generate(False, input_reference=str(first) if as_path else opened)
    assert sent[0]["instances"] == [{"prompt": "sunrise", "image": encoded(PNG, "image/png")}]


def test_size_wins_over_aspect_ratio(sent):
    generate(False, size="1280x720", aspect_ratio="9:16")
    assert sent[0]["parameters"]["aspectRatio"] == "16:9"


def test_duration_replaces_the_default_length(sent):
    generate(False, duration=4)
    assert sent[0]["parameters"] == {"durationSeconds": 4}


def test_values_in_extra_body_win_and_the_prompt_stays(sent):
    frame = encoded(PNG, "image/png")
    generate(False, seed=1, input_reference=io.BytesIO(PNG),
             extra_body={"instances": {"lastFrame": frame}, "parameters": {"seed": 2}})
    assert sent[0]["instances"] == [{"prompt": "sunrise", "image": frame, "lastFrame": frame}]
    assert sent[0]["parameters"] == {"seed": 2, "durationSeconds": 8}


def test_google_names_and_storage_addresses_work():
    options = {"model": VEO, "aspectRatio": "9:16", "last_frame": "gs://bucket/last.jpg"}
    before = dict(options)
    assert veo_request_options(options) == {
        "model": VEO,
        "extra_body": {
            "parameters": {"aspectRatio": "9:16"},
            "instances": {"lastFrame": {"gcsUri": "gs://bucket/last.jpg", "mimeType": "image/jpeg"}},
        },
    }
    assert options == before


@pytest.mark.parametrize("model", ["runwayml/gen4_turbo", "azure/sora-2", "openrouter/google/veo-3.1"])
def test_other_providers_get_their_options_unchanged(model):
    options = {"model": model, "aspect_ratio": "9:16", "duration": 6, "seed": 1}
    assert veo_request_options(options) is options


def test_a_missing_picture_is_an_error():
    with pytest.raises(FileNotFoundError):
        veo_request_options({"model": VEO, "last_frame": "no-such-file.png"})
