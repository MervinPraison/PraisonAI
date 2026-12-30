"""A picture that a tool returns reaches the model as a picture, on every route and in every mode."""

import base64

import pytest

from praisonaiagents import MemoryConfig
from praisonaiagents.session import get_default_session_store
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, STATE, _agent, _cells, _tool_outputs, _turn, stub,
)

PNG = base64.b64encode(b"\x89PNG" + b"A" * 300).decode()


def screenshot(query: str) -> list:
    """Take a screenshot."""
    return [{"type": "text", "text": "screen"}, {"type": "image", "data": PNG, "mimeType": "image/png"}]


def _items(request):
    return request.get("messages") or request["input"]


def _kind(item):
    if item.get("role") == "tool" or item.get("type") == "function_call_output":
        return "result"
    if isinstance(item.get("content"), list):
        return "picture"
    return "other"


def _picture(item):
    part = next(p for p in item["content"] if p["type"] in ("image_url", "input_image"))
    url = part["image_url"]
    return part["type"], url["url"] if isinstance(url, dict) else url


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("mode,route", _cells())
def test_tool_picture_is_sent_as_a_picture_after_all_results(stub, mode, route, batch):
    STATE["tool_batch"] = batch
    assert _turn(_agent(route, stub, tools=[screenshot]), mode) == "hello"
    path, request = REQUESTS[-1]
    assert [_kind(i) for i in _items(request)][-2 * batch:] == ["result"] * batch + ["picture"] * batch
    assert _tool_outputs()[-batch:] == ["screen"] * batch
    kind = "input_image" if path == "/responses" else "image_url"
    assert _picture(_items(request)[-1]) == (kind, f"data:image/png;base64,{PNG}")


@pytest.mark.parametrize("mode,route", _cells())
def test_tool_picture_is_stored_as_its_text(stub, mode, route):
    agent = _agent(route, stub, tools=[screenshot], memory=MemoryConfig(session_id="s1", history=True))
    assert _turn(agent, mode) == "hello"
    stored = get_default_session_store().get_chat_history("s1")
    assert [m["content"] for m in stored if m["role"] == "tool"] == ["screen"]
    assert PNG not in str(stored)


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_continued_conversation_sends_the_picture(stub, mode):
    """With server_side_conversation only the new items are sent: the picture is one of them."""
    agent = _agent("litellm_responses", stub, tools=[screenshot])
    agent.llm_instance.server_side_conversation = True
    assert _turn(agent, mode) == "hello"
    last = REQUESTS[-1][1]
    assert last["previous_response_id"] == "resp_1"
    assert [_kind(i) for i in last["input"]] == ["result", "picture"]
