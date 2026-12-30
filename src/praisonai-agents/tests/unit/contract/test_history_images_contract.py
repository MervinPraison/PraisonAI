"""An image of an earlier turn is sent again with the next question."""

import json

import pytest

from praisonaiagents.agent import attachments
from praisonaiagents.agent.attachments import ImageTurn, forget_old_images, remember_images, with_history_images
from praisonaiagents.config import MemoryConfig
from praisonaiagents.session.store import DefaultSessionStore
from tests.unit.contract.test_failure_contract import (  # noqa: F401  (fixture)
    MODES, REQUESTS, ROUTES, _agent, _always, _status, _turn, server, stub,
)

ONE, TWO, THREE = (f"data:image/png;base64,{name}" for name in ("T05F", "VFdP", "VEhSRUU="))


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PRAISONAI_HISTORY_IMAGES", raising=False)


def _ask(agent, mode, question, image=None):
    """Run one turn and return the images of its last request, oldest first."""
    if image:
        def send(name):
            method = getattr(type(agent), name)
            return lambda prompt, **kwargs: method(agent, prompt, attachments=[image], **kwargs)
        agent.__dict__.update({name: send(name) for name in ("chat", "achat", "iter_stream")})
    try:
        turn = _turn(agent, mode, _always(None), question)
    finally:
        for name in ("chat", "achat", "iter_stream"):
            agent.__dict__.pop(name, None)
    assert (turn.text, turn.error) == ("hello", None)
    return _images(REQUESTS[-1][1])


def _images(request):
    found = []
    for message in request.get("messages") or request["input"]:
        content = message.get("content")
        for part in content if isinstance(content, list) else []:
            if part.get("type") in ("image_url", "input_image"):
                url = part["image_url"]
                found.append(url["url"] if isinstance(url, dict) else url)
    return found


@pytest.fixture
def agent(server, monkeypatch):
    def make(route, **kwargs):
        if route == "litellm_chat":
            pytest.importorskip("litellm")
        return _agent(route, server, monkeypatch, fallbacks=False, **kwargs)
    return make


@pytest.mark.parametrize("context", [False, True], ids=["plain", "context"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ROUTES)
def test_the_next_question_sees_the_image(agent, mode, route, context):
    agent = agent(route, context=context)
    assert _ask(agent, mode, "what is this", ONE) == [ONE]
    assert _ask(agent, mode, "and the left corner?") == [ONE]
    assert _ask(agent, mode, "compare it with this", TWO) == [ONE, TWO]
    assert "base64" not in json.dumps(agent.chat_history)


def test_a_file_is_sent_as_it_was(agent, tmp_path):
    picture = tmp_path / "a.png"
    picture.write_bytes(b"ONE")
    agent = agent("native_chat")
    first = _ask(agent, "chat", "what is this", str(picture))
    picture.unlink()
    assert _ask(agent, "chat", "and now?") == first == [ONE]


def test_a_stored_session_holds_the_text_only(agent, tmp_path):
    folder = tmp_path / "sessions"
    agent = agent("native_chat", memory=MemoryConfig(session_id="pictures", history=True))
    agent._session_store = DefaultSessionStore(session_dir=str(folder))
    _ask(agent, "chat", "what is this", ONE)
    assert _ask(agent, "chat", "and now?") == [ONE]
    stored = "".join(path.read_text(errors="ignore") for path in folder.rglob("*") if path.is_file())
    assert "what is this" in stored
    assert "T05F" not in stored


@pytest.mark.parametrize("mode", MODES)
def test_the_oldest_images_are_dropped_first(agent, monkeypatch, mode):
    monkeypatch.setenv("PRAISONAI_HISTORY_IMAGES", "2")
    agent = agent("native_chat")
    for question, image in (("one", ONE), ("two", TWO), ("three", THREE)):
        _ask(agent, mode, question, image)
    assert _ask(agent, mode, "four") == [TWO, THREE]
    assert _ask(agent, mode, "five", ONE) == [TWO, THREE, ONE]
    assert _ask(agent, mode, "six") == [THREE, ONE]
    assert [getattr(m, "images", ()) != () for m in agent.chat_history if m["role"] == "user"] == [
        False, True, True, False, True, False], "an image that is never sent again is freed"


@pytest.mark.parametrize("route", ROUTES)
def test_zero_turns_it_off(agent, monkeypatch, route):
    monkeypatch.setenv("PRAISONAI_HISTORY_IMAGES", "0")
    agent = agent(route)
    assert _ask(agent, "chat", "what is this", ONE) == [ONE]
    assert _ask(agent, "chat", "and now?") == []
    assert all(type(message) is dict for message in agent.chat_history)


@pytest.mark.parametrize("mode", MODES)
def test_a_failed_turn_leaves_no_image(agent, mode):
    agent = agent("native_chat", retry=False)
    _turn(agent, mode, _always(_status(400)), [{"type": "text", "text": "x"},
                                               {"type": "image_url", "image_url": {"url": ONE}}])
    assert agent.chat_history == []
    assert _ask(agent, mode, "hi") == []


@pytest.mark.parametrize("mode", MODES)
def test_a_discarded_turn_does_not_cost_the_last_image(agent, monkeypatch, mode):
    monkeypatch.setenv("PRAISONAI_HISTORY_IMAGES", "1")
    agent = agent("native_chat", retry=False)
    _ask(agent, mode, "what is this", ONE)
    _turn(agent, mode, _always(_status(400)), [{"type": "text", "text": "x"},
                                               {"type": "image_url", "image_url": {"url": TWO}}])
    assert _ask(agent, mode, "after a failed turn") == [ONE]
    with agent.ephemeral():
        _ask(agent, mode, "for now", TWO)
        _ask(agent, mode, "for now as well", THREE)
    assert _ask(agent, mode, "after the block") == [ONE]


def _history(*images, model="seen"):
    prompt = [{"type": "text", "text": "q"}, *({"type": "image_url", "image_url": {"url": i}} for i in images)]
    return [remember_images({"role": "user", "content": "q"}, prompt, model), {"role": "assistant", "content": "a"}]


@pytest.mark.parametrize("vision,expected", [(True, [ONE]), (False, [])])
def test_another_model_gets_the_image_only_if_it_reads_images(monkeypatch, vision, expected):
    monkeypatch.setattr("praisonaiagents.llm.model_capabilities.supports_vision", lambda name: vision)
    history = _history(ONE)
    assert _images({"messages": with_history_images(history, "other")}) == expected
    assert _images({"messages": with_history_images(history, "seen")}) == [ONE]
    assert history[0] == {"role": "user", "content": "q"}, "the history itself does not change"


def test_an_image_without_text_has_no_empty_text_part():
    turn = remember_images({"role": "user", "content": ""}, [{"type": "image_url", "image_url": {"url": ONE}}], "m")
    assert [part["type"] for part in with_history_images([turn], "m")[0]["content"]] == ["image_url"]


def test_copies_are_plain_text_and_old_images_are_freed(monkeypatch):
    history = _history(ONE) + _history(TWO, THREE)
    assert isinstance(history[0], ImageTurn) and type(dict(history[0])) is dict
    assert with_history_images([dict(m) for m in history], "seen") == [dict(m) for m in history]
    monkeypatch.setenv("PRAISONAI_HISTORY_IMAGES", "1")
    forget_old_images(history)
    assert _images({"messages": with_history_images(history, "seen")}) == [THREE]
    assert history[0].images == ()


@pytest.mark.parametrize("value,limit", [("", 10), ("3", 3), ("-1", 0), ("many", 10)])
def test_the_limit_from_the_environment(monkeypatch, value, limit):
    monkeypatch.setenv("PRAISONAI_HISTORY_IMAGES", value)
    assert attachments._history_image_limit() == limit
