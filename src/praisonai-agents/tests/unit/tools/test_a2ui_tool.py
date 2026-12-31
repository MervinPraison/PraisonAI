"""Cover the A2UI compatibility path without installing optional packages."""

import sys
from importlib.machinery import ModuleSpec
from types import ModuleType


def test_send_a2ui_messages_without_a2a_parent(monkeypatch):
    from praisonaiagents.tools.a2ui_tools import send_a2ui_messages

    sdk = ModuleType("a2ui")
    sdk.__spec__ = ModuleSpec("a2ui", loader=None, is_package=True)
    sdk.__path__ = []
    monkeypatch.setitem(sys.modules, "a2ui", sdk)
    monkeypatch.delitem(sys.modules, "a2ui.a2a", raising=False)
    monkeypatch.delitem(sys.modules, "a2ui.a2a.parts", raising=False)

    messages = [{"createSurface": {"surfaceId": "main", "catalogId": "basic"}}]
    assert send_a2ui_messages(messages=messages) == {
        "mime_type": "application/a2ui+json",
        "messages": messages,
        "a2ui_part": {"messages": messages},
    }


def test_the_type_does_not_depend_on_the_sdk_release(monkeypatch):
    """SDK 0.2.1 labels a part with the v0.8 type, 0.2.4 with the current one."""
    from types import SimpleNamespace

    from praisonaiagents.tools.a2ui_tools import send_a2ui_messages
    from praisonaiagents.ui.a2ui import adapter

    for label in ("application/json+a2ui", "application/a2ui+json"):
        parts = SimpleNamespace(
            create_a2ui_part=lambda data, label=label: SimpleNamespace(data=data, metadata={"mimeType": label})
        )
        monkeypatch.setattr(adapter, "_a2a_parts", lambda parts=parts: parts)
        surface = {"createSurface": {"surfaceId": "main"}}
        for data in (surface, [surface], {"messages": [surface]}):
            part = adapter.create_a2ui_part(data)
            assert part.metadata["mimeType"] == "application/a2ui+json"
            assert part.data == {"messages": [surface]}  # a part of A2A 0.3 holds an object
        current = send_a2ui_messages([{"createSurface": {"surfaceId": "main"}}])
        v0_8 = send_a2ui_messages([{"beginRendering": {"surfaceId": "main", "root": "r"}}])
        assert current["mime_type"] == "application/a2ui+json"
        assert v0_8["mime_type"] == "application/json+a2ui"


def test_send_a2ui_messages_accepts_message_key_kwargs(monkeypatch):
    """Models guided by A2UI prompts often pass createSurface/updateComponents as kwargs."""
    from praisonaiagents.tools.a2ui_tools import send_a2ui_messages

    sdk = ModuleType("a2ui")
    sdk.__spec__ = ModuleSpec("a2ui", loader=None, is_package=True)
    sdk.__path__ = []
    monkeypatch.setitem(sys.modules, "a2ui", sdk)
    monkeypatch.delitem(sys.modules, "a2ui.a2a", raising=False)
    monkeypatch.delitem(sys.modules, "a2ui.a2a.parts", raising=False)

    uc = {
        "surfaceId": "main",
        "components": [{"id": "root", "component": "Text", "text": "Hello"}],
    }
    result = send_a2ui_messages(updateComponents=uc)
    assert result["messages"] == [{"updateComponents": uc}]
    assert result["mime_type"] == "application/a2ui+json"
