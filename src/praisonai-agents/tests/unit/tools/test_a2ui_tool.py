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
    assert send_a2ui_messages(messages) == {
        "mime_type": "application/json+a2ui",
        "messages": messages,
        "a2ui_part": {"messages": messages},
    }
