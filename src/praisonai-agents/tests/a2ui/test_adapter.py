"""Tests for A2UI adapter (optional a2ui-agent-sdk dependency)."""

import pytest


class TestA2UIAdapterImport:
    def test_a2ui_class_export(self):
        from praisonaiagents.ui.a2ui import A2UI

        assert A2UI is not None
        assert hasattr(A2UI, "create_part")

    def test_ui_lazy_a2ui_export(self):
        from praisonaiagents.ui import A2UI

        assert A2UI is not None

    def test_missing_optional_dep_raises_clear_error(self):
        pytest.importorskip("a2ui", reason="a2ui-agent-sdk not installed")
        # If installed, adapter imports should work
        from praisonaiagents.ui.a2ui.adapter import create_a2ui_part

        part = create_a2ui_part({"createSurface": {"surfaceId": "main", "catalogId": "test"}})
        assert part is not None


class TestA2UITool:
    def test_send_a2ui_messages_requires_sdk(self):
        from praisonaiagents.tools.a2ui_tools import send_a2ui_messages

        if pytest.importorskip("a2ui", reason="skip without sdk"):
            result = send_a2ui_messages(
                messages=[{"createSurface": {"surfaceId": "x", "catalogId": "c"}}]
            )
            assert result["mime_type"] == "application/a2ui+json"
            assert len(result["messages"]) == 1


class TestA2UIAdapterSmoke:
    def test_is_a2ui_part_with_sdk(self):
        pytest.importorskip("a2ui", reason="a2ui-agent-sdk not installed")
        from praisonaiagents.ui.a2ui.adapter import create_a2ui_part, is_a2ui_part

        part = create_a2ui_part({"messages": [{"createSurface": {"surfaceId": "m"}}]})
        assert is_a2ui_part(part) is True

    def test_missing_sdk_import_error_message(self):
        from unittest.mock import patch

        from praisonaiagents.ui.a2ui import adapter

        def _raise(_name):
            raise ImportError(
                "A2UI support requires the optional dependency. "
                "Install with: pip install praisonaiagents[a2ui]"
            )

        with patch.object(adapter, "_import", side_effect=_raise):
            with patch.object(adapter.importlib.util, "find_spec", return_value=None):
                with pytest.raises(ImportError, match="praisonaiagents\\[a2ui\\]"):
                    adapter.create_a2ui_part({"messages": []})

    def test_newer_sdk_without_a2a_module_still_returns_a_part(self):
        from unittest.mock import patch

        from praisonaiagents.ui.a2ui import adapter

        def find_spec(name):
            if name == "a2ui":
                return object()
            return None

        with patch.object(adapter.importlib.util, "find_spec", side_effect=find_spec):
            part = adapter.create_a2ui_part({"messages": [{"createSurface": {"surfaceId": "main"}}]})
            surface = {"createSurface": {"surfaceId": "main"}}
            parts = [adapter.create_a2ui_part(data) for data in (surface, [surface])]
            old = adapter.create_a2ui_part({"beginRendering": {"surfaceId": "main", "root": "r"}})
        for part in (part, *parts):  # "It MUST be an array of messages" since v0.9
            assert part.root.data == [surface]
            assert part.root.metadata["mimeType"] == "application/a2ui+json"
            assert adapter.is_a2ui_part(part) is True
        assert old.root.data == {"beginRendering": {"surfaceId": "main", "root": "r"}}
        assert old.root.metadata["mimeType"] == "application/json+a2ui"
