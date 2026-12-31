"""Tests for send_a2ui_messages minimal arg unwrap."""

import json

import pytest

from praisonaiagents.tools.a2ui_tools import _messages_from_tool_args, _unwrap_messages

try:
    import a2ui  # noqa: F401

    HAS_A2UI_SDK = True
except ImportError:
    HAS_A2UI_SDK = False

SAMPLE_MSG = {"createSurface": {"surfaceId": "main", "catalogId": "basic"}}


class TestUnwrapMessages:
    def test_list_input(self):
        assert _unwrap_messages([SAMPLE_MSG]) == [SAMPLE_MSG]

    def test_json_string_list(self):
        assert _unwrap_messages(json.dumps([SAMPLE_MSG])) == [SAMPLE_MSG]

    def test_wrapped_messages_dict(self):
        assert _unwrap_messages({"messages": [SAMPLE_MSG]}) == [SAMPLE_MSG]

    def test_json_string_wrapped_object(self):
        assert _unwrap_messages(json.dumps({"messages": [SAMPLE_MSG]})) == [SAMPLE_MSG]

    def test_single_message_dict(self):
        assert _unwrap_messages(SAMPLE_MSG) == [SAMPLE_MSG]

    def test_invalid_json_raises(self):
        with pytest.raises(ValueError, match="not valid JSON"):
            _unwrap_messages("{not json")

    def test_invalid_shape_raises(self):
        with pytest.raises(ValueError, match="must be"):
            _unwrap_messages(123)


class TestMessagesFromToolArgs:
    def test_kwargs_single_update_components(self):
        uc = {"surfaceId": "main", "components": []}
        got = _messages_from_tool_args(None, {"updateComponents": uc})
        assert got == [{"updateComponents": uc}]

    def test_kwargs_create_then_update_ordered(self):
        cs = {"surfaceId": "main", "catalogId": "basic"}
        uc = {"surfaceId": "main", "components": []}
        got = _messages_from_tool_args(
            None,
            {"updateComponents": uc, "createSurface": cs},
        )
        assert got == [{"createSurface": cs}, {"updateComponents": uc}]

    def test_messages_arg_wins_over_empty_kwargs(self):
        assert _messages_from_tool_args([SAMPLE_MSG], {}) == [SAMPLE_MSG]

    def test_empty_messages_list_falls_back_to_kwargs(self):
        uc = {"surfaceId": "main", "components": []}
        got = _messages_from_tool_args([], {"updateComponents": uc})
        assert got == [{"updateComponents": uc}]

    def test_unknown_kwargs_type_error(self):
        with pytest.raises(TypeError, match="unexpected keyword"):
            _messages_from_tool_args(None, {"foo": 1})

    def test_missing_messages_and_kwargs(self):
        with pytest.raises(ValueError, match="messages is required"):
            _messages_from_tool_args(None, {})


@pytest.mark.skipif(not HAS_A2UI_SDK, reason="a2ui-agent-sdk not installed")
class TestSendA2uiMessagesIntegration:
    def test_full_tool_call(self):
        from praisonaiagents.tools.a2ui_tools import send_a2ui_messages

        result = send_a2ui_messages(messages=[SAMPLE_MSG])
        assert result["mime_type"] == "application/a2ui+json"
        assert len(result["messages"]) == 1
