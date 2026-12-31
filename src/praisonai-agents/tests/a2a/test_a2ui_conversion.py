"""Tests for A2UI artifact conversion in A2A transport."""

import json

import pytest

from praisonaiagents.ui.protocols import A2UI_LEGACY_MIME_TYPE, A2UI_MIME_TYPE


SAMPLE_A2UI_RESULT = {
    "mime_type": A2UI_MIME_TYPE,
    "messages": [{"createSurface": {"surfaceId": "main", "catalogId": "basic"}}],
    "a2ui_part": {"messages": [{"createSurface": {"surfaceId": "main", "catalogId": "basic"}}]},
}


class TestFindA2uiToolResult:
    def test_finds_last_a2ui_tool_message(self):
        from praisonaiagents.ui.a2a.conversion import find_a2ui_tool_result

        history = [
            {"role": "user", "content": "show ui"},
            {"role": "tool", "content": json.dumps({"mime_type": "text/plain", "data": "x"})},
            {"role": "tool", "content": json.dumps(SAMPLE_A2UI_RESULT)},
        ]
        result = find_a2ui_tool_result(history)
        assert result is not None
        assert result["mime_type"] == A2UI_MIME_TYPE

    def test_returns_none_without_a2ui(self):
        from praisonaiagents.ui.a2a.conversion import find_a2ui_tool_result

        assert find_a2ui_tool_result([]) is None
        assert find_a2ui_tool_result([{"role": "tool", "content": "plain text"}]) is None


    @pytest.mark.parametrize("mime_type", [A2UI_MIME_TYPE, A2UI_LEGACY_MIME_TYPE])
    def test_both_mime_types_are_found(self, mime_type):
        from praisonaiagents.ui.a2a.conversion import find_a2ui_tool_result

        stored = json.dumps({**SAMPLE_A2UI_RESULT, "mime_type": mime_type})
        assert find_a2ui_tool_result([{"role": "tool", "content": stored}]) is not None

    def test_a_surface_of_an_earlier_turn_is_not_sent_again(self):
        from praisonaiagents.ui.a2a.conversion import create_response_artifact

        history = [
            {"role": "user", "content": "show ui"},
            {"role": "tool", "content": json.dumps(SAMPLE_A2UI_RESULT)},
            {"role": "assistant", "content": "Here it is."},
            {"role": "user", "content": "thanks"},
            {"role": "assistant", "content": "You are welcome."},
        ]
        artifact = create_response_artifact("You are welcome.", chat_history=history)
        assert artifact.parts[0].text == "You are welcome."


class TestStreamedSurface:
    @pytest.mark.parametrize("refused", [False, True], ids=["answered", "refused"])
    def test_message_stream_sends_the_surface(self, refused):
        import asyncio
        from types import SimpleNamespace

        from praisonaiagents.ui.a2a.streaming import stream_agent_response

        shown = [{"role": "user", "content": "show ui"},
                 {"role": "tool", "content": json.dumps(SAMPLE_A2UI_RESULT)}]
        agent = SimpleNamespace(chat_history=list(shown) if refused else [])

        def chat(prompt):
            if not refused:  # a refused prompt leaves the history as it was
                agent.chat_history.extend(shown)
            return "Done."

        agent.chat = chat

        async def collect():
            return [event async for event in stream_agent_response(agent, "show ui", "t1", "c1")]

        event = next(e for e in asyncio.run(collect()) if e.startswith("event: task.artifact"))
        *surface, text = json.loads(event.split("data: ", 1)[1])["artifact"]["parts"]
        assert text["text"] == "Done."
        if refused:
            assert not surface  # the one in the history answered an earlier prompt
            return
        (part,) = surface
        assert part["data"] == {"messages": SAMPLE_A2UI_RESULT["messages"]}  # an object before A2A 1.0
        assert part["metadata"] == {"mimeType": A2UI_MIME_TYPE}


class TestConcurrentTurns:
    def test_the_history_is_read_before_the_next_turn_can_begin(self):
        """Requests share one agent: the next one may start as soon as this turn ends."""
        from praisonaiagents.agent.turn_lock import _thread_lock, serial_turn
        from praisonaiagents.ui.a2a.conversion import chat_in_turn

        class Agent:
            entries, reads = (), []

            @property
            def chat_history(self):
                self.reads.append(_thread_lock(self).locked())
                return self.entries

            @serial_turn
            def chat(self, prompt):
                self.entries += (prompt,)
                return "Done."

        agent = Agent()
        assert chat_in_turn(agent, "show ui") == ("Done.", ["show ui"])
        assert agent.reads and all(agent.reads)
        assert not _thread_lock(agent).locked()


class TestCreateA2uiArtifact:
    def test_creates_datapart_with_mime(self):
        from praisonaiagents.ui.a2a.conversion import create_a2ui_artifact
        from praisonaiagents.ui.a2a.types import DataPart

        artifact = create_a2ui_artifact(SAMPLE_A2UI_RESULT, name="ui-surface")
        assert artifact.name == "ui-surface"
        assert len(artifact.parts) == 1
        part = artifact.parts[0]
        assert isinstance(part, DataPart)
        assert part.metadata.get("mimeType") == A2UI_MIME_TYPE
        # A2UI since v0.9: "It MUST be an array of messages."
        assert part.data == SAMPLE_A2UI_RESULT["messages"]

    def test_the_data_is_an_object_before_a2a_1_0_and_a_list_since(self):
        from praisonaiagents.ui.a2a import wire
        from praisonaiagents.ui.a2a.conversion import create_a2ui_artifact
        from praisonaiagents.ui.a2a.types import DataPart

        messages = SAMPLE_A2UI_RESULT["messages"]
        (part,) = create_a2ui_artifact(SAMPLE_A2UI_RESULT).parts
        assert part.model_dump(by_alias=True)["data"] == {"messages": messages}
        assert wire._part(part)["data"] == messages
        assert DataPart(data=[1]).model_dump()["data"] == [1]  # not A2UI

    def test_an_empty_list_of_messages_stays_empty(self):
        from praisonaiagents.ui.a2a.conversion import create_a2ui_artifact

        (part,) = create_a2ui_artifact({"messages": [], "a2ui_part": {"messages": []}}).parts
        assert part.data == []

    def test_v0_8_messages_keep_the_old_type_and_one_part_each(self):
        from praisonaiagents.ui.a2a.conversion import create_a2ui_artifact

        messages = [
            {"surfaceUpdate": {"surfaceId": "main", "components": []}},
            {"beginRendering": {"surfaceId": "main", "root": "r"}},
        ]
        artifact = create_a2ui_artifact({"mime_type": A2UI_MIME_TYPE, "messages": messages})
        assert [p.data for p in artifact.parts] == messages
        assert {p.metadata["mimeType"] for p in artifact.parts} == {A2UI_LEGACY_MIME_TYPE}


class TestCreateResponseArtifact:
    def test_prefers_a2ui_from_history(self):
        from praisonaiagents.ui.a2a.conversion import create_response_artifact
        from praisonaiagents.ui.a2a.types import DataPart

        history = [{"role": "tool", "content": json.dumps(SAMPLE_A2UI_RESULT)}]
        artifact = create_response_artifact("Done.", chat_history=history)
        assert isinstance(artifact.parts[0], DataPart)

    def test_falls_back_to_text(self):
        from praisonaiagents.ui.a2a.conversion import create_response_artifact
        from praisonaiagents.ui.a2a.types import TextPart

        artifact = create_response_artifact("Hello", chat_history=[])
        assert isinstance(artifact.parts[0], TextPart)
        assert artifact.parts[0].text == "Hello"
