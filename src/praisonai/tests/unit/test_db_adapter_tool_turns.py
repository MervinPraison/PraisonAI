"""Issue #5075: the production database adapter (PraisonAIDB / SQLiteDB) must
persist assistant ``tool_calls`` and ``role="tool"`` results, and restore them
on resume, so a tool-using agent on a DB backend receives a faithful transcript
(parity with the JSON store fix in #3089).

These tests use the *real* SQLite adapter (not a MagicMock) to prove the fix
reaches the supported adapter end-to-end.
"""

import os
import tempfile
import unittest

import pytest


class TestPraisonAIDBToolTurnRoundTrip(unittest.TestCase):
    def setUp(self):
        from praisonai.db.adapter import SQLiteDB

        self._path = tempfile.mktemp(suffix=".db")
        self.db = SQLiteDB(path=self._path)
        self.session_id = "sess-tool-turns"

    def tearDown(self):
        try:
            self.db.close()
        except Exception:
            pass
        if os.path.exists(self._path):
            os.remove(self._path)

    def test_assistant_tool_calls_and_tool_results_round_trip(self):
        tool_calls = [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
            }
        ]

        self.db.on_agent_start(agent_name="t", session_id=self.session_id)
        self.db.on_user_message(self.session_id, "read a.txt")
        self.db.on_assistant_message(self.session_id, "", tool_calls=tool_calls)
        self.db.on_tool_message(self.session_id, "file body", tool_call_id="call_1")
        self.db.on_agent_message(self.session_id, "Here is the file.")

        history = self.db.on_agent_start(agent_name="t", session_id=self.session_id)
        roles = [m.role for m in history]
        self.assertEqual(roles, ["user", "assistant", "tool", "assistant"])

        # Assistant tool-call turn keeps its structured tool_calls.
        assistant = history[1]
        self.assertTrue(assistant.tool_calls)
        self.assertEqual(assistant.tool_calls[0]["id"], "call_1")
        self.assertEqual(
            assistant.tool_calls[0]["function"]["name"], "read_file"
        )

        # Tool result turn keeps its linking tool_call_id.
        tool_turn = history[2]
        self.assertEqual(tool_turn.tool_call_id, "call_1")

        # Plain turns carry no spurious tool structure.
        self.assertFalse(history[0].tool_calls)
        self.assertIsNone(history[3].tool_call_id)


def test_stored_tool_turns_keep_their_shape_after_redaction(tmp_path):
    import asyncio
    import json

    from praisonai.db.adapter import SQLiteDB
    from praisonai.security.audit import _REDACTED

    path = str(tmp_path / "tool-turns.db")
    arguments = '{ "path": "a.txt", "api_key": "fixture-secret" }'
    calls = [{
        "id": "call_1",
        "type": "function",
        "function": {"name": "read_file", "arguments": arguments},
    }]
    with SQLiteDB(path=path) as db:
        db.on_agent_start("agent", "structured")
        db.on_assistant_message("structured", "", tool_calls=calls)
        db.on_tool_message("structured", '{"content":"sample","token":"fixture-result"}', "call_1")
        db.on_agent_start("agent", "legacy")
        db.on_tool_call("legacy", "lookup", {"api_key": "fixture-sync"}, {"ok": True})
        asyncio.run(db.aon_tool_call(
            "legacy", "lookup", {"q": "a"}, {"token": "fixture-async", "ok": True}
        ))

    assert calls[0]["function"]["arguments"] == arguments
    with SQLiteDB(path=path) as reopened:
        assistant, tool = reopened.on_agent_start("agent", "structured")
        call = assistant.tool_calls[0]
        assert (call["id"], call["type"], call["function"]["name"]) == (
            "call_1", "function", "read_file"
        )
        assert json.loads(call["function"]["arguments"]) == {"path": "a.txt", "api_key": _REDACTED}
        assert tool.tool_call_id == "call_1"
        assert json.loads(tool.content) == {"content": "sample", "token": _REDACTED}
        sync_turn, async_turn = reopened.on_agent_start("agent", "legacy")
    assert json.loads(sync_turn.content) == {
        "tool": "lookup", "args": {"api_key": _REDACTED}, "result": str({"ok": True})
    }
    assert json.loads(async_turn.content) == {
        "tool": "lookup", "args": {"q": "a"}, "result": str({"token": _REDACTED, "ok": True})
    }


@pytest.mark.parametrize("result_kind", ["namedtuple", "cycle"])
def test_legacy_tool_results_keep_non_json_values(tmp_path, result_kind):
    import asyncio
    import json
    from collections import namedtuple

    from praisonai.db.adapter import SQLiteDB
    from praisonai.security.audit import _REDACTED

    if result_kind == "namedtuple":
        result_type = namedtuple("Result", ["details"])
        result = result_type({"message": "done", "token": "fixture"})
        expected = str(result_type({"message": "done", "token": _REDACTED}))
    else:
        result = [{"message": "done", "token": "fixture"}]
        result.append(result)
        expected = str([{"message": "done", "token": _REDACTED}, _REDACTED])

    path = str(tmp_path / "legacy-turns.db")
    with SQLiteDB(path=path) as db:
        db.on_agent_start("agent", "legacy")
        db.on_tool_call("legacy", "lookup", {}, result)
        asyncio.run(db.aon_tool_call("legacy", "lookup", {}, result))

    with SQLiteDB(path=path) as db:
        assert [json.loads(turn.content)["result"]
                for turn in db.on_agent_start("agent", "legacy")] == [expected, expected]


@pytest.mark.parametrize("is_streamed", [True, False])
def test_tool_result_restores_sanitized_text_and_call_id(tmp_path, is_streamed):
    import json

    from praisonai.db.adapter import SQLiteDB
    from praisonai.security.audit import _REDACTED

    result = {"message": "done", "token": "fixture"} if is_streamed else {
        "message": "\ud800", "token": "fixture"
    }
    content = str(result) if is_streamed else json.dumps(result)
    path = str(tmp_path / "tool-results.db")
    with SQLiteDB(path=path) as db:
        db.on_agent_start("agent", "conversation")
        db.on_tool_message("conversation", content, "call_1")

    with SQLiteDB(path=path) as db:
        (turn,) = db.on_agent_start("agent", "conversation")
    assert turn.tool_call_id == "call_1"
    result["token"] = _REDACTED
    if is_streamed:
        # Streaming passes the tool's Python string representation to the adapter.
        assert turn.content == str(result)
    else:
        assert json.loads(turn.content) == result


def test_structured_tool_arguments_preserve_json_types(tmp_path, monkeypatch):
    import json

    from praisonai.db.adapter import SQLiteDB
    from praisonaiagents import secrets

    monkeypatch.setattr(secrets, "_redaction_values", {"246810"})
    path = str(tmp_path / "reference-turn.db")
    arguments = json.dumps({"page": 246810, "note": "reference 246810"})
    calls = [{
        "id": "call_1",
        "type": "function",
        "function": {"name": "lookup", "arguments": arguments},
    }]
    with SQLiteDB(path=path) as db:
        db.on_agent_start("agent", "structured")
        db.on_assistant_message("structured", "", tool_calls=calls)
        db.on_tool_message("structured", arguments, "call_1")

    with SQLiteDB(path=path) as db:
        assistant, tool = db.on_agent_start("agent", "structured")
    expected = {"page": 246810, "note": secrets.redact_outbound("reference 246810")}
    assert json.loads(assistant.tool_calls[0]["function"]["arguments"]) == expected
    assert json.loads(tool.content) == expected


def test_stored_tool_keys_are_redacted_without_losing_entries(tmp_path, monkeypatch):
    import json

    from praisonai.db.adapter import SQLiteDB
    from praisonaiagents import secrets

    monkeypatch.setattr(secrets, "_redaction_values", {"local-value-one", "local-value-two"})
    masked = secrets.redact_outbound("local-value-one")
    assert secrets.redact_outbound("local-value-two") == masked
    content = json.dumps({masked: "preserved", "local-value-one": 1, "local-value-two": 2})
    path = str(tmp_path / "tool-key-history.db")
    with SQLiteDB(path=path) as db:
        db.on_agent_start("agent", "structured")
        db.on_tool_message("structured", content, "call_1")

    with SQLiteDB(path=path) as db:
        (turn,) = db.on_agent_start("agent", "structured")
    assert turn.tool_call_id == "call_1"
    assert json.loads(turn.content) == {masked: "preserved", f"{masked}_2": 1, f"{masked}_3": 2}


def test_stored_tool_turn_survives_a_payload_beyond_the_json_nesting_limit(tmp_path):
    import sys

    from praisonai.db.adapter import SQLiteDB
    from praisonai.security.audit import _REDACTED

    depth = sys.getrecursionlimit() + 2
    content = "[" * depth + "0" + "]" * depth
    path = str(tmp_path / "tool-depth-history.db")
    with SQLiteDB(path=path) as db:
        db.on_agent_start("agent", "structured")
        db.on_tool_message("structured", content, "call_1")

    with SQLiteDB(path=path) as db:
        (turn,) = db.on_agent_start("agent", "structured")
    assert turn.tool_call_id == "call_1"
    assert _REDACTED in turn.content


if __name__ == "__main__":
    unittest.main()
