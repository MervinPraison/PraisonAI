"""Transfer a tool-using session between independent SQLite databases."""

import json
import platform
from uuid import uuid4

import pytest

from praisonai.db.adapter import SQLiteDB


@pytest.mark.integration
@pytest.mark.parametrize("use_async", [False, True])
async def test_session_transfer_preserves_tool_turns(tmp_path, monkeypatch, use_async):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    session_id = uuid4().hex
    call_id = uuid4().hex
    tool = platform.python_version
    calls = [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": tool.__name__, "arguments": "{}"},
        }
    ]
    with SQLiteDB(path="source.db") as source:
        source.on_agent_start(__name__, session_id)
        source.on_assistant_message(session_id, "", tool_calls=calls)
        result = tool()
        source.on_tool_message(session_id, result, tool_call_id=call_id)
        if use_async:
            data = await source.aexport_session(session_id)
        else:
            data = source.export_session(session_id)

    payload = json.loads(json.dumps(data))
    with SQLiteDB(path="destination.db") as destination:
        if use_async:
            await destination.aimport_session(payload)
        else:
            destination.import_session(payload)
        assistant, reply = destination.on_agent_start(__name__, session_id)

    assert assistant.tool_calls == calls
    assert reply.tool_call_id == call_id
    assert reply.content == result
