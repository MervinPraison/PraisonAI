"""The second turn goes on in the conversation that the command line tool opened in the first."""

import asyncio
import json
import logging
import sys

import pytest

from praisonai_code.cli_backends.codex import CodexBackend
from praisonai_code.cli_backends.gemini import GeminiBackend
from praisonai_code.cli_backends.grok import GrokBackend
from praisonaiagents import Agent
from praisonaiagents.cli_backend.protocols import CliBackendConfig, CliSessionBinding

# Stands in for the real programs: it knows only ids that it gave out itself.
FAKE_TOOL = '''
import json, pathlib, sys
tool, *args = sys.argv[1:]
store = pathlib.Path(__file__).with_name("sessions.json")
sessions = json.loads(store.read_text()) if store.exists() else {}
flag = "resume" if tool == "codex" else "--resume"
prompt = args[-1]
if flag in args:
    own = args[args.index(flag) + 1]
    if own not in sessions:
        print(json.dumps({"type": "error", "message": f"no session {own}"}) if tool != "gemini" else "")
        print(f"no session {own}", file=sys.stderr)
        sys.exit(1)
else:
    own = f"{tool}-{len(sessions) + 1}"
    sessions[own] = []
sessions[own].append(prompt)
store.write_text(json.dumps(sessions))
answer = " | ".join(sessions[own])
if tool == "codex":
    assert "--json" in args
    for event in ({"type": "thread.started", "thread_id": own}, {"type": "turn.started"},
                  {"type": "item.completed", "item": {"id": "0", "type": "reasoning", "text": "hm"}},
                  {"type": "item.completed", "item": {"id": "1", "type": "agent_message", "text": answer}},
                  {"type": "turn.completed", "usage": {}}):
        print(json.dumps(event))
else:
    assert args[args.index("--output-format") + 1] == "json"
    print(json.dumps({"session_id": own, "response": answer} if tool == "gemini"
                     else {"text": answer, "sessionId": own}, indent=2))
'''
TOOLS = {"codex": CodexBackend, "gemini": GeminiBackend, "grok": GrokBackend}


@pytest.fixture
def backend_of(tmp_path):
    script = tmp_path / "tool.py"
    script.write_text(FAKE_TOOL)
    return lambda tool, *args: TOOLS[tool](CliBackendConfig(
        command=sys.executable, args=[str(script), tool, *args]))


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_the_second_turn_goes_on_in_the_first_conversation(tool, backend_of):
    agent = Agent(name="a", instructions="x", output="silent")
    agent.use_system_prompt = False
    backend = backend_of(tool)
    answers = [asyncio.run(agent._chat_via_cli_backend(prompt, cli_backend=backend)) for prompt in ("one", "two")]
    assert answers == ["one", "one | two"]


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_sessions_of_the_agent_stay_apart(tool, backend_of):
    backend = backend_of(tool)

    async def turn(prompt, session, resume):
        return (await backend.execute(prompt, session=CliSessionBinding(session, is_resume=resume))).content

    async def talk():
        return [await turn("a1", "A", False), await turn("b1", "B", False),
                await turn("a2", "A", True), await turn("b2", "B", True)]

    assert asyncio.run(talk()) == ["a1", "b1", "a1 | a2", "b1 | b2"]


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_an_unknown_id_starts_a_new_conversation(tool, backend_of):
    session = CliSessionBinding("agent-session", is_resume=True)
    result = asyncio.run(backend_of(tool).execute("hi", session=session))
    assert (result.error, result.content) == (None, "hi")
    assert "agent-session" not in result.metadata["command"]


@pytest.mark.parametrize("tool, args", [("gemini", ["--output-format", "text"]), ("gemini", ["--output-format=text"]),
                                        ("grok", ["--always-approve", "--output-format", "plain"])])
def test_an_output_format_of_the_user_is_replaced(tool, args, backend_of):
    result = asyncio.run(backend_of(tool, *args).execute("hi"))
    assert result.content == "hi"
    assert result.metadata["command"].count("--output-format") == 1


@pytest.mark.parametrize("tool", ["codex", "grok"])
def test_an_error_that_is_written_as_json_reaches_the_user(tool, backend_of):
    backend = backend_of(tool)
    backend._sessions.remember(CliSessionBinding("s"), ("", "gone"))
    result = asyncio.run(backend.execute("hi", session=CliSessionBinding("s", is_resume=True)))
    assert result.error.endswith("no session gone")


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_plain_text_is_still_an_answer(tool):
    for text in ("just text", json.dumps({"city": "Paris"}), json.dumps([1, 2])):
        assert TOOLS[tool]._read_reply(text) == (text, None)


def test_to_resume_logs_warning_when_session_missing_from_memory(caplog):
    from praisonai_code.cli_backends._sessions import ToolSessions

    sessions = ToolSessions()
    with caplog.at_level(logging.WARNING, logger="praisonai_code.cli_backends._sessions"):
        assert sessions.to_resume(CliSessionBinding("lost-session", is_resume=True)) is None

    assert any(
        "lost-session" in rec.message and "fresh" in rec.message.lower()
        for rec in caplog.records
    )


def test_to_resume_does_not_warn_for_new_or_known_sessions(caplog):
    from praisonai_code.cli_backends._sessions import ToolSessions

    sessions = ToolSessions()
    sessions.remember(CliSessionBinding("known-session"), ("ok", "tool-123"))

    with caplog.at_level(logging.WARNING, logger="praisonai_code.cli_backends._sessions"):
        assert sessions.to_resume(CliSessionBinding("new-session", is_resume=False)) is None
        assert sessions.to_resume(CliSessionBinding("known-session", is_resume=True)) == "tool-123"

    assert caplog.records == []
