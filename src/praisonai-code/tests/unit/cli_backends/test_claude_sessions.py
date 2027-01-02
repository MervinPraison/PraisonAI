"""Claude Code refuses ``--session-id`` for a conversation it has; a restart must send ``--resume``."""

import asyncio
import dataclasses
import sys

import pytest

from praisonai_code.cli_backends.claude import DEFAULT_CONFIG, ClaudeCodeBackend
from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.cli_backend.protocols import CliSessionBinding

# Stands in for ``claude``: conversations belong to a folder, and a new one needs an unused id.
FAKE_CLAUDE = '''
import json, os, pathlib, sys
args = sys.argv[1:]
store = pathlib.Path(__file__).with_name("conversations.json")
conversations = json.loads(store.read_text()) if store.exists() else {}
prompt = sys.stdin.read()
flag = "--resume" if "--resume" in args else "--session-id"
session = args[args.index(flag) + 1]
key = os.getcwd() + " " + session
if prompt == "fail":
    sys.exit("API Error: 500")
if flag == "--session-id" and key in conversations:
    sys.exit(f"Error: Session ID {session} is already in use.")
if flag == "--resume" and key not in conversations:
    gone = f"No conversation found with session ID: {session}"
    if "--errors-on-stdout" in args:
        print(json.dumps({"type": "result", "errors": [gone]}))
        sys.exit(1)
    sys.exit(gone)
conversations.setdefault(key, []).append(prompt)
store.write_text(json.dumps(conversations))
print(json.dumps({"type": "result", "content": " | ".join(conversations[key])}))
'''


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai_home"))
    monkeypatch.delenv("PRAISONAI_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def claude(tmp_path):
    """Return ``new(*args)``: a backend as a new process would make it."""
    script = tmp_path / "claude.py"
    script.write_text(FAKE_CLAUDE)
    return lambda *args: ClaudeCodeBackend(dataclasses.replace(
        DEFAULT_CONFIG, command=sys.executable, args=[str(script), *args]))


def _turn(backend, prompt, *, is_resume=False, **kwargs):
    session = CliSessionBinding("s1", is_resume=is_resume)
    return asyncio.run(backend.execute(prompt, session=session, **kwargs))


def _stream(backend, prompt):
    async def collect():
        return [(d.type, d.content) async for d in backend.stream(prompt, session=CliSessionBinding("s1"))]

    return asyncio.run(collect())


def test_a_new_agent_process_resumes_the_conversation(claude):
    answers = []
    for prompt in ("one", "two"):
        agent = Agent(name="a", instructions="x", output="silent", memory=MemoryConfig(session_id="restart-s1"))
        answers.append(asyncio.run(agent._chat_via_cli_backend(prompt, cli_backend=claude())))
    assert answers == ["one", "one | two"]


def test_after_a_restart_the_command_resumes_without_the_system_prompt(claude):
    first = _turn(claude(), "one", system_prompt="be brief")
    second = _turn(claude(), "two", system_prompt="be brief")
    assert "--session-id" in first.metadata["command"] and "be brief" in first.metadata["command"]
    assert "--resume" in second.metadata["command"] and "be brief" not in second.metadata["command"]


def test_streaming_keeps_and_resumes_the_id(claude):
    _stream(claude(), "one")
    assert _stream(claude(), "two") == [("result", "one | two")]


def test_a_failed_first_turn_is_not_kept(claude):
    assert _turn(claude(), "fail").error
    assert "--session-id" in _turn(claude(), "one").metadata["command"]


def test_another_folder_starts_its_own_conversation(claude, tmp_path):
    (tmp_path / "other").mkdir()
    _turn(claude(), "one")
    result = _turn(claude(), "two", cwd=str(tmp_path / "other"))
    assert (result.error, result.content) == (None, "two")


@pytest.mark.parametrize("args", [(), ("--errors-on-stdout",)])
@pytest.mark.parametrize("restarted", [False, True])
def test_a_conversation_that_is_gone_is_started_again(claude, tmp_path, args, restarted):
    backend = claude(*args)
    _turn(backend, "one")
    (tmp_path / "conversations.json").unlink()  # Claude Code deletes old conversations
    if restarted:
        backend = claude(*args)
    assert _turn(backend, "two", is_resume=not restarted).error
    result = _turn(backend, "three", is_resume=not restarted)
    assert (result.error, result.content) == (None, "three")
    assert _turn(claude(*args), "four").content == "three | four"


def test_streaming_forgets_a_conversation_that_is_gone(claude, tmp_path):
    _stream(claude(), "one")
    (tmp_path / "conversations.json").unlink()
    assert _stream(claude(), "two")[-1][0] == "error"
    assert _stream(claude(), "three") == [("result", "three")]
