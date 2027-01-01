"""The second turn goes on in the conversation that the command line tool opened in the first."""

import asyncio
import json
import logging
import subprocess
import sys

import pytest

from praisonai_code.cli_backends.codex import CodexBackend
from praisonai_code.cli_backends.gemini import GeminiBackend
from praisonai_code.cli_backends.grok import GrokBackend
from praisonaiagents import Agent
from praisonaiagents.cli_backend.protocols import CliBackendConfig, CliSessionBinding


@pytest.fixture(autouse=True)
def _isolate_praisonai_home(monkeypatch, tmp_path):
    """Keep CLI backend session persistence strictly inside each test's tmp_path."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai_home"))
    monkeypatch.delenv("PRAISONAI_DATA_DIR", raising=False)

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


def test_tool_sessions_persists_across_restart_and_respects_data_dir(tmp_path, monkeypatch):
    from praisonai_code.cli_backends._sessions import ToolSessions

    first = ToolSessions("codex")
    first.remember(CliSessionBinding("sess-1"), ("ok", "codex-thread-1"))

    # A new instance (simulating process restart) recovers the persisted ID.
    restarted = ToolSessions("codex")
    assert restarted.to_resume(CliSessionBinding("sess-1", is_resume=True)) == "codex-thread-1"

    # Backends do not collide on the same agent session_id.
    other_backend = ToolSessions("gemini")
    assert other_backend.to_resume(CliSessionBinding("sess-1", is_resume=True)) is None

    # PRAISONAI_DATA_DIR override is also respected independently.
    custom_dir = tmp_path / "custom_data"
    monkeypatch.setenv("PRAISONAI_DATA_DIR", str(custom_dir))
    assert ToolSessions("codex").to_resume(CliSessionBinding("sess-1", is_resume=True)) is None
    ToolSessions("codex").remember(CliSessionBinding("sess-2"), ("ok", "codex-thread-2"))
    assert ToolSessions("codex").to_resume(CliSessionBinding("sess-2", is_resume=True)) == "codex-thread-2"
    assert (custom_dir / "cli_backend_sessions.json").exists()


def test_tool_sessions_forget_removes_from_memory_and_disk():
    from praisonai_code.cli_backends._sessions import ToolSessions

    sessions = ToolSessions("grok")
    sessions.remember(CliSessionBinding("s1"), ("ok", "grok-1"))
    sessions.remember(CliSessionBinding("s2"), ("ok", "grok-2"))

    sessions.forget(CliSessionBinding("s1", is_resume=True))

    assert sessions.to_resume(CliSessionBinding("s1", is_resume=True)) is None
    assert sessions.to_resume(CliSessionBinding("s2", is_resume=True)) == "grok-2"

    # A brand-new instance also sees s1 removed from disk while s2 remains.
    restarted = ToolSessions("grok")
    assert restarted.to_resume(CliSessionBinding("s1", is_resume=True)) is None
    assert restarted.to_resume(CliSessionBinding("s2", is_resume=True)) == "grok-2"


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_second_turn_survives_backend_restart(tool, backend_of):
    first_backend = backend_of(tool)
    r1 = asyncio.run(
        first_backend.execute("one", session=CliSessionBinding("restart-sess", is_resume=False))
    )
    assert (r1.error, r1.content) == (None, "one")

    # Simulate process restart with a brand-new backend instance.
    restarted_backend = backend_of(tool)
    r2 = asyncio.run(
        restarted_backend.execute("two", session=CliSessionBinding("restart-sess", is_resume=True))
    )
    assert (r2.error, r2.content) == (None, "one | two")


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_dead_session_id_is_evicted_on_failed_resume(tool, backend_of):
    from praisonai_code.cli_backends._sessions import ToolSessions

    backend = backend_of(tool)
    binding = CliSessionBinding("stale-sess", is_resume=True)
    backend._sessions.remember(binding, ("", "gone"))

    # First attempt fails because "gone" does not exist in the CLI tool.
    failed = asyncio.run(backend.execute("first", session=binding))
    assert failed.error is not None
    assert "no session gone" in failed.error

    # The stale backend ID must be evicted from both memory and disk.
    assert backend._sessions.to_resume(binding) is None
    assert ToolSessions(tool).to_resume(binding) is None

    # Next attempt starts a fresh backend conversation cleanly instead of looping on "gone".
    recovered = asyncio.run(backend.execute("fresh", session=binding))
    assert (recovered.error, recovered.content) == (None, "fresh")
    assert ToolSessions(tool).to_resume(binding) is not None


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_transient_error_does_not_evict_session(tool, backend_of, monkeypatch):
    backend = backend_of(tool)
    binding = CliSessionBinding("transient-sess", is_resume=True)
    backend._sessions.remember(binding, ("", "valid-id-1"))

    async def _rate_limited(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["cli"], stderr="429 Too Many Requests")

    monkeypatch.setattr(backend, "_execute_subprocess", _rate_limited)
    failed = asyncio.run(backend.execute("hi", session=binding))
    assert failed.error is not None
    assert "429" in failed.error
    # Valid session mapping must survive transient provider errors.
    assert backend._sessions.to_resume(binding) == "valid-id-1"


def test_tool_sessions_fails_safely_on_corrupt_or_unwritable_store(tmp_path, monkeypatch, caplog):
    from praisonai_code.cli_backends._sessions import ToolSessions

    home = tmp_path / "corrupt_home"
    home.mkdir()
    store_file = home / "cli_backend_sessions.json"
    store_file.write_text("{not-valid-json", encoding="utf-8")
    monkeypatch.setenv("PRAISONAI_HOME", str(home))

    with caplog.at_level(logging.WARNING, logger="praisonai_code.cli_backends._sessions"):
        assert ToolSessions("codex").to_resume(CliSessionBinding("s1", is_resume=True)) is None
    assert any("cli_backend_sessions.json" in rec.message or "load" in rec.message.lower() for rec in caplog.records)

    # Point PRAISONAI_HOME at a regular file so directory/file writes fail with OSError.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("PRAISONAI_HOME", str(blocker))
    caplog.clear()

    sessions = ToolSessions("codex")
    with caplog.at_level(logging.WARNING, logger="praisonai_code.cli_backends._sessions"):
        assert sessions.remember(CliSessionBinding("s1"), ("hello", "t1")) == "hello"
    assert any("persist" in rec.message.lower() or "write" in rec.message.lower() or "save" in rec.message.lower() for rec in caplog.records)
    # In-memory cache still works even when disk persistence fails.
    assert sessions.to_resume(CliSessionBinding("s1", is_resume=True)) == "t1"


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_agent_restart_resumes_persisted_backend_session(tool, backend_of):
    """A new Agent with the same session_id after restart sends is_resume=False on turn 1
    and must still resume the persisted CLI backend conversation."""
    from praisonaiagents import MemoryConfig

    agent1 = Agent(
        name="a",
        instructions="x",
        output="silent",
        memory=MemoryConfig(session_id="agent-restart-s1"),
    )
    agent1.use_system_prompt = False
    r1 = asyncio.run(agent1._chat_via_cli_backend("one", cli_backend=backend_of(tool)))
    assert r1 == "one"

    agent2 = Agent(
        name="a",
        instructions="x",
        output="silent",
        memory=MemoryConfig(session_id="agent-restart-s1"),
    )
    agent2.use_system_prompt = False
    r2 = asyncio.run(agent2._chat_via_cli_backend("two", cli_backend=backend_of(tool)))
    assert r2 == "one | two"


@pytest.mark.parametrize(
    "message, tool_id",
    [
        ("Failed to resume session: 429 Too Many Requests", "bar"),
        ("Unable to resume thread: connection timed out", "bar"),
        ("resume failed: 503 Service Unavailable", "bar"),
        ("session token expired", "bar"),
        ("Model foo not found for session bar", "bar"),
        ("401 Unauthorized: invalid API key", "bar"),
        ("403 Forbidden: authentication failed for session bar", "bar"),
        ("500 Internal Server Error", "bar"),
        ("502 Bad Gateway while resuming session", "bar"),
        ("504 Gateway Timeout", "bar"),
        ("network error: rate limit exceeded", "bar"),
    ],
)
def test_is_stale_session_error_rejects_transient_auth_and_unrelated_errors(message, tool_id):
    from praisonai_code.cli_backends._sessions import is_stale_session_error

    assert is_stale_session_error(message, tool_id=tool_id) is False


@pytest.mark.parametrize(
    "message, tool_id",
    [
        ("no session gone", "gone"),
        ("No such thread: thr-1", "thr-1"),
        ("Session 'abc-123' not found", "abc-123"),
        ("conversation has expired", "conv-9"),
        ("Could not find session id xyz", "xyz"),
        ("Invalid session id", None),
        ("thr-99 does not exist", "thr-99"),
    ],
)
def test_is_stale_session_error_detects_dead_session_ids(message, tool_id):
    from praisonai_code.cli_backends._sessions import is_stale_session_error

    assert is_stale_session_error(message, tool_id=tool_id) is True


def test_forget_does_not_crash_on_unreadable_dir_and_prevents_readonly_reload(tmp_path, monkeypatch):
    import os
    from praisonai_code.cli_backends._sessions import ToolSessions

    if os.name == "nt":
        pytest.skip("POSIX chmod permissions test")

    # Part A: unreadable directory causes path.exists() to raise PermissionError;
    # forget() must not crash execute().
    locked_dir = tmp_path / "no_access"
    locked_dir.mkdir()
    sessions = ToolSessions("codex", store_path=locked_dir / "cli_backend_sessions.json")
    sessions._ids["s-unreadable"] = "dead-1"
    locked_dir.chmod(0o000)
    try:
        assert sessions.forget(CliSessionBinding("s-unreadable", is_resume=True), expected_id="dead-1") is True
        assert sessions.to_resume(CliSessionBinding("s-unreadable", is_resume=True)) is None
    finally:
        locked_dir.chmod(0o700)

    # Part B: read-only store on disk; after forget(), to_resume() must NOT reload
    # the dead ID from disk (tombstone), until remember() writes a fresh ID.
    ro_dir = tmp_path / "readonly"
    ro_dir.mkdir()
    store_file = ro_dir / "cli_backend_sessions.json"
    store_file.write_text(json.dumps({"codex": {"s-ro": "dead-ro"}}), encoding="utf-8")
    store_file.chmod(0o444)
    ro_dir.chmod(0o555)
    try:
        ro_sessions = ToolSessions("codex", store_path=store_file)
        binding = CliSessionBinding("s-ro", is_resume=True)
        assert ro_sessions.to_resume(binding) == "dead-ro"
        assert ro_sessions.forget(binding, expected_id="dead-ro") is True
        # Must stay evicted even though disk still holds "dead-ro".
        assert ro_sessions.to_resume(binding) is None
        # Remembering a fresh ID clears the tombstone.
        assert ro_sessions.remember(binding, ("ok", "fresh-ro")) == "ok"
        assert ro_sessions.to_resume(binding) == "fresh-ro"
    finally:
        ro_dir.chmod(0o700)
        store_file.chmod(0o600)


def test_forget_expected_id_does_not_clobber_newer_session():
    from praisonai_code.cli_backends._sessions import ToolSessions

    s1 = ToolSessions("codex")
    s1.remember(CliSessionBinding("shared"), ("ok", "old-id"))

    # Simulate another process replacing "shared" with "new-id".
    s2 = ToolSessions("codex")
    s2.remember(CliSessionBinding("shared"), ("ok", "new-id"))

    # A stale failure carrying expected_id="old-id" must NOT delete "new-id" on disk.
    s1.forget(CliSessionBinding("shared", is_resume=True), expected_id="old-id")
    assert ToolSessions("codex").to_resume(CliSessionBinding("shared", is_resume=True)) == "new-id"
    # And s1 itself recovers "new-id" from disk rather than tombstoning it.
    assert s1.to_resume(CliSessionBinding("shared", is_resume=True)) == "new-id"

    # Calling forget with mismatched expected_id when memory also holds "new-id" is a no-op.
    assert s2.forget(CliSessionBinding("shared", is_resume=True), expected_id="old-id") is False
    assert s2.to_resume(CliSessionBinding("shared", is_resume=True)) == "new-id"


def test_store_permissions_and_whitespace_env_vars(tmp_path, monkeypatch):
    import os
    import stat
    from praisonai_code.cli_backends._sessions import ToolSessions

    spaced_dir = tmp_path / "spaced_data"
    monkeypatch.setenv("PRAISONAI_DATA_DIR", f"  {spaced_dir}  ")
    ToolSessions("codex").remember(CliSessionBinding("s1"), ("ok", "t1"))
    store_file = spaced_dir / "cli_backend_sessions.json"
    assert store_file.exists()
    if os.name != "nt":
        assert stat.S_IMODE(store_file.stat().st_mode) == 0o600

    # Whitespace-only PRAISONAI_DATA_DIR falls through to trimmed PRAISONAI_HOME.
    spaced_home = tmp_path / "spaced_home"
    monkeypatch.setenv("PRAISONAI_DATA_DIR", "   ")
    monkeypatch.setenv("PRAISONAI_HOME", f"  {spaced_home}  ")
    ToolSessions("gemini").remember(CliSessionBinding("s2"), ("ok", "t2"))
    assert (spaced_home / "cli_backend_sessions.json").exists()
    assert ToolSessions("gemini").to_resume(CliSessionBinding("s2", is_resume=True)) == "t2"


def test_cross_process_concurrent_writes_preserve_all_sessions(tmp_path):
    """Two processes writing distinct sessions concurrently must not clobber each other."""
    import os
    from praisonai_code.cli_backends._sessions import ToolSessions

    home = tmp_path / "concurrent_home"
    worker = (
        "import sys; "
        "from praisonai_code.cli_backends._sessions import ToolSessions; "
        "from praisonaiagents.cli_backend.protocols import CliSessionBinding; "
        "backend, prefix = sys.argv[1], sys.argv[2]; "
        "ts = ToolSessions(backend); "
        "[ts.remember(CliSessionBinding(f'{prefix}-{i}'), ('ok', f'tid-{prefix}-{i}')) for i in range(10)]"
    )
    env = dict(os.environ)
    env["PRAISONAI_HOME"] = str(home)
    env.pop("PRAISONAI_DATA_DIR", None)

    p1 = subprocess.Popen([sys.executable, "-c", worker, "codex", "p1"], env=env)
    p2 = subprocess.Popen([sys.executable, "-c", worker, "gemini", "p2"], env=env)
    assert p1.wait(timeout=30) == 0
    assert p2.wait(timeout=30) == 0

    codex = ToolSessions("codex", store_path=home / "cli_backend_sessions.json")
    gemini = ToolSessions("gemini", store_path=home / "cli_backend_sessions.json")
    for i in range(10):
        assert codex.to_resume(CliSessionBinding(f"p1-{i}", is_resume=True)) == f"tid-p1-{i}"
        assert gemini.to_resume(CliSessionBinding(f"p2-{i}", is_resume=True)) == f"tid-p2-{i}"
