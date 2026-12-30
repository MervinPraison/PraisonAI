"""Every option of ``praisonai acp`` works or is refused."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from praisonai.acp import server as acp_server
from praisonai.acp.config import ACPConfig
from praisonai.acp.server import ACPServer
from praisonai.acp.session import ACPSession, SessionStore
from praisonai.cli.features.acp import run_acp_command


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    return SessionStore()


def _saved(store, workspace, text=None, at=1.0):
    session = ACPSession.create(workspace=Path(workspace).resolve())
    if text:
        session.add_message("user", text)
        session.history = [{"role": "user", "content": text}, {"role": "assistant", "content": "noted"}]
    session.last_activity = at
    store.save(session)
    return session.session_id


def _open(server, folder):
    return asyncio.run(server.new_session(str(folder)))["sessionId"]


@pytest.fixture
def served(monkeypatch):
    """The config that ``praisonai acp`` starts the server with; nothing is started."""
    configs = []

    async def run_server(config):
        configs.append(config)

    monkeypatch.setattr(acp_server, "_run_server", run_server)
    monkeypatch.setattr(acp_server, "run_cli_coro", lambda coro: asyncio.run(coro))
    monkeypatch.setattr("importlib.util.find_spec", lambda name, *a: SimpleNamespace(name=name))
    return configs


@pytest.mark.parametrize("argv, name", [
    (["--agent", "mine.yaml"], "--agent"),
    (["--agents", "team.yaml"], "--agents"),
    (["--router"], "--router"),
    (["--profile", "work"], "--profile"),
])
def test_an_option_without_effect_is_refused(served, capsys, argv, name):
    assert run_acp_command(argv) == 2
    captured = capsys.readouterr()
    assert f"{name} is not supported" in captured.err
    assert captured.out == ""  # stdout belongs to the protocol
    assert served == []


def test_the_supported_options_reach_the_server(served, store, tmp_path):
    saved = _saved(store, tmp_path, "hello")
    argv = ["--agent", "default", "--resume", saved, "--max-tool-calls", "3"]
    assert run_acp_command(argv) == 0
    assert run_acp_command(["--resume", "--last"]) == 0
    assert run_acp_command([]) == 0
    first, last, plain = served
    assert (first.resume_session, first.resume_last, first.max_tool_calls) == (saved, False, 3)
    assert (last.resume_session, last.resume_last) == (None, True)
    assert (plain.resume_session, plain.resume_last, plain.max_tool_calls) == (None, False, None)


def test_an_unknown_session_and_a_wrong_number_are_refused(served, store, capsys):
    assert run_acp_command(["--resume", "sess_0123"]) == 2
    assert "session not found: sess_0123" in capsys.readouterr().err
    for value in ("0", "-1", "x"):
        with pytest.raises(SystemExit) as stop:
            run_acp_command(["--max-tool-calls", value])
        assert stop.value.code == 2
    assert served == []


def test_resume_continues_the_named_session_once(store, tmp_path):
    saved = _saved(store, tmp_path / "old", "the code is 42")
    server = ACPServer(config=ACPConfig(resume_session=saved))
    assert _open(server, tmp_path) == saved
    session = server._sessions[saved]
    assert session.workspace == tmp_path.resolve()
    assert server._get_session_agent(session).chat_history[0]["content"] == "the code is 42"
    assert _open(server, tmp_path) != saved


def test_last_is_the_newest_used_session_of_this_folder(store, tmp_path):
    _saved(store, tmp_path, "older", at=1)
    wanted = _saved(store, tmp_path, "newer", at=2)
    _saved(store, tmp_path, at=3)  # opened, never used
    _saved(store, tmp_path / "other", "other folder", at=4)
    assert _open(ACPServer(config=ACPConfig(resume_last=True)), tmp_path) == wanted
    empty = tmp_path / "empty"
    empty.mkdir()
    server = ACPServer(config=ACPConfig(resume_last=True))
    assert not server._sessions.get(_open(server, empty)).messages


def test_the_agent_is_told_about_the_limit(store, monkeypatch):
    monkeypatch.setattr(ACPServer, "_load_workspace_tools", lambda self, workspace: [])
    limited = ACPServer(config=ACPConfig(max_tool_calls=3))._get_agent()
    assert "at most 3 tool calls" in limited.instructions
    plain = ACPServer(config=ACPConfig())._get_agent()
    assert "at most" not in plain.instructions


def test_a_session_folder_that_cannot_be_made_is_a_plain_error(served, tmp_path, monkeypatch, capsys):
    (tmp_path / "home").write_text("a file, not a folder")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    assert run_acp_command(["--resume", "sess_0123"]) == 1
    captured = capsys.readouterr()
    assert "cannot read the ACP sessions" in captured.err and captured.out == ""
    assert served == []
