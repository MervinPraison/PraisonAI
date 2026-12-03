"""Session continuity across ``run``, ``chat`` and the TUI (Issue #6821).

The interactive TUI mirrors turns into the flat ``UnifiedSessionStore`` (naive
local ``updated_at``) while ``run``/``code`` and the TUI agent's auto-save write
the core project/global ``DefaultSessionStore`` (UTC-aware ``updated_at``).
Both live under the same sessions root, so ``--continue``/``/continue``/
``/sessions`` must resolve one chronologically ordered set of sessions no
matter which surface created them.
"""

import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from praisonai_code.cli.interactive.async_tui import AsyncTUI, AsyncTUIConfig
from praisonai_code.cli.session import UnifiedSession, UnifiedSessionStore


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Isolated PraisonAI home + project cwd; unified store on the shared root."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)

    unified = UnifiedSessionStore()  # resolves to <PRAISONAI_HOME>/sessions
    import praisonai_code.cli.session as session_pkg

    monkeypatch.setattr(session_pkg, "get_session_store", lambda: unified)
    return unified


@pytest.fixture
def ist_timezone():
    """Run in a positive-offset timezone, where naive-local sorts after UTC."""
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset unavailable on this platform")
    previous = os.environ.get("TZ")
    os.environ["TZ"] = "Asia/Kolkata"
    time.tzset()
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = previous
        time.tzset()


def _project_store(project_path=None):
    from praisonai_code.cli.state.project_sessions import get_project_session_store

    return get_project_session_store(project_path)


def _write_tui_mirror(store: UnifiedSessionStore, session_id: str, updated_at: str, turns):
    """Write a TUI-only (legacy unified-format) session file verbatim."""
    data = {
        "session_id": session_id,
        "workspace": os.getcwd(),
        "created_at": updated_at,
        "updated_at": updated_at,
        "messages": [
            {"role": role, "content": content, "timestamp": updated_at}
            for role, content in turns
        ],
        "metadata": {},
    }
    (Path(store.session_dir) / f"{session_id}.json").write_text(json.dumps(data))


def _make_tui(workspace=None, session_id="fresh"):
    return AsyncTUI(AsyncTUIConfig(
        session_id=session_id, workspace=str(workspace or Path.cwd()), show_logo=False,
    ))


def test_continue_orders_run_and_chat_sessions_chronologically(home, ist_timezone):
    """A newer ``run`` session beats an older chat session in a +offset zone."""
    from praisonai_code.cli.state.project_sessions import (
        find_last_session,
        list_project_sessions,
    )

    store = _project_store()
    run_record = {
        "session_id": "run-new",
        "messages": [{"role": "user", "content": "from run", "timestamp": 0, "metadata": {}}],
        "created_at": "2026-01-01T12:00:00+00:00",
        "updated_at": "2026-01-01T12:00:00+00:00",
        "metadata": {},
    }
    os.makedirs(store.session_dir, exist_ok=True)
    (Path(store.session_dir) / "run-new.json").write_text(json.dumps(run_record))
    # 11:00 UTC written as naive IST local time: string-greater, but older.
    _write_tui_mirror(home, "chat-old", "2026-01-01T16:30:00", [("user", "from chat")])

    assert find_last_session() == "run-new"
    assert [s["session_id"] for s in list_project_sessions()][:2] == ["run-new", "chat-old"]


def test_tui_continue_resumes_a_newer_run_session(home):
    """In-TUI ``/continue`` agrees with ``run --continue`` on the last session."""
    older = (datetime.now() - timedelta(hours=1)).isoformat()
    _write_tui_mirror(home, "chat-old", older, [("user", "old chat turn")])

    store = _project_store()
    store.add_message("run-new", "user", "remember the code is 4242")
    store.add_message("run-new", "assistant", "noted")

    tui = _make_tui()
    assert tui._handle_command("/continue") is True

    assert tui.session_id == "run-new"
    assert tui._resume_session_id == "run-new"
    contents = [m.get("content") for m in tui._conversation_history]
    assert "remember the code is 4242" in contents


def test_tui_resume_shows_turns_added_by_run_continue(home):
    """The stale TUI mirror must not hide turns ``run --continue`` appended."""
    mirror = UnifiedSession(session_id="shared")
    mirror.add_user_message("first question")
    mirror.add_assistant_message("first answer")
    home.save(mirror)

    _project_store().set_chat_history("shared", [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "follow-up from run"},
        {"role": "assistant", "content": "run answer"},
    ])

    tui = _make_tui()
    assert tui._resume_session("shared") is True

    contents = [m.get("content") for m in tui._conversation_history]
    assert contents[-2:] == ["follow-up from run", "run answer"]


def test_tui_sessions_lists_run_sessions(home):
    _project_store().add_message("run-listed", "user", "hello from run")

    tui = _make_tui()
    assert tui._handle_command("/sessions") is True

    assert "run-listed" in tui.messages[-1].content


def test_tui_session_commands_follow_workspace(home, tmp_path, monkeypatch):
    workspace = tmp_path / "other-project"
    workspace.mkdir()
    _project_store().add_message("cwd-only", "user", "current directory")
    store = _project_store(str(workspace))
    store.add_message("workspace-only", "user", "configured workspace")
    tui = _make_tui(workspace)
    monkeypatch.setattr(tui, "_load_tools", lambda: [])

    assert tui._handle_command("/sessions") is True
    assert "workspace-only" in tui.messages[-1].content
    assert "cwd-only" not in tui.messages[-1].content
    assert tui._handle_command("/continue") is True
    assert tui.session_id == "workspace-only"
    assert tui._conversation_history[0]["content"] == "configured workspace"
    assert tui._build_agent().chat_history[0]["content"] == "configured workspace"

    transcript = tmp_path / "import.json"
    transcript.write_text(json.dumps({
        "session_id": "import-workspace",
        "messages": [{"role": "user", "content": "imported into the configured workspace"}],
    }))
    assert tui._handle_command(f"/import {transcript}") is True
    assert tui._build_agent().chat_history[0]["content"] == "imported into the configured workspace"
    assert not _project_store().session_exists("import-workspace")


def test_tui_resume_keeps_a_mirror_only_review(home):
    store = _project_store()
    store.add_message("review", "user", "first question")
    store.add_message("review", "assistant", "first answer")
    tui = _make_tui(session_id="review")
    tui._persist_turn("first question", "first answer")
    tui._persist_turn("review the diff", "review findings")

    assert tui._resume_session("review")
    assert [m["content"] for m in tui._conversation_history] == [
        "first question", "first answer", "review the diff", "review findings",
    ]


def test_legacy_tui_only_session_stays_resumable_by_run(home):
    """A pre-existing TUI-only JSON session is still found and rehydrated."""
    from praisonai_code.cli.session.resume import rehydrate_session
    from praisonai_code.cli.state.project_sessions import find_last_session

    _write_tui_mirror(
        home, "legacy-tui", datetime.now().isoformat(),
        [("user", "legacy question"), ("assistant", "legacy answer")],
    )

    assert find_last_session() == "legacy-tui"
    restored = rehydrate_session("legacy-tui")
    assert restored.found is True
    assert [m["content"] for m in restored.chat_history] == [
        "legacy question", "legacy answer",
    ]
