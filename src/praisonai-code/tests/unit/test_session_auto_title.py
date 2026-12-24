"""Regression tests for CLI auto session titles (Issue #5141).

The SDK already ships `generate_title_async`, but the `DefaultSessionStore`
path the CLI uses never called it, so `session list` showed opaque ids. The
`maybe_auto_title_session` wrapper hook must generate a title from the first
user<->assistant exchange, persist it to `metadata["title"]`, skip when a
title/`--title` already exists, and degrade silently on failure.
"""

import os

import pytest


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Isolated project dir + sessions home under the test sandbox."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praison_home"))
    import praisonaiagents.paths as _paths

    sessions_dir = tmp_path / "sessions"

    def _fake_get_sessions_dir():
        sessions_dir.mkdir(parents=True, exist_ok=True)
        return sessions_dir

    monkeypatch.setattr(_paths, "get_sessions_dir", _fake_get_sessions_dir)
    monkeypatch.setattr(
        "praisonaiagents.session.store.get_sessions_dir", _fake_get_sessions_dir
    )
    return tmp_path


def _store(session_id, contents):
    from praisonai_code.cli.state.project_sessions import get_project_session_store

    store = get_project_session_store()
    for i, content in enumerate(contents):
        role = "user" if i % 2 == 0 else "assistant"
        store.add_message(session_id, role, content)
    return store


def test_auto_title_sets_generated_title(project, monkeypatch):
    """A fresh unnamed session gets a non-id title after the first exchange."""
    import praisonaiagents.session.title as title_mod

    async def _fake(user_msg, assistant_msg, *a, **k):
        return "Debug Python Import Error"

    monkeypatch.setattr(title_mod, "generate_title_async", _fake)

    from praisonai_code.cli.state.project_sessions import (
        get_project_session_store,
        maybe_auto_title_session,
    )

    _store("sess-title", ["fix my import error", "sure, here's how"])

    result = maybe_auto_title_session("sess-title")
    assert result == "Debug Python Import Error"

    store = get_project_session_store()
    data = store.get_session("sess-title")
    assert data.metadata.get("title") == "Debug Python Import Error"


def test_auto_title_skips_when_explicit_title(project, monkeypatch):
    """`--title` (explicit_title=True) must not be overwritten."""
    import praisonaiagents.session.title as title_mod

    async def _fake(user_msg, assistant_msg, *a, **k):  # pragma: no cover
        raise AssertionError("should not be called with explicit title")

    monkeypatch.setattr(title_mod, "generate_title_async", _fake)

    from praisonai_code.cli.state.project_sessions import maybe_auto_title_session

    _store("sess-explicit", ["hi", "hello"])
    assert maybe_auto_title_session("sess-explicit", explicit_title=True) is None


def test_auto_title_skips_when_title_exists(project, monkeypatch):
    """An already-titled session is left untouched."""
    import praisonaiagents.session.title as title_mod

    async def _fake(user_msg, assistant_msg, *a, **k):  # pragma: no cover
        raise AssertionError("should not be called when a title exists")

    monkeypatch.setattr(title_mod, "generate_title_async", _fake)

    from praisonai_code.cli.state.project_sessions import (
        get_project_session_store,
        maybe_auto_title_session,
    )

    store = _store("sess-named", ["hi", "hello"])
    store.rename_session("sess-named", "My Manual Title")

    assert maybe_auto_title_session("sess-named") is None
    data = store.get_session("sess-named")
    assert data.metadata.get("title") == "My Manual Title"


def test_auto_title_no_exchange_yet(project, monkeypatch):
    """Before an assistant reply lands there is nothing to title."""
    import praisonaiagents.session.title as title_mod

    async def _fake(user_msg, assistant_msg, *a, **k):  # pragma: no cover
        raise AssertionError("should not be called before the first pair")

    monkeypatch.setattr(title_mod, "generate_title_async", _fake)

    from praisonai_code.cli.state.project_sessions import maybe_auto_title_session

    _store("sess-partial", ["just a user message"])
    assert maybe_auto_title_session("sess-partial") is None


def test_auto_title_failure_degrades_silently(project, monkeypatch):
    """Generation failure leaves the existing fallback untouched, no error."""
    import praisonaiagents.session.title as title_mod

    async def _boom(user_msg, assistant_msg, *a, **k):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(title_mod, "generate_title_async", _boom)

    from praisonai_code.cli.state.project_sessions import (
        get_project_session_store,
        maybe_auto_title_session,
    )

    _store("sess-fail", ["do something", "done"])
    assert maybe_auto_title_session("sess-fail") is None

    store = get_project_session_store()
    data = store.get_session("sess-fail")
    assert data.metadata.get("title") is None


def test_run_command_invokes_auto_title(project, monkeypatch):
    """`run`'s post-run boundary must invoke the auto-title hook.

    Guards the command wiring itself: if `_record_session_usage` stops calling
    `maybe_auto_title_session` (or passes the wrong id), this fails even though
    the helper-level tests still pass.
    """
    from praisonai_code.cli.commands import run as run_cmd
    from praisonai_code.cli.state import project_sessions

    called = {}

    monkeypatch.setattr(
        project_sessions, "accumulate_session_usage",
        lambda session_id, model=None, **k: {"total_tokens": 0},
    )
    monkeypatch.setattr(
        project_sessions, "maybe_auto_title_session",
        lambda session_id, *a, **k: called.setdefault("session_id", session_id),
    )

    run_cmd._record_session_usage("sess-run", model="gpt-4o-mini", output=None)
    assert called.get("session_id") == "sess-run"


def test_code_command_wires_auto_title(project):
    """`code`'s headless post-run boundary references the auto-title hook.

    `_run_print_code` is heavy to drive end-to-end, so assert statically that
    the post-run block imports and calls `maybe_auto_title_session` on the
    resolved session. This fails if the wiring is removed from `code.py`.
    """
    import inspect
    from praisonai_code.cli.commands import code as code_cmd

    src = inspect.getsource(code_cmd._run_print_code)
    assert "maybe_auto_title_session" in src
    assert "maybe_auto_title_session(resolved_session, background=True)" in src


def test_background_title_does_not_wait_for_the_model(project, monkeypatch):
    """A one-shot run hands the request to a detached process and returns."""
    from praisonai_code.cli.state import project_sessions
    from praisonai_code.cli.utils import detached
    import praisonaiagents.session.title as title_mod

    async def _fake(*a, **k):  # pragma: no cover
        raise AssertionError("the foreground must not call the model")

    spawned = []
    monkeypatch.setattr(title_mod, "generate_title_async", _fake)
    monkeypatch.setattr(
        detached, "spawn_detached_python",
        lambda code, *args, **kwargs: spawned.append((args, kwargs)) or True,
    )

    store = _store("sess-bg", ["hi", "hello"])
    store.update_session_metadata("sess-bg", model="gpt-6-luna")
    assert project_sessions.maybe_auto_title_session("sess-bg", background=True) is None
    assert spawned == [
        ((store.session_dir, "sess-bg", "gpt-6-luna"), {"cwd": store.session_dir})
    ]

    # Nothing is started for a session that already has a title.
    project_sessions.get_project_session_store().rename_session("sess-bg", "Mine")
    project_sessions.maybe_auto_title_session("sess-bg", background=True)
    assert len(spawned) == 1


def test_background_title_runs_here_when_no_process_can_start(project, monkeypatch):
    from praisonai_code.cli.state import project_sessions
    from praisonai_code.cli.utils import detached
    import praisonaiagents.session.title as title_mod

    async def _fake(*a, **k):
        return "A Title"

    monkeypatch.setattr(title_mod, "generate_title_async", _fake)
    monkeypatch.setattr(detached, "spawn_detached_python", lambda *a, **k: False)

    _store("sess-nospawn", ["hi", "hello"])
    assert project_sessions.maybe_auto_title_session("sess-nospawn", background=True) == "A Title"


def test_title_does_not_bring_back_a_deleted_session(project, monkeypatch):
    from praisonai_code.cli.state import project_sessions
    import praisonaiagents.session.title as title_mod

    store = _store("sess-gone", ["hi", "hello"])

    async def _fake(*a, **k):
        store.delete_session("sess-gone")
        return "Too Late"

    monkeypatch.setattr(title_mod, "generate_title_async", _fake)
    assert project_sessions.maybe_auto_title_session("sess-gone") is None
    assert not store.session_exists("sess-gone")


def test_detached_python_ignores_modules_in_the_working_directory(tmp_path, monkeypatch):
    """A user's own json.py must not run in, or break, the background process."""
    import time
    from praisonai_code.cli.utils.detached import spawn_detached_python

    monkeypatch.chdir(tmp_path)
    (tmp_path / "json.py").write_text("raise RuntimeError('shadowed')")
    done = tmp_path / "done.txt"
    assert spawn_detached_python(
        "import json, pathlib; pathlib.Path(sys.argv[1]).write_text(json.dumps(sys.argv[2:]))",
        str(done), "a b",
    )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and not (done.exists() and done.read_text()):
        time.sleep(0.02)
    assert done.read_text() == '["a b"]'


def test_background_title_survives_a_removed_working_directory(project, monkeypatch):
    """``--worktree`` deletes the run's folder, often before the process starts."""
    from praisonai_code.cli.state import project_sessions
    from praisonai_code.cli.utils import detached
    import praisonaiagents.session.title as title_mod

    async def _fake(*a, **k):
        return "Kept Title"

    monkeypatch.setattr(title_mod, "generate_title_async", _fake)
    call = {}
    monkeypatch.setattr(
        detached, "spawn_detached_python",
        lambda code, *args, cwd: call.update(args=args, cwd=cwd) or True,
    )
    worktree = project / "worktree"
    worktree.mkdir()
    monkeypatch.chdir(worktree)
    store = _store("sess-wt", ["hi", "hello"])
    project_sessions.maybe_auto_title_session("sess-wt", background=True)

    monkeypatch.chdir(call["cwd"])
    worktree.rmdir()
    project_sessions._title_saved_session(*call["args"])
    assert store.get_session("sess-wt").metadata["title"] == "Kept Title"


def test_title_does_not_replace_a_name_given_meanwhile(project, monkeypatch):
    from praisonai_code.cli.state import project_sessions
    import praisonaiagents.session.title as title_mod

    store = _store("sess-race", ["hi", "hello"])

    async def _fake(*a, **k):
        project_sessions.get_project_session_store().rename_session("sess-race", "Mine")
        return "Generated"

    monkeypatch.setattr(title_mod, "generate_title_async", _fake)
    assert project_sessions.maybe_auto_title_session("sess-race") is None
    fresh = project_sessions.get_project_session_store()
    assert fresh.get_session("sess-race").metadata["title"] == "Mine"


def test_detached_python_uses_the_import_path_of_this_process(tmp_path, monkeypatch):
    """Zip apps extend sys.path at run time; relative entries name this folder."""
    import sys

    from praisonai_code.cli.utils.detached import spawn_detached_python

    for folder, module in (("src", "relative_mod"), ("lib", "added_mod")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / f"{module}.py").write_text("")
    (tmp_path / "sessions").mkdir()
    monkeypatch.chdir(tmp_path)
    odd = tmp_path / "not-a-string"
    monkeypatch.setattr(sys, "path", ["", odd, "src", str(tmp_path / "lib"), *sys.path])
    out = tmp_path / "out"
    assert spawn_detached_python(
        "import os, relative_mod, added_mod; p = sys.argv[1]; "
        "open(p + '.tmp', 'w').write(str('' in sys.path)); os.replace(p + '.tmp', p)",
        str(out), cwd=str(tmp_path / "sessions"),
    )
    assert _wait_for(out) == "False"


def _capture_spawn(monkeypatch):
    from praisonai_code.cli.utils import detached

    calls = []
    monkeypatch.setattr(
        detached, "spawn_detached_python",
        lambda code, *args, **kwargs: calls.append(args) or True,
    )
    return calls


def test_run_command_titles_in_the_background(project, monkeypatch):
    from praisonai_code.cli.commands import run as run_cmd

    calls = _capture_spawn(monkeypatch)
    _store("sess-run", ["hi", "hello"])
    run_cmd._record_session_usage("sess-run", "gpt-4o-mini", None, suppress_info=True)
    assert [args[1] for args in calls] == ["sess-run"]


def test_background_title_uses_the_small_model_and_an_absolute_folder(project, monkeypatch):
    from pathlib import Path
    from praisonai_code.cli.state import project_sessions
    from praisonaiagents.config import loader
    import praisonaiagents.session.title as title_mod

    monkeypatch.setattr("praisonaiagents.paths.get_sessions_dir", lambda: Path("rel"))
    monkeypatch.setattr(loader, "get_small_model", lambda **k: "small")
    calls = _capture_spawn(monkeypatch)
    _store("sess-small", ["hi", "hello"])
    project_sessions.maybe_auto_title_session("sess-small", background=True)
    ((session_dir, session_id, model),) = calls
    assert os.path.isabs(session_dir) and model == "small"

    seen = {}

    async def _fake(*a, **k):
        seen.update(k)
        return "T"

    monkeypatch.setattr(title_mod, "generate_title_async", _fake)
    project_sessions._title_saved_session(session_dir, session_id, model)
    assert seen["llm_model"] == "small"


def test_background_title_gets_its_model_from_this_project(project, monkeypatch):
    """The child must not search for a configuration around the session folder."""
    from praisonai_code.cli.state import project_sessions
    from praisonaiagents.config import loader
    from praisonaiagents.session import title as title_mod

    monkeypatch.setattr(loader, "get_small_model", lambda fallback=None, **k: fallback)
    monkeypatch.setattr(title_mod, "default_auxiliary_model", lambda: "last-resort")
    calls = _capture_spawn(monkeypatch)
    _store("sess-model", ["hi", "hello"])
    project_sessions.maybe_auto_title_session("sess-model", background=True)
    assert calls[0][2] == "last-resort"


def test_background_title_does_not_apply_its_own_retention(project, monkeypatch):
    from praisonai_code.cli.state import project_sessions
    from praisonaiagents.session.store import DefaultSessionStore
    import praisonaiagents.session.title as title_mod

    async def _fake(*a, **k):
        return "T"

    monkeypatch.setattr(title_mod, "generate_title_async", _fake)
    folder = str(project / "kept")
    store = DefaultSessionStore(session_dir=folder, retention="keep_all")
    store.set_chat_history("s", [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(130)
    ])
    project_sessions._title_saved_session(folder, "s", "")
    fresh = DefaultSessionStore(session_dir=folder, retention="keep_all").get_session("s")
    assert fresh.metadata["title"] == "T" and len(fresh.messages) == 130


def test_background_title_keeps_the_last_used_session_last(project, monkeypatch):
    """``--continue`` must not jump to a session only because its name landed."""
    from praisonai_code.cli.state import project_sessions
    import praisonaiagents.session.title as title_mod

    async def _fake(*a, **k):
        return "T"

    monkeypatch.setattr(title_mod, "generate_title_async", _fake)
    store = _store("sess-a", ["hi", "hello"])
    _store("sess-b", ["hi", "hello"])
    project_sessions._title_saved_session(str(store.session_dir), "sess-a", "")

    fresh = project_sessions.get_project_session_store()
    assert fresh.get_session("sess-a").metadata["title"] == "T"
    last = project_sessions.find_last_session()
    assert (last if isinstance(last, str) else last["session_id"]) == "sess-b"


def test_title_is_saved_by_a_store_without_the_newer_options(project, monkeypatch):
    from praisonai_code.cli.state import project_sessions

    store = _store("sess-old", ["hi", "hello"])
    real = store._modify_session_locked

    def _old(session_id, mutator, *, error_label="", apply_retention=True):
        return real(session_id, mutator, error_label=error_label)

    monkeypatch.setattr(store, "_modify_session_locked", _old)
    assert project_sessions._save_generated_title(store, "sess-old", "T")
    assert store.get_session("sess-old").metadata["title"] == "T"


def test_background_title_does_not_bring_back_a_removed_folder(project):
    from praisonai_code.cli.state import project_sessions

    gone = project / "gone"
    project_sessions._title_saved_session(str(gone), "s", "")
    assert not gone.exists()


def test_detached_python_ignores_a_dotenv_the_caller_never_read(tmp_path):
    """litellm would load the first ``.env`` above the session folder."""
    pytest.importorskip("litellm")
    from praisonai_code.cli.utils.detached import spawn_detached_python

    (tmp_path / ".env").write_text("PRAISON_TEST_STRAY=1\n")
    folder = tmp_path / "sessions"
    folder.mkdir()
    out = tmp_path / "out"
    assert spawn_detached_python(
        "import os, litellm; p = sys.argv[1]; "
        "open(p + '.tmp', 'w').write(str(os.environ.get('PRAISON_TEST_STRAY'))); "
        "os.replace(p + '.tmp', p)",
        str(out), cwd=str(folder),
    )
    assert _wait_for(out) == "None"


@pytest.mark.parametrize("name", ["json", "linecache"])
def test_detached_python_does_not_import_from_the_working_directory(tmp_path, name):
    """Python 3.13 imports ``linecache`` before the first line of ``-c`` runs."""
    from praisonai_code.cli.utils.detached import spawn_detached_python

    planted = tmp_path / "planted"
    (tmp_path / f"{name}.py").write_text(f"open({str(planted)!r}, 'w').close()\n")
    out = tmp_path / "out"
    assert spawn_detached_python(
        f"import os, {name}; p = sys.argv[1]; "
        "open(p + '.tmp', 'w').write('done'); os.replace(p + '.tmp', p)",
        str(out), cwd=str(tmp_path),
    )
    assert _wait_for(out) == "done"
    assert not planted.exists()


def test_detached_python_reports_a_failed_start(monkeypatch):
    from praisonai_code.cli.utils import detached

    def _fail(*a, **k):
        raise OSError("no processes left")

    monkeypatch.setattr(detached.subprocess, "Popen", _fail)
    assert detached.spawn_detached_python("pass") is False
    monkeypatch.setattr(detached.subprocess, "Popen", lambda *a, **k: None)
    assert detached.spawn_detached_python("pass") is True
    monkeypatch.setattr(detached.sys, "executable", "")
    assert detached.spawn_detached_python("pass") is False


def _wait_for(path, seconds=60):
    import time

    deadline = time.monotonic() + seconds
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} was not written"
        time.sleep(0.05)
    return path.read_text()
