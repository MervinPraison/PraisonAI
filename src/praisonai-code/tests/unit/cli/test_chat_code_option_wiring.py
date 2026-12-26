"""Options `chat` and `code` accept must reach the runtime, or be declared unwired.

`praisonai chat --file README.md` and `praisonai code "fix it" --file main.py`
are the commands' *own* docstring examples, and both parsed the attachment and
threw it away. `praisonai chat --continue` started a brand-new session with a
fresh uuid. `praisonai code --no-autonomy` was the only way to turn
auto-delegation off, and it did nothing.

These tests drive the real command bodies with the TUI stubbed, and assert on
the config and prompt that actually reach it.
"""

import ast
import asyncio
import io
import threading
import time
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

import praisonai_code.cli.commands.chat as chat_module
import praisonai_code.cli.commands.code as code_module
from praisonai_code.cli.interactive.async_tui import AsyncTUI


class _CapturingTUI:
    """Records the config and prompt the command dispatched with."""

    last_config = None
    last_prompt = None
    execution_failed = False

    def __init__(self, config=None, *args, **kwargs):
        type(self).last_config = config

    def run_single(self, prompt):
        type(self).last_prompt = prompt
        return ""

    def run(self):
        type(self).last_prompt = None
        return None


@pytest.fixture
def tui(monkeypatch):
    _CapturingTUI.last_config = None
    _CapturingTUI.last_prompt = None
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda model=None, interactive=True: model,
    )
    monkeypatch.setattr(
        "praisonai_code.cli.interactive.async_tui.AsyncTUI", _CapturingTUI
    )
    # `code` only takes the resident-TUI path when the wrapper is absent.
    monkeypatch.setattr(
        "praisonai_code._wrapper_bridge.wrapper_available", lambda: False
    )
    return _CapturingTUI


def _invoke(fn, args):
    app = typer.Typer()
    app.command()(fn)
    return CliRunner().invoke(app, args)


# --------------------------------------------------------------------------
# --file / -f
# --------------------------------------------------------------------------

def test_chat_file_attachment_reaches_the_prompt(tmp_path, tui):
    doc = tmp_path / "notes.md"
    doc.write_text("the launch code is hunter2")

    result = _invoke(chat_module.chat_main, ["Summarise this", "--file", str(doc)])

    assert result.exit_code == 0, result.output
    assert tui.last_prompt is not None, "chat never dispatched a prompt"
    assert "the launch code is hunter2" in tui.last_prompt
    assert "Summarise this" in tui.last_prompt


def test_code_file_attachment_reaches_the_prompt(tmp_path, tui):
    doc = tmp_path / "main.py"
    doc.write_text("def broken():\n    return 1 / 0\n")

    result = _invoke(code_module.code_main, ["Fix the bug", "--file", str(doc)])

    assert result.exit_code == 0, result.output
    assert tui.last_prompt is not None
    assert "return 1 / 0" in tui.last_prompt


def test_attachment_without_a_prompt_still_reaches_the_model(tmp_path, tui):
    doc = tmp_path / "notes.md"
    doc.write_text("read me")
    _invoke(chat_module.chat_main, ["--file", str(doc)])
    # No prompt means the interactive path, which never calls run_single --
    # the point here is only that the command accepts it and does not crash.
    assert tui.last_config is not None


def test_a_missing_attachment_does_not_abort_the_run(tmp_path, tui):
    result = _invoke(
        chat_module.chat_main, ["hi", "--file", str(tmp_path / "nope.md")]
    )
    assert result.exit_code == 0, result.output
    assert tui.last_prompt == "hi"


def test_profiled_chat_still_receives_the_attachment(tmp_path, tui, monkeypatch):
    """`--profile` returns before the TUI path, so it must get --file too.

    The profiling branch dispatched to `_run_profiled_chat` before attachments
    were resolved, so `praisonai chat "..." --file notes.md --profile` silently
    sent only the bare prompt to the model.
    """
    captured = {}

    def _fake_profiled(prompt, model=None, verbose=False, profile_deep=False, **kwargs):
        captured["prompt"] = prompt

    monkeypatch.setattr(chat_module, "_run_profiled_chat", _fake_profiled)

    doc = tmp_path / "notes.md"
    doc.write_text("the launch code is hunter2")

    result = _invoke(
        chat_module.chat_main, ["Summarise this", "--file", str(doc), "--profile"]
    )

    assert result.exit_code == 0, result.output
    assert "the launch code is hunter2" in captured.get("prompt", ""), (
        "profiling dropped the --file attachment"
    )


# --------------------------------------------------------------------------
# --continue
# --------------------------------------------------------------------------

@pytest.fixture
def sessions(tmp_path, monkeypatch):
    """Isolate BOTH session stores `--continue` consults.

    It prefers the canonical project store (``find_last_session``) and falls
    back to the flat unified store. Stubbing only the latter left these tests
    reading the developer's real ``~/.praisonai`` -- they passed or failed
    depending on whose machine ran them, and asserted against a live session id.

    Returns a setter so a test states the last session id it wants, rather than
    inheriting whatever happens to be on disk.
    """
    from praisonai_code.cli.session import UnifiedSessionStore
    import praisonai_code.cli.session as session_pkg
    import praisonai_code.cli.state.project_sessions as project_sessions

    store = UnifiedSessionStore(session_dir=tmp_path / "sessions")
    monkeypatch.setattr(session_pkg, "get_session_store", lambda: store)

    def set_last(session_id):
        monkeypatch.setattr(
            project_sessions, "find_last_session",
            lambda *a, **k: session_id, raising=False,
        )
        if session_id:
            store.get_or_create(session_id)

    set_last(None)          # default: no history anywhere
    return set_last


def test_chat_continue_resumes_the_last_session(tui, sessions):
    sessions("earlier-one")

    _invoke(chat_module.chat_main, ["hi", "--continue"])

    assert tui.last_config.session_id == "earlier-one", (
        "--continue started a brand-new session instead of resuming"
    )


def test_continue_falls_back_to_the_unified_store(tui, sessions, tmp_path,
                                                  monkeypatch):
    """The project store is preferred, but must not be the only one tried."""
    from praisonai_code.cli.session import UnifiedSessionStore
    import praisonai_code.cli.session as session_pkg
    import praisonai_code.cli.state.project_sessions as project_sessions

    store = UnifiedSessionStore(session_dir=tmp_path / "unified")
    store.get_or_create("only-in-unified")
    monkeypatch.setattr(session_pkg, "get_session_store", lambda: store)
    monkeypatch.setattr(project_sessions, "find_last_session",
                        lambda *a, **k: None, raising=False)

    _invoke(chat_module.chat_main, ["hi", "--continue"])

    assert tui.last_config.session_id == "only-in-unified"


def test_project_store_wins_over_the_unified_fallback(tui, tmp_path, monkeypatch):
    """Both stores hold a session -- the canonical project one must be chosen.

    The fallback exists only for when the project index is empty; if the order
    ever reversed, ``--continue`` would resume the wrong conversation. Distinct
    ids in each store make that regression fail here instead of silently passing.
    """
    from praisonai_code.cli.session import UnifiedSessionStore
    import praisonai_code.cli.session as session_pkg
    import praisonai_code.cli.state.project_sessions as project_sessions

    store = UnifiedSessionStore(session_dir=tmp_path / "unified")
    store.get_or_create("from-unified")
    monkeypatch.setattr(session_pkg, "get_session_store", lambda: store)
    monkeypatch.setattr(project_sessions, "find_last_session",
                        lambda *a, **k: "from-project", raising=False)

    _invoke(chat_module.chat_main, ["hi", "--continue"])

    assert tui.last_config.session_id == "from-project", (
        "--continue resumed the unified fallback while the project store had one"
    )


def test_an_explicit_session_beats_continue(tui, sessions):
    sessions("earlier-one")

    _invoke(chat_module.chat_main, ["hi", "--continue", "--session", "chosen"])

    assert tui.last_config.session_id == "chosen"


def test_continue_with_no_history_says_so_and_carries_on(tui, sessions):
    result = _invoke(chat_module.chat_main, ["hi", "--continue"])

    assert result.exit_code == 0
    assert "No previous session" in result.output


# --------------------------------------------------------------------------
# --no-acp / --no-lsp / --no-autonomy
# --------------------------------------------------------------------------

def test_chat_no_acp_and_no_lsp_reach_the_tui(tui):
    _invoke(chat_module.chat_main, ["hi", "--no-acp", "--no-lsp"])
    assert tui.last_config.enable_acp is False
    assert tui.last_config.enable_lsp is False


def test_chat_acp_and_lsp_default_to_on(tui):
    _invoke(chat_module.chat_main, ["hi"])
    assert tui.last_config.enable_acp is True
    assert tui.last_config.enable_lsp is True


def test_code_no_autonomy_reaches_the_tui(tui):
    _invoke(code_module.code_main, ["hi", "--no-autonomy"])
    assert tui.last_config.autonomy_mode is False, (
        "--no-autonomy was accepted and dropped; auto-delegation stayed on"
    )


def test_code_autonomy_defaults_to_on(tui):
    _invoke(code_module.code_main, ["hi"])
    assert tui.last_config.autonomy_mode is True


# --------------------------------------------------------------------------
# The pin
# --------------------------------------------------------------------------

def _unread_params(module, func_name, exempt=frozenset({"ctx", "pure"})):
    """Parameters the function declares and never loads in its body.

    ``pure``/``--no-plugins`` is consumed by the @scopes_no_plugins decorator,
    so it is wired despite not appearing in the body.
    """
    tree = ast.parse(Path(module.__file__).read_text())
    fn = next(
        n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and n.name == func_name
    )
    a = fn.args
    params = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
    read = {
        n.id for stmt in fn.body for n in ast.walk(stmt)
        if isinstance(n, ast.Name)
    }
    return [p for p in params if p not in read and p not in exempt]


def test_code_declares_no_option_it_ignores():
    """`code` has no unwired-option warning, so it must have none to warn about."""
    assert _unread_params(code_module, "code_main") == []


# --------------------------------------------------------------------------
# --approval
# --------------------------------------------------------------------------

@pytest.fixture
def approval_registry(monkeypatch, tmp_path):
    from praisonaiagents.approval import get_approval_registry

    # Before a backend is made: it loads the saved permissions of the user and the project.
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    registry = get_approval_registry()
    before = registry._configured_backend()  # get_backend() makes one where none is set
    registry.set_backend(None)
    yield registry
    registry.set_backend(before)


def _tui_of(config, monkeypatch, tmp_path, tools=()):
    from praisonaiagents import Agent

    monkeypatch.setenv("OPENAI_API_KEY", "not-needed")
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda *_a: False))
    tui = AsyncTUI(config=config)
    monkeypatch.setattr(tui, "_load_tools", lambda: list(tools))
    return tui


@pytest.mark.parametrize("mode", ["console", "plan", "accept-edits", "bypass", "auto"])
def test_chat_approval_reaches_the_agent(mode, tui, approval_registry, monkeypatch, tmp_path):
    result = _invoke(chat_module.chat_main, ["hi", "--approval", mode])

    assert result.exit_code == 0, result.output
    backend = approval_registry.get_backend()
    real_tui = _tui_of(tui.last_config, monkeypatch, tmp_path)
    assert real_tui._get_agent()._approval_backend is backend
    # A review does not take over what the session may do.
    assert real_tui._get_agent(read_only=True)._approval_backend is None


@pytest.mark.parametrize("args", [[], ["--approval", "none"]])
def test_chat_without_a_backend_keeps_the_default_approval(args, tui, approval_registry, monkeypatch, tmp_path):
    result = _invoke(chat_module.chat_main, ["hi", *args])

    assert result.exit_code == 0, result.output
    assert tui.last_config.approval is None
    assert _tui_of(tui.last_config, monkeypatch, tmp_path)._get_agent()._approval_backend is None


@pytest.mark.parametrize("mode, runs", [
    ("none", False), ("console", False), ("plan", False), ("accept-edits", False), ("bypass", True), ("auto", True),
])
def test_chat_approval_decides_about_a_command(mode, runs, tui, approval_registry, monkeypatch, tmp_path):
    ran = []

    def execute_command(command: str) -> str:
        """Run a command."""
        ran.append(command)
        return "ran"

    _invoke(chat_module.chat_main, ["hi", "--approval", mode])
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    real_tui = _tui_of(tui.last_config, monkeypatch, tmp_path, [execute_command])

    def call():
        ran.clear()
        real_tui._get_agent().execute_tool("execute_command", {"command": "echo hi"})
        return bool(ran)

    assert call() is runs
    if mode == "bypass":
        real_tui._handle_command("/plan off")  # nothing to leave
        assert call() is True
        real_tui._handle_command("/plan")
        assert call() is False
        real_tui._handle_command("/plan off")
        assert call() is True


def test_chat_approval_does_not_wait_or_hide(tui, approval_registry, tmp_path):
    """A silent stdin is no answer, and "always allow" counts for the workspace."""
    result = _invoke(chat_module.chat_main, ["hi", "--approval", "console", "--workspace", str(tmp_path)])

    assert result.exit_code == 0, result.output
    backend = tui.last_config.approval
    assert (backend.ready_answers_only, backend.project_dir) == (True, str(tmp_path))


@pytest.mark.parametrize("mode, available", [("auto", False), ("agent", False), ("http", False), ("stream", True)])
def test_chat_plan_sends_no_task_that_it_cannot_keep_read_only(
        mode, available, tui, approval_registry, monkeypatch, tmp_path):
    if mode == "http":
        pytest.importorskip("praisonai_bot")
    monkeypatch.setenv("OPENAI_API_KEY", "not-needed")
    result = _invoke(chat_module.chat_main, ["hi", "--approval", mode])
    assert result.exit_code == 0, result.output
    real_tui = _tui_of(tui.last_config, monkeypatch, tmp_path)
    sent = []
    monkeypatch.setattr(real_tui, "_queue_or_execute", sent.append)

    real_tui._handle_command("/plan tidy up")

    assert (bool(sent), real_tui.config.plan_mode) == (available, available)
    assert ("not available" in real_tui.messages[-1].content) is not available


def test_a_deny_rule_of_the_user_wins_over_approval_bypass(tui, approval_registry, monkeypatch, tmp_path):
    from praisonai_code.cli.features._approval_bridge import apply_user_permissions
    from praisonaiagents.permissions.manager import set_user_permissions

    ran = []

    def execute_command(command: str) -> str:
        """Run a command."""
        ran.append(command)
        return "ran"

    (tmp_path / "config.yaml").write_text('permissions:\n  "bash:touch *": deny\n')
    monkeypatch.setenv("PRAISONAI_CONFIG", str(tmp_path / "config.yaml"))
    before = set_user_permissions(None)
    try:
        apply_user_permissions()  # as the app does before each command
        _invoke(chat_module.chat_main, ["hi", "--approval", "bypass"])
        agent = _tui_of(tui.last_config, monkeypatch, tmp_path, [execute_command])._get_agent()
        for command in ("touch x", "echo hi"):
            agent.execute_tool("execute_command", {"command": command})
    finally:
        set_user_permissions(before)
    assert ran == ["echo hi"]


def test_the_chat_screen_leaves_the_keys_to_the_question(monkeypatch, tmp_path):
    """Else the answer lands in the chat box, and the tool call waits for ever."""
    pytest.importorskip("prompt_toolkit")
    from praisonai_code.cli.approval_backend import InteractiveCLIApprovalBackend
    from praisonaiagents.approval import ApprovalRequest
    from prompt_toolkit import Application
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.output import DummyOutput

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    backend = InteractiveCLIApprovalBackend(str(tmp_path))
    taken, during, approved, kb = [], [], [], KeyBindings()
    kb.add("a")(lambda event: taken.append("a"))

    with create_pipe_input() as keys:
        app = Application(input=keys, output=DummyOutput(), key_bindings=kb)

        def prompt_user(request):
            keys.send_text("a")
            time.sleep(0.3)
            during.extend(taken)
            return (True, False, "command", None)

        def turn():
            request = ApprovalRequest(tool_name="execute_command", arguments={"command": "ls"}, risk_level="high")
            try:
                approved.append(asyncio.run(backend.request_approval(request)).approved)
            finally:
                app.loop.call_soon_threadsafe(app.exit)

        monkeypatch.setattr(backend, "_prompt_user", prompt_user)
        app.run(pre_run=lambda: threading.Thread(target=turn, daemon=True).start())

    assert (approved, during) == ([True], [])
