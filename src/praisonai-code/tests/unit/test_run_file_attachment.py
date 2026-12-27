"""``praisonai run "<prompt>" --file notes.txt`` puts the file before the prompt.

Unlike ``chat`` and ``code``, which warn and go on, ``run`` stops when a file
cannot be used: a one-shot run must not answer about a file the model never saw.
"""

import contextlib
import os
import types

import pytest
import typer
from typer.testing import CliRunner

from praisonai_code.cli.commands import run as run_cmd
from praisonai_code.cli.output.console import OutputMode


class _Output:
    is_json_mode = False
    is_quiet = False

    def __init__(self):
        self.mode = OutputMode.TEXT
        self.errors = []
        self.started = []

    def emit_start(self, message=None, data=None):
        self.started.append(data)

    def print_info(self, message, *a, **k):
        pass

    print_warning = print_success = print_info

    def print_error(self, message, code=None, remediation=None):
        self.errors.append(message)


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    output = _Output()
    monkeypatch.setattr(run_cmd, "get_output_controller", lambda: output)
    monkeypatch.setattr(
        run_cmd, "resolve_config", lambda: (_ for _ in ()).throw(ValueError())
    )
    monkeypatch.setattr("praisonai_code.cli.utils.stdin._stdin_has_data", lambda: False)
    calls = []
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda *a, **k: calls.append("credentials") or "gpt-4o-mini",
    )
    prompts = []
    monkeypatch.setattr(
        run_cmd,
        "_run_prompt",
        lambda prompt, **kw: calls.append("run") or prompts.append(prompt),
    )
    (tmp_path / "notes.txt").write_text("Grüße from the notes", encoding="utf-8")
    return types.SimpleNamespace(output=output, prompts=prompts, calls=calls)


def _invoke(*args, **kwargs):
    app = typer.Typer()
    app.command()(run_cmd.run_main)
    return CliRunner().invoke(app, list(args), **kwargs)


def _attached(*files):
    parts = "\n".join(f'<file path="{name}">\n{text}\n</file>' for name, text in files)
    return f"<attached_files>\n{parts}\n</attached_files>"


NOTES = ("notes.txt", "Grüße from the notes")


def test_the_file_and_the_prompt_reach_the_run(env):
    result = _invoke("Summarise", "--file", "notes.txt")

    assert result.exit_code == 0, (result.output, env.output.errors)
    assert env.prompts == [f"{_attached(NOTES)}\n\nSummarise"]
    # Observers get the prompt, not a copy of the file.
    assert env.output.started[0]["target"] == "Summarise"


def test_two_files_keep_their_order(env, tmp_path):
    (tmp_path / "a.txt").write_text("second", encoding="utf-8")

    result = _invoke("Compare", "--file", "notes.txt", "--file", "a.txt")

    assert result.exit_code == 0, (result.output, env.output.errors)
    assert env.prompts == [f"{_attached(NOTES, ('a.txt', 'second'))}\n\nCompare"]


def test_a_file_alone_is_the_prompt(env):
    result = _invoke("--file", "notes.txt")

    assert result.exit_code == 0, (result.output, env.output.errors)
    assert env.prompts == [_attached(NOTES)]
    assert env.output.started[0]["target"] == "notes.txt"


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="needs /dev/fd")
def test_a_pipe_can_be_attached(env):
    """``--file <(git diff)``: a pipe can be read only once."""
    read_end, write_end = os.pipe()
    try:
        os.write(write_end, b"diff text")
        os.close(write_end)
        name = f"/dev/fd/{read_end}"
        result = _invoke("Review", "--file", name)
    finally:
        os.close(read_end)

    assert result.exit_code == 0, (result.output, env.output.errors)
    assert env.prompts == [f"{_attached((name, 'diff text'))}\n\nReview"]


def test_piped_input_stays_with_the_prompt(env, monkeypatch):
    monkeypatch.setattr("praisonai_code.cli.utils.stdin._stdin_has_data", lambda: True)

    result = _invoke("Summarise", "--file", "notes.txt", input="piped body")

    assert result.exit_code == 0, (result.output, env.output.errors)
    assert env.prompts == [f"{_attached(NOTES)}\n\nSummarise\npiped body"]


def test_stream_approval_gets_the_file_too(env):
    """Its stdin is reserved for replies, which must not skip the attachment."""
    result = _invoke("Summarise", "--file", "notes.txt", "--approval", "stream")

    assert result.exit_code == 0, (result.output, env.output.errors)
    assert env.prompts == [f"{_attached(NOTES)}\n\nSummarise"]


def test_the_worktree_is_named_after_the_prompt(env, monkeypatch):
    names = []

    @contextlib.contextmanager
    def isolation(enabled, name, *, keep=False):
        names.append(name)
        yield None

    monkeypatch.setattr(run_cmd, "_worktree_isolation", isolation)

    result = _invoke("Summarise", "--file", "notes.txt", "--worktree")

    assert result.exit_code == 0, (result.output, env.output.errors)
    assert names == ["Summarise"]
    assert env.prompts == [f"{_attached(NOTES)}\n\nSummarise"]


@pytest.mark.parametrize("extra", [["--interactive"], ["--pick"], ["--attach", "s1"], ["--continue"]])
def test_the_file_is_not_dropped_with_session_options(env, extra):
    result = _invoke("Summarise", "--file", "notes.txt", *extra)

    assert result.exit_code == 0, (result.output, env.output.errors)
    assert env.prompts == [f"{_attached(NOTES)}\n\nSummarise"]


def test_a_yaml_file_alone_is_no_prompt(env, tmp_path):
    (tmp_path / "agents.yaml").write_text("roles: {}\n", encoding="utf-8")

    result = _invoke("--file", "agents.yaml")

    assert result.exit_code == 1, result.output
    assert env.calls == []
    assert "praisonai run agents.yaml" in env.output.errors[0]

    result = _invoke("Check this", "--file", "agents.yaml")

    assert result.exit_code == 0, (result.output, env.output.errors)
    assert env.prompts == [f"{_attached(('agents.yaml', 'roles: {}' + chr(10)))}\n\nCheck this"]


def test_the_wrapper_learns_which_text_came_from_the_file(env, monkeypatch):
    """It reads ``@file:`` in the prompt, which must not include the text of the file."""
    given = {}
    monkeypatch.setattr(run_cmd, "_run_prompt", lambda prompt, **kw: given.update(kw, prompt=prompt))

    assert _invoke("Summarise", "--file", "notes.txt").exit_code == 0
    assert given["attached_text"] == _attached(NOTES)
    assert given["prompt"].startswith(given["attached_text"])

    assert _invoke("Summarise").exit_code == 0
    assert given["attached_text"] is None


def test_short_f_is_still_the_framework(env):
    result = _invoke("Summarise", "-f", "praisonai")

    assert result.exit_code == 0, (result.output, env.output.errors)
    assert env.prompts == ["Summarise"]
    assert env.output.started[0]["framework"] == "praisonai"


@pytest.mark.parametrize(
    "name, content, message",
    [
        ("missing.txt", None, "file not found"),
        ("folder", "dir", "cannot read the file"),
        ("empty.txt", b" \n", "the file is empty"),
        ("binary.txt", b"\xff\xfe\x00", "cannot read the file"),
    ],
)
def test_an_unusable_file_stops_before_any_call(env, tmp_path, name, content, message):
    if content == "dir":
        (tmp_path / name).mkdir()
    elif content is not None:
        (tmp_path / name).write_bytes(content)

    result = _invoke("Summarise", "--file", "notes.txt", "--file", name)

    assert result.exit_code == 1, result.output
    assert env.calls == []
    assert len(env.output.errors) == 1
    assert name in env.output.errors[0] and message in env.output.errors[0]


@pytest.mark.parametrize(
    "args",
    [
        ["agents.yaml"],
        ["hi", "--agent", "researcher"],
        ["hi", "--command", "summarize"],
        ["--resume", "last"],
        ["--restore", "last"],
        ["--revert", "last"],
    ],
)
def test_file_is_refused_outside_a_direct_prompt(env, monkeypatch, tmp_path, args):
    for name in ("_restore_checkpoint", "_revert_checkpoint"):
        monkeypatch.setattr(run_cmd, name, lambda *a, **k: env.calls.append("rewind"))
    (tmp_path / "agents.yaml").write_text("roles: {}\n", encoding="utf-8")

    result = _invoke(*args, "--file", "notes.txt")

    assert result.exit_code == 1, result.output
    assert env.calls == []
    assert env.output.errors and "--file is only supported" in env.output.errors[0]


@pytest.mark.parametrize("extra", [[], ["--no-save"], ["--file", "notes.txt"]])
@pytest.mark.parametrize("mode", ["jsno", "jsonl", "editor", ""])
def test_an_unknown_output_mode_is_refused_with_a_file(env, mode, extra):
    result = _invoke("Summarise", "--file", "notes.txt", "--output", mode, *extra)

    assert result.exit_code == 2, result.output
    assert env.calls == []


@pytest.mark.parametrize(
    "mode", ["actions", "json", "plain", "silent", "stream", "stream-json", "text", "verbose"]
)
def test_every_known_output_mode_runs_with_a_file(env, mode):
    result = _invoke("Summarise", "--file", "notes.txt", "--output", mode)

    assert result.exit_code == 0, (result.output, env.output.errors)
    assert env.prompts == [f"{_attached(NOTES)}\n\nSummarise"]


def test_an_unknown_output_mode_without_a_file_is_unchanged(env):
    result = _invoke("Summarise", "--output", "jsno")

    assert result.exit_code == 0, (result.output, env.output.errors)
    assert env.prompts == ["Summarise"]
