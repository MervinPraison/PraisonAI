"""``--help`` must work for every command and subcommand the CLI registers.

``audit``, ``permissions`` and ``app`` were plain click commands. Typer 0.26+
runs on its own copy of click, does not recognise the ``Exit`` that plain click
raises, and so printed a traceback and exited 1 for ``--help``, for a bare
group, for a bad option and for a declined prompt.
"""

import pytest
import typer
from typer.core import TyperCommand, TyperGroup
from typer.main import get_command
from typer.testing import CliRunner

from praisonai_code.cli import app as cli_app

cli_app.register_commands()
_ROOT = get_command(cli_app.app)
_NAMES = _ROOT.list_commands(typer.Context(_ROOT))


@pytest.fixture(autouse=True)
def _no_background_update_check(monkeypatch):
    monkeypatch.setenv("PRAISONAI_NO_UPDATE_CHECK", "1")
    # Do not read a .env in or above the folder the tests start in.
    monkeypatch.setattr("praisonai_code.cli.legacy.env_security._env_loaded", True)


def _run(args, **kwargs):
    return CliRunner().invoke(cli_app.app, args, **kwargs)


def _problems(command, path):
    """Yield one line for each command at or under ``path`` whose help is broken."""
    name = " ".join(path)
    if command is None:
        yield f"{name}: did not load"
        return
    # Holds on every Typer version, also those where plain click still works.
    if not isinstance(command, (TyperCommand, TyperGroup)):
        yield f"{name}: plain click command, write it with typer"
    result = _run([*path, "--help"])
    if result.exit_code != 0 or "usage" not in result.output.lower():
        yield f"{name}: exit {result.exit_code}, {result.exception!r}"
    if not isinstance(command, TyperGroup):
        return
    if any(p.param_type_name == "argument" for p in command.params):
        return  # e.g. ``loop``: a word after it may be its own argument
    ctx = typer.Context(command)
    for sub in command.list_commands(ctx):
        yield from _problems(command.get_command(ctx, sub), [*path, sub])


def test_root_help():
    result = _run(["--help"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("name", _NAMES)
def test_help_of_command_and_subcommands(name):
    package = cli_app._missing_package("standardise" if name == "standardize" else name)
    if package:
        pytest.skip(f"{package} is not installed")
    command = _ROOT.get_command(typer.Context(_ROOT), name)
    problems = list(_problems(command, [name]))
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(
    "args,expected",
    [
        (["permissions", "allow"], "Missing argument"),
        (["permissions", "list", "--nope"], "No such option"),
        (["permissions", "import-rules", "/no/such/file"], "does not exist"),
        (["audit", "agent-centric", "--scan", "/no/such/dir"], "does not exist"),
        (["app", "--port", "abc"], "Invalid value"),
        # Empty, as from an unset shell variable: never the current directory.
        (["permissions", "import-rules", ""], "does not exist"),
        (["audit", "agent-centric", "--fix", ""], "does not exist"),
        (["app", "--config", ""], "does not exist"),
    ],
)
def test_usage_errors_are_reported_not_raised(args, expected, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    if cli_app._missing_package(args[0]) or (args[0] == "app" and not cli_app.wrapper_available()):
        pytest.skip("command's package is not installed")
    result = _run(args)
    assert result.exit_code == 2, result.output
    assert expected in result.output


@pytest.mark.parametrize("group", ["permissions", "audit"])
def test_bare_group_shows_its_help(group):
    if cli_app._missing_package(group):
        pytest.skip("command's package is not installed")
    result = _run([group])
    assert "Usage" in result.output
    assert "Traceback" not in result.output
    assert result.exit_code in (0, 2)  # depends on the click version


def test_permissions_reset_needs_a_yes(tmp_path, monkeypatch):
    from praisonai_code.cli.commands import permissions as module

    rules = tmp_path / "rules.json"
    rules.write_text("{}")
    monkeypatch.setattr(module, "get_project_permissions_dir", lambda: str(tmp_path))

    declined = _run(["permissions", "reset"], input="n\n")
    assert declined.exit_code == 1
    assert "Aborted" in declined.output
    assert rules.exists()

    assert _run(["permissions", "reset"], input="y\n").exit_code == 0
    assert not rules.exists()

    rules.write_text("{}")
    assert _run(["permissions", "reset", "--yes"]).exit_code == 0
    assert not rules.exists()
