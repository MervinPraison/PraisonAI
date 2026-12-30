"""Commands of ``endpoints``, ``registry`` and ``package`` reach their handler.

The handlers knew more commands and options than the command groups in front of
them, so ``praisonai endpoints health`` ended with "No such command", and
``praisonai package install`` with "Unknown command: install".
"""

import re

import pytest
import typer
from typer.testing import CliRunner

from praisonai_code.cli.commands import endpoints, package, registry
from praisonai_code.cli.commands._forward import forward_commands

GROUPS = {
    "endpoints": (endpoints, "EndpointsHandler"),
    "registry": (registry, "RegistryHandler"),
    "package": (package, "PackageHandler"),
}


def _handler(group):
    if group != "package":
        pytest.importorskip("praisonai")
    module = pytest.importorskip(f"praisonai_code.cli.features.{group}")
    return getattr(module, GROUPS[group][1])


@pytest.mark.parametrize("group", GROUPS)
def test_every_handler_command_is_registered(group):
    offered = {name[4:] for name in dir(_handler(group)) if name.startswith("cmd_")}
    registered = {command.name for command in GROUPS[group][0].app.registered_commands}
    assert offered <= registered


@pytest.mark.parametrize("group", GROUPS)
def test_the_handler_knows_every_command_and_option(group, monkeypatch):
    class Parsed(Exception):
        pass

    def parse(self, args, spec):
        raise Parsed(spec)

    handler = _handler(group)
    monkeypatch.setattr(handler, "_parse_args", parse)
    for name, _, _, options in GROUPS[group][0].COMMANDS:
        with pytest.raises(Parsed) as parsed:
            handler().handle([name] if name != "index" else [name, "show"])
        spec = parsed.value.args[0]
        shorts = {entry.get("short") for entry in spec.values()}
        for option, value in options.items():
            key = option.lstrip("-").replace("-", "_")
            assert option in shorts or key in spec, f"{group} {name} {option}"
            if key in spec:
                assert bool(value) != bool(spec[key].get("flag")), f"{group} {name} {option}"


@pytest.mark.parametrize("command", ["install", "uninstall"])
def test_package_install_reaches_pip(command, monkeypatch):
    handler = _handler("package")
    calls = []
    monkeypatch.setattr(handler, "_run_pip", lambda self, args, *a, **k: calls.append(args) or (0, "", ""))
    result = CliRunner().invoke(package.app, [command, "one", "two"])
    assert result.exit_code == 0, result.output
    assert calls[0][0] == command and calls[0][-2:] == ["one", "two"]


def _forwarded(args):
    app, calls = typer.Typer(), []
    app.callback()(lambda: None)
    forward_commands(app, calls.append, (("go", "NAME", "Go.", {"--url": "URL", "-u": "URL", "--json": ""}),))
    return CliRunner().invoke(app, ["go", *args]), calls


@pytest.mark.parametrize("args, passed", [
    ([], ["go"]),
    (["a", "--url", "x", "--json"], ["go", "a", "--url", "x", "--json"]),
    (["--url=x=y", "a"], ["go", "--url", "x=y", "a"]),
    (["-u", "-1"], ["go", "-u", "-1"]),
    (["--url", "-0.5"], ["go", "--url", "-0.5"]),
    (["--url=-x"], ["go", "--url", "-x"]),
    (["--url=--json"], ["go", "--url", "--json"]),
])
def test_arguments_are_passed_on(args, passed):
    result, calls = _forwarded(args)
    assert result.exit_code == 0, result.output
    assert calls == [passed]


@pytest.mark.parametrize("args", [
    ["--ulr", "x"], ["-x"], ["--url"], ["--url", "--json"], ["--url", "--jsno"], ["--json=false"], ["--json="],
])
def test_a_wrong_option_is_refused(args):
    result, calls = _forwarded(args)
    assert result.exit_code == 2
    assert calls == []


def test_help_lists_the_options():
    result = CliRunner().invoke(endpoints.app, ["invoke", "--help"], env={"COLUMNS": "400"})
    assert result.exit_code == 0
    # GitHub Actions gets colours, which stand between the option and its value.
    assert "--input-json JSON" in re.sub(r"\x1b\[[0-9;]*m", "", result.output)
