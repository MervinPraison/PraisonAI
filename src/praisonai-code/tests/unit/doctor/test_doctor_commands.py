"""Every check of ``DoctorHandler`` can be started from ``praisonai doctor``.

``doctor db``, ``doctor ci`` and ``doctor --only ...`` were refused. ``doctor
docker`` and three more were offered, printed a usage error and exited 0.
"""

import json

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands import doctor
from praisonai_code.cli.features.doctor.handler import DoctorHandler


def _doctor(*args, code=0):
    result = CliRunner().invoke(doctor.app, list(args))
    assert result.exit_code == code, result.output
    return result.output


def _checks(*args):
    """The IDs of the checks that ran."""
    output = CliRunner().invoke(doctor.app, [*args, "--json"]).output
    return {check["id"] for check in json.loads(output[output.index("{"):])["results"]}


@pytest.fixture
def calls(monkeypatch):
    calls = []
    monkeypatch.setattr(doctor, "_run_doctor", lambda args: calls.append(args) or 0)
    return calls


def test_every_check_of_the_handler_is_a_command():
    assert set(DoctorHandler().get_actions()) <= {command.name for command in doctor.app.registered_commands}


@pytest.mark.parametrize("name", doctor._CHECKS)
def test_the_handler_knows_every_command(name):
    arguments = doctor._CHECKS[name][0]
    assert DoctorHandler()._parse_args(arguments)
    if arguments[0] == "--only":
        for check in arguments[1].split(","):
            assert check in _doctor("--list-checks")


@pytest.mark.parametrize("args, passed", [
    (["db", "--provider", "postgresql", "--deep"], ["db", "--provider", "postgresql", "--deep"]),
    (["env", "--show-keys", "--require", "A,B"], ["env", "--show-keys", "--require", "A,B"]),
    (["--only", "python_version", "--quiet"], ["--only", "python_version", "--quiet"]),
    (["--skip", "a", "--format", "json", "-o", "f"], ["--skip", "a", "--output", "f", "--format", "json"]),
    (["--list-checks"], ["--list-checks"]),
])
def test_options_are_passed_on(args, passed, calls):
    _doctor(*args)
    assert calls == [passed]


@pytest.mark.parametrize("option", [
    ["--only", "python_version"], ["--list-checks"], ["--quiet"], ["--no-color"], ["--json"], ["--strict"], ["--deep"],
])
def test_an_option_before_a_command_is_refused(option, calls):
    assert "after the name" in _doctor(*option, "env", code=2)
    assert calls == []


def test_only_runs_the_named_checks():
    assert _checks("--only", "python_version, os_info") == {"python_version", "os_info"}
    assert _checks("env", "--only", "python_version") == {"python_version"}
    assert _checks("docker") == {"docker_available"}
    assert "skills_capabilities" in _checks("skills", "--requirements")


@pytest.mark.parametrize("args", [["--only", "no_such_check"], ["--skip", "no_such_check"], ["env", "--bogus"]])
def test_wrong_arguments_fail(args):
    _doctor(*args, code=2)


def test_help_of_a_check_lists_its_options():
    assert DoctorHandler().execute("db", ["--help"]) == 0
    _doctor("db", "--help")
