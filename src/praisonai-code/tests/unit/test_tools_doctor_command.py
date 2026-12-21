"""Typer `praisonai tools doctor` and single-probe behaviour."""

import json
from unittest import mock

from typer.testing import CliRunner

from praisonai_code.cli.commands import tools as tools_cmd

runner = CliRunner()


def test_tools_doctor_typer_runs_human():
    with mock.patch("praisonai.templates.tools_doctor.ToolsDoctor") as Doctor:
        inst = Doctor.return_value
        inst.diagnose.return_value = {
            "praisonai_tools_installed": True,
            "praisonaiagents_installed": True,
            "builtin_tools": [],
            "praisonai_tools_available": [],
            "custom_tools_dirs": [],
            "tool_dependencies": {},
            "issues": [],
        }
        inst.diagnose_human.return_value = "PraisonAI Tools Doctor"
        result = runner.invoke(tools_cmd.app, ["doctor"])

    assert result.exit_code == 0, result.output
    inst.diagnose.assert_called_once()
    inst.diagnose_human.assert_called_once()
    assert "PraisonAI Tools Doctor" in result.output


def test_tools_doctor_typer_json_flag():
    payload = {"praisonai_tools_installed": True, "issues": []}
    with mock.patch("praisonai.templates.tools_doctor.ToolsDoctor") as Doctor:
        inst = Doctor.return_value
        inst.diagnose.return_value = payload
        inst.diagnose_json.return_value = json.dumps(payload)
        result = runner.invoke(tools_cmd.app, ["doctor", "--json"])

    assert result.exit_code == 0, result.output
    inst.diagnose.assert_called_once()
    inst.diagnose_json.assert_called_once_with(payload)
    assert "praisonai_tools_installed" in result.output


def test_tools_doctor_help_lists_command():
    result = runner.invoke(tools_cmd.app, ["--help"])
    assert result.exit_code == 0, result.output
    assert "doctor" in result.output
