"""`praisonai validate FILE` works, and accepts what a run accepts."""

import json

import pytest
from typer.testing import CliRunner

from praisonai.cli.commands.validate import app

SHORT = """
agents:
  news_writer:
    instructions: Say hi
"""
LONG = """
roles:
  writer:
    role: Writer
    goal: Write
    backstory: You write.
"""


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PRAISONAI_VALIDATE_STRICT", raising=False)
    (tmp_path / "agents.yaml").write_text(LONG)
    return tmp_path


def _run(*args):
    return CliRunner().invoke(app, list(args))


@pytest.mark.parametrize("args", [
    ["agents.yaml"],
    ["agents.yaml", "--strict"],
    ["--strict", "agents.yaml"],
    ["validate", "agents.yaml"],
])
def test_file_is_the_first_word(args):
    result = _run(*args)
    assert result.exit_code == 0, result.output
    assert "Configuration is valid" in result.output


def test_json_output():
    result = _run("agents.yaml", "--strict", "--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {
        "file": "agents.yaml", "valid": True, "errors": [], "warnings": [], "strict_mode": True,
    }


def test_missing_file_is_named():
    result = _run("nothere.yaml")
    assert result.exit_code == 1
    assert "File not found: nothere.yaml" in result.output


def test_the_other_commands_and_the_help_still_work():
    assert "Valid files: 1" in _run("check", ".").output
    assert "agents" in json.loads(_run("schema", "--agents").output)["properties"]
    help_text = _run("--help")
    assert help_text.exit_code == 0
    assert "praisonai validate FILE" in help_text.output and "check" in help_text.output


@pytest.mark.parametrize("text", [
    SHORT,
    "agents:\n  - name: writer\n    instructions: Say hi\n",
    "agents:\n  writer:\n    role: Writer\n",
])
def test_short_agents_are_valid_as_for_a_run(folder, text):
    from praisonai.agents_generator import AgentsGenerator

    (folder / "agents.yaml").write_text(text)
    result = _run("agents.yaml")
    assert result.exit_code == 0, result.output

    generator = AgentsGenerator("agents.yaml", "praisonai", [{"model": "gpt-6-luna"}])
    generator._prepare_for_run(generator._load_config())  # raises when the run refuses the file


@pytest.mark.parametrize("text, message", [
    ("roles:\n  writer:\n    instructions: Say hi\n", "roles.writer.role"),
    ("agents:\n  writer: just text\n", "agents.writer"),
    (SHORT + "tasks:\n  - description: Say hi\n    agent: nobody\n", "undefined agent 'nobody'"),
])
def test_wrong_files_still_fail(folder, text, message):
    (folder / "agents.yaml").write_text(text)
    result = _run("agents.yaml", "--json")
    assert result.exit_code == 1
    assert message in " ".join(json.loads(result.output)["errors"])


def test_strict_from_the_environment(folder, monkeypatch):
    (folder / "agents.yaml").write_text(LONG + "colour: blue\n")
    assert _run("agents.yaml").exit_code == 0
    monkeypatch.setenv("PRAISONAI_VALIDATE_STRICT", "true")
    assert _run("agents.yaml").exit_code == 1
    assert _run("check", ".").exit_code == 1


def test_check_with_json(folder):
    (folder / "broken.yaml").write_text("roles:\n  a:\n    role: A\n")
    result = _run("check", ".", "--strict", "--json")
    assert result.exit_code == 1
    output = json.loads(result.output)
    assert output["valid"] is False
    assert [(entry["file"], entry["valid"]) for entry in output["files"]] == [
        ("agents.yaml", True), ("broken.yaml", False),
    ]
    missing = _run("check", "nowhere", "--json")
    assert missing.exit_code == 1
    assert json.loads(missing.output)["errors"] == ["Directory not found: nowhere"]


DUPLICATES = "agents:\n  - name: writer\n    instructions: Say hi\n  - name: writer\n    instructions: Say bye\n"


def test_a_name_used_twice(folder):
    (folder / "agents.yaml").write_text(DUPLICATES)
    result = _run("agents.yaml", "--json")
    assert result.exit_code == 0, result.output
    assert "Duplicate agent name(s): writer" in json.loads(result.output)["warnings"][0]
    result = _run("agents.yaml", "--strict", "--json")
    assert result.exit_code == 1
    assert "Duplicate agent name(s): writer" in json.loads(result.output)["errors"][0]


def test_a_name_that_is_no_text_is_reported(folder):
    (folder / "agents.yaml").write_text("agents:\n  - name: [writer]\n    instructions: Say hi\n")
    result = _run("agents.yaml", "--json")
    assert result.exit_code == 1
    assert "agents.0.name" in json.loads(result.output)["errors"][0]
