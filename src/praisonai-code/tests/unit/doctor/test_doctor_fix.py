"""``praisonai doctor fix`` leaves working files alone and removes its own old notes."""

import pytest
import yaml

from praisonai_code.cli.features.doctor.handler import DoctorHandler

WORKING = """# my team
framework: praisonai
topic: x
roles:
  writer:  # the writer
    role: Writer
    goal: write
    backstory: x
    llm: gpt-6-luna
    cli_backend: codex-cli
"""

# What ``doctor fix --execute`` wrote up to 4.11.0.
LEFTOVER = """framework: praisonai
migration_info:
  cli_backend_migration: Agent-level cli_backend deprecated. Consider model-scoped
    runtime configuration.
  migrated_by: praisonai doctor fix
roles:
  writer:
    _migration_note: cli_backend is deprecated when model is specified. Consider model-scoped
      runtime.
    backstory: x
    cli_backend: codex-cli
    llm: gpt-6-luna
    role: Writer
topic: x
"""
CLEANED = """framework: praisonai
roles:
  writer:
    backstory: x
    cli_backend: codex-cli
    llm: gpt-6-luna
    role: Writer
topic: x
"""


@pytest.fixture
def fix(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def run(text, *args):
        (tmp_path / "agents.yaml").write_bytes(text.encode("utf-8"))
        code = DoctorHandler().execute("fix", list(args))
        return code, (tmp_path / "agents.yaml").read_bytes().decode("utf-8")

    return run


@pytest.mark.parametrize("args", [(), ("--execute",)])
def test_a_working_cli_backend_is_left_alone(fix, tmp_path, args, capsys):
    assert fix(WORKING, *args) == (0, WORKING)
    assert [p.name for p in tmp_path.iterdir()] == ["agents.yaml"]
    assert "Nothing to fix" in capsys.readouterr().out


def test_notes_of_an_earlier_run_are_removed(fix, tmp_path):
    (tmp_path / "agents.yaml.bak").write_text(WORKING)

    assert fix(LEFTOVER) == (0, LEFTOVER)
    assert fix(LEFTOVER, "--execute") == (0, CLEANED)

    # The backup of the earlier run holds the user's comments: it must survive.
    assert (tmp_path / "agents.yaml.bak").read_text() == WORKING
    assert (tmp_path / "agents.yaml.bak.1").read_text() == LEFTOVER
    assert yaml.safe_load(CLEANED)["roles"]["writer"]["cli_backend"] == "codex-cli"


def test_only_the_notes_go(fix):
    text = "# comment\n" + LEFTOVER + "# தமிழ்\n"
    assert fix(text, "--execute", "--no-backup") == (0, "# comment\n" + CLEANED + "# தமிழ்\n")
    crlf = LEFTOVER.replace("\n", "\r\n")
    assert fix(crlf, "--execute", "--no-backup") == (0, CLEANED.replace("\n", "\r\n"))


def test_a_migration_info_block_of_the_user_stays(fix):
    text = "migration_info:\n  ticket: 12\nroles: {}\n"
    assert fix(text, "--execute") == (0, text)


def test_a_file_in_the_platform_encoding_keeps_its_encoding(tmp_path, monkeypatch):
    import io

    real = io.open

    def windows_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if "b" not in mode and encoding in (None, "locale"):
            encoding = "cp1252"
        return real(file, mode, buffering, encoding, *args, **kwargs)

    monkeypatch.setattr("builtins.open", windows_open)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "agents.yaml").write_bytes(("# caf\u00e9\n" + LEFTOVER).encode("cp1252"))
    assert DoctorHandler().execute("fix", ["--execute"]) == 0
    assert (tmp_path / "agents.yaml").read_bytes() == ("# caf\u00e9\n" + CLEANED).encode("cp1252")
