"""`praisonai code` without a prompt, `praisonai migrate` and `praisonai session import`."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

CREW = "from crewai import Agent\nwriter = Agent(role='Writer', goal='Write', backstory='Writes')\n"
CHAT = [("user", "My name is Kim"), ("assistant", "Hello Kim")]


def _praisonai(home, *argv):
    env = {**os.environ, "HOME": str(home), "OPENAI_API_KEY": "dummy",
           "OPENAI_BASE_URL": "http://127.0.0.1:9", "PYTHONPATH": os.pathsep.join(sys.path)}
    env.pop("PYTEST_CURRENT_TEST", None)
    return subprocess.run([sys.executable, "-m", "praisonai", *argv], cwd=home, env=env,
                          capture_output=True, text=True, timeout=60)


def test_code_without_a_prompt_starts(monkeypatch, tmp_path, capsys):
    pytest.importorskip("rich")
    from praisonai.cli.legacy import interactive_legacy
    from praisonai.cli.main import PraisonAI
    from praisonai_code.cli.session import UnifiedSessionStore

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("praisonai_code.cli.session.get_session_store",
                        lambda: UnifiedSessionStore(tmp_path / "sessions"))
    monkeypatch.setattr(interactive_legacy, "_load_interactive_tools", lambda _self: [])
    monkeypatch.setitem(sys.modules, "prompt_toolkit", None)  # plain input()
    monkeypatch.setattr(sys, "stdin", io.StringIO("/exit\n"))

    PraisonAI()._start_interactive_mode(None)

    assert "PraisonAI Interactive Mode" in capsys.readouterr().out


def _migrate(monkeypatch, *argv):
    from praisonai.__main__ import main

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(sys, "argv", ["praisonai", "migrate", *argv])
    with pytest.raises(SystemExit) as stop:
        main()
    return stop.value.code


def test_migrate_gets_its_path_and_options(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("crew.py").write_text(CREW)
    # --output, --llm and --max-retries are also options of the main parser.
    assert _migrate(monkeypatch, "crew.py", "--no-ai", "--apply", "--output", "new.py",
                    "--llm", "some-model", "--max-retries", "1") == 0
    assert "from praisonaiagents import Agent" in Path("new.py").read_text()


@pytest.mark.parametrize("apply", [[], ["--apply"]])
def test_migrate_converts_a_yaml_file(tmp_path, monkeypatch, apply):
    monkeypatch.chdir(tmp_path)
    Path("crew.yaml").write_text(yaml.safe_dump({
        "agents": [{"role": "Writer"}], "tasks": [{"description": "Write", "agent": "writer"}]}))
    assert _migrate(monkeypatch, "crew.yaml", "--no-ai", "-o", "new.yaml", *apply) == 0
    assert yaml.safe_load(Path("new.yaml").read_text())["steps"][0]["action"] == "Write"


@pytest.mark.parametrize("output_exists", [False, True])
def test_migrate_yaml_dry_run_leaves_output_untouched(tmp_path, monkeypatch, capsys, output_exists):
    monkeypatch.chdir(tmp_path)
    Path("crew.yaml").write_text(yaml.safe_dump({
        "agents": [{"role": "Writer"}], "tasks": [{"description": "Write", "agent": "writer"}]}))
    output = Path("new.yaml")
    if output_exists:
        output.write_text("existing: true\n")

    assert _migrate(monkeypatch, "crew.yaml", "--no-ai", "--dry-run", "-o", str(output)) == 0
    if output_exists:
        assert output.read_text() == "existing: true\n"
    else:
        assert not output.exists()
    assert "Converted configuration:" in capsys.readouterr().out



@pytest.mark.parametrize("mode", ["--apply", "--dry-run"])
def test_invalid_python_migration_fails_without_writing(tmp_path, monkeypatch, capsys, mode):
    monkeypatch.chdir(tmp_path)
    Path("broken.py").write_text("agent = Agent(")
    output = Path("existing.py")
    output.write_text("value = 1\n")

    assert _migrate(monkeypatch, "broken.py", "--no-ai", mode, "-o", str(output)) == 1
    assert "Cannot analyze" in capsys.readouterr().out
    assert output.read_text() == "value = 1\n"



@pytest.mark.parametrize("mode", ["--apply", "--dry-run"])
def test_mixed_directory_reports_invalid_file_and_handles_valid_source(tmp_path, monkeypatch, capsys, mode):
    monkeypatch.chdir(tmp_path)
    source = Path("inputs")
    source.mkdir()
    (source / "crew.py").write_text(CREW)
    (source / "broken.py").write_text("agent = Agent(")
    output = Path("output")

    assert _migrate(monkeypatch, str(source), "--no-ai", mode, "-o", str(output)) == 1
    assert "1 succeeded, 1 failed" in capsys.readouterr().out
    if mode == "--apply":
        assert "from praisonaiagents import Agent" in (output / "crew.py").read_text()
        assert not (output / "broken.py").exists()
    else:
        assert not output.exists()


def test_valid_python_without_convertible_patterns_is_a_noop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("plain.py").write_text("value = 1\n")
    assert _migrate(monkeypatch, "plain.py", "--no-ai", "--apply") == 0
    assert not Path("plain_converted.py").exists()


def test_migrate_help_and_a_wrong_path(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert _migrate(monkeypatch, "--help") == 0
    assert "--no-ai" in capsys.readouterr().out
    assert _migrate(monkeypatch, "missing.py", "--no-ai") == 1
    assert "Path not found: missing.py" in capsys.readouterr().out


def test_an_exported_session_can_be_imported(tmp_path):
    exporter, importer = tmp_path / "a", tmp_path / "b"
    sessions = exporter / ".praisonai" / "sessions"
    sessions.mkdir(parents=True)
    importer.mkdir()
    (sessions / "kim.json").write_text(json.dumps({
        "session_id": "kim", "messages": [{"role": r, "content": c} for r, c in CHAT]}))
    exported = tmp_path / "kim.json"
    assert _praisonai(exporter, "session", "export", "kim", "--format", "json",
                      "-o", str(exported)).returncode == 0

    for _ in range(2):  # the second import must not double the messages
        done = _praisonai(importer, "session", "import", str(exported))
        assert done.returncode == 0, done.stdout + done.stderr

    stored = json.loads(next(Path(importer, ".praisonai").rglob("kim.json")).read_text())
    assert [(m["role"], m["content"]) for m in stored["messages"]] == CHAT


def test_import_still_reads_a_file_with_messages(tmp_path):
    from praisonai.cli.interactive.core import InteractiveCore
    from praisonai_code.cli.session import UnifiedSessionStore

    core = InteractiveCore()
    core._session_store = UnifiedSessionStore(tmp_path)
    core.import_session({"session_id": "s", "messages": [{"role": r, "content": c} for r, c in CHAT]})
    assert core._session_store.load("s").message_count == 2
