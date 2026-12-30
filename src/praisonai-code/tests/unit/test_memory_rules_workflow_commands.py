"""Documented subcommands of ``memory``, ``rules`` and ``workflow``.

They ended with "No such command". The older handlers behind them also printed
an error, or even a success, and exited 0 when a name did not exist.
"""

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands import memory, rules, workflow


@pytest.fixture(autouse=True)
def _own_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def _run(module, *args, code=0):
    result = CliRunner().invoke(module.app, list(args))
    assert result.exit_code == code, result.output
    return result.output


def _store(user="default"):
    from praisonaiagents.memory import FileMemory

    return FileMemory(user_id=user)


def test_save_and_resume_a_session():
    _store().add_short_term("the sky is green")
    assert "No saved sessions" in _run(memory, "sessions")
    _run(memory, "save", "one")
    assert "one" in _run(memory, "sessions")
    _store().clear_short_term()
    _run(memory, "resume", "one")
    assert "the sky is green" in str(_store().get_short_term())


def test_checkpoint_and_restore():
    _store().add_long_term("the sky is green")
    assert "No checkpoints" in _run(memory, "checkpoints")
    _run(memory, "checkpoint", "one")
    assert "one" in _run(memory, "checkpoints")
    _store().clear_all()
    _run(memory, "restore", "one")
    assert "the sky is green" in str(_store().get_long_term())


def test_sessions_belong_to_a_user():
    _run(memory, "save", "one", "--user-id", "ann")
    assert "one" in _run(memory, "sessions", "--user-id", "ann")
    assert "one" not in _run(memory, "sessions")


@pytest.mark.parametrize("command", ["resume", "restore"])
@pytest.mark.parametrize("name", ["missing", "../other"])
def test_a_wrong_memory_name_fails(command, name):
    _run(memory, command, name, code=1)


def test_rules_create_show_stats_delete(_own_folder):
    _run(rules, "create", "style", "Use type hints")
    assert "Use type hints" in _run(rules, "show", "style")
    assert "workspace_rules: 1" in _run(rules, "stats")
    _run(rules, "delete", "style")
    _run(rules, "show", "style", code=1)
    _run(rules, "delete", "style", code=1)


def test_rules_delete_keeps_hand_written_files(_own_folder):
    (_own_folder / "AGENTS.md").write_text("Be kind")
    names = [rule.name for rule in rules._rules_manager().get_all_rules()]
    assert names
    for name in names:
        _run(rules, "delete", name, code=1)
    assert (_own_folder / "AGENTS.md").read_text() == "Be kind"


def test_workflow_files_from_a_template(_own_folder):
    pytest.importorskip("praisonai")
    _run(workflow, "template", "routing", "--output", "one.yaml")
    _run(workflow, "create", "--template", "routing", "--output", "two.yaml")
    _run(workflow, "create", "three", "--template", "routing")
    texts = {(_own_folder / f"{name}.yaml").read_text() for name in ("one", "two", "three")}
    assert len(texts) == 1 and "route" in texts.pop()
    _run(workflow, "template", "routing", "--output", "one.yaml", code=1)
    _run(workflow, "template", "missing", code=1)
    _run(workflow, "create", code=2)


def test_workflow_auto_passes_its_options(monkeypatch):
    pytest.importorskip("praisonai")
    from praisonai.cli.features.workflow import WorkflowHandler

    calls = []
    monkeypatch.setattr(WorkflowHandler, "action_auto", lambda self, args: calls.append(args) or "x.yaml")
    _run(workflow, "auto", "A topic", "--type", "job", "--output", "x.yaml", "--judge")
    assert calls == [["A topic", "--pattern", "sequential", "--type", "job", "--output", "x.yaml", "--judge"]]
    monkeypatch.setattr(WorkflowHandler, "action_auto", lambda self, args: None)
    _run(workflow, "auto", "A topic", code=1)


def test_workflow_show_is_passed_on(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "praisonai_code._wrapper_bridge.run_wrapper_command", lambda argv, feature: calls.append((argv, feature))
    )
    _run(workflow, "show", "deploy")
    assert calls == [(["workflow", "show", "deploy"], "workflow")]
