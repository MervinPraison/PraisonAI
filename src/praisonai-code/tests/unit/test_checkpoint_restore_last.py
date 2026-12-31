"""`last` with only the initial checkpoint must never empty the workspace."""

import re

import pytest
import typer
from typer.testing import CliRunner

from praisonai_code.cli.commands import checkpoint, code, run


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    folder = tmp_path / "workspace"
    folder.mkdir()
    monkeypatch.chdir(folder)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COLUMNS", "200")
    store = str(tmp_path / "store")
    monkeypatch.setattr(checkpoint, "_resolve_storage_dir", lambda: store)
    monkeypatch.setattr(run, "_checkpoints_storage_dir", lambda: store)
    from praisonaiagents.checkpoints import types

    monkeypatch.setattr(types, "get_checkpoints_dir", lambda: store)
    return folder


def _checkpoint(*args):
    return CliRunner().invoke(checkpoint.app, list(args))


@pytest.mark.parametrize("restore", [
    lambda folder: run._restore_checkpoint("last"),
    lambda folder: run._revert_checkpoint("last"),
    lambda folder: code._revert_workspace("last", str(folder)),
], ids=["run --restore", "run --revert", "code --revert"])
def test_last_without_a_saved_checkpoint_changes_nothing(workspace, capsys, restore):
    (workspace / "kept.txt").write_text("precious")

    with pytest.raises(typer.Exit) as stopped:
        restore(workspace)

    assert stopped.value.exit_code == 1
    assert "Nothing to go back to" in capsys.readouterr().out
    assert (workspace / "kept.txt").read_text() == "precious"


def test_restore_prints_an_id_that_undoes_it(workspace, capsys):
    file = workspace / "a.txt"
    file.write_text("saved")
    assert _checkpoint("save", "one").exit_code == 0
    file.write_text("unsaved")
    (workspace / "new.txt").write_text("new")

    run._restore_checkpoint("last")
    assert file.read_text() == "saved"

    undo = re.search(r"checkpoint restore ([0-9a-f]{8})", capsys.readouterr().out).group(1)
    assert _checkpoint("restore", undo).exit_code == 0
    assert file.read_text() == "unsaved"
    assert (workspace / "new.txt").read_text() == "new"
