"""``from-trials`` and ``dedup`` keep an existing --out when there is nothing to write."""
import json
import os

import pytest
from typer.testing import CliRunner

from praisonai_train.cli.commands.data import app
from praisonai_train.data import export_trials

runner = CliRunner()


def _report(tmp_path, *scores):
    """A saved trials report with one case; a score above 0 passes."""
    attempts = [{"score": s, "passed": s > 0, "input": "2+2?", "output": "4"} for s in scores]
    path = tmp_path / "trials.json"
    path.write_text(json.dumps({"cases": [{"case_id": "c1", "attempts": attempts}]}))
    return path


@pytest.mark.parametrize("command", ["from-trials", "dedup"])
def test_no_rows_keeps_existing_files(tmp_path, command):
    out = tmp_path / "train.jsonl"
    meta = tmp_path / "train.jsonl.meta.json"
    out.write_text('{"old": 1}\n')
    meta.write_text('{"old": "meta"}')
    source = _report(tmp_path, 0.0)
    if command == "dedup":
        source.write_text("")

    result = runner.invoke(app, [command, str(source), "--out", str(out)])

    assert result.exit_code == 1
    assert "nothing written" in result.output
    assert " wrote " not in result.output
    assert out.read_text() == '{"old": 1}\n'
    assert meta.read_text() == '{"old": "meta"}'
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "train.jsonl", "train.jsonl.meta.json", "trials.json"]


def test_no_rows_creates_no_file(tmp_path):
    out = tmp_path / "new" / "train.jsonl"
    result = runner.invoke(app, ["from-trials", str(_report(tmp_path, 0.0)), "-o", str(out)])
    assert result.exit_code == 1
    assert not out.exists()


@pytest.mark.parametrize("existing", [False, True])
def test_failed_write_preserves_output_state(tmp_path, monkeypatch, existing):
    out = tmp_path / "train.jsonl"
    if existing:
        out.write_text('{"old": 1}\n')

    def disk_full(*args):
        raise OSError("No space left on device")

    monkeypatch.setattr(os, "replace", disk_full)
    with pytest.raises(OSError, match="No space left"):
        export_trials(_report(tmp_path, 1.0, 0.0), out)
    expected = {"trials.json"}
    if existing:
        assert out.read_text() == '{"old": 1}\n'
        expected.add(out.name)
    assert {path.name for path in tmp_path.iterdir()} == expected


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX links and file modes")
def test_rows_replace_the_file_behind_a_link(tmp_path):
    real = tmp_path / "real.jsonl"
    real.write_text('{"old": 1}\n')
    real.chmod(0o640)
    link = tmp_path / "train.jsonl"
    link.symlink_to(real)

    result = runner.invoke(app, ["from-trials", str(_report(tmp_path, 1.0, 0.0)), "-o", str(link)])

    assert result.exit_code == 0, result.output
    assert link.is_symlink()
    assert len(real.read_text().splitlines()) == 1 and "2+2?" in real.read_text()
    assert real.stat().st_mode & 0o777 == 0o640


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX file modes")
def test_fresh_export_uses_normal_file_permissions(tmp_path, monkeypatch):
    source = _report(tmp_path, 1.0, 0.0)
    control = tmp_path / "normal.txt"
    control.write_text("ordinary file")
    out = tmp_path / "train.jsonl"

    def reject_permission_change(*args):
        pytest.fail("output creation should preserve process settings")

    monkeypatch.setattr(os, "umask", reject_permission_change)
    assert export_trials(source, out).written == 1

    meta = out.with_suffix(".jsonl.meta.json")
    assert out.stat().st_mode & 0o777 == control.stat().st_mode & 0o777
    assert meta.stat().st_mode & 0o777 == control.stat().st_mode & 0o777
    assert {path.name for path in tmp_path.iterdir()} == {source.name, control.name, out.name, meta.name}
