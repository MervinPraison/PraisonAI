"""``from-trials`` and ``dedup`` keep an existing --out when there is nothing to write."""
import json
import os
import tempfile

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


def test_failed_sidecar_preparation_preserves_both_outputs(tmp_path, monkeypatch):
    source = _report(tmp_path, 1.0, 0.0)
    out = tmp_path / "train.jsonl"
    sidecar = tmp_path / "train.jsonl.meta.json"
    out.write_text('{"old": 1}\n')
    sidecar.write_text('{"old": "meta"}')
    create_temp = tempfile.mkstemp
    staged = []

    def fail_second_temp(*args, **kwargs):
        if staged:
            raise OSError("No space left for provenance")
        fd, name = create_temp(*args, **kwargs)
        staged.append(name)
        return fd, name

    monkeypatch.setattr(tempfile, "mkstemp", fail_second_temp)
    with pytest.raises(OSError, match="No space left for provenance"):
        export_trials(source, out)

    assert out.read_text() == '{"old": 1}\n'
    assert sidecar.read_text() == '{"old": "meta"}'
    assert set(tmp_path.iterdir()) == {source, out, sidecar}


def test_sidecar_directory_preserves_the_corpus(tmp_path):
    source = _report(tmp_path, 1.0, 0.0)
    out = tmp_path / "train.jsonl"
    sidecar = tmp_path / "train.jsonl.meta.json"
    out.write_text('{"old": 1}\n')
    sidecar.mkdir()

    with pytest.raises(IsADirectoryError):
        export_trials(source, out)

    assert out.read_text() == '{"old": 1}\n'
    assert set(tmp_path.iterdir()) == {source, out, sidecar}


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX device and symlinks")
@pytest.mark.parametrize("device_output", ["corpus", "sidecar"])
def test_export_accepts_a_device_destination(tmp_path, device_output):
    source = _report(tmp_path, 1.0, 0.0)
    out = tmp_path / "train.jsonl"
    sidecar = tmp_path / "train.jsonl.meta.json"
    device, regular = (out, sidecar) if device_output == "corpus" else (sidecar, out)
    device.symlink_to(os.devnull)

    assert export_trials(source, out).written == 1

    assert os.readlink(device) == os.devnull
    assert regular.read_text().strip()
    assert set(tmp_path.iterdir()) == {source, out, sidecar}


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


def test_a_replaced_file_keeps_its_group(tmp_path):
    import os

    import pytest

    from praisonai_train.data._util import write_text_atomic

    if not hasattr(os, "chown"):
        pytest.skip("no groups here")
    out = tmp_path / "train.jsonl"
    out.write_text("old")
    other = next((g for g in os.getgroups() if g != out.stat().st_gid), None)
    if other is None and os.geteuid() == 0:
        other = out.stat().st_gid + 1
    if other is None:
        pytest.skip("this user has one group")
    os.chown(out, -1, other)
    write_text_atomic(out, "new")
    assert (out.read_text(), out.stat().st_gid) == ("new", other)
