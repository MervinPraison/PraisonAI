"""LM Studio export: copy a GGUF to ~/.lmstudio/models/<publisher>/<model>/."""
import subprocess

import pytest
from typer.testing import CliRunner

from praisonai_train.train import _lmstudio as lm


@pytest.fixture
def gguf(tmp_path):
    f = tmp_path / "src" / "tiny-q4_k_m.gguf"
    f.parent.mkdir()
    f.write_bytes(b"GGUF" + b"0" * 64)
    return f


@pytest.fixture(autouse=True)
def _no_lms(monkeypatch):
    monkeypatch.setattr(lm.shutil, "which", lambda _n: None)


def test_file_lands_in_publisher_model_layout(gguf, tmp_path):
    dest = lm.export_to_lmstudio(gguf, models_dir=tmp_path / "models")
    assert dest == tmp_path / "models" / "praisonai" / "tiny-q4_k_m" / "tiny-q4_k_m.gguf"
    assert dest.read_bytes() == gguf.read_bytes() and gguf.exists()  # copy, not move


def test_publisher_and_name_are_used(gguf, tmp_path):
    dest = lm.export_to_lmstudio(gguf, publisher="me", name="my-model", models_dir=tmp_path / "m")
    assert dest.parent == tmp_path / "m" / "me" / "my-model"


def test_existing_file_is_not_overwritten_without_force(gguf, tmp_path):
    dest = lm.export_to_lmstudio(gguf, models_dir=tmp_path / "m")
    dest.write_bytes(b"old")
    with pytest.raises(FileExistsError, match="--force"):
        lm.export_to_lmstudio(gguf, models_dir=tmp_path / "m")
    assert dest.read_bytes() == b"old"
    lm.export_to_lmstudio(gguf, models_dir=tmp_path / "m", force=True)
    assert dest.read_bytes() == gguf.read_bytes()


@pytest.mark.parametrize("bad", ["../x", "a/b", "", ".", ".."])
def test_unsafe_names_are_refused(gguf, tmp_path, bad):
    with pytest.raises(ValueError):
        lm.export_to_lmstudio(gguf, publisher=bad, models_dir=tmp_path / "m")
    with pytest.raises(ValueError):
        lm.export_to_lmstudio(gguf, name=bad, models_dir=tmp_path / "m")
    assert not (tmp_path / "m").exists() or not any((tmp_path / "m").rglob("*.gguf"))


def test_missing_or_non_gguf_source_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        lm.export_to_lmstudio(tmp_path / "nope.gguf", models_dir=tmp_path / "m")
    other = tmp_path / "a.bin"
    other.write_bytes(b"x")
    with pytest.raises(ValueError, match=".gguf"):
        lm.export_to_lmstudio(other, models_dir=tmp_path / "m")


def test_default_models_dir_follows_home(monkeypatch, tmp_path):
    monkeypatch.delenv("LMSTUDIO_MODELS_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert lm.lmstudio_models_dir() == tmp_path / ".lmstudio" / "models"
    monkeypatch.setenv("LMSTUDIO_MODELS_DIR", str(tmp_path / "x"))
    assert lm.lmstudio_models_dir() == tmp_path / "x"


def test_lms_cli_is_used_when_present_and_default_dir(gguf, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LMSTUDIO_MODELS_DIR", raising=False)
    monkeypatch.setattr(lm.shutil, "which", lambda _n: "/bin/lms")
    seen = []

    def fake_run(cmd, **kw):
        seen.append(cmd)
        d = tmp_path / ".lmstudio" / "models" / "praisonai" / "tiny-q4_k_m"
        d.mkdir(parents=True)
        (d / gguf.name).write_bytes(gguf.read_bytes())
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(lm.subprocess, "run", fake_run)
    dest = lm.export_to_lmstudio(gguf)
    assert seen[0][:3] == ["/bin/lms", "import", str(gguf)]
    assert "--user-repo" in seen[0] and "praisonai/tiny-q4_k_m" in seen[0]
    assert "--copy" in seen[0] and dest.is_file()


def test_lms_failure_falls_back_to_copy(gguf, tmp_path, monkeypatch):
    monkeypatch.setattr(lm.shutil, "which", lambda _n: "/bin/lms")
    monkeypatch.setattr(lm.subprocess, "run", lambda c, **k: subprocess.CompletedProcess(c, 1, "", "boom"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LMSTUDIO_MODELS_DIR", raising=False)
    dest = lm.export_to_lmstudio(gguf)
    assert dest.read_bytes() == gguf.read_bytes()


def test_cli_lmstudio_target(gguf, tmp_path):
    from praisonai_train.cli.commands.train import app
    r = CliRunner().invoke(app, ["export", "lmstudio", "--gguf", str(gguf), "--publisher", "me",
                                 "--models-dir", str(tmp_path / "m")])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "m" / "me" / "tiny-q4_k_m" / "tiny-q4_k_m.gguf").is_file()
    again = CliRunner().invoke(app, ["export", "lmstudio", "--gguf", str(gguf), "--publisher", "me",
                                     "--models-dir", str(tmp_path / "m")])
    assert again.exit_code == 1 and "--force" in again.output


def test_cli_lmstudio_finds_gguf_under_model_dir(gguf, tmp_path):
    from praisonai_train.cli.commands.train import app
    r = CliRunner().invoke(app, ["export", "lmstudio", "--model-dir", str(gguf.parent),
                                 "--models-dir", str(tmp_path / "m")])
    assert r.exit_code == 0, r.output


def test_cli_lmstudio_without_any_gguf_fails(tmp_path):
    from praisonai_train.cli.commands.train import app
    r = CliRunner().invoke(app, ["export", "lmstudio"])
    assert r.exit_code == 1 and "--gguf" in r.output
