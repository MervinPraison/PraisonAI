"""`llm --dry-run` on a task config warns when the task's libraries are
installed but cannot import (torch skew, issue #7342), before any GPU time."""
import importlib.util
from types import SimpleNamespace

import pytest
import yaml
from typer.testing import CliRunner

from praisonai_train.cli import app as app_mod
from praisonai_train.train import tasks

runner = CliRunner()
TRAINER_IMPORTS = {
    "embedding": "sentence_transformers.SentenceTransformerTrainer",
    "reranker": "sentence_transformers.cross_encoder.CrossEncoderTrainer",
    "classification": "transformers.Trainer",
}
SKEW = "module 'torch.utils._pytree' has no attribute 'register_constant'"


def _run(tmp_path, monkeypatch, task, *, error=None, remote=None):
    cfg = tmp_path / "config.yaml"
    data = {"task": task, "model_name": "m", "dataset": "d"}
    if remote is not None:
        data["remote"] = remote
    cfg.write_text(yaml.safe_dump(data))
    module, _, symbol = TRAINER_IMPORTS[task].rpartition(".")
    real_import = importlib.import_module
    real_find_spec = importlib.util.find_spec

    class BrokenModule:
        def __getattr__(self, name):
            raise error

    def fake(name, *args, **kwargs):
        if name == module:
            print("training import noise")
            return BrokenModule() if error else SimpleNamespace(**{symbol: object()})
        return real_import(name, *args, **kwargs)

    def find_spec(name, *args, **kwargs):
        if name == module.split(".", 1)[0]:
            return object()
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(importlib, "import_module", fake)
    return runner.invoke(app_mod.app, ["llm", "-c", str(cfg), "--dry-run"])


@pytest.mark.parametrize("task", TRAINER_IMPORTS)
def test_dry_run_warns_when_a_trainer_symbol_cannot_import(tmp_path, monkeypatch, task):
    assert TRAINER_IMPORTS[task] in tasks.spec_for(task).imports
    result = _run(tmp_path, monkeypatch, task, error=AttributeError(SKEW))
    assert result.exit_code == 0, result.output
    assert "installed but failed to import" in result.stderr
    assert "register_constant" in result.stderr
    assert "training import noise" in result.stderr
    assert yaml.safe_load(result.stdout)["task"] == task


def test_dry_run_leaves_import_logging_on_stderr(tmp_path, monkeypatch):
    result = _run(tmp_path, monkeypatch, "embedding")
    assert result.exit_code == 0, result.output
    assert "training import noise" in result.stderr
    assert "failed to import" not in result.stderr
    assert yaml.safe_load(result.stdout)["task"] == "embedding"


def test_dry_run_skips_local_trainer_imports_for_remote_config(tmp_path, monkeypatch):
    result = _run(
        tmp_path, monkeypatch, "embedding", error=AttributeError(SKEW),
        remote={"host": "tester@example.invalid"},
    )
    assert result.exit_code == 0, result.output
    assert "training import noise" not in result.stderr
    assert "failed to import" not in result.stderr
    assert yaml.safe_load(result.stdout)["task"] == "embedding"


@pytest.mark.parametrize("remote", [None, {"gpus": 2}])
def test_dry_run_warns_for_dependency_value_errors(tmp_path, monkeypatch, remote):
    result = _run(
        tmp_path, monkeypatch, "classification", error=ValueError("incompatible package"),
        remote=remote,
    )
    assert result.exit_code == 0, result.output
    assert "ValueError: incompatible package" in result.stderr
    assert yaml.safe_load(result.stdout)["task"] == "classification"
