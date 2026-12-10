"""`llm --dry-run` on a task config warns when the task's libraries are
installed but cannot import (torch skew, issue #7342), before any GPU time."""
import importlib.util

import pytest
import yaml
from typer.testing import CliRunner

from praisonai_train.cli import app as app_mod
from praisonai_train.train import tasks

runner = CliRunner()
DECLARED = {"sentence_transformers", "transformers"}
SKEW = "module 'torch.utils._pytree' has no attribute 'register_constant'"


def _run(tmp_path, monkeypatch, task, broken):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({"task": task, "model_name": "m", "dataset": "d"}))
    real = importlib.import_module

    def fake(name, *a, **k):
        if name.split(".")[0] == broken:
            raise AttributeError(SKEW)
        if name in DECLARED:
            return object()  # no real ML import in a unit test
        return real(name, *a, **k)

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(importlib, "import_module", fake)
    return runner.invoke(app_mod.app, ["llm", "-c", str(cfg), "--dry-run"])


@pytest.mark.parametrize(("task", "module"), [
    ("embedding", "sentence_transformers"),
    ("reranker", "sentence_transformers"),
    ("classification", "transformers"),
])
def test_dry_run_warns_on_a_broken_task_dependency(tmp_path, monkeypatch, task, module):
    assert module in tasks.spec_for(task).imports
    result = _run(tmp_path, monkeypatch, task, module)
    assert result.exit_code == 0, result.output
    assert "installed but failed to import" in result.stderr
    assert "register_constant" in result.stderr
    yaml.safe_load(result.stdout)  # the preview itself stays pure YAML
    assert "failed to import" not in result.stdout


def test_dry_run_is_quiet_when_the_task_imports(tmp_path, monkeypatch):
    import dataclasses
    spec = dataclasses.replace(tasks.spec_for("embedding"), imports=("json",))
    monkeypatch.setattr(tasks, "spec_for", lambda task: spec)
    result = _run(tmp_path, monkeypatch, "embedding", None)
    assert result.exit_code == 0, result.output
    assert "failed to import" not in result.output


def test_every_declared_import_is_a_module_name():
    for spec in tasks.registry().values():
        for name in spec.imports:
            assert all(part.isidentifier() for part in name.split(".")), (spec.name, name)
