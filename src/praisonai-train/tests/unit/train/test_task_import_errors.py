"""A task dependency that is installed but cannot import (torch version skew,
issue #7342) must say so, not tell the user to install what is already there."""
import builtins
import importlib.util
from importlib import metadata

import pytest

from praisonai_train.train import _st_common as common


def test_missing_package_keeps_install_hint(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    err = common.missing_dependency("sentence_transformers", "pip install 'x[embedding]'",
                                    ImportError("No module named 'sentence_transformers'"))
    assert str(err) == "sentence-transformers is needed: pip install 'x[embedding]'"


def test_installed_but_broken_names_the_cause_and_torch(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(metadata, "version", lambda name: "2.6.0+cu124")
    exc = AttributeError("module 'torch.utils._pytree' has no attribute 'register_constant'")
    msg = str(common.missing_dependency("transformers", "pip install 'x[classification]'", exc))
    assert "installed but failed to import" in msg
    assert "register_constant" in msg
    assert "2.6.0+cu124" in msg
    assert "separate virtual environment" in msg
    assert "pip install 'x[classification]'" in msg
    assert "usual cause" not in msg
    assert "is needed" not in msg


def test_reranker_load_model_reports_skew(monkeypatch):
    from praisonai_train.train.reranker import trainer as rr

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("sentence_transformers"):
            raise AttributeError("module 'torch.utils._pytree' has no attribute 'register_constant'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(builtins, "__import__", fake_import)
    t = rr.RerankerTrainer(config={"model_name": "m", "dataset": "d"})
    with pytest.raises(RuntimeError, match="installed but failed to import"):
        t.load_model()


@pytest.mark.parametrize(("package", "trainer_name", "dependency"), [
    ("classification", "ClassificationTrainer", "transformers"),
    ("embedding", "EmbeddingTrainer", "sentence_transformers"),
    ("reranker", "RerankerTrainer", "sentence_transformers"),
])
def test_task_training_reports_dependency_import_failures(
    monkeypatch, package, trainer_name, dependency
):
    trainer_module = __import__(
        f"praisonai_train.train.{package}.trainer", fromlist=[trainer_name]
    )
    trainer = getattr(trainer_module, trainer_name)(
        config={"model_name": "m", "dataset": "d"}
    )
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == dependency or name.startswith(f"{dependency}."):
            raise RuntimeError("dependency initialization failed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="installed but failed to import"):
        trainer.train()
