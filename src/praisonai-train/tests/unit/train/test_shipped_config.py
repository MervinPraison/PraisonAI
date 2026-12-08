"""The config template shipped in praisonai_train/setup/config.yaml.

It used to publish by default (``huggingface_save`` / ``ollama_save`` /
``ollama_push`` all "true") to one person's Hub and Ollama accounts, carried a
``processing_func`` the trainer warns is ignored, and the legacy single-item
list form of ``quantization_method``. A user who copied it and ran it either
failed at the upload or pushed to a repo they do not own.
"""

from pathlib import Path

import pytest
import yaml

import praisonai_train.train.llm.trainer as trainer_mod

SHIPPED = Path(trainer_mod.__file__).resolve().parents[2] / "setup" / "config.yaml"


@pytest.fixture
def shipped():
    return yaml.safe_load(SHIPPED.read_text())


def test_nothing_is_published_by_default(shipped):
    flag = trainer_mod.TrainModel._flag
    for key in ("huggingface_save", "huggingface_save_gguf", "ollama_save",
                "ollama_push", "push_to_hub"):
        assert flag(shipped.get(key)) is False, f"{key} publishes by default"


def test_no_personal_account_is_the_default_target(shipped):
    for key in ("hf_model_name", "ollama_model", "hub_model_id"):
        value = str(shipped.get(key) or "").lower()
        assert "mervinpraison" not in value, f"{key} points at a personal account"


def test_no_dataset_carries_an_ignored_processing_func(shipped):
    # The trainer prints "processing_func ... is not supported" for this key.
    for entry in shipped["dataset"]:
        assert "processing_func" not in entry


def test_quantization_method_is_a_scalar(shipped):
    q = shipped["quantization_method"]
    assert isinstance(q, str)
    assert q.lower() in trainer_mod.VALID_QUANTIZATION_METHODS


def test_every_key_is_one_the_trainer_knows(shipped):
    unknown = set(shipped) - set(trainer_mod.TrainModel.KNOWN_KEYS)
    assert not unknown, f"the template ships keys the trainer warns about: {unknown}"


class _Cuda:
    @staticmethod
    def is_available():
        return True


class _Torch:
    cuda = _Cuda()


class _Disk:
    free = 500 * 2 ** 30


def test_the_template_passes_validation_without_warnings(shipped, monkeypatch, capsys):
    """Copied as-is, on a GPU host with no Hub login, it must validate.

    With the old publishing defaults this raised "Publishing to Hugging Face is
    enabled but no credentials were found".
    """
    monkeypatch.setattr(trainer_mod, "torch", _Torch(), raising=False)
    monkeypatch.setattr(trainer_mod.shutil, "disk_usage", lambda *_a, **_k: _Disk())
    monkeypatch.setattr(trainer_mod.TrainModel, "_has_hf_credentials",
                        staticmethod(lambda: False))
    # Host checks (headers, mounts, HF_HUB_OFFLINE, which CI sets) are not the template's.
    monkeypatch.setattr("praisonai_train.preflight.build_tool_problems", lambda *a, **k: [])
    monkeypatch.setattr("praisonai_train.preflight.environment_problems", lambda *a, **k: [])
    obj = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    obj.config = shipped
    obj.validate_config()
    assert "WARNING" not in capsys.readouterr().out


def test_trainer_warns_before_loading_when_the_pinned_model_is_offline(
    shipped, monkeypatch, capsys
):
    from praisonai_train import preflight

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(trainer_mod, "torch", _Torch(), raising=False)
    monkeypatch.setattr(trainer_mod.shutil, "disk_usage", lambda *a, **k: _Disk())
    monkeypatch.setattr(preflight, "build_tool_problems", lambda: [])
    monkeypatch.setattr(preflight, "_cache_dirs", lambda env: [])
    seen = []

    def missing(repo, **kwargs):
        seen.append((repo, kwargs))
        return False

    monkeypatch.setattr(preflight, "_hub_cached", missing)
    obj = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    obj.config = {
        **shipped,
        "revision": "base",
        "model_kwargs": {"revision": "pinned", "cache_dir": "my-cache"},
    }
    obj.validate_config()

    assert seen == [(shipped["model_name"], {"revision": "pinned", "cache_dir": "my-cache"})]
    assert "WARNING: HF_HUB_OFFLINE" in capsys.readouterr().out
