"""A gated Hub model without access fails before the download with a message
naming HF_TOKEN and `hf auth login`, not a raw 401 OSError (issue #7343)."""
import sys
import types

import pytest

from praisonai_train import preflight
from praisonai_train.train import backend
from praisonai_train.train.text_diffusion import trainer as td

GATED = "google/gemma-2-2b-it"

errors = pytest.importorskip("huggingface_hub.errors")


def _gated(*_a, **_k):
    raise errors.GatedRepoError("Cannot access gated repo", response=None)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(backend, "mlx_available", lambda: False)


def _fake_unsloth(monkeypatch, from_pretrained):
    fast = types.SimpleNamespace(from_pretrained=from_pretrained)
    mod = types.ModuleType("unsloth")
    mod.FastDiffusionModel = fast
    mod.DiffusionTrainer = mod.DiffusionConfig = object
    monkeypatch.setitem(sys.modules, "unsloth", mod)


def test_gated_repo_problem_names_token_and_login():
    msg = preflight.gated_repo_problem(GATED, check=_gated)
    assert "HF_TOKEN" in msg and "hf auth login" in msg and GATED in msg


def test_readable_or_unreachable_repo_is_not_a_problem():
    assert preflight.gated_repo_problem(GATED, check=lambda *a, **k: None) is None

    def offline(*_a, **_k):
        raise OSError("network down")

    assert preflight.gated_repo_problem(GATED, check=offline) is None


def test_local_folder_and_offline_mode_skip_the_hub(tmp_path, monkeypatch):
    assert preflight.gated_repo_problem(str(tmp_path), check=_gated) is None
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert preflight.gated_repo_problem(GATED, check=_gated) is None


def test_config_token_is_passed_to_the_check():
    seen = {}
    preflight.gated_repo_problem(GATED, token="hf_x", check=lambda r, token: seen.update(t=token))
    assert seen["t"] == "hf_x"


def test_trainer_refuses_before_download(monkeypatch):
    def from_pretrained(**_):
        raise AssertionError("must not download a gated model without access")

    _fake_unsloth(monkeypatch, from_pretrained)
    monkeypatch.setattr(preflight, "gated_repo_problem",
                        lambda name, **_: preflight.gated_repo_message(name))
    t = td.TextDiffusionTrainer(config={"model_name": GATED, "dataset": "d"})
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        t.load_model()


def test_loader_gated_oserror_is_translated(monkeypatch):
    def from_pretrained(**_):
        raise OSError(f"You are trying to access a gated repo. 401 Client Error. {GATED}")

    _fake_unsloth(monkeypatch, from_pretrained)
    monkeypatch.setattr(preflight, "gated_repo_problem", lambda *a, **k: None)
    t = td.TextDiffusionTrainer(config={"model_name": GATED, "dataset": "d"})
    with pytest.raises(RuntimeError, match="hf auth login") as info:
        t.load_model()
    assert isinstance(info.value.__cause__, OSError)


def test_other_loader_oserror_is_unchanged(monkeypatch):
    def from_pretrained(**_):
        raise OSError("disk full")

    _fake_unsloth(monkeypatch, from_pretrained)
    monkeypatch.setattr(preflight, "gated_repo_problem", lambda *a, **k: None)
    t = td.TextDiffusionTrainer(config={"model_name": GATED, "dataset": "d"})
    with pytest.raises(OSError, match="disk full"):
        t.load_model()
