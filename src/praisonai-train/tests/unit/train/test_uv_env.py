"""unsloth's GGUF export runs `uv pip install ...`, which needs VIRTUAL_ENV (or CONDA_PREFIX)."""
import os
import sys

import pytest

from praisonai_train import _uv_env


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)


def test_a_venv_gets_virtual_env_for_the_call_only(monkeypatch):
    monkeypatch.setattr(sys, "prefix", "/envs/train")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    with _uv_env.gguf_export_environment():
        assert os.environ["VIRTUAL_ENV"] == "/envs/train"
    assert "VIRTUAL_ENV" not in os.environ


def test_virtual_env_is_put_back_after_an_error(monkeypatch):
    monkeypatch.setattr(sys, "prefix", "/envs/train")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    with pytest.raises(ValueError):
        with _uv_env.gguf_export_environment():
            raise ValueError("export failed")
    assert "VIRTUAL_ENV" not in os.environ


def test_an_existing_virtual_env_is_never_replaced(monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "/mine")
    monkeypatch.setattr(sys, "prefix", "/envs/train")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    with _uv_env.gguf_export_environment():
        assert os.environ["VIRTUAL_ENV"] == "/mine"
    assert os.environ["VIRTUAL_ENV"] == "/mine"


def test_a_conda_env_gets_virtual_env(monkeypatch):
    monkeypatch.setattr(sys, "prefix", "/conda/envs/t")
    monkeypatch.setattr(sys, "base_prefix", "/conda/envs/t")
    monkeypatch.setenv("CONDA_PREFIX", "/conda/envs/t")
    with _uv_env.gguf_export_environment():
        assert os.environ["VIRTUAL_ENV"] == "/conda/envs/t"
    assert "VIRTUAL_ENV" not in os.environ


def test_a_system_python_without_pip_or_packages_is_refused(monkeypatch):
    monkeypatch.setattr(sys, "prefix", "/usr")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    monkeypatch.setattr(_uv_env, "_importable", lambda p: False)
    monkeypatch.setattr(_uv_env.importlib.util, "find_spec", lambda n: None)
    with pytest.raises(RuntimeError, match="gguf, protobuf, sentencepiece, mistral_common"):
        with _uv_env.gguf_export_environment():
            pytest.fail("must not run")
    assert "VIRTUAL_ENV" not in os.environ


def test_a_system_python_with_the_packages_goes_ahead(monkeypatch):
    monkeypatch.setattr(sys, "prefix", "/usr")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    monkeypatch.setattr(_uv_env, "_importable", lambda p: True)
    ran = []
    with _uv_env.gguf_export_environment():
        ran.append(1)
    assert ran and "VIRTUAL_ENV" not in os.environ
