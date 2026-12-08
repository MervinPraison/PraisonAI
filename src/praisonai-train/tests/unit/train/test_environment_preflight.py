"""Setup problems found before the model download: noexec cache mounts and
HF_HUB_OFFLINE without a cached model (B300 status page)."""
import os
import types

import pytest

from praisonai_train import preflight as pf

NOEXEC = 8


@pytest.fixture
def linux_flag(monkeypatch):
    monkeypatch.setattr(os, "ST_NOEXEC", NOEXEC, raising=False)


def _statvfs(noexec_roots):
    def fake(path):
        hit = any(str(path).startswith(str(r)) for r in noexec_roots)
        return types.SimpleNamespace(f_flag=NOEXEC if hit else 0)
    return fake


def test_hf_home_on_noexec_mount_is_reported_with_the_fix(tmp_path, linux_flag, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = tmp_path / "workspace"
    ws.mkdir()
    env = {"HF_HOME": str(ws / "hf"), "TRITON_CACHE_DIR": str(tmp_path / "triton")}
    probs = pf.environment_problems(env=env, statvfs=_statvfs([ws]))
    assert len(probs) == 1 and "HF_HOME" in probs[0] and "export HF_HOME=" in probs[0]


def test_triton_and_unsloth_caches_checked_too(tmp_path, linux_flag, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = {"HF_HOME": "/nonexistent-root/hf", "TRITON_CACHE_DIR": str(tmp_path / "t")}
    probs = pf.environment_problems(env=env, statvfs=_statvfs([tmp_path]))
    assert any("TRITON_CACHE_DIR" in p for p in probs)
    assert any("unsloth compiled cache" in p for p in probs)


def test_exec_mounts_and_non_linux_are_quiet(tmp_path, linux_flag, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert pf.environment_problems(env={"HF_HOME": str(tmp_path)}, statvfs=_statvfs([])) == []
    monkeypatch.delattr(os, "ST_NOEXEC", raising=False)
    assert pf.environment_problems(env={"HF_HOME": str(tmp_path)},
                                   statvfs=_statvfs([tmp_path])) == []


def test_offline_without_cached_model_is_reported(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = {"HF_HUB_OFFLINE": "1", "HF_HOME": str(tmp_path)}
    probs = pf.environment_problems("Qwen/Qwen3-0.6B", env=env, statvfs=_statvfs([]),
                                    is_cached=lambda r: False)
    assert probs and "HF_HUB_OFFLINE" in probs[-1] and "hf download Qwen/Qwen3-0.6B" in probs[-1]


@pytest.mark.parametrize("env,cached,model", [
    ({"HF_HUB_OFFLINE": "1"}, True, "Qwen/Qwen3-0.6B"),        # in the cache
    ({"HF_HUB_OFFLINE": "0"}, False, "Qwen/Qwen3-0.6B"),       # online
    ({"HF_HUB_OFFLINE": "1"}, None, "Qwen/Qwen3-0.6B"),        # cannot tell
])
def test_offline_quiet_cases(tmp_path, monkeypatch, env, cached, model):
    monkeypatch.chdir(tmp_path)
    env = {**env, "HF_HOME": str(tmp_path)}
    assert pf.environment_problems(model, env=env, statvfs=_statvfs([]),
                                   is_cached=lambda r: cached) == []


def test_offline_local_folder_is_fine(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = {"HF_HUB_OFFLINE": "1", "HF_HOME": str(tmp_path)}
    assert pf.environment_problems(str(tmp_path), env=env, statvfs=_statvfs([]),
                                   is_cached=lambda r: False) == []
