"""Setup problems found before the model download: noexec cache mounts and
HF_HUB_OFFLINE without a cached model (B300 status page)."""
import os
import sys
import types

import pytest

from praisonai_train import preflight as pf

NOEXEC = 8


@pytest.fixture(autouse=True)
def no_kernels_package(monkeypatch):
    """Tests opt in to the `kernels` package; the test venv may have it."""
    monkeypatch.setattr(pf, "_kernels_installed", lambda: False, raising=False)


@pytest.fixture
def linux_flag(monkeypatch):
    monkeypatch.setattr(os, "ST_NOEXEC", NOEXEC, raising=False)


def _statvfs(noexec_roots):
    def fake(path):
        hit = any(str(path).startswith(str(r)) for r in noexec_roots)
        return types.SimpleNamespace(f_flag=NOEXEC if hit else 0)
    return fake


def test_hf_home_on_noexec_is_quiet_with_exec_compiler_caches(tmp_path, linux_flag, monkeypatch):
    monkeypatch.chdir(tmp_path)
    weights = tmp_path / "weights"
    weights.mkdir()
    env = {"HF_HOME": str(weights), "TRITON_CACHE_DIR": str(tmp_path / "triton")}
    assert pf.environment_problems(env=env, statvfs=_statvfs([weights])) == []


def test_noexec_respects_triton_home_and_unsloth_override(tmp_path, linux_flag, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = tmp_path / "workspace"
    ws.mkdir()
    triton = ws / ".triton" / "cache"
    triton.mkdir(parents=True)
    env = {"TRITON_HOME": str(ws), "UNSLOTH_COMPILE_LOCATION": str(ws / "compiled")}
    probs = pf.environment_problems(env=env, statvfs=_statvfs([ws]))
    assert len(probs) == 2
    assert any("TRITON_CACHE_DIR" in p and str(triton) in p for p in probs)
    assert any("UNSLOTH_COMPILE_LOCATION" in p for p in probs)


def test_missing_relative_cache_uses_working_directory_mount(tmp_path, linux_flag, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = {"TRITON_CACHE_DIR": "relative", "UNSLOTH_COMPILE_LOCATION": "compiled"}
    probs = pf.environment_problems(env=env, statvfs=_statvfs([tmp_path]))
    assert len(probs) == 2
    assert any("TRITON_CACHE_DIR" in p and "relative" in p for p in probs)


def test_offline_probe_works_on_platforms_without_statvfs(monkeypatch, linux_flag):
    monkeypatch.delattr(os, "statvfs", raising=False)
    probs = pf.environment_problems("Qwen/Qwen3-0.6B", env={"HF_HUB_OFFLINE": "1"},
                                    is_cached=lambda *a, **k: False)
    assert len(probs) == 1 and "HF_HUB_OFFLINE" in probs[0]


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
                                    is_cached=lambda *a, **k: False)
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
                                   is_cached=lambda *a, **k: cached) == []


def test_offline_local_folder_is_fine(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = {"HF_HUB_OFFLINE": "1", "HF_HOME": str(tmp_path)}
    assert pf.environment_problems(str(tmp_path), env=env, statvfs=_statvfs([]),
                                   is_cached=lambda *a, **k: False) == []


def test_offline_probe_uses_requested_revision_and_cache(tmp_path, monkeypatch):
    hub = types.ModuleType("huggingface_hub")
    seen = []

    def lookup(repo, filename, *, revision=None, cache_dir=None):
        seen.append((repo, filename, revision, cache_dir))
        cached = (revision, filename) in {
            ("release-1", "config.json"), ("adapter", "adapter_config.json"),
        }
        return f"/cached/{filename}" if cached else None

    hub.try_to_load_from_cache = lookup
    monkeypatch.setitem(sys.modules, hub.__name__, hub)
    options = {"env": {"HF_HUB_OFFLINE": "1"}, "statvfs": _statvfs([]),
               "cache_dir": tmp_path / "cache dir"}
    repo = "Qwen/Qwen3-0.6B"
    assert pf.environment_problems(repo, revision="release-1", **options) == []
    probs = pf.environment_problems(repo, revision="release-2", **options)
    assert len(probs) == 1 and "hf download Qwen/Qwen3-0.6B --revision release-2" in probs[0]
    assert pf.environment_problems(repo, revision="adapter", **options) == []
    assert [(filename, revision) for _, filename, revision, _ in seen] == [
        ("config.json", "release-1"),
        ("config.json", "release-2"), ("adapter_config.json", "release-2"),
        ("config.json", "adapter"), ("adapter_config.json", "adapter"),
    ]
    assert all(model == repo and cache == options["cache_dir"] for model, _, _, cache in seen)


# --- the `kernels` package (hub kernels such as kernels-community/activation) ---
# B300 run, 8 Dec 2026: HF_HOME=/dev/shm/hf (noexec) made the kernel .so fail
# with "failed to map segment"; HF_HUB_OFFLINE=1 blocked the kernel download.


@pytest.fixture
def kernels_package(monkeypatch):
    monkeypatch.setattr(pf, "_kernels_installed", lambda: True, raising=False)


def test_kernels_cache_on_noexec_is_reported(tmp_path, linux_flag, kernels_package, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shm = tmp_path / "shm"
    shm.mkdir()
    env = {"HF_HOME": str(shm / "hf"), "TRITON_CACHE_DIR": str(tmp_path / "triton")}
    probs = pf.environment_problems(env=env, statvfs=_statvfs([shm]))
    assert len(probs) == 1
    assert "KERNELS_CACHE" in probs[0] and str(shm / "hf" / "hub") in probs[0]


def test_kernels_cache_follows_kernels_cache_variable(tmp_path, linux_flag, kernels_package,
                                                      monkeypatch):
    monkeypatch.chdir(tmp_path)
    shm, disk = tmp_path / "shm", tmp_path / "disk"
    shm.mkdir()
    disk.mkdir()
    env = {"HF_HOME": str(shm), "KERNELS_CACHE": str(disk / "kernels"),
           "TRITON_CACHE_DIR": str(disk / "triton")}
    assert pf.environment_problems(env=env, statvfs=_statvfs([shm])) == []


def test_offline_without_cached_hub_kernels_is_reported(tmp_path, kernels_package, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = {"HF_HUB_OFFLINE": "1", "HF_HOME": str(tmp_path / "hf")}
    probs = pf.environment_problems(env=env, statvfs=_statvfs([]))
    assert len(probs) == 1
    assert "HF_HUB_OFFLINE" in probs[0] and "kernels-community" in probs[0]


def test_offline_with_cached_hub_kernels_is_quiet(tmp_path, kernels_package, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "hf" / "hub" / "models--kernels-community--activation").mkdir(parents=True)
    env = {"HF_HUB_OFFLINE": "1", "HF_HOME": str(tmp_path / "hf")}
    assert pf.environment_problems(env=env, statvfs=_statvfs([])) == []


def test_offline_without_kernels_package_is_quiet(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env = {"HF_HUB_OFFLINE": "1", "HF_HOME": str(tmp_path / "hf")}
    assert pf.environment_problems(env=env, statvfs=_statvfs([])) == []
