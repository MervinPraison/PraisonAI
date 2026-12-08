"""The CUDA-arch check never blocks a ROCm build or a host without CUDA by mistake."""
import types

import pytest

from praisonai_train import preflight as pf


def _trainer(monkeypatch, torch_ns, config):
    from praisonai_train.train.llm import trainer as trainer_mod
    monkeypatch.setattr(trainer_mod, "torch", torch_ns, raising=False)
    monkeypatch.setattr("praisonai_train.train.backend.mlx_available", lambda: False)
    monkeypatch.setattr("praisonai_train.preflight.build_tool_problems", lambda *a, **k: [])
    monkeypatch.setattr("praisonai_train.preflight.environment_problems", lambda *a, **k: [])
    obj = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    obj.config = {"model_name": "unsloth/Qwen3-0.6B", "max_seq_length": 512,
                  "dataset": [{"name": "x"}], "huggingface_save": False, **config}
    return obj


def test_rocm_arch_list_is_not_refused():
    # MI300X: capability (9, 4), arch list of gfx targets, no sm_/compute_ entries.
    assert pf.cuda_arch_problem((9, 4), ["gfx90a", "gfx942", "gfx1100"]) is None


def test_a_cuda_build_without_this_gpu_is_still_refused():
    assert pf.cuda_arch_problem((10, 3), ["sm_80", "sm_90"]) is not None


def test_rocm_torch_passes_validate_config(monkeypatch):
    cuda = types.SimpleNamespace(is_available=lambda: True,
                                 get_device_capability=lambda *a: (9, 4),
                                 get_arch_list=lambda: ["gfx90a", "gfx942"])
    torch_ns = types.SimpleNamespace(cuda=cuda, __version__="2.9.0+rocm6.4",
                                     version=types.SimpleNamespace(hip="6.4"))
    _trainer(monkeypatch, torch_ns, {}).validate_config()


def test_forced_cuda_backend_without_cuda_is_a_clear_error(monkeypatch):
    def no_cuda(*a):
        raise AssertionError("Torch not compiled with CUDA enabled")
    cuda = types.SimpleNamespace(is_available=lambda: False, get_device_capability=no_cuda,
                                 get_arch_list=lambda: [])
    torch_ns = types.SimpleNamespace(cuda=cuda, __version__="2.9.0+cpu")
    with pytest.raises(ValueError, match="CUDA"):
        _trainer(monkeypatch, torch_ns, {"backend": "cuda"}).validate_config()
