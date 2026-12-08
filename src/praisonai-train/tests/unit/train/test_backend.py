"""backend.resolve: config first, then MLX on an Apple Silicon Mac, CUDA, CPU."""
import pytest

from praisonai_train.train import backend


def test_explicit_backend_wins_and_bad_names_are_refused(monkeypatch):
    monkeypatch.setattr(backend, "mlx_available", lambda: False)
    assert backend.resolve({"backend": "cpu"}) == "cpu"
    assert backend.resolve({"backend": "CUDA"}) == "cuda"
    with pytest.raises(ValueError, match="backend must be one of"):
        backend.resolve({"backend": "tpu"})
    with pytest.raises(ValueError, match="praisonai-train\\[mlx\\]"):
        backend.resolve({"backend": "mlx"})


def test_auto_prefers_mlx_then_cuda_then_cpu(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(backend, "mlx_available", lambda: True)
    assert backend.resolve({}) == "mlx" and backend.resolve(None) == "mlx"
    monkeypatch.setattr(backend, "mlx_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert backend.resolve({"backend": "auto"}) == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert backend.resolve({}) == "cpu"


def test_mlx_only_on_apple_silicon(monkeypatch):
    monkeypatch.setattr(backend.sys, "platform", "linux")
    assert not backend.apple_silicon() and not backend.mlx_available()


def test_llm_trainer_refuses_cpu_with_the_mac_hint(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from praisonai_train.train.llm import trainer as llm
    monkeypatch.setattr(backend, "mlx_available", lambda: False)
    monkeypatch.setattr(backend, "apple_silicon", lambda: True)
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(llm, "torch", torch, raising=False)  # the trainer loads it lazily
    t = llm.TrainModel.__new__(llm.TrainModel)
    t.config = {"model_name": "m", "max_seq_length": 8, "dataset": [{"name": "d"}],
                "output_dir": str(tmp_path)}
    with pytest.raises(ValueError, match="Apple Silicon Mac.*praisonai-train\\[mlx\\]"):
        t.validate_config()
