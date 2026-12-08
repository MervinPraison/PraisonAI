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
    monkeypatch.setattr(backend, "mlx_available", lambda: True)
    assert backend.resolve({}, cuda=lambda: True) == "mlx" and backend.resolve(None) == "mlx"
    monkeypatch.setattr(backend, "mlx_available", lambda: False)
    assert backend.resolve({"backend": "auto"}, cuda=lambda: True) == "cuda"
    assert backend.resolve({}, cuda=lambda: False) == "cpu"


def test_mlx_only_on_apple_silicon(monkeypatch):
    monkeypatch.setattr(backend.sys, "platform", "linux")
    assert not backend.apple_silicon() and not backend.mlx_available()


def test_llm_trainer_refuses_cpu_with_the_mac_hint(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from praisonai_train.train.llm import trainer as llm
    monkeypatch.setattr(backend, "mlx_available", lambda: False)
    monkeypatch.setattr(backend, "apple_silicon", lambda: True)
    no_gpu = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setattr(llm, "torch", no_gpu, raising=False)  # the trainer loads it lazily
    t = llm.TrainModel.__new__(llm.TrainModel)
    t.config = {"model_name": "m", "max_seq_length": 8, "dataset": [{"name": "d"}],
                "output_dir": str(tmp_path)}
    with pytest.raises(ValueError, match="Apple Silicon Mac.*praisonai-train\\[mlx\\]"):
        t.validate_config()


def test_llm_trainer_knows_the_backend_key(monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace
    from praisonai_train.train.llm import trainer as llm
    monkeypatch.setattr(backend, "mlx_available", lambda: True)
    no_gpu = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setattr(llm, "torch", no_gpu, raising=False)
    t = llm.TrainModel.__new__(llm.TrainModel)
    t.config = {"model_name": "m", "max_seq_length": 8, "dataset": [{"name": "d"}],
                "output_dir": str(tmp_path), "backend": "mlx"}
    t.validate_config()
    assert t.backend == "mlx"
    assert "unrecognized config key" not in capsys.readouterr().out


@pytest.mark.parametrize("trainer_path, cls, method", [
    ("praisonai_train.train.classification.trainer", "ClassificationTrainer", "_use_unsloth"),
    ("praisonai_train.train.embedding.trainer", "EmbeddingTrainer", "_use_unsloth"),
    ("praisonai_train.train.speech.trainer", "SpeechTrainer", "_use_unsloth"),
])
def test_task_trainers_skip_unsloth_classes_on_mlx(monkeypatch, trainer_path, cls, method):
    """On MLX unsloth hands back MLX models; the PyTorch task trainers must use
    their transformers path (the Mac GPU through MPS) instead."""
    import importlib
    mod = importlib.import_module(trainer_path)
    monkeypatch.setattr(backend, "mlx_available", lambda: True)
    t = getattr(mod, cls)(config={"model_name": "m", "dataset": "d"})
    assert getattr(t, method)() is False


def test_tts_skips_unsloth_on_mlx(monkeypatch):
    from praisonai_train.train.tts import trainer as tts
    monkeypatch.setattr(backend, "mlx_available", lambda: True)
    t = tts.TTSTrainer(config={"model_name": "m", "dataset": "d", "tts_format": "orpheus"})
    assert t._unsloth(native=False) is None
