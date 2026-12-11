"""gguf_lora on the export command: its outtypes are accepted, Ollama is refused,
and an adapter push does not print an `ollama run` line that cannot work."""
import sys
import types

import pytest

from praisonai_train.train.llm import trainer as trainer_mod
from praisonai_train.train.llm.trainer import TrainModel


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(trainer_mod, "_lazy_import_training_deps", lambda: None)
    monkeypatch.setattr(trainer_mod, "torch", types.SimpleNamespace(
        device=lambda *a: None, cuda=types.SimpleNamespace(is_available=lambda: False)),
        raising=False)


@pytest.mark.parametrize("quant", ["auto", "bf16", "q8_0"])
def test_export_accepts_every_lora_outtype(no_gpu, quant):
    TrainModel.for_export({"model_name": "m", "gguf_lora": True, "quantization_method": quant})


def test_export_refuses_a_merged_only_quant_with_gguf_lora(no_gpu):
    with pytest.raises(ValueError, match="LoRA GGUF type"):
        TrainModel.for_export({"model_name": "m", "gguf_lora": True,
                               "quantization_method": "q4_k_m"})


def test_export_without_gguf_lora_still_checks_merged_quants(no_gpu):
    with pytest.raises(ValueError, match="not valid"):
        TrainModel.for_export({"model_name": "m", "quantization_method": "auto"})


def test_ollama_export_refuses_a_lora_adapter(no_gpu, monkeypatch):
    tm = TrainModel.for_export({"model_name": "m", "gguf_lora": True,
                                "hf_model_name": "me/m", "ollama_model": "me/m"})
    monkeypatch.setattr("praisonai_train.train._ollama.ollama_cli_available", lambda: False)
    monkeypatch.setattr(tm, "save_model_gguf", lambda *a, **k: pytest.fail("exported an adapter"))
    with pytest.raises(ValueError, match="gguf_lora"):
        tm.create_and_push_ollama_model()


def test_adapter_push_prints_no_ollama_run_line(no_gpu, monkeypatch, capsys):
    utils = types.ModuleType("huggingface_hub.utils")
    utils.HfHubHTTPError = type("HfHubHTTPError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils)
    tm = TrainModel.for_export({"model_name": "m", "gguf_lora": True, "hf_model_name": "me/m"})
    monkeypatch.setattr(tm, "_upload_gguf", lambda repo, path: None)
    tm.push_model_gguf(saved_gguf="/tmp/adapter-f16.gguf")
    out = capsys.readouterr().out
    assert "adapter-f16.gguf" in out and "ollama run" not in out
