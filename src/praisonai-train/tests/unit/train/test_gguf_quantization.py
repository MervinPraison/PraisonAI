"""GGUF quantization normalization, validation, alias resolution, and forwarding."""

import os
import subprocess
import types
from pathlib import Path

import pytest

from praisonai_train.train import _export_preflight as pre
from praisonai_train.train import _llamacpp, _ollama
from praisonai_train.train.llm import trainer as trainer_mod
from praisonai_train.train.llm.trainer import TrainModel
from praisonai_train.train_vision import TrainVisionModel
from praisonai_train.upload_vision import UploadVisionModel

GB = 1024 ** 3


# ------------------------------------------------------------------ normalization & validation
@pytest.mark.parametrize("raw, expected", [
    ("q4_k_m", "q4_k_m"),
    ("Q4_K_M", "q4_k_m"),
    ("  q8_0  ", "q8_0"),
    (["Q5_K_M"], "q5_k_m"),
    ((" iq4_xs ",), "iq4_xs"),
    (None, None),
])
def test_normalize_quantization_method_valid(raw, expected):
    assert pre.normalize_quantization_method(raw) == expected


@pytest.mark.parametrize("alias, canonical", [
    ("not_quantized", "f16"),
    ("NOT_QUANTIZED", "f16"),
    ("fast_quantized", "q8_0"),
    ("quantized", "q4_k_m"),
    (["fast_quantized"], "q8_0"),
])
def test_normalize_quantization_method_resolves_aliases(alias, canonical):
    assert pre.normalize_quantization_method(alias, resolve_alias=True) == canonical


def test_normalize_quantization_method_default_for_none():
    assert pre.normalize_quantization_method(None, default="q4_k_m") == "q4_k_m"
    assert pre.normalize_quantization_method([None], default="q4_k_m") == "q4_k_m"


@pytest.mark.parametrize("bad", ["q4km", "", "   ", ["q4_k_m", "q8_0"], [], 123, True])
def test_normalize_quantization_method_rejects_invalid(bad):
    with pytest.raises(ValueError, match="quantization_method .* is not valid"):
        pre.normalize_quantization_method(bad)


@pytest.mark.parametrize("raw, expected", [
    (None, "f16"),
    (" F16 ", "f16"),
    (["Q8_0"], "q8_0"),
    ("AUTO", "auto"),
])
def test_lora_gguf_outtype_normalizes(raw, expected):
    assert pre.lora_gguf_outtype(raw) == expected


@pytest.mark.parametrize("bad", ["", "   ", ["f16", "q8_0"], 42])
def test_lora_gguf_outtype_rejects_invalid(bad):
    with pytest.raises(ValueError, match="LoRA GGUF type"):
        pre.lora_gguf_outtype(bad)


# ------------------------------------------------------------------ preflight sizing & aliases
def test_quant_ratio_and_disk_plan_resolve_unsloth_aliases():
    assert pre.quant_ratio("fast_quantized") == pre.quant_ratio("q8_0")
    assert pre.quant_ratio("not_quantized") == pre.quant_ratio("f16")
    assert pre.quant_ratio("quantized") == pre.quant_ratio("q4_k_m")
    # Every valid quant has an explicit ratio (no accidental fallback to q8_0 for small quants).
    assert pre.quant_ratio("iq1_s") < pre.quant_ratio("iq2_xxs") < pre.quant_ratio("q4_k_m")
    assert pre.quant_ratio("q4_k") == pre.quant_ratio("q4_k_m")
    assert pre.quant_ratio("q5_k") == pre.quant_ratio("q5_k_m")

    # not_quantized == f16 -> no redundant third GGUF step on the unsloth route.
    unsloth_plan = pre.disk_plan(100 * GB, "not_quantized", "unsloth")
    assert set(unsloth_plan.steps) == {"16-bit merge", "BF16 GGUF (intermediate)"}

    # fast_quantized == q8_0 -> single-step direct conversion (no intermediate).
    direct_plan = pre.disk_plan(100 * GB, "fast_quantized", "direct")
    assert set(direct_plan.steps) == {"16-bit merge", "q8_0 GGUF"}


# ------------------------------------------------------------------ direct llama.cpp export
@pytest.mark.parametrize("alias, expected_outtype, expected_name", [
    ("fast_quantized", "q8_0", "m.Q8_0.gguf"),
    ("not_quantized", "f16", "m.F16.gguf"),
])
def test_direct_export_resolves_one_step_aliases(tmp_path, alias, expected_outtype, expected_name):
    ran = []

    def run(cmd, **kw):
        ran.append(cmd)
        Path(cmd[cmd.index("--outfile") + 1]).write_text("gguf")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    out = _llamacpp.export_gguf_direct(
        tmp_path, tmp_path / "out", alias, name="m",
        python="py", convert_script="c.py", run=run,
    )
    assert len(ran) == 1
    assert ran[0][ran[0].index("--outtype") + 1] == expected_outtype
    assert out == tmp_path / "out" / expected_name


def test_direct_export_resolves_quantized_alias_and_forwards_imatrix(tmp_path):
    ran = []

    def run(cmd, **kw):
        ran.append(cmd)
        dst = cmd[cmd.index("--outfile") + 1] if "--outfile" in cmd else cmd[-2]
        Path(dst).write_text("gguf")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    out = _llamacpp.export_gguf_direct(
        tmp_path, tmp_path / "out", "QUANTIZED", name="m",
        python="py", convert_script="c.py", quantize_bin="llama-quantize",
        imatrix_file="/tmp/imatrix.dat", run=run,
    )
    assert out == tmp_path / "out" / "m.Q4_K_M.gguf"
    assert ran[1][:3] == ["llama-quantize", "--imatrix", "/tmp/imatrix.dat"]
    assert ran[1][-1] == "Q4_K_M"


def test_direct_export_rejects_invalid_quant_before_converting(tmp_path):
    def fail_if_called(*a, **kw):
        pytest.fail("convert_hf_to_gguf.py must not run for an invalid quant")

    with pytest.raises(ValueError, match="quantization_method 'q4km' is not valid"):
        _llamacpp.export_gguf_direct(
            tmp_path, tmp_path / "out", "q4km",
            python="py", convert_script="c.py", quantize_bin="q", run=fail_if_called,
        )


# ------------------------------------------------------------------ TrainModel GGUF & Ollama
class _FakeModel:
    def __init__(self):
        self.calls = []

    def parameters(self):
        return []

    def save_pretrained_gguf(self, path, tok, **kw):
        self.calls.append((path, kw))
        os.makedirs(path, exist_ok=True)
        q = str(kw["quantization_method"]).upper()
        Path(path, f"unsloth.{q}.gguf").write_text("gguf")


def _tm(tmp_path, **cfg):
    tm = TrainModel.__new__(TrainModel)
    tm.config = {"model_name": "unsloth/Qwen2.5-7B", "hf_model_name": str(tmp_path / "out"), **cfg}
    tm.model = _FakeModel()
    tm.hf_tokenizer = None
    tm.processor = None
    return tm


def test_for_export_normalizes_uppercase_and_whitespace(monkeypatch):
    monkeypatch.setattr(trainer_mod, "_lazy_import_training_deps", lambda: None)
    monkeypatch.setattr(trainer_mod, "torch", types.SimpleNamespace(
        device=lambda *a: None, cuda=types.SimpleNamespace(is_available=lambda: False)),
        raising=False)
    tm = TrainModel.for_export({"model_name": "m", "quantization_method": "  Q4_K_M  "})
    assert tm.config["quantization_method"] == "q4_k_m"


def test_save_model_gguf_validates_normalizes_and_handles_none(tmp_path, monkeypatch):
    monkeypatch.setattr(pre, "free_bytes", lambda d: 1000 * GB)
    monkeypatch.setattr(pre, "memory_info", lambda: pre.MemoryInfo("host", available=1000 * GB))
    monkeypatch.setattr(pre, "gpu_processes", lambda: [])

    # Explicit None defaults to q4_k_m instead of leaking None to Unsloth.
    tm_none = _tm(tmp_path, quantization_method=None, model_size_gb=1)
    tm_none.save_model_gguf()
    assert tm_none.model.calls[0][1] == {"quantization_method": "q4_k_m"}
    assert tm_none._existing_gguf(str(tmp_path / "out")) is not None

    # Uppercase + alias + imatrix_file are normalized and forwarded.
    tm_alias = _tm(tmp_path / "a", quantization_method=" FAST_QUANTIZED ",
                   imatrix_file="/data/imatrix.dat", model_size_gb=1)
    tm_alias.save_model_gguf()
    assert tm_alias.model.calls[0][1] == {
        "quantization_method": "q8_0",
        "imatrix_file": "/data/imatrix.dat",
    }
    assert tm_alias._existing_gguf(str(tmp_path / "a" / "out")) is not None

    # Invalid quant is rejected even when save_model_gguf is called directly.
    tm_bad = _tm(tmp_path / "b", quantization_method="bogus_quant", model_size_gb=1)
    with pytest.raises(ValueError, match="quantization_method 'bogus_quant' is not valid"):
        tm_bad.save_model_gguf()
    assert tm_bad.model.calls == []


def test_llm_ollama_export_resolves_quant_alias(monkeypatch):
    captured = {}
    monkeypatch.setattr(_ollama, "ollama_cli_available", lambda: True)
    monkeypatch.setattr(_ollama, "create_and_push_ollama_model",
                        lambda *a, **k: captured.update(k))
    tm = TrainModel.__new__(TrainModel)
    tm.config = {"model_name": "unsloth/Qwen2.5-7B", "hf_model_name": "out",
                 "ollama_model": "me/m", "quantization_method": "FAST_QUANTIZED"}
    tm.hf_tokenizer = None
    tm.create_and_push_ollama_model()
    assert captured["quantization"] == "q8_0"


# ------------------------------------------------------------------ Vision GGUF & Ollama
def test_vision_save_model_gguf_honours_config_quantization():
    calls = []
    model = types.SimpleNamespace(
        save_pretrained_gguf=lambda path, tok, **kw: calls.append((path, tok, kw))
    )
    vm = TrainVisionModel.__new__(TrainVisionModel)
    vm.config = {"hf_model_name": "out_dir", "quantization_method": " Q8_0 "}
    vm.model, vm.hf_tokenizer = model, "tok"
    vm.save_model_gguf()
    assert calls == [("out_dir", "tok", {"quantization_method": "q8_0"})]

    # Explicit None falls back to q4_k_m.
    calls.clear()
    vm.config = {"hf_model_name": "out_dir", "quantization_method": None}
    vm.save_model_gguf()
    assert calls == [("out_dir", "tok", {"quantization_method": "q4_k_m"})]

    # Invalid quant raises before calling save_pretrained_gguf.
    calls.clear()
    vm.config = {"hf_model_name": "out_dir", "quantization_method": "not_a_quant"}
    with pytest.raises(ValueError, match="quantization_method 'not_a_quant' is not valid"):
        vm.save_model_gguf()
    assert calls == []


@pytest.mark.parametrize("cls", [TrainVisionModel, UploadVisionModel])
def test_vision_ollama_export_forwards_normalized_quantization(monkeypatch, cls):
    captured = {}
    monkeypatch.setattr(_ollama, "create_and_push_ollama_model",
                        lambda *a, **k: captured.update(args=a, kwargs=k))
    inst = cls.__new__(cls)
    inst.config = {
        "model_name": "llava-hf/llava-1.5-7b-hf",
        "hf_model_name": "me/vlm",
        "ollama_model": "me/vlm",
        "quantization_method": "FAST_QUANTIZED",
    }
    inst.hf_tokenizer = None
    inst.create_and_push_ollama_model()
    assert captured["args"][1] == "latest"
    assert captured["kwargs"]["quantization"] == "q8_0"


# ------------------------------------------------------------------ Ollama --quantize guard
@pytest.mark.parametrize("raw, modelfile, expected", [
    ("q4_k_m", "FROM ./model\n", "q4_k_m"),
    ("Q4_K_S", "FROM ./model\n", "q4_k_s"),
    ("FAST_QUANTIZED", "FROM ./model\n", "q8_0"),
    ("not_quantized", "FROM ./model\n", "f16"),
    ("f32", "FROM ./model.F16.gguf\n", "f32"),
    ("q4_k_m", "FROM ./model.F16.gguf\n", "q4_k_m"),
    ("q5_k_m", "FROM ./model\n", None),
    ("iq4_xs", "FROM ./model\n", None),
    ("bf16", "FROM ./model\n", None),
    ("q4_k_m", "FROM ./model.Q4_K_M.gguf\n", None),
    ("q8_0", "FROM ./model.gguf\n", None),
    (None, "FROM ./model\n", None),
])
def test_ollama_create_quantization_guards_supported_and_unquantized(raw, modelfile, expected):
    assert pre.ollama_create_quantization(raw, modelfile_content=modelfile) == expected


def test_ollama_create_omits_quantize_flag_for_unsupported_or_quantized_gguf(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_ollama, "ollama_cli_available", lambda: True)
    monkeypatch.setattr(_ollama, "_check_ollama_disk", lambda *_a, **_k: None)
    monkeypatch.setattr(_ollama, "ensure_ollama_running", lambda *_a, **_k: None)
    seen = []

    def fake_run(cmd, **kw):
        if "create" in cmd:
            seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(_ollama.subprocess, "run", fake_run)

    for quant, mf in (
        ("q5_k_m", "FROM ./model\n"),
        ("iq4_xs", "FROM ./model\n"),
        ("q4_k_m", "FROM ./model.Q4_K_M.gguf\n"),
    ):
        _ollama.create_and_push_ollama_model(
            "me/m", "latest", mf, quantization=quant, push=False,
        )
    assert len(seen) == 3
    assert all("--quantize" not in cmd for cmd in seen)


@pytest.mark.parametrize("quant", ["q5_k_m", "iq4_xs"])
@pytest.mark.parametrize("cls", [TrainModel, TrainVisionModel, UploadVisionModel])
def test_trainers_omit_unsupported_ollama_create_quant(monkeypatch, cls, quant):
    captured = {}
    monkeypatch.setattr(_ollama, "ollama_cli_available", lambda: True)
    monkeypatch.setattr(_ollama, "create_and_push_ollama_model",
                        lambda *a, **k: captured.update(k))
    inst = cls.__new__(cls)
    inst.config = {
        "model_name": "llava-hf/llava-1.5-7b-hf",
        "hf_model_name": "me/m",
        "ollama_model": "me/m",
        "quantization_method": quant,
    }
    inst.hf_tokenizer = None
    inst.create_and_push_ollama_model()
    assert captured["quantization"] is None


# ------------------------------------------------------------------ direct imatrix_file guard
@pytest.mark.parametrize("bad_imatrix", [True, 123, ["a.dat"]])
def test_direct_export_rejects_non_path_imatrix_before_converting(tmp_path, bad_imatrix):
    def fail_if_called(*a, **kw):
        pytest.fail("convert_hf_to_gguf.py must not run with invalid imatrix_file")

    with pytest.raises(ValueError, match="imatrix"):
        _llamacpp.export_gguf_direct(
            tmp_path, tmp_path / "out", "q4_k_m",
            python="py", convert_script="c.py", quantize_bin="q",
            imatrix_file=bad_imatrix, run=fail_if_called,
        )
    with pytest.raises(ValueError, match="imatrix"):
        _llamacpp.build_quantize_cmd("llama-quantize", "in.gguf", "out.gguf", "q4_k_m",
                                     imatrix_file=bad_imatrix)


def test_build_quantize_cmd_allows_false_and_pathlike_imatrix(tmp_path):
    cmd_false = _llamacpp.build_quantize_cmd(
        "llama-quantize", "in.gguf", "out.gguf", "q4_k_m", imatrix_file=False)
    assert "--imatrix" not in cmd_false
    cmd_path = _llamacpp.build_quantize_cmd(
        "llama-quantize", "in.gguf", "out.gguf", "q4_k_m",
        imatrix_file=tmp_path / "imatrix.dat")
    assert cmd_path[:3] == ["llama-quantize", "--imatrix", str(tmp_path / "imatrix.dat")]


def test_save_gguf_direct_rejects_boolean_imatrix_before_merging(tmp_path, monkeypatch):
    tm = _tm(tmp_path, quantization_method="iq4_xs", imatrix_file=True,
             gguf_route="direct", model_size_gb=1)
    merged_called = []
    tm.model.save_pretrained_merged = lambda *a, **kw: merged_called.append((a, kw))

    with pytest.raises(ValueError, match="imatrix_file=True.*direct llama\\.cpp"):
        tm._save_gguf_direct(str(tmp_path / "out"))
    assert merged_called == []

    monkeypatch.setattr(pre, "free_bytes", lambda d: 1000 * GB)
    monkeypatch.setattr(pre, "memory_info", lambda: pre.MemoryInfo("host", available=1000 * GB))
    monkeypatch.setattr(pre, "gpu_processes", lambda: [])
    monkeypatch.setattr(_llamacpp, "direct_route_available", lambda: True)
    with pytest.raises(ValueError, match="imatrix_file=True.*direct llama\\.cpp"):
        tm.save_model_gguf()
    assert merged_called == []

    # Unsloth route still forwards boolean imatrix_file=True for auto-download.
    tm_unsloth = _tm(tmp_path / "u", quantization_method="iq4_xs", imatrix_file=True,
                     gguf_route="unsloth", model_size_gb=1)
    tm_unsloth.save_model_gguf()
    assert tm_unsloth.model.calls[0][1] == {
        "quantization_method": "iq4_xs",
        "imatrix_file": True,
    }
