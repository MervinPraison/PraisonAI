"""LoRA on a GGUF base, and the adapter exported as a GGUF LoRA.

unsloth loads a GGUF with ``from_pretrained(..., gguf_file=..., gguf_packed=...)``
(unsloth/models/loader.py, check_gguf_packed_request in
unsloth/models/gguf_packed.py) and writes an adapter as a GGUF LoRA with
``save_pretrained_gguf(..., save_method="lora")`` (unsloth/save.py
_unsloth_save_lora_gguf, outtypes _LORA_GGUF_OUTTYPES). Both were reachable only
through ``model_kwargs:``, and a bad LoRA outtype was silently replaced by f16.
"""

import os
from pathlib import Path

import pytest

from praisonai_train import preflight
from praisonai_train.train import _export_preflight as pre
from praisonai_train.train.llm import model_compat
from praisonai_train.train.llm.trainer import TrainModel

_flag = lambda v, default=False: default if v is None else bool(v)


# ------------------------------------------------------------------ a. load
def test_gguf_keys_reach_the_loader():
    kw = model_compat.gguf_load_kwargs(
        {"gguf_file": "Qwen3-0.6B-Q8_0.gguf", "gguf_packed": True}, _flag)
    assert kw == {"gguf_file": "Qwen3-0.6B-Q8_0.gguf", "gguf_packed": True}


def test_nothing_passed_without_a_gguf_file():
    assert model_compat.gguf_load_kwargs({}, _flag) == {}


def test_dense_gguf_load_passes_only_the_file():
    kw = model_compat.gguf_load_kwargs({"gguf_file": "m.gguf"}, _flag)
    assert kw == {"gguf_file": "m.gguf"}


def test_packed_without_a_file_is_refused():
    with pytest.raises(ValueError, match="gguf_file"):
        model_compat.gguf_load_kwargs({"gguf_packed": True}, _flag)


@pytest.mark.parametrize("key", ["full_finetuning", "fast_inference", "load_in_fp8"])
def test_packed_refuses_what_unsloth_refuses(key):
    with pytest.raises(ValueError, match=key):
        model_compat.gguf_load_kwargs(
            {"gguf_file": "m.gguf", "gguf_packed": True, key: True}, _flag)


def test_gguf_with_vllm_is_refused():
    with pytest.raises(ValueError, match="fast_inference"):
        model_compat.gguf_load_kwargs({"gguf_file": "m.gguf", "fast_inference": True}, _flag)


def test_gguf_on_mlx_is_refused():
    with pytest.raises(ValueError, match="MLX"):
        model_compat.gguf_load_kwargs({"gguf_file": "m.gguf"}, _flag, backend="mlx")


@pytest.mark.parametrize("installed", [None, "0.9.0", "0.10.0"])
def test_prepare_model_checks_gguf_and_passes_the_file_to_the_loader(monkeypatch, installed):
    seen = {}

    class Stop(Exception):
        pass

    class Loader:
        @staticmethod
        def from_pretrained(model_name=None, max_seq_length=None, **kw):
            seen.update(kw, model_name=model_name)
            raise Stop

    tm = TrainModel.__new__(TrainModel)
    tm.config = {"model_name": "unsloth/Qwen3-0.6B-GGUF", "max_seq_length": 512,
                 "gguf_file": "Qwen3-0.6B-Q8_0.gguf", "gguf_packed": True}
    monkeypatch.setattr(tm, "_resolve_loader", lambda: Loader, raising=False)
    monkeypatch.setattr(preflight, "installed_version", lambda package: installed)
    if installed != "0.10.0":
        with pytest.raises(ImportError, match=r"gguf>=0\.10\.0"):
            tm.prepare_model()
        assert seen == {}
        return
    with pytest.raises(Stop):
        tm.prepare_model()
    assert seen["gguf_file"] == "Qwen3-0.6B-Q8_0.gguf"
    assert seen["gguf_packed"] is True


@pytest.mark.parametrize("key", ["gguf_file", "gguf_packed", "gguf_lora"])
def test_new_keys_are_known(key):
    assert key in TrainModel.KNOWN_KEYS


# ------------------------------------------------------------------ b. export
class FakeModel:
    def __init__(self):
        self.calls = []

    def parameters(self):
        return []

    def save_pretrained_gguf(self, path, tok, quantization_method=None, save_method=None):
        self.calls.append(("save", path, quantization_method, save_method))
        os.makedirs(path, exist_ok=True)
        out = Path(path, "adapter.gguf")
        out.write_text("gguf")
        return str(out)

    def push_to_hub_gguf(self, repo, tok, quantization_method=None, save_method=None, **kw):
        self.calls.append(("push", repo, quantization_method, save_method))

    def save_pretrained_merged(self, *a, **k):
        raise AssertionError("a LoRA GGUF export must not merge")


def _trainer(tmp_path, **cfg):
    tm = TrainModel.__new__(TrainModel)
    tm.config = {"model_name": "unsloth/Qwen3-0.6B", "hf_model_name": str(tmp_path / "out"),
                 "gguf_lora": True, **cfg}
    tm.model = FakeModel()
    tm.hf_tokenizer = None
    tm.processor = None
    return tm


def test_lora_export_writes_the_adapter_not_a_merge(tmp_path, monkeypatch):
    monkeypatch.setattr(pre, "memory_info", lambda: pre.MemoryInfo("host"))
    tm = _trainer(tmp_path)
    tm.save_model_gguf()
    assert tm.model.calls == [("save", str(tmp_path / "out"), "f16", "lora")]


def test_lora_export_runs_with_virtual_env_set_for_uv(tmp_path, monkeypatch):
    """unsloth's `uv pip install` needs VIRTUAL_ENV; it is set only during the export."""
    import sys
    monkeypatch.setattr(pre, "memory_info", lambda: pre.MemoryInfo("host"))
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.setattr(sys, "prefix", "/envs/train")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    seen = []
    tm = _trainer(tmp_path)
    orig = tm.model.save_pretrained_gguf
    tm.model.save_pretrained_gguf = lambda *a, **k: (seen.append(os.environ.get("VIRTUAL_ENV")),
                                                   orig(*a, **k))[1]
    tm.save_model_gguf()
    assert seen == ["/envs/train"] and "VIRTUAL_ENV" not in os.environ


def test_lora_push_uses_unsloths_lora_route(tmp_path, monkeypatch):
    tm = _trainer(tmp_path, hf_model_name="me/adapter-gguf", quantization_method="q8_0")
    from praisonai_train import _hub
    pushed = []  # unsloth's LoRA route, saved here and pushed through the privacy guard
    monkeypatch.setattr(_hub, "push_gguf", lambda model, saver, repo, cfg, **kw: pushed.append(
        (repo, kw["quantization_method"], kw["save_method"])))
    tm.push_model_gguf()
    assert pushed == [("me/adapter-gguf", "q8_0", "lora")]


@pytest.mark.parametrize("quant", ["q4_k_m", "iq2_xxs"])
def test_lora_export_refuses_an_outtype_unsloth_would_swap_for_f16(tmp_path, quant):
    tm = _trainer(tmp_path, quantization_method=quant)
    with pytest.raises(ValueError, match="f16"):
        tm.save_model_gguf()
    assert tm.model.calls == []


def test_lora_export_refuses_the_direct_route(tmp_path):
    tm = _trainer(tmp_path, gguf_route="direct")
    with pytest.raises(ValueError, match="gguf_route"):
        tm.save_model_gguf()


@pytest.mark.parametrize("extra,match", [
    ({"full_finetuning": True}, "full_finetuning"),
    ({"ollama_save": True, "ollama_model": "x"}, "ollama_save"),
])
def test_lora_export_refuses_unsupported_combinations(extra, match):
    with pytest.raises(ValueError, match=match):
        model_compat.gguf_lora_problems({"gguf_lora": True, **extra}, _flag)


def test_lora_outtypes_match_the_installed_unsloth():
    import importlib.util
    import ast
    spec = importlib.util.find_spec("unsloth")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("unsloth not installed here")
    src = Path(list(spec.submodule_search_locations)[0], "save.py").read_text()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "_LORA_GGUF_OUTTYPES":
            assert tuple(ast.literal_eval(node.value)) == pre.LORA_GGUF_OUTTYPES
            return
    pytest.skip("this unsloth has no LoRA GGUF export")
