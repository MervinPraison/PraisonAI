"""A compressed save_method (fp8/fp4) needs llm-compressor; check it before training."""
import pytest

from praisonai_train.train.llm.trainer import TrainModel


def _trainer(cfg):
    t = TrainModel.__new__(TrainModel)
    t.config = cfg
    return t


def _missing(name):
    raise ModuleNotFoundError(f"No module named '{name}'")


def _broken(name):
    raise ImportError("cannot import name 'TORCH_INIT_FUNCTIONS' from 'transformers.modeling_utils'")


@pytest.mark.parametrize("method", ["fp8", "mxfp4", "nvfp4", "mxfp8", "FP8"])
def test_missing_llm_compressor_refused_before_training(method):
    t = _trainer({"merged_save_dir": "out", "save_method": method})
    with pytest.raises(RuntimeError) as err:
        t._compressed_save_preflight(importer=_missing)
    msg = str(err.value)
    assert "llmcompressor" in msg and "before training" in msg


def test_unimportable_llm_compressor_names_the_real_error():
    t = _trainer({"merged_save_dir": "out", "save_method": "nvfp4"})
    with pytest.raises(RuntimeError, match="TORCH_INIT_FUNCTIONS"):
        t._compressed_save_preflight(importer=_broken)


def test_hub_merge_with_compressed_method_is_checked_too():
    t = _trainer({"huggingface_save": True, "hf_model_name": "me/m", "save_method": "fp8"})
    with pytest.raises(RuntimeError):
        t._compressed_save_preflight(importer=_missing)


@pytest.mark.parametrize("cfg", [
    {"merged_save_dir": "out", "save_method": "merged_16bit"},
    {"merged_save_dir": "out"},
    {"save_method": "fp8"},  # nothing will be merged
    {"huggingface_save": True, "save_method": "fp8"},  # no repo name: no push
])
def test_no_check_when_no_compressed_merge_will_run(cfg):
    calls = []
    _trainer(cfg)._compressed_save_preflight(importer=lambda n: calls.append(n))
    assert calls == []


def test_importable_llm_compressor_passes():
    calls = []
    _trainer({"merged_save_dir": "o", "save_method": "fp8"})._compressed_save_preflight(
        importer=lambda n: calls.append(n))
    assert calls == ["llmcompressor"]


def test_run_refuses_before_the_model_loads(monkeypatch):
    t = _trainer({"merged_save_dir": "o", "save_method": "nvfp4"})
    loaded = []
    t.print_system_info = t.check_gpu = t.check_ram = lambda: None
    t.prepare_model = lambda: loaded.append("model")
    import builtins
    real = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "llmcompressor":
            raise ModuleNotFoundError("No module named 'llmcompressor'")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="before training"):
        t.run()
    assert loaded == []
