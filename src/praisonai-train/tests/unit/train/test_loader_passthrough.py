"""P2-1: unsloth loader / LoRA options reach unsloth without per-option code."""

import pytest

from praisonai_train.train.llm import model_compat as mc
from praisonai_train.train.llm.trainer import TrainModel


def _flag(v, default=False):
    return default if v is None else bool(v)


def from_pretrained(model_name, max_seq_length=None, dtype=None, load_in_4bit=True,
                    load_in_fp8=False, text_only=False, qat_scheme=None, **kwargs):
    """Shape of unsloth's FastModel.from_pretrained (2026.12.4)."""


def test_top_level_keys_the_loader_names_are_forwarded():
    cfg = {"text_only": True, "qat_scheme": "int4", "not_a_loader_arg": 1,
           "model_kwargs": {"brand_new_option": 7}}
    out = mc.passthrough_kwargs(cfg, from_pretrained, "model_kwargs", already={})
    assert out == {"text_only": True, "qat_scheme": "int4", "brand_new_option": 7}


def test_trainer_set_values_are_not_overridden_by_top_level_keys():
    out = mc.passthrough_kwargs({"load_in_4bit": True}, from_pretrained, "model_kwargs",
                                already={"load_in_4bit": False})
    assert out == {}


def test_other_precision_turns_off_the_4bit_default():
    assert mc.default_load_in_4bit({}, _flag) is True
    assert mc.default_load_in_4bit({"load_in_fp8": True}, _flag) is False
    assert mc.default_load_in_4bit({"load_in_8bit": True}, _flag) is False
    assert mc.default_load_in_4bit({"full_finetuning": True}, _flag) is False
    assert mc.default_load_in_4bit({"load_in_fp8": True, "load_in_4bit": True}, _flag) is True


def _tm(config):
    tm = TrainModel.__new__(TrainModel)
    tm.config = config
    return tm


def test_load_kwargs_fp8_alone_is_accepted_and_two_precisions_refused(monkeypatch):
    import types
    from praisonai_train.train.llm import trainer as trainer_mod
    monkeypatch.setattr(trainer_mod, "torch", types.SimpleNamespace(), raising=False)
    kw = _tm({"load_in_fp8": True})._load_kwargs("m", 64)
    assert kw["load_in_fp8"] is True and kw["load_in_4bit"] is False
    with pytest.raises(ValueError, match="Set only one"):
        _tm({"load_in_fp8": True, "load_in_8bit": True})._load_kwargs("m", 64)


def test_mapping_keys_must_be_mappings():
    with pytest.raises(ValueError, match="model_kwargs must be a mapping"):
        mc.passthrough_kwargs({"model_kwargs": ["x"]}, from_pretrained, "model_kwargs", {})


def test_model_kwargs_precision_turns_off_the_4bit_default(monkeypatch):
    """Review: `model_kwargs: {load_in_8bit: true}` alone used to end with
    4-bit AND 8-bit set, which unsloth rejects."""
    import types
    from praisonai_train.train.llm import trainer as trainer_mod
    monkeypatch.setattr(trainer_mod, "torch", types.SimpleNamespace(), raising=False)
    kw = _tm({"model_kwargs": {"load_in_8bit": True}})._load_kwargs("m", 64)
    assert kw["load_in_4bit"] is False and kw["load_in_8bit"] is True


def test_model_name_inside_model_kwargs_is_refused(monkeypatch):
    """It would replace final_model_dir on reload: infer/export would load the
    base checkpoint instead of the trained adapter."""
    import types
    from praisonai_train.train.llm import trainer as trainer_mod
    monkeypatch.setattr(trainer_mod, "torch", types.SimpleNamespace(), raising=False)
    with pytest.raises(ValueError, match="model_name at the top level"):
        _tm({"model_kwargs": {"model_name": "other/ckpt"}})._load_kwargs("out", 64)


def test_two_precisions_after_the_mapping_merge_are_refused():
    from praisonai_train.train.llm.trainer import TrainModel
    with pytest.raises(ValueError, match="Set only one"):
        TrainModel._check_one_precision({"load_in_4bit": True, "load_in_fp8": True})
