"""unsloth 2026.12.5 precision / memory keys reach the loader unchanged.

``float8_training`` and ``offload_layers`` are ``**kwargs`` of
from_pretrained (not named parameters), so the signature-based passthrough
cannot see them: they are forwarded explicitly. A kwarg-only key must also turn
the 4-bit default off (unsloth refuses float8_training with load_in_4bit).
"""
import types

import pytest

from praisonai_train.train.llm import model_compat as mc
from praisonai_train.train.llm import trainer as trainer_mod
from praisonai_train.train.llm.trainer import TrainModel


def _flag(v, default=False):
    return default if v is None else bool(v)


def _tm(config, monkeypatch):
    monkeypatch.setattr(trainer_mod, "torch", types.SimpleNamespace(), raising=False)
    tm = TrainModel.__new__(TrainModel)
    tm.config = config
    return tm


@pytest.mark.parametrize("value", [True, "int8", "fp8_lora", "tensorwise"])
def test_float8_training_reaches_from_pretrained_unchanged_with_4bit_off(value, monkeypatch):
    kw = _tm({"float8_training": value}, monkeypatch)._load_kwargs("m", 64)
    assert kw["float8_training"] == value and kw["load_in_4bit"] is False


@pytest.mark.parametrize("value", ["auto", 4, 0])
def test_offload_layers_reaches_from_pretrained_unchanged(value, monkeypatch):
    kw = _tm({"offload_layers": value}, monkeypatch)._load_kwargs("m", 64)
    assert kw["offload_layers"] == value and kw["load_in_4bit"] is True


def test_float8_training_false_keeps_the_4bit_default():
    assert mc.default_load_in_4bit({"float8_training": False}, _flag) is True
    assert mc.default_load_in_4bit({"float8_training": "int8"}, _flag) is False


def test_float8_training_in_model_kwargs_turns_4bit_off(monkeypatch):
    kw = _tm({"model_kwargs": {"float8_training": True}}, monkeypatch)._load_kwargs("m", 64)
    assert kw["float8_training"] is True and kw["load_in_4bit"] is False


def test_both_keys_are_known_not_flagged_unknown():
    assert {"float8_training", "offload_layers"} <= TrainModel.KNOWN_KEYS


def test_offload_layers_is_forwarded_to_get_peft_model():
    assert "offload_layers" in trainer_mod.PEFT_PASSTHROUGH
