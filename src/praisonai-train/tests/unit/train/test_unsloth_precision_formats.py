"""LoRA base precision formats of unsloth 2026.12.5 keep their value.

In 2026.12.5 the formats are values of the existing switches, not new keys:
load_in_4bit "nvfp4" / "mxfp4" / "nf4", load_in_8bit "int8" (rotated int8
base), load_in_fp8 True / "block". A bool coercion turned each into False and
left 4-bit silently on.
"""
import types

import pytest

from praisonai_train.train.llm import model_compat as mc
from praisonai_train.train.llm import trainer as trainer_mod
from praisonai_train.train.llm.trainer import TrainModel


def _flag(v, default=False):
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes", "on")


def _kw(config, monkeypatch):
    monkeypatch.setattr(trainer_mod, "torch", types.SimpleNamespace(), raising=False)
    tm = TrainModel.__new__(TrainModel)
    tm.config = config
    return tm._load_kwargs("m", 64)


@pytest.mark.parametrize("key,value", [
    ("load_in_4bit", "nvfp4"), ("load_in_4bit", "mxfp4"), ("load_in_4bit", "nf4"),
    ("load_in_8bit", "int8"), ("load_in_fp8", "block"),
])
def test_format_string_reaches_from_pretrained_unchanged(key, value, monkeypatch):
    kw = _kw({key: value}, monkeypatch)
    assert kw[key] == value
    others = {"load_in_4bit", "load_in_8bit", "load_in_fp8"} - {key}
    assert not any(kw.get(o) for o in others), "4-bit must not stay on beside another precision"


def test_format_value_is_case_insensitive_and_normalised(monkeypatch):
    assert _kw({"load_in_4bit": "NVFP4"}, monkeypatch)["load_in_4bit"] == "nvfp4"


def test_plain_flags_and_string_booleans_still_coerce():
    assert mc.precision_value("load_in_fp8", True, _flag) is True
    assert mc.precision_value("load_in_8bit", "true", _flag) is True
    assert mc.precision_value("load_in_4bit", "false", _flag) is False


def test_default_4bit_is_off_for_8bit_int8_and_fp8_block():
    assert mc.default_load_in_4bit({"load_in_8bit": "int8"}, _flag) is False
    assert mc.default_load_in_4bit({"load_in_fp8": "block"}, _flag) is False


def test_two_formats_are_still_refused(monkeypatch):
    with pytest.raises(ValueError, match="Set only one"):
        _kw({"load_in_4bit": "nvfp4", "load_in_fp8": "block"}, monkeypatch)


def test_model_kwargs_format_wins_and_is_kept(monkeypatch):
    kw = _kw({"model_kwargs": {"load_in_4bit": "mxfp4"}}, monkeypatch)
    assert kw["load_in_4bit"] == "mxfp4"
