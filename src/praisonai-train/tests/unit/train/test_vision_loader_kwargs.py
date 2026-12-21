"""train_vision mirrors the llm trainer for unsloth's kwargs-only loader keys.

FastVisionModel.from_pretrained takes float8_training / offload_layers through
**kwargs, so the signature passthrough never forwards them; they must be
forwarded explicitly, and float8_training (from the top level or model_kwargs)
must turn the 4-bit default off.
"""
import pytest

from .test_vision_trainer_fixes import install_fakes, make, mod  # noqa: F401


def _kwargs(mod, config):
    install_fakes(mod)
    return make(mod, {"model_name": "m", **config}).load_kwargs()


@pytest.mark.parametrize("value", [True, "int8_lora"])
def test_float8_training_is_forwarded_and_turns_4bit_off(mod, value):
    kw = _kwargs(mod, {"float8_training": value})
    assert kw["float8_training"] == value and kw["load_in_4bit"] is False


@pytest.mark.parametrize("value", ["auto", 4, 0])
def test_offload_layers_is_forwarded_unchanged(mod, value):
    kw = _kwargs(mod, {"offload_layers": value})
    assert kw["offload_layers"] == value and kw["load_in_4bit"] is True


def test_float8_training_in_model_kwargs_turns_4bit_off(mod):
    kw = _kwargs(mod, {"model_kwargs": {"float8_training": True}})
    assert kw["float8_training"] is True and kw["load_in_4bit"] is False


def test_float8_training_false_keeps_the_default(mod):
    kw = _kwargs(mod, {"float8_training": False})
    assert kw["load_in_4bit"] is True
