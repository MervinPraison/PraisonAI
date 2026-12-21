"""MoE + 4-bit: a defaulted 4-bit becomes 16-bit LoRA; an explicit 4-bit is kept with a warning.

unsloth/models/loader_utils.py:66 maps "unsloth/Qwen3-30B-A3B-unsloth-bnb-4bit" to
"unsloth/Qwen3-30B-A3B" with the comment "HF loads MoEs too slowly".
"""

from praisonai_train.train.llm.model_compat import moe_four_bit


def test_default_4bit_on_a_moe_switches_to_16bit_with_a_note(capsys):
    kw = {"load_in_4bit": True}
    moe_four_bit({"model_name": "m"}, kw, True)
    assert kw["load_in_4bit"] is False
    assert "NOTE" in capsys.readouterr().out


def test_explicit_4bit_is_kept_with_a_warning(capsys):
    for cfg in ({"load_in_4bit": True}, {"model_kwargs": {"load_in_4bit": True}}):
        kw = {"load_in_4bit": True}
        moe_four_bit(cfg, kw, True)
        assert kw["load_in_4bit"] is True
        assert "WARNING" in capsys.readouterr().out


def test_dense_models_and_other_precisions_are_untouched(capsys):
    kw = {"load_in_4bit": True}
    moe_four_bit({}, kw, False)
    assert kw == {"load_in_4bit": True}
    kw = {"load_in_4bit": False, "load_in_8bit": True}
    moe_four_bit({"load_in_8bit": True}, kw, True)
    assert kw == {"load_in_4bit": False, "load_in_8bit": True}
    assert capsys.readouterr().out == ""
