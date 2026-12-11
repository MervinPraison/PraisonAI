"""P0-7: transformers 5 apply_chat_template returns a BatchEncoding, and
generate() rejects temperature=0 while sampling."""

from praisonai_train.train.llm.model_compat import generate_kwargs


class _BatchEncoding(dict):
    """dict-like, as transformers' BatchEncoding is."""


def test_batch_encoding_is_unpacked():
    enc = _BatchEncoding(input_ids="IDS", attention_mask="MASK")
    out = generate_kwargs(enc, temperature=0.7)
    assert out["input_ids"] == "IDS" and out["attention_mask"] == "MASK"
    assert out["do_sample"] is True and out["temperature"] == 0.7


def test_bare_tensor_still_works():
    assert generate_kwargs("TENSOR", temperature=0.7)["input_ids"] == "TENSOR"


def test_temperature_zero_is_greedy():
    out = generate_kwargs("T", temperature=0)
    assert out["do_sample"] is False and "temperature" not in out
