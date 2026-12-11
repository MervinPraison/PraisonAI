"""P2-5: MTP drafters follow unsloth's own rules, for any family.

unsloth (Studio backend) finds a separate MTP drafter by its published name, not
by a family table: ``mtp-<model>-<quant>.gguf`` or the older
``<model>-...-MTP.gguf`` (drafters/common.py is_published_drafter_filename), a
weight copy that only sits under ``MTP/`` is not one (model_config.py
detect_mtp_file), the drafter naming the model wins over a neighbour's
(_drafter_matches_weight / _drafter_stem_rank), precision ranks Q8_0, Q6_K,
Q5_K, Q4_K/Q4_0, BF16/F16 and a self-contained head beats a ``-shared`` one
(preference.py mtp_precision_rank / mtp_preference_key).
"""

import pytest

from praisonai_train.train import _mtp


def _pick(files, model="org/Foo-7B", precision="q8_0"):
    got = _mtp.discover_drafter(model, precision, list_files=lambda repo: files)
    return got and got[1]


def test_root_level_mtp_drafter_is_found():
    assert _pick(["Foo-7B-Q4_K_M.gguf", "mtp-Foo-7B-Q8_0.gguf"]) == "mtp-Foo-7B-Q8_0.gguf"


def test_legacy_suffix_name_is_found():
    assert _pick(["Foo-7B-Q4_K_M.gguf", "Foo-7B-Q8_0-MTP.gguf"]) == "Foo-7B-Q8_0-MTP.gguf"


def test_a_weight_copy_under_mtp_dir_is_not_a_drafter():
    assert _pick(["MTP/Foo-7B-Q8_0.gguf"]) is None


def test_precision_rank_is_unsloths():
    # No Q8_0/Q6_K: unsloth ranks Q5_K above BF16.
    assert _pick(["MTP/mtp-Foo-7B-BF16.gguf", "MTP/mtp-Foo-7B-Q5_K.gguf"]).endswith("Q5_K.gguf")
    assert _pick(["mtp-Foo-7B-F16.gguf", "mtp-Foo-7B-Q4_0.gguf"]).endswith("Q4_0.gguf")


def test_self_contained_head_beats_a_shared_one():
    assert _pick(["mtp-Foo-7B-shared-Q8_0.gguf", "mtp-Foo-7B-Q8_0.gguf"]) == "mtp-Foo-7B-Q8_0.gguf"


@pytest.mark.parametrize("model,want", [
    ("org/DeepSeek-V4-Flash-0731", "mtp-DeepSeek-V4-Flash-0731-BF16.gguf"),
    ("org/DeepSeek-V4-Flash", "mtp-DeepSeek-V4-Flash-BF16.gguf"),
])
def test_the_drafter_naming_the_model_wins(model, want):
    files = ["mtp-DeepSeek-V4-Flash-BF16.gguf", "mtp-DeepSeek-V4-Flash-0731-BF16.gguf"]
    assert _pick(files, model=model) == want


def test_known_drafters_are_data(monkeypatch):
    row = (r"acme-9(?![a-z0-9])", "acme/acme-9-GGUF", "MTP/mtp-acme-9-{prec}.gguf")
    monkeypatch.setattr(_mtp, "KNOWN_DRAFTERS", _mtp.KNOWN_DRAFTERS + (row,))
    assert _mtp.resolve_drafter("me/acme-9-tuned", "bf16") == ("acme/acme-9-GGUF", "MTP/mtp-acme-9-BF16.gguf")
    assert _mtp.is_mtp_supported("me/acme-9-tuned") is True
