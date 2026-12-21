"""P2-5: MTP drafters are found for any family that publishes them."""

from praisonai_train.train import _mtp

QWEN4_FILES = ["README.md", "MTP/README.md", "MTP/graft_mtp.py", "MTP/mtp-Qwen4-35B-A3B-BF16.gguf",
               "MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf", "MTP/mtp-Qwen4-35B-A3B-Q6_K.gguf"]


def test_qwen4_drafter_is_discovered_from_its_gguf_repo():
    seen = []

    def files(repo):
        seen.append(repo)
        return QWEN4_FILES

    got = _mtp.discover_drafter("Qwen/Qwen4-35B-A3B", "q8_0", list_files=files)
    # Q8_0 is not published for Qwen4: the closest one in the fallback order.
    assert got == ("unsloth/Qwen4-35B-A3B-GGUF", "MTP/mtp-Qwen4-35B-A3B-Q6_K.gguf")
    assert seen == ["unsloth/Qwen4-35B-A3B-GGUF"]
    assert _mtp.discover_drafter("Qwen/Qwen4-35B-A3B", "bf16", list_files=files)[1].endswith("BF16.gguf")


def test_quantised_names_map_to_the_base_gguf_repo():
    assert _mtp._gguf_repo_for("unsloth/gemma-4-E4B-it-unsloth-bnb-4bit") == "unsloth/gemma-4-E4B-it-GGUF"


def test_no_mtp_folder_or_no_hub_gives_none():
    assert _mtp.discover_drafter("unsloth/Qwen3.5-4B", list_files=lambda r: ["a.gguf"]) is None

    def boom(repo):
        raise OSError("offline")
    assert _mtp.discover_drafter("unsloth/Qwen3.5-4B", list_files=boom) is None


def test_gemma4_table_needs_no_network():
    assert _mtp.is_mtp_supported("unsloth/gemma-4-E4B-it") is True
    assert _mtp.is_mtp_supported("unsloth/Qwen3.5-4B") is False  # discover off: no Hub call
