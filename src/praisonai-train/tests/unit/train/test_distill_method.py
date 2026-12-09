"""`method: distill`: TRL's DistillationTrainer, a student taught by `teacher_model`.

And the GRPO/vLLM patching: unsloth applies PatchFastRL itself at import, so
the trainer never calls it.
"""
import pytest

from praisonai_train.train.llm import trainer as trainer_mod
from praisonai_train.train.llm.methods import TRAINING_METHODS

DISTILL = TRAINING_METHODS["distill"] if "distill" in TRAINING_METHODS else None


def test_distill_uses_trls_distillation_trainer_on_prompts():
    assert DISTILL is not None
    assert (DISTILL["trainer"], DISTILL["config"]) == ("DistillationTrainer", "DistillationConfig")
    assert DISTILL["columns"] == ("prompt",)
    assert DISTILL["mlx"] is False


def test_distill_without_a_teacher_is_refused_before_loading():
    with pytest.raises(ValueError, match="teacher_model"):
        trainer_mod.TrainModel.resolve_method({"method": "distill"})


def test_distill_with_a_teacher_resolves():
    assert trainer_mod.TrainModel.resolve_method(
        {"method": "distill", "teacher_model": "unsloth/Qwen3-1.7B"}) == "distill"


def test_the_teacher_reaches_the_trainer():
    extras = trainer_mod.method_trainer_kwargs(
        DISTILL, {"teacher_model": "unsloth/Qwen3-1.7B"})
    assert extras == {"teacher_model": "unsloth/Qwen3-1.7B"}


def test_distill_sends_no_max_length_because_trl_has_none():
    # Seen on TRL 1.14.2: "DistillationConfig does not accept ['max_length']; ignoring".
    assert trainer_mod.method_length_params(DISTILL, {"max_seq_length": 512}) == {}
    assert trainer_mod.method_length_params(
        TRAINING_METHODS["dpo"], {"max_seq_length": 512}) == {"max_length": 512}


def test_reference_model_methods_keep_the_frozen_base():
    assert trainer_mod.method_trainer_kwargs(TRAINING_METHODS["dpo"], {}) == {"ref_model": None}
    assert trainer_mod.method_trainer_kwargs(TRAINING_METHODS["sft"], {}) == {}


def test_teacher_model_is_a_known_key():
    assert "teacher_model" in trainer_mod.TrainModel.KNOWN_KEYS


def test_unsloth_patches_grpo_at_import_without_patchfastrl():
    """unsloth/models/llama.py calls PatchFastRL(FastLanguageModel=...) at import,
    which rewrites every trl.trainer.*_trainer (GRPO and its vLLM path included).
    So the trainer's own import yields unsloth's GRPOTrainer with no call of ours."""
    torch = pytest.importorskip("torch")
    cuda = getattr(torch, "cuda", None)  # CI installs a torch stub without .cuda
    if cuda is None or not cuda.is_available():
        pytest.skip("unsloth's CUDA path only (on MLX PatchFastRL is a no-op)")
    pytest.importorskip("unsloth")
    trainer_mod._lazy_import_training_deps()
    assert trainer_mod.GRPOTrainer.__name__ == "UnslothGRPOTrainer"
