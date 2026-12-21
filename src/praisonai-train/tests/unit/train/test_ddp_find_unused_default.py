"""DDP `find_unused_parameters` default: on for multimodal / MoE, off for dense text."""

from praisonai_train.train.llm.model_compat import default_find_unused_parameters

DENSE = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}


def test_dense_text_model_keeps_it_off():
    # With gradient checkpointing, True makes torch mark each LoRA parameter ready
    # twice: seen on 2x RTX A6000 with Qwen3-0.6B (num_gpus: 2).
    assert default_find_unused_parameters(DENSE) is False


def test_a_4bit_dense_model_keeps_it_off():
    assert default_find_unused_parameters({**DENSE, "quantization_config": {"bits": 4}}) is False


def test_multimodal_and_moe_models_turn_it_on():
    assert default_find_unused_parameters({**DENSE, "vision_config": {"depth": 2}}) is True
    assert default_find_unused_parameters({**DENSE, "audio_config": {"layers": 2}}) is True
    assert default_find_unused_parameters({**DENSE, "num_experts": 8}) is True


def test_unreadable_config_keeps_the_old_default():
    assert default_find_unused_parameters(None) is True
    assert default_find_unused_parameters({}) is True


def test_ambiguous_architectures_keep_it_on():
    assert default_find_unused_parameters({"model_type": "unknown"}) is True
    assert default_find_unused_parameters({
        "architectures": ["ImageTextForConditionalGeneration"],
    }) is True
