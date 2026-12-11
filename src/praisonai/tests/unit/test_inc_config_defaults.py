"""generate_config: valid falsy values survive; defaults are safe."""
from praisonai.inc.config import generate_config


def test_false_and_zero_are_kept():
    cfg = generate_config(load_in_4bit=False, warmup_steps=0, seed=0,
                          max_steps=0, weight_decay=0, num_train_epochs=0,
                          packing=False, ollama_save="false")
    assert cfg["load_in_4bit"] is False
    assert cfg["warmup_steps"] == 0
    assert cfg["seed"] == 0
    assert cfg["max_steps"] == 0
    assert cfg["weight_decay"] == 0
    assert cfg["num_train_epochs"] == 0


def test_unset_gets_defaults():
    cfg = generate_config()
    assert cfg["load_in_4bit"] is True
    assert cfg["warmup_steps"] == 5
    assert cfg["max_steps"] == 10


def test_defaults_never_push_or_save():
    cfg = generate_config()
    assert cfg["huggingface_save"] == "false"
    assert cfg["ollama_save"] == "false"
    assert not cfg["hf_model_name"]
    assert not cfg["ollama_model"]
    assert "mervinpraison" not in str(cfg)


def test_explicit_names_pass_through():
    cfg = generate_config(hf_model_name="me/x", ollama_model_name="x",
                          huggingface_save="true", ollama_save="true")
    assert cfg["hf_model_name"] == "me/x" and cfg["huggingface_save"] == "true"
    assert cfg["ollama_model"] == "x" and cfg["ollama_save"] == "true"


def test_defaults_match_the_shipped_train_config():
    cfg = generate_config()
    assert cfg["model_name"] == "unsloth/Qwen3-8B-unsloth-bnb-4bit"
    assert cfg["quantization_method"] == "q4_k_m"
    assert all("processing_func" not in source for source in cfg["dataset"])
