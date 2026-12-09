"""The saved model folder gets a real model card instead of PEFT's empty
template: base model, task and method, dataset and rows, base vs tuned
eval, the training settings, and how to load it."""
import json

import pytest

from praisonai_train.train import _st_common as common

TEMPLATE = "# Model Card for Model ID\n\n## Model Details\n\n[More Information Needed]\n"


def _run(tmp_path, monkeypatch, **extra):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    cfg = {"task": "tts", "model_name": "unsloth/orpheus-3b-0.1-ft",
           "dataset": [{"name": "MrDragonFox/Elise", "split": "train"}],
           "output_dir": str(tmp_path / "out"), "lora_r": 16, "lora_alpha": 32,
           "learning_rate": 2e-4, "max_steps": 60, "num_train_epochs": 1, **extra}

    def save(out):
        (tmp_path / "out" / "final").mkdir(parents=True, exist_ok=True)
        (tmp_path / "out" / "final" / "README.md").write_text(TEMPLATE)
        (tmp_path / "out" / "final" / "adapter_config.json").write_text(json.dumps(
            {"task_type": "CAUSAL_LM", "base_model_name_or_path": cfg["model_name"]}))

    evals = iter([{"eval_loss": 5.5, "asr_cer": 0.034}, {"eval_loss": 4.25, "asr_cer": 0.0195}])
    common.run_stages(common.open_timeline(cfg), cfg,
                      {"model": cfg["model_name"], "train_rows": 1080, "eval_rows": 120},
                      fit=lambda: {"global_step": 60}, save=save, evaluate=lambda: next(evals))
    return (tmp_path / "out" / "final" / "README.md").read_text()


def test_adapter_gets_a_real_model_card(tmp_path, monkeypatch):
    card = _run(tmp_path, monkeypatch)
    assert "More Information Needed" not in card
    assert card.startswith("---\nbase_model: unsloth/orpheus-3b-0.1-ft\n")
    assert "library_name: peft" in card and "LoRA (r=16, alpha=32)" in card
    assert "`MrDragonFox/Elise` (split `train`): 1080 training rows, 120 held-out rows" in card
    assert "| asr_cer | 0.0340 | 0.0195 |" in card and "| eval_loss | 5.5000 | 4.2500 |" in card
    assert "| learning_rate | 0.0002 |" in card and "| max_steps | 60 |" in card
    assert "AutoPeftModelForCausalLM.from_pretrained(" in card
    assert str(tmp_path / "out" / "final") in card


def test_hub_repo_named_in_the_load_line_and_own_readme_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "push_folder", lambda out, repo, cfg: {"repo": repo})
    card = _run(tmp_path, monkeypatch, hf_model_name="me/orpheus-elise")
    assert 'from_pretrained("me/orpheus-elise")' in card
    own = tmp_path / "keep"
    own.mkdir()
    (own / "README.md").write_text("mine")
    from praisonai_train.train import model_card
    model_card.write(str(own), {"model_name": "m"}, {})
    assert (own / "README.md").read_text() == "mine"
