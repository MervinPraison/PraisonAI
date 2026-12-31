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
    assert str(tmp_path) not in card and 'from_pretrained("./final")' in card
    assert "# Fine-tuned unsloth/orpheus-3b-0.1-ft" in card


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


ST_CARD = ("---\nlibrary_name: sentence-transformers\nmodel-index:\n- results:\n  - value: nan\n---\n"
           "# SentenceTransformer\n")
TASKS = {"llm": "text-generation", "vision": "image-text-to-text", "embedding": "sentence-similarity",
         "reranker": "text-ranking", "classification": "text-classification",
         "speech": "automatic-speech-recognition", "tts": "text-to-speech", "image": "text-to-image",
         "text-diffusion": "text-generation"}


@pytest.mark.parametrize("task", sorted(TASKS))
def test_every_task_gets_a_card_with_real_numbers_and_no_local_paths(tmp_path, monkeypatch, task):
    from praisonai_train.train import model_card
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    out, data = tmp_path / "out" / "final", tmp_path / "secret-user" / "rows.jsonl"
    out.mkdir(parents=True)
    data.parent.mkdir()
    data.write_text("{}")
    (out / "README.md").write_text(ST_CARD if task in ("embedding", "reranker") else TEMPLATE)
    report = {"train_rows": 900, "eval_rows": 100,
              "base": {"eval_loss": 2.5, "accuracy": 0.61, "skipped": float("nan")},
              "tuned": {"eval_loss": 1.25, "accuracy": 0.875, "skipped": float("nan")}}
    model_card.write(str(out), {"task": task, "model_name": "org/base-model", "dataset": str(data),
                                "output_dir": str(tmp_path / "out"), "learning_rate": 1e-4}, report)
    card = (out / "README.md").read_text()
    assert "More Information Needed" not in card and "nan" not in card.lower()
    assert f"pipeline_tag: {TASKS[task]}" in card and "base_model: org/base-model" in card
    assert "| eval_loss | 2.5000 | 1.2500 |" in card and "| accuracy | 0.6100 | 0.8750 |" in card
    assert "| skipped | not measured | not measured |" in card
    assert "A local dataset" in card and "rows.jsonl" not in card
    assert "secret-user" not in card and str(tmp_path) not in card
    assert "datasets:" not in card  # a local file is no hub dataset
    assert "900 training rows" in card and "praisonai-train" in card


def test_eval_off_says_not_measured_and_hub_dataset_listed(tmp_path):
    from praisonai_train.train import model_card
    model_card.write(str(tmp_path), {"task": "speech", "model_name": "openai/whisper-small",
                                     "dataset": "google/fleurs"}, {"train_rows": 5})
    card = (tmp_path / "README.md").read_text()
    assert "Not measured" in card and "datasets: [google/fleurs]" in card


@pytest.mark.parametrize("off", [False, "off"])
def test_model_card_key_off_or_a_users_own_card(tmp_path, off):
    from praisonai_train.train import model_card
    model_card.write(str(tmp_path), {"model_name": "m", "model_card": off}, {})
    assert not (tmp_path / "README.md").exists()
    mine = tmp_path / "mine.md"
    mine.write_text("---\nlicense: mit\n---\nmy card")
    model_card.write(str(tmp_path), {"model_name": "m", "model_card": str(mine)}, {})
    assert (tmp_path / "README.md").read_text() == mine.read_text()


def test_a_local_base_model_is_named_by_its_hub_id_or_not_at_all(tmp_path):
    from praisonai_train.train import model_card
    base, out = tmp_path / "alice" / "models" / "base", tmp_path / "final"
    base.mkdir(parents=True)
    out.mkdir()
    model_card.write(str(out), {"task": "llm", "model_name": str(base), "dataset": "org/d"}, {})
    card = (out / "README.md").read_text()
    assert "a local model" in card and "base_model:" not in card and "alice" not in card
    assert "# Fine-tuned model" in card
    (base / "config.json").write_text(json.dumps({"_name_or_path": "Qwen/Qwen3-0.6B"}))
    model_card.write(str(out), {"task": "llm", "model_name": str(base), "dataset": "org/d"}, {})
    card = (out / "README.md").read_text()
    assert "base_model: Qwen/Qwen3-0.6B" in card and "alice" not in card


@pytest.mark.parametrize("adapter", [False, True])
def test_decision_card_loads_the_complete_checkpoint(tmp_path, adapter):
    from praisonai_train.train.model_card import render

    if adapter:
        (tmp_path / "adapter_config.json").write_text('{"task_type": "CAUSAL_LM"}')
    card = render(str(tmp_path), {"task": "decision", "model_name": "org/base-model"}, {}, "org/decision")
    assert 'model, tokenizer = FastDecisionModel.from_pretrained("org/decision")' in card
    assert "AutoModelForCausalLM" not in card
    assert "AutoPeftModel" not in card


def test_add_tags_only_updates_yaml_frontmatter(capsys):
    from praisonai_train.train.model_card import add_tags

    body_only = "# Hand-written card\n\n```yaml\ntags: [praisonai-train, llm]\n```\n"
    assert add_tags(body_only, {"tags": ["tamil"]}) == body_only
    assert "tags were not added" in capsys.readouterr().out

    other_front = "---\ntags: [mine]\n---\nExample:\ntags: [praisonai-train, llm]\n"
    assert add_tags(other_front, {"tags": ["tamil"]}) == other_front
    assert "tags were not added" in capsys.readouterr().out

    both = "---\ntags: [praisonai-train, llm]\n---\nBody:\ntags: [praisonai-train, llm]\n"
    updated = add_tags(both, {"tags": ["tamil"]})
    assert updated == '---\ntags: [praisonai-train, llm, "tamil"]\n---\nBody:\ntags: [praisonai-train, llm]\n'


def test_add_tags_preserves_quoting_on_existing_tags():
    import yaml
    from praisonai_train.train.model_card import add_tags

    card = '---\ntags: ["praisonai-train", "foo: bar"]\n---\n# Model\n'
    updated = add_tags(card, {"tags": ["tamil"]})
    assert updated == '---\ntags: ["praisonai-train", "foo: bar", "tamil"]\n---\n# Model\n'
    front = updated.split("---")[1]
    assert yaml.safe_load(front)["tags"] == ["praisonai-train", "foo: bar", "tamil"]

    card_no = '---\ntags: [praisonai-train, "no"]\n---\n# Model\n'
    updated_no = add_tags(card_no, {"tags": ["no", "lora"]})
    assert updated_no == '---\ntags: [praisonai-train, "no", "lora"]\n---\n# Model\n'
    assert yaml.safe_load(updated_no.split("---")[1])["tags"] == ["praisonai-train", "no", "lora"]
