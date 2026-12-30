"""Vision RL: ``method: grpo`` (and GSPO) on the vision trainer, with fakes."""
import importlib.util
import os
import sys
import types

import pytest

from .test_vision_vlm_training import install, make, qa_rows  # noqa: F401
from .test_vision_vlm_training import mod, _isolated  # noqa: F401

from praisonai_train.train import vision_data, vision_rl


def _install_rl(mod, rows):
    log, captured, processor = install(mod, rows)

    class GRPOConfig:
        def __init__(self, **kwargs):
            captured["grpo_config"] = kwargs
            self.__dict__.update(kwargs)

    class GRPOTrainer:
        def __init__(self, **kwargs):
            captured["grpo_trainer"] = kwargs

        def train(self, resume_from_checkpoint=None):
            log.append("grpo_train")

    class Dataset:
        @staticmethod
        def from_list(rows):
            return list(rows)

    mod.GRPOConfig, mod.GRPOTrainer, mod.Dataset = GRPOConfig, GRPOTrainer, Dataset
    return log, captured


RL = {"method": "grpo", "reward_funcs": ["builtin:correctness"], "num_generations": 4}


class TestRow:
    def test_prompt_has_placeholder_images_move_to_a_column_answer_is_kept(self):
        row = vision_data.to_messages({"image": "p.png", "question": "How many?", "answer": "3"},
                                      {}, "d")
        out = vision_data.to_rl_row(row)
        assert out["answer"] == "3"
        assert out["images"] == ["p.png"]
        parts = out["prompt"][0]["content"]
        assert {"type": "image"} in parts and all("image" not in p for p in parts)
        assert all(m["role"] != "assistant" for m in out["prompt"])


class TestConfigRefusals:
    def test_sft_default_ok(self):
        vision_rl.check({"model_name": "m"})

    def test_grpo_needs_rewards(self):
        with pytest.raises(ValueError, match="reward_funcs"):
            vision_rl.check({"method": "grpo"})

    def test_unknown_reward_path_refused_at_load(self):
        with pytest.raises(ValueError, match="nope"):
            vision_rl.check({**RL, "reward_funcs": ["nope.mod:fn"]})

    @pytest.mark.parametrize("method", ["dpo", "orpo", "rloo", "kto", "cpt"])
    def test_other_methods_refused_with_what_is_supported(self, method):
        with pytest.raises(ValueError, match="sft.*grpo"):
            vision_rl.check({"method": method})

    def test_typo_method_refused(self):
        with pytest.raises(ValueError, match="grpoo"):
            vision_rl.check({"method": "grpoo"})

    def test_rl_keys_with_sft_refused(self):
        with pytest.raises(ValueError, match="importance_sampling_level"):
            vision_rl.check({"importance_sampling_level": "sequence"})

    def test_bad_gspo_value_refused(self):
        with pytest.raises(ValueError, match="importance_sampling_level"):
            vision_rl.check({**RL, "importance_sampling_level": "word"})

    def test_generation_eval_refused_for_grpo(self):
        with pytest.raises(ValueError, match="eval_size"):
            vision_rl.check({**RL, "eval_size": 0.1})

    def test_fast_inference_with_vision_layers_refused(self):
        with pytest.raises(ValueError, match="finetune_vision_layers"):
            vision_rl.check({**RL, "finetune_vision_layers": True,
                             "model_kwargs": {"fast_inference": True}})

    def test_batch_must_divide_by_generations(self, monkeypatch):
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        with pytest.raises(ValueError, match="num_generations"):
            vision_rl.check({**RL, "per_device_train_batch_size": 1,
                             "gradient_accumulation_steps": 3})

    def test_valid_grpo_passes(self):
        vision_rl.check({**RL, "importance_sampling_level": "sequence", "loss_type": "dr_grpo"})


class TestTrainerWiring:
    def test_config_load_runs_the_check(self, mod, tmp_path):
        p = tmp_path / "c.yaml"
        p.write_text("model_name: m\nmethod: dpo\ndataset: [{name: d}]\n")
        inst = mod.TrainVisionModel.__new__(mod.TrainVisionModel)
        with pytest.raises(ValueError, match="sft.*grpo"):
            inst.load_config(str(p))

    def test_config_load_prints_names_only(self, mod, tmp_path, capsys):
        p = tmp_path / "c.yaml"
        p.write_text("model_name: m\nhf_token: made-up-value\n")
        mod.TrainVisionModel.__new__(mod.TrainVisionModel).load_config(str(p))
        out = capsys.readouterr().out
        assert "hf_token" in out and "made-up-value" not in out

    def test_dataset_load_prints_the_name_only(self, mod, monkeypatch, capsys):
        inst = mod.TrainVisionModel.__new__(mod.TrainVisionModel)
        inst.config = {"dataset": [{"name": "d1", "data_files": "https://host/f?sig=made-up-value"}, "d2"]}
        monkeypatch.setattr(inst, "_load_rows", lambda info: [])
        inst.load_datasets()
        out = capsys.readouterr().out
        assert "d1" in out and "d2" in out and "made-up-value" not in out

    def test_grpo_runs_grpo_trainer_with_images_and_gspo(self, mod, tmp_path):
        log, cap = _install_rl(mod, {"*": qa_rows(4)})
        inst = make(mod, {**RL, "importance_sampling_level": "sequence",
                          "output_dir": str(tmp_path / "o"),
                          "final_model_dir": str(tmp_path / "f")})
        inst.prepare_model()
        inst.train_model()
        assert "grpo_train" in log and "train" not in log
        trainer = cap["grpo_trainer"]
        assert callable(trainer["reward_funcs"][0])
        row = trainer["train_dataset"][0]
        assert set(row) >= {"prompt", "images", "answer"}
        assert cap["grpo_config"]["importance_sampling_level"] == "sequence"
        assert cap["grpo_config"]["num_generations"] == 4
        assert "trainer" not in cap  # SFTTrainer never built
        assert "collator" not in cap

    def test_sft_still_uses_sft(self, mod, tmp_path):
        log, cap = _install_rl(mod, {"*": qa_rows(2)})
        inst = make(mod, {"output_dir": str(tmp_path / "o"), "final_model_dir": str(tmp_path / "f")})
        inst.prepare_model()
        inst.train_model()
        assert "train" in log and "grpo_train" not in log
