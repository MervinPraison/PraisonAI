"""task: text-diffusion — routing, config, data shaping, and the unsloth wiring.

unsloth does not run without a GPU, so the wiring tests put stand-ins for
``FastDiffusionModel`` / ``DiffusionTrainer`` / ``DiffusionConfig`` in
``sys.modules['unsloth']``. Their signatures copy unsloth 2026.12.4
(models/diffusion.py, models/diffusion_trainer.py), so the kwargs the trainer
builds are checked against the real parameter lists. The real path needs a
GPU smoke run.
"""
import json
import sys
import types
from dataclasses import dataclass
from typing import Optional

import httpx
import pytest

from praisonai_train.train import backend, tasks
from praisonai_train.train.llm.launch import trainer_invocation
from praisonai_train.train.text_diffusion import trainer as td

MODULE = "praisonai_train.train.text_diffusion.trainer"


# -- stand-ins with unsloth 2026.12.4's signatures ---------------------------
class FakeTokenizer:
    def __call__(self, text, add_special_tokens=True, **_):
        return {"input_ids": str(text).split()}

    def save_pretrained(self, path):
        (__import__("pathlib").Path(path) / "tokenizer.json").write_text("{}")


class FakeModel:
    def __init__(self):
        self.tuned = False
        self.mode = "eval"
        self.peft = None

    def save_pretrained(self, path):
        import os
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "adapter_config.json"), "w") as fh:
            json.dump({"peft": self.peft, "tuned": self.tuned}, fh)


CALLS = {}


class FastDiffusionModel:
    @staticmethod
    def from_pretrained(model_name="google/diffusiongemma-26B-A4B-it", max_seq_length=None,
                        dtype=None, load_in_4bit=False, load_in_8bit=False,
                        load_in_16bit=False, full_finetuning=False, token=None,
                        device_map="auto", device_map_planner_kwargs=None,
                        trust_remote_code=False, attn_implementation=None, revision=None,
                        return_tokenizer=True, **kwargs):
        CALLS["from_pretrained"] = dict(locals())
        return FakeModel(), FakeTokenizer()

    @staticmethod
    def get_peft_model(model, r=16, target_modules=None, lora_alpha=16, lora_dropout=0.0,
                       bias="none", use_gradient_checkpointing=True, random_state=3407,
                       task_type=None, **kwargs):
        CALLS["get_peft_model"] = {k: v for k, v in locals().items() if k != "model"}
        model.peft = {"r": r, "target_modules": target_modules}
        return model

    @staticmethod
    def for_inference(model):
        model.mode = "eval"
        return model

    @staticmethod
    def for_training(model, use_gradient_checkpointing=True):
        model.mode = "train"
        return model

    @staticmethod
    def generate_text(model, tokenizer, prompt=None, messages=None, max_new_tokens=256,
                      steps=None, block_length=None, temperature=0.0, stop_callback=None,
                      **kwargs):
        assert model.mode == "eval", "generation must run after for_inference"
        CALLS.setdefault("generate_text", []).append(
            {"tokenizer": tokenizer, "messages": messages,
             "max_new_tokens": max_new_tokens, "steps": steps,
             "block_length": block_length, "temperature": temperature, **kwargs})
        question = messages[-1]["content"]
        return f"answer {question}" if model.tuned else "i do not know"


@dataclass
class DiffusionConfig:  # SFTConfig fields the trainer sets, then the diffusion knobs
    output_dir: str = "outputs"
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    num_train_epochs: float = 3.0
    max_steps: int = -1
    learning_rate: float = 2e-5
    warmup_steps: float = 0  # transformers 5: no warmup_ratio; < 1 is a ratio
    logging_steps: float = 10
    seed: int = 42
    max_length: Optional[int] = 1024
    save_strategy: str = "steps"
    report_to: str = "all"
    push_to_hub: bool = False
    lr_scheduler_type: str = "linear"
    diffusion_eps: Optional[float] = None
    diffusion_time_weighting: Optional[str] = None
    diffusion_mask_token_id: Optional[int] = None
    diffusion_block_size: Optional[int] = None
    diffusion_compile: Optional[str] = "auto"


class DiffusionTrainer:
    def __init__(self, model=None, args=None, *pos, diffusion_profile=None, **kwargs):
        CALLS["trainer"] = {"model": model, "args": args, **kwargs}
        self.model = model

    def train(self):
        self.model.tuned = True


@pytest.fixture
def fake_unsloth(monkeypatch):
    CALLS.clear()
    mod = types.ModuleType("unsloth")
    mod.FastDiffusionModel = FastDiffusionModel
    mod.DiffusionTrainer = DiffusionTrainer
    mod.DiffusionConfig = DiffusionConfig
    monkeypatch.setitem(sys.modules, "unsloth", mod)
    return mod


class FakeDataset(list):
    """What load_dataset and split_eval use of datasets.Dataset."""

    @classmethod
    def from_list(cls, rows):
        return cls(rows)

    def train_test_split(self, test_size, seed):
        n = int(test_size) if test_size >= 1 else max(1, round(test_size * len(self)))
        return {"train": FakeDataset(self[n:]), "test": FakeDataset(self[:n])}


@pytest.fixture
def fake_datasets(monkeypatch):
    mod = types.ModuleType("datasets")
    mod.Dataset = FakeDataset
    monkeypatch.setitem(sys.modules, "datasets", mod)


# -- routing -----------------------------------------------------------------
@pytest.mark.parametrize("name", ["text-diffusion", "Diffusion_LM", "dllm"])
def test_every_name_routes_to_the_diffusion_trainer(name):
    assert trainer_invocation({"task": name, "model_name": "m"}) == ["-m", MODULE, "train"]
    spec = tasks.spec_for(name)
    assert spec.name == "text-diffusion" and spec.needs_unsloth and spec.extra == "llm"


# -- config ------------------------------------------------------------------
def test_config_requires_model_and_dataset_and_keeps_defaults():
    with pytest.raises(ValueError, match="model_name"):
        td.TextDiffusionTrainer(config={"dataset": "d"})
    with pytest.raises(ValueError, match="dataset"):
        td.TextDiffusionTrainer(config={"model": "m"})
    cfg = td.TextDiffusionTrainer(config={"model": "m", "dataset": "d", "lora_r": 8}).config
    assert cfg["model_name"] == "m" and cfg["lora_r"] == 8
    assert cfg["eval_size"] == td.DEFAULTS["eval_size"]


def test_bad_dtype_is_refused_without_importing_torch():
    assert td.resolve_dtype(None) is None
    with pytest.raises(ValueError, match="bfloat16"):
        td.resolve_dtype("int3")


def test_loader_kwargs_map_config_and_pass_unknown_options_safely():
    cfg = {**td.DEFAULTS, "model_name": "GSAI-ML/LLaDA-8B-Instruct", "trust_remote_code": True,
           "hf_token": "t", "revision": "abc", "device_map": "unsloth",
           "not_an_option": 1, "model_kwargs": {"attn_implementation": "sdpa", "cache_dir": "/c"}}
    kw = td.load_kwargs(cfg, FastDiffusionModel.from_pretrained)
    assert kw["model_name"] == "GSAI-ML/LLaDA-8B-Instruct" and kw["max_seq_length"] == 1024
    assert kw["trust_remote_code"] is True and kw["token"] == "t"
    assert kw["revision"] == "abc" and kw["device_map"] == "unsloth"  # named params pass
    assert kw["attn_implementation"] == "sdpa" and kw["cache_dir"] == "/c"  # model_kwargs wins
    assert "not_an_option" not in kw and kw["load_in_4bit"] is False
    FastDiffusionModel.from_pretrained(**kw)  # the real signature accepts every key


def test_lora_kwargs_leave_targets_to_the_family_unless_set():
    cfg = {**td.DEFAULTS, "lora_r": 32, "lora_alpha": 64}
    kw = td.peft_kwargs(cfg)
    assert kw == {"r": 32, "lora_alpha": 64, "lora_dropout": 0.0,
                  "use_gradient_checkpointing": True, "random_state": 3407}
    kw = td.peft_kwargs({**cfg, "lora_target_modules": ["q_proj"],
                         "peft_kwargs": {"use_rslora": True}})
    assert kw["target_modules"] == ["q_proj"] and kw["use_rslora"] is True


def test_training_args_pass_diffusion_knobs_and_never_push_from_the_trainer():
    cfg = {**td.DEFAULTS, "diffusion_eps": 1e-3, "diffusion_block_size": 32,
           "lr_scheduler_type": "cosine", "push_to_hub": True, "eval_size": 0.2,
           "training_kwargs": {"logging_steps": 1}}
    kw = td.training_args(cfg, DiffusionConfig)
    assert kw["diffusion_eps"] == 1e-3 and kw["diffusion_block_size"] == 32
    assert kw["lr_scheduler_type"] == "cosine" and kw["logging_steps"] == 1
    assert kw["push_to_hub"] is False and kw["max_steps"] == -1 and kw["max_length"] == 1024
    assert "eval_size" not in kw  # not a DiffusionConfig field
    assert kw["warmup_steps"] == td.DEFAULTS["warmup_ratio"] and "warmup_ratio" not in kw
    DiffusionConfig(**kw)


# -- data --------------------------------------------------------------------
def test_rows_of_every_chat_shape_become_prompt_completion():
    rows = [
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]},
        {"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]},
        {"instruction": "add", "input": "1 1", "output": "2"},
        {"prompt": "p", "response": "r"},
        {"text": "no answer here"},
    ]
    shaped, skipped = td.shape_rows(rows, system="be brief")
    assert skipped == 1 and len(shaped) == 4
    assert shaped[1] == {"prompt": [{"role": "system", "content": "be brief"},
                                    {"role": "user", "content": "q"}],
                         "completion": [{"role": "assistant", "content": "a"}]}
    assert shaped[2]["prompt"][-1]["content"] == "add\nInput: 1 1"
    ex = td.eval_examples(shaped, limit=2)
    assert ex[1] == {"messages": shaped[1]["prompt"], "reference": "a"} and len(ex) == 2


def test_no_usable_row_is_an_error():
    with pytest.raises(ValueError, match="assistant answer"):
        td.shape_rows([{"text": "x"}])


# -- the whole run, on the stand-ins -----------------------------------------
@pytest.mark.parametrize("wrapped", [False, True])
def test_gated_model_reports_hub_access_instructions(
    wrapped, tmp_path, fake_unsloth, monkeypatch, capsys,
):
    errors = pytest.importorskip("huggingface_hub.errors")
    model = "google/diffusiongemma-26B-A4B-it"
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps({
        "model_name": model, "dataset": "unused.jsonl",
        "output_dir": str(tmp_path / "out"),
    }))

    def load(**kwargs):
        request = httpx.Request("GET", f"https://huggingface.co/{model}/resolve/main/config.json")
        error = errors.GatedRepoError("access denied", response=httpx.Response(401, request=request))
        if wrapped:
            raise OSError("You are trying to access a gated repo.") from error
        raise error

    monkeypatch.setattr(FastDiffusionModel, "from_pretrained", staticmethod(load))
    with pytest.raises(SystemExit) as exc:
        td.main(["train", "--config", str(config)])
    assert exc.value.code == 1
    message = capsys.readouterr().err
    assert f"https://huggingface.co/{model}" in message
    assert "hf auth login" in message and "HF_TOKEN" in message


def test_other_model_load_errors_are_preserved(fake_unsloth, monkeypatch):
    error = OSError("disk full")

    def load(**kwargs):
        raise error

    monkeypatch.setattr(FastDiffusionModel, "from_pretrained", staticmethod(load))
    trainer = td.TextDiffusionTrainer(config={"model_name": "model", "dataset": "rows.jsonl"})
    with pytest.raises(OSError) as exc:
        trainer.load_model()
    assert exc.value is error


def test_train_wires_unsloth_and_reports_base_and_tuned(tmp_path, fake_unsloth,
                                                       fake_datasets, monkeypatch):
    data = tmp_path / "chat.jsonl"
    rows = [{"messages": [{"role": "user", "content": f"q{i}"},
                          {"role": "assistant", "content": f"answer q{i}"}]} for i in range(10)]
    data.write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(td.common, "load_raw_dataset", lambda cfg: rows)
    t = td.TextDiffusionTrainer(config={
        "model_name": "google/diffusiongemma-26B-A4B-it", "dataset": str(data),
        "output_dir": str(tmp_path / "out"), "eval_size": 2, "max_steps": 3,
        "diffusion_eps": 0.01, "sample_steps": 8, "sample_kwargs": {"alg": "entropy"}})
    report = t.train()

    assert CALLS["from_pretrained"]["model_name"] == "google/diffusiongemma-26B-A4B-it"
    assert CALLS["get_peft_model"]["target_modules"] is None
    tr = CALLS["trainer"]
    assert isinstance(tr["args"], DiffusionConfig) and tr["args"].diffusion_eps == 0.01
    assert tr["args"].max_steps == 3 and tr["processing_class"] is t.tokenizer
    assert len(tr["train_dataset"]) == 8 and set(tr["train_dataset"][0]) == {"prompt", "completion"}
    gen = CALLS["generate_text"]
    assert len(gen) == 4 and gen[0]["steps"] == 8 and gen[0]["alg"] == "entropy"
    assert gen[0]["messages"] == [{"role": "user", "content": "q0"}]
    # prompts end where training's answers start (TrainedPromptTokenizer)
    assert type(gen[0]["tokenizer"]).__name__ == "TrainedPromptTokenizer"
    assert gen[0]["tokenizer"]._tok is t.tokenizer

    saved = json.loads((tmp_path / "out" / "final" / "eval.json").read_text())
    assert saved["base"]["exact_match"] == 0.0 and saved["tuned"]["exact_match"] == 1.0
    assert saved["change"]["token_f1"] > 0 and saved["eval_rows"] == 2
    assert report["tuned"]["exact_match"] == 1.0
    assert json.loads((tmp_path / "out" / "final" / "adapter_config.json").read_text())["tuned"]
    assert t.model.mode == "train"  # put back after scoring


def test_no_lora_trains_every_weight_instead_of_a_frozen_model(fake_unsloth):
    t = td.TextDiffusionTrainer(config={"model": "m", "dataset": "d", "lora_r": 0})
    t.load_model()
    assert CALLS["from_pretrained"]["full_finetuning"] is True
    assert "get_peft_model" not in CALLS


def test_full_finetuning_skips_lora(tmp_path, fake_unsloth):
    t = td.TextDiffusionTrainer(config={"model": "m", "dataset": "d", "full_finetuning": True})
    t.load_model()
    assert CALLS["from_pretrained"]["full_finetuning"] is True
    assert "get_peft_model" not in CALLS


@pytest.fixture(autouse=True)
def _not_a_mac(monkeypatch):
    """These tests fake unsloth's CUDA classes; on a Mac with MLX the trainer
    would (rightly) refuse before reaching them."""
    monkeypatch.setattr(backend, "mlx_available", lambda: False)


def test_refused_on_mlx_with_a_clear_reason(monkeypatch):
    monkeypatch.setattr(backend, "mlx_available", lambda: True)
    t = td.TextDiffusionTrainer(config={"model": "m", "dataset": "d"})
    with pytest.raises(RuntimeError, match="needs an NVIDIA GPU"):
        t.load_model()


def test_missing_unsloth_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "unsloth", None)
    t = td.TextDiffusionTrainer(config={"model": "m", "dataset": "d"})
    with pytest.raises(RuntimeError, match=r"praisonai-train\[cuda\]"):
        t.load_model()
