"""unsloth_train, LoRA+ (loraplus_lr_ratio) and Q-GaLore (q_galore_config).

unsloth.trainer: ``unsloth_train(trainer)`` is unsloth's gradient-accumulation
fix (a plain ``trainer.train()`` on transformers > 4.45.2, its own loop that
takes no arguments before). ``loraplus_lr_ratio`` and ``q_galore_config`` are
``UnslothTrainingArguments`` fields, read only by ``UnslothTrainer``'s
``create_optimizer``.
"""

import dataclasses
import sys
import types

import pytest

from praisonai_train.train.llm import trainer as trainer_mod

_COMMON = dict(output_dir="o", per_device_train_batch_size=1, gradient_accumulation_steps=1,
               warmup_steps=0.0, learning_rate=0.0, fp16=False, bf16=False, logging_steps=1,
               logging_first_step=True, optim="x", weight_decay=0.0, lr_scheduler_type="x",
               seed=0, report_to="none", max_steps=-1, num_train_epochs=1.0,
               save_strategy="no", save_steps=1, max_length=0, dataset_text_field="text",
               dataset_num_proc=0, packing=False, assistant_only_loss=False)


def _cfg(name, extra=None):
    fields = [(k, object, dataclasses.field(default=v))
              for k, v in {**_COMMON, **(extra or {})}.items()]
    return dataclasses.make_dataclass(name, fields)


FakeSFTConfig = _cfg("SFTConfig")
FakeUnslothArgs = _cfg("UnslothTrainingArguments", {
    "embedding_learning_rate": None, "loraplus_lr_ratio": None, "q_galore_config": None})


@dataclasses.dataclass
class FakeQGaloreConfig:
    rank: int = 256
    update_proj_gap: int = 200


class _Trainer:
    last = None

    def __init__(self, **kw):
        self.kw, self.trained = kw, []
        type(self).last = self

    def train(self, resume_from_checkpoint=None):
        self.trained.append(resume_from_checkpoint)


class _SFT(_Trainer):
    pass


class _Unsloth(_Trainer):
    pass


class _DS(list):
    column_names = ["text"]

    def select(self, idx):  # main samples raw_dataset.select(...)["text"]
        return {"text": [self[i]["text"] for i in idx]}


class _Model:
    generation_config = None
    config = None

    def save_pretrained(self, path):
        pass


class _Tok:
    chat_template = None

    def save_pretrained(self, path):
        pass


def _fake_unsloth(monkeypatch, **attrs):
    mod = types.ModuleType("unsloth")
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, "unsloth", mod)
    return mod


def _run(monkeypatch, tmp_path, config, method="sft"):
    monkeypatch.setattr(trainer_mod, "is_bfloat16_supported", lambda: False, raising=False)
    monkeypatch.setattr(trainer_mod, "SFTConfig", FakeSFTConfig, raising=False)
    monkeypatch.setattr(trainer_mod, "SFTTrainer", _SFT, raising=False)
    monkeypatch.setattr(trainer_mod, "UnslothTrainingArguments", FakeUnslothArgs, raising=False)
    monkeypatch.setattr(trainer_mod, "UnslothTrainer", _Unsloth, raising=False)
    _SFT.last = _Unsloth.last = None
    tm = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    tm.config = {"model_name": "m", "max_seq_length": 64, "method": method,
                 "final_model_dir": str(tmp_path / "out"), "output_dir": str(tmp_path),
                 "max_steps": 1, "assistant_only_loss": False, **config}
    tm.model, tm.hf_tokenizer, tm.chat_tokenizer, tm.processor = _Model(), _Tok(), _Tok(), None
    tm.load_datasets = lambda: _DS([{"text": "t"}])
    tm.train_model()
    return tm


# --- unsloth_train ---------------------------------------------------------
def test_training_runs_through_unsloth_train_when_unsloth_has_it(monkeypatch, tmp_path):
    seen = []
    _fake_unsloth(monkeypatch, unsloth_train=lambda trainer, *a, **k: seen.append((trainer, a, k)))
    _run(monkeypatch, tmp_path, {})
    assert seen == [(_SFT.last, (), {})]
    assert _SFT.last.trained == []


def test_resume_goes_to_trainer_train_with_the_checkpoint(monkeypatch, tmp_path):
    """unsloth's own loop (old transformers) takes no arguments: resume needs train()."""
    seen = []
    _fake_unsloth(monkeypatch, unsloth_train=lambda trainer, *a, **k: seen.append(trainer))
    ckpt = tmp_path / "checkpoint-7"
    ckpt.mkdir()
    _run(monkeypatch, tmp_path, {"resume_from_checkpoint": True})
    assert seen == []
    assert _SFT.last.trained == [str(ckpt)]


def test_without_unsloth_train_the_trainer_trains_itself(monkeypatch, tmp_path):
    _fake_unsloth(monkeypatch)  # MLX's unsloth exports no unsloth_train
    _run(monkeypatch, tmp_path, {})
    assert _SFT.last.trained == [None]


# --- LoRA+ / Q-GaLore -------------------------------------------------------
def test_loraplus_on_sft_runs_on_unsloth_trainer(monkeypatch, tmp_path):
    _fake_unsloth(monkeypatch)
    _run(monkeypatch, tmp_path, {"loraplus_lr_ratio": 16})
    assert _SFT.last is None and _Unsloth.last is not None
    args = _Unsloth.last.kw["args"]
    assert isinstance(args, FakeUnslothArgs) and args.loraplus_lr_ratio == 16.0


def test_sft_without_the_keys_keeps_sft_trainer(monkeypatch, tmp_path):
    _fake_unsloth(monkeypatch)
    _run(monkeypatch, tmp_path, {})
    assert _Unsloth.last is None and isinstance(_SFT.last.kw["args"], FakeSFTConfig)


def test_q_galore_mapping_becomes_a_qgaloreconfig(monkeypatch, tmp_path):
    _fake_unsloth(monkeypatch, QGaloreConfig=FakeQGaloreConfig)
    _run(monkeypatch, tmp_path, {"q_galore_config": {"rank": 64}}, method="cpt")
    q = _Unsloth.last.kw["args"].q_galore_config
    assert isinstance(q, FakeQGaloreConfig) and q.rank == 64 and q.update_proj_gap == 200


@pytest.mark.parametrize("config,expect_note", [
    ({}, True),
    ({"full_finetuning": "false"}, True),
    ({"full_finetuning": True}, False),
    ({"full_finetuning": "true"}, False),
    ({"modules_to_save": ["embed_tokens"]}, False),
])
def test_cpt_warns_about_frozen_embeddings_only_when_relevant(
    monkeypatch, tmp_path, capsys, config, expect_note,
):
    _run(monkeypatch, tmp_path, config, method="cpt")
    assert ("trains no embeddings" in capsys.readouterr().out) is expect_note


def test_q_galore_true_means_the_defaults(monkeypatch, tmp_path):
    _fake_unsloth(monkeypatch, QGaloreConfig=FakeQGaloreConfig)
    _run(monkeypatch, tmp_path, {"q_galore_config": True})
    assert _Unsloth.last.kw["args"].q_galore_config == FakeQGaloreConfig()


def test_q_galore_refused_where_unsloth_has_no_qgaloreconfig(monkeypatch, tmp_path):
    _fake_unsloth(monkeypatch)  # MLX
    with pytest.raises(ValueError, match="q_galore_config"):
        _run(monkeypatch, tmp_path, {"q_galore_config": {"rank": 64}})


@pytest.mark.parametrize("method", ["dpo", "orpo", "grpo", "kto"])
@pytest.mark.parametrize("key,value", [("loraplus_lr_ratio", 16), ("q_galore_config", {})])
def test_other_methods_refuse_the_keys_before_any_download(method, key, value):
    with pytest.raises(ValueError, match=f"{key}.*{method}"):
        trainer_mod.unsloth_optimizer_options({"method": method, key: value})


@pytest.mark.parametrize("method", ["sft", "cpt"])
def test_loraplus_with_q_galore_refused_before_any_download(method):
    # unsloth raises _LORAPLUS_WITH_Q_GALORE only in UnslothTrainingArguments,
    # after the model is loaded; refuse the pair at validate time instead.
    with pytest.raises(ValueError, match="loraplus_lr_ratio.*q_galore_config"):
        trainer_mod.unsloth_optimizer_options(
            {"method": method, "loraplus_lr_ratio": 16, "q_galore_config": True})


def test_optimizer_keys_are_known_keys():
    assert {"loraplus_lr_ratio", "q_galore_config"} <= trainer_mod.TrainModel.KNOWN_KEYS


def test_an_unsloth_without_loraplus_refuses_instead_of_dropping_it(monkeypatch, tmp_path):
    _fake_unsloth(monkeypatch)
    old = _cfg("UnslothTrainingArguments", {"embedding_learning_rate": None})
    monkeypatch.setattr(trainer_mod, "UnslothTrainingArguments", old, raising=False)
    monkeypatch.setattr(trainer_mod, "is_bfloat16_supported", lambda: False, raising=False)
    monkeypatch.setattr(trainer_mod, "UnslothTrainer", _Unsloth, raising=False)
    tm = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    tm.config = {"model_name": "m", "max_seq_length": 64, "method": "cpt", "max_steps": 1,
                 "output_dir": str(tmp_path), "loraplus_lr_ratio": 16}
    tm.model, tm.hf_tokenizer, tm.processor = _Model(), _Tok(), None
    tm.load_datasets = lambda: _DS([{"text": "t"}])
    with pytest.raises(ValueError, match="loraplus_lr_ratio"):
        tm.train_model()
