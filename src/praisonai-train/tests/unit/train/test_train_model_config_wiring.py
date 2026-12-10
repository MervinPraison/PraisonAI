"""train_model() end to end with fake TRL classes: what reaches the config.

The fakes are dataclasses with the field sets TRL 1.15 really has (checked
on a live install): no `warmup_ratio` (transformers 5 removed it), no
`max_prompt_length` on DPOConfig, method-only keys on the method's config.
"""

import dataclasses
import types

import pytest

from praisonai_train.train.llm import trainer as trainer_mod

_COMMON = dict(output_dir="o", per_device_train_batch_size=1, gradient_accumulation_steps=1,
               warmup_steps=0.0, learning_rate=0.0, fp16=False, bf16=False, logging_steps=1,
               logging_first_step=True, optim="x", weight_decay=0.0, lr_scheduler_type="x",
               seed=0, report_to="none", max_steps=-1, num_train_epochs=1.0,
               save_strategy="no", save_steps=1, max_length=0, ddp_find_unused_parameters=True)


def _cfg_class(name, extra):
    fields = [(k, type(v), dataclasses.field(default=v)) for k, v in {**_COMMON, **extra}.items()]
    return dataclasses.make_dataclass(name, fields)


FakeSFTConfig = _cfg_class("SFTConfig", {"dataset_text_field": "text", "dataset_num_proc": 0,
                                         "packing": False, "assistant_only_loss": False})
# A preference config whose own knob does NOT exist on SFTConfig.
FakeDPOConfig = _cfg_class("DPOConfig", {"beta": 0.1, "loss_type": "sigmoid"})


class _Trainer:
    last = None

    def __init__(self, **kw):
        self.kw = kw
        _Trainer.last = self

    def train(self, resume_from_checkpoint=None):
        pass


class _DS(list):
    column_names = ["prompt", "chosen", "rejected"]


class _Model:
    generation_config = None
    config = None

    def save_pretrained(self, path):
        pass


class _Tok:
    chat_template = None

    def save_pretrained(self, path):
        pass

    def apply_chat_template(self, *a, **k):
        raise ValueError("no template")


def _run(monkeypatch, tmp_path, config, method="dpo", model_config=None):
    monkeypatch.setattr(trainer_mod, "is_bfloat16_supported", lambda: False, raising=False)
    monkeypatch.setattr(trainer_mod, "SFTConfig", FakeSFTConfig, raising=False)
    monkeypatch.setattr(trainer_mod, "DPOConfig", FakeDPOConfig, raising=False)
    monkeypatch.setattr(trainer_mod, "DPOTrainer", _Trainer, raising=False)
    monkeypatch.setattr(trainer_mod, "SFTTrainer", _Trainer, raising=False)
    monkeypatch.setattr(trainer_mod, "DistillationTrainer", _Trainer, raising=False)
    tm = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    tm.config = {"model_name": "m", "max_seq_length": 64, "method": method,
                 "final_model_dir": str(tmp_path / "out"), "output_dir": str(tmp_path),
                 "max_steps": 1, **config}
    tm._distributed = model_config is not None
    tm._model_cfg_cache = model_config
    tm.model, tm.hf_tokenizer, tm.processor = _Model(), _Tok(), None
    tm.load_datasets = lambda: _DS([{"prompt": "p", "chosen": "c", "rejected": "r"}])
    tm.train_model()
    return _Trainer.last.kw["args"]


def _warnings_about(key, capsys):
    return [ln for ln in capsys.readouterr().out.splitlines()
            if "WARNING" in ln and key in ln]


@pytest.mark.parametrize("overrides, model_fields, expected", [
    ({}, {}, False),
    ({"ddp_find_unused_parameters": True}, {}, True),
    ({"ddp_find_unused_parameters": False}, {"num_experts": 8}, False),
    ({"fsdp2": True}, {}, True),
])
def test_ddp_default_and_overrides_reach_the_trainer(
    monkeypatch, tmp_path, overrides, model_fields, expected,
):
    args = _run(monkeypatch, tmp_path, overrides, method="sft", model_config={
        "architectures": ["Qwen3ForCausalLM"], **model_fields,
    })
    assert args.ddp_find_unused_parameters is expected


def test_training_arguments_reach_a_non_sft_config(monkeypatch, tmp_path):
    """P0-5: an SFTConfig-only filter deleted every DPO/GRPO-only key."""
    args = _run(monkeypatch, tmp_path, {"training_arguments": {"loss_type": "ipo"}})
    assert args.loss_type == "ipo"


@pytest.mark.parametrize("accepts_max_length", [False, True])
def test_distill_respects_its_length_fields(monkeypatch, tmp_path, capsys, accepts_max_length):
    fields = {**_COMMON, "max_completion_length": 0}
    if not accepts_max_length:
        fields.pop("max_length")
    config_cls = dataclasses.make_dataclass(
        "DistillationConfig",
        [(key, type(value), dataclasses.field(default=value)) for key, value in fields.items()],
    )
    monkeypatch.setattr(trainer_mod, "DistillationConfig", config_cls, raising=False)

    args = _run(monkeypatch, tmp_path, {"teacher_model": "teacher", "max_completion_length": 32},
                method="distill")
    output = capsys.readouterr().out
    assert args.max_completion_length == 32
    assert getattr(args, "max_length", None) == (64 if accepts_max_length else None)
    assert ("max_seq_length does not cap" in output) is not accepts_max_length
    assert not any("WARNING" in line and "max_length" in line for line in output.splitlines())


def test_warmup_ratio_becomes_fractional_warmup_steps(monkeypatch, tmp_path, capsys):
    """P1-3: transformers 5 has no warmup_ratio; warmup_steps < 1 is a ratio."""
    args = _run(monkeypatch, tmp_path, {"warmup_ratio": 0.1})
    assert args.warmup_steps == pytest.approx(0.1)
    assert not _warnings_about("warmup_ratio", capsys)


def test_max_prompt_length_not_forced_on_configs_without_it(monkeypatch, tmp_path, capsys):
    """P1-4: TRL 1.15 DPOConfig has no max_prompt_length; setting it by
    default only produced a WARNING on every preference run."""
    _run(monkeypatch, tmp_path, {})
    assert not _warnings_about("max_prompt_length", capsys)


def test_max_prompt_length_set_by_default_where_the_config_takes_it(monkeypatch, tmp_path):
    old = _cfg_class("DPOConfig", {"beta": 0.1, "max_prompt_length": 0})
    monkeypatch.setattr(trainer_mod, "DPOConfig", old, raising=False)
    monkeypatch.setattr(trainer_mod, "is_bfloat16_supported", lambda: False, raising=False)
    monkeypatch.setattr(trainer_mod, "SFTConfig", FakeSFTConfig, raising=False)
    monkeypatch.setattr(trainer_mod, "DPOTrainer", _Trainer, raising=False)
    tm = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    tm.config = {"model_name": "m", "max_seq_length": 64, "method": "dpo", "max_steps": 1,
                 "final_model_dir": str(tmp_path / "o"), "output_dir": str(tmp_path)}
    tm.model, tm.hf_tokenizer, tm.processor = _Model(), _Tok(), None
    tm.load_datasets = lambda: _DS([{}])
    tm.train_model()
    assert _Trainer.last.kw["args"].max_prompt_length == 32


def test_orpo_and_cpo_found_in_trl_experimental(monkeypatch):
    """P0-4: TRL 1.x keeps ORPO/CPO only in trl.experimental.*"""
    import sys

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    for name in ("unsloth", "unsloth.chat_templates", "torch", "transformers", "datasets", "psutil"):
        mod(name, FastLanguageModel=object(), FastModel=object(), is_bfloat16_supported=object(),
            standardize_sharegpt=object(), get_chat_template=object(), TextStreamer=object(),
            TrainingArguments=object(), load_dataset=object(), concatenate_datasets=object(),
            virtual_memory=object(), UnslothTrainer=object(), UnslothTrainingArguments=object())
    mod("trl", SFTTrainer=object(), SFTConfig=object())
    mod("trl.experimental")
    mod("trl.experimental.orpo", ORPOTrainer="orpoT", ORPOConfig="orpoC")
    mod("trl.experimental.cpo", CPOTrainer="cpoT", CPOConfig="cpoC")
    from praisonai_train import preflight
    monkeypatch.setattr(preflight, "check", lambda *a, **k: [])
    keep = dict(trainer_mod.__dict__)
    try:
        trainer_mod._lazy_import_training_deps()
        found = {k: trainer_mod.__dict__.get(k) for k in
                 ("ORPOTrainer", "ORPOConfig", "CPOTrainer", "CPOConfig")}
    finally:
        trainer_mod.__dict__.clear()
        trainer_mod.__dict__.update(keep)
    assert found == {"ORPOTrainer": "orpoT", "ORPOConfig": "orpoC",
                     "CPOTrainer": "cpoT", "CPOConfig": "cpoC"}


def test_reward_refuses_a_causal_lm(monkeypatch, tmp_path):
    """P0-2: RewardTrainer reads logits.squeeze(-1) as one score per row; a
    causal LM's [B, seq, vocab] logits trained nothing useful, silently."""
    with pytest.raises(ValueError, match="sequence-classification"):
        _run(monkeypatch, tmp_path, {}, method="reward")


def test_reward_accepts_a_sequence_classifier_under_peft():
    from praisonai_train.train.llm.model_compat import is_sequence_classifier

    class LlamaForSequenceClassification:
        pass

    class PeftModel:
        def get_base_model(self):
            return LlamaForSequenceClassification()

    assert is_sequence_classifier(PeftModel())
    assert not is_sequence_classifier(_Model())


def _kwargs_subclass(base, name):
    """unsloth's patched configs: a dataclass parent and an __init__(**kwargs)
    that forwards to it (unsloth 2026.12.4 UnslothSFTConfig / UnslothDPOConfig)."""
    def __init__(self, *args, vllm_sampling_params=None, **kwargs):
        base.__init__(self, *args, **kwargs)
    return type(name, (base,), {"__init__": __init__})


def test_kwargs_configs_still_get_warmup_steps_from_warmup_ratio(monkeypatch, tmp_path, capsys):
    """Review item 3: with **kwargs the filter used to give up, so warmup_ratio
    reached a config without the field and warmup became 0."""
    monkeypatch.setattr(trainer_mod, "DPOConfig",
                        _kwargs_subclass(FakeDPOConfig, "UnslothDPOConfig"), raising=False)
    monkeypatch.setattr(trainer_mod, "is_bfloat16_supported", lambda: False, raising=False)
    monkeypatch.setattr(trainer_mod, "SFTConfig", FakeSFTConfig, raising=False)
    monkeypatch.setattr(trainer_mod, "DPOTrainer", _Trainer, raising=False)
    tm = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    tm.config = {"model_name": "m", "max_seq_length": 64, "method": "dpo", "max_steps": 1,
                 "final_model_dir": str(tmp_path / "o"), "output_dir": str(tmp_path),
                 "warmup_ratio": 0.1, "training_arguments": {"not_a_field": 1}}
    tm.model, tm.hf_tokenizer, tm.processor = _Model(), _Tok(), None
    tm.load_datasets = lambda: _DS([{}])
    tm.train_model()
    args = _Trainer.last.kw["args"]
    assert args.warmup_steps == pytest.approx(0.1)
    assert _warnings_about("not_a_field", capsys), "unknown keys must be named"


def test_every_method_trainer_is_imported_from_trl_or_experimental(monkeypatch):
    """The TRL imports come from TRAINING_METHODS: a method added there is
    found at the top level or in trl.experimental.<method>, with no import code."""
    import sys
    from praisonai_train.train.llm.methods import TRAINING_METHODS

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    stub = dict(FastLanguageModel=object(), FastModel=object(), is_bfloat16_supported=object(),
                standardize_sharegpt=object(), get_chat_template=object(), TextStreamer=object(),
                TrainingArguments=object(), load_dataset=object(), concatenate_datasets=object(),
                virtual_memory=object(), UnslothTrainer=object(), UnslothTrainingArguments=object())
    for name in ("unsloth", "unsloth.chat_templates", "torch", "transformers", "datasets", "psutil"):
        mod(name, **stub)
    top, exp = {"SFTTrainer": 1, "SFTConfig": 1}, {}
    for i, (method, spec) in enumerate(TRAINING_METHODS.items()):
        if method in ("sft", "cpt"):
            continue
        target = top if i % 2 else exp.setdefault(method, {})
        target.update({spec["trainer"]: f"{method}T", spec["config"]: f"{method}C"})
    mod("trl", **top)
    mod("trl.experimental")
    for method, attrs in exp.items():
        mod(f"trl.experimental.{method}", **attrs)
    from praisonai_train import preflight
    monkeypatch.setattr(preflight, "check", lambda *a, **k: [])
    keep = dict(trainer_mod.__dict__)
    try:
        trainer_mod._lazy_import_training_deps()
        got = dict(trainer_mod.__dict__)
    finally:
        trainer_mod.__dict__.clear()
        trainer_mod.__dict__.update(keep)
    for method, spec in TRAINING_METHODS.items():
        if method not in ("sft", "cpt"):
            assert got.get(spec["trainer"]) == f"{method}T", method
            assert got.get(spec["config"]) == f"{method}C", method


def test_save_safetensors_sent_only_when_asked(monkeypatch, tmp_path, capsys):
    """transformers 5 dropped the field: sending it by default printed a
    WARNING on every DGX run."""
    _run(monkeypatch, tmp_path, {})
    assert not _warnings_about("save_safetensors", capsys)
    # asked for explicitly: it is sent (and named, since this config lacks it)
    _run(monkeypatch, tmp_path, {"save_safetensors": False})
    assert _warnings_about("save_safetensors", capsys)
