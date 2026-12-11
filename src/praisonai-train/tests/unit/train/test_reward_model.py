"""method: reward on CPU: what reaches unsloth, and which routes are refused.

A reward model is a sequence classifier with one output (a score per answer).
It is loaded through unsloth's FastModel with
``auto_model=AutoModelForSequenceClassification, num_labels=1`` (both real
``FastModel.from_pretrained`` parameters, unsloth/models/loader.py), trained by
TRL's RewardTrainer, and has no generate and no GGUF.
"""

import sys
import types

import pytest

from praisonai_train.train.llm import trainer as trainer_mod
from praisonai_train.train.llm.methods import TRAINING_METHODS

LLAMA_CFG = {"architectures": ["LlamaForCausalLM"], "model_type": "llama"}
SEQ_CLS = object()  # stands in for transformers.AutoModelForSequenceClassification


class _KnowsEveryType:
    def __contains__(self, _):
        return True


class _Recorder:
    def __init__(self, tok):
        self.tok, self.calls = tok, []

    def from_pretrained(self, **kw):
        self.calls.append(("from_pretrained", kw))
        return types.SimpleNamespace(config=None, generation_config=None), self.tok

    def get_peft_model(self, model, **kw):
        self.calls.append(("get_peft_model", kw))
        return model


class _Tok:
    chat_template = "{{ x }}"
    eos_token = "</s>"
    pad_token = None

    def apply_chat_template(self, *a, **k):
        return "x"


def _trainer(monkeypatch, config):
    fake_tf = types.ModuleType("transformers")
    fake_tf.CONFIG_MAPPING = _KnowsEveryType()  # host-independent model-type probe
    fake_tf.AutoModelForSequenceClassification = SEQ_CLS
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    tok = _Tok()
    flm, fm = _Recorder(tok), _Recorder(tok)
    monkeypatch.setattr(trainer_mod, "FastLanguageModel", flm, raising=False)
    monkeypatch.setattr(trainer_mod, "FastModel", fm, raising=False)
    monkeypatch.setitem(sys.modules, "unsloth", types.SimpleNamespace(FastLanguageModel=flm))
    monkeypatch.setattr(trainer_mod, "torch", types.SimpleNamespace(), raising=False)
    tm = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    tm.config = {"model_name": "unsloth/Qwen3-0.6B", "max_seq_length": 256,
                 "method": "reward", "load_in_4bit": False, **config}
    tm._model_cfg_cache = LLAMA_CFG
    tm.processor = None
    return tm, flm, fm


def _calls(rec, name):
    return [kw for n, kw in rec.calls if n == name]


def test_reward_is_accepted():
    assert trainer_mod.TrainModel.resolve_method({"method": "reward"}) == "reward"


def test_reward_loads_a_one_score_classifier_through_fastmodel(monkeypatch):
    tm, flm, fm = _trainer(monkeypatch, {})
    tm.prepare_model()
    loaded = _calls(fm, "from_pretrained")
    assert len(loaded) == 1 and not _calls(flm, "from_pretrained")
    assert loaded[0]["auto_model"] is SEQ_CLS and loaded[0]["num_labels"] == 1
    # LoRA through the same class; unsloth itself keeps the score head trainable.
    assert _calls(fm, "get_peft_model") and not _calls(flm, "get_peft_model")


def test_reward_reload_for_export_is_the_same_classifier(monkeypatch):
    tm, flm, fm = _trainer(monkeypatch, {"final_model_dir": "out"})
    tm.load_model()
    loaded = _calls(fm, "from_pretrained")
    assert loaded and loaded[0]["auto_model"] is SEQ_CLS and loaded[0]["num_labels"] == 1
    assert not _calls(flm, "from_pretrained")


def test_other_methods_load_a_causal_lm(monkeypatch):
    tm, flm, fm = _trainer(monkeypatch, {"method": "dpo"})
    tm.prepare_model()
    loaded = _calls(flm, "from_pretrained")
    assert loaded and "auto_model" not in loaded[0] and "num_labels" not in loaded[0]


@pytest.mark.parametrize("route", ["prepare_for_inference", "save_model_gguf",
                                   "create_and_push_ollama_model"])
def test_reward_model_refuses_generation_and_gguf(monkeypatch, route):
    tm, _, _ = _trainer(monkeypatch, {"hf_model_name": "me/rm", "ollama_model": "rm"})
    with pytest.raises(ValueError, match="reward model"):
        getattr(tm, route)()


@pytest.mark.parametrize("key", ["huggingface_save_gguf", "ollama_save"])
def test_reward_gguf_targets_refused_before_training(key):
    with pytest.raises(ValueError, match="reward model"):
        trainer_mod.refuse_scorer_route({"method": "reward", key: True}, key)
    trainer_mod.refuse_scorer_route({"method": "dpo", key: True}, key)



@pytest.mark.parametrize("where", ["top", "peft_kwargs"])
def test_reward_keeps_score_head_when_user_sets_modules_to_save(monkeypatch, where):
    # unsloth adds the score head only when modules_to_save is None
    # (unsloth/models/vision.py get_peft_model); a user list would leave the
    # fresh head frozen and unsaved.
    cfg = ({"modules_to_save": ["embed_tokens"]} if where == "top"
           else {"peft_kwargs": {"modules_to_save": ["embed_tokens"]}})
    tm, _, fm = _trainer(monkeypatch, cfg)
    tm.prepare_model()
    peft = _calls(fm, "get_peft_model")[0]
    assert peft["modules_to_save"] == ["embed_tokens", "score"]
    # the user's config is not mutated
    src = cfg["modules_to_save"] if where == "top" else cfg["peft_kwargs"]["modules_to_save"]
    assert src == ["embed_tokens"]


def test_reward_without_modules_to_save_leaves_it_to_unsloth(monkeypatch):
    tm, _, fm = _trainer(monkeypatch, {})
    tm.prepare_model()
    assert "modules_to_save" not in _calls(fm, "get_peft_model")[0]


def test_reward_does_not_duplicate_score(monkeypatch):
    tm, _, fm = _trainer(monkeypatch, {"modules_to_save": ["score"]})
    tm.prepare_model()
    assert _calls(fm, "get_peft_model")[0]["modules_to_save"] == ["score"]


def test_non_scorer_modules_to_save_unchanged(monkeypatch):
    tm, flm, _ = _trainer(monkeypatch, {"method": "dpo", "modules_to_save": ["lm_head"]})
    tm.prepare_model()
    assert _calls(flm, "get_peft_model")[0]["modules_to_save"] == ["lm_head"]
