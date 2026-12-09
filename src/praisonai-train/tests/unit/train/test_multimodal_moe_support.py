"""Multimodal / MoE checkpoints (Qwen3.5, Qwen4-35B-A3B, Gemma 4) on CPU.

Each test drives the trainer's real code with stand-ins for unsloth and the
tokenizer, and asserts what reaches them: which loader, which LoRA selectors,
which chat-template keywords, which stop token is saved.
"""

import importlib
import importlib.abc
import importlib.machinery
import json
import sys
import types

import pytest

from praisonai_train import preflight
from praisonai_train.train.llm import model_compat as mc
from praisonai_train.train.llm import trainer as trainer_mod

QWEN4_CFG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "text_config": {"model_type": "qwen4_moe_text", "num_experts": 256},
    "vision_config": {"depth": 2},
}
LLAMA_CFG = {"architectures": ["LlamaForCausalLM"], "model_type": "llama"}


# --------------------------------------------------------------------------
# stand-ins
# --------------------------------------------------------------------------
class _Recorder:
    """Records from_pretrained / get_peft_model / for_inference calls."""

    def __init__(self, name, tokenizer):
        self.name, self.tokenizer, self.calls = name, tokenizer, []

    def from_pretrained(self, **kw):
        self.calls.append(("from_pretrained", kw))
        return _Model(), self.tokenizer

    def get_peft_model(self, model, **kw):
        self.calls.append(("get_peft_model", kw))
        return model

    def for_inference(self, model):
        self.calls.append(("for_inference", {}))


class _GenCfg:
    def __init__(self, eos):
        self.eos_token_id = eos
        self.saved_to = None

    def save_pretrained(self, path):
        self.saved_to = path
        with open(f"{path}/generation_config.json", "w") as fh:
            json.dump({"eos_token_id": self.eos_token_id}, fh)


class _Cfg:
    def __init__(self, router=False, text=None):
        self.output_router_logits = router
        self.text_config = text


class _Model:
    def __init__(self, eos=0, router=False):
        self.generation_config = _GenCfg(eos)
        self.config = _Cfg(router, _Cfg(router) if router else None)
        self.saved_to = None

    def save_pretrained(self, path):
        self.saved_to = path


class _ChatMLTok:
    """A tokenizer whose template is ChatML and whose eos is NOT <|im_end|>."""

    VOCAB = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}

    def __init__(self, chat_template="{{ chatml }}"):
        self.chat_template = chat_template
        self.eos_token = "<|endoftext|>"
        self.pad_token = None
        self.unk_token = None
        self.unk_token_id = None
        self.all_special_tokens = list(self.VOCAB)
        self.calls = []
        self.saved_to = None

    def apply_chat_template(self, convo, tokenize=False, add_generation_prompt=False, **kw):
        self.calls.append(kw)
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in convo)
        if tokenize:
            return {"input_ids": [1, 2], "assistant_masks": [0, 0]}
        return text

    def convert_tokens_to_ids(self, token):
        return self.VOCAB.get(token)

    def save_pretrained(self, path):
        self.saved_to = path
        with open(f"{path}/tokenizer_config.json", "w") as fh:
            json.dump({"eos_token": self.eos_token}, fh)


class _Processor:
    def __init__(self, tok):
        self.tokenizer = tok
        self.chat_template = "{{ processor own }}"
        self.saved_to = None

    def save_pretrained(self, path):
        self.saved_to = path


class _KnowsEveryModelType:
    def __contains__(self, _):
        return True


def _trainer(config, model_cfg, monkeypatch, tok=None, fast_model=True):
    # The model-type preflight reads the INSTALLED transformers' CONFIG_MAPPING;
    # transformers 5.17 (the Mac MLX venv) has no qwen4_moe, so these tests
    # failed or passed by host. Pin the probe; its own test sets a real gap.
    fake_tf = types.ModuleType("transformers")
    fake_tf.CONFIG_MAPPING = _KnowsEveryModelType()
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    tok = tok if tok is not None else _ChatMLTok()
    flm = _Recorder("FastLanguageModel", tok)
    fm = _Recorder("FastModel", tok) if fast_model else None
    monkeypatch.setattr(trainer_mod, "FastLanguageModel", flm, raising=False)
    monkeypatch.setattr(trainer_mod, "FastModel", fm, raising=False)
    monkeypatch.setattr(trainer_mod, "torch", types.SimpleNamespace(bfloat16="bf16"),
                        raising=False)
    monkeypatch.setattr(trainer_mod, "get_chat_template",
                        lambda t, chat_template: t, raising=False)
    tm = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    tm.config = {"model_name": "org/model", "max_seq_length": 512, **config}
    tm._model_cfg_cache = model_cfg
    tm.processor = None
    return tm, flm, fm


def _calls(rec, name):
    return [kw for n, kw in rec.calls if n == name]


# --------------------------------------------------------------------------
# 1. loader choice, processor unwrap, selectors
# --------------------------------------------------------------------------
@pytest.mark.parametrize("cfg,config,want", [
    (QWEN4_CFG, {}, "model"),
    ({"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4"}, {}, "model"),
    ({"architectures": ["Qwen3_5ForConditionalGeneration"]}, {}, "model"),
    (LLAMA_CFG, {}, "language"),
    (None, {}, "language"),
    (LLAMA_CFG, {"finetune_mlp_modules": False}, "model"),
    (QWEN4_CFG, {"loader": "language"}, "language"),
    (LLAMA_CFG, {"loader": "model"}, "model"),
])
def test_choose_loader(cfg, config, want):
    assert mc.choose_loader(config, cfg) == want


def test_model_kwargs_reach_the_loader_on_the_training_path(monkeypatch):
    """P2-1: `model_kwargs:` options reach from_pretrained in prepare_model,
    not only in load_model (export / infer)."""
    tm, flm, fm = _trainer({"load_in_4bit": False, "model_kwargs": {"brand_new_option": 7}},
                           QWEN4_CFG, monkeypatch)
    tm.prepare_model()
    assert _calls(fm, "from_pretrained")[0]["brand_new_option"] == 7


def test_selectors_inside_peft_kwargs_are_refused(monkeypatch):
    """They also pick the loader and default targets, which are settled before
    peft_kwargs is read: nested, they were silently ignored."""
    tm, flm, fm = _trainer({"load_in_4bit": False,
                            "peft_kwargs": {"finetune_mlp_modules": False}},
                           LLAMA_CFG, monkeypatch)
    with pytest.raises(ValueError, match="finetune_mlp_modules at the top level"):
        tm.prepare_model()


def test_choose_loader_rejects_unknown_value():
    with pytest.raises(ValueError, match="loader"):
        mc.choose_loader({"loader": "vision-ish"}, None)


def test_qwen4_loads_with_fastmodel_and_language_only_lora(monkeypatch):
    inner = _ChatMLTok()
    tm, flm, fm = _trainer({"load_in_4bit": False}, QWEN4_CFG, monkeypatch, tok=_Processor(inner))
    tm.prepare_model()

    assert len(_calls(fm, "from_pretrained")) == 1 and not _calls(flm, "from_pretrained")
    # processor unwrapped: padding, templating and masking use the tokenizer
    assert tm.hf_tokenizer is inner and tm.chat_tokenizer is inner
    assert inner.pad_token == inner.eos_token
    assert tm.processor is not None and tm.processor.tokenizer is inner
    peft = _calls(fm, "get_peft_model")[0]
    # No per-family recipe: a text run adapts the language side (attention +
    # MLP, like the seven-name causal default); MoE expert choice is the
    # user's finetune_mlp_modules.
    assert peft["finetune_mlp_modules"] is True and peft["finetune_attention_modules"] is True
    assert peft["finetune_vision_layers"] is False and peft["finetune_language_layers"] is True
    assert "target_modules" not in peft


def test_finetune_selectors_are_forwarded_not_dropped(monkeypatch):
    tm, flm, fm = _trainer({"finetune_vision_layers": False, "finetune_language_layers": True,
                            "finetune_attention_modules": True, "finetune_mlp_modules": True},
                           QWEN4_CFG, monkeypatch)
    tm.prepare_model()
    peft = _calls(fm, "get_peft_model")[0]
    assert peft["finetune_mlp_modules"] is True
    assert "target_modules" not in peft
    for key in mc.FINETUNE_SELECTORS:
        assert key in trainer_mod.TrainModel.KNOWN_KEYS


def test_llama_keeps_fastlanguagemodel_and_seven_modules(monkeypatch):
    tm, flm, fm = _trainer({}, LLAMA_CFG, monkeypatch)
    tm.prepare_model()
    assert _calls(flm, "from_pretrained") and not _calls(fm, "from_pretrained")
    peft = _calls(flm, "get_peft_model")[0]
    assert peft["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"]
    assert not any(k in peft for k in mc.FINETUNE_SELECTORS)


def test_lora_is_added_by_the_class_that_loaded_the_model(monkeypatch):
    """A FastModel-loaded model gets FastModel.get_peft_model, with the vision
    tower left out of a text run."""
    tm, flm, fm = _trainer({}, {"architectures": ["Qwen3_5ForConditionalGeneration"]},
                           monkeypatch)
    tm.prepare_model()
    assert _calls(fm, "from_pretrained")
    assert _calls(fm, "get_peft_model") and not _calls(flm, "get_peft_model")
    assert _calls(fm, "get_peft_model")[0]["finetune_vision_layers"] is False


def test_explicit_target_modules_win_on_fastmodel(monkeypatch):
    tm, flm, fm = _trainer({"lora_target_modules": ["q_proj"]},
                           {"architectures": ["Qwen3_5ForConditionalGeneration"]}, monkeypatch)
    tm.prepare_model()
    peft = _calls(fm, "get_peft_model")[0]
    assert peft["target_modules"] == ["q_proj"] and "finetune_vision_layers" not in peft


def test_causal_moe_keeps_the_language_loader(monkeypatch):
    """Qwen3-30B-A3B / gpt-oss / Mixtral loaded with FastLanguageModel on
    0.2.10; being MoE alone does not change that."""
    tm, flm, fm = _trainer({}, {"architectures": ["Qwen3MoeForCausalLM"], "num_experts": 128},
                           monkeypatch)
    tm.prepare_model()
    assert _calls(flm, "from_pretrained") and not _calls(fm, "from_pretrained")
    peft = _calls(flm, "get_peft_model")[0]
    assert "down_proj" in peft["target_modules"]


# --------------------------------------------------------------------------
# 2. thinking off reaches every apply_chat_template; own template
# --------------------------------------------------------------------------
def test_chat_template_kwargs_shortcuts():
    assert mc.chat_template_kwargs({}) == {}
    assert mc.chat_template_kwargs({"enable_thinking": "false"}) == {"enable_thinking": False}
    assert mc.chat_template_kwargs({"chat_template_kwargs": {"a": 1},
                                    "reasoning_effort": "off"}) == {"a": 1, "reasoning_effort": "off"}
    with pytest.raises(ValueError):
        mc.chat_template_kwargs({"chat_template_kwargs": ["enable_thinking"]})


def test_enable_thinking_false_reaches_formatting_probe_and_eos_probe(monkeypatch):
    tok = _ChatMLTok(chat_template="{% generation %}")
    rows = {"conversations": [[{"role": "user", "content": "q"},
                               {"role": "assistant", "content": "a"}]]}
    trainer_mod.formatting_prompts_func(rows, tok, template_kwargs={"enable_thinking": False})

    tm, _, _ = _trainer({"enable_thinking": False}, LLAMA_CFG, monkeypatch, tok=tok)
    tm.hf_tokenizer = tok
    tm.model = _Model()
    tm._supports_assistant_mask(["messages"])
    tm.finalize_for_generation()
    assert len(tok.calls) == 3
    assert all(c.get("enable_thinking") is False for c in tok.calls)


def test_process_dataset_passes_template_kwargs(monkeypatch):
    seen = {}

    def fake_format(examples, tokenizer, template_kwargs=None):
        seen["kw"] = template_kwargs
        return {"text": ["x"]}

    class _DS:
        column_names = ["text"]

        def map(self, func, batched, remove_columns):
            func({"text": ["x"]})
            return self

        def filter(self, pred):
            return self

        def __len__(self):
            return 1

    monkeypatch.setattr(trainer_mod, "formatting_prompts_func", fake_format)
    monkeypatch.setattr(trainer_mod, "load_dataset", lambda *a, **k: _DS(), raising=False)
    tm, _, _ = _trainer({"method": "sft", "chat_template_kwargs": {"enable_thinking": False}},
                        LLAMA_CFG, monkeypatch)
    tm.chat_tokenizer = _ChatMLTok()
    tm.process_dataset({"name": "hub/ds"})
    assert seen["kw"] == {"enable_thinking": False}


def test_own_template_keeps_remote_code_tokenizer(monkeypatch):
    """Qwen4's reference tokenizer has no Jinja template but renders chats."""
    class PreTrainedTokenizerBase:  # stand-in: the unit suite runs without transformers
        def apply_chat_template(self, *a, **k):
            raise NotImplementedError

    class _RemoteTok(PreTrainedTokenizerBase):
        def __init__(self):  # no super().__init__: a stand-in only
            self.__dict__.update(pad_token="<pad>", eos_token="<|im_end|>")

        def apply_chat_template(self, convo, **kw):
            return "rendered"

    def use_fake_transformers():
        fake_tf = types.ModuleType("transformers")
        fake_tf.PreTrainedTokenizerBase = PreTrainedTokenizerBase
        fake_tf.CONFIG_MAPPING = _KnowsEveryModelType()
        monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    use_fake_transformers()
    assert mc.has_usable_template(_RemoteTok())

    called = []
    tm, _, fm = _trainer({"chat_template": "own"}, QWEN4_CFG, monkeypatch, tok=_RemoteTok())
    use_fake_transformers()     # _trainer pinned its own model-type probe
    monkeypatch.setattr(trainer_mod, "get_chat_template",
                        lambda *a, **k: called.append(1), raising=False)
    tm.prepare_model()          # must not raise "has no chat template"
    assert not called           # `own` never swaps in another template
    assert tm._template_switched is False


def test_no_template_at_all_still_fails_fast(monkeypatch):
    tok = _ChatMLTok(chat_template=None)
    tm, _, _ = _trainer({}, LLAMA_CFG, monkeypatch, tok=tok)
    with pytest.raises(ValueError, match="no chat template"):
        tm.prepare_model()


def test_continuing_an_adapter_uses_the_adapters_own_lora_settings(monkeypatch):
    """model_name = an earlier run's adapter: unsloth raises unless get_peft_model gets
    the adapter's own settings, so those win over the config's lora_* keys."""
    tm, flm, _ = _trainer({"lora_r": 8, "lora_alpha": 8, "lora_target_modules": ["q_proj"],
                           "use_rslora": False,
                           "peft_kwargs": {"layers_to_transform": [0], "layers_pattern": "blocks",
                                           "init_lora_weights": False}},
                          LLAMA_CFG, monkeypatch)
    adapter = types.SimpleNamespace(
        r=128, lora_alpha=64, lora_dropout=0.0, bias="none", use_rslora=True, use_dora=False,
        target_modules={"v_proj", "q_proj"},
        modules_to_save=["embed_tokens", "model.embed_tokens", "model.final_norm"],
        modules_to_tie={"lm_head"}, layers_to_transform=[2], layers_pattern=None,
        init_lora_weights=True)
    flm.from_pretrained = lambda **kw: (
        types.SimpleNamespace(peft_config={"default": adapter}, generation_config=_GenCfg(0),
                              config=_Cfg()), flm.tokenizer)
    monkeypatch.setattr(trainer_mod, "FastModel", None, raising=False)
    tm.prepare_model()
    peft = _calls(flm, "get_peft_model")[0]
    assert (peft["r"], peft["lora_alpha"], peft["use_rslora"]) == (128, 64, True)
    assert peft["target_modules"] == ["q_proj", "v_proj"]
    assert peft["modules_to_save"] == ["embed_tokens", "model.final_norm", "lm_head"]
    assert peft["layers_to_transform"] == [2]
    assert "layers_pattern" not in peft
    assert peft["init_lora_weights"] is True
    assert peft["ensure_weight_tying"] is True


def test_fresh_model_keeps_the_config_lora_settings(monkeypatch):
    tm, flm, _ = _trainer({"lora_r": 8}, LLAMA_CFG, monkeypatch)
    monkeypatch.setattr(trainer_mod, "FastModel", None, raising=False)
    tm.prepare_model()
    assert _calls(flm, "get_peft_model")[0]["r"] == 8


def test_cpt_on_a_base_model_without_template_does_not_fail(monkeypatch):
    """Continued pretraining reads raw text, so a BASE model (no chat template) is fine."""
    tok = _ChatMLTok(chat_template=None)
    tm, _, _ = _trainer({"method": "cpt"}, LLAMA_CFG, monkeypatch, tok=tok)
    tm.prepare_model()          # must not raise "no chat template"


def test_own_template_markers_for_new_families():
    chatml = trainer_mod.RESPONSE_MARKERS["chatml"]
    assert trainer_mod.resolve_response_markers(None, "Qwen/Qwen4-35B-A3B") == chatml
    assert trainer_mod.resolve_response_markers(None, "unsloth/Qwen3.5-4B") == chatml
    assert trainer_mod.resolve_response_markers(None, "google/gemma-4-E4B-it") == \
        ("<|turn>user\n", "<|turn>model\n")


# --------------------------------------------------------------------------
# 3. the saved model stops at the template's end of turn (H8)
# --------------------------------------------------------------------------
def test_switched_template_saves_eos_and_generation_config(monkeypatch, tmp_path):
    tok = _ChatMLTok()
    tm, _, _ = _trainer({"chat_template": "qwen3-instruct"}, LLAMA_CFG, monkeypatch, tok=tok)
    tm.hf_tokenizer = tok
    tm.model = _Model(eos=0)
    tm.save_final(str(tmp_path))

    assert json.loads((tmp_path / "tokenizer_config.json").read_text())["eos_token"] == "<|im_end|>"
    gen = json.loads((tmp_path / "generation_config.json").read_text())
    assert gen["eos_token_id"] == [2, 0]     # end of turn first, old eos kept


def test_generation_config_saved_even_when_already_aligned(monkeypatch, tmp_path):
    """HF's Trainer aligns the in-memory eos during training, but a PEFT save
    drops it: a reload then takes the base config's eos and never stops (H8)."""
    tok = _ChatMLTok()
    tok.eos_token = "<|im_end|>"
    tm, _, _ = _trainer({}, LLAMA_CFG, monkeypatch, tok=tok)
    tm.hf_tokenizer = tok
    tm.model = _Model(eos=2)
    tm.save_final(str(tmp_path))
    assert tm._eos_note is None          # nothing needed changing in memory
    gen = json.loads((tmp_path / "generation_config.json").read_text())
    assert gen["eos_token_id"] == 2      # but it is written for the reload


def test_no_end_of_turn_writes_no_generation_config(monkeypatch, tmp_path):
    tok = _ChatMLTok()
    tok.apply_chat_template = lambda convo, **kw: "plain text, no special tokens"
    tm, _, _ = _trainer({}, LLAMA_CFG, monkeypatch, tok=tok)
    tm.hf_tokenizer = tok
    tm.model = _Model(eos=0)
    tm.save_final(str(tmp_path))
    assert not (tmp_path / "generation_config.json").exists()


def test_processor_saved_with_switched_template(monkeypatch, tmp_path):
    inner = _ChatMLTok()
    proc = _Processor(_ChatMLTok())
    tm, _, _ = _trainer({}, LLAMA_CFG, monkeypatch, tok=inner)
    tm.hf_tokenizer, tm.processor, tm._template_switched = inner, proc, True
    tm.model = _Model()
    tm.save_final(str(tmp_path))
    assert proc.saved_to == str(tmp_path) and proc.tokenizer is inner
    assert proc.chat_template == inner.chat_template


# --------------------------------------------------------------------------
# 4. MoE router logits off for inference / export
# --------------------------------------------------------------------------
def test_router_logits_switched_off_before_save(monkeypatch, tmp_path):
    tm, _, _ = _trainer({}, QWEN4_CFG, monkeypatch)
    tm.hf_tokenizer = _ChatMLTok()
    tm.model = _Model(router=True)
    tm.save_final(str(tmp_path))
    assert tm.model.config.output_router_logits is False
    assert tm.model.config.text_config.output_router_logits is False


def test_export_reload_uses_fastmodel_and_router_off(monkeypatch):
    tm, flm, fm = _trainer({"final_model_dir": "out"}, QWEN4_CFG, monkeypatch)
    fm.from_pretrained = lambda **kw: (_Model(router=True), _ChatMLTok())
    fake_unsloth = types.ModuleType("unsloth")
    fake_unsloth.FastLanguageModel = flm
    monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
    model, _ = tm.load_model()
    assert model.config.output_router_logits is False
    assert not _calls(flm, "from_pretrained")


# --------------------------------------------------------------------------
# 5. preflight: model type and build tools
# --------------------------------------------------------------------------
def test_unknown_model_type_names_the_upgrade():
    msg = mc.unsupported_model_type(QWEN4_CFG, registered={"llama", "qwen3_5"})
    assert "qwen4_moe" in msg and "pip install -U transformers --no-deps" in msg
    other = mc.unsupported_model_type({"model_type": "brand_new_arch"}, registered=set())
    assert "brand_new_arch" in other and "--no-deps" in other
    assert mc.unsupported_model_type(QWEN4_CFG, registered={"qwen4_moe"}) is None
    assert mc.unsupported_model_type({**QWEN4_CFG, "auto_map": {"x": "y"}}, set()) is None


def test_prepare_model_stops_before_download_on_old_transformers(monkeypatch):
    tm, flm, fm = _trainer({}, QWEN4_CFG, monkeypatch)
    fake_tf = types.ModuleType("transformers")
    fake_tf.CONFIG_MAPPING = {"llama": object()}
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    with pytest.raises(ValueError, match="qwen4_moe"):
        tm.prepare_model()
    assert not fm.calls and not flm.calls


def test_build_tool_problems(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    probs = preflight.build_tool_problems(include_dir=str(empty), env={}, which=lambda n: None)
    assert len(probs) == 2 and "Python.h" in probs[0] and "uv python install" in probs[0]

    hdr = tmp_path / "hdr"
    hdr.mkdir()
    (hdr / "Python.h").write_text("")
    assert preflight.build_tool_problems(include_dir=str(empty), env={"CPATH": str(hdr)},
                                         which=lambda n: "/usr/bin/" + n) == []


# --------------------------------------------------------------------------
# 6. unsloth imported first; DEBUG off by default, tokens redacted
# --------------------------------------------------------------------------
class _OrderFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    ROOTS = {"unsloth", "torch", "transformers", "trl", "datasets", "psutil"}

    def __init__(self):
        self.order = []

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.ROOTS:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        class _Any(types.ModuleType):
            def __getattr__(self, attr):
                if attr.startswith("__"):
                    raise AttributeError(attr)
                return object()
        return _Any(spec.name)

    def exec_module(self, module):
        self.order.append(module.__name__)


def test_unsloth_is_imported_before_transformers(monkeypatch):
    for name in list(sys.modules):
        if name.split(".")[0] in _OrderFinder.ROOTS:
            monkeypatch.delitem(sys.modules, name)
    finder = _OrderFinder()
    monkeypatch.setattr(sys, "meta_path", [finder] + sys.meta_path)
    monkeypatch.setattr(preflight, "check", lambda *a, **k: [])
    saved = {k: trainer_mod.__dict__.get(k) for k in ("torch", "FastModel", "FastLanguageModel")}
    try:
        trainer_mod._lazy_import_training_deps()
    finally:
        # The finder's stub modules must not outlive the test: where the real
        # package is not installed (CI), nothing restores the entry and later
        # tests import an object() as transformers.ProcessorMixin.
        for name in [n for n in sys.modules if n.split(".")[0] in _OrderFinder.ROOTS]:
            if sys.modules[name].__spec__ is not None and \
                    sys.modules[name].__spec__.loader is finder:
                del sys.modules[name]
        for k, v in saved.items():
            if v is None:
                trainer_mod.__dict__.pop(k, None)
            else:
                trainer_mod.__dict__[k] = v
    roots = [n.split(".")[0] for n in finder.order]
    assert roots[0] == "unsloth"
    assert roots.index("unsloth") < roots.index("transformers")


def test_debug_quiet_by_default_and_token_redacted(monkeypatch, tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("model_name: m\nhf_token: hf_SECRET123\nmax_seq_length: 8\n")
    monkeypatch.setattr(trainer_mod.TrainModel, "validate_config", lambda self: None)
    monkeypatch.delenv("PRAISON_DEBUG", raising=False)
    tm = trainer_mod.TrainModel.__new__(trainer_mod.TrainModel)
    tm.load_config(str(cfg))
    assert "DEBUG" not in capsys.readouterr().out

    monkeypatch.setenv("PRAISON_DEBUG", "1")
    tm.load_config(str(cfg))
    out = capsys.readouterr().out
    assert "DEBUG: Loaded config" in out and "hf_SECRET123" not in out and "***" in out


def test_text_dataset_never_takes_trl_assistant_only_loss(monkeypatch):
    """TRL refuses assistant_only_loss on a non-conversational dataset, and the
    SFT path flattens rows to `text` -- so a template whose probe yields a mask
    (Qwen4) must still fall back to turn-marker masking."""
    class _MaskTok(_ChatMLTok):
        def apply_chat_template(self, convo, tokenize=False, add_generation_prompt=False, **kw):
            if tokenize:
                return {"input_ids": [1, 2], "assistant_masks": [0, 1]}
            return super().apply_chat_template(convo, tokenize, add_generation_prompt, **kw)

    tm, _, _ = _trainer({}, QWEN4_CFG, monkeypatch, tok=_MaskTok(chat_template="{% generation %}"))
    tm.hf_tokenizer = tm.chat_tokenizer = _MaskTok(chat_template="{% generation %}")
    assert tm._supports_assistant_mask(["messages"]) is True
    assert tm._supports_assistant_mask() is False
    assert tm._supports_assistant_mask(["text"]) is False


def test_cc_counts_as_a_compiler(tmp_path):
    from praisonai_train.preflight import build_tool_problems
    found = {"/opt/x/bin/my-cc"}
    which = lambda name: name if name in found else None
    inc = tmp_path / "inc"
    inc.mkdir()
    (inc / "Python.h").write_text("")
    probs = build_tool_problems(include_dir=str(inc), env={"CC": "/opt/x/bin/my-cc -O2"}, which=which)
    assert not any("compiler" in p for p in probs)
    assert any("compiler" in p for p in build_tool_problems(include_dir=str(inc), env={}, which=which))


def test_redaction_masks_credentials_not_special_tokens():
    out = mc.redact_config({"hf_token": "hf_x", "wandb_api_key": "k", "eos_token": "<|im_end|>",
                            "pad_token": "<pad>", "max_new_tokens": 5, "nested": {"token": "t"}})
    assert out["hf_token"] == "***" and out["wandb_api_key"] == "***"
    assert out["nested"]["token"] == "***"
    assert out["eos_token"] == "<|im_end|>" and out["pad_token"] == "<pad>"
    assert out["max_new_tokens"] == 5


# ---- Qwen4 reasoning_effort: exactly what encoding_qwen4.py accepts (unsloth 2026.12.5) ----
QWEN4 = {"model_name": "unsloth/Qwen4-35B-A3B"}


@pytest.mark.parametrize("effort", ["xhigh", "high", "low", "off"])
def test_qwen4_accepts_its_reasoning_efforts(effort):
    assert mc.chat_template_kwargs({**QWEN4, "reasoning_effort": effort}) == {"reasoning_effort": effort}


@pytest.mark.parametrize("effort", ["medium", "max", "minimal", "none", "HIGH", 3])
def test_qwen4_rejects_other_reasoning_efforts_naming_allowed_values(effort):
    with pytest.raises(ValueError, match=r"xhigh, high, low, off"):
        mc.chat_template_kwargs({**QWEN4, "reasoning_effort": effort})
    with pytest.raises(ValueError, match=r"xhigh, high, low, off"):
        mc.chat_template_kwargs({**QWEN4, "chat_template_kwargs": {"reasoning_effort": effort}})


def test_qwen4_rejects_thinking_settings_the_template_calls_a_conflict():
    with pytest.raises(ValueError, match="enable_thinking"):
        mc.chat_template_kwargs({**QWEN4, "enable_thinking": False, "reasoning_effort": "high"})
    with pytest.raises(ValueError, match="enable_thinking"):
        mc.chat_template_kwargs({**QWEN4, "enable_thinking": True, "reasoning_effort": "off"})
    assert mc.chat_template_kwargs({**QWEN4, "enable_thinking": False, "reasoning_effort": "off"})


def test_qwen4_unset_and_other_families_are_untouched():
    assert mc.chat_template_kwargs(QWEN4) == {}
    assert mc.chat_template_kwargs({"model_name": "openai/gpt-oss-20b",
                                    "reasoning_effort": "medium"}) == {"reasoning_effort": "medium"}
    assert mc.chat_template_kwargs({"model_name": "Qwen40-x", "reasoning_effort": "medium"})
