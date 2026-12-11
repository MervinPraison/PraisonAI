"""train_vision.py for real VLM tasks, on CPU with fakes (no torch, no unsloth).

Answer-only loss arguments reach the collator, the generation eval holds rows
out of training and writes eval.json, and loading follows the LLM trainer's
precision rules (16-bit for Qwen3.5 / Qwen4 vision when 4-bit is off).
"""
import importlib.util
import json
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, "..", "..", "..", "praisonai_train"))


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praison"))
    monkeypatch.delenv("PRAISON_WANDB", raising=False)
    # unsloth_zoo is absent in CI; make that certain so image loading takes
    # the plain path on every machine.
    monkeypatch.setitem(sys.modules, "unsloth_zoo", None)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.vision_utils", None)


@pytest.fixture
def mod():
    spec = importlib.util.spec_from_file_location(
        "train_vision_vlm_under_test", os.path.join(PKG, "train_vision.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- fakes ----------------------------------------------------------------------

class Ids:
    """Just enough of a 2-D tensor: .shape and [rows, cols] slicing."""

    def __init__(self, rows):
        self.rows = rows

    @property
    def shape(self):
        return (len(self.rows), len(self.rows[0]) if self.rows else 0)

    def __getitem__(self, key):
        r, c = key
        return Ids([row[c] for row in self.rows[r]])


class InnerTok:
    all_special_tokens = ["<|im_start|>", "<|im_end|>"]
    added_tokens_decoder = {}
    bos_token = None
    pad_token = "<|im_end|>"
    eos_token = "<|im_end|>"


class Processor:
    """A ChatML vision processor. Like real ones, it wants content as a list
    of parts and refuses a plain string."""
    image_processor = object()

    def __init__(self):
        self.tokenizer = InnerTok()
        self.pad_token = "<|im_end|>"
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        out = ""
        for m in messages:
            if isinstance(m["content"], str):
                raise TypeError("string indices must be integers")
            body = "".join("<image>" if p["type"] == "image" else p["text"] for p in m["content"])
            out += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
        return out

    def __call__(self, text, images=None, return_tensors=None, add_special_tokens=True):
        self.calls.append({"text": text, "images": images})
        return {"input_ids": Ids([list(text[0])])}

    def batch_decode(self, ids, skip_special_tokens=False):
        return ["".join(r) for r in ids.rows]

    def save_pretrained(self, path):
        pass


class Model:
    """Answers by looking up the question in the prompt; `wrong` before training."""

    def __init__(self, log, answers):
        self.log, self.answers, self.trained = log, answers, False
        self.device = "cpu"

    def generate(self, input_ids, **kw):
        self.log.append(("generate", kw.get("do_sample"), kw.get("max_new_tokens")))
        prompt = "".join(input_ids.rows[0])
        answer = next((a for q, a in self.answers.items() if q in prompt), "?")
        return Ids([input_ids.rows[0] + [answer if self.trained else "wrong"]])

    def save_pretrained(self, path):
        self.log.append(("save_pretrained", path))


def install(mod, rows, collator_accepts_masking=True, answers=None):
    log, captured = [], {}
    model = Model(log, answers or {})
    processor = Processor()

    class FastVisionModel:
        @staticmethod
        def from_pretrained(**kwargs):
            captured["from_pretrained"] = kwargs
            return model, processor

        @staticmethod
        def get_peft_model(m, **kwargs):
            log.append("get_peft_model")
            return m

        @staticmethod
        def for_training(m, use_gradient_checkpointing=None):
            log.append("for_training")

        @staticmethod
        def for_inference(m):
            log.append("for_inference")

    if collator_accepts_masking:
        class Collator:
            def __init__(self, model, processor, train_on_responses_only=False,
                         instruction_part=None, response_part=None):
                captured["collator"] = dict(train_on_responses_only=train_on_responses_only,
                                            instruction_part=instruction_part,
                                            response_part=response_part)
    else:
        class Collator:
            def __init__(self, model, processor):
                captured["collator"] = {}

    class SFTConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class SFTTrainer:
        def __init__(self, **kwargs):
            captured["trainer"] = kwargs

        def train(self, resume_from_checkpoint=None):
            log.append("train")
            model.trained = True

    mod.torch = types.SimpleNamespace(bfloat16="bf16", float16="fp16")
    mod.FastVisionModel = FastVisionModel
    mod.UnslothVisionDataCollator = Collator
    mod.SFTConfig = SFTConfig
    mod.SFTTrainer = SFTTrainer
    mod.is_bf16_supported = lambda: True
    mod.load_dataset = lambda name, split="train", **kw: rows.get(name, rows.get("*"))
    return log, captured, processor


def make(mod, config):
    inst = mod.TrainVisionModel.__new__(mod.TrainVisionModel)
    inst.config = {"model_name": "org/any-vlm", "dataset": [{"name": "d"}], **config}
    inst.model = inst.hf_tokenizer = None
    inst.device = "cpu"
    return inst


def qa_rows(n):
    img = object()
    return [{"image": img, "question": f"Q{i}?", "answer": f"A{i}"} for i in range(n)]


# --- answer-only loss -------------------------------------------------------------

class TestAnswerOnlyLoss:

    def test_markers_read_off_the_processor_template_reach_the_collator(self, mod):
        _, captured, _ = install(mod, {"*": qa_rows(4)})
        inst = make(mod, {})
        inst.prepare_model()
        inst.train_model()
        assert captured["collator"] == {"train_on_responses_only": True,
                                        "instruction_part": "<|im_start|>user\n",
                                        "response_part": "<|im_start|>assistant\n"}

    def test_configured_markers_win(self, mod):
        _, captured, _ = install(mod, {"*": qa_rows(2)})
        inst = make(mod, {"response_markers": ["<U>", "<A>"]})
        inst.prepare_model()
        inst.train_model()
        assert captured["collator"]["instruction_part"] == "<U>"
        assert captured["collator"]["response_part"] == "<A>"

    def test_false_keeps_the_whole_sequence(self, mod):
        _, captured, _ = install(mod, {"*": qa_rows(2)})
        inst = make(mod, {"train_on_responses_only": False})
        inst.prepare_model()
        inst.train_model()
        assert captured["collator"]["train_on_responses_only"] is False

    def test_old_collator_auto_warns_and_true_refuses(self, mod):
        _, captured, _ = install(mod, {"*": qa_rows(2)}, collator_accepts_masking=False)
        inst = make(mod, {})
        inst.prepare_model()
        inst.train_model()
        assert captured["collator"] == {}
        inst = make(mod, {"train_on_responses_only": True})
        inst.prepare_model()
        with pytest.raises(ValueError, match="upgrade unsloth"):
            inst.train_model()

    def test_unreadable_template_with_true_is_an_error(self, mod):
        install(mod, {"*": qa_rows(2)})
        inst = make(mod, {"train_on_responses_only": "true"})
        inst.prepare_model()
        inst.hf_tokenizer.apply_chat_template = lambda *a, **k: "no markers here"
        with pytest.raises(ValueError, match="response_markers"):
            inst.train_model()


# --- data through the trainer -----------------------------------------------------

class TestTrainingData:

    def test_chat_rows_with_several_images_reach_the_trainer_inline(self, mod):
        rows = [{"messages": [{"role": "user", "content": [
                    {"type": "image"}, {"type": "image"}, {"type": "text", "text": "Same?"}]},
                 {"role": "assistant", "content": "No"}], "images": ["a", "b"]}] * 3
        _, captured, _ = install(mod, {"*": rows})
        inst = make(mod, {"system_prompt": "Answer yes or no."})
        inst.prepare_model()
        inst.train_model()
        first = captured["trainer"]["train_dataset"][0]["messages"]
        assert first[0]["role"] == "system"
        assert [p.get("image") for p in first[1]["content"]] == ["a", "b", None]

    def test_local_json_files_are_loaded_with_data_files(self, mod):
        seen = {}
        install(mod, {"*": qa_rows(2)})
        mod.load_dataset = lambda name, **kw: seen.update(name=name, **kw) or qa_rows(2)
        inst = make(mod, {"dataset": [{"name": "json", "data_files": "train.jsonl"}]})
        inst.load_datasets()
        assert seen == {"name": "json", "split": "train", "data_files": "train.jsonl"}

    def test_a_data_file_path_loads_as_a_file_with_images_beside_it(self, mod, tmp_path,
                                                                    monkeypatch):
        data = tmp_path / "set" / "train.jsonl"
        data.parent.mkdir()
        data.write_text('{"image": "img/a.png", "caption": "a red square"}')
        seen = {}
        install(mod, {"*": []})
        mod.load_dataset = lambda name, **kw: seen.update(name=name, **kw) or [
            {"image": "img/a.png", "caption": "a red square"}]
        monkeypatch.chdir(tmp_path)  # run from elsewhere: paths still resolve
        inst = make(mod, {"dataset": [{"name": "set/train.jsonl"}]})
        rows = inst.load_datasets()
        assert seen == {"name": "json", "data_files": "set/train.jsonl", "split": "train"}
        image = next(p["image"] for p in rows[0]["messages"][0]["content"]
                     if p["type"] == "image")
        assert os.path.realpath(image) == os.path.realpath(data.parent / "img" / "a.png")


# --- generation eval --------------------------------------------------------------

class TestEval:

    def test_eval_size_holds_rows_out_and_writes_eval_json(self, mod, tmp_path):
        rows = qa_rows(10)
        answers = {f"Q{i}?": f"A{i}" for i in range(10)}
        log, captured, processor = install(mod, {"*": rows}, answers=answers)
        out = tmp_path / "out"
        inst = make(mod, {"eval_size": 0.2, "eval_base": True, "output_dir": str(out),
                          "eval_max_new_tokens": 64})
        inst.prepare_model()
        inst.train_model()
        train_q = {m["messages"][0]["content"][0]["text"]
                   for m in captured["trainer"]["train_dataset"]}
        assert len(train_q) == 8
        report = json.loads((out / "eval.json").read_text())
        held_q = {s["reference"].replace("A", "Q") + "?" for s in report["samples"]}
        assert len(held_q) == 2 and not (held_q & train_q)  # held out of training
        assert report["tuned"]["exact_match"] == 1.0
        assert report["base"]["exact_match"] == 0.0
        assert report["change"]["exact_match"] == 1.0
        assert all(s["base_prediction"] == "wrong" for s in report["samples"])
        # greedy, bounded, and the image went to the processor with the prompt
        assert ("generate", False, 64) in log
        assert processor.calls[0]["images"] and processor.calls[0]["text"][0].endswith(
            "<|im_start|>assistant\n")
        # base scored before training; model back in training mode after each eval
        assert log.index(("generate", False, 64)) < log.index("train")
        assert log[-1] == "for_training"

    def test_eval_dataset_is_separate_and_capped(self, mod, tmp_path):
        install(mod, {"d": qa_rows(4), "held": qa_rows(9)},
                answers={f"Q{i}?": f"A{i}" for i in range(9)})
        out = tmp_path / "o"
        inst = make(mod, {"eval_dataset": {"name": "held"}, "eval_max_samples": 3,
                          "output_dir": str(out)})
        inst.prepare_model()
        inst.train_model()
        report = json.loads((out / "eval.json").read_text())
        assert report["tuned"]["n"] == 3 and "base" not in report

    def test_no_eval_by_default(self, mod, tmp_path):
        log, _, _ = install(mod, {"*": qa_rows(4)})
        inst = make(mod, {"output_dir": str(tmp_path / "o")})
        inst.prepare_model()
        inst.train_model()
        assert not any(isinstance(e, tuple) and e[0] == "generate" for e in log)
        assert not (tmp_path / "o" / "eval.json").exists()


# --- loading ----------------------------------------------------------------------

class TestLoadPrecision:

    def _kw(self, mod, **config):
        _, captured, _ = install(mod, {"*": qa_rows(1)})
        make(mod, config).prepare_model()
        return captured["from_pretrained"]

    def test_16bit_when_asked(self, mod):
        kw = self._kw(mod, model_name="unsloth/Qwen3.5-9B", vision=True, load_in_16bit=True)
        assert kw["load_in_16bit"] is True and kw["load_in_4bit"] is False

    def test_4bit_false_alone_is_not_4bit(self, mod):
        kw = self._kw(mod, load_in_4bit=False)
        assert kw["load_in_4bit"] is False

    def test_model_kwargs_pass_through_and_set_precision(self, mod):
        kw = self._kw(mod, model_kwargs={"load_in_16bit": True, "device_map": "auto"})
        assert kw["load_in_16bit"] is True and kw["load_in_4bit"] is False
        assert kw["device_map"] == "auto"

    def test_model_name_in_model_kwargs_is_refused(self, mod):
        install(mod, {"*": qa_rows(1)})
        with pytest.raises(ValueError, match="top level"):
            make(mod, {"model_kwargs": {"model_name": "x"}}).prepare_model()

    def test_two_precisions_refused(self, mod):
        install(mod, {"*": qa_rows(1)})
        with pytest.raises(ValueError, match="only one"):
            make(mod, {"load_in_4bit": True, "load_in_16bit": True}).prepare_model()

    def test_full_finetuning_skips_lora(self, mod):
        log, captured, _ = install(mod, {"*": qa_rows(1)})
        make(mod, {"full_finetuning": True}).prepare_model()
        assert captured["from_pretrained"]["full_finetuning"] is True
        assert captured["from_pretrained"]["load_in_4bit"] is False
        assert "get_peft_model" not in log


@pytest.mark.parametrize("model", ["unsloth/Qwen3.5-9B", "unsloth/Qwen4-35B-A3B",
                                   "unsloth/gemma-4-12b-it"])
def test_vision_true_routes_native_multimodal_models_to_the_vision_trainer(model):
    from praisonai_train.train.llm import launch
    inv = launch.trainer_invocation({"model_name": model, "vision": True})
    assert inv[0].endswith("train_vision.py")
    assert not launch.trainer_invocation({"model_name": model})[0].endswith("train_vision.py")


# --- real unsloth class shape: a (*args, **kwargs) subclass ------------------------

class _ZooCollator:
    """unsloth_zoo 2026.12: the real options live here."""
    def __init__(self, model, processor, train_on_responses_only=False,
                 instruction_part=None, response_part=None, chat_template_kwargs=None):
        pass


class UnslothVisionDataCollator(_ZooCollator):
    """unsloth.trainer re-export: forwards everything."""
    __module__ = "unsloth.trainer"

    def __init__(self, *args, padding_free=False, **kwargs):
        super().__init__(*args, **kwargs)


def test_accepted_params_follows_kwargs_forwarding_to_the_parent():
    """DGX smoke (Qwen2.5-VL-3B): answer-only loss was reported missing because
    only the subclass's (*args, **kwargs) signature was read."""
    from praisonai_train.train.llm.model_compat import accepted_params
    got = accepted_params(UnslothVisionDataCollator, include_parent_init=True)
    assert {"train_on_responses_only", "instruction_part", "response_part",
            "padding_free", "model", "processor"} <= got
    assert "self" not in got

    class Closed(_ZooCollator):
        def __init__(self, model, processor):  # does not forward: stop here
            super().__init__(model, processor)
    assert accepted_params(Closed, include_parent_init=True) == {"model", "processor"}
    assert accepted_params(lambda a, *, b=1, **kw: None) == {"a", "b"}


def test_real_collator_shape_gets_answer_only_and_template_kwargs(mod):
    install(mod, {"*": qa_rows(2)})
    inst = make(mod, {"enable_thinking": False, "chat_template": "own"})
    inst.prepare_model()
    kw = inst.collator_kwargs(UnslothVisionDataCollator)
    assert kw["train_on_responses_only"] is True
    assert kw["instruction_part"] == "<|im_start|>user\n"
    assert kw["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("masking", [False, "auto"], ids=["disabled", "no_markers"])
def test_collator_gets_template_kwargs_without_answer_masking(mod, monkeypatch, masking):
    inst = make(mod, {"enable_thinking": False, "train_on_responses_only": masking})
    monkeypatch.setattr(inst, "response_markers", lambda: None)

    assert inst.collator_kwargs(UnslothVisionDataCollator) == {
        "chat_template_kwargs": {"enable_thinking": False},
    }


def test_generic_collator_may_consume_instead_of_forwarding_kwargs(mod):
    class ConsumingCollator(_ZooCollator):
        def __init__(self, model, processor, **kwargs):
            super().__init__(model, processor)

    inst = make(mod, {"enable_thinking": False})
    inst.response_markers = lambda: ("user", "assistant")

    assert inst.collator_kwargs(ConsumingCollator) == {}
