"""train_vision.py against the unsloth 2026.12 / TRL 1.x surface, on CPU with fakes.

Each test drives a real method of TrainVisionModel (prepare_model,
train_model, convert_sample, check_gpu, run, vision_inference) with the GPU
libraries replaced by recording fakes, and asserts what reached them.
"""
import builtins
import importlib.util
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, "..", "..", "..", "praisonai_train"))


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praison"))
    monkeypatch.delenv("PRAISON_WANDB", raising=False)


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PKG, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def mod():
    """A fresh train_vision module; heavy deps are NOT imported at load time."""
    return _load("train_vision_fixes_under_test", "train_vision.py")


class FakeCuda:
    def __init__(self, available):
        self._available = available

    def is_available(self):
        return self._available

    def get_device_properties(self, index):
        raise RuntimeError("Found no NVIDIA driver on your system")


def fake_torch(cuda=False):
    torch = types.SimpleNamespace(bfloat16="bf16-dtype", float16="fp16-dtype")
    torch.cuda = FakeCuda(cuda)
    return torch


class Tok:
    pad_token = "<pad>"
    eos_token = "</s>"
    model_max_length = 2048

    def save_pretrained(self, path):
        self.saved = path


class Model:
    def __init__(self, log):
        self.log = log

    def save_pretrained(self, path):
        self.log.append(("save_pretrained", path))

    def save_pretrained_merged(self, path, tok, save_method):
        self.log.append(("save_pretrained_merged", path, save_method))


def install_fakes(mod, rows=None):
    """Replace every name _lazy_import_vision_deps would inject; return a log."""
    log = []
    captured = {}

    class FastVisionModel:
        @staticmethod
        def from_pretrained(**kwargs):
            captured["from_pretrained"] = kwargs
            return Model(log), Tok()

        @staticmethod
        def get_peft_model(model, **kwargs):
            return model

        @staticmethod
        def for_training(model, use_gradient_checkpointing=None):
            log.append("for_training")

        @staticmethod
        def for_inference(model):
            log.append("for_inference")

    class SFTConfig:
        def __init__(self, **kwargs):
            captured["sft_config"] = kwargs
            self.__dict__.update(kwargs)

    class SFTTrainer:
        def __init__(self, **kwargs):
            log.append("SFTTrainer")
            captured["trainer"] = kwargs

        def train(self, resume_from_checkpoint=None):
            captured["resume"] = resume_from_checkpoint

    class Collator:
        def __init__(self, model, processor):
            pass

    class DS(list):
        features = {}

    data = DS(rows if rows is not None else [
        {"image": f"img{i}", "caption": f"cap{i}"} for i in range(10)])
    mod.torch = fake_torch()
    mod.FastVisionModel = FastVisionModel
    mod.SFTConfig = SFTConfig
    mod.SFTTrainer = SFTTrainer
    mod.UnslothVisionDataCollator = Collator
    mod.is_bf16_supported = lambda: True
    mod.load_dataset = lambda name, split="train": data
    return log, captured


def make(mod, config):
    inst = mod.TrainVisionModel.__new__(mod.TrainVisionModel)
    inst.config = config
    inst.model = None
    inst.hf_tokenizer = None
    inst.device = "cpu"
    return inst


def train(mod, config, rows=None):
    log, captured = install_fakes(mod, rows)
    inst = make(mod, {"model_name": "v", "dataset": [{"name": "d"}], **config})
    inst.prepare_model()
    inst.train_model()
    return inst, log, captured


# --- loading ------------------------------------------------------------------

class TestLoad:

    def test_omitted_load_in_4bit_defaults_to_true(self, mod):
        """The old code read self.config["load_in_4bit"] and raised KeyError."""
        _, captured = install_fakes(mod)
        make(mod, {"model_name": "v"}).prepare_model()
        assert captured["from_pretrained"]["load_in_4bit"] is True

    def test_load_in_8bit_alone_turns_4bit_off(self, mod):
        _, captured = install_fakes(mod)
        make(mod, {"model_name": "v", "load_in_8bit": True}).prepare_model()
        kw = captured["from_pretrained"]
        assert kw["load_in_8bit"] is True and kw["load_in_4bit"] is False

    def test_both_precisions_are_refused(self, mod):
        install_fakes(mod)
        inst = make(mod, {"model_name": "v", "load_in_4bit": True, "load_in_8bit": True})
        with pytest.raises(ValueError, match="only one"):
            inst.prepare_model()

    def test_access_and_dtype_keys_reach_from_pretrained(self, mod):
        _, captured = install_fakes(mod)
        make(mod, {"model_name": "v", "dtype": "bfloat16", "hf_token": "hf_x",
                   "trust_remote_code": "true", "revision": "abc"}).prepare_model()
        kw = captured["from_pretrained"]
        assert kw["dtype"] == "bf16-dtype"
        assert kw["token"] == "hf_x"
        assert kw["trust_remote_code"] is True
        assert kw["revision"] == "abc"
        assert kw["use_gradient_checkpointing"] == "unsloth"


class TestImportOrder:

    def test_unsloth_is_imported_before_torch_transformers_trl(self, mod, monkeypatch):
        order = []
        fakes = {
            "unsloth": types.SimpleNamespace(FastVisionModel=object, is_bf16_supported=lambda: True),
            "unsloth.trainer": types.SimpleNamespace(UnslothVisionDataCollator=object),
            "torch": types.SimpleNamespace(),
            "datasets": types.SimpleNamespace(load_dataset=None, concatenate_datasets=None, Dataset=None),
            "trl": types.SimpleNamespace(SFTConfig=object, SFTTrainer=object),
            "transformers": types.SimpleNamespace(TrainingArguments=object),
            "tqdm": types.SimpleNamespace(tqdm=None),
        }
        real_import = builtins.__import__

        def recording_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name in fakes:
                order.append(name)
                return fakes[name]
            return real_import(name, globals, locals, fromlist, level)

        from praisonai_train import preflight
        monkeypatch.setattr(preflight, "check", lambda floors=None: [])
        monkeypatch.setattr(builtins, "__import__", recording_import)
        mod._lazy_import_vision_deps()
        assert order[0] == "unsloth"
        for heavy in ("torch", "trl"):
            assert order.index("unsloth") < order.index(heavy)


    def test_preflight_refuses_before_unsloth_is_imported(self, mod, monkeypatch):
        """Same floors check as the LLM trainer, before any model download."""
        from praisonai_train import preflight
        monkeypatch.setattr(preflight, "check",
                            lambda floors=None: [("trl", "0.1.0", "0.18.2")])
        imported = []
        real_import = builtins.__import__

        def recording_import(name, globals=None, locals=None, fromlist=(), level=0):
            imported.append(name)
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", recording_import)
        with pytest.raises(ImportError, match="trl 0.1.0 is older than the required 0.18.2"):
            mod._lazy_import_vision_deps()
        assert "unsloth" not in imported

    def test_upload_imports_unsloth_before_torch(self, monkeypatch):
        upload = _load("upload_vision_order_under_test", "upload_vision.py")
        order = []
        fakes = {
            "unsloth": types.SimpleNamespace(FastVisionModel=object),
            "torch": types.SimpleNamespace(),
        }
        real_import = builtins.__import__

        def recording_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name in fakes:
                order.append(name)
                return fakes[name]
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", recording_import)
        upload._lazy_import_vision_upload_deps()
        assert order.index("unsloth") < order.index("torch")


# --- training -----------------------------------------------------------------

class TestTrainer:

    def test_for_training_runs_before_the_trainer_is_built(self, mod):
        _, log, _ = train(mod, {})
        assert "for_training" in log
        assert log.index("for_training") < log.index("SFTTrainer")

    def test_trl1_names_processing_class_and_sftconfig(self, mod):
        _, _, captured = train(mod, {"max_seq_length": 1024})
        trainer = captured["trainer"]
        assert "processing_class" in trainer and "tokenizer" not in trainer
        for moved in ("max_seq_length", "dataset_text_field", "dataset_kwargs", "packing"):
            assert moved not in trainer
        cfg = captured["sft_config"]
        assert cfg["max_length"] == 1024
        assert cfg["dataset_kwargs"] == {"skip_prepare_dataset": True}
        assert cfg["remove_unused_columns"] is False

    def test_hf_gradient_checkpointing_flag_is_not_set(self, mod):
        """It overrides unsloth's own checkpointing (use_gradient_checkpointing="unsloth")."""
        _, _, captured = train(mod, {})
        assert "gradient_checkpointing" not in captured["sft_config"]

    def test_final_model_dir_default_is_unchanged(self, mod):
        _, log, _ = train(mod, {})
        assert ("save_pretrained", "lora_vision_model") in log

    def test_final_model_dir_is_honoured(self, mod):
        _, log, _ = train(mod, {"final_model_dir": "my_adapter"})
        assert ("save_pretrained", "my_adapter") in log

    def test_epochs_replace_the_step_default(self, mod):
        _, _, captured = train(mod, {"num_train_epochs": 2})
        cfg = captured["sft_config"]
        assert cfg["num_train_epochs"] == 2 and "max_steps" not in cfg

    def test_max_steps_default_stays_30(self, mod):
        _, _, captured = train(mod, {})
        assert captured["sft_config"]["max_steps"] == 30

    def test_val_split_ratio_gives_an_eval_set(self, mod):
        _, _, captured = train(mod, {"val_split_ratio": 0.2})
        trainer = captured["trainer"]
        assert len(trainer["eval_dataset"]) == 2
        assert len(trainer["train_dataset"]) == 8
        assert captured["sft_config"]["eval_strategy"] == "steps"

    def test_save_strategy_is_forwarded(self, mod):
        _, _, captured = train(mod, {"save_strategy": "steps", "save_steps": 5,
                                     "save_total_limit": 2})
        cfg = captured["sft_config"]
        assert (cfg["save_strategy"], cfg["save_steps"], cfg["save_total_limit"]) == ("steps", 5, 2)

    def test_resume_true_picks_the_newest_checkpoint(self, mod, tmp_path):
        out = tmp_path / "outputs"
        for step in (5, 40, 12):
            (out / f"checkpoint-{step}").mkdir(parents=True)
        (out / "checkpoint-backup").mkdir()
        _, _, captured = train(mod, {"output_dir": str(out), "resume_from_checkpoint": "true"})
        assert captured["resume"] == str(out / "checkpoint-40")

    def test_resume_unset_is_a_fresh_run(self, mod):
        _, _, captured = train(mod, {})
        assert captured["resume"] is None

    def test_merged_save_dir_writes_merged_weights(self, mod):
        log, _ = install_fakes(mod)
        inst = make(mod, {"model_name": "v", "dataset": [{"name": "d"}],
                          "merged_save_dir": "merged_out"})
        inst.check_ram = lambda: None
        inst.print_system_info = lambda: None
        inst.run()
        assert ("save_pretrained_merged", "merged_out", "merged_16bit") in log


class TestCpuGuard:

    def test_check_gpu_does_not_crash_without_cuda(self, mod, capsys):
        install_fakes(mod)
        make(mod, {"model_name": "v"}).check_gpu()
        assert "No CUDA GPU" in capsys.readouterr().out


# --- dataset ------------------------------------------------------------------

class TestDataset:

    def test_old_defaults_unchanged(self, mod):
        out = make(mod, {}).convert_sample({"image": "I", "caption": "C"})
        user, assistant = out["messages"]
        assert user["content"][0]["text"] == mod.DEFAULT_INSTRUCTION
        assert user["content"][1] == {"type": "image", "image": "I"}
        assert assistant["content"][0]["text"] == "C"

    def test_configurable_columns_and_instruction(self, mod):
        inst = make(mod, {"image_column": "photo", "caption_column": "answer",
                          "instruction": "Read the receipt total."})
        user, assistant = inst.convert_sample({"photo": "P", "answer": "42"})["messages"]
        assert user["content"][0]["text"] == "Read the receipt total."
        assert user["content"][1]["image"] == "P"
        assert assistant["content"][0]["text"] == "42"

    def test_a_messages_dataset_gets_its_images_inline(self, mod):
        """Chat rows keep their turns; the `images` column fills the placeholders
        (one form for the collator and the eval generator)."""
        row = {"messages": [{"role": "user", "content": [{"type": "image"}]}], "images": ["x"]}
        assert make(mod, {}).convert_sample(row) == {
            "messages": [{"role": "user", "content": [{"type": "image", "image": "x"}]}]}
        assert row["messages"][0]["content"][0] == {"type": "image"}  # input untouched

    def test_missing_column_names_the_config_keys(self, mod):
        with pytest.raises(KeyError, match="image_column"):
            make(mod, {}).convert_sample({"img": "x", "text": "y"})

    def test_train_model_uses_the_configured_columns(self, mod):
        rows = [{"photo": f"p{i}", "answer": f"a{i}"} for i in range(3)]
        _, _, captured = train(mod, {"image_column": "photo", "caption_column": "answer"}, rows)
        first = captured["trainer"]["train_dataset"][0]["messages"]
        assert first[0]["content"][1]["image"] == "p0"


# --- inference ----------------------------------------------------------------

class TestInference:

    def test_temperature_comes_with_do_sample_and_image_inputs_are_kept(self, mod):
        install_fakes(mod)
        seen = {}

        class Enc(dict):
            def to(self, device):
                return self

        class Proc(Tok):
            def apply_chat_template(self, messages, add_generation_prompt=True):
                return "prompt"

            def __call__(self, image, text, add_special_tokens=False, return_tensors="pt"):
                return Enc(input_ids=[1], attention_mask=[1], pixel_values="PIX")

            def batch_decode(self, outputs):
                return ["out"]

        class GenModel:
            def generate(self, **kwargs):
                seen.update(kwargs)
                return [[1]]

        inst = make(mod, {"model_name": "v"})
        inst.model, inst.hf_tokenizer = GenModel(), Proc()
        inst.vision_inference("describe", "IMG")
        assert seen["do_sample"] is True and seen["temperature"] == 1.5
        assert seen["pixel_values"] == "PIX"


# --- Ollama Modelfile ---------------------------------------------------------

class TestModelfile:

    def test_unsloth_template_mapper_is_used(self, mod, monkeypatch):
        calls = []
        save = types.ModuleType("unsloth.save")

        def create_ollama_modelfile(tok, base, location):
            calls.append((base, location))
            return f"FROM {location}\nTEMPLATE <|turn>"

        save.create_ollama_modelfile = create_ollama_modelfile
        monkeypatch.setitem(sys.modules, "unsloth", types.ModuleType("unsloth"))
        monkeypatch.setitem(sys.modules, "unsloth.save", save)
        inst = make(mod, {"model_name": "unsloth/gemma-4-E4B-it", "hf_model_name": "me/m"})
        inst.hf_tokenizer = Tok()
        text = inst.prepare_modelfile_content()
        assert "<|turn>" in text and "<|start_header_id|>" not in text
        assert calls == [("unsloth/gemma-4-E4B-it", "me/m")]

    def test_tokenizer_own_modelfile_without_unsloth(self, mod, monkeypatch):
        monkeypatch.setitem(sys.modules, "unsloth.save", None)
        tok = Tok()
        tok._ollama_modelfile = 'FROM {__FILE_LOCATION__}\nTEMPLATE """<|im_start|>"""\nPARAMETER stop "{__EOS_TOKEN__}"'
        out = mod.build_vision_modelfile(tok, "unsloth/Qwen2-VL-7B", "me/m")
        assert out.startswith("FROM me/m") and "<|im_start|>" in out and '"</s>"' in out

    def test_llama_template_is_only_the_fallback(self, mod, monkeypatch):
        monkeypatch.setitem(sys.modules, "unsloth.save", None)
        out = mod.build_vision_modelfile(Tok(), "x", "me/m")
        assert "<|start_header_id|>" in out and out.startswith("FROM me/m")

    def test_only_a_real_processor_is_unwrapped(self, mod, monkeypatch):
        monkeypatch.setitem(sys.modules, "unsloth.save", None)

        class ProcessorMixin:
            pass

        fake_tf = types.ModuleType("transformers")
        fake_tf.ProcessorMixin = ProcessorMixin
        monkeypatch.setitem(sys.modules, "transformers", fake_tf)
        inner = Tok()
        inner._ollama_modelfile = "FROM {__FILE_LOCATION__}\nINNER"

        class Proc(ProcessorMixin):
            tokenizer = inner

        class MistralCommon:  # raw backend .tokenizer, not a processor
            tokenizer = inner

        assert "INNER" in mod.build_vision_modelfile(Proc(), "x", "me/m")
        assert "INNER" not in mod.build_vision_modelfile(MistralCommon(), "x", "me/m")

    def test_upload_vision_shares_the_builder(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "unsloth.save", None)
        up = _load("upload_vision_fixes_under_test", "upload_vision.py")
        inst = up.UploadVisionModel.__new__(up.UploadVisionModel)
        tok = Tok()
        tok._ollama_modelfile = "FROM {__FILE_LOCATION__}\nOWN"
        inst.config = {"model_name": "x", "hf_model_name": "me/m"}
        inst.hf_tokenizer = tok
        assert inst.prepare_modelfile_content() == "FROM me/m\nOWN"

    def test_upload_vision_loads_the_trainers_output_folder(self, monkeypatch):
        up = _load("upload_vision_dir_under_test", "upload_vision.py")
        seen = {}

        class FVM:
            @staticmethod
            def from_pretrained(**kwargs):
                seen.update(kwargs)
                return object(), Tok()

        up.FastVisionModel = FVM
        inst = up.UploadVisionModel.__new__(up.UploadVisionModel)
        inst.config = {"model_name": "x"}
        inst.prepare_model()
        assert seen["model_name"] == "lora_vision_model"


def test_first_image_reads_messages_rows():
    """Review: inference required a top-level image column even for the
    messages rows that training accepts."""
    from praisonai_train.train_vision import first_image
    assert first_image({"image": "I"}) == "I"
    row = {"messages": [{"role": "user", "content": [{"type": "image", "image": "J"},
                                                     {"type": "text", "text": "x"}]}]}
    assert first_image(row) == "J"
    with pytest.raises(KeyError):
        first_image({"messages": [{"role": "user", "content": "text only"}]})


@pytest.mark.parametrize(("row", "column", "expected"), [
    ({"images": "page.png"}, "image", "page.png"),
    ({"images": ["first.png", "second.png"]}, "image", "first.png"),
    ({"image": ["first.png", "second.png"]}, "image", "first.png"),
    ({"front": "front.png", "back": "back.png"}, ["front", "back"], "front.png"),
])
def test_first_image_selects_a_whole_image(row, column, expected):
    from praisonai_train.train_vision import first_image

    assert first_image(row, column) == expected


def test_first_image_keeps_inline_pil_image():
    from praisonai_train.train_vision import first_image

    image_module = pytest.importorskip("PIL.Image")
    with image_module.new("RGB", (1, 1)) as image:
        row = {"messages": [{"role": "user", "content": [{"type": "image", "image": image}]}]}
        assert first_image(row) is image


class TestModelCard:
    def test_vision_run_writes_a_card_beside_the_adapter(self, mod, tmp_path):
        train(mod, {"final_model_dir": str(tmp_path)})
        card = (tmp_path / "README.md").read_text()
        assert "tags: [praisonai-train, vision]" in card and "base_model: v" in card
        assert "`d`: 10 training rows, 0 held-out rows." in card
