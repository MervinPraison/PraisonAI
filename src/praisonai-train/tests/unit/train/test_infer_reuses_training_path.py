"""Review item 5/6: infer and export reload the way training loaded."""

import json

from praisonai_train.cli.commands.run import base_model_of
from praisonai_train.train.llm.trainer import TrainModel


def test_base_model_of_adapter_and_merged_folders(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen4-35B-A3B"}))
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "config.json").write_text("{}")
    assert base_model_of(tmp_path / "a") == "Qwen/Qwen4-35B-A3B"
    assert base_model_of(tmp_path / "m") == str(tmp_path / "m")
    assert base_model_of(tmp_path) is None


class _Tok:
    chat_template = "x"

    def apply_chat_template(self, *a, **k):
        return ""


class _Processor:
    def __init__(self, tok):
        self.tokenizer = tok


class _Cfg:
    output_router_logits = True


class _Model:
    config = _Cfg()


def test_attach_loaded_unwraps_a_processor_and_turns_router_logits_off():
    tm = TrainModel.__new__(TrainModel)
    tok = _Tok()
    proc = _Processor(tok)
    tm.attach_loaded(_Model(), proc)
    assert tm.hf_tokenizer is tok and tm.processor is proc
    assert tm.model.config.output_router_logits is False
    assert tm._saver() is proc and proc.tokenizer is tok


def test_attach_loaded_keeps_a_plain_tokenizer():
    tm = TrainModel.__new__(TrainModel)
    tok = _Tok()
    tm.attach_loaded(_Model(), tok)
    assert tm.hf_tokenizer is tok and tm.processor is None and tm._saver() is tok


def test_a_mistral_style_backend_is_not_unwrapped():
    from praisonai_train.train.llm.model_compat import unwrap_tokenizer

    class MistralBackend:
        pad_token = "<pad>"
        class tokenizer:  # raw mistral_common tokenizer, also chat-capable
            @staticmethod
            def apply_chat_template(*a, **k):
                return ""

        def apply_chat_template(self, *a, **k):
            return ""

    backend = MistralBackend()
    assert unwrap_tokenizer(backend) is backend


def test_generate_text_passes_thinking_switch_and_greedy(monkeypatch):
    calls = {}

    class Enc(dict):
        def to(self, device):
            return self

    class Ids:
        shape = (1, 3)

    class Tok:
        def apply_chat_template(self, messages, **kw):
            calls["template"] = kw
            return Enc(input_ids=Ids(), attention_mask="m")

        def decode(self, ids, skip_special_tokens=True):
            return "ok"

    class Model:
        device = "cpu"

        def generate(self, **kw):
            calls["generate"] = kw
            return [[0, 0, 0, 1]]

    tm = TrainModel.__new__(TrainModel)
    tm.config = {"enable_thinking": False}
    tm.model, tm.hf_tokenizer = Model(), Tok()
    assert tm.generate_text([{"role": "user", "content": "hi"}], temperature=0) == "ok"
    assert calls["template"]["enable_thinking"] is False
    assert calls["generate"]["do_sample"] is False and "temperature" not in calls["generate"]
    assert calls["generate"]["attention_mask"] == "m"


def test_infer_sends_the_system_message_first():
    """A model trained with a system prompt answers like the base model
    without it (seen on the DGX proof run), so infer can send one."""
    from praisonai_train.cli.commands.run import infer_messages
    assert infer_messages("hi") == [{"role": "user", "content": "hi"}]
    assert infer_messages("hi", "route tickets") == [
        {"role": "system", "content": "route tickets"}, {"role": "user", "content": "hi"}]


def test_infer_cli_has_a_system_option():
    import typer
    from praisonai_train.cli.commands.run import app
    cmd = typer.main.get_command(app).commands["infer"]
    opts = {o for p in cmd.params for o in getattr(p, "opts", [])}
    assert {"--system", "-s"} <= opts


def test_generate_text_stops_at_the_template_end_of_turn():
    """DGX proof: a reloaded Qwen3.5 adapter wrote <|im_end|> and kept going,
    because the base generation config's eos is <|endoftext|>."""
    calls = {}

    class Enc(dict):
        def to(self, device):
            return self

    class Ids:
        shape = (1, 3)

    class Tok:
        eos_token = "<|endoftext|>"
        unk_token_id = None
        IDS = {"<|im_end|>": 7, "<|endoftext|>": 9}
        all_special_tokens = list(IDS)

        def apply_chat_template(self, messages, tokenize=False, **kw):
            if not tokenize:
                return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                               for m in messages)
            return Enc(input_ids=Ids(), attention_mask="m")

        def convert_tokens_to_ids(self, t):
            return self.IDS.get(t)

        def decode(self, ids, skip_special_tokens=True):
            return "ok"

    class Model:
        device = "cpu"

        def generate(self, **kw):
            calls["generate"] = kw
            return [[0, 0, 0, 1]]

    tm = TrainModel.__new__(TrainModel)
    tm.config = {}
    tm.model, tm.hf_tokenizer = Model(), Tok()
    tm.generate_text([{"role": "user", "content": "hi"}])
    assert calls["generate"]["eos_token_id"] == [7, 9]
    tm.generate_text([{"role": "user", "content": "hi"}], eos_token_id=5)
    assert calls["generate"]["eos_token_id"] == 5


def test_stops_keep_the_saved_generation_config_ids():
    """Review: an explicit eos_token_id replaced the saved list, so a model
    emitting the checkpoint's own eos no longer stopped there."""
    class Tok:
        eos_token = "<|im_end|>"
        unk_token_id = None
        all_special_tokens = ["<|im_end|>"]

        def apply_chat_template(self, messages, tokenize=False, **kw):
            return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                           for m in messages)

        def convert_tokens_to_ids(self, t):
            return {"<|im_end|>": 2}.get(t)

    class Model:
        generation_config = type("G", (), {"eos_token_id": [2, 0]})()

    tm = TrainModel.__new__(TrainModel)
    tm.config, tm.model, tm.hf_tokenizer = {}, Model(), Tok()
    assert tm._stop_token_ids() == [2, 0]


def test_infer_precision_comes_from_the_config_unless_flagged(monkeypatch, tmp_path):
    """Review: infer forced load_in_4bit=True next to a config's load_in_8bit."""
    import yaml
    from typer.testing import CliRunner
    from praisonai_train.cli.commands import run as run_mod
    seen = {}

    class FakeTM:
        @classmethod
        def for_export(cls, cfg):
            seen["cfg"] = dict(cfg)
            raise SystemExit(0)

    import sys
    import types
    import praisonai_train.train.llm.trainer as trainer_mod
    monkeypatch.setattr(trainer_mod, "TrainModel", FakeTM)
    # CI has no transformers; infer imports TextStreamer before loading.
    monkeypatch.setitem(sys.modules, "transformers",
                        types.SimpleNamespace(TextStreamer=object))
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"model_name": "x/y", "load_in_8bit": True}))
    CliRunner().invoke(run_mod.app, ["infer", "hi", "-d", str(model_dir), "-c", str(cfg)])
    assert "load_in_4bit" not in seen["cfg"] and seen["cfg"]["load_in_8bit"] is True
    CliRunner().invoke(run_mod.app, ["infer", "hi", "-d", str(model_dir), "-c", str(cfg),
                                     "--no-load-in-4bit"])
    assert seen["cfg"]["load_in_4bit"] is False


def test_generate_text_on_mlx_uses_fast_generate_with_the_rendered_prompt():
    """An MLX model has no torch .device or generate(**tensors): infer and the
    eval reach unsloth's MLX fast_generate with the templated prompt."""
    import types
    calls = {}

    class Tok:
        eos_token = "<|endoftext|>"
        unk_token_id = None
        IDS = {"<|im_end|>": 7, "<|endoftext|>": 9}
        all_special_tokens = list(IDS)

        def apply_chat_template(self, messages, tokenize=False, **kw):
            assert tokenize is False
            calls["template"] = kw
            return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                           for m in messages)

        def convert_tokens_to_ids(self, t):
            return self.IDS.get(t)

    class MLXModel:
        def __getattr__(self, name):  # mlx.nn.Module: unknown attributes raise
            raise AttributeError(name)

        def fast_generate(self, prompt, **kw):
            calls["fast_generate"] = (prompt, kw)
            return [types.SimpleNamespace(text="42")]

    printed = []
    streamer = types.SimpleNamespace(on_finalized_text=lambda t, stream_end: printed.append(t))
    tm = TrainModel.__new__(TrainModel)
    tm.config = {"enable_thinking": False}
    tm.model, tm.hf_tokenizer = MLXModel(), Tok()
    out = tm.generate_text([{"role": "user", "content": "12+30?"}], max_new_tokens=9,
                           temperature=0, streamer=streamer)
    prompt, kw = calls["fast_generate"]
    assert out == "42" and printed == ["42"]
    assert prompt.endswith("12+30?<|im_end|>\n") and calls["template"]["enable_thinking"] is False
    assert kw == {"max_tokens": 9, "temperature": 0.0, "stop_strings": ("<|im_end|>",)}
