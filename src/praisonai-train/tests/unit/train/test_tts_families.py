"""task: tts, the token-text families (Llasa, Spark-TTS, OuteTTS): prompt and
audio layouts as in Unsloth's notebooks, prompt masking, codec ids read back
from generated text (round trip with a fake codec and a fake tokenizer, no
deps), Oute word spans / text clean-up, codec install hints, the Spark LM
folder, and (with torch + transformers + peft) a tiny real Spark-style run."""
import json
import math
import re

import pytest

from praisonai_train.train.tts import formats
from praisonai_train.train.tts import trainer as tts

SPECIAL = re.compile(r"(<\|[^|]+\|>)")


class FakeTokenizer:
    """Special ``<|...|>`` tokens get their own id; other characters one id each."""

    def __init__(self):
        self.vocab = {}

    def _id(self, piece):
        return self.vocab.setdefault(piece, 1000 + len(self.vocab))

    def encode(self, text, add_special_tokens=True):
        ids = []
        for part in SPECIAL.split(text):
            ids += [self._id(part)] if SPECIAL.fullmatch(part) else [ord(c) for c in part]
        return ([1] if add_special_tokens else []) + ids

    def decode(self, ids, skip_special_tokens=False):
        back = {v: k for k, v in self.vocab.items()}
        return "".join(back.get(i, chr(i) if i < 1000 else "") for i in ids)

    def convert_tokens_to_ids(self, token):
        return self._id(token)

    def apply_chat_template(self, chat, tokenize=False, continue_final_message=False):
        assert not tokenize and continue_final_message
        return "<|begin_of_text|>" + "".join(
            f"<|start_header_id|>{m['role']}<|end_header_id|>{m['content']}" for m in chat)


class FakeCodec:
    sample_rate, vocab_size, frame_size = 100, 50, 1
    global_count = 3

    def encode(self, waveform):
        return [int(abs(x) * 10) % self.vocab_size for x in waveform]

    def decode(self, ids):
        return list(ids)


class FakeDac(FakeCodec):
    frame_size = 2

    def encode(self, waveform):  # 2 frames per sample: (c1, c2) pairs
        return [c for i, _ in enumerate(waveform) for c in (i % 9, 10 + i % 7)] * 2

    def align(self, waveform, text):
        return [{"word": " hi", "start": 0.0, "end": 0.02}, {"word": "there ", "start": 0.02, "end": 0.04}]

    def features(self, wav):
        return {"energy": len(wav), "spectral_centroid": 5, "pitch": 7}


def ctx(codec=None, train_on_text=False):
    codec = codec or FakeCodec()
    return formats.TTSContext(FakeTokenizer(), codec, codec.sample_rate, train_on_text)


def split(fmt, c, ex):
    """The text of the trained (unmasked) part of an example."""
    n = ex["labels"].index(next(x for x in ex["labels"] if x != -100))
    return c.tokenizer.decode(ex["input_ids"][:n]), c.tokenizer.decode(ex["input_ids"][n:])


def test_all_families_follow_the_protocol_and_are_registered():
    for fam in ("llasa", "spark", "oute"):
        fmt = formats.pick_format({"model_name": "m", "tts_format": fam})
        assert isinstance(fmt, formats.TTSFormat) and fmt.family == fam
        assert fmt.codec in formats.CODECS and not fmt.native
    assert isinstance(FakeDac(), formats.AudioCodec)


def test_llasa_chat_prompt_speech_tokens_and_round_trip():
    fmt, c = formats.LlasaFormat(), ctx()
    wav = [0.1, 0.25, 4.9, 0.0]
    ex = fmt.build(c, "hi", "anna", wav)
    prompt, audio = split(fmt, c, ex)
    assert prompt.endswith("Convert the text to speech:<|TEXT_UNDERSTANDING_START|>anna: hi"
                           "<|TEXT_UNDERSTANDING_END|><|start_header_id|>assistant<|end_header_id|>"
                           "<|SPEECH_GENERATION_START|>")
    assert audio == "<|s_1|><|s_2|><|s_49|><|s_0|><|SPEECH_GENERATION_END|>"
    assert fmt.codes(c, audio) == c.codec.encode(wav)
    assert ex["attention_mask"] == [1] * len(ex["input_ids"])
    c.train_on_text = True
    assert fmt.build(c, "hi", None, wav)["labels"] == fmt.build(c, "hi", None, wav)["input_ids"]


def test_spark_globals_then_semantics_and_round_trip():
    fmt, c = formats.SparkFormat(), ctx()
    wav = [0.1, 0.2, 0.3, 0.5, 0.7]
    prompt, audio = split(fmt, c, fmt.build(c, "hey", "ben", wav))
    assert prompt == "<|task_tts|><|start_content|>ben: hey<|end_content|><|start_global_token|>"
    assert audio == ("<|bicodec_global_1|><|bicodec_global_2|><|bicodec_global_3|><|end_global_token|>"
                     "<|start_semantic_token|><|bicodec_semantic_5|><|bicodec_semantic_7|>"
                     "<|end_semantic_token|><|im_end|>")
    assert fmt.codes(c, audio) == c.codec.encode(wav)
    # a global block of the wrong length cannot be decoded: nothing comes back
    assert fmt.codes(c, "<|bicodec_global_1|><|bicodec_semantic_5|>") == []


def test_spark_lm_folder(tmp_path):
    fmt = formats.SparkFormat()
    assert fmt.model_path(str(tmp_path / "LLM")) == str(tmp_path / "LLM")
    assert fmt.model_path(str(tmp_path)) == str(tmp_path / "LLM")
    from praisonai_train.train.tts import codecs
    assert codecs.spark_root(str(tmp_path / "LLM")) == str(tmp_path)
    assert codecs.spark_root(str(tmp_path)) == str(tmp_path)


def test_oute_word_spans_match_outetts():
    # OuteTTS v3: 75 frames/s, first word starts 20 frames early, last ends 20 late (capped)
    words = [{"start": 0.5, "end": 1.0}, {"start": 1.0, "end": 1.6}, {"start": 1.7, "end": 2.0}]
    assert formats.OuteFormat().word_spans(words, 160) == [(17, 75), (75, 120), (120, 160)]
    assert formats.OuteFormat().word_spans(words[:1], 1000) == [(17, 95)]


def test_oute_prompt_word_layout_and_round_trip():
    fmt, c = formats.OuteFormat(), ctx(FakeDac())
    wav = [0.0] * 4
    prompt, audio = split(fmt, c, fmt.build(c, "  Hi “there”…", "ignored", wav))
    assert prompt == "<|im_start|>\n<|text_start|>Hi there...<|text_end|>\n<|audio_start|>\n"
    lines = audio.split("\n")
    assert lines[0] == "<|global_features_start|><|energy_4|><|spectral_centroid_5|><|pitch_7|><|global_features_end|>"
    # 8 frames; "hi" ends at frame 1, "there" (the last word) runs to the end
    assert lines[1] == ("<|word_start|>hi<|features|><|t_0.01|><|energy_2|><|spectral_centroid_5|>"
                        "<|pitch_7|><|code|><|c1_0|><|c2_10|><|word_end|>")
    assert lines[2].startswith("<|word_start|>there<|features|><|t_0.09|>")
    assert lines[2].endswith("<|c1_3|><|c2_13|><|word_end|>") and lines[2].count("<|c1_") == 7
    assert lines[-3:] == ["<|audio_end|>", "<|im_end|>", ""]
    assert fmt.codes(c, audio) == c.codec.encode(wav)
    assert fmt.codes(c, "<|c1_3|><|c2_4|><|c1_5|>") == [3, 4]  # unpaired c1 dropped


def test_oute_text_clean_up():
    assert formats.oute_normalize("a—b  ,c!!  ‘x’") == "a-b, c! 'x'"


def test_token_text_synthesis_reads_codes_from_generation():
    torch = pytest.importorskip("torch")
    fmt, c = formats.LlasaFormat(), ctx()
    tail = c.tokenizer.encode("<|s_4|>x<|s_9|><|SPEECH_GENERATION_END|>", add_special_tokens=False)

    class Model:
        device = "cpu"

        def generate(self, input_ids, attention_mask, eos_token_id, **kw):
            assert eos_token_id == c.tokenizer.convert_tokens_to_ids(fmt.stop) and kw == {"top_p": 1.0}
            return torch.cat([input_ids, torch.tensor([tail])], dim=1)

    assert fmt.synthesize(c, Model(), "hi", None, top_p=1.0) == [4, 9]


def test_missing_codec_packages_say_how_to_install():
    import importlib.util
    for name, module, hint in (("xcodec2", "xcodec2", "xcodec2==0.1.5"),
                               ("bicodec", "sparktts", "SparkAudio/Spark-TTS"),
                               ("dac", "dac", "descript-audio-codec")):
        if importlib.util.find_spec(module):
            continue
        with pytest.raises(RuntimeError, match=re.escape(hint)):
            formats.make_codec(name, {"model_name": "x/LLM"})


def test_oute_features_of_a_tone():
    np = pytest.importorskip("numpy")
    from praisonai_train.train.tts.codecs import oute_features
    t = np.arange(24000) / 24000
    f = oute_features(0.5 * np.sin(2 * np.pi * 200 * t), 24000)
    assert f["energy"] == 35                        # RMS 0.354
    assert f["spectral_centroid"] == 2              # ~200 Hz of 12 kHz
    assert abs(f["pitch"] - 24) <= 1                # (200 - 75) / 525
    assert oute_features([], 24000) == {"energy": 0, "spectral_centroid": 0, "pitch": 0}
    assert oute_features(np.zeros(100), 24000)["pitch"] == 0


class TinyBiCodec:
    sample_rate, vocab_size, frame_size, global_count = 8000, 16, 1, 2

    def encode(self, waveform):
        lv = int(abs(sum(waveform[:400]) / 400) * 100) % 16
        return [lv, (lv + 1) % 16] + [(lv + i) % 16 for i in range(len(waveform) // 400)]

    def decode(self, ids):
        import numpy as np
        return np.zeros(400 * max(len(ids) - 2, 0), dtype="float32")


def test_tiny_real_spark_style_run(tmp_path, monkeypatch):
    """A random 2-layer Qwen2 in <dir>/LLM with the Spark special tokens, the
    fake BiCodec, a few LoRA steps on CPU, base and tuned eval, reload."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("datasets")
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("scipy")
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    texts = [f"clip number {i} says hello" for i in range(12)]
    bpe = Tokenizer(models.BPE(unk_token="[UNK]"))
    bpe.pre_tokenizer = pre_tokenizers.Whitespace()
    bpe.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=60, special_tokens=["[UNK]", "<pad>"]))
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=bpe, unk_token="[UNK]", pad_token="<pad>")
    tok.add_special_tokens({"additional_special_tokens": [
        "<|task_tts|>", "<|start_content|>", "<|end_content|>", "<|start_global_token|>",
        "<|end_global_token|>", "<|start_semantic_token|>", "<|end_semantic_token|>", "<|im_end|>",
        *[f"<|bicodec_global_{i}|>" for i in range(16)], *[f"<|bicodec_semantic_{i}|>" for i in range(16)]]})
    lm = tmp_path / "Spark-TTS-tiny" / "LLM"  # the family is read from the name
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                   max_position_embeddings=256)
    tok.save_pretrained(lm)
    cfg.save_pretrained(lm)
    cfg.vocab_size = len(transformers.AutoTokenizer.from_pretrained(lm))  # as Qwen2Tokenizer reloads it
    torch.manual_seed(0)
    transformers.Qwen2ForCausalLM(cfg).save_pretrained(lm)

    rows = []
    for i, text in enumerate(texts):
        sf.write(tmp_path / f"c{i}.wav", np.full(3200, 0.1 * (i % 4), dtype="float32"), 16000)
        rows.append({"text": text, "audio": f"c{i}.wav"})
    data = tmp_path / "data.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows))

    monkeypatch.setitem(formats.CODECS, "bicodec", lambda c: TinyBiCodec())
    monkeypatch.setattr(tts.TTSTrainer, "load_asr", staticmethod(lambda name, device=None: (lambda a: {"text": "says hello"})))
    report = tts.TTSTrainer(config={
        "model_name": str(tmp_path / "Spark-TTS-tiny"), "dataset": str(data), "use_unsloth": False,
        "lora_r": 4, "max_steps": 6, "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 1, "learning_rate": 5e-3, "eval_size": 0.25,
        "output_dir": str(tmp_path / "out"), "eval_asr_model": "stand-in", "eval_asr_samples": 2,
        "eval_max_new_tokens": 12, "logging_steps": 1}).train()

    saved = json.loads((tmp_path / "out" / "final" / "eval.json").read_text())
    assert saved["format"] == "spark" and saved["train_rows"] == 9 and saved["eval_rows"] == 3
    for side in ("base", "tuned"):
        assert math.isfinite(saved[side]["eval_loss"]) and saved[side]["asr_samples"] == 2
    assert report["tuned"]["eval_loss"] < report["base"]["eval_loss"]
    from peft import AutoPeftModelForCausalLM
    again = AutoPeftModelForCausalLM.from_pretrained(tmp_path / "out" / "final")
    assert again.config.vocab_size == cfg.vocab_size
