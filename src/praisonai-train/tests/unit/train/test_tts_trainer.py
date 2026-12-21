"""task: tts — routing, columns, format choice, sequence building / label
masking with a fake codec (no deps), SNAC frame layout, intelligibility math,
and (when torch + transformers + peft are installed) a tiny real Orpheus-style
run on a random Llama with the fake codec."""
import json
import math

import pytest

from praisonai_train.train import eval_metrics, tasks
from praisonai_train.train.llm.launch import trainer_invocation
from praisonai_train.train.tts import formats
from praisonai_train.train.tts import trainer as tts


class FakeCodec:
    """AudioCodec over 7-id frames with 8 codes per position: each frame is
    ``frame_len`` samples and its code is the frame's mean level bucket."""
    frame_size = 7

    def __init__(self, sample_rate=8000, size=8, frame_len=80):
        self.sample_rate, self.size, self.frame_len = sample_rate, size, frame_len
        self.vocab_size = 7 * size

    def encode(self, waveform):
        w = list(waveform)
        out = []
        for f in range(len(w) // self.frame_len):
            chunk = w[f * self.frame_len:(f + 1) * self.frame_len]
            level = int(abs(sum(chunk) / len(chunk)) * 100) % self.size
            out += [p * self.size + (level + p) % self.size for p in range(7)]
        return out

    def decode(self, ids):
        import numpy as np
        return np.zeros(len(ids) // 7 * self.frame_len, dtype="float32")


class FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        return ([1] if add_special_tokens else []) + [2 + ord(c) % 40 for c in text]


def small_orpheus(v=60):
    return formats.OrpheusFormat(start_of_human=v, end_of_human=v + 1, start_of_ai=v + 2,
                                 end_of_ai=v + 3, start_of_speech=v + 4, end_of_speech=v + 5,
                                 end_of_text=v + 6, audio_offset=v + 8)


def test_routing_and_registry():
    spec = tasks.spec_for("Text_To_Speech")
    assert spec.name == "tts" and spec.extra == "tts" and not spec.needs_unsloth
    assert tasks.spec_for("speech-synthesis") is spec
    assert trainer_invocation({"task": "tts", "model_name": "m"}) == [
        "-m", "praisonai_train.train.tts.trainer", "train"]


def test_columns_found_by_alias_and_override():
    assert tts.resolve_columns(["sentence", "speech", "source"]) == {
        "text": "sentence", "audio": "speech", "speaker": "source"}
    assert tts.resolve_columns(["transcript", "path"]) == {"text": "transcript", "audio": "path"}
    assert tts.resolve_columns(["t", "audio"], {"text_column": "t"})["text"] == "t"
    with pytest.raises(ValueError, match="audio.*Columns: text, id"):
        tts.resolve_columns(["text", "id"])


def test_format_picked_from_name_model_type_or_override():
    assert formats.pick_format({"model_name": "unsloth/orpheus-3b-0.1-ft"}).family == "orpheus"
    assert formats.pick_format({"model_name": "sesame/csm-1b"}).family == "csm"
    assert formats.pick_format({"model_name": "my/finetune"}, model_type="csm").family == "csm"
    assert formats.pick_format({"model_name": "my/x", "tts_format": "Orpheus"}).family == "orpheus"
    assert formats.pick_format({"model_name": "my/x"}, required=False) is None
    with pytest.raises(ValueError, match="Set tts_format"):
        formats.pick_format({"model_name": "my/x"})
    with pytest.raises(ValueError, match="unknown"):
        formats.pick_format({"model_name": "m", "tts_format": "vits"})
    assert formats.pick_format({"model_name": "HKUSTAudio/Llasa-1B"}).family == "llasa"
    assert formats.pick_format({"model_name": "unsloth/Spark-TTS-0.5B"}).family == "spark"
    assert formats.pick_format({"model_name": "OuteAI/Llama-OuteTTS-1.0-1B"}).family == "oute"


def test_token_overrides_and_bad_ones():
    fmt = formats.pick_format({"model_name": "orpheus", "tts_tokens": {"audio_offset": 70}})
    assert fmt.audio_offset == 70 and fmt.start_of_human == 128259
    with pytest.raises(ValueError, match="tts_tokens"):
        formats.pick_format({"model_name": "orpheus", "tts_tokens": {"nope": 1}})


def test_fake_codec_follows_the_protocol():
    assert isinstance(FakeCodec(), formats.AudioCodec)
    assert isinstance(formats.OrpheusFormat(), formats.TTSFormat)
    assert isinstance(formats.CsmFormat(), formats.TTSFormat)


def test_orpheus_sequence_layout_and_prompt_masking():
    fmt, codec = small_orpheus(), FakeCodec()
    ctx = formats.TTSContext(FakeTokenizer(), codec, codec.sample_rate)
    wav = [0.05] * 160  # two frames
    ex = fmt.build(ctx, "hi", "anna", wav)
    prompt = fmt.prompt_ids(FakeTokenizer(), "hi", "anna")
    assert prompt[0] == fmt.start_of_human and prompt[-4:] == [
        fmt.end_of_text, fmt.end_of_human, fmt.start_of_ai, fmt.start_of_speech]
    assert prompt[1:-4] == FakeTokenizer().encode("anna: hi")
    audio = ex["input_ids"][len(prompt):-2]
    assert audio == [fmt.audio_offset + c for c in codec.encode(wav)] and len(audio) == 14
    assert ex["input_ids"][-2:] == [fmt.end_of_speech, fmt.end_of_ai]
    assert ex["labels"][:len(prompt)] == [-100] * len(prompt)
    assert ex["labels"][len(prompt):] == ex["input_ids"][len(prompt):]
    assert ex["attention_mask"] == [1] * len(ex["input_ids"])
    ctx.train_on_text = True
    assert fmt.build(ctx, "hi", None, wav)["labels"] == fmt.build(ctx, "hi", None, wav)["input_ids"]


def test_generated_tokens_keep_whole_audio_frames_only():
    fmt, codec = small_orpheus(), FakeCodec()
    gen = [5, fmt.audio_offset + 3] * 9 + [fmt.end_of_speech]  # 9 audio ids among text ids
    assert fmt.audio_ids(gen, codec) == [3] * 7


def test_snac_frames_round_trip_and_bad_frames_dropped():
    l0, l1, l2 = [1, 2], [3, 4, 5, 6], [7, 8, 9, 10, 11, 12, 13, 14]
    ids = formats.snac_interleave([l0, l1, l2], 4096)
    assert len(ids) == 14 and ids[:7] == [1, 3 + 4096, 7 + 8192, 8 + 3 * 4096,
                                          4 + 4 * 4096, 9 + 5 * 4096, 10 + 6 * 4096]
    assert formats.snac_deinterleave(ids, 4096) == [l0, l1, l2]
    assert formats.snac_deinterleave(ids[7:] + ids[:7][::-1], 4096) == [[2], [5, 6], [11, 12, 13, 14]]


def test_csm_uses_the_processor_and_keeps_the_model_inputs():
    seen = {}

    class Proc:
        def apply_chat_template(self, conv, **kw):
            seen.update(conv=conv, **kw)
            return {"input_ids": [[1, 2]], "labels": [[-100, 2]], "attention_mask": [[1, 1]],
                    "input_values": [[[0.0]]], "input_values_cutoffs": [[3]], "extra": [[9]]}

    ctx = formats.TTSContext(Proc(), None, 24000)
    ex = formats.CsmFormat().build(ctx, "hello", 3, [0.0, 0.1])
    assert set(ex) == set(formats.CsmFormat.keys) and ex["input_ids"] == [1, 2]
    assert seen["output_labels"] is True and seen["audio_kwargs"]["sampling_rate"] == 24000
    assert seen["conv"][0]["role"] == "3"
    assert [c["type"] for c in seen["conv"][0]["content"]] == ["text", "audio"]


def test_word_error_rate_and_intelligibility():
    assert eval_metrics.word_error_rate("Hello, world!", "hello world") == 0.0
    assert eval_metrics.word_error_rate("hello there world", "hello world") == 0.5
    assert eval_metrics.word_error_rate("", "") == 0.0 and eval_metrics.word_error_rate("x", "") == 1.0
    m = tts.intelligibility(["Hello world.", "a b"], ["hello world", "a c"])
    assert m["asr_wer"] == pytest.approx(0.25) and m["asr_samples"] == 2
    assert m["asr_cer"] == pytest.approx((0 + 1 / 3) / 2)


def test_config_defaults_and_early_refusal():
    t = tts.TTSTrainer(config={"model": "canopylabs/orpheus-3b-0.1-ft", "dataset": "d"})
    assert t.format.family == "orpheus" and t.config["lora_r"] == 16
    assert t.config["eval_asr_model"] is None and t.config["train_on_text"] is False
    with pytest.raises(ValueError, match="model_name"):
        tts.TTSTrainer(config={"dataset": "d"})
    assert tts.TTSTrainer(config={"model": "OuteAI/Llama-OuteTTS-1.0-1B", "dataset": "d"}).format.family == "oute"
    assert tts.TTSTrainer(config={"model": "x", "dataset": "d"}).format is None


def test_collate_pads_each_key_with_its_own_value():
    pytest.importorskip("torch")
    b = formats.collate([{"input_ids": [1, 2, 3], "labels": [1, 2, 3], "attention_mask": [1, 1, 1]},
                         {"input_ids": [4], "labels": [4], "attention_mask": [1]}], pad_id=9)
    assert b["input_ids"].tolist() == [[1, 2, 3], [4, 9, 9]]
    assert b["labels"].tolist()[1] == [4, -100, -100]
    assert b["attention_mask"].tolist()[1] == [1, 0, 0]


def test_audio_is_read_mono_and_resampled(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    sf = pytest.importorskip("soundfile")
    w = formats.load_waveform({"array": np.ones(1600), "sampling_rate": 16000}, 8000)
    assert len(w) == 800 and w.dtype == np.float32
    sf.write(tmp_path / "s.wav", np.zeros((400, 2), dtype="float32"), 8000)
    assert formats.load_waveform("s.wav", 8000, str(tmp_path)).shape == (400,)
    data = (tmp_path / "s.wav").read_bytes()
    assert formats.load_waveform({"bytes": data, "path": None}, 4000).shape == (200,)


def test_tiny_real_run_base_and_tuned_saved_and_reloads(tmp_path, monkeypatch):
    """A random 2-layer Llama + a char tokenizer built here, the fake codec, a
    few LoRA steps on CPU; the round-trip eval runs with a stand-in ASR."""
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
    bpe.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=60, special_tokens=["[UNK]", "<pad>", "<s>"]))
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=bpe, unk_token="[UNK]",
                                               pad_token="<pad>", bos_token="<s>")
    v = len(tok)
    codec = FakeCodec()
    model_dir = tmp_path / "tiny"
    cfg = transformers.LlamaConfig(vocab_size=v + 8 + codec.vocab_size, hidden_size=32,
                                   intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=256)
    torch.manual_seed(0)
    transformers.LlamaForCausalLM(cfg).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)

    rows = []
    for i, text in enumerate(texts):
        t = np.arange(1600) / 16000
        sf.write(tmp_path / f"c{i}.wav", (0.1 * (i % 4) + 0.02 * np.sin(t * 900)).astype("float32"), 16000)
        rows.append({"sentence": text, "path": f"c{i}.wav", "source": "anna" if i % 2 else "ben"})
    data = tmp_path / "data.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows))

    monkeypatch.setitem(formats.CODECS, "fake", lambda c: FakeCodec())
    monkeypatch.setattr(tts.TTSTrainer, "load_asr", staticmethod(lambda name, device=None: (lambda a: {"text": "says hello"})))
    tokens = {k: getattr(small_orpheus(v), k) for k in (
        "start_of_human", "end_of_human", "start_of_ai", "end_of_ai", "start_of_speech",
        "end_of_speech", "end_of_text", "audio_offset")}
    report = tts.TTSTrainer(config={
        "model_name": str(model_dir), "dataset": str(data), "tts_format": "orpheus",
        "tts_tokens": tokens, "tts_codec": "fake", "use_unsloth": False, "lora_r": 4,
        "max_steps": 6, "per_device_train_batch_size": 2, "gradient_accumulation_steps": 1,
        "learning_rate": 5e-3, "eval_size": 0.25, "output_dir": str(tmp_path / "out"),
        "eval_asr_model": "stand-in", "eval_asr_samples": 2, "eval_max_new_tokens": 14,
        "logging_steps": 1}).train()

    saved = json.loads((tmp_path / "out" / "final" / "eval.json").read_text())
    assert saved["format"] == "orpheus" and saved["train_rows"] == 9 and saved["eval_rows"] == 3
    for side in ("base", "tuned"):
        assert math.isfinite(saved[side]["eval_loss"]) and saved[side]["asr_samples"] == 2
        assert 0 <= saved[side]["asr_wer"]
    assert report["tuned"]["eval_loss"] < report["base"]["eval_loss"]
    from peft import AutoPeftModelForCausalLM
    again = AutoPeftModelForCausalLM.from_pretrained(tmp_path / "out" / "final")
    assert again.config.vocab_size == cfg.vocab_size


def test_asr_eval_resamples_to_the_asr_rate_without_torchaudio(monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    import sys
    import types
    seen = {}

    class FakeASR:
        feature_extractor = types.SimpleNamespace(sampling_rate=16000)

        def __call__(self, audio):
            seen.update(audio)
            return {"text": "hi"}

    def pipeline(task, model, device=None):
        seen["device"] = device
        return FakeASR()

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=pipeline))
    asr = tts.TTSTrainer.load_asr("asr-model", "cuda")
    assert asr({"raw": np.ones(2400, dtype="float32"), "sampling_rate": 24000}) == {"text": "hi"}
    assert seen["sampling_rate"] == 16000 and len(seen["raw"]) == 1600 and seen["device"] == "cuda"


def test_asr_eval_saves_each_clip_for_base_and_tuned(tmp_path):
    """Listeners can compare base vs tuned: the same prompts land as wavs under
    final/eval_audio/{base,tuned}/ with an index of text, transcript and CER."""
    np = pytest.importorskip("numpy")
    import types
    import wave
    t = tts.TTSTrainer(config={"model": "m", "dataset": "d", "tts_format": "orpheus",
                               "output_dir": str(tmp_path / "out"), "eval_asr_model": "asr"})
    assert t.config["eval_asr_samples"] == 30  # 10 clips flipped the CER verdict
    t.format = types.SimpleNamespace(family="orpheus", synthesize=lambda ctx, model, text, speaker, **kw:
                                     np.full(800, 0.25, dtype="float32"))
    t._context = lambda: formats.TTSContext(None, None, 8000)
    t.model, t._asr = types.SimpleNamespace(eval=lambda: None), lambda a: {"text": "hello world"}
    t.eval_rows = [("hello world", None), ("good day", "anna")]
    fake = types.SimpleNamespace(evaluate=lambda ex: {"eval_loss": 1.0})
    for side, trained in (("base", False), ("tuned", True)):
        t.timeline = types.SimpleNamespace(done=lambda name, v=trained: v and name == "train")
        assert t.evaluate(fake, [])["asr_samples"] == 2
        folder = tmp_path / "out" / "final" / "eval_audio" / side
        index = json.loads((folder / "index.json").read_text())
        assert [r["text"] for r in index] == ["hello world", "good day"]
        assert index[0]["transcript"] == "hello world" and index[0]["cer"] == 0
        assert index[1]["cer"] == pytest.approx(10 / 8)  # 10 edits over "good day"
        with wave.open(str(folder / index[1]["file"])) as w:
            assert w.getframerate() == 8000 and w.getnframes() == 800 and w.getsampwidth() == 2


@pytest.mark.parametrize("stage", ["synthesis", "transcription"])
def test_asr_eval_restores_fast_training_mode_on_failure(tmp_path, stage):
    from types import SimpleNamespace

    trainer = tts.TTSTrainer(config={
        "model": "m",
        "dataset": "d",
        "tts_format": "orpheus",
        "output_dir": str(tmp_path),
        "eval_asr_model": "asr",
    })
    modes = []
    trainer.model = SimpleNamespace(eval=lambda: modes.append("eval"))
    trainer._fast = SimpleNamespace(
        for_inference=lambda model: modes.append("inference"),
        for_training=lambda model: modes.append("training"),
    )
    trainer.eval_rows = [("hello", None)]
    trainer._context = lambda: formats.TTSContext(None, None, 8000)

    def synthesize(*args, **kwargs):
        if stage == "synthesis":
            raise RuntimeError("synthesis failed")
        return [0.25]

    def transcribe(audio):
        raise RuntimeError("transcription failed")

    trainer.format = SimpleNamespace(family="orpheus", synthesize=synthesize)
    trainer._asr = transcribe
    scorer = SimpleNamespace(evaluate=lambda examples: {"eval_loss": 1.0})

    with pytest.raises(RuntimeError, match=f"{stage} failed"):
        trainer.evaluate(scorer, [])

    assert modes == ["inference", "eval", "training"]
