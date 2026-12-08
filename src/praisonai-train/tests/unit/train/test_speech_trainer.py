"""task: speech — column mapping, config checks, WER/CER math, routing, the
collator, and (when transformers is installed) a real tiny Whisper run."""
import json

import pytest

from praisonai_train.train import eval_metrics as em
from praisonai_train.train.llm.launch import trainer_invocation
from praisonai_train.train.speech import trainer as sp


def test_columns_found_by_alias():
    assert sp.resolve_columns(["audio", "sentence", "id"]) == {"audio": "audio", "text": "sentence"}
    assert sp.resolve_columns(["path", "transcription"]) == {"audio": "path", "text": "transcription"}
    assert sp.resolve_columns(["file", "normalized_text"])["text"] == "normalized_text"


def test_explicit_column_wins_and_missing_text_is_refused():
    assert sp.resolve_columns(["clip", "text"], {"audio_column": "clip"})["audio"] == "clip"
    with pytest.raises(ValueError, match="text.*Columns: audio, id"):
        sp.resolve_columns(["audio", "id"])


def test_config_defaults_and_checks():
    t = sp.SpeechTrainer(config={"model": "openai/whisper-tiny", "dataset": "d"})
    assert t.config["model_name"] == "openai/whisper-tiny"
    assert t.config["whisper_task"] == "transcribe" and t.config["language"] is None
    assert t.config["max_audio_seconds"] == 30.0
    with pytest.raises(ValueError, match="whisper_task"):
        sp.SpeechTrainer(config={"model": "m", "dataset": "d", "whisper_task": "summarise"})
    with pytest.raises(ValueError, match="max_audio_seconds"):
        sp.SpeechTrainer(config={"model": "m", "dataset": "d", "max_audio_seconds": 0})
    with pytest.raises(ValueError, match="dataset"):
        sp.SpeechTrainer(config={"model": "m"})


def test_unsloth_can_be_turned_off():
    t = sp.SpeechTrainer(config={"model": "m", "dataset": "d", "use_unsloth": False})
    assert t._use_unsloth() is False


def test_word_error_rate_normalises_and_counts_word_edits():
    assert em.word_error_rate("Hello, world!", "hello world") == 0.0
    assert em.word_error_rate("hello there world", "hello world") == 0.5
    assert em.word_error_rate("", "") == 0.0 and em.word_error_rate("a", "") == 1.0


def test_error_rates_are_corpus_totals_not_means():
    # 1 word wrong of 1, 0 wrong of 3: corpus WER 1/4 (the mean would be 0.5).
    r = em.error_rates(["cat", "the dog ran"], ["bat", "The dog ran."])
    assert r["wer"] == pytest.approx(0.25)
    assert r["cer"] == pytest.approx(1 / 14)  # "bat" + "the dog ran"
    assert em.error_rates(["Hello"], ["hello"], normalize=False)["wer"] == 1.0
    with pytest.raises(ValueError, match="length"):
        em.error_rates(["a"], [])


@pytest.mark.parametrize("task", ["speech", "speech-to-text", "STT", "asr", "transcription"])
def test_task_speech_routes_to_the_speech_trainer(task):
    assert trainer_invocation({"task": task, "model_name": "m"}) == [
        "-m", "praisonai_train.train.speech.trainer", "train"]


def test_other_tasks_still_route_to_the_llm_trainer():
    assert trainer_invocation({"model_name": "Qwen/Qwen3-0.6B", "vision": False})[1] == \
        "praisonai_train.train.llm.trainer"


def test_whisper_head_is_not_a_lora_target():
    torch = pytest.importorskip("torch")

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.fc1 = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
            self.proj_out = torch.nn.Linear(4, 8)

    assert sp.common.linear_layer_names(M()) == ["fc1", "q_proj"]


# --- a real tiny Whisper, built locally (no network) ------------------------

SPECIALS = ["<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|translate|>",
            "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nocaptions|>",
            "<|notimestamps|>"]
WORDS = ["low", "high", "tone"]


def _tiny_whisper(tmp_path, transformers):
    """A 1-layer random Whisper (d_model 16, 1 s window): byte-level vocab of
    256 bytes + the specials + WORDS, saved with its processor."""
    from tokenizers.pre_tokenizers import ByteLevel

    base = tmp_path / "base"
    base.mkdir()
    chars = sorted(ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate(chars)}
    (base / "vocab.json").write_text(json.dumps(vocab))
    (base / "merges.txt").write_text("#version: 0.2\n")
    tok = transformers.WhisperTokenizer(str(base / "vocab.json"), str(base / "merges.txt"),
                                        unk_token="<|endoftext|>", bos_token="<|endoftext|>",
                                        eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    tok.add_special_tokens({"additional_special_tokens": SPECIALS[1:]})
    tok.add_tokens(WORDS)  # one token per word, so a few steps can learn them
    ids = {t: tok.convert_tokens_to_ids(t) for t in SPECIALS}
    fe = transformers.WhisperFeatureExtractor(feature_size=80, chunk_length=1)
    proc = transformers.WhisperProcessor(feature_extractor=fe, tokenizer=tok)
    eot, sot = ids["<|endoftext|>"], ids["<|startoftranscript|>"]
    cfg = transformers.WhisperConfig(
        vocab_size=len(tok), num_mel_bins=80, d_model=16, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
        decoder_ffn_dim=32, max_source_positions=50, max_target_positions=64,
        decoder_start_token_id=sot, eos_token_id=eot, pad_token_id=eot, bos_token_id=eot,
        begin_suppress_tokens=None, suppress_tokens=None)
    transformers.set_seed(0)  # same random start every run
    model = transformers.WhisperForConditionalGeneration(cfg)
    gen = model.generation_config
    gen.is_multilingual = True
    gen.lang_to_id = {"<|en|>": ids["<|en|>"]}
    gen.task_to_id = {"transcribe": ids["<|transcribe|>"], "translate": ids["<|translate|>"]}
    gen.no_timestamps_token_id = ids["<|notimestamps|>"]
    gen.decoder_start_token_id, gen.eos_token_id, gen.pad_token_id = sot, eot, eot
    model.save_pretrained(base)
    proc.save_pretrained(base)
    return base


def _sine_clips(tmp_path, n=24):
    """Short sine-wave clips: a low tone is "low", a high tone "high"."""
    import numpy as np
    import soundfile as sf

    clips = tmp_path / "clips"
    clips.mkdir()
    rows = []
    for i in range(n):
        word, hz = ("low", 220 + i) if i % 2 else ("high", 1800 + 10 * i)
        t = np.arange(8000) / 8000.0  # 1 s at 8 kHz: resampled to 16 kHz on load
        sf.write(clips / f"c{i}.wav", (0.5 * np.sin(2 * np.pi * hz * t)).astype("float32"), 8000)
        rows.append({"path": f"clips/c{i}.wav", "sentence": f"{word} tone"})
    data = tmp_path / "data.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows))
    return data


def _needs_stack():
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    pytest.importorskip("datasets")
    pytest.importorskip("soundfile")
    return transformers


def test_collator_pads_with_minus_100_and_drops_the_start_token(tmp_path):
    transformers = _needs_stack()
    proc = transformers.WhisperProcessor.from_pretrained(_tiny_whisper(tmp_path, transformers))
    sot = proc.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    feats = [{"input_features": [[0.0] * 100] * 80, "labels": [sot, 5, 6, 7]},
             {"input_features": [[0.0] * 100] * 80, "labels": [sot, 5]}]
    batch = sp.SpeechCollator(proc, "input_features", sot)(feats)
    assert batch["input_features"].shape == (2, 80, 100)
    import torch  # features follow the model's dtype (unsloth loads Whisper in bf16)
    half = sp.SpeechCollator(proc, "input_features", sot, dtype=torch.bfloat16)(feats)
    assert half["input_features"].dtype == torch.bfloat16 and half["labels"].dtype == torch.long
    assert batch["labels"].tolist() == [[5, 6, 7], [5, -100, -100]]


@pytest.mark.parametrize("lora", [False, True])
def test_tiny_real_training_run_writes_model_and_eval(tmp_path, monkeypatch, lora):
    """A random 1-layer Whisper learns to say "low tone" / "high tone" from sine waves."""
    transformers = _needs_stack()
    pytest.importorskip("scipy")
    if lora:
        pytest.importorskip("peft")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    base, data, out = _tiny_whisper(tmp_path, transformers), _sine_clips(tmp_path), tmp_path / "out"
    # the CLI writes a string dataset as [{name: ...}]; relative clip paths still resolve
    dataset = [{"name": str(data)}] if lora else str(data)
    monkeypatch.chdir(tmp_path.parent)
    cfg = {"model_name": str(base), "dataset": dataset, "use_unsloth": False,
           "language": "en", "max_steps": 150, "per_device_train_batch_size": 8,
           "learning_rate": 1e-2 if lora else 3e-3, "warmup_ratio": 0.0,
           "eval_size": 0.25, "generation_max_length": 8, "output_dir": str(out)}
    if lora:
        cfg.update(lora_r=8, lora_alpha=16)
    report = sp.SpeechTrainer(config=cfg).train()
    assert report["train_rows"] == 18 and report["eval_rows"] == 6
    for side in ("base", "tuned"):
        assert 0.0 <= report[side]["cer"] and 0.0 <= report[side]["wer"]
    assert report["tuned"]["cer"] < report["base"]["cer"]
    if not lora:  # full fine-tuning gets whole words right in 150 steps
        assert report["tuned"]["wer"] < report["base"]["wer"]
    saved = json.loads((out / "final" / "eval.json").read_text())
    assert saved["tuned"] == pytest.approx(report["tuned"])
    assert len(saved["examples"]) == 3
    reloaded = transformers.AutoModelForSpeechSeq2Seq.from_pretrained(out / "final")
    assert reloaded.config.d_model == 16
    if lora:
        assert (out / "final" / "adapter_config.json").exists()
