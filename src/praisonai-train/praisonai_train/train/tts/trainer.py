"""Fine-tune a text-to-speech model (``task: tts``).

Families (``tts_format:``, else read from the model name / ``model_type``):

* ``orpheus``: a Llama LM over text then SNAC codec ids (canopylabs /
  unsloth orpheus-3b). Audio is encoded with SNAC 24 kHz (``snac`` package).
* ``csm``: Sesame CSM (``CsmForConditionalGeneration``); its processor builds
  inputs and labels, the Mimi codec is inside the model.
* ``llasa``: a Llama chat turn over XCodec2 ids (``<|s_N|>``, 16 kHz;
  ``xcodec2`` package).
* ``spark``: Spark-TTS, the Qwen LM in the checkpoint's ``LLM`` folder over
  BiCodec global + semantic ids (16 kHz; the SparkAudio repo on PYTHONPATH).
* ``oute``: OuteTTS 1.0, DAC ids grouped by word with timings (a Whisper
  aligner) and energy / centroid / pitch tokens (24 kHz;
  ``descript-audio-codec``).

Llasa, Spark and OuteTTS codec packages are not in the extra (old torch pins
or not on PyPI): a missing one fails with its install line. See
``formats.py`` / ``codecs.py`` to add a family.

The model loads through unsloth (FastLanguageModel, or FastModel with
``auto_model=CsmForConditionalGeneration``) when it is importable, otherwise
through plain transformers + peft, so CPU runs work.

Data: one row per clip. Columns by alias, or ``<role>_column``:
``text`` (text, sentence, transcript, transcription, normalized_text),
``audio`` (audio, speech, path, audio_path, file) and optional ``speaker``
(speaker, source, speaker_id). Audio is a datasets Audio cell or a file path
(relative paths resolve against ``audio_dir``, default the dataset file's
folder) and is resampled to the codec's rate.

Evaluation, on the held-out rows, base model first then the tuned one:
``eval_loss`` always; with ``eval_asr_model`` set (an ASR model id, off by
default) the model also speaks ``eval_asr_samples`` held-out texts, the ASR
model transcribes them and ``asr_cer`` / ``asr_wer`` are reported. Both go
to ``eval.json`` next to the saved model and print as ``base -> tuned``. The
spoken clips are kept to listen to: ``eval_audio/{base,tuned}/NNN.wav`` in the
saved model folder, with ``index.json`` (file, text, transcript, cer).

Config keys (defaults in ``DEFAULTS``):
  model_name / model, dataset, max_samples, eval_size, eval_dataset (held-out
  rows from that set instead of a split; max_eval_samples caps it), seed, output_dir,
  final_model_dir; tts_format, tts_tokens (Orpheus token id overrides),
  tts_codec, snac_model, xcodec2_model, spark_model, spark_global_tokens,
  dac_model, oute_aligner_model, codec_device; text_column, audio_column,
  speaker_column, audio_dir; max_seq_length (longer examples are dropped),
  max_audio_seconds (longer clips are dropped), train_on_text (also learn the
  text tokens; default only the audio); lora_r (0 = full fine-tune),
  lora_alpha, lora_dropout, lora_target_modules, peft_kwargs; use_unsloth,
  load_in_4bit, model_kwargs; per_device_train_batch_size,
  gradient_accumulation_steps, num_train_epochs, max_steps, learning_rate,
  warmup_ratio, weight_decay, lr_scheduler_type, logging_steps,
  training_kwargs; eval_asr_model, eval_asr_samples, eval_max_new_tokens,
  eval_generate_kwargs; hf_model_name / push_to_hub, hf_private, hf_token.
"""
from __future__ import annotations

import functools
import logging
import os
from typing import Dict, List, Mapping, Optional, Sequence

from praisonai_train.train import _st_common as common, backend
from praisonai_train.train import eval_metrics
from praisonai_train.train.tasks import cli
from praisonai_train.train.tts import formats

logger = logging.getLogger(__name__)

INSTALL_HINT = formats.INSTALL_HINT

COLUMN_ALIASES: Dict[str, Sequence[str]] = {
    "text": ("text", "sentence", "transcript", "transcription", "normalized_text"),
    "audio": ("audio", "speech", "path", "audio_path", "file"),
    "speaker": ("speaker", "source", "speaker_id"),
}

DEFAULTS = {
    "max_seq_length": 2048,
    "max_audio_seconds": 30,
    "train_on_text": False,
    "lora_r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "load_in_4bit": False,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "num_train_epochs": 1,
    "learning_rate": 2e-4,
    "warmup_ratio": 0.05,
    "weight_decay": 0.001,
    "lr_scheduler_type": "linear",
    "eval_size": 0.1,
    "seed": 3407,
    "output_dir": "outputs",
    "eval_asr_model": None,
    "eval_asr_samples": 30,  # fewer clips gave CER verdicts that flipped
    "eval_max_new_tokens": 1200,
}


def resolve_columns(column_names: Sequence[str], config: Optional[Mapping] = None) -> Dict[str, str]:
    return common.resolve_roles(column_names, COLUMN_ALIASES, ("text", "audio"), config,
                                hint="Name them text/audio[/speaker], or ")


def intelligibility(predictions: Sequence[str], references: Sequence[str]) -> Dict[str, float]:
    """Mean CER and WER of ASR transcripts against the texts, both normalised."""
    norm = eval_metrics.normalize_text
    n = max(len(references), 1)
    return {
        "asr_cer": sum(eval_metrics.char_error_rate(norm(p), norm(r))
                       for p, r in zip(predictions, references)) / n,
        "asr_wer": sum(eval_metrics.word_error_rate(p, r)
                       for p, r in zip(predictions, references)) / n,
        "asr_samples": len(references),
    }


class TTSTrainer:
    """Reads the same config.yaml as the LLM trainer, with ``task: tts``."""

    def __init__(self, config_path: str = "config.yaml", config: Optional[Mapping] = None):
        self.config = common.read_config(config_path, config, DEFAULTS, "a text-to-speech")
        self.format = formats.pick_format(self.config, required=False)
        self.model = self.tokenizer = self.codec = self._fast = self._asr = None
        self.timeline = None
        self.eval_rows: List[tuple] = []
        self.skipped = 0

    # -- model ------------------------------------------------------------
    def _format(self):
        if self.format is None:
            from transformers import AutoConfig
            mt = getattr(AutoConfig.from_pretrained(self.config["model_name"]), "model_type", "")
            self.format = formats.pick_format(self.config, mt)
        return self.format

    def _unsloth(self, native: bool):
        if not backend.torch_unsloth(self.config):
            return None
        try:
            import unsloth
            return unsloth.FastModel if native else unsloth.FastLanguageModel
        except Exception as exc:  # ImportError, or unsloth refusing the machine
            logger.info("unsloth not used: %s", exc)
            return None

    def load_model(self):
        from praisonai_train.train.llm.model_compat import passthrough_kwargs
        cfg, fmt = self.config, self._format()
        name = getattr(fmt, "model_path", str)(cfg["model_name"])  # Spark: <repo>/LLM
        try:
            import transformers
        except ImportError as exc:
            raise RuntimeError(f"transformers is needed: {INSTALL_HINT}") from exc
        auto = transformers.CsmForConditionalGeneration if fmt.native else transformers.AutoModelForCausalLM
        fast = self._fast = self._unsloth(fmt.native)
        if fast is not None:
            kw = {"model_name": name, "max_seq_length": int(cfg["max_seq_length"]),
                  "load_in_4bit": bool(cfg["load_in_4bit"]),
                  "full_finetuning": common.full_finetuning(cfg)}
            if fmt.native:
                kw["auto_model"] = auto
            kw.update(passthrough_kwargs(cfg, fast.from_pretrained, "model_kwargs", kw))
            model, tok = fast.from_pretrained(**kw)
        else:
            model = auto.from_pretrained(name, **(cfg.get("model_kwargs") or {}))
            loader = transformers.AutoProcessor if fmt.native else transformers.AutoTokenizer
            tok = loader.from_pretrained(name)
        if int(cfg.get("lora_r") or 0):
            model = self._add_lora(model, fast, fmt)
        self.model, self.tokenizer = model, tok
        self.codec = formats.make_codec(fmt.codec, cfg) if fmt.codec else None
        return model

    def _add_lora(self, model, fast, fmt):
        kw = common.lora_kwargs(self.config)
        kw.setdefault("target_modules", list(fmt.lora_targets))
        if fast is not None:
            return fast.get_peft_model(model, random_state=int(self.config["seed"]),
                                       use_gradient_checkpointing="unsloth", **kw)
        from peft import LoraConfig, get_peft_model
        task = None if fmt.native else "CAUSAL_LM"
        return get_peft_model(model, LoraConfig(task_type=task, **kw))

    def _context(self) -> formats.TTSContext:
        tok = self.tokenizer
        rate = self.codec.sample_rate if self.codec else \
            int(getattr(getattr(tok, "feature_extractor", None), "sampling_rate", 24000))
        return formats.TTSContext(tok, self.codec, rate, bool(self.config["train_on_text"]))

    def _pad_id(self) -> int:
        tok = getattr(self.tokenizer, "tokenizer", self.tokenizer)
        pad = getattr(tok, "pad_token_id", None)
        return int(pad if pad is not None else (getattr(tok, "eos_token_id", None) or 0))

    # -- data -------------------------------------------------------------
    def load_dataset(self):
        cfg = self.config
        if self.model is None:
            self.load_model()
        train, held = common.load_raw_splits(cfg)
        roles = resolve_columns(train.column_names, cfg)

        def undecoded(ds):  # read the bytes ourselves, no decoder needed
            feature = getattr(ds, "features", {}).get(roles["audio"])
            if type(feature).__name__ == "Audio":
                from datasets import Audio
                ds = ds.cast_column(roles["audio"], Audio(decode=False))
            return ds

        train = undecoded(train)
        held = undecoded(held) if held is not None else None
        ctx = self._context()
        self.skipped = 0
        train_ex = self._encode(train, roles, ctx)
        eval_ex = self._encode(held, roles, ctx) if held is not None else None
        if held is not None:
            self.eval_rows = [(r[roles["text"]], r.get(roles.get("speaker", ""))) for r in held]
        if self.skipped:
            logger.warning("tts: %d clips skipped (longer than max_audio_seconds or "
                           "max_seq_length).", self.skipped)
        return train_ex, eval_ex

    def _encode(self, rows, roles, ctx) -> List[dict]:
        cfg, fmt = self.config, self._format()
        path = common.local_dataset_path(cfg)
        audio_dir = cfg.get("audio_dir") or (
            os.path.dirname(os.path.abspath(path)) if path and os.path.isfile(path) else None)
        max_samples = float(cfg["max_audio_seconds"]) * ctx.sample_rate
        out = []
        for row in rows:
            wav = formats.load_waveform(row[roles["audio"]], ctx.sample_rate, audio_dir)
            ex = None
            if len(wav) <= max_samples:
                ex = fmt.build(ctx, str(row[roles["text"]]), row.get(roles.get("speaker", "")), wav)
            if ex is None or len(ex["input_ids"]) > int(cfg["max_seq_length"]):
                self.skipped += 1
                continue
            out.append(ex)
        return out

    # -- eval -------------------------------------------------------------
    @staticmethod
    def load_asr(model_name: str, device: Optional[str] = None):
        """``fn({"raw": wav, "sampling_rate": sr}) -> {"text": ...}`` for the eval.

        Speech is resampled to the ASR model's rate here (scipy), so the
        transformers pipeline never needs torchaudio to do it."""
        from transformers import pipeline
        asr = pipeline("automatic-speech-recognition", model=model_name, device=device)
        rate = int(getattr(getattr(asr, "feature_extractor", None), "sampling_rate", 0) or 16000)

        def transcribe(audio):
            wav = formats.load_waveform({"array": audio["raw"], "sampling_rate": audio["sampling_rate"]},
                                        rate)
            return asr({"raw": wav, "sampling_rate": rate})

        return transcribe

    @staticmethod
    def save_clips(folder: str, sample_rate: int, clips: Sequence[tuple]) -> None:
        """Write ``(text, transcript, wav)`` clips as 16-bit wavs + ``index.json``."""
        import json
        import wave
        import numpy as np
        os.makedirs(folder, exist_ok=True)
        index = []
        for i, (text, heard, wav) in enumerate(clips):
            name = f"{i:03d}.wav"
            pcm = (np.clip(np.asarray(wav, dtype="float32"), -1, 1) * 32767).astype("<i2")
            with wave.open(os.path.join(folder, name), "wb") as fh:
                fh.setnchannels(1)
                fh.setsampwidth(2)
                fh.setframerate(int(sample_rate))
                fh.writeframes(pcm.tobytes())
            cer = intelligibility([heard], [text])["asr_cer"]
            index.append({"file": name, "text": text, "transcript": heard, "cer": cer})
        with open(os.path.join(folder, "index.json"), "w") as fh:
            json.dump(index, fh, indent=2)

    def _speak_and_transcribe(self, side: str = "base") -> Dict[str, float]:
        cfg = self.config
        if self._asr is None:
            self._asr = self.load_asr(cfg["eval_asr_model"], formats.codec_device(cfg))
        ctx, fmt, model = self._context(), self._format(), self.model
        gen = {"max_new_tokens": int(cfg["eval_max_new_tokens"]), **(cfg.get("eval_generate_kwargs") or {})}
        if self._fast is not None:
            self._fast.for_inference(model)
        try:
            model.eval()
            rows = self.eval_rows[: int(cfg["eval_asr_samples"])]
            preds, clips = [], []
            for text, speaker in rows:
                wav = fmt.synthesize(ctx, model, str(text), speaker, **gen)
                heard = self._asr({"raw": wav, "sampling_rate": ctx.sample_rate}) if len(wav) else {"text": ""}
                preds.append(heard["text"])
                clips.append((str(text), heard["text"], wav))
        finally:
            if self._fast is not None:
                self._fast.for_training(model)
        self.save_clips(os.path.join(common.output_dir(cfg), "eval_audio", side), ctx.sample_rate, clips)
        return intelligibility(preds, [str(t) for t, _ in rows])

    def evaluate(self, trainer, eval_ex) -> Dict[str, float]:
        scores = {"eval_loss": float(trainer.evaluate(eval_ex)["eval_loss"])}
        if self.config.get("eval_asr_model") and self.eval_rows:
            trained = self.timeline is not None and self.timeline.done("train")
            scores.update(self._speak_and_transcribe("tuned" if trained else "base"))
        return scores

    # -- run --------------------------------------------------------------
    def training_args(self):
        from transformers import TrainingArguments
        from praisonai_train.train.llm.model_compat import warmup_kwargs
        cfg = self.config
        kw = dict(num_train_epochs=float(cfg["num_train_epochs"]),
                  max_steps=int(cfg.get("max_steps") or -1),
                  per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
                  per_device_eval_batch_size=int(cfg["per_device_train_batch_size"]),
                  gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]),
                  learning_rate=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]),
                  lr_scheduler_type=cfg["lr_scheduler_type"], seed=int(cfg["seed"]),
                  logging_steps=int(cfg.get("logging_steps") or 10),
                  report_to="none", remove_unused_columns=False,
                  **common.checkpoint_args(self.timeline or common.open_timeline(cfg), cfg))
        kw.update(warmup_kwargs(TrainingArguments, cfg.get("warmup_ratio")))
        kw.update(cfg.get("training_kwargs") or {})
        return TrainingArguments(**kw)

    def train(self):
        from transformers import Trainer
        cfg = self.config
        self.timeline = tl = common.open_timeline(cfg)
        if tl.finished:
            return common.finish(tl, cfg)
        if self.model is None:
            self.load_model()
        train_ex, eval_ex = self.load_dataset()
        if not train_ex:
            raise ValueError("No training examples left: every clip was longer than "
                             "max_audio_seconds or max_seq_length.")
        trainer = Trainer(model=self.model, args=self.training_args(), train_dataset=train_ex,
                          data_collator=functools.partial(formats.collate, pad_id=self._pad_id()))
        report = {"model": cfg["model_name"], "format": self._format().family,
                  "train_rows": len(train_ex), "eval_rows": len(eval_ex or []),
                  "skipped": self.skipped}

        def save(out):
            self.model.save_pretrained(out)
            self.tokenizer.save_pretrained(out)

        return common.run_stages(
            tl, cfg, report, fit=lambda: common.fit(trainer, tl), save=save,
            evaluate=(lambda: self.evaluate(trainer, eval_ex)) if eval_ex else None,
            metrics=("loss", "cer", "wer"))


main = cli(TTSTrainer, "Fine-tune a text-to-speech model")


if __name__ == "__main__":
    main()
