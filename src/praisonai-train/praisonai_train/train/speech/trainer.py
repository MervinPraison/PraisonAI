"""Fine-tune a speech-to-text model (``task: speech``).

Whisper first, and any model ``AutoModelForSpeechSeq2Seq`` loads (with its
``AutoProcessor``). The model loads through unsloth's ``FastModel`` when it is
installed, otherwise through plain transformers; LoRA (``lora_r``) is optional
either way, on every Linear layer except the output head unless
``lora_target_modules`` names them (Whisper's usual pick: q_proj, v_proj).

Data: one audio column and one text column, found by name (below) or set with
``audio_column`` / ``text_column``. ``dataset`` is a hub id, a local
json/jsonl/csv/parquet file whose audio column holds file paths (relative to
that file), or a folder of audio files with a ``metadata.csv``/``.jsonl``
(datasets ``audiofolder``). Audio is decoded and resampled to the model's
feature-extractor rate.

Every run transcribes the same held-out clips with the base model and the
tuned one (real ``generate``, same settings) and saves both scores in
``eval.json`` next to the model: ``wer`` and ``cer`` (lower is better), on
normalised text (lower-case, no punctuation).

Config keys (defaults in ``DEFAULTS``):

* ``model_name`` (or ``model``), ``dataset``: required.
* ``language``: e.g. ``english`` or ``en``; Whisper's prefix and generate
  language (None: Whisper detects it).
* ``whisper_task``: ``transcribe`` or ``translate`` (to English). Named so
  because the top-level ``task`` key picks this trainer.
* ``audio_column``, ``text_column``: override the column aliases.
* ``max_audio_seconds``: longer clips are dropped (Whisper hears 30 s).
* ``max_label_length``: transcript tokens kept (also capped by the model).
* ``eval_size``, ``max_eval_samples``, ``eval_batch_size``: held-out clips.
  ``eval_dataset`` (a hub id, ``{name, split}`` or a local file) evaluates on
  that set instead, e.g. a benchmark's test split.
* ``generation_max_length``, ``num_beams``: generation for both evals.
* ``lora_r``, ``lora_alpha``, ``lora_dropout``, ``lora_target_modules``,
  ``peft_kwargs``: LoRA (off when ``lora_r`` is unset).
* ``per_device_train_batch_size``, ``num_train_epochs``, ``max_steps``,
  ``learning_rate``, ``warmup_ratio``, ``seed``, ``logging_steps``,
  ``training_kwargs`` (any Seq2SeqTrainingArguments field).
* ``use_unsloth`` (False forces transformers), ``model_kwargs`` (to
  ``from_pretrained``), ``max_samples``, ``output_dir``,
  ``final_model_dir``, ``hf_model_name`` / ``push_to_hub``.

Heavy imports happen inside functions: importing this module needs only yaml.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Mapping, Optional, Sequence

from praisonai_train.train import _st_common as common, backend
from praisonai_train.train._audio import load_waveform
from praisonai_train.train import eval_metrics
from praisonai_train.train.tasks import cli

logger = logging.getLogger(__name__)

INSTALL_HINT = "pip install 'praisonai-train[audio]'"

COLUMN_ALIASES: Dict[str, Sequence[str]] = {
    "audio": ("audio", "speech", "file", "path", "audio_path", "audio_filepath"),
    "text": ("text", "sentence", "transcription", "transcript", "normalized_text"),
}

WHISPER_TASKS = ("transcribe", "translate")

DEFAULTS = {
    "language": None,
    "whisper_task": "transcribe",
    "max_audio_seconds": 30.0,
    "max_label_length": 448,
    "per_device_train_batch_size": 8,
    "num_train_epochs": 1,
    "learning_rate": 1e-5,
    "warmup_ratio": 0.1,
    "eval_size": 0.1,
    "max_eval_samples": 200,
    "eval_batch_size": 8,
    "generation_max_length": 225,
    "num_beams": 1,
    "seed": 3407,
    "output_dir": "outputs",
}


def resolve_columns(column_names: Sequence[str],
                    config: Optional[Mapping] = None) -> Dict[str, str]:
    """Map the audio and text roles to dataset columns (both required)."""
    return common.resolve_roles(
        column_names, COLUMN_ALIASES, ("audio", "text"), config,
        hint="Name them audio/text (or path/sentence, file/transcription), or ")


def check_config(config: Mapping) -> None:
    if config.get("whisper_task") not in WHISPER_TASKS:
        raise ValueError(f"whisper_task must be one of {', '.join(WHISPER_TASKS)}.")
    if float(config["max_audio_seconds"]) <= 0:
        raise ValueError("max_audio_seconds must be above 0.")


class SpeechCollator:
    """Pads audio features and transcripts; pads in labels are -100, and a
    decoder start token every row begins with is dropped (the model adds it).
    Features are cast to ``dtype`` (the model's: unsloth loads Whisper in bf16)."""

    def __init__(self, processor, input_name: str, decoder_start_token_id=None, dtype=None):
        self.processor, self.input_name = processor, input_name
        self.start, self.dtype = decoder_start_token_id, dtype

    def __call__(self, features):
        batch = self.processor.feature_extractor.pad(
            [{self.input_name: f[self.input_name]} for f in features], return_tensors="pt")
        if self.dtype is not None and batch[self.input_name].is_floating_point():
            batch[self.input_name] = batch[self.input_name].to(self.dtype)
        labels = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        if self.start is not None and ids.shape[1] and bool((ids[:, 0] == self.start).all()):
            ids = ids[:, 1:]
        batch["labels"] = ids
        return batch


class SpeechTrainer:
    """Reads the same config.yaml as the LLM trainer, with ``task: speech``."""

    def __init__(self, config_path: str = "config.yaml", config: Optional[Mapping] = None):
        self.config = common.read_config(config_path, config, DEFAULTS, "a speech-to-text")
        check_config(self.config)
        self.model = self.processor = None
        self._unsloth = False

    # -- model ------------------------------------------------------------
    def _use_unsloth(self) -> bool:
        if not backend.torch_unsloth(self.config):
            return False
        try:
            from unsloth import FastModel  # noqa: F401
            return True
        except Exception as exc:  # ImportError, or unsloth refusing the device
            logger.info("unsloth FastModel not used: %s", exc)
            return False

    def load_model(self):
        cfg = self.config
        lang, task = cfg.get("language"), cfg["whisper_task"]
        try:
            import transformers
            from transformers import AutoConfig, AutoModelForSpeechSeq2Seq, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(f"transformers is needed: {INSTALL_HINT}") from exc
        self._unsloth = self._use_unsloth()
        if self._unsloth:
            from unsloth import FastModel
            from praisonai_train.train.llm.model_compat import passthrough_kwargs
            whisper = AutoConfig.from_pretrained(cfg["model_name"]).model_type == "whisper"
            kw = {"model_name": cfg["model_name"], "load_in_4bit": False,
                  "auto_model": (transformers.WhisperForConditionalGeneration if whisper
                                 else AutoModelForSpeechSeq2Seq),
                  "whisper_language": lang, "whisper_task": task,
                  "full_finetuning": common.full_finetuning(cfg)}
            kw.update(passthrough_kwargs(cfg, FastModel.from_pretrained, "model_kwargs", kw))
            model, processor = FastModel.from_pretrained(**kw)
            if cfg.get("lora_r"):
                model = FastModel.get_peft_model(model, task_type=None,
                                                 **common.lora_kwargs(cfg, model))
        else:
            processor = AutoProcessor.from_pretrained(cfg["model_name"])
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                cfg["model_name"], **dict(cfg.get("model_kwargs") or {}))
            if cfg.get("lora_r"):
                try:
                    from peft import LoraConfig, get_peft_model
                except ImportError as exc:
                    raise RuntimeError(f"peft is needed for LoRA: {INSTALL_HINT}") from exc
                model = get_peft_model(model, LoraConfig(**common.lora_kwargs(cfg, model)))
        if hasattr(processor.tokenizer, "set_prefix_tokens"):  # Whisper
            processor.tokenizer.set_prefix_tokens(language=lang, task=task)
        model.generation_config.forced_decoder_ids = None  # language/task go to generate
        self.model, self.processor = model, processor
        return model

    def generate_kwargs(self) -> dict:
        cfg, gen = self.config, self.model.generation_config
        kw = {"max_new_tokens": int(cfg["generation_max_length"]),
              "num_beams": int(cfg["num_beams"])}
        if getattr(gen, "is_multilingual", False):  # Whisper; .en models take neither
            kw["task"] = cfg["whisper_task"]
            if cfg.get("language"):
                kw["language"] = cfg["language"]
        return kw

    # -- data -------------------------------------------------------------
    def load_raw(self, config: Optional[Mapping] = None):
        """Raw rows of ``config``'s ``dataset`` (default: this run's): a hub
        id, a local file, or a folder of clips (datasets ``audiofolder``)."""
        from datasets import load_dataset
        config = self.config if config is None else config
        path = common.local_dataset_path(config)
        if path and os.path.isdir(path):
            _, split = common.dataset_source(config)
            ds = load_dataset("audiofolder", data_dir=path, split=split or "train")
            if config.get("max_samples"):
                ds = ds.select(range(min(int(config["max_samples"]), len(ds))))
            return ds
        return common.load_raw_dataset(config)

    def load_raw_splits(self):
        """(train, held-out or None): ``eval_dataset`` when set, else a split."""
        ds = self.load_raw()
        if not self.config.get("eval_dataset"):
            return common.split_eval(ds, self.config)
        return ds, self.load_raw({"dataset": self.config["eval_dataset"]})

    def load_dataset(self):
        """(train, held-out) of {input features, labels, text}; held-out may be None."""
        from datasets import Audio
        cfg = self.config
        if self.processor is None:
            self.load_model()
        fe, tok = self.processor.feature_extractor, self.processor.tokenizer
        name, rate = fe.model_input_names[0], int(fe.sampling_rate)
        train, held = self.load_raw_splits()
        roles = resolve_columns(train.column_names, cfg)
        a_col, t_col = roles["audio"], roles["text"]

        def folder(conf):  # relative audio paths resolve against the data file's folder
            path = common.local_dataset_path(conf)
            return os.path.dirname(os.path.abspath(path)) if path and os.path.isfile(path) else None
        max_len = min(int(cfg["max_label_length"]),
                      int(getattr(self.model.config, "max_target_positions", 10 ** 6)))

        def prepare(row, base):
            wav = load_waveform(row[a_col], rate, base)
            return {name: fe(wav, sampling_rate=rate)[name][0],
                    "labels": tok(str(row[t_col])).input_ids[:max_len],
                    "text": str(row[t_col]), "seconds": len(wav) / rate}

        def process(ds, base):
            if isinstance(ds.features[a_col], Audio):
                # decoded by load_waveform (soundfile + scipy): no FFmpeg/torchcodec needed
                ds = ds.cast_column(a_col, Audio(decode=False))
            ds = ds.map(prepare, fn_kwargs={"base": base}, remove_columns=ds.column_names)
            before = len(ds)
            ds = ds.filter(lambda s: s <= float(cfg["max_audio_seconds"]),
                           input_columns="seconds")
            if len(ds) < before:
                logger.warning("Dropped %d clips longer than %ss.", before - len(ds),
                               cfg["max_audio_seconds"])
            return ds.remove_columns("seconds")

        if held is not None and cfg.get("max_eval_samples"):
            held = held.select(range(min(int(cfg["max_eval_samples"]), len(held))))
        eval_base = folder({"dataset": cfg["eval_dataset"]}) if cfg.get("eval_dataset") \
            else folder(cfg)
        return (process(train, folder(cfg)),
                process(held, eval_base) if held is not None else None)

    # -- eval -------------------------------------------------------------
    def transcribe(self, rows) -> List[str]:
        """Real generate on prepared rows, ``eval_batch_size`` at a time."""
        import torch
        model, fe = self.model, self.processor.feature_extractor
        name, size = fe.model_input_names[0], int(self.config["eval_batch_size"])
        if self._unsloth:
            from unsloth import FastModel
            FastModel.for_inference(model)
        model.eval()
        param = next(model.parameters())
        out: List[str] = []
        for i in range(0, len(rows), size):
            chunk = rows.select(range(i, min(i + size, len(rows))))
            feats = fe.pad([{name: x} for x in chunk[name]], return_tensors="pt")
            with torch.no_grad():
                ids = model.generate(**{name: feats[name].to(param.device, param.dtype)},
                                     **self.generate_kwargs())
            out += self.processor.tokenizer.batch_decode(ids, skip_special_tokens=True)
        if self._unsloth:
            FastModel.for_training(model)
        model.train()
        return [t.strip() for t in out]

    def score(self, rows) -> tuple:
        preds = self.transcribe(rows)
        return eval_metrics.error_rates(preds, rows["text"]), preds

    # -- run --------------------------------------------------------------
    def train(self):
        from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments
        from praisonai_train.train.llm.model_compat import warmup_kwargs
        cfg = self.config
        tl = common.open_timeline(cfg)
        if tl.finished:
            return common.finish(tl, cfg)
        if self.model is None:
            self.load_model()
        train_ds, eval_ds = self.load_dataset()
        report = {"model": cfg["model_name"], "train_rows": len(train_ds),
                  "eval_rows": len(eval_ds) if eval_ds is not None else 0,
                  "language": cfg.get("language"), "whisper_task": cfg["whisper_task"]}
        args = {**common.checkpoint_args(tl, cfg),
                "per_device_train_batch_size": int(cfg["per_device_train_batch_size"]),
                "num_train_epochs": float(cfg["num_train_epochs"]),
                "max_steps": int(cfg.get("max_steps") or -1),
                "learning_rate": float(cfg["learning_rate"]), "seed": int(cfg["seed"]),
                "report_to": "none", "remove_unused_columns": False,
                "label_names": ["labels"], "logging_steps": int(cfg.get("logging_steps") or 10)}
        args.update(warmup_kwargs(Seq2SeqTrainingArguments, cfg.get("warmup_ratio")))
        args.update(cfg.get("training_kwargs") or {})
        start = getattr(self.model.config, "decoder_start_token_id", None)
        trainer = Seq2SeqTrainer(
            model=self.model, args=Seq2SeqTrainingArguments(**args), train_dataset=train_ds,
            data_collator=SpeechCollator(self.processor, self.processor.feature_extractor
                                         .model_input_names[0], start,
                                         dtype=next(self.model.parameters()).dtype))

        def evaluate():  # metrics + the first predictions, for the examples
            metrics, preds = self.score(eval_ds)
            return {"metrics": metrics, "preds": list(preds[:3])}

        def finalize(rep):
            base, tuned = rep.pop("base"), rep.pop("tuned")
            rep["base"], rep["tuned"] = base["metrics"], tuned["metrics"]
            rep["examples"] = [{"reference": r, "base": b, "tuned": t} for r, b, t in
                               zip(eval_ds["text"], base["preds"], tuned["preds"])]

        def save(out):
            self.model.save_pretrained(out)
            self.processor.save_pretrained(out)

        has_eval = eval_ds is not None
        return common.run_stages(tl, cfg, report, fit=lambda: common.fit(trainer, tl),
                                 save=save, evaluate=evaluate if has_eval else None,
                                 finalize=finalize if has_eval else None,
                                 metrics=("wer", "cer"))


main = cli(SpeechTrainer, "Fine-tune a speech-to-text model")


if __name__ == "__main__":
    main()
