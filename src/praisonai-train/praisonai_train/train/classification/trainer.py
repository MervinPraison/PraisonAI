"""Fine-tune a text classifier (``task: classification``).

One row per example: a text, an optional second text (text-pair tasks such as
NLI or duplicate detection) and a label. Columns are found by alias, or named
with ``text_column`` / ``text_pair_column`` / ``label_column``:

* text: ``text, sentence, input, prompt, sentence1, content``
* text_pair: ``text_pair, sentence2, hypothesis``
* label: ``label, labels, class, category``

Labels may be strings or numbers; the classes are the sorted distinct values
(``labels:`` gives the names and their order instead) and are saved in the
model's config as ``id2label`` / ``label2id``. With ``multi_label: true`` each
label is a list of class names, or a multi-hot list of 0/1 of the same length
on every row; training uses BCE (``problem_type: multi_label_classification``)
and a class is predicted when its sigmoid is at least ``threshold``.

The model loads as ``AutoModelForSequenceClassification`` (BERT, ModernBERT,
DeBERTa, or a decoder LLM with a new ``score`` head; a missing pad token is set
to EOS). unsloth's ``FastModel`` is used for that when it is installed
(``use_unsloth: false`` turns it off). unsloth's ``FastDecisionModel`` is not
used: it trains Decision-API models (state + named choice/score questions with
options in the prompt), not a fixed label set. LoRA is optional (``lora_r``);
the classification head is new, so it is trained in full beside the adapters.
The saved model is merged (``save_method: lora`` keeps only the adapter).

Evaluation runs on the held-out rows with the base model (its head is random,
so it scores near chance: reported anyway, so the gain is explicit) and with
the tuned one: accuracy, macro/micro F1, macro precision/recall and per-class
scores, saved as ``eval.json`` and printed base -> tuned.

Config keys (defaults in ``DEFAULTS``): model_name, dataset, max_samples,
text_column, text_pair_column, label_column, labels, multi_label, threshold,
max_seq_length, per_device_train_batch_size, eval_batch_size, num_train_epochs,
max_steps, learning_rate, warmup_ratio, weight_decay, eval_size, seed,
output_dir, final_model_dir, logging_steps, lora_r, lora_alpha, lora_dropout,
lora_target_modules, peft_kwargs, load_in_4bit, use_unsloth, save_method,
model_kwargs, training_kwargs, hf_model_name / push_to_hub.

Heavy imports happen inside functions: importing this module needs only yaml.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from praisonai_train.train import _st_common as common, backend
from praisonai_train.train.eval_metrics import classification_metrics
from praisonai_train.train.tasks import cli

logger = logging.getLogger(__name__)

INSTALL_HINT = "pip install 'praisonai-train[classification]'"

COLUMN_ALIASES: Dict[str, Sequence[str]] = {
    "text": ("text", "sentence", "input", "prompt", "sentence1", "content"),
    "text_pair": ("text_pair", "sentence2", "hypothesis"),
    "label": ("label", "labels", "class", "category"),
}

DEFAULTS = {
    "max_seq_length": 512,
    "per_device_train_batch_size": 16,
    "eval_batch_size": 32,
    "num_train_epochs": 3,
    "learning_rate": 5e-5,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "eval_size": 0.1,
    "seed": 3407,
    "output_dir": "outputs",
    "multi_label": False,
    "threshold": 0.5,
    "save_method": "merged",
    "load_in_4bit": False,
}


def resolve_columns(column_names: Sequence[str],
                    config: Optional[Mapping] = None) -> Dict[str, str]:
    """Map text, text_pair and label to dataset columns (text and label required)."""
    return common.resolve_roles(
        column_names, COLUMN_ALIASES, ("text", "label"), config,
        hint="Name them text[/text_pair]/label (or sentence/class, ...), or ")


def _is_multi_hot(values: Sequence[Any]) -> bool:
    lengths = {len(v) for v in values if isinstance(v, (list, tuple))}
    return (len(lengths) == 1 and lengths != {1} and all(
        isinstance(v, (list, tuple)) and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and x in (0, 1) for x in v)
        for v in values))


def _sorted_names(values) -> List[str]:
    distinct = set(values)
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in distinct)
    return [str(v) for v in sorted(distinct, key=(None if numeric else str))]


def label_names(values: Sequence[Any], multi_label: bool = False,
                given: Optional[Sequence[Any]] = None) -> List[str]:
    """Class names in id order: ``given`` (the ``labels`` key) or the sorted
    distinct labels (numbers sorted as numbers)."""
    if any(v is None for v in values):
        raise ValueError(f"Row {[v is None for v in values].index(True) + 1} has no label.")
    if given:
        names = [str(g) for g in given]
        if len(set(names)) != len(names):
            raise ValueError("labels has a duplicate name.")
        return names
    if multi_label:
        if _is_multi_hot(values):
            return [str(i) for i in range(len(values[0]))]
        flat = [x for v in values for x in (v if isinstance(v, (list, tuple)) else [v])]
        return _sorted_names(flat)
    if any(isinstance(v, (list, tuple, dict)) for v in values):
        raise ValueError("A label is a list: set multi_label: true for multi-label data.")
    return _sorted_names(values)


def encode_labels(values: Sequence[Any], names: Sequence[str], multi_label: bool = False):
    """Ids (single-label) or float multi-hot rows (multi-label) for ``values``."""
    ids = {n: i for i, n in enumerate(names)}

    def one(v, row):
        if str(v) not in ids:
            raise ValueError(f"Row {row}: label {v!r} is not one of the labels "
                             f"({', '.join(names)}).")
        return ids[str(v)]

    if not multi_label:
        return [one(v, r) for r, v in enumerate(values, 1)]
    if _is_multi_hot(values):
        if len(values[0]) != len(names):
            raise ValueError(f"Multi-hot labels have {len(values[0])} positions for "
                             f"{len(names)} labels.")
        return [[float(x) for x in v] for v in values]
    out = []
    for r, v in enumerate(values, 1):
        hot = [0.0] * len(names)
        for x in (v if isinstance(v, (list, tuple)) else [v]):
            hot[one(x, r)] = 1.0
        out.append(hot)
    return out


def decode(logits: Sequence[Sequence[float]], names: Sequence[str],
           multi_label: bool = False, threshold: float = 0.5) -> List[Any]:
    """Predicted class name per row, or the list of names over ``threshold``."""
    cut = math.log(threshold / (1 - threshold))  # sigmoid(x) >= threshold
    out: List[Any] = []
    for index, row in enumerate(logits, 1):
        if len(row) != len(names):
            raise ValueError(f"Logit row {index} has {len(row)} values; expected {len(names)} labels.")
        if multi_label:
            out.append([n for n, x in zip(names, row) if x >= cut])
        else:
            out.append(names[max(range(len(row)), key=row.__getitem__)])
    return out


def targets(encoded: Sequence[Any], names: Sequence[str], multi_label: bool = False):
    """The encoded labels back as names (lists of names for multi-label)."""
    if multi_label:
        return [[n for n, x in zip(names, row) if x >= 0.5] for row in encoded]
    return [names[i] for i in encoded]


class ClassificationTrainer:
    """Reads the same config.yaml as the LLM trainer, with ``task: classification``."""

    def __init__(self, config_path: str = "config.yaml", config: Optional[Mapping] = None):
        self.config = common.read_config(config_path, config, DEFAULTS, "a classification")
        self.config["multi_label"] = bool(self.config.get("multi_label"))
        if self.config["save_method"] not in ("merged", "lora"):
            raise ValueError("save_method must be merged or lora.")
        threshold = float(self.config["threshold"])
        if not 0 < threshold < 1:
            raise ValueError(f"threshold must be between 0 and 1 (got {threshold}).")
        self.config["threshold"] = threshold
        self.model = self.tokenizer = None
        self.labels: Optional[List[str]] = None

    # -- data -------------------------------------------------------------
    def load_dataset(self):
        """(train, held-out or None), columns renamed to text[, text_pair], labels."""
        cfg = self.config
        ds = common.load_raw_dataset(cfg)
        roles = resolve_columns(ds.column_names, cfg)
        ds = ds.select_columns([roles[r] for r in ("text", "text_pair", "label") if r in roles])
        values = list(ds[roles["label"]])
        self.labels = label_names(values, cfg["multi_label"], cfg.get("labels"))
        encoded = encode_labels(values, self.labels, cfg["multi_label"])
        ds = ds.remove_columns(roles["label"]).add_column("labels", encoded)
        ds = ds.rename_columns({roles[r]: r for r in ("text", "text_pair")
                                if r in roles and roles[r] != r})
        return common.split_eval(ds, cfg)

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
        if not self.labels:
            if not cfg.get("labels"):
                raise ValueError("The classes are unknown: call load_dataset first or set labels.")
            self.labels = [str(n) for n in cfg["labels"]]
        try:
            from transformers import set_seed
        except (ImportError, AttributeError, RuntimeError) as exc:
            raise common.missing_dependency("transformers", INSTALL_HINT, exc) from exc
        task = {"num_labels": len(self.labels),
                "id2label": dict(enumerate(self.labels)),
                "label2id": {n: i for i, n in enumerate(self.labels)},
                "problem_type": ("multi_label_classification" if cfg["multi_label"]
                                 else "single_label_classification")}
        set_seed(int(cfg["seed"]))  # the new head (and LoRA) start the same every run
        use_unsloth = self._use_unsloth()
        if use_unsloth:
            from unsloth import FastModel
            from praisonai_train.train.llm.model_compat import passthrough_kwargs
            kw = {"model_name": cfg["model_name"], "max_seq_length": int(cfg["max_seq_length"]),
                  "load_in_4bit": bool(cfg["load_in_4bit"]),
                  "full_finetuning": common.full_finetuning(cfg), **task}
            kw.update(passthrough_kwargs(cfg, FastModel.from_pretrained, "model_kwargs", kw))
            model, tok = FastModel.from_pretrained(**kw)
        else:
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except (ImportError, AttributeError, RuntimeError) as exc:
                raise common.missing_dependency("transformers", INSTALL_HINT, exc) from exc
            tok = AutoTokenizer.from_pretrained(cfg["model_name"])
            model = AutoModelForSequenceClassification.from_pretrained(
                cfg["model_name"], **task, **dict(cfg.get("model_kwargs") or {}))
        tok = getattr(tok, "tokenizer", tok)  # a processor: its text tokenizer
        if tok.pad_token is None:  # decoder LLMs: batches need padding
            tok.pad_token = tok.eos_token or tok.unk_token
        model.config.pad_token_id = tok.pad_token_id
        if cfg.get("lora_r"):
            from peft import LoraConfig, TaskType, get_peft_model
            kw = common.lora_kwargs(cfg, model)
            kw.setdefault("modules_to_save", common.head_modules(model) or None)
            if use_unsloth:
                from unsloth import FastModel
                model = FastModel.get_peft_model(model, task_type=TaskType.SEQ_CLS,
                                                 random_state=int(cfg["seed"]), **kw)
            else:
                model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, **kw))
        self.model, self.tokenizer = model, tok
        return model

    # -- eval -------------------------------------------------------------
    def predict_logits(self, texts: Sequence[str], pairs: Optional[Sequence[str]] = None):
        if pairs is not None and len(texts) != len(pairs):
            raise ValueError("texts and pairs must have the same number of rows.")
        import torch
        model, tok, cfg = self.model, self.tokenizer, self.config
        bs = int(cfg["eval_batch_size"])
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        out: List[List[float]] = []
        try:
            with torch.no_grad():
                for i in range(0, len(texts), bs):
                    pair_batch = list(pairs[i:i + bs]) if pairs is not None else None
                    enc = tok(list(texts[i:i + bs]), pair_batch,
                              truncation=True, max_length=int(cfg["max_seq_length"]),
                              padding=True, return_tensors="pt").to(device)
                    out.extend(model(**enc).logits.float().cpu().tolist())
        finally:
            model.train(was_training)
        return out

    def predict(self, texts: Sequence[str], pairs: Optional[Sequence[str]] = None):
        """Class name (or names, multi-label) for each text."""
        return decode(self.predict_logits(texts, pairs), self.labels,
                      self.config["multi_label"], self.config["threshold"])

    def evaluate(self, eval_ds) -> Dict[str, Any]:
        cfg = self.config
        pairs = eval_ds["text_pair"] if "text_pair" in eval_ds.column_names else None
        preds = self.predict(eval_ds["text"], pairs)
        refs = targets(eval_ds["labels"], self.labels, cfg["multi_label"])
        return classification_metrics(preds, refs, labels=self.labels)

    # -- run --------------------------------------------------------------
    def _tokenized(self, ds):
        tok, n = self.tokenizer, int(self.config["max_seq_length"])
        pair = "text_pair" in ds.column_names

        def enc(batch):
            return tok(batch["text"], batch["text_pair"] if pair else None,
                       truncation=True, max_length=n)

        return ds.map(enc, batched=True,
                      remove_columns=[c for c in ds.column_names if c != "labels"])

    def train(self):
        """Run the timeline (see ``timeline.py``): a rerun of the same config
        continues where it stopped, training from its last checkpoint."""
        try:
            from transformers import DataCollatorWithPadding, Trainer, TrainingArguments
        except (ImportError, AttributeError, RuntimeError) as exc:
            raise common.missing_dependency("transformers", INSTALL_HINT, exc) from exc
        from praisonai_train.train.llm.model_compat import accepted_params, warmup_kwargs
        cfg = self.config
        tl = common.open_timeline(cfg)
        if tl.finished:
            return common.finish(tl, cfg)
        train_ds, eval_ds = self.load_dataset()
        model = self.model or self.load_model()
        report: Dict[str, Any] = {"model": cfg["model_name"], "labels": self.labels,
                                  "multi_label": cfg["multi_label"],
                                  "train_rows": len(train_ds),
                                  "eval_rows": len(eval_ds) if eval_ds is not None else 0}
        if eval_ds is not None:
            report["base_note"] = "base head is randomly initialised (near-chance by design)"
        args = {"num_train_epochs": float(cfg["num_train_epochs"]),
                "max_steps": int(cfg.get("max_steps") or -1),
                "per_device_train_batch_size": int(cfg["per_device_train_batch_size"]),
                "learning_rate": float(cfg["learning_rate"]),
                "weight_decay": float(cfg["weight_decay"]),
                "seed": int(cfg["seed"]), "report_to": "none",
                "logging_steps": int(cfg.get("logging_steps") or 10),
                **common.checkpoint_args(tl, cfg)}
        known = accepted_params(TrainingArguments)
        args = {k: v for k, v in args.items() if k in known}
        args.update(warmup_kwargs(TrainingArguments, cfg.get("warmup_ratio")))
        args.update(cfg.get("training_kwargs") or {})
        trainer = Trainer(model=model, args=TrainingArguments(**args),
                          train_dataset=self._tokenized(train_ds),
                          data_collator=DataCollatorWithPadding(self.tokenizer))

        def save(out):
            m = self.model
            if cfg["save_method"] == "merged" and hasattr(m, "merge_and_unload") \
                    and not cfg["load_in_4bit"]:
                m = m.merge_and_unload()
            m.save_pretrained(out)
            self.tokenizer.save_pretrained(out)

        return common.run_stages(
            tl, cfg, report, fit=lambda: common.fit(trainer, tl), save=save,
            evaluate=(lambda: self.evaluate(eval_ds)) if eval_ds is not None else None,
            metrics=("accuracy", "macro_f1"))

main = cli(ClassificationTrainer, "Fine-tune a text classifier")


if __name__ == "__main__":
    main()
