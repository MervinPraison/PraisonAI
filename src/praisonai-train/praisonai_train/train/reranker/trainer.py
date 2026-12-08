"""Fine-tune a reranker (cross-encoder) for retrieval (``task: reranker``).

A cross-encoder reads a query and a passage together and gives one relevance
score, so it is used to re-order the top results of an embedding search.

Data, one row per example, columns found by alias (or ``<role>_column``):

* ``query, passage, label`` rows (label 1 relevant, 0 not; 0..1 allowed), or
* ``anchor, positive[, negative]`` pairs, as for ``task: embedding``: each
  positive becomes a row labelled 1, each negative (a string or a list) a
  row labelled 0.

``negatives_per_query`` adds that many random negatives per query, drawn from
the other rows' passages (never one already paired with that query). Supply
different labels, explicit negatives, or enable sampling for positive pairs.

Loss: ``bce`` (BinaryCrossEntropyLoss, default) on (query, passage, label)
rows; ``listnet`` or ``lambda`` train on each query's whole list instead and
accept finite, nonnegative relevance grades.
LoRA is optional (``lora_r``), with targets read from the model and the
scoring head kept trainable.

The model loads with ``CrossEncoder(model_name, num_labels=1)``: a BERT-style
reranker (bge-reranker, ms-marco-MiniLM) or any encoder (a new head is added).
Causal-LM rerankers such as Qwen3-Reranker score with the "yes"/"no" token
logits of a chat prompt; CrossEncoder would give them a new random head
instead, so they are not supported yet.

Evaluation reranks held-out queries (their positives plus negatives, with
``eval_negatives`` random ones added) with CrossEncoderRerankingEvaluator:
NDCG@10, MRR@10 and MAP for the base model and the tuned one, saved as
``eval.json`` next to the model and printed base -> tuned.

Heavy imports happen inside functions: importing this module needs only yaml.
"""
from __future__ import annotations

import argparse
import logging
import math
import random
import sys
from typing import Dict, List, Mapping, Optional, Sequence

from praisonai_train.train import _st_common as common

logger = logging.getLogger(__name__)

INSTALL_HINT = "pip install 'praisonai-train[reranker]'"

# Accepted spellings for each role, first match wins.
COLUMN_ALIASES: Dict[str, Sequence[str]] = {
    "query": ("query", "anchor", "question", "sentence1", "text1"),
    "passage": ("passage", "document", "positive", "pos", "answer",
                "sentence2", "text2"),
    "label": ("label", "labels", "score", "relevance"),
    "negative": ("negative", "neg", "hard_negative", "negatives"),
}

LOSSES = {"bce": "bce", "binary_cross_entropy": "bce",
          "listnet": "listnet", "lambda": "lambda", "lambdaloss": "lambda"}

DEFAULTS = {
    "max_seq_length": 512,
    "per_device_train_batch_size": 16,
    "num_train_epochs": 1,
    "learning_rate": 2e-5,
    "warmup_ratio": 0.1,
    "eval_size": 0.1,
    "seed": 3407,
    "output_dir": "outputs",
    "loss": "bce",
    "negatives_per_query": 0,
    "eval_negatives": 9,
}


def resolve_columns(column_names: Sequence[str],
                    config: Optional[Mapping] = None) -> Dict[str, str]:
    """Map query, passage, label and negative to dataset columns."""
    return common.resolve_roles(
        column_names, COLUMN_ALIASES, ("query", "passage"), config,
        hint="Name them query/passage[/label] (or anchor/positive[/negative], "
             "question/answer), or ")


def _as_list(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    return [v for v in value if v]


def to_labelled_rows(rows: Sequence[Mapping], negatives_per_query: int = 0,
                     seed: int = 3407, *, loss: str = "bce") -> List[Dict]:
    """(query, passage, label) rows from role-named rows.

    A row's ``label`` is kept (1.0 when there is none: a positive pair); each
    of its ``negative`` passages becomes a 0 row. Then each query gets up to
    ``negatives_per_query`` random passages from other rows, never one it is
    already paired with, as 0 rows.
    """
    out: List[Dict] = []
    seen: Dict[str, set] = {}
    expected = "a finite number between 0 and 1" if loss == "bce" else "a finite nonnegative number"
    for index, row in enumerate(rows, start=1):
        query, passage = row["query"], row["passage"]
        value = row.get("label")
        try:
            label = 1.0 if value is None else float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid label on row {index}: expected {expected}, got {value!r}.") from exc
        if not math.isfinite(label) or label < 0 or (loss == "bce" and label > 1):
            raise ValueError(f"Invalid label on row {index}: expected {expected}, got {value!r}.")
        pairs = [(passage, label)] + [(n, 0.0) for n in _as_list(row.get("negative"))]
        for text, lab in pairs:
            out.append({"query": query, "passage": text, "label": lab})
            seen.setdefault(query, set()).add(text)
    if negatives_per_query > 0:
        rng = random.Random(seed)
        pool = list(dict.fromkeys(r["passage"] for r in out))
        for query, taken in seen.items():
            candidates = [p for p in pool if p not in taken]
            for text in rng.sample(candidates, min(negatives_per_query, len(candidates))):
                out.append({"query": query, "passage": text, "label": 0.0})
    return out


def group_by_query(labelled: Sequence[Mapping]) -> List[Dict]:
    """One entry per query, in first-seen order: positives (label > 0) and negatives."""
    groups: Dict[str, Dict] = {}
    for row in labelled:
        g = groups.setdefault(row["query"], {"query": row["query"], "positive": [],
                                             "negative": []})
        g["positive" if row["label"] > 0 else "negative"].append(row["passage"])
    return list(groups.values())


def listwise_rows(labelled: Sequence[Mapping]) -> List[Dict]:
    """{query, docs, labels} per query: the input of ListNet / LambdaLoss."""
    groups: Dict[str, Dict] = {}
    for row in labelled:
        g = groups.setdefault(row["query"], {"query": row["query"], "docs": [], "labels": []})
        g["docs"].append(row["passage"])
        g["labels"].append(float(row["label"]))
    return list(groups.values())


def eval_samples(rows: Sequence[Mapping], eval_negatives: int, seed: int,
                 *, loss: str = "bce") -> List[Dict]:
    """Samples for CrossEncoderRerankingEvaluator; queries without a positive are dropped."""
    labelled = to_labelled_rows(rows, negatives_per_query=eval_negatives, seed=seed, loss=loss)
    return [g for g in group_by_query(labelled) if g["positive"]]


class RerankerTrainer:
    """Reads the same config.yaml as the LLM trainer, with ``task: reranker``."""

    def __init__(self, config_path: str = "config.yaml", config: Optional[Mapping] = None):
        self.config = common.read_config(config_path, config, DEFAULTS, "a reranker")
        loss = str(self.config.get("loss") or "bce").lower()
        if loss not in LOSSES:
            raise ValueError(f"loss '{loss}' is not supported; use one of "
                             f"{', '.join(sorted(set(LOSSES.values())))}.")
        self.config["loss"] = LOSSES[loss]
        for key in ("negatives_per_query", "eval_negatives"):
            value = int(self.config.get(key) or 0)
            if value < 0:
                raise ValueError(f"{key} must be 0 or more (got {value}).")
            self.config[key] = value
        if "qwen3-reranker" in str(self.config["model_name"]).lower():
            logger.warning("%s is a causal-LM reranker (yes/no token logits); CrossEncoder "
                           "adds a new random head to it, so it is not supported yet.",
                           self.config["model_name"])
        self.model = None

    # -- model ------------------------------------------------------------
    def load_model(self):
        cfg = self.config
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(f"sentence-transformers is needed: {INSTALL_HINT}") from exc
        model = CrossEncoder(cfg["model_name"], num_labels=1,
                             max_length=int(cfg["max_seq_length"]),
                             **dict(cfg.get("model_kwargs") or {}))
        if cfg.get("lora_r"):
            from peft import LoraConfig, TaskType
            model.add_adapter(LoraConfig(task_type=TaskType.SEQ_CLS,
                                         **self._lora_kwargs(model)))
        self.model = model
        return model

    def _lora_kwargs(self, model=None) -> dict:
        kw = common.lora_kwargs(self.config, model)
        if model is not None and "modules_to_save" not in kw:
            # The scoring head is new (or must move with the task): train it fully.
            heads = sorted({name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
                           & common.HEAD_NAMES)
            if heads:
                kw["modules_to_save"] = heads
        return kw

    # -- data -------------------------------------------------------------
    def load_dataset(self):
        """(train dataset, eval samples or None)."""
        from datasets import Dataset
        cfg = self.config
        ds = common.load_raw_dataset(cfg)
        roles = resolve_columns(ds.column_names, cfg)
        rows = [{role: row[column] for role, column in roles.items()} for row in ds]
        train_raw, eval_raw = rows, []
        if cfg.get("eval_size"):
            queries = dict.fromkeys(row["query"] for row in rows)
            _, held_out = common.split_eval(Dataset.from_dict({"query": list(queries)}), cfg)
            if held_out is not None:
                eval_queries = set(held_out["query"])
                train_raw = []
                for row in rows:
                    (eval_raw if row["query"] in eval_queries else train_raw).append(row)
        seed = int(cfg["seed"])
        loss = cfg["loss"]
        labelled = to_labelled_rows(train_raw, cfg["negatives_per_query"], seed, loss=loss)
        if loss == "bce":
            training_rows = labelled
            has_signal = any(row["label"] != labelled[0]["label"] for row in labelled)
        else:
            training_rows = [row for row in listwise_rows(labelled) if len(row["labels"]) > 1]
            has_signal = any(min(row["labels"]) < max(row["labels"]) for row in training_rows)
        if not has_signal:
            within_query = " per query" if loss != "bce" else ""
            raise ValueError(f"Reranker training requires different relevance labels{within_query}. "
                             "Supply labelled rows, explicit negatives, or set negatives_per_query.")
        samples = eval_samples(eval_raw, cfg["eval_negatives"], seed, loss=loss)
        # Queries with only positives score perfectly without testing the ranking.
        samples = [sample for sample in samples if sample["negative"]]
        return Dataset.from_list(training_rows), samples or None

    # -- loss / eval ------------------------------------------------------
    def build_loss(self, model):
        from sentence_transformers.cross_encoder import losses
        kind = self.config["loss"]
        if kind == "listnet":
            return losses.ListNetLoss(model)
        if kind == "lambda":
            return losses.LambdaLoss(model)
        return losses.BinaryCrossEntropyLoss(model)

    @staticmethod
    def build_evaluator(samples):
        if not samples:
            return None
        from sentence_transformers.cross_encoder.evaluation import (
            CrossEncoderRerankingEvaluator)
        return CrossEncoderRerankingEvaluator(samples, at_k=10, name="eval",
                                              show_progress_bar=False, write_csv=False)

    # -- run --------------------------------------------------------------
    def train(self):
        try:
            from sentence_transformers.cross_encoder import (CrossEncoderTrainer,
                                                             CrossEncoderTrainingArguments)
        except ImportError as exc:
            raise RuntimeError(f"sentence-transformers is needed: {INSTALL_HINT}") from exc
        cfg = self.config
        train_ds, samples = self.load_dataset()
        model = self.model or self.load_model()
        evaluator = self.build_evaluator(samples)
        report = {"model": cfg["model_name"], "loss": cfg["loss"],
                  "train_rows": len(train_ds),
                  "eval_queries": len(samples) if samples else 0}
        if evaluator is not None:
            report["base"] = evaluator(model)
        args = CrossEncoderTrainingArguments(
            output_dir=cfg["output_dir"],
            num_train_epochs=float(cfg["num_train_epochs"]),
            max_steps=int(cfg.get("max_steps") or -1),
            per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
            learning_rate=float(cfg["learning_rate"]),
            warmup_ratio=float(cfg["warmup_ratio"]),
            seed=int(cfg["seed"]),
            save_strategy="no",
            report_to="none",
            logging_steps=int(cfg.get("logging_steps") or 10),
            **dict(cfg.get("training_kwargs") or {}),
        )
        trainer = CrossEncoderTrainer(model=model, args=args, train_dataset=train_ds,
                                      loss=self.build_loss(model))
        trainer.train()
        if evaluator is not None:
            report["tuned"] = evaluator(model)
        out = common.output_dir(cfg)
        model.save_pretrained(out)
        common.write_report(out, report)
        common.print_report(report, ("ndcg@10", "mrr@10", "map"))
        if cfg.get("push_to_hub") is not False:
            common.push_if_asked(model, cfg)
        return report


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a reranker (cross-encoder)")
    parser.add_argument("command", choices=["train"])
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)
    try:
        RerankerTrainer(config_path=args.config).train()
    except (ValueError, RuntimeError) as exc:
        print(f"\nERROR: {exc}\n", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
