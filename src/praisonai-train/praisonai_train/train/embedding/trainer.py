"""Fine-tune a sentence-embedding model for retrieval (``task: embedding``).

Pairs (anchor, positive[, negative]) train with MultipleNegativesRankingLoss:
the other positives in a batch are the negatives, so a batch sampler that keeps
duplicate texts apart matters. ``matryoshka_dims`` wraps the loss so shorter
prefixes of the vector stay useful. The model loads through unsloth's
FastSentenceTransformer when it is installed, otherwise through plain
sentence-transformers; LoRA is optional either way.

Evaluation is retrieval on held-out pairs (NDCG@10, MRR@10, Recall@k), run on
the base model and on the tuned one, and saved as ``eval.json`` next to the
model, so a run says whether it helped.

Heavy imports happen inside functions: importing this module needs only yaml.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Dict, List, Mapping, Optional, Sequence

import yaml

logger = logging.getLogger(__name__)

INSTALL_HINT = "pip install 'praisonai-train[embedding]'"

# Accepted spellings for each role, first match wins. Data from the hub uses
# all of these (MS MARCO style query/pos/neg, QA style question/answer).
COLUMN_ALIASES: Dict[str, Sequence[str]] = {
    "anchor": ("anchor", "query", "question", "sentence1", "text1"),
    "positive": ("positive", "pos", "answer", "document", "passage",
                 "sentence2", "text2"),
    "negative": ("negative", "neg", "hard_negative"),
}

DEFAULTS = {
    "max_seq_length": 512,
    "per_device_train_batch_size": 32,
    "num_train_epochs": 1,
    "learning_rate": 2e-5,
    "warmup_ratio": 0.1,
    "eval_size": 0.1,
    "seed": 3407,
    "output_dir": "outputs",
    "pooling_mode": "mean",
}


def resolve_columns(column_names: Sequence[str],
                    config: Optional[Mapping] = None) -> Dict[str, str]:
    """Map each role (anchor, positive, negative) to a dataset column.

    ``anchor_column`` / ``positive_column`` / ``negative_column`` in the config
    win; otherwise the first alias present. Anchor and positive are required.
    """
    config = config or {}
    names = list(column_names)
    found: Dict[str, str] = {}
    for role, aliases in COLUMN_ALIASES.items():
        explicit = config.get(f"{role}_column")
        if explicit:
            if explicit not in names:
                raise ValueError(f"{role}_column '{explicit}' is not in the dataset "
                                 f"(columns: {', '.join(names)}).")
            found[role] = explicit
            continue
        for alias in aliases:
            if alias in names:
                found[role] = alias
                break
    missing = [r for r in ("anchor", "positive") if r not in found]
    if missing:
        raise ValueError(
            f"No {' or '.join(missing)} column. Name them anchor/positive[/negative] "
            f"(or query/pos/neg, question/answer), or set "
            f"{missing[0]}_column. Columns: {', '.join(names)}.")
    return found


def matryoshka_dims(config: Mapping, dimension: int) -> List[int]:
    """The ``matryoshka_dims`` list, largest first, each within the model's size."""
    dims = config.get("matryoshka_dims") or []
    if isinstance(dims, (int, str)):
        dims = [dims]
    dims = sorted({int(d) for d in dims}, reverse=True)
    bad = [d for d in dims if d <= 0 or d > dimension]
    if bad:
        raise ValueError(f"matryoshka_dims {bad} must be between 1 and the model's "
                         f"dimension ({dimension}).")
    if dims and dims[0] != dimension:
        dims.insert(0, dimension)
    return dims


def ir_eval_inputs(anchors: Sequence[str], positives: Sequence[str]):
    """queries, corpus and relevant_docs for InformationRetrievalEvaluator.

    Equal texts share one corpus id, so a duplicated passage is not counted as
    a miss for the queries that point at its twin.
    """
    corpus: Dict[str, str] = {}
    by_text: Dict[str, str] = {}
    queries: Dict[str, str] = {}
    relevant: Dict[str, set] = {}
    for i, (a, p) in enumerate(zip(anchors, positives)):
        cid = by_text.get(p)
        if cid is None:
            cid = by_text[p] = f"d{len(by_text)}"
            corpus[cid] = p
        qid = f"q{i}"
        queries[qid] = a
        relevant[qid] = {cid}
    return queries, corpus, relevant


# Linear layers that are output heads, never LoRA targets.
_HEAD_NAMES = frozenset({"lm_head", "score", "classifier"})


def linear_layer_names(model) -> List[str]:
    """Short names of the model's Linear layers: the LoRA targets for any family.

    unsloth's embedding default is BERT's names (query/key/value/dense), which
    a Qwen3/Gemma embedding model does not have, so read the model instead.
    """
    import torch

    names = {name.rsplit(".", 1)[-1] for name, mod in model.named_modules()
             if isinstance(mod, torch.nn.Linear)}
    return sorted(n for n in names - _HEAD_NAMES if not n.isdigit())


class EmbeddingTrainer:
    """Reads the same config.yaml as the LLM trainer, with ``task: embedding``."""

    def __init__(self, config_path: str = "config.yaml", config: Optional[Mapping] = None):
        if config is None:
            with open(config_path, "r") as fh:
                config = yaml.safe_load(fh) or {}
        self.config = {**DEFAULTS, **dict(config)}
        if "model" in self.config and "model_name" not in self.config:
            self.config["model_name"] = self.config["model"]
        if not self.config.get("model_name"):
            raise ValueError("Set model_name (an embedding model id or folder).")
        if not self.config.get("dataset"):
            raise ValueError("Set dataset (a hub id or a local json/jsonl/csv file).")
        self.model = None

    # -- model ------------------------------------------------------------
    def _use_unsloth(self) -> bool:
        if self.config.get("use_unsloth") is False:
            return False
        try:
            from unsloth import FastSentenceTransformer  # noqa: F401
            return True
        except Exception as exc:  # ImportError, or unsloth refusing the GPU
            logger.info("unsloth FastSentenceTransformer not used: %s", exc)
            return False

    def load_model(self):
        cfg = self.config
        extra = dict(cfg.get("model_kwargs") or {})
        if self._use_unsloth():
            from unsloth import FastSentenceTransformer
            model = FastSentenceTransformer.from_pretrained(
                model_name=cfg["model_name"],
                max_seq_length=int(cfg["max_seq_length"]),
                pooling_mode=cfg["pooling_mode"],
                **extra)
            if cfg.get("lora_r"):
                model = FastSentenceTransformer.get_peft_model(
                    model, **self._lora_kwargs(model))
        else:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(f"sentence-transformers is needed: {INSTALL_HINT}") from exc
            model = SentenceTransformer(cfg["model_name"], **extra)
            model.max_seq_length = int(cfg["max_seq_length"])
            if cfg.get("lora_r"):
                from peft import LoraConfig, TaskType
                kw = self._lora_kwargs(model)
                model.add_adapter(LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, **kw))
        self.model = model
        return model

    def _lora_kwargs(self, model=None) -> dict:
        cfg = self.config
        kw = {"r": int(cfg["lora_r"]),
              "lora_alpha": int(cfg.get("lora_alpha") or cfg["lora_r"]),
              "lora_dropout": float(cfg.get("lora_dropout") or 0.0)}
        if cfg.get("lora_target_modules"):
            kw["target_modules"] = list(cfg["lora_target_modules"])
        elif model is not None:
            kw["target_modules"] = linear_layer_names(model)
        kw.update(cfg.get("peft_kwargs") or {})
        return kw

    # -- data -------------------------------------------------------------
    def load_dataset(self):
        from datasets import load_dataset
        cfg = self.config
        src = cfg["dataset"]
        if isinstance(src, list):  # [{name: ..., split: ...}] like the LLM trainer
            src = src[0]
        name = src.get("name") if isinstance(src, Mapping) else src
        split = (src.get("split") if isinstance(src, Mapping) else None) or "train"
        ext = os.path.splitext(str(name))[1].lower()
        if os.path.isfile(str(name)) and ext in (".json", ".jsonl", ".csv", ".parquet"):
            kind = {".jsonl": "json"}.get(ext, ext.lstrip("."))
            ds = load_dataset(kind, data_files=str(name), split="train")
        else:
            ds = load_dataset(name, split=split)
        roles = resolve_columns(ds.column_names, cfg)
        keep = [roles[r] for r in ("anchor", "positive", "negative") if r in roles]
        ds = ds.select_columns(keep).rename_columns(
            {roles[r]: r for r in roles if roles[r] != r})
        if cfg.get("max_samples"):
            ds = ds.select(range(min(int(cfg["max_samples"]), len(ds))))
        size = cfg.get("eval_size") or 0
        if size and len(ds) > 1:
            parts = ds.train_test_split(test_size=size, seed=int(cfg["seed"]))
            return parts["train"], parts["test"]
        return ds, None

    # -- loss / eval ------------------------------------------------------
    def build_loss(self, model):
        from sentence_transformers import losses
        loss = losses.MultipleNegativesRankingLoss(model)
        size = getattr(model, "get_embedding_dimension", None) or \
            model.get_sentence_embedding_dimension  # renamed in sentence-transformers 6
        dims = matryoshka_dims(self.config, size())
        if dims:
            loss = losses.MatryoshkaLoss(model, loss, matryoshka_dims=dims)
        return loss

    def build_evaluator(self, eval_ds):
        if eval_ds is None:
            return None
        from sentence_transformers.evaluation import InformationRetrievalEvaluator
        q, c, rel = ir_eval_inputs(eval_ds["anchor"], eval_ds["positive"])
        return InformationRetrievalEvaluator(q, c, rel, name="eval",
                                             show_progress_bar=False)

    # -- run --------------------------------------------------------------
    def train(self):
        from sentence_transformers import (SentenceTransformerTrainer,
                                           SentenceTransformerTrainingArguments)
        from sentence_transformers.training_args import BatchSamplers
        cfg = self.config
        model = self.model or self.load_model()
        train_ds, eval_ds = self.load_dataset()
        evaluator = self.build_evaluator(eval_ds)
        report = {"model": cfg["model_name"], "train_rows": len(train_ds),
                  "eval_rows": len(eval_ds) if eval_ds is not None else 0}
        if evaluator is not None:
            report["base"] = evaluator(model)
        args = SentenceTransformerTrainingArguments(
            output_dir=cfg["output_dir"],
            num_train_epochs=float(cfg["num_train_epochs"]),
            max_steps=int(cfg.get("max_steps") or -1),
            per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
            learning_rate=float(cfg["learning_rate"]),
            warmup_ratio=float(cfg["warmup_ratio"]),
            seed=int(cfg["seed"]),
            batch_sampler=BatchSamplers.NO_DUPLICATES,
            save_strategy="no",
            report_to="none",
            logging_steps=int(cfg.get("logging_steps") or 10),
            **dict(cfg.get("training_kwargs") or {}),
        )
        trainer = SentenceTransformerTrainer(model=model, args=args,
                                             train_dataset=train_ds,
                                             loss=self.build_loss(model))
        trainer.train()
        if evaluator is not None:
            report["tuned"] = evaluator(model)
        out = cfg.get("final_model_dir") or os.path.join(cfg["output_dir"], "final")
        model.save_pretrained(out)
        with open(os.path.join(out, "eval.json"), "w") as fh:
            json.dump(report, fh, indent=2, default=float)
        self._print_report(report)
        if cfg.get("hf_model_name") or cfg.get("push_to_hub"):
            repo = cfg.get("hf_model_name") or cfg.get("hub_model_id")
            if repo:
                model.push_to_hub(repo, private=bool(cfg.get("hf_private", True)),
                                  token=cfg.get("hf_token") or None)
        return report

    @staticmethod
    def _print_report(report: Mapping) -> None:
        base, tuned = report.get("base") or {}, report.get("tuned") or {}
        for key in sorted(tuned):
            if any(m in key for m in ("ndcg@10", "mrr@10", "recall@10")):
                print(f"{key}: {base.get(key, float('nan')):.4f} -> {tuned[key]:.4f}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune an embedding model")
    parser.add_argument("command", choices=["train"])
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)
    try:
        EmbeddingTrainer(config_path=args.config).train()
    except (ValueError, RuntimeError) as exc:
        print(f"\nERROR: {exc}\n", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
