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

Evaluation (CrossEncoderRerankingEvaluator: NDCG@10, MRR@10 and MAP for the
base model and the tuned one, saved as ``eval.json`` and printed base -> tuned):

* By default it reranks held-out queries: their labelled positives plus
  ``eval_negatives`` random passages. Random negatives are easy, so these
  scores run higher than a real rerank.
* ``eval_queries`` ({query, relevant: [ids]}) + ``eval_corpus`` ({id, text}),
  the same files as ``task: embedding``, + ``eval_retriever`` (an embedding
  model) give a real rerank: the retriever's top ``eval_top_k`` passages of
  the corpus per query are reranked, every relevant id counts, and a relevant
  passage the retriever missed counts as a miss. The retriever's own ranking
  is reported too (``*_base`` keys). Training then uses every row.

Heavy imports happen inside functions: importing this module needs only yaml.
"""
from __future__ import annotations

import logging
import math
import random
from typing import Dict, List, Mapping, Optional, Sequence

from praisonai_train.train import _st_common as common
from praisonai_train.train.tasks import cli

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
    "eval_top_k": 20,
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


def retrieved_samples(cfg: Mapping) -> List[Dict]:
    """``eval_queries`` + ``eval_corpus``: each query's top ``eval_top_k`` corpus
    passages by ``eval_retriever`` (ranked), with every relevant passage."""
    from praisonai_train.train.embedding.trainer import load_eval_corpus, load_eval_queries
    if not (cfg.get("eval_corpus") and cfg.get("eval_retriever")):
        raise ValueError("eval_queries needs eval_corpus (the passages its relevant ids "
                         "name) and eval_retriever (an embedding model that picks each "
                         "query's top eval_top_k passages to rerank).")
    corpus = load_eval_corpus(cfg["eval_corpus"])
    queries, relevant = load_eval_queries(cfg["eval_queries"], corpus)
    top_k = int(cfg["eval_top_k"])
    if top_k < 1:
        raise ValueError(f"eval_top_k must be 1 or more (got {top_k}).")
    try:
        from sentence_transformers import SentenceTransformer, util
    except (ImportError, AttributeError, RuntimeError) as exc:
        raise common.missing_dependency("sentence_transformers", INSTALL_HINT, exc) from exc
    retriever = SentenceTransformer(cfg["eval_retriever"])
    ids, qids = list(corpus), list(queries)
    hits = util.semantic_search(
        retriever.encode([queries[q] for q in qids], convert_to_tensor=True),
        retriever.encode([corpus[i] for i in ids], convert_to_tensor=True),
        top_k=min(top_k, len(ids)))
    return [{"query": queries[q],
             "positive": [corpus[i] for i in sorted(relevant[q])],
             "documents": [corpus[ids[h["corpus_id"]]] for h in found]}
            for q, found in zip(qids, hits)]


def single_device(args):
    """Keep the Trainer off DataParallel: train on one GPU.

    With several visible GPUs (no torchrun/DDP) transformers wraps the model in
    DataParallel, and the cross-encoder losses read ``model.device`` and
    ``model.tokenizer``, which the wrapper does not have (AttributeError on the
    first step). DDP launches already have one GPU per process.
    """
    n_gpu = int(getattr(args, "n_gpu", 1) or 1)
    if n_gpu > 1 and hasattr(args, "_n_gpu"):
        logger.warning("%d GPUs visible: the reranker trains on one (cross-encoder "
                       "losses do not support DataParallel). Launch with torchrun "
                       "for multi-GPU training.", n_gpu)
        args._n_gpu = 1
    return args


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
        except (ImportError, AttributeError, RuntimeError) as exc:
            raise common.missing_dependency("sentence_transformers", INSTALL_HINT, exc) from exc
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
        if cfg.get("eval_queries"):  # evaluated from the files: train on every row
            pass
        elif cfg.get("eval_size"):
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
        if cfg.get("eval_queries"):
            return Dataset.from_list(training_rows), retrieved_samples(cfg)
        samples = eval_samples(eval_raw, cfg["eval_negatives"], seed, loss=loss)
        # Queries with only positives score perfectly without testing the ranking.
        samples = [sample for sample in samples if sample["negative"]]
        if samples:
            logger.warning(
                "Reranker eval: each held-out query's labelled positives against %d random "
                "passages. Random negatives are easy (and may be unlabelled relevant "
                "passages), so this is not a real rerank score: set eval_queries + "
                "eval_corpus + eval_retriever for one.", cfg["eval_negatives"])
            if any(len(sample["positive"]) > 1 for sample in samples):
                logger.warning("Reranker eval: queries have several relevant passages; "
                               "relevant ones left unlabelled count as negatives.")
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
        # Retrieved lists: a positive the retriever missed stays a miss.
        ranked = "documents" in samples[0]
        return CrossEncoderRerankingEvaluator(samples, at_k=10, name="eval",
                                              always_rerank_positives=not ranked,
                                              show_progress_bar=False, write_csv=False)

    # -- run --------------------------------------------------------------
    def train(self):
        from praisonai_train.train.llm.model_compat import warmup_kwargs

        try:
            from sentence_transformers.cross_encoder import (CrossEncoderTrainer,
                                                             CrossEncoderTrainingArguments)
        except (ImportError, AttributeError, RuntimeError) as exc:
            raise common.missing_dependency("sentence_transformers", INSTALL_HINT, exc) from exc
        cfg = self.config
        tl = common.open_timeline(cfg)
        if tl.finished:
            return common.finish(tl, cfg)
        train_ds, samples = self.load_dataset()
        model = self.model or self.load_model()
        evaluator = self.build_evaluator(samples)
        report = {"model": cfg["model_name"], "loss": cfg["loss"],
                  "train_rows": len(train_ds),
                  "eval_queries": len(samples) if samples else 0}
        args = CrossEncoderTrainingArguments(
            num_train_epochs=float(cfg["num_train_epochs"]),
            max_steps=int(cfg.get("max_steps") or -1),
            per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
            learning_rate=float(cfg["learning_rate"]),
            **warmup_kwargs(CrossEncoderTrainingArguments, cfg.get("warmup_ratio")),
            seed=int(cfg["seed"]),
            report_to="none",
            logging_steps=int(cfg.get("logging_steps") or 10),
            **{**common.checkpoint_args(tl, cfg), **dict(cfg.get("training_kwargs") or {})},
        )
        single_device(args)
        trainer = CrossEncoderTrainer(model=model, args=args, train_dataset=train_ds,
                                      loss=self.build_loss(model))
        return common.run_stages(
            tl, cfg, report, fit=lambda: common.fit(trainer, tl), save=model.save_pretrained,
            evaluate=(lambda: evaluator(model)) if evaluator is not None else None,
            metrics=("ndcg@10", "mrr@10", "map"))


main = cli(RerankerTrainer, "Fine-tune a reranker (cross-encoder)")


if __name__ == "__main__":
    main()
