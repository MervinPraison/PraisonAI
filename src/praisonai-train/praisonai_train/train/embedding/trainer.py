"""Fine-tune a sentence-embedding model for retrieval (``task: embedding``).

Pairs (anchor, positive[, negative]) train with MultipleNegativesRankingLoss:
the other positives in a batch are the negatives, so a batch sampler that keeps
duplicate texts apart matters. ``matryoshka_dims`` wraps the loss so shorter
prefixes of the vector stay useful. The model loads through unsloth's
FastSentenceTransformer when it is installed, otherwise through plain
sentence-transformers; LoRA is optional either way.

Evaluation is retrieval (accuracy@1, NDCG@10, MRR@10, Recall@k), run on the
base model and on the tuned one, and saved as ``eval.json`` next to the model,
so a run says whether it helped. By default the held-out pairs are searched
among their own positives; ``eval_corpus`` (a passage file, {id, text}) gives
a realistic pool to search, and ``eval_queries`` ({query, relevant: [ids]})
gives held-out questions with every relevant passage counted.

Heavy imports happen inside functions: importing this module needs only yaml.
"""
from __future__ import annotations

import logging
from math import ceil
from typing import Dict, List, Mapping, Optional, Sequence

from praisonai_train.train import _st_common as common, backend
from praisonai_train.train.tasks import cli
from praisonai_train.train._st_common import linear_layer_names  # noqa: F401  (public here too)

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
    return common.resolve_roles(
        column_names, COLUMN_ALIASES, ("anchor", "positive"), config,
        hint="Name them anchor/positive[/negative] (or query/pos/neg, "
             "question/answer), or ")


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

    Equal passages share one corpus ID, and each distinct anchor has all of
    its known positive passages in its relevance set.
    """
    return _heldout_ir_inputs(anchors, positives, {}, prefix="d")


# Held-out retrieval eval from files: a passage pool to search, and queries
# that may each have several relevant passages (BioASQ, BEIR style).
_CORPUS_ID = ("id", "_id", "doc_id", "pid", "corpus_id")
_CORPUS_TEXT = ("text", "passage", "document", "contents", "content")
_QUERY_ID = ("id", "_id", "qid", "query_id")
_QUERY_TEXT = ("query", "question", "anchor", "text")
_QUERY_RELEVANT = ("relevant", "relevant_ids", "positive_ids", "documents", "corpus_ids")


def _read_rows(path: str) -> List[dict]:
    """Rows of a .jsonl file, or a .json list (or {"data": [...]})."""
    import json
    with open(path, encoding="utf-8") as fh:
        if str(path).lower().endswith(".jsonl"):
            return [json.loads(line) for line in fh if line.strip()]
        data = json.load(fh)
    if isinstance(data, Mapping):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    return list(data)


def _pick(row: Mapping, names: Sequence[str], what: str, path: str):
    for n in names:
        if n in row and row[n] is not None:
            return row[n]
    raise ValueError(f"{path}: a row has no {what} field (one of {', '.join(names)}). "
                     f"Fields: {', '.join(map(str, row))}")


def load_eval_corpus(path: str) -> Dict[str, str]:
    """``eval_corpus`` file → {id: text}. A ``title`` is put in front of the text."""
    corpus: Dict[str, str] = {}
    for row in _read_rows(path):
        text = str(_pick(row, _CORPUS_TEXT, "text", path))
        if row.get("title"):
            text = f"{row['title']}. {text}"
        doc_id = str(_pick(row, _CORPUS_ID, "id", path))
        if doc_id in corpus:
            raise ValueError(f"eval_corpus {path}: duplicate document id {doc_id!r}.")
        corpus[doc_id] = text
    if not corpus:
        raise ValueError(f"eval_corpus {path} has no rows.")
    return corpus


def load_eval_queries(path: str, corpus: Mapping[str, str]):
    """``eval_queries`` file → (queries, relevant_docs), every relevant id kept.

    Relevant ids not in the corpus are dropped; a query left with none is
    skipped (it cannot be scored), and both counts are logged.
    """
    queries: Dict[str, str] = {}
    relevant: Dict[str, set] = {}
    rows = _read_rows(path)
    explicit_ids: Dict[int, str] = {}
    used_ids: set[str] = set()
    for i, row in enumerate(rows):
        raw_id = next((row[n] for n in _QUERY_ID if row.get(n) is not None), None)
        if raw_id is not None:
            qid = str(raw_id)
            if qid in used_ids:
                raise ValueError(f"eval_queries {path}: duplicate query id {qid!r}.")
            explicit_ids[i] = qid
            used_ids.add(qid)

    missing = skipped = 0
    for i, row in enumerate(rows):
        ids = _pick(row, _QUERY_RELEVANT, "relevant ids", path)
        ids = [ids] if isinstance(ids, (str, int)) else list(ids)
        found = {str(x) for x in ids if str(x) in corpus}
        missing += len({str(x) for x in ids}) - len(found)
        if not found:
            skipped += 1
            continue
        qid = explicit_ids.get(i)
        if qid is None:
            qid = f"q{i}"
            while qid in used_ids:
                qid += "_"
            used_ids.add(qid)
        queries[qid] = str(_pick(row, _QUERY_TEXT, "query text", path))
        relevant[qid] = found
    if missing or skipped:
        logger.warning("eval_queries: %d relevant ids not in eval_corpus; %d queries "
                       "skipped with none left.", missing, skipped)
    if not queries:
        raise ValueError(f"eval_queries {path}: no query has a relevant id in eval_corpus.")
    return queries, relevant


def ir_eval_with_corpus(anchors: Sequence[str], positives: Sequence[str],
                        corpus: Mapping[str, str]):
    """Held-out pairs searched against a bigger passage pool.

    Each positive is matched to an equal text in ``corpus`` when there is one,
    otherwise added, so the right answer is always in the pool.
    """
    return _heldout_ir_inputs(anchors, positives, corpus, prefix="heldout")


def _heldout_ir_inputs(anchors: Sequence[str], positives: Sequence[str],
                       corpus: Mapping[str, str], *, prefix: str):
    """Group relevant passage IDs per distinct anchor text."""
    pool = dict(corpus)
    by_text = {text: doc_id for doc_id, text in pool.items()}
    by_anchor: Dict[str, str] = {}
    queries: Dict[str, str] = {}
    relevant: Dict[str, set] = {}
    for anchor, positive in zip(anchors, positives):
        cid = by_text.get(positive)
        if cid is None:
            cid = f"{prefix}{len(by_text)}"
            while cid in pool:
                cid += "_"
            pool[cid] = positive
            by_text[positive] = cid
        qid = by_anchor.get(anchor)
        if qid is None:
            qid = by_anchor[anchor] = f"q{len(by_anchor)}"
            queries[qid] = anchor
            relevant[qid] = set()
        relevant[qid].add(cid)
    return queries, pool, relevant


# The model's own prompt names (config_sentence_transformers.json "prompts")
# for each side of a pair, first match wins.
_QUERY_PROMPT_NAMES = ("query", "search_query", "question")
_DOC_PROMPT_NAMES = ("document", "passage", "corpus", "search_document", "text")
_ROLE_ALIASES = {"query": "anchor", "document": "positive", "passage": "positive"}


def resolve_prompts(config: Mapping, model_prompts: Optional[Mapping] = None,
                    columns: Sequence[str] = ("anchor", "positive", "negative")) -> Dict[str, str]:
    """Prompt text per dataset column, for training AND both evals.

    Many retrieval models expect an instruction in front of the text
    (Qwen3-Embedding's "Instruct: ...\nQuery:", EmbeddingGemma's
    "task: search result | query: "). Training or scoring without them
    under-rates the base model and overstates the gain. By default the
    model's own ``query`` prompt goes on anchors and its ``document`` prompt
    on positives/negatives. ``prompts:`` overrides per column (a prompt name
    of the model, or literal text); ``prompts: false`` turns them off.
    """
    model_prompts = dict(model_prompts or {})
    given = config.get("prompts")
    if given is None:
        given = (config.get("training_kwargs") or {}).get("prompts")
    if given is False:
        return {}
    if isinstance(given, Mapping):
        out = {}
        for role, value in given.items():
            role = _ROLE_ALIASES.get(str(role), str(role))
            text = model_prompts.get(value, value) if isinstance(value, str) else None
            if text:
                out[role] = text
        return {r: t for r, t in out.items() if r in columns}

    def first(names):
        return next((model_prompts[n] for n in names if model_prompts.get(n)), None)

    query, doc = first(_QUERY_PROMPT_NAMES), first(_DOC_PROMPT_NAMES)
    out = {"anchor": query, "positive": doc, "negative": doc}
    return {r: t for r, t in out.items() if t and r in columns}


class EmbeddingTrainer:
    """Reads the same config.yaml as the LLM trainer, with ``task: embedding``."""

    def __init__(self, config_path: str = "config.yaml", config: Optional[Mapping] = None):
        self.config = common.read_config(config_path, config, DEFAULTS, "an embedding")
        self.model = None

    # -- model ------------------------------------------------------------
    def _use_unsloth(self) -> bool:
        if not backend.torch_unsloth(self.config):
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
            except (ImportError, AttributeError, RuntimeError) as exc:
                raise common.missing_dependency("sentence_transformers", INSTALL_HINT, exc) from exc
            model = SentenceTransformer(cfg["model_name"], **extra)
            model.max_seq_length = int(cfg["max_seq_length"])
            if cfg.get("lora_r"):
                from peft import LoraConfig, TaskType
                kw = self._lora_kwargs(model)
                model.add_adapter(LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, **kw))
        self.model = model
        return model

    def _lora_kwargs(self, model=None) -> dict:
        return common.lora_kwargs(self.config, model)

    # -- data -------------------------------------------------------------
    def load_dataset(self):
        cfg = self.config
        ds = common.load_raw_dataset(cfg)
        roles = resolve_columns(ds.column_names, cfg)
        keep = [roles[r] for r in ("anchor", "positive", "negative") if r in roles]
        ds = ds.select_columns(keep).rename_columns(
            {roles[r]: r for r in roles if roles[r] != r})
        eval_size = cfg.get("eval_size")
        if cfg.get("eval_queries") or not eval_size:
            return ds, None
        anchors = list(ds["anchor"])
        distinct = list(dict.fromkeys(anchors))
        if len(distinct) == len(anchors):
            return common.split_eval(ds, cfg)

        # Fractional test_size is rounded up by Dataset.train_test_split.
        if isinstance(eval_size, float) and 0 < eval_size < 1:
            held_out_count = ceil(eval_size * len(distinct))
        else:
            held_out_count = eval_size
        if isinstance(held_out_count, int) and held_out_count >= len(distinct):
            return ds, None

        from datasets import Dataset

        # Each anchor belongs to one split, even when it has several positives.
        _, held_out = common.split_eval(Dataset.from_dict({"anchor": distinct}), cfg)
        if held_out is None:
            return ds, None
        held_out_anchors = set(held_out["anchor"])
        train_ids, eval_ids = [], []
        for idx, anchor in enumerate(anchors):
            (eval_ids if anchor in held_out_anchors else train_ids).append(idx)
        return ds.select(train_ids), ds.select(eval_ids)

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

    def eval_inputs(self, eval_ds):
        """(queries, corpus, relevant_docs) for the retrieval eval, or None.

        ``eval_queries`` + ``eval_corpus`` (files) win; ``eval_corpus`` alone
        is searched with the held-out pairs; otherwise the held-out pairs'
        own positives are the corpus (small, so scores run high).
        """
        cfg = self.config
        corpus = load_eval_corpus(cfg["eval_corpus"]) if cfg.get("eval_corpus") else None
        if cfg.get("eval_queries"):
            if corpus is None:
                raise ValueError("eval_queries needs eval_corpus (the passages its "
                                 "relevant ids point at).")
            q, rel = load_eval_queries(cfg["eval_queries"], corpus)
            return q, corpus, rel
        if eval_ds is None:
            return None
        if corpus is not None:
            return ir_eval_with_corpus(eval_ds["anchor"], eval_ds["positive"], corpus)
        return ir_eval_inputs(eval_ds["anchor"], eval_ds["positive"])

    def build_evaluator(self, eval_ds, prompts: Optional[Mapping] = None):
        inputs = self.eval_inputs(eval_ds)
        if inputs is None:
            return None
        from sentence_transformers.evaluation import InformationRetrievalEvaluator
        prompts = prompts or {}
        q, c, rel = inputs
        # Same prompts for the base and the tuned score, so the change is fair.
        return InformationRetrievalEvaluator(q, c, rel, name="eval",
                                             query_prompt=prompts.get("anchor"),
                                             corpus_prompt=prompts.get("positive"),
                                             show_progress_bar=False)

    # -- run --------------------------------------------------------------
    def train(self):
        try:
            from sentence_transformers import (
                SentenceTransformerTrainer,
                SentenceTransformerTrainingArguments,
            )
            from sentence_transformers.training_args import BatchSamplers
        except (ImportError, AttributeError, RuntimeError) as exc:
            raise common.missing_dependency("sentence_transformers", INSTALL_HINT, exc) from exc

        from praisonai_train.train.llm.model_compat import warmup_kwargs
        cfg = self.config
        tl = common.open_timeline(cfg)
        if tl.finished:
            return common.finish(tl, cfg)
        model = self.model or self.load_model()
        train_ds, eval_ds = self.load_dataset()
        prompts = resolve_prompts(cfg, getattr(model, "prompts", None),
                                  train_ds.column_names)
        evaluator = self.build_evaluator(eval_ds, prompts)
        report = {"model": cfg["model_name"], "train_rows": len(train_ds),
                  "eval_rows": len(eval_ds) if eval_ds is not None else 0,
                  "prompts": prompts}
        if evaluator is not None:
            report["eval_queries"] = len(evaluator.queries)
            report["eval_corpus"] = len(evaluator.corpus)
        if prompts:
            print("Prompts: " + ", ".join(f"{k}={v!r}" for k, v in prompts.items()))
        extra = dict(cfg.get("training_kwargs") or {})
        extra.pop("prompts", None)
        if prompts:
            extra["prompts"] = prompts
        arg_values = dict(
            num_train_epochs=float(cfg["num_train_epochs"]),
            max_steps=int(cfg.get("max_steps") or -1),
            per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
            learning_rate=float(cfg["learning_rate"]),
            **warmup_kwargs(SentenceTransformerTrainingArguments, cfg.get("warmup_ratio")),
            seed=int(cfg["seed"]),
            batch_sampler=BatchSamplers.NO_DUPLICATES,
            report_to="none",
            logging_steps=int(cfg.get("logging_steps") or 10),
            **common.checkpoint_args(tl, cfg),
        )
        arg_values.update(extra)
        args = SentenceTransformerTrainingArguments(**arg_values)
        trainer = SentenceTransformerTrainer(model=model, args=args,
                                             train_dataset=train_ds,
                                             loss=self.build_loss(model))
        return common.run_stages(
            tl, cfg, report, fit=lambda: common.fit(trainer, tl), save=model.save_pretrained,
            evaluate=(lambda: evaluator(model)) if evaluator is not None else None,
            metrics=self.REPORT_METRICS)

    REPORT_METRICS = ("accuracy@1", "ndcg@10", "mrr@10", "recall@10")

    @classmethod
    def _print_report(cls, report: Mapping) -> None:
        common.print_report(report, cls.REPORT_METRICS)


main = cli(EmbeddingTrainer, "Fine-tune an embedding model")


if __name__ == "__main__":
    main()
