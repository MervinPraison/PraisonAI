"""Quality eval for a text fine-tune: base vs tuned on evaluation rows.

Everything here is pure (no torch, no transformers): the model is a
``generate(messages, max_new_tokens) -> str`` callable, so the same code runs
with a real model on a GPU box and with a fake one in unit tests. The CLI
(``praisonai-train eval``) loads the models and calls :func:`evaluate`.

Metrics come from ``praisonai_train.train.eval_metrics`` (shared with the
vision trainer): exact / normalised exact match, corpus and mean character
error rate, token F1 and, for JSON references, valid-JSON %, JSON exact and
per-field accuracy. This module holds only what is specific to text
fine-tunes: rows to (prompt, reference), held-out selection, the run loop and
the eval.json report. Text eval scores JSON over the JSON-reference rows of a
mixed set (``json_subset``) and pools list positions (``items.*.name``).
"""
from __future__ import annotations

import json
import logging
import math
import random

# Light at import time: trainer.py defers torch/unsloth to _lazy_import_training_deps.
from praisonai_train.train.llm.trainer import TrainModel as _TrainModel
from praisonai_train.train.llm.trainer import row_conversation
from praisonai_train.train import eval_metrics

logger = logging.getLogger(__name__)

TRUNCATE = 500


# --------------------------------------------------------------------------
# Rows -> (prompt, reference)
# --------------------------------------------------------------------------
def _text(content) -> str:
    """Turn content as text: multimodal part lists keep their text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return "" if content is None else str(content)


def split_example(row, system=None):
    """A row as ``{"messages": turns before the last assistant turn,
    "reference": that turn's text}``; None when the row has no assistant turn
    or nothing before it.

    `system` is sent first unless the row already starts with a system turn.
    """
    turns = row_conversation(row)
    last = max((i for i, t in enumerate(turns) if t.get("role") == "assistant"), default=None)
    if last is None or last == 0:
        return None
    prompt = [{"role": t["role"], "content": _text(t.get("content"))} for t in turns[:last]]
    if system and prompt[0]["role"] != "system":
        prompt.insert(0, {"role": "system", "content": system})
    return {"messages": prompt, "reference": _text(turns[last].get("content"))}


# --------------------------------------------------------------------------
# Held-out selection
# --------------------------------------------------------------------------
def _permutation(n, seed):
    """numpy's default_rng(seed).permutation(n): what datasets' shuffle and
    train_test_split use, so rows line up with the training run's split."""
    import numpy as np
    return [int(i) for i in np.random.default_rng(seed).permutation(n)]


def heldout_indices(n, test_size, seed):
    """The row indices `Dataset.train_test_split(test_size, seed=seed)` puts
    in "test", in that order (a float is a fraction, an int a count)."""
    if isinstance(test_size, float):
        n_test = math.ceil(test_size * n)
    else:
        n_test = int(test_size)
    if not 0 < n_test < n:
        raise ValueError(f"val_split_ratio {test_size!r} leaves no held-out or no "
                         f"training rows out of {n}.")
    return _permutation(n, seed)[:n_test]


def select_rows(rows, n, *, val_split_ratio=None, seed=3407, sample=False, tail=True):
    """Pick up to `n` evaluation rows; returns (rows, how they were chosen).

    * `val_split_ratio`: candidate validation rows split with the given seed.
    * `sample`: a seeded random sample, in dataset order.
    * otherwise the last `n` rows (`tail`) or the first `n`.
    """
    total = len(rows)
    if val_split_ratio:
        idx = heldout_indices(total, val_split_ratio, seed)[:n]
        how = f"candidate validation split (val_split_ratio={val_split_ratio}, seed={seed})"
    elif sample:
        idx = sorted(random.Random(seed).sample(range(total), min(n, total)))
        how = f"seeded sample (seed={seed})"
    elif tail:
        idx = list(range(max(total - n, 0), total))
        how = f"last {len(idx)} rows"
    else:
        idx = list(range(min(n, total)))
        how = f"first {len(idx)} rows"
    return [rows[i] for i in idx], how


# --------------------------------------------------------------------------
# Loading rows the way training does
# --------------------------------------------------------------------------
_ROW_FIELDS = frozenset({"messages", "conversations", "instruction", "prompt", "text"})


def read_rows(name, *, data_files=None, split="train", fmt=None, limit=None, _row_fields=_ROW_FIELDS):
    """Rows of a local JSON / JSONL file (read directly) or anything
    `datasets.load_dataset` takes (hub name, csv, parquet...). Cap Python rows when requested."""
    import os
    from itertools import chain, islice

    local = data_files is None and os.path.isfile(str(name))
    ext = str(name).rsplit(".", 1)[-1].lower() if local else ""
    if local and ext in ("jsonl", "json") and fmt in (None, "json"):
        with open(name, encoding="utf-8") as fh:
            if ext == "jsonl":
                if limit == 0:
                    return []
                lines = (line for line in fh if line.strip())
                first = next(lines, None)
                if first is None:
                    return []
                if first.lstrip().startswith("["):
                    # Keep supporting a JSON array saved with a .jsonl suffix.
                    return list(islice(json.loads(first + fh.read()), limit))
                return [json.loads(line) for line in islice(chain((first,), lines), limit)]
            text = fh.read()
        stripped = text.lstrip()
        if stripped.startswith("["):
            return list(islice(json.loads(text), limit))
        if stripped.startswith("{"):
            try:
                body = json.loads(text)
            except ValueError:
                body = None   # not one object: JSON Lines in a .json file
            if isinstance(body, dict):
                data = body.get("data")
                # A recognized training row may have a list-valued metadata field.
                if isinstance(data, list) and _row_fields.isdisjoint(body):
                    return list(islice(data, limit))
                return list(islice([body], limit))
        lines = (line for line in text.splitlines() if line.strip())
        return [json.loads(line) for line in islice(lines, limit)]
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(f"Reading '{name}' needs the datasets package: "
                          f'pip install "praisonai-train[cuda]"') from exc
    if data_files:
        dataset = load_dataset(fmt or "json", data_files=data_files, split=split)
    elif local:
        dataset = load_dataset(fmt or ext, data_files=str(name), split=split)
    else:
        dataset = load_dataset(str(name), split=split)
    return list(islice(dataset, limit))


_flag = _TrainModel._flag   # the trainer's own reading of yes/no config flags


def training_rows(dataset_info, config, *, reader=read_rows, split=None):
    """One config dataset entry's rows in the order training sees them:
    rename, filter, num_samples head, then shuffle (TrainModel.process_dataset)."""
    rename = dataset_info.get("rename")
    reader_options = {}
    if reader is read_rows and isinstance(rename, dict):
        # Recognize configured row fields before JSON envelope detection.
        reader_options["_row_fields"] = _ROW_FIELDS.union(
            source for source, target in rename.items() if target in _ROW_FIELDS
        )
    rows = reader(dataset_info["name"], data_files=dataset_info.get("data_files"),
                  split=split or dataset_info.get("split_type", "train"),
                  fmt=dataset_info.get("format"), **reader_options)
    if isinstance(rename, dict):
        rows = [{rename.get(k, k): v for k, v in r.items()} for r in rows]
    if _flag(dataset_info.get("filter_data")) and dataset_info.get("filter_column_value"):
        col, val = dataset_info["filter_column_value"], dataset_info.get("filter_value")
        rows = [r for r in rows if r.get(col) == val]
    if dataset_info.get("num_samples") is not None:
        rows = rows[:int(dataset_info["num_samples"])]
    if _flag(dataset_info.get("shuffle")):
        seed = int(dataset_info.get("seed", config.get("seed", 3407)))
        rows = [rows[i] for i in _permutation(len(rows), seed)]
    return rows


def eval_examples(config, *, n=50, data=None, split=None, system=None, sample=False,
                  seed=None, reader=read_rows):
    """Return evaluation examples, their source, and warnings about training overlap."""
    configured_seed = config.get("seed", 3407)
    sample_seed = int(seed if seed is not None else configured_seed)
    ratio = 0.0 if data or split else float(config.get("val_split_ratio") or 0.0)
    warnings = []
    if data:
        rows = reader(data, split=split or "train")
        rows, how = select_rows(rows, n, seed=sample_seed, sample=sample, tail=False)
        source_name = data
    else:
        entries = config.get("dataset") or []
        if not entries:
            raise ValueError("The config lists no dataset; pass --data.")
        rows = []
        for info in entries:
            rows.extend(training_rows(info, config, reader=reader, split=split))
        # Approximate the empty-row filter. The training template can drop more rows.
        rows = [r for r in rows if row_has_turns(r)]
        rows, how = select_rows(rows, n, val_split_ratio=ratio,
                                seed=int(configured_seed) if ratio else sample_seed,
                                sample=sample, tail=not split)
        source_name = "config dataset"

    if split:
        how = f"requested split={split!r}, {how}"
    source = f"{source_name} ({how})"
    if ratio:
        warnings.append("Validation rows were reconstructed from the config. Membership is unverified "
                        "and these rows may overlap the TRAINING data. Use --data with independently "
                        "held-out rows to measure generalisation.")
    elif data or split:
        warnings.append("Training exclusion is unverified for the selected rows. They may include training examples.")
    else:
        warnings.append("No val_split_ratio in the config: evaluation uses the configured TRAINING data. "
                        "Use --data with independently held-out rows to measure generalisation.")
    examples, skipped = [], 0
    for row in rows:
        ex = split_example(row, system=system)
        if ex is None:
            skipped += 1
            continue
        examples.append(ex)
    if skipped:
        warnings.append(f"Skipped {skipped} row(s) with no assistant turn to compare.")
    return examples, source, warnings


def row_has_turns(row) -> bool:
    return bool(row_conversation(row)) or bool(str(row.get("text") or "").strip())


# --------------------------------------------------------------------------
# Running one model and the report
# --------------------------------------------------------------------------
def reference_budget(reference, count_tokens=None, floor=32, ceiling=4096):
    """max_new_tokens for a row: twice the reference's tokens plus slack, so
    a correct answer always fits and a runaway one is cut off."""
    n = count_tokens(reference) if count_tokens else math.ceil(len(reference or "") / 3)
    return max(floor, min(ceiling, 2 * n + 16))


def score(outputs, references, *, allow_fence=True):
    """Aggregate scores over a run, as text eval reports them."""
    return eval_metrics.compute_metrics(outputs, references, allow_fence=allow_fence,
                                        json_subset=True, group_list_items=True)


_ROW_KEYS = ("exact_match", "normalized_exact_match", "cer", "token_f1",
             "json_valid", "json_exact", "field_accuracy")


def score_row(output, reference, *, allow_fence=True):
    """The same metrics for one row (for eval.json)."""
    one = score([output], [reference], allow_fence=allow_fence)
    return {k: one[k] for k in _ROW_KEYS if k in one}


def evaluate(examples, generate, *, max_new_tokens=None, count_tokens=None, allow_fence=True):
    """Run `generate(messages, max_new_tokens)` over `examples`; returns
    {"outputs": [...], "scores": [...], "errors": [...], "aggregate": {...}}.

    A row whose generation raises scores as an empty output and is listed in
    `errors` (logged), so one bad row does not lose the run.
    """
    outputs, errors = [], []
    for i, ex in enumerate(examples):
        budget = max_new_tokens or reference_budget(ex["reference"], count_tokens)
        try:
            out = generate(ex["messages"], budget)
        except Exception as exc:  # noqa: BLE001 - recorded per row and reported
            logger.warning("row %d: generation failed: %s", i, exc)
            errors.append({"row": i, "error": f"{type(exc).__name__}: {exc}"})
            out = ""
        outputs.append(out or "")
    refs = [ex["reference"] for ex in examples]
    agg = score(outputs, refs, allow_fence=allow_fence)
    agg["errors"] = len(errors)
    return {"outputs": outputs, "errors": errors, "aggregate": agg,
            "scores": [score_row(o, r, allow_fence=allow_fence) for o, r in zip(outputs, refs)]}


def _cut(text, limit=TRUNCATE):
    text = text or ""
    return text if len(text) <= limit else text[:limit] + f"... [+{len(text) - limit} chars]"


def build_report(examples, results, *, source, warnings=()):
    """The eval.json body: aggregates per model, base -> tuned changes, then
    each row (truncated)."""
    rows = []
    for i, ex in enumerate(examples):
        row = {"row": i,
               "prompt": _cut(ex["messages"][-1]["content"]),
               "reference": _cut(ex["reference"])}
        for name, res in results.items():
            row[name] = {"output": _cut(res["outputs"][i]), **res["scores"][i]}
        rows.append(row)
    models = {name: res["aggregate"] for name, res in results.items()}
    report = {"source": source, "n": len(examples), "warnings": list(warnings),
              "models": models,
              "errors": {name: res["errors"] for name, res in results.items() if res["errors"]},
              "rows": rows}
    if "base" in models and "tuned" in models:
        report["change"] = eval_metrics.compare_metrics(models["base"], models["tuned"])
    return report


def format_report(models):
    """The shared table: base -> tuned per metric (tuned alone without --base)."""
    return eval_metrics.format_report(models["tuned"], models.get("base"))
