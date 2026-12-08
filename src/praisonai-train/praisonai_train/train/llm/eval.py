"""Quality eval for a text fine-tune: base vs tuned on held-out rows.

Everything here is pure (no torch, no transformers): the model is a
``generate(messages, max_new_tokens) -> str`` callable, so the same code runs
with a real model on a GPU box and with a fake one in unit tests. The CLI
(``praisonai-train eval``) loads the models and calls :func:`evaluate`.

Metrics, per row and averaged:

* ``exact_match``             -- output == reference after stripping ends.
* ``normalised_exact_match``  -- after case-folding, removing punctuation and
  collapsing whitespace (NFKC first, so full-width and composed forms match).
* ``cer``                     -- character error rate, edit distance divided by
  the reference length (lower is better; can exceed 1).
* ``token_f1``                -- SQuAD-style overlap of normalised whitespace
  tokens.
* JSON references only: ``json_valid`` (the output parses, strictly; a
  markdown fence around it is a failure), ``json_exact`` (parsed values equal)
  and per-field accuracy over the reference's leaf paths (``a.b``, ``a[0]``).
"""
from __future__ import annotations

import json
import logging
import math
import random
import re
import unicodedata

# Light at import time: trainer.py defers torch/unsloth to _lazy_import_training_deps.
from praisonai_train.train.llm.trainer import TrainModel as _TrainModel
from praisonai_train.train.llm.trainer import row_conversation

logger = logging.getLogger(__name__)

TRUNCATE = 500
LOWER_IS_BETTER = {"cer"}


# --------------------------------------------------------------------------
# Text metrics
# --------------------------------------------------------------------------
def normalise(text) -> str:
    """Case-fold, drop punctuation and symbols, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    kept = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text)
    return " ".join(kept.split())


def exact_match(pred, ref) -> float:
    return float((pred or "").strip() == (ref or "").strip())


def normalised_exact_match(pred, ref) -> float:
    return float(normalise(pred) == normalise(ref))


def edit_distance(a, b) -> int:
    """Levenshtein distance between two sequences (two-row DP)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def char_error_rate(pred, ref) -> float:
    """Edits to turn the output into the reference, per reference character.

    An empty reference scores 0.0 against an empty output and 1.0 otherwise
    (the ratio is undefined there).
    """
    pred, ref = (pred or "").strip(), (ref or "").strip()
    if not ref:
        return 0.0 if not pred else 1.0
    return edit_distance(pred, ref) / len(ref)


def token_f1(pred, ref) -> float:
    """Token overlap F1 on normalised words. Both empty is a match."""
    p, r = normalise(pred).split(), normalise(ref).split()
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    remaining = {}
    for tok in r:
        remaining[tok] = remaining.get(tok, 0) + 1
    common = 0
    for tok in p:
        if remaining.get(tok, 0) > 0:
            remaining[tok] -= 1
            common += 1
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


# --------------------------------------------------------------------------
# JSON metrics
# --------------------------------------------------------------------------
_MISSING = object()


def parse_json(text):
    """The parsed JSON object/array in `text`, or _MISSING. Strict: the whole
    stripped text must parse, and only objects/arrays count (a bare number
    or string is not a structured answer)."""
    try:
        value = json.loads((text or "").strip())
    except (ValueError, TypeError):
        return _MISSING
    return value if isinstance(value, (dict, list)) else _MISSING


def flatten_json(value, prefix=""):
    """Leaf paths of a parsed JSON value: {"a": {"b": [1]}} -> {"a.b[0]": 1}.
    An empty object or list is a leaf of its own."""
    out = {}
    if isinstance(value, dict) and value:
        for key, item in value.items():
            out.update(flatten_json(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list) and value:
        for i, item in enumerate(value):
            out.update(flatten_json(item, f"{prefix}[{i}]"))
    else:
        out[prefix or "$"] = value
    return out


def json_scores(pred, ref):
    """JSON scores for one row, or None when the reference is not JSON."""
    ref_value = parse_json(ref)
    if ref_value is _MISSING:
        return None
    pred_value = parse_json(pred)
    ref_fields = flatten_json(ref_value)
    pred_fields = {} if pred_value is _MISSING else flatten_json(pred_value)
    fields = {path: pred_fields.get(path, _MISSING) == want
              for path, want in ref_fields.items()}
    return {"json_valid": float(pred_value is not _MISSING),
            "json_exact": float(pred_value is not _MISSING and pred_value == ref_value),
            "fields": fields}


def score_row(pred, ref):
    """Every metric for one output against its reference."""
    scores = {"exact_match": exact_match(pred, ref),
              "normalised_exact_match": normalised_exact_match(pred, ref),
              "cer": char_error_rate(pred, ref),
              "token_f1": token_f1(pred, ref)}
    js = json_scores(pred, ref)
    if js is not None:
        scores.update(js)
    return scores


def aggregate(row_scores):
    """Means over rows; JSON means over JSON-reference rows only, plus a
    per-field table and micro-averaged field accuracy."""
    n = len(row_scores)
    agg = {"n": n}
    for key in ("exact_match", "normalised_exact_match", "cer", "token_f1"):
        agg[key] = sum(s[key] for s in row_scores) / n if n else None
    json_rows = [s for s in row_scores if "json_valid" in s]
    agg["json_rows"] = len(json_rows)
    if json_rows:
        agg["json_valid"] = sum(s["json_valid"] for s in json_rows) / len(json_rows)
        agg["json_exact"] = sum(s["json_exact"] for s in json_rows) / len(json_rows)
        table = {}
        for s in json_rows:
            for path, ok in s["fields"].items():
                # Field paths keyed without list indices so "items[3].name"
                # rows add up under one "items[].name" line.
                key = re.sub(r"\[\d+\]", "[]", path)
                cell = table.setdefault(key, {"correct": 0, "total": 0})
                cell["correct"] += int(ok)
                cell["total"] += 1
        for cell in table.values():
            cell["accuracy"] = cell["correct"] / cell["total"]
        total = sum(c["total"] for c in table.values())
        agg["field_accuracy"] = (sum(c["correct"] for c in table.values()) / total
                                 if total else None)
        agg["fields"] = dict(sorted(table.items()))
    return agg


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
    if isinstance(test_size, float) and test_size < 1:
        n_test = math.ceil(test_size * n)
    else:
        n_test = int(test_size)
    if not 0 < n_test < n:
        raise ValueError(f"val_split_ratio {test_size!r} leaves no held-out or no "
                         f"training rows out of {n}.")
    return _permutation(n, seed)[:n_test]


def select_rows(rows, n, *, val_split_ratio=None, seed=3407, sample=False, tail=True):
    """Pick up to `n` evaluation rows; returns (rows, how they were chosen).

    * `val_split_ratio`: the rows training held out (same split, same seed).
    * `sample`: a seeded random sample, in dataset order.
    * otherwise the last `n` rows (`tail`) or the first `n`.
    """
    total = len(rows)
    if val_split_ratio:
        idx = heldout_indices(total, val_split_ratio, seed)[:n]
        how = f"held-out split (val_split_ratio={val_split_ratio}, seed={seed})"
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
def read_rows(name, *, data_files=None, split="train", fmt=None):
    """Rows of a local JSON / JSONL file (read directly) or anything
    `datasets.load_dataset` takes (hub name, csv, parquet...)."""
    import os

    local = data_files is None and os.path.isfile(str(name))
    ext = str(name).rsplit(".", 1)[-1].lower() if local else ""
    if local and ext in ("jsonl", "json") and fmt in (None, "json"):
        with open(name, encoding="utf-8") as fh:
            text = fh.read()
        stripped = text.lstrip()
        if stripped.startswith("["):
            return list(json.loads(text))
        if ext == "json" and stripped.startswith("{"):
            try:
                body = json.loads(text)
            except ValueError:
                body = None   # not one object: JSON Lines in a .json file
            if isinstance(body, dict):
                return list(body.get("data", [body]))
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(f"Reading '{name}' needs the datasets package: "
                          f'pip install "praisonai-train[llm]"') from exc
    if data_files:
        return list(load_dataset(fmt or "json", data_files=data_files, split=split))
    if local:
        return list(load_dataset(fmt or ext, data_files=str(name), split=split))
    return list(load_dataset(str(name), split=split))


_flag = _TrainModel._flag   # the trainer's own reading of yes/no config flags


def training_rows(dataset_info, config, *, reader=read_rows, split=None):
    """One config dataset entry's rows in the order training sees them:
    rename, filter, num_samples head, then shuffle (TrainModel.process_dataset)."""
    rows = reader(dataset_info["name"], data_files=dataset_info.get("data_files"),
                  split=split or dataset_info.get("split_type", "train"),
                  fmt=dataset_info.get("format"))
    rename = dataset_info.get("rename")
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
    """Held-out (prompt, reference) examples for `config`; returns
    (examples, a note saying where they came from, warnings).

    `data` (a file or hub name) is taken as held out whole. Otherwise the
    config's datasets are read; with val_split_ratio the training split's
    held-out rows are used, with `split` that split is taken as held out,
    else the last `n` rows -- which training saw, and the warning says so.
    """
    seed = int(seed if seed is not None else config.get("seed", 3407))
    warnings = []
    if data:
        rows = reader(data, split=split or "train")
        rows, how = select_rows(rows, n, seed=seed, sample=sample, tail=False)
        source = f"{data} ({how})"
    else:
        entries = config.get("dataset") or []
        if not entries:
            raise ValueError("The config lists no dataset; pass --data.")
        rows = []
        for info in entries:
            rows.extend(training_rows(info, config, reader=reader, split=split))
        # Training drops rows that format to nothing before it splits.
        rows = [r for r in rows if row_has_turns(r)]
        ratio = None if split else config.get("val_split_ratio")
        rows, how = select_rows(rows, n, val_split_ratio=ratio, seed=seed,
                                sample=sample, tail=not split)
        source = f"config dataset ({how})"
        if not ratio and not split:
            warnings.append("No val_split_ratio in the config: these rows were in the "
                            "TRAINING data, so the scores show fit, not generalisation. "
                            "Pass --data with held-out rows for a fair test.")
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


def evaluate(examples, generate, *, max_new_tokens=None, count_tokens=None):
    """Run `generate(messages, max_new_tokens)` over `examples`; returns
    {"outputs": [...], "scores": [...], "errors": [...], "aggregate": {...}}.

    A row whose generation raises scores as an empty output and is listed in
    `errors` (logged), so one bad row does not lose the run.
    """
    outputs, scores, errors = [], [], []
    for i, ex in enumerate(examples):
        budget = max_new_tokens or reference_budget(ex["reference"], count_tokens)
        try:
            out = generate(ex["messages"], budget)
        except Exception as exc:  # noqa: BLE001 - recorded per row and reported
            logger.warning("row %d: generation failed: %s", i, exc)
            errors.append({"row": i, "error": f"{type(exc).__name__}: {exc}"})
            out = ""
        outputs.append(out or "")
        scores.append(score_row(out or "", ex["reference"]))
    agg = aggregate(scores)
    agg["errors"] = len(errors)
    return {"outputs": outputs, "scores": scores, "errors": errors, "aggregate": agg}


def _cut(text, limit=TRUNCATE):
    text = text or ""
    return text if len(text) <= limit else text[:limit] + f"... [+{len(text) - limit} chars]"


def build_report(examples, results, *, source, warnings=()):
    """The eval.json body: aggregates per model, then each row (truncated)."""
    rows = []
    for i, ex in enumerate(examples):
        row = {"row": i,
               "prompt": _cut(ex["messages"][-1]["content"]),
               "reference": _cut(ex["reference"])}
        for name, res in results.items():
            s = dict(res["scores"][i])
            s.pop("fields", None)
            row[name] = {"output": _cut(res["outputs"][i]), **s}
        rows.append(row)
    return {"source": source, "n": len(examples), "warnings": list(warnings),
            "models": {name: res["aggregate"] for name, res in results.items()},
            "errors": {name: res["errors"] for name, res in results.items() if res["errors"]},
            "rows": rows}


METRIC_LABELS = (("exact_match", "exact match"),
                 ("normalised_exact_match", "normalised exact match"),
                 ("cer", "char error rate (lower better)"),
                 ("token_f1", "token F1"),
                 ("json_valid", "valid JSON"),
                 ("json_exact", "JSON exact"),
                 ("field_accuracy", "JSON field accuracy"))


def format_report(models):
    """Human table: one metric per line, base -> tuned with the change."""
    names = list(models)
    lines = []
    for key, label in METRIC_LABELS:
        vals = [models[m].get(key) for m in names]
        if all(v is None for v in vals):
            continue
        cells = ["   -  " if v is None else f"{v:6.3f}" for v in vals]
        line = f"  {label:<32}" + " -> ".join(cells)
        if len(vals) == 2 and None not in vals:
            delta = vals[1] - vals[0]
            better = delta < 0 if key in LOWER_IS_BETTER else delta > 0
            mark = "" if abs(delta) < 1e-12 else ("  better" if better else "  worse")
            line += f"   ({delta:+.3f}{mark})"
        lines.append(line)
    tuned = models[names[-1]]
    if tuned.get("fields"):
        lines.append("")
        lines.append("  JSON field accuracy" + (" (" + " -> ".join(names) + ")"
                                                if len(names) > 1 else ""))
        for path in tuned["fields"]:
            cells = []
            for m in names:
                cell = (models[m].get("fields") or {}).get(path)
                cells.append("  -  " if cell is None
                             else f"{cell['correct']}/{cell['total']} {cell['accuracy']:.2f}")
            lines.append(f"    {path:<30}" + " -> ".join(cells))
    header = "  " + " " * 32 + " -> ".join(f"{m:>6}" for m in names)
    return "\n".join([header] + lines)
