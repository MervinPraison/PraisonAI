"""Generation-quality metrics for a fine-tuned model, target-agnostic.

Pure Python, standard library only: no torch, no transformers, no extra
packages, so the vision trainer, the text-LLM eval command and a CI box with
nothing installed all score the same way.

Metrics (``compute_metrics``):

* ``exact_match``: prediction equals reference after stripping outer whitespace.
* ``normalized_exact_match``: equal after lower-casing, dropping punctuation
  and collapsing whitespace (any script; no English stop-word list).
* ``cer``: character error rate over the whole set, total edit distance /
  total reference characters (the usual corpus CER). ``mean_cer`` is the
  per-sample average.
* ``token_f1``: SQuAD-style overlap of normalised words, averaged per sample.
* JSON targets (every reference parses as a JSON object or array):
  ``json_valid`` (share of predictions that parse), ``json_exact`` (parsed
  value equals the reference value, distinguishing booleans from numbers) and
  ``field_accuracy`` / ``per_field``
  (each leaf field of the reference, by dotted path, compared exactly).

Options where callers differ (defaults keep the vision trainer's behaviour):

* ``allow_fence`` (default True): a ```json fence around a prediction still
  parses. False scores a fenced answer as invalid JSON, for a model trained to
  emit bare JSON.
* ``json_subset`` (default False): JSON metrics only when EVERY reference is
  JSON. True scores them over the JSON-reference rows of a mixed set and adds
  ``json_rows``.
* ``group_list_items`` (default False): ``per_field`` per list position
  (``items.0.name``). True pools positions (``items.*.name``) so a list of
  any length reads as one line per field.

Classification (``classification_metrics``): accuracy (exact set match for
multi-label rows), macro / micro precision, recall and F1, and per-class
precision, recall, F1 and support.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "normalize_text", "exact_match", "normalized_exact_match", "edit_distance",
    "char_error_rate", "word_error_rate", "error_rates", "token_f1", "parse_json", "flatten_fields",
    "field_matches", "compute_metrics", "compare_metrics", "format_report", "prf",
    "classification_metrics",
]

_FENCE = re.compile(r"^\s*```[A-Za-z0-9_-]*\s*\n?(.*?)\n?\s*```\s*$", re.S)


def _text(value: Any) -> str:
    """Any value as text; non-strings (a JSON target) as compact JSON."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


def normalize_text(text: Any) -> str:
    """Lower-case, NFKC, punctuation removed, whitespace collapsed."""
    s = unicodedata.normalize("NFKC", _text(text)).casefold()
    s = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in s)
    return " ".join(s.split())


def exact_match(pred: Any, ref: Any) -> bool:
    return _text(pred).strip() == _text(ref).strip()


def normalized_exact_match(pred: Any, ref: Any) -> bool:
    return normalize_text(pred) == normalize_text(ref)


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance (insert, delete, substitute all cost 1).

    O(len(a) * len(b)) time, O(min(len)) memory.
    """
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_error_rate(pred: Any, ref: Any) -> float:
    """Edit distance / reference length for one pair.

    An empty reference scores 0.0 against an empty prediction and 1.0 against
    anything else (the ratio is undefined there; 1.0 keeps it bounded).
    """
    p, r = _text(pred).strip(), _text(ref).strip()
    if not r:
        return 0.0 if not p else 1.0
    return edit_distance(p, r) / len(r)


def word_error_rate(pred: Any, ref: Any) -> float:
    """Word edit distance / reference word count for one pair, on normalised
    words (case and punctuation ignored). Empty reference: as ``char_error_rate``."""
    p, r = normalize_text(pred).split(), normalize_text(ref).split()
    if not r:
        return 0.0 if not p else 1.0
    return edit_distance(p, r) / len(r)


def error_rates(predictions: Sequence[Any], references: Sequence[Any],
                normalize: bool = True) -> Dict[str, float]:
    """Corpus ``wer`` and ``cer`` (total edits / total reference words or
    characters), the usual speech-recognition scores; lower is better.
    Text is ``normalize_text``-ed first unless ``normalize`` is False."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references differ in length.")
    w_err = w_ref = c_err = c_ref = 0
    for pred, ref in zip(predictions, references):
        p, r = ((normalize_text(pred), normalize_text(ref)) if normalize
                else (_text(pred).strip(), _text(ref).strip()))
        w_err += edit_distance(p.split(), r.split())
        w_ref += len(r.split())
        c_err += edit_distance(p, r)
        c_ref += len(r)
    return {"wer": w_err / max(w_ref, 1), "cer": c_err / max(c_ref, 1)}


def token_f1(pred: Any, ref: Any) -> float:
    """Overlap F1 of normalised words; a repeated word counts as often as the
    reference has it. Both empty is a match, one empty scores 0.0."""
    p, r = normalize_text(pred).split(), normalize_text(ref).split()
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    remaining: Dict[str, int] = {}
    for tok in r:
        remaining[tok] = remaining.get(tok, 0) + 1
    common = 0
    for tok in p:
        if remaining.get(tok, 0) > 0:
            remaining[tok] -= 1
            common += 1
    if not common:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def _has_finite_numbers(value: Any) -> bool:
    pending = [value]
    visited = set()
    while pending:
        item = pending.pop()
        if isinstance(item, float) and not math.isfinite(item):
            return False
        if isinstance(item, (dict, list, tuple)) and id(item) not in visited:
            visited.add(id(item))
            pending.extend(item.values() if isinstance(item, dict) else item)
    return True


def _parse_finite_float(literal: str) -> float:
    value = float(literal)
    if not math.isfinite(value):
        raise ValueError("JSON numbers must be finite")
    return value


def parse_json(text: Any, allow_fence: bool = True) -> Tuple[bool, Any]:
    """(parsed?, value). Allow JSON fences unless disabled, and require finite numbers."""
    if isinstance(text, (dict, list)):
        return (True, text) if _has_finite_numbers(text) else (False, None)
    if not isinstance(text, str):
        return False, None
    s = text.strip()
    m = _FENCE.match(s) if allow_fence else None
    if m:
        s = m.group(1).strip()
    try:
        # Check tokens before the decoder can discard an earlier duplicate key.
        value = json.loads(s, parse_float=_parse_finite_float, parse_constant=_parse_finite_float)
    except (ValueError, TypeError, RecursionError):
        return False, None
    return True, value


def _object_key_segment(key: Any) -> str:
    """Encode a key without colliding with path separators, list indices, or markers."""
    segment = str(key)
    if segment in ("$", "*") or (segment.isascii() and segment.isdecimal()):
        return f"\\{segment}"
    return segment.replace("\\", "\\\\").replace(".", "\\.")


def flatten_fields(value: Any, prefix: str = "") -> Dict[str, Any]:
    """Leaf values by dotted path: {"a": {"b": 1}, "c": [2]} -> {"a.b": 1, "c.0": 2}.

    Object keys escape backslashes, dots, and reserved path segments with a backslash.
    An empty dict or list is itself a leaf, so it is still compared.
    """
    out: Dict[str, Any] = {}
    if isinstance(value, dict) and value:
        for k, v in value.items():
            out.update(flatten_fields(v, f"{prefix}{_object_key_segment(k)}."))
    elif isinstance(value, list) and value:
        for i, v in enumerate(value):
            out.update(flatten_fields(v, f"{prefix}{i}."))
    else:
        out[prefix[:-1] if prefix else "$"] = value
    return out


def _grouped_paths(value: Any, path: str = "", grouped: str = "") -> Dict[str, str]:
    """Each leaf's dotted path -> the same path with list positions as ``*``."""
    out: Dict[str, str] = {}
    if isinstance(value, dict) and value:
        for k, v in value.items():
            segment = _object_key_segment(k)
            out.update(_grouped_paths(v, f"{path}{segment}.", f"{grouped}{segment}."))
    elif isinstance(value, list) and value:
        for i, v in enumerate(value):
            out.update(_grouped_paths(v, f"{path}{i}.", f"{grouped}*."))
    else:
        out[path[:-1] if path else "$"] = grouped[:-1] if grouped else "$"
    return out


def _same(a: Any, b: Any) -> bool:
    # 1 == 1.0 is fine; True == 1 is not (bool is an int subclass).
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(
            _same(value, b[key]) for key, value in a.items()
        )
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(
            _same(left, right) for left, right in zip(a, b)
        )
    return a == b


def field_matches(pred_value: Any, ref_value: Any) -> Dict[str, bool]:
    """Each reference leaf field: does the prediction hold the same value there?"""
    ref_fields = flatten_fields(ref_value)
    pred_fields = flatten_fields(pred_value) if pred_value is not None else {}
    return {path: path in pred_fields and _same(pred_fields[path], v)
            for path, v in ref_fields.items()}


def _ratio(num: float, den: float) -> Optional[float]:
    return round(num / den, 6) if den else None


def compute_metrics(predictions: Sequence[Any], references: Sequence[Any], *,
                    allow_fence: bool = True, json_subset: bool = False,
                    group_list_items: bool = False) -> Dict[str, Any]:
    """Scores for paired predictions and references (same length).
    The keyword options are described in the module docstring."""
    if len(predictions) != len(references):
        raise ValueError(f"{len(predictions)} predictions for {len(references)} references.")
    n = len(references)
    out: Dict[str, Any] = {"n": n}
    if not n:
        return out
    em = sum(exact_match(p, r) for p, r in zip(predictions, references))
    nem = sum(normalized_exact_match(p, r) for p, r in zip(predictions, references))
    dist = ref_chars = 0
    per_cer: List[float] = []
    for p, r in zip(predictions, references):
        ps, rs = _text(p).strip(), _text(r).strip()
        edits = edit_distance(ps, rs)
        dist += edits
        ref_chars += len(rs)
        per_cer.append(edits / len(rs) if rs else float(bool(ps)))
    out.update(
        exact_match=_ratio(em, n),
        normalized_exact_match=_ratio(nem, n),
        cer=_ratio(dist, ref_chars) if ref_chars else round(sum(per_cer) / n, 6),
        mean_cer=round(sum(per_cer) / n, 6),
        token_f1=round(sum(token_f1(p, r) for p, r in zip(predictions, references)) / n, 6),
    )
    refs_json = [parse_json(r) for r in references]
    is_json = [ok and isinstance(v, (dict, list)) for ok, v in refs_json]
    rows = [i for i in range(n) if is_json[i]]
    if rows and (json_subset or len(rows) == n):
        valid = exact = 0
        hits: Dict[str, List[int]] = {}
        for i in rows:
            ref_v = refs_json[i][1]
            ok, pred_v = parse_json(predictions[i], allow_fence=allow_fence)
            valid += ok
            exact += ok and _same(pred_v, ref_v)
            names = _grouped_paths(ref_v) if group_list_items else {}
            for path, hit in field_matches(pred_v if ok else None, ref_v).items():
                key = names.get(path, path)
                hits.setdefault(key, [0, 0])
                hits[key][0] += hit
                hits[key][1] += 1
        total_hit = sum(h for h, _ in hits.values())
        total = sum(c for _, c in hits.values())
        if json_subset:
            out["json_rows"] = len(rows)
        out.update(
            json_valid=_ratio(valid, len(rows)),
            json_exact=_ratio(exact, len(rows)),
            field_accuracy=_ratio(total_hit, total),
            per_field={k: _ratio(h, c) for k, (h, c) in sorted(hits.items())},
        )
    return out


_HIGHER_IS_BETTER = ("exact_match", "normalized_exact_match", "token_f1", "json_valid",
                     "json_exact", "field_accuracy")
_LOWER_IS_BETTER = ("cer", "mean_cer")


def compare_metrics(base: Dict[str, Any], tuned: Dict[str, Any]) -> Dict[str, float]:
    """tuned - base for each scalar metric both have."""
    return {k: round(tuned[k] - base[k], 6)
            for k in (*_HIGHER_IS_BETTER, *_LOWER_IS_BETTER)
            if isinstance(base.get(k), (int, float)) and isinstance(tuned.get(k), (int, float))}


def format_report(tuned: Dict[str, Any], base: Optional[Dict[str, Any]] = None) -> str:
    """A small fixed-width table: metric, (base,) tuned (, change)."""
    keys = [k for k in (*_HIGHER_IS_BETTER[:3], *_LOWER_IS_BETTER, *_HIGHER_IS_BETTER[3:])
            if tuned.get(k) is not None]
    head = f"{'metric':<24}" + (f"{'base':>10}" if base else "") + f"{'tuned':>10}" \
        + (f"{'change':>10}" if base else "")
    lines = [f"Eval on {tuned.get('n', 0)} rows", head]
    for k in keys:
        row = f"{k:<24}"
        if base:
            b = base.get(k)
            row += f"{b:>10.4f}" if isinstance(b, (int, float)) else f"{'-':>10}"
        row += f"{tuned[k]:>10.4f}"
        if base and isinstance(base.get(k), (int, float)):
            row += f"{tuned[k] - base[k]:>+10.4f}"
        lines.append(row)
    if tuned.get("per_field"):
        lines.append("per field (reference leaf, by path):")
    for path, value in (tuned.get("per_field") or {}).items():
        row = f"  {path:<22}"
        if base:
            b = (base.get("per_field") or {}).get(path)
            row += f"{b:>10.4f}" if isinstance(b, (int, float)) else f"{'-':>10}"
        row += f"{value:>10.4f}" if isinstance(value, (int, float)) else f"{'-':>10}"
        if base and isinstance(b, (int, float)) and isinstance(value, (int, float)):
            row += f"{value - b:>+10.4f}"
        lines.append(row)
    lines.append("(cer: lower is better; the rest: higher is better)")
    return "\n".join(lines)


def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """(precision, recall, F1); a ratio with nothing to count is 0.0."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _label_set(value: Any) -> frozenset:
    if isinstance(value, (list, tuple, set, frozenset)):
        return frozenset(value)
    return frozenset([value])


def classification_metrics(predictions: Sequence[Any], references: Sequence[Any],
                           labels: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """Accuracy, macro/micro P/R/F1 and per-class scores.

    Each prediction and reference is one label (single-label) or a collection
    of labels (multi-label; accuracy is then the exact-set match). ``labels``
    fixes the classes reported (default: every label seen, sorted); a class
    with no reference and no prediction still counts in the macro average.
    """
    if len(predictions) != len(references):
        raise ValueError(f"{len(predictions)} predictions for {len(references)} references.")
    preds = [_label_set(p) for p in predictions]
    refs = [_label_set(r) for r in references]
    n = len(refs)
    classes = list(labels) if labels is not None else \
        sorted(set().union(*preds, *refs), key=str)
    counts = {c: [0, 0, 0] for c in classes}  # tp, fp, fn
    for p, r in zip(preds, refs):
        for c in classes:
            counts[c][0] += c in p and c in r
            counts[c][1] += c in p and c not in r
            counts[c][2] += c in r and c not in p
    per_class: Dict[str, Dict[str, float]] = {}
    for c, (tp, fp, fn) in counts.items():
        pr, rc, f1 = prf(tp, fp, fn)
        per_class[str(c)] = {"precision": round(pr, 6), "recall": round(rc, 6),
                             "f1": round(f1, 6), "support": tp + fn}
    k = len(classes) or 1
    micro = prf(*(sum(v[i] for v in counts.values()) for i in range(3)))
    return {
        "n": n,
        "accuracy": _ratio(sum(p == r for p, r in zip(preds, refs)), n) or 0.0,
        "macro_precision": round(sum(v["precision"] for v in per_class.values()) / k, 6),
        "macro_recall": round(sum(v["recall"] for v in per_class.values()) / k, 6),
        "macro_f1": round(sum(v["f1"] for v in per_class.values()) / k, 6),
        "micro_f1": round(micro[2], 6),
        "per_class": per_class,
    }
