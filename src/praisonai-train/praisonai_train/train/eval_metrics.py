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
* JSON targets (every reference parses as a JSON object or array):
  ``json_valid`` (share of predictions that parse), ``json_exact`` (parsed
  value equals the reference value) and ``field_accuracy`` / ``per_field``
  (each leaf field of the reference, by dotted path, compared exactly).
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "normalize_text", "exact_match", "normalized_exact_match", "edit_distance",
    "char_error_rate", "parse_json", "flatten_fields", "field_matches",
    "compute_metrics", "compare_metrics", "format_report",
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


def parse_json(text: Any) -> Tuple[bool, Any]:
    """(parsed?, value). A ```json fence around the text is allowed."""
    if isinstance(text, (dict, list)):
        return True, text
    if not isinstance(text, str):
        return False, None
    s = text.strip()
    m = _FENCE.match(s)
    if m:
        s = m.group(1).strip()
    try:
        return True, json.loads(s)
    except (ValueError, TypeError):
        return False, None


def flatten_fields(value: Any, prefix: str = "") -> Dict[str, Any]:
    """Leaf values by dotted path: {"a": {"b": 1}, "c": [2]} -> {"a.b": 1, "c.0": 2}.

    An empty dict or list is itself a leaf, so it is still compared.
    """
    out: Dict[str, Any] = {}
    if isinstance(value, dict) and value:
        for k, v in value.items():
            out.update(flatten_fields(v, f"{prefix}{k}."))
    elif isinstance(value, list) and value:
        for i, v in enumerate(value):
            out.update(flatten_fields(v, f"{prefix}{i}."))
    else:
        out[prefix[:-1] if prefix else "$"] = value
    return out


def _same(a: Any, b: Any) -> bool:
    # 1 == 1.0 is fine; True == 1 is not (bool is an int subclass).
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


def field_matches(pred_value: Any, ref_value: Any) -> Dict[str, bool]:
    """Each reference leaf field: does the prediction hold the same value there?"""
    ref_fields = flatten_fields(ref_value)
    pred_fields = flatten_fields(pred_value) if pred_value is not None else {}
    return {path: path in pred_fields and _same(pred_fields[path], v)
            for path, v in ref_fields.items()}


def _ratio(num: float, den: float) -> Optional[float]:
    return round(num / den, 6) if den else None


def compute_metrics(predictions: Sequence[Any], references: Sequence[Any]) -> Dict[str, Any]:
    """Scores for paired predictions and references (same length)."""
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
        dist += edit_distance(ps, rs)
        ref_chars += len(rs)
        per_cer.append(char_error_rate(ps, rs))
    out.update(
        exact_match=_ratio(em, n),
        normalized_exact_match=_ratio(nem, n),
        cer=_ratio(dist, ref_chars) if ref_chars else round(sum(per_cer) / n, 6),
        mean_cer=round(sum(per_cer) / n, 6),
    )
    refs_json = [parse_json(r) for r in references]
    if all(ok and isinstance(v, (dict, list)) for ok, v in refs_json):
        valid = exact = 0
        hits: Dict[str, List[int]] = {}
        for p, (_, ref_v) in zip(predictions, refs_json):
            ok, pred_v = parse_json(p)
            valid += ok
            exact += ok and pred_v == ref_v
            for path, hit in field_matches(pred_v if ok else None, ref_v).items():
                hits.setdefault(path, [0, 0])
                hits[path][0] += hit
                hits[path][1] += 1
        total_hit = sum(h for h, _ in hits.values())
        total = sum(c for _, c in hits.values())
        out.update(
            json_valid=_ratio(valid, n),
            json_exact=_ratio(exact, n),
            field_accuracy=_ratio(total_hit, total),
            per_field={k: _ratio(h, c) for k, (h, c) in sorted(hits.items())},
        )
    return out


_HIGHER_IS_BETTER = ("exact_match", "normalized_exact_match", "json_valid",
                     "json_exact", "field_accuracy")
_LOWER_IS_BETTER = ("cer", "mean_cer")


def compare_metrics(base: Dict[str, Any], tuned: Dict[str, Any]) -> Dict[str, float]:
    """tuned - base for each scalar metric both have."""
    return {k: round(tuned[k] - base[k], 6)
            for k in (*_HIGHER_IS_BETTER, *_LOWER_IS_BETTER)
            if isinstance(base.get(k), (int, float)) and isinstance(tuned.get(k), (int, float))}


def format_report(tuned: Dict[str, Any], base: Optional[Dict[str, Any]] = None) -> str:
    """A small fixed-width table: metric, (base,) tuned (, change)."""
    keys = [k for k in (*_HIGHER_IS_BETTER[:2], *_LOWER_IS_BETTER, *_HIGHER_IS_BETTER[2:])
            if tuned.get(k) is not None]
    head = f"{'metric':<24}" + (f"{'base':>10}" if base else "") + f"{'tuned':>10}" \
        + (f"{'change':>10}" if base else "")
    lines = [f"Eval on {tuned.get('n', 0)} held-out rows", head]
    for k in keys:
        row = f"{k:<24}"
        if base:
            b = base.get(k)
            row += f"{b:>10.4f}" if isinstance(b, (int, float)) else f"{'-':>10}"
        row += f"{tuned[k]:>10.4f}"
        if base and isinstance(base.get(k), (int, float)):
            row += f"{tuned[k] - base[k]:>+10.4f}"
        lines.append(row)
    lines.append("(cer: lower is better; the rest: higher is better)")
    return "\n".join(lines)
