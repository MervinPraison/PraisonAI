"""Dataset quality control — runs the pluggable checks + structural dedup.

Per-row checks come from the ``checks`` registry (drop/flag); exact + near
duplicate removal and the dataset-level diversity metrics are structural.
Thresholds are passed via ``cfg`` (YAML-tunable). Research-backed defaults:
Self-Instruct near-dup ROUGE-L 0.7 ≈ char-4gram Jaccard 0.7; distinct-2 >= 0.5
and output-length CV >= 0.4 are the healthy-diversity bars.
"""
from __future__ import annotations

import hashlib
import statistics as st
from collections import Counter
from typing import Any, Iterable

from praisonai_train.data import checks as _checks_mod  # noqa: F401  (registers checks)
from praisonai_train.data.checks import _script_ratio
from praisonai_train.data._util import fields, norm
from praisonai_train.data.dedup import near_dedup
from praisonai_train.data.intent import translation_intent
from praisonai_train.data.registry import checks


def score(rows: Iterable[dict], cfg: dict | None = None) -> dict[str, Any]:
    cfg = dict(cfg or {})
    rows = list(rows)
    drop_checks = [c for c in checks.all() if c.kind == "drop"]
    flag_checks = [c for c in checks.all() if c.kind == "flag"]
    do_near = cfg.get("near_dup", True)

    seen: set[str] = set()
    kept: list[dict] = []
    drops: Counter = Counter()
    flags: Counter = Counter()

    for r in rows:
        ins, inp, out = fields(r)
        key = hashlib.sha1(norm(ins + "\x00" + inp + "\x00" + out).encode()).hexdigest()
        if key in seen:
            drops["exact_dup"] += 1
            continue
        # Per-row context: expose the generator's ground-truth ``task_type`` (when
        # the row carries one) so task-aware checks can prefer metadata over text
        # detection. Existing checks ignore the extra key.
        rcfg = {**cfg, "task_type": r.get("task_type")} if isinstance(r, dict) else cfg
        dropped = False
        for c in drop_checks:
            if c.triggered(ins, inp, out, rcfg):
                drops[c.name] += 1
                dropped = True
                break
        if dropped:
            continue
        # Rejected rows must not reserve a key: a later copy can have task
        # metadata that makes it pass the row checks.
        seen.add(key)
        for c in flag_checks:
            if c.triggered(ins, inp, out, rcfg):
                flags[c.name] += 1
        kept.append(r)

    if do_near:
        # Near-dup removal is delegated to the dedup engine (DRY). Method is
        # YAML-tunable: 'sliding' (default, unchanged) or scalable 'minhash'
        # (MinHash+LSH — no bounded look-back window, catches near-dups anywhere).
        kept, near_dropped = near_dedup(kept, cfg)
        if near_dropped:
            drops["near_dup"] += near_dropped

    lens = [len((fields(r)[2] or "").split()) for r in kept]
    cv = st.pstdev(lens) / max(st.mean(lens), 1) if lens else 0.0
    bigrams: Counter = Counter()
    prefixes: Counter = Counter()
    for row in kept:
        tokens = norm(fields(row)[0]).split()
        bigrams.update(zip(tokens, tokens[1:]))
        prefixes[" ".join(tokens[:5])] += 1
    distinct2 = len(bigrams) / max(sum(bigrams.values()), 1)
    top_prefix = prefixes.most_common(1)[0][1] / max(len(kept), 1) if kept else 0.0

    # Translation composition of the clean corpus. Computed with the SAME detector
    # the task-aware purity checks use (praisonai_train.data.intent), so the share,
    # the by-direction counts, and the exempted count always reconcile with the
    # per-row exemptions. Denominator is the kept (post-dedup) content rows.
    intents = [translation_intent(fields(r)[0], r.get("task_type") if isinstance(r, dict) else None)
               for r in kept]
    by_dir = Counter(i["direction"] or "unknown" for i in intents if i["is_translation"])
    trans_n = sum(1 for i in intents if i["is_translation"])
    # ``exempted`` = rows the English-target exemption *actually* rescued from the
    # LowScriptPurity drop, so it reconciles with the check's behaviour: it counts
    # an English-target row ONLY when task-awareness is on AND the output would
    # otherwise have failed the purity floor (a failed translation whose Tamil
    # output passes strict purity is caught by ``wrong_target_script``, not here).
    task_aware = cfg.get("task_aware_purity", True)
    drop_floor = cfg.get("script_drop", 0.50)
    exempted = 0
    if task_aware:
        for r, i in zip(kept, intents):
            if i["expected_script"] != "english":
                continue
            ratio = _script_ratio(fields(r)[2], cfg)
            if ratio is not None and ratio < drop_floor:
                exempted += 1
    translation = {
        "share": round(trans_n / max(len(kept), 1), 3),
        "by_direction": {"en_ta": by_dir["en_ta"], "ta_en": by_dir["ta_en"],
                         "unknown": by_dir["unknown"]},
        "exempted": exempted,
    }

    warnings = []
    if distinct2 < 0.5:
        warnings.append(f"low instruction diversity (distinct-2={distinct2:.2f} < 0.5)")
    if cv < 0.4:
        warnings.append(f"uniform output length (CV={cv:.2f} < 0.4)")
    if top_prefix > 0.01:
        warnings.append(f"template concentration (top prefix={top_prefix:.1%} > 1%)")

    return {
        "in": len(rows),
        "kept": kept,
        "kept_n": len(kept),
        "drops": dict(drops),
        "flags": dict(flags),
        "metrics": {
            "distinct_2": round(distinct2, 3),
            "length_cv": round(cv, 2),
            "top_prefix_share": round(top_prefix, 3),
            "translation": translation,
        },
        "warnings": warnings,
    }


def filter_rows(rows: Iterable[dict], cfg: dict | None = None) -> list[dict]:
    return score(rows, cfg)["kept"]
