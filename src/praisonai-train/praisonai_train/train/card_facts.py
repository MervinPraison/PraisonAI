"""Model card sections built from what a run left behind (see model_card.py):
limits from failed checks, links to saved samples, steps / wall time /
hardware / versions, and the base model's license read offline."""
from __future__ import annotations

import json
import os
import sys
from typing import List, Mapping, Optional

LOWER_BETTER = ("loss", "cer", "wer", "error", "perplexity")
HIGHER_BETTER = ("accuracy", "f1", "score", "fidelity", "ndcg", "map", "mrr", "recall",
                 "precision", "bleu", "rouge", "exact", "spearman", "pearson")
FEW_SAMPLES = 30


def limits(report: Mapping) -> List[str]:
    base, tuned, out = report.get("base") or {}, report.get("tuned") or {}, []
    n = report.get("eval_rows")
    n = tuned.get("asr_samples", n) if isinstance(tuned.get("asr_samples"), int) else n
    if isinstance(n, int) and 0 < n < FEW_SAMPLES:
        out.append(f"- Only {n} held-out samples: too few to trust small differences.")
    for k in sorted(tuned):
        b, t = base.get(k), tuned[k]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (b, t)):
            continue
        low = any(m in k for m in LOWER_BETTER)
        if not low and not any(m in k for m in HIGHER_BETTER):
            continue
        if (t > b) if low else (t < b):
            word = "got worse" if low else "fell"
            note = " The model may be overfitting its training images." if k == "clip_score" else ""
            out.append(f"- {k} {word} ({b:.4f} -> {t:.4f}) after training.{note}")
    return out


def samples(out: str) -> List[str]:
    lines = [f"![{tag} samples](samples_{tag}.png)" for tag in ("base", "tuned")
             if os.path.isfile(os.path.join(out, f"samples_{tag}.png"))]
    for side in ("base", "tuned"):
        index = os.path.join(out, "eval_audio", side, "index.json")
        if os.path.isfile(index):
            with open(index) as fh:
                rows = json.load(fh)[:5]
            lines += [f"- {side}: [eval_audio/{side}/{r['file']}](eval_audio/{side}/{r['file']}) "
                      f"\"{r['text']}\"" for r in rows]
    return lines


def run_facts(config: Mapping, report: Mapping) -> List[str]:
    out = []
    step = (report.get("train") or {}).get("global_step") or report.get("steps")
    if step:
        out.append(f"- {step} optimizer steps")
    path = os.path.join(str(config.get("output_dir") or ""), "timeline.json")
    if os.path.isfile(path):
        with open(path) as fh:
            st = (json.load(fh).get("stages") or {}).get("train") or {}
        if st.get("started") and st.get("ended"):
            mins = int((st["ended"] - st["started"]) // 60)
            out.append(f"- Training wall time: {mins // 60} h {mins % 60} min")
    torch = sys.modules.get("torch")  # only when the run already loaded it
    if torch is not None and getattr(torch, "cuda", None) and torch.cuda.is_available():
        out.append(f"- Hardware: {torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}")
    from importlib import metadata
    vers = []
    for pkg in ("praisonai-train", "torch", "transformers", "peft", "diffusers", "sentence-transformers"):
        try:
            vers.append(f"{pkg} {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            pass
    return out + ([f"- Versions: {', '.join(vers)}"] if vers else [])


def base_license(base: str) -> Optional[str]:
    """``license:`` from the base model's card: a local folder, else the HF cache."""
    path = os.path.join(base, "README.md")
    if not os.path.isfile(path):
        try:
            from huggingface_hub import try_to_load_from_cache
            path = try_to_load_from_cache(base, "README.md")
        except (ImportError, ValueError):  # no hub lib, or a name that is no repo id
            return None
    if not isinstance(path, str) or not os.path.isfile(path):
        return None
    with open(path) as fh:
        head = fh.read(4096).split("---")
    for line in (head[1] if len(head) > 2 else "").splitlines():
        if line.startswith("license:"):
            return line.split(":", 1)[1].strip() or None
    return None
