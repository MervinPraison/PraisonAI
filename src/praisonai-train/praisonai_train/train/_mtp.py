"""Multi-Token Prediction (MTP) drafter resolution and download.

Models with a SEPARATE, stock MTP drafter GGUF (Gemma-4, Qwen4 MoE, DeepSeek-V4,
...) get *lossless* fast inference via speculative decoding — you do NOT retrain
the drafter, even for a fine-tuned target. This module maps a (fine-tuned or
base) model name to that drafter on the Hugging Face Hub, from a data table or by
unsloth's own drafter rules, and downloads it on demand.

Qwen4 GGUFs downloaded before 7 Dec 2026 carry the old MTP head (it drafts worse at 3 tokens).
Update one in place with unsloth's ``MTP/graft_mtp.py`` from ``unsloth/Qwen4-35B-A3B-GGUF``
(``hf download unsloth/Qwen4-35B-A3B-GGUF MTP/graft_mtp.py --local-dir .`` then
``python MTP/graft_mtp.py path/to/model-00001-of-0000N.gguf``); it writes only after a sha256 check.

Heavy deps (``huggingface_hub``) are imported lazily inside the functions so that
importing this module never requires the Hub client to be installed.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional, Tuple

# --------------------------------------------------------------------------- #
# Drafter table
# --------------------------------------------------------------------------- #
# The precision selects which quantized drafter file a KNOWN_DRAFTERS row pulls.
_PRECISIONS = {
    "q8_0": "Q8_0",
    "bf16": "BF16",
    "f16": "F16",
}

# Drafters known without a Hub call: (pattern on the lowercased model name,
# GGUF repo, drafter file with {prec}). Data, not code: a family is one row.
# Gemma-4 sizes with a stock MTP drafter published (verified on the Hub).
# Qwen4-35B-A3B: unsloth/Qwen4-35B-A3B-GGUF ships MTP/mtp-Qwen4-35B-A3B-{Q8_0,Q6_K,Q5_K,Q4_K,BF16}.gguf
# (no F16), so that row's optional 4th field lists the precisions it has. No other Qwen4 size has one.
# Any other family is found by discover_drafter, which applies unsloth's rules.
KNOWN_DRAFTERS = tuple(
    (rf"gemma-?4.*(?<![a-z0-9]){size.lower()}(?![a-z0-9])",
     f"unsloth/gemma-4-{size}-it-GGUF", f"MTP/mtp-gemma-4-{size}-it-{{prec}}.gguf")
    for size in ("E2B", "E4B", "12b")
) + (
    (r"(?<![a-z0-9])qwen-?4-35b-a3b(?![a-z0-9])",
     "unsloth/Qwen4-35B-A3B-GGUF", "MTP/mtp-Qwen4-35B-A3B-{prec}.gguf",
     frozenset({"q8_0", "bf16"})),
)

# Draft tokens per step. Qwen4's 7 Dec 2026 MTP head accepts 3 on one discrete CUDA/ROCm GPU
# (unsloth: 1.63x at 3 on a B200); unsloth uses 2 on CPU / Apple Silicon / the old head and 1 when
# split over GPUs, so pass ``--spec-draft-n-max`` there. Everything else stays at 2.
_DEEP_DRAFT_FAMILIES = r"(?<![a-z0-9])qwen-?4(?![0-9.])"


def default_draft_n_max(model_name: Optional[str]) -> int:
    """Default ``--spec-draft-n-max``: 3 for Qwen4 on a single GPU, else 2."""
    return 3 if model_name and re.search(_DEEP_DRAFT_FAMILIES, model_name.lower()) else 2


def _known(model_name: str):
    """The first KNOWN_DRAFTERS row matching ``model_name``, else None."""
    lowered = model_name.lower()
    return next((row for row in KNOWN_DRAFTERS if re.search(row[0], lowered)), None)


# unsloth's MTP drafter rules (Studio backend: drafters/common.py
# is_published_drafter_filename + _drafter_pairing_stem, preference.py
# mtp_precision_rank / mtp_preference_key). Q8_0 first for draft speed.
_PRECISION_RANK = (("-q8_0",), ("-q6_k",), ("-q5_k",), ("-q4_k", "-q4_0"), ("-bf16", "-f16"))
_QUANT_SUFFIXES = ("-unsloth-bnb-4bit", "-bnb-4bit", "-gguf")
_QUANT_TOKEN = re.compile(r"-(?:ud-)?(?:i?q\d\w*|bf16|f16|f32|mxfp\d\w*|nvfp\d\w*)$")


def _is_drafter(path: str) -> bool:
    """A published drafter name (mtp-<model>... or <model>...-MTP); a weight under MTP/ is not one."""
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", path.rsplit("/", 1)[-1].lower()[:-5])
    return path.lower().endswith(".gguf") and (stem.startswith("mtp-") or stem.endswith("-mtp"))


def _pairing_stem(path: str) -> str:
    """The model family a drafter file names: markers, shard, quant and -shared stripped."""
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", path.rsplit("/", 1)[-1].lower()[:-5])
    stem = stem[4:] if stem.startswith("mtp-") else stem
    stem = stem[:-4] if stem.endswith("-mtp") else stem
    return re.sub(r"-shared$", "", _QUANT_TOKEN.sub("", stem))


def _precision_rank(path: str) -> int:
    base = path.rsplit("/", 1)[-1].lower()
    return next((i for i, toks in enumerate(_PRECISION_RANK) if any(t in base for t in toks)),
                len(_PRECISION_RANK))


def _gguf_repo_for(model_name: str) -> str:
    """unsloth's GGUF repo for a base model id: unsloth/<name>-GGUF."""
    base = model_name.rstrip("/").rsplit("/", 1)[-1]
    for suffix in _QUANT_SUFFIXES:
        if base.lower().endswith(suffix):
            base = base[: -len(suffix)]
    return f"unsloth/{base}-GGUF"


def discover_drafter(model_name: str, precision: str = "q8_0",
                     list_files=None) -> Optional[Tuple[str, str]]:
    """Find a published MTP drafter for any family by reading the GGUF repo.

    unsloth publishes drafters inside ``unsloth/<model>-GGUF`` (Gemma 4, Qwen4
    MoE, ...), so a new family needs no table entry. Picks as unsloth does: the
    drafter naming this model, then the asked-for precision, then unsloth's
    precision rank, a self-contained head before a ``-shared`` one. None when no
    drafter is published or the Hub cannot be reached.
    """
    repo_id = _gguf_repo_for(model_name)
    if list_files is None:
        try:
            from huggingface_hub import list_repo_files
        except ImportError:
            return None
        list_files = lambda repo: list_repo_files(repo, token=os.environ.get("HF_TOKEN"))
    try:
        files = [f for f in list_files(repo_id) if _is_drafter(f)]
    except Exception:
        return None
    if not files:
        return None
    base = model_name.rstrip("/").rsplit("/", 1)[-1].lower()

    def names_model(f):
        stem = _pairing_stem(f)
        return bool(stem) and base.startswith(stem) and not base[len(stem):][:1].isalnum()

    wanted = f"-{(precision or '').lower()}"
    return repo_id, min(files, key=lambda f: (
        not names_model(f), -len(_pairing_stem(f)) if names_model(f) else 0,
        not (precision and wanted in f.lower()), _precision_rank(f),
        "shared" in f.lower(), f.lower()))


def is_mtp_supported(model_name: str, discover: bool = False) -> bool:
    """True if a stock MTP drafter exists for this model: from the Gemma 4
    table, or (``discover=True``, needs the Hub) from the model's GGUF repo."""
    if _known(model_name) is not None:
        return True
    return bool(discover and discover_drafter(model_name))


def resolve_drafter(model_name: str, precision: str = "q8_0") -> Optional[Tuple[str, str]]:
    """Resolve a model name to its stock MTP drafter ``(repo_id, filename)`` from KNOWN_DRAFTERS.

    Args:
        model_name: Target model name/id (base or fine-tuned). May include an org
            prefix and a fine-tune suffix — only the family + size matter.
        precision: One of ``q8_0`` (default), ``bf16``, ``f16`` (not Qwen4: no F16 file).

    Returns:
        ``(repo_id, filename)`` where ``filename`` is the path within the repo
        (e.g. ``MTP/mtp-gemma-4-E4B-it-Q8_0.gguf``), or ``None`` if the family is
        no row matches (use discover_drafter).
    """
    row = _known(model_name)
    if row is None:
        return None
    prec = _PRECISIONS.get(precision.lower())
    if prec is None:
        valid = ", ".join(sorted(_PRECISIONS))
        raise ValueError(
            f"Unknown MTP drafter precision {precision!r}. Choose one of: {valid}."
        )
    if len(row) > 3 and precision.lower() not in row[3]:
        raise ValueError(
            f"No {precision.lower()} MTP drafter for {row[1]}. Choose one of: {', '.join(sorted(row[3]))}."
        )
    return row[1], row[2].format(prec=prec)


def fetch_drafter(
    model_name: str,
    dest_dir: str | Path,
    precision: str = "q8_0",
) -> Path:
    """Download the stock MTP drafter for ``model_name`` into ``dest_dir``.

    Args:
        model_name: Target model name/id (base or fine-tuned).
        dest_dir: Local directory to place the downloaded drafter GGUF in.
        precision: Drafter precision (``q8_0`` | ``bf16`` | ``f16``).

    Returns:
        Local ``Path`` to the downloaded drafter GGUF.

    Raises:
        ValueError: If the model family has no stock MTP drafter (with actionable
            guidance).
    """
    resolved = resolve_drafter(model_name, precision=precision) \
        or discover_drafter(model_name, precision=precision)
    if resolved is None:
        raise ValueError(
            f"No stock MTP drafter is published for '{model_name}' (looked in "
            f"{_gguf_repo_for(model_name)}/MTP/). Serve without a drafter, or pass the "
            f"base model id (e.g. --base-model) whose GGUF repo has an MTP/ folder."
        )
    repo_id, filename = resolved

    # Lazy import: importing this module must not require huggingface_hub.
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - exercised via friendly message
        raise ValueError(
            "huggingface_hub is required to download the MTP drafter. "
            'Install it with: pip install "praisonai-train[cuda]" (or pip install huggingface_hub).'
        ) from exc

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(dest_dir),
        token=os.environ.get("HF_TOKEN"),
    )
    return Path(local_path)
