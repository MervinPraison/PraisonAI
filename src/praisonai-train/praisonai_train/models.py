"""What models this actually supports.

`model_name` was a free-text string with no validation anywhere. A typo was
caught by Hugging Face — after the CLI had accepted it, after the environment
was built, sometimes after a partial download. And nothing told a new user
which models work: `config.yaml` offers exactly one example, from the
Llama-3.1 era.

Unsloth already maintains the list — `unsloth/models/mapper.py` has 246
distinct 4-bit repos and is updated with every release. So this reads that at
runtime rather than vendoring a copy, because a hand-written catalog is stale
the day it is written. `CURATED` is the fallback for when unsloth is not
installed (the CLI is importable without the training extra) and the starting
point for `praisonai-train models` with no filter.
"""

from __future__ import annotations

import difflib
import functools
import importlib.util
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# A small, deliberately opinionated starting set: one current model per family,
# sized to fit a single 24 GB card in 4-bit. Not a substitute for the mapper --
# a signpost for someone who has not chosen yet, and the fallback catalog when
# unsloth is not installed. Every entry is a real Hub repo under unsloth/.
CURATED = (
    "unsloth/Qwen3.5-4B",
    "unsloth/gemma-4-E4B-it-unsloth-bnb-4bit",
    "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
    "unsloth/Qwen3-8B-unsloth-bnb-4bit",
    "unsloth/Phi-4-mini-instruct-unsloth-bnb-4bit",
    "unsloth/Ministral-3-8B-Instruct-2512-unsloth-bnb-4bit",
    "unsloth/gpt-oss-20b-unsloth-bnb-4bit",
    "unsloth/gemma-4-E2B-it-unsloth-bnb-4bit",
    "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
)

# Every table unsloth's mapper exposes. Keys and values both name loadable
# repos: a 16-bit mirror or an FP8 checkpoint often appears only as a value.
_MAPPER_TABLES = (
    "INT_TO_FLOAT_MAPPER",
    "FLOAT_TO_INT_MAPPER",
    "MAP_TO_UNSLOTH_16bit",
    "FLOAT_TO_FP8_BLOCK_MAPPER",
    "FLOAT_TO_FP8_ROW_MAPPER",
)


def _mapper_namespace():
    """unsloth's model tables, without importing unsloth.

    ``import unsloth.models.mapper`` runs ``unsloth/__init__.py`` first, which
    imports torch and patches transformers; on a host without a GPU (a Mac, CI)
    that raises things other than ImportError. ``mapper.py`` itself is plain
    data, so it is located with ``find_spec`` (which does not execute the
    package) and evaluated on its own. A mapper someone already imported is
    used as is. Returns None when there is nothing readable.
    """
    loaded = sys.modules.get("unsloth.models.mapper")
    if loaded is not None:
        return vars(loaded)
    try:
        spec = importlib.util.find_spec("unsloth")
    except Exception as exc:  # a broken install must not break validation
        logger.debug("unsloth lookup failed: %s", exc)
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    for root in spec.submodule_search_locations:
        path = Path(root) / "models" / "mapper.py"
        if not path.is_file():
            continue
        namespace = {"__name__": "praisonai_train._unsloth_mapper"}
        try:
            exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
        except Exception as exc:
            logger.debug("could not read %s: %s", path, exc)
            return None
        return namespace
    return None


def _names_from(namespace) -> set:
    names = set()
    for table in _MAPPER_TABLES:
        mapping = namespace.get(table)
        if not isinstance(mapping, dict):
            continue
        for key, value in mapping.items():
            for item in (key, *(value if isinstance(value, (tuple, list)) else (value,))):
                if isinstance(item, str) and "/" in item:
                    names.add(item)
    return names


@functools.lru_cache(maxsize=1)
def known_models() -> tuple:
    """Every model unsloth maps (plus CURATED), or CURATED alone without unsloth.

    The mapper stores a lower-cased copy of most names; the display keeps the
    original spelling and drops the lower-cased duplicate. Cached: this is
    consulted on every config validation.
    """
    namespace = _mapper_namespace()
    if not namespace:
        return tuple(CURATED)
    names = _names_from(namespace) | set(CURATED)
    by_lower = {}
    for name in sorted(names):
        # sorted() puts upper case first, so the original spelling wins.
        by_lower.setdefault(name.lower(), name)
    return tuple(sorted(by_lower.values()))


def is_known(name: str) -> bool:
    """Case-insensitive: unsloth's own loader lower-cases before it looks up."""
    if not name:
        return False
    target = name.lower()
    return any(target == known.lower() for known in known_models())


def suggest(name: str, n: int = 3, cutoff: float = 0.6) -> list:
    """Close matches for a name that is not in the catalog.

    Matched on the repo name rather than the full id, so a right model under
    the wrong org still surfaces -- `meta-llama/...` should suggest the unsloth
    mirror of the same thing.
    """
    if not name:
        return []
    target = name.rsplit("/", 1)[-1].lower()
    catalog = known_models()
    by_repo = {n.rsplit("/", 1)[-1].lower(): n for n in catalog}
    hits = difflib.get_close_matches(target, list(by_repo), n=n, cutoff=cutoff)
    return [by_repo[h] for h in hits]


def describe_unknown(name: str) -> str:
    """The message for a model we cannot vouch for.

    Deliberately a warning rather than a refusal: unsloth loads plenty of
    models it does not map (loader.py falls through to the generic path), so
    refusing would block working configurations. It says what it does not know
    and offers the nearest thing.

    A name under ``unsloth/`` that the map lacks is usually just newer than the
    installed unsloth release (Qwen3.5, Qwen4 were), so that case says so
    instead of suggesting the model may not exist.
    """
    if name.lower().startswith("unsloth/"):
        # Only a near-identical name is offered as a typo: a new family
        # (Qwen4-35B-A3B) loosely resembles an old one (Qwen3-30B-A3B) and
        # suggesting that would steer the user to the wrong model.
        close = suggest(name, cutoff=0.9)
        lines = []
        if close:
            lines.append("Did you mean: " + ", ".join(close) + "?")
        lines.append(f"'{name}' is not in the installed unsloth's model map; that is "
                     "normal for a model newer than this unsloth release, and unsloth "
                     "loads it through its generic path. If loading fails, upgrade: "
                     "pip install -U unsloth unsloth_zoo.")
        return " ".join(lines)
    close = suggest(name)
    lines = [f"'{name}' is not in unsloth's model list, so it may not load."]
    if close:
        lines.append("Did you mean: " + ", ".join(close) + "?")
    else:
        lines.append("Known-good starting points: " + ", ".join(CURATED[:3]) + ".")
    lines.append("Run `praisonai-train models` to see the full list.")
    return " ".join(lines)
