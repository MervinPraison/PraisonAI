"""Monorepo bootstrap for optional ``praisonai_code``."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_praisonai_code() -> None:
    """Optional code-tier imports (tool resolver, llm env) when co-installed."""
    try:
        import praisonai_code  # noqa: F401
        return
    except ImportError:
        pass

    bot_src = Path(__file__).resolve().parents[1]
    code_src = bot_src.parent / "praisonai-code"
    if (code_src / "praisonai_code").is_dir():
        root = str(code_src)
        if root not in sys.path:
            sys.path.insert(0, root)
