"""Guard the ``praisonaiagents`` floor for the bot-loop chain budget.

``BotLoopGuard.note_human`` and ``observe(conversation_id=...)`` are added to
the core tree by the same change that wires them into the bot. They are not in
any published core release yet (1.8.9 is the latest and does not contain
them), so the bot floor cannot name a released version. Until the first core
release after 1.8.9 ships them, ``MessageHookMixin.bot_loop_allows`` keeps the
older-core fallback covered by ``test_bot_loop_wiring.py``.

Once the core tree is versioned past 1.8.9 and still contains ``note_human``,
this test requires the bot floor to include that version. That prevents the
floor from silently drifting back to a core release without the chain budget.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

BOT_ROOT = Path(__file__).resolve().parents[2]
AGENTS_ROOT = BOT_ROOT.parent / "praisonai-agents"
BOT_PYPROJECT = BOT_ROOT / "pyproject.toml"
AGENTS_PYPROJECT = AGENTS_ROOT / "pyproject.toml"
CORE_SILENCE = AGENTS_ROOT / "praisonaiagents" / "bots" / "silence.py"

# 1.7.6 is the floor that provides the pair-budget half of BotLoopGuard.
BOT_LOOP_GUARD_BASELINE = (1, 7, 6)
# Latest published core that predates the chain-budget API (verified on PyPI:
# both 1.8.8 and 1.8.9 wheels lack note_human/conversation_id).
LAST_CORE_WITHOUT_CHAIN_BUDGET = (1, 8, 9)


def _parse_version(value: str) -> tuple[int, int, int]:
    parts = value.split(".")
    assert len(parts) == 3, f"expected X.Y.Z, got {value!r}"
    return tuple(int(part) for part in parts)  # type: ignore[return-value]


def _project_version(pyproject: Path) -> tuple[int, int, int]:
    match = re.search(
        r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.MULTILINE
    )
    assert match, f"no project version in {pyproject}"
    return _parse_version(match.group(1))


def _agents_floor() -> tuple[int, int, int]:
    text = BOT_PYPROJECT.read_text(encoding="utf-8")
    match = re.search(r'"praisonaiagents>=(\d+)\.(\d+)\.(\d+)"', text)
    assert match, "praisonaiagents lower bound is not declared in pyproject.toml"
    return tuple(int(part) for part in match.groups())  # type: ignore[return-value]


def test_floor_keeps_the_bot_loop_guard_baseline():
    """The bot must not admit a core that predates BotLoopGuard.observe."""
    assert _agents_floor() >= BOT_LOOP_GUARD_BASELINE


def test_floor_covers_the_chain_budget_once_core_version_advances():
    """After the first release with note_human, the floor must include it."""
    if not AGENTS_PYPROJECT.exists() or not CORE_SILENCE.exists():
        pytest.skip("monorepo sibling praisonai-agents is not available")
    core_version = _project_version(AGENTS_PYPROJECT)
    source = CORE_SILENCE.read_text(encoding="utf-8")
    if "def note_human" not in source:
        pytest.skip("core tree does not contain the chain-budget API yet")
    if core_version <= LAST_CORE_WITHOUT_CHAIN_BUDGET:
        pytest.skip(
            "chain-budget API is in the unreleased core tree; the older-core "
            "fallback in MessageHookMixin covers published cores until the "
            "first release after 1.8.9"
        )

    floor = _agents_floor()
    assert floor >= core_version, (
        "praisonaiagents>=" + ".".join(map(str, floor)) + " admits core releases "
        "without BotLoopGuard.note_human; raise it to at least "
        + ".".join(map(str, core_version))
    )
