"""Keep the bot on the core baseline used for automatic room routing."""

import re
from pathlib import Path


def test_core_floor_covers_room_routing():
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    dependency = re.search(
        r'"praisonaiagents>=(\d+)\.(\d+)\.(\d+)"',
        pyproject.read_text(encoding="utf-8"),
    )
    assert dependency, "praisonaiagents lower bound is missing from pyproject.toml"
    # Match the supported PraisonAI 4.9 baseline for the room planner extension.
    assert tuple(map(int, dependency.groups())) >= (1, 9, 0)
