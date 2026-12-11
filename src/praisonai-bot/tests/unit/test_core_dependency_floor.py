"""Keep the minimum core version needed to configure bot loop protection."""

import re
from pathlib import Path


def test_floor_covers_bot_loop_configuration():
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    dependency = re.search(
        r'"praisonaiagents>=(\d+)\.(\d+)\.(\d+)"',
        pyproject.read_text(encoding="utf-8"),
    )
    assert dependency, "praisonaiagents lower bound is missing from pyproject.toml"
    # 1.7.9 was the first release with allow_bots and bot_loop_protection.
    assert tuple(map(int, dependency.groups())) >= (1, 7, 9)
