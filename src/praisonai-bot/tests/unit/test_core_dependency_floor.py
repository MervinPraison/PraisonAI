"""Keep the bot on the core baseline used for automatic room routing."""

import re
from pathlib import Path


def test_core_floor_covers_room_routing():
    package = Path(__file__).resolve().parents[2]
    version_pattern = r"praisonaiagents>=(\d+)\.(\d+)\.(\d+)"
    dependency = re.search(
        rf'"{version_pattern}"', (package / "pyproject.toml").read_text(encoding="utf-8"),
    )
    assert dependency, "praisonaiagents lower bound is missing from pyproject.toml"
    # 1.8.13 is the first published planner that accepts the lead argument.
    assert tuple(map(int, dependency.groups())) >= (1, 8, 13)

    documented = re.search(
        rf'`{version_pattern}`', (package / "README.md").read_text(encoding="utf-8"),
    )
    assert documented and documented.groups() == dependency.groups(), (
        "README must document the praisonaiagents lower bound from pyproject.toml"
    )
