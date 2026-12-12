"""Keep the bot on the core baseline used for automatic room routing."""

from pathlib import Path


def test_core_floor_covers_room_routing():
    package = Path(__file__).resolve().parents[2]
    # 1.8.13 is the first published planner that accepts the lead argument.
    requirement = "praisonaiagents>=1.8.13"
    assert f'"{requirement}"' in (package / "pyproject.toml").read_text(encoding="utf-8")
    assert f"`{requirement}`" in (package / "README.md").read_text(encoding="utf-8")
