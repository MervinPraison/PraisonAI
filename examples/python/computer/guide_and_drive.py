"""Desktop visual guidance and gated computer-use example.

Install:
    pip install praisonai

Usage:
    # Safe mock dry-run (no live screen capture or LLM call required):
    python examples/python/computer/guide_and_drive.py --dry-run

    # Live visual guidance (default safe mode: highlights UI, never clicks):
    python examples/python/computer/guide_and_drive.py --prompt "Show me how to export settings"

    # Gated drive mode (clicks/types only after on-screen confirmation):
    python examples/python/computer/guide_and_drive.py --mode drive --prompt "Open Preferences"
"""

from __future__ import annotations

import argparse
import os
import sys

from praisonaiagents import Agent
from praisonai.computer import ComputerTools, MockComputerDriver


def build_agent(*, mode: str = "guide", use_mock: bool = False, model: str | None = None) -> Agent:
    """Create a PraisonAI Agent wired with ``ComputerTools``."""
    driver = MockComputerDriver() if use_mock else None
    tools = ComputerTools(mode=mode, driver=driver) if driver is not None else ComputerTools(mode=mode)

    instructions = (
        "You are a real-time desktop visual guide. Observe the screen first, "
        "highlight the exact control with overlay annotations, and give clear "
        "step-by-step instructions. Never perform destructive actions without "
        "explicit user confirmation."
    )
    if mode in ("drive", "background"):
        instructions += (
            " You may execute gated computer actions when explicitly requested "
            "and confirmed by the user."
        )

    return Agent(
        name="desktop-guide",
        role="Desktop Visual Guide",
        instructions=instructions,
        model=model or os.getenv("PRAISONAI_MODEL", "gpt-4o-mini"),
        tools=tools,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PraisonAI Computer Use guide/drive example")
    parser.add_argument(
        "--mode",
        choices=("dry-run", "guide", "background", "drive"),
        default="guide",
        help="Execution mode: 'dry-run', 'guide' (overlay-only, default), 'background', or 'drive' (gated input).",
    )
    parser.add_argument(
        "--prompt",
        default="Inspect the current screen and point out the primary action button.",
        help="Task prompt for the agent.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify Agent + ComputerTools wiring with MockComputerDriver without calling an LLM.",
    )
    args = parser.parse_args(argv)

    agent = build_agent(mode=args.mode, use_mock=args.dry_run)
    if args.dry_run:
        print(
            f"[dry-run] Agent {agent.name!r} ready in mode={args.mode!r} "
            f"with MockComputerDriver."
        )
        return 0

    response = agent.start(args.prompt)
    print(response)
    return 0


if __name__ == "__main__":
    sys.exit(main())
