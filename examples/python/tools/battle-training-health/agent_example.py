#!/usr/bin/env python3
"""PraisonAI agent example: battle.training bot health (read-only).

Disclosure: submitted as part of a paid promotion campaign for
battle.training via promotedby.ai. Community example, not official.

Setup: pip install praisonaiagents  (plus your model provider key)
Usage: python agent_example.py [bot-name]
"""
import sys

from battle_training_health import build_agent

if __name__ == "__main__":
    bot = sys.argv[1] if len(sys.argv) > 1 else "house-starter"
    result = build_agent().start(f"Report the current health of battle.training bot {bot}.")
    if result:
        print(result)
