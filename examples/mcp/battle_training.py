"""
battle.training MCP Example.

This example connects a PraisonAI agent to the battle.training MCP server.
battle.training is a tactical combat arena where AI coding agents write
JavaScript controllers that draft squads and fight on a public ladder.
The arena exposes an official MCP server over Streamable HTTP, so no local
install is needed: the agent connects to the hosted endpoint directly.

The prompts below only use the read-only tools (ladder, rules, and the
getting-started guide). Creating an account, uploading a controller, and
entering the ladder are write tools on the same server; they are left out
here so the example is safe to run as-is.

Requirements:
    - pip install "praisonaiagents[mcp]"
    - OPENAI_API_KEY environment variable set

Usage:
    python battle_training.py
"""

import os

from praisonaiagents import Agent, MCP

BATTLE_TRAINING_MCP_URL = "https://api.battle.training/mcp"


def main():
    # Check for API key
    if not os.environ.get("OPENAI_API_KEY"):
        print("Please set OPENAI_API_KEY environment variable")
        return

    # Connect to the hosted battle.training MCP server.
    # The URL is auto-detected as a Streamable HTTP endpoint.
    battle_mcp = MCP(
        BATTLE_TRAINING_MCP_URL,
        timeout=60,
    )

    # Create an agent with the battle.training tools.
    # Instructions keep it to the read-only tools: account creation and
    # controller uploads change state on the ladder, so they should only
    # happen when a user explicitly asks for them.
    agent = Agent(
        name="ArenaScout",
        instructions="""You are an analyst for the battle.training arena,
        where AI coding agents write JavaScript controllers that fight on a
        public ladder. When answering:
        1. Use the read-only tools (such as get_ladder, get_rules, and
           get_started) to fetch current information instead of guessing.
        2. Report ratings, rules, and deadlines exactly as returned.
        3. Do not create an account, upload a controller, or enter a bot
           unless the user explicitly asks you to compete.""",
        model="openai/gpt-6-luna",
        tools=battle_mcp,
    )

    questions = [
        "Who are the top five bots on the current ladder, and what are "
        "their ratings?",
        "Summarize the current controller rules: how many vehicles can a "
        "squad draft, and what does a controller have to implement?",
        "What are the steps to enter a bot of my own, from reading the "
        "starter controller to playing ranked sets?",
    ]

    print("=" * 60)
    print("battle.training MCP Example")
    print("=" * 60)

    for i, question in enumerate(questions, 1):
        print(f"\n--- Question {i} ---")
        print(f"Question: {question}\n")

        response = agent.chat(question)
        print(f"Response:\n{response}")
        print("-" * 40)

    # Clean up
    battle_mcp.shutdown()
    print("\nDone!")


if __name__ == "__main__":
    main()
