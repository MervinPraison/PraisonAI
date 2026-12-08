"""
Floo MCP Example.

This example demonstrates how to connect a PraisonAI agent to Floo, a
remote MCP server that lets agents build and run production web apps:
hosting, Postgres, auth, scheduled jobs and storage, managed through MCP.

Floo is a remote server, so there is nothing to install or run locally.
It speaks Streamable HTTP and authenticates with OAuth or with a Floo
API key sent as an Authorization: Bearer header.

Requirements:
    - pip install praisonaiagents[mcp]
    - OPENAI_API_KEY environment variable set
    - FLOO_KEY environment variable set (your Floo API key)

Usage:
    python floo_mcp.py

Docs: https://getfloo.com/docs/guides/mcp
"""

from praisonaiagents import Agent, MCP
import os


def main():
    # Check for API keys
    if not os.environ.get("OPENAI_API_KEY"):
        print("Please set OPENAI_API_KEY environment variable")
        return
    if not os.environ.get("FLOO_KEY"):
        print("Please set FLOO_KEY environment variable")
        return

    # Connect to Floo's remote MCP server over Streamable HTTP.
    # Passing the API key as a Bearer header is the non-interactive
    # option; omit the headers argument to use OAuth instead
    # (run `praisonai mcp auth floo` once from a terminal first).
    floo_mcp = MCP(
        "https://api.getfloo.com/mcp",
        timeout=60,
        headers={"Authorization": f"Bearer {os.environ['FLOO_KEY']}"},
    )

    # Create an agent with Floo's tools (list_orgs, list_apps,
    # create_app, plan_deploy, list_deploys, get_logs, set_env_var, ...)
    agent = Agent(
        name="FlooDeployer",
        instructions="""You deploy and run web apps on Floo.
        When given an app to ship:
        1. Use list_orgs and list_apps to see what already exists
        2. Use create_app and plan_deploy before deploying anything
        3. Use get_logs to check a deploy worked, and report what you did""",
        model="openai/gpt-4o-mini",
        tools=floo_mcp
    )

    # Show available tools
    print("=" * 60)
    print("Floo MCP Example")
    print("=" * 60)
    print("\nAvailable tools:")
    formatted_tools = agent._format_tools_for_completion(agent.tools)
    for tool in formatted_tools:
        print(f"  - {tool['function']['name']}: {tool['function']['description'][:50]}...")

    # Example queries
    queries = [
        "List my Floo orgs and the apps in them.",
        "Show the most recent deploys and check the logs for failures.",
    ]

    print("\n" + "=" * 60)
    print("Running queries...")
    print("=" * 60)

    for i, query in enumerate(queries, 1):
        print(f"\n--- Query {i} ---")
        print(f"Question: {query}\n")

        try:
            response = agent.chat(query)
            print(f"Response:\n{response}")
        except Exception as e:
            print(f"Error: {e}")

        print("-" * 40)

    # Clean up
    floo_mcp.shutdown()
    print("\nDone!")


if __name__ == "__main__":
    main()
