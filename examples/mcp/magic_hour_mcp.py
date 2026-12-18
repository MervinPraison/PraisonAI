"""
Magic Hour Hosted Streamable HTTP MCP Example.

This example demonstrates how to connect PraisonAI Agents to Magic Hour's
hosted Streamable HTTP MCP server (https://mcp.magichour.ai/?profile=core)
using Bearer API key authentication.

Resources:
    - Magic Hour MCP: https://magichour.ai/mcp
    - PraisonAI Integration Guide: https://docs.magichour.ai/integration/praisonai
    - API Keys: https://magichour.ai/developer?tab=api-keys

Requirements:
    - pip install "praisonaiagents[mcp]"
    - MAGIC_HOUR_API_KEY environment variable set
    - OPENAI_API_KEY environment variable set (only when running --prompt)

Usage:
    # Read-only tool discovery (default, does not spend credits)
    python examples/mcp/magic_hour_mcp.py --list-tools

    # Run an agent prompt against Magic Hour MCP
    python examples/mcp/magic_hour_mcp.py --prompt "Check my Magic Hour account details."
"""

import argparse
import os
import sys

from praisonaiagents import Agent, MCP

DEFAULT_MCP_URL = "https://mcp.magichour.ai/?profile=core"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Connect PraisonAI Agents to Magic Hour's hosted Streamable HTTP MCP server."
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="List discovered Magic Hour MCP tools and exit without calling an LLM (default when --prompt is omitted).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Prompt to run with a PraisonAI Agent connected to Magic Hour MCP.",
    )
    parser.add_argument(
        "--llm",
        type=str,
        default="gpt-4o-mini",
        help="Model identifier for the PraisonAI Agent (default: gpt-4o-mini).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    api_key = os.environ.get("MAGIC_HOUR_API_KEY", "").strip()
    if not api_key:
        print(
            "Error: MAGIC_HOUR_API_KEY is required. "
            "Create one at https://magichour.ai/developer?tab=api-keys",
            file=sys.stderr,
        )
        return 1

    mcp_url = os.environ.get("MAGIC_HOUR_MCP_URL", DEFAULT_MCP_URL).strip() or DEFAULT_MCP_URL

    with MCP(
        mcp_url,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=60,
    ) as magic_hour_mcp:
        tools = magic_hour_mcp.get_tools()
        if not tools:
            print(
                f"Error: No tools discovered from Magic Hour MCP at {mcp_url}. "
                "Verify MAGIC_HOUR_API_KEY and network connectivity.",
                file=sys.stderr,
            )
            return 1

        if args.list_tools or not args.prompt:
            tool_names = sorted(getattr(t, "__name__", str(t)) for t in tools)
            print(f"Connected to {mcp_url} ({len(tool_names)} tools):")
            for name in tool_names:
                print(f"  - {name}")
            return 0

        if not os.environ.get("OPENAI_API_KEY", "").strip():
            print(
                "Error: OPENAI_API_KEY is required when running with --prompt.",
                file=sys.stderr,
            )
            return 1

        agent = Agent(
            name="MagicHourMediaAgent",
            instructions=(
                "You create and edit AI images, videos, and audio using Magic Hour MCP tools. "
                "Call each creation tool at most once per request because generation consumes credits. "
                "Omit resolution unless the user explicitly requests one so each tool uses its default. "
                "Retain the returned project ID, poll until terminal status, and return the signed download URL."
            ),
            llm=args.llm,
            tools=magic_hour_mcp,
        )
        result = agent.start(args.prompt)
        print(result)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
