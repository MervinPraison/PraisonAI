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
    - Model provider credentials for --prompt (OPENAI_API_KEY for the default model)

Usage:
    # Read-only tool discovery (default, does not spend credits)
    python examples/mcp/magic_hour_mcp.py --list-tools

    # Run an agent prompt with read-only Magic Hour MCP tools
    python examples/mcp/magic_hour_mcp.py --prompt "Check my Magic Hour account details."
"""

import argparse
import os
import sys

from praisonaiagents import MCP, Agent

MCP_URL = "https://mcp.magichour.ai/?profile=core"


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
        help="Run a PraisonAI Agent with read-only Magic Hour MCP tools.",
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

    read_only_prompt = bool(args.prompt) and not args.list_tools
    read_only_tools = [
        "get_account_info",
        "wait_for_image_project",
        "wait_for_video_project",
        "wait_for_audio_project",
    ]

    with MCP(
        MCP_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=60,
        allowed_tools=read_only_tools if read_only_prompt else None,
    ) as magic_hour_mcp:
        tools = magic_hour_mcp.get_tools()
        if not tools:
            print(
                f"Error: No tools discovered from Magic Hour MCP at {MCP_URL}. "
                "Verify MAGIC_HOUR_API_KEY and network connectivity.",
                file=sys.stderr,
            )
            return 1

        if not read_only_prompt:
            tool_names = sorted(getattr(t, "__name__", str(t)) for t in tools)
            print(f"Connected to {MCP_URL} ({len(tool_names)} tools):")
            for name in tool_names:
                print(f"  - {name}")
            return 0

        agent = Agent(
            name="MagicHourMediaAgent",
            instructions=(
                "Check the Magic Hour account or an existing project. "
                "For project checks, ask for the project ID if it is missing. "
                "Report the status returned by the tool, and include the download URL if available."
            ),
            llm=args.llm,
            tools=magic_hour_mcp,
        )
        result = agent.start(args.prompt, stream=False)
        if not result:
            print("Error: The agent returned no response.", file=sys.stderr)
            return 1
        print(result)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
