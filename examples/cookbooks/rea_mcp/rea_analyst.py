"""Standalone optional REA (morluto/rea v7.1.0) MCP cookbook.

Demonstrates connecting ``praisonaiagents.mcp.MCP`` to ``morluto/rea`` with:
- ``REA_MCP_TOOL_FAMILIES="native,artifact,electron,application,session"``
- ``REA_MCP_OUTPUT_SCHEMA_PROFILE="off"``

Enforces **strict clean-room two-agent isolation**:
1. ``build_rea_analyst()`` — holds the REA MCP tools and produces ONLY a
   high-level functional specification (no decompiled code, symbols, or raw
   binary artifacts).
2. ``build_clean_room_implementer()`` — has ZERO access to REA MCP tools,
   binaries, or the analyst's chat history, and works strictly from a
   human-reviewed functional specification.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

from praisonaiagents import Agent
from praisonaiagents.mcp import MCP

REA_VERSION = "7.1.0"
DEFAULT_REA_ENV: Dict[str, str] = {
    "REA_MCP_TOOL_FAMILIES": "native,artifact,electron,application,session",
    "REA_MCP_OUTPUT_SCHEMA_PROFILE": "off",
}


def build_rea_mcp_env(overrides: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Build the environment passed to the ``morluto/rea`` v7.1.0 MCP server."""
    env = dict(os.environ)
    env.update(DEFAULT_REA_ENV)
    if overrides:
        env.update(overrides)
    return env


def create_rea_mcp(
    command: Optional[str] = None,
    args: Optional[List[str]] = None,
    env_overrides: Optional[Dict[str, str]] = None,
) -> MCP:
    """Create an ``MCP`` client pointing at a local ``morluto/rea`` v7.1.0 server."""
    rea_cmd = command or os.getenv("REA_MCP_COMMAND", "rea-mcp")
    rea_args = list(args) if args is not None else []
    return MCP(
        command=rea_cmd,
        args=rea_args,
        env=build_rea_mcp_env(env_overrides),
        server_name="rea",
    )


def build_rea_analyst(
    mcp_client: MCP,
    *,
    llm: Optional[str] = None,
) -> Agent:
    """Agent 1 (Tainted Room): inspects authorized targets and writes a pure spec."""
    return Agent(
        name="rea-analyst",
        role="Clean-Room Specification Analyst",
        instructions=(
            "You are the analysis-side agent in a strict clean-room workflow. "
            "Use the REA MCP tools (native, artifact, electron, application, session) "
            "to analyze ONLY the authorized target provided by the user. "
            "Output a clean, implementation-independent functional specification "
            "describing observable behavior, wire/IPC contracts, and edge cases. "
            "STRICT RULE: Never include decompiled source, disassembly listings, "
            "memory offsets, private symbol names, or proprietary string literals "
            "in the specification."
        ),
        llm=llm or os.getenv("PRAISONAI_MODEL", "gpt-4o-mini"),
        tools=mcp_client,
    )


def build_clean_room_implementer(*, llm: Optional[str] = None) -> Agent:
    """Agent 2 (Clean Room): zero REA access, implements strictly from reviewed spec."""
    return Agent(
        name="clean-room-implementer",
        role="Clean-Room Software Implementer",
        instructions=(
            "You are the implementation-side agent in a strict clean-room workflow. "
            "You have NO access to original binaries, disassembly, or REA tools. "
            "Design and implement clean, original, well-tested code strictly from "
            "the human-reviewed functional specification supplied in the prompt."
        ),
        llm=llm or os.getenv("PRAISONAI_MODEL", "gpt-4o-mini"),
        tools=[],
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"REA v{REA_VERSION} MCP clean-room two-agent cookbook"
    )
    parser.add_argument(
        "--target",
        default="",
        help="Path to authorized target binary/app for Phase 1 analysis.",
    )
    parser.add_argument(
        "--spec-out",
        default="clean_room_spec.md",
        help="Where Phase 1 writes the sanitized functional spec for human review.",
    )
    parser.add_argument(
        "--spec-in",
        default="",
        help="Human-reviewed functional spec file for Phase 2 clean-room implementation.",
    )
    parser.add_argument(
        "--run-implementer",
        action="store_true",
        help="Run Phase 2 clean-room implementer on --spec-in (separate from REA MCP).",
    )
    parser.add_argument(
        "--rea-command",
        default=os.getenv("REA_MCP_COMMAND", "rea-mcp"),
        help="Executable for morluto/rea v7.1.0 MCP server (default: rea-mcp).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print verified REA MCP env and clean-room isolation config without executing.",
    )
    args = parser.parse_args(argv)

    if args.dry_run:
        print(f"[dry-run] REA MCP version target: morluto/rea v{REA_VERSION}")
        print(f"[dry-run] REA command: {args.rea_command}")
        for key, value in DEFAULT_REA_ENV.items():
            print(f"[dry-run] env {key}={value}")
        print("[dry-run] Clean-room isolation: rea-analyst (MCP) != clean-room-implementer (tools=[])")
        return 0

    if args.run_implementer:
        spec_path = Path(args.spec_in or args.spec_out)
        if not spec_path.is_file():
            print(f"Error: reviewed spec file not found: {spec_path}", file=sys.stderr)
            return 1
        spec_text = spec_path.read_text(encoding="utf-8")
        implementer = build_clean_room_implementer()
        result = implementer.start(
            "Implement a clean-room module that satisfies this reviewed specification:\n\n"
            + spec_text
        )
        print(result)
        return 0

    if not args.target:
        print(
            "Error: provide --target for Phase 1 analysis, --spec-in --run-implementer "
            "for Phase 2, or --dry-run to inspect config.",
            file=sys.stderr,
        )
        return 2

    rea_mcp = create_rea_mcp(command=args.rea_command)
    analyst = build_rea_analyst(rea_mcp)
    spec = analyst.start(
        f"Analyze the authorized target at {args.target!r} and produce an "
        "implementation-independent functional specification (no code, offsets, or disassembly)."
    )
    out_path = Path(args.spec_out)
    out_path.write_text(str(spec), encoding="utf-8")
    print(f"Functional spec written to {out_path}. Review and sanitize before Phase 2.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
