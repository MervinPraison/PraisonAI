# REA MCP Cookbook (`morluto/rea` v7.1.0) — Clean-Room Two-Agent Isolation

This standalone, opt-in cookbook shows how to connect PraisonAI to the
[`morluto/rea`](https://github.com/morluto/rea) (v7.1.0) MCP server using
`praisonaiagents.mcp.MCP`, while enforcing **strict clean-room two-agent
isolation**.

> **Optional integration:** `praisonai.computer` and `praisonaiagents` do not
> depend on REA. Install and run REA only when you have authorization to
> analyze a target binary, Electron bundle, or desktop application.

## Why These Environment Variables

```bash
export REA_MCP_TOOL_FAMILIES="native,artifact,electron,application,session"
export REA_MCP_OUTPUT_SCHEMA_PROFILE="off"
```

- `REA_MCP_TOOL_FAMILIES="native,artifact,electron,application,session"` —
  scopes the exposed MCP tool surface to the five desktop/binary analysis
  families needed by the analyst agent instead of flooding the model context.
- `REA_MCP_OUTPUT_SCHEMA_PROFILE="off"` — disables verbose structured output
  schemas that can bloat tool definitions or trigger strict schema rejection in
  some LLM providers.

## Strict Clean-Room Two-Agent Isolation

Clean-room workflows require an architectural firewall between analysis and
re-implementation so implementation code is derived **solely** from an
implementation-independent functional specification:

```text
┌───────────────────────────────────────┐
│  Agent 1: REA Analyst (Tainted Room)  │
│  - Has REA MCP tools                  │
│  - Inspects binary / Electron / app   │
│  - Outputs ONLY high-level behavior   │
│    specification (protocols, states,  │
│    UX contracts — NO code/offsets)    │
└───────────────────┬───────────────────┘
                    │  Human review & sanitization gate
                    ▼
┌───────────────────────────────────────┐
│  Agent 2: Clean-Room Implementer      │
│  - ZERO REA MCP tools                 │
│  - ZERO access to target binaries,    │
│    disassembly, or raw dumps          │
│  - Fresh context + separate session   │
│  - Implements strictly from spec      │
└───────────────────────────────────────┘
```

### Isolation Rules Enforced by `rea_analyst.py`

1. **Disjoint tool sets:** Only `rea_analyst` receives the `MCP(...)` handle;
   `clean_room_implementer` has `tools=[]` and never sees the MCP server.
2. **Disjoint memory & sessions:** The two agents never share `memory`,
   `chat_history`, or `session_id`.
3. **Human sanitization gate:** By default, `rea_analyst.py` writes the
   functional spec to a review file and stops before invoking the clean-room
   implementer unless `--run-implementer` is explicitly passed after review.
4. **Prompt discipline:** The analyst is instructed to strip disassembly,
   decompiled code, symbols, and proprietary strings from the spec.

## Prerequisites

1. Install PraisonAI Agents with MCP support:
   ```bash
   pip install "praisonaiagents[mcp]"
   ```
2. Install `morluto/rea` v7.1.0 (ensure `rea-mcp` is on `PATH`, or pass
   `--rea-command` / `REA_MCP_COMMAND`).

## Usage

```bash
# Dry-run: verify configuration and clean-room boundaries without launching REA
python examples/cookbooks/rea_mcp/rea_analyst.py --dry-run

# Phase 1 only (recommended): generate a functional spec for human review
python examples/cookbooks/rea_mcp/rea_analyst.py \
  --target /path/to/authorized-sample \
  --spec-out /tmp/clean_room_spec.md

# Phase 2 (after human review confirms spec is free of proprietary artifacts):
python examples/cookbooks/rea_mcp/rea_analyst.py \
  --spec-in /tmp/clean_room_spec.md \
  --run-implementer
```
