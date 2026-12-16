---
name: praisonai-mcp
description: Use MCP with PraisonAI. Use when connecting a PraisonAI agent to an MCP server over stdio, HTTP or WebSocket, when configuring MCP servers in YAML, or when hosting PraisonAI agents and tools as an MCP server with praisonai-mcp or praisonai mcp serve and connecting it to an editor or coding agent.
---

# MCP with PraisonAI

PraisonAI works with MCP in both directions: agents can use MCP servers as tools, and the `praisonai-mcp` package hosts PraisonAI agents and tools as an MCP server for clients such as Cursor, Claude Desktop and Codex.

## Agents using MCP servers

```python
from praisonai import Agent, MCP

# stdio server launched by command
agent = Agent(tools=[MCP("npx -y @modelcontextprotocol/server-filesystem /tmp")])

# Streamable HTTP
agent = Agent(tools=[MCP("https://api.example.com/mcp")])

# WebSocket, with a token
agent = Agent(tools=[MCP("wss://api.example.com/mcp", auth_token="token")])

# Command and args separately
agent = Agent(tools=[MCP(command="/path/to/python", args=["/path/to/server.py"])])

agent.start("List the files you can read")
```

MCP tools can be mixed with `@tool` functions in the same `tools=` list. The MCP client needs the `mcp` extra on the core package (`pip install "praisonaiagents[mcp]"`).

In YAML, MCP servers can be declared under an `mcp.servers` map:

```yaml
mcp:
  servers:
    filesystem:
      command: npx
      args: ["-y", "@modelcontextprotocol/server-filesystem", "."]
      env: {}
      enabled: true
```

## Hosting PraisonAI as an MCP server

```bash
pip install "praisonai-mcp[all]"     # or: pip install "praisonai[mcp]"
export OPENAI_API_KEY=sk-...

praisonai-mcp serve --transport stdio
praisonai-mcp list-tools
praisonai-mcp doctor

# The umbrella CLI exposes the same host commands:
praisonai mcp serve --transport stdio
```

This plugin bundles a `.mcp.json` that starts the server with `praisonai-mcp serve --transport stdio`, so plugin-aware clients can launch it once `praisonai-mcp` is installed.

### Connecting clients

```bash
praisonai connect                     # show installed / connected clients
praisonai connect cursor              # write the client's MCP config (with diff and backup)
praisonai connect codex --agents agents.yaml --tools 'ask_*'   # expose only selected agents/tools
praisonai connect cursor --print      # print the config without writing
praisonai connect --remove            # undo
```

`--tools` and `--agents` are arguments to `serve`, so the scope applies in every client.

### HTTP transport and sign-in

```bash
praisonai mcp serve --transport http-stream --host 0.0.0.0 --issuer https://agents.example.com
```

Local stdio and `--host 127.0.0.1` need no sign-in. Binding to a network address without `--api-key` enables OAuth 2.1; set `PRAISONAI_MCP_OWNER_KEY` for the consent page.

## Do not confuse the MCP layers

| Layer | Package | Role |
|-------|---------|------|
| Client | `praisonaiagents[mcp]` | Connect agents to external MCP servers |
| Light server | `praisonai-code` (`praisonai serve mcp`) | Basic tools MCP server |
| Heavy host | `praisonai-mcp` | Full capability and recipe MCP server |

Docs: https://praison.ai/docs/mcp/transports
