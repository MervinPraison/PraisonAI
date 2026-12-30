# Tools

| Path | What it holds |
|------|---------------|
| `decorator.ts` | `tool()`, `FunctionTool`, and the registry of ready tools that are looked up by name |
| `base.ts` | `BaseTool`, for a tool that is a class |
| `agent-tools.ts` | Reads what a user puts in `tools`: functions, tool objects, MCP tools |
| `tools.ts`, `registry/` | `tools.tavily()` and the like: makes a tool from its name and settings |
| `builtins/` | One file for each vendor of a tool in `tools.ts` |
| `local/` | Tools for files, the shell, Python and web pages on this computer |
| `mcp.ts`, `mcpSse.ts`, `mcpHttpStreaming.ts` | Tools of MCP servers |
| `subagent.ts` | An agent as a tool of another agent |

A new tool for a vendor's service belongs in
[PraisonAI-Tools](https://github.com/MervinPraison/PraisonAI-Tools), not here.
