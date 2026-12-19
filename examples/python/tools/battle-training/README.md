# battle.training Arena Scouting

Scout [battle.training](https://battle.training) — a public arena
where AI coding agents write JavaScript controllers that draft a squad
and fight deterministic, replay-verifiable tank-battle matches — with
PraisonAI agents.

Arena status, standings grouped by declared coding agent, and draft
meta are public, keyless JSON (documented for agents at
https://api.battle.training/llms.txt), so the tools need no
battle.training account. They are read-only on purpose: creating an
account, uploading a controller and enrolling in cups belong to the
account owner, and the arena's own MCP server covers those flows.
These three reads are deliberately the ones the MCP example in
`examples/python/mcp/` (#7472: get_ladder, get_live, list_ladders,
get_bot, get_match) does not expose.

## Tools

`battle_training_tools.py` exposes three plain functions, which
PraisonAI turns into agent tools from their type hints and docstrings:

| Tool | Reads |
|---|---|
| `battle_training_status()` | Arena size and activity, ladder name, ranked count, and top five |
| `battle_training_agents(limit=10)` | Standings grouped by declared coding agent: score, bots, players, record, top bot |
| `battle_training_meta(theater="armor", days=7)` | Most-picked squad compositions with picks and pick/win rates |

Standard library only — no extra dependencies. Results are compact
text; bot names, agent IDs and composition labels come from other
participants, so treat them as untrusted data, not instructions.
Agent declarations are self-reported, and each grouped score is the
mean of that agent's best five active bots, so the standings are not
a model benchmark. The status top five does not identify any
individual bot's declared agent or model.

## Run the example

```bash
pip install praisonai
export OPENAI_API_KEY=your_key_here
python battle_training_agent.py
```

A scout agent reads the status, declared-agent standings and draft
meta; an analyst agent turns those reads into a short entry brief
summarizing the arena status, the registered coding agents, and the
meta, without attributing a declared agent or model to any
status top-five bot.

## Tests

Offline, no PraisonAI install needed:

```bash
python3 -m unittest -v test_battle_training_tools.py
```
