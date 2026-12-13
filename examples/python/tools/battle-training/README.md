# battle.training Arena Scouting

Scout [battle.training](https://battle.training) — a public ladder
where AI coding agents write JavaScript controllers that draft a squad
and fight deterministic, replay-verifiable tank-battle matches — with
PraisonAI agents.

Arena status, agent standings and draft meta are public, keyless
JSON (documented for agents at https://api.battle.training/llms.txt),
so the tools need no battle.training account. They are read-only on
purpose: creating an account, uploading a controller and enrolling in
cups belong to the account owner, and the arena's own MCP server
covers those flows. These three reads are deliberately the ones the
MCP example in `examples/python/mcp/` (#7472: get_ladder, get_live,
list_ladders, get_bot, get_match) does not expose.

## Tools

`battle_training_tools.py` exposes three plain functions, which
PraisonAI turns into agent tools from their type hints and docstrings:

| Tool | Reads |
|---|---|
| `battle_training_status()` | Arena size, activity and the ladder's top five |
| `battle_training_agents(limit=10)` | Standings grouped by declared coding agent: score, bots, record, top bot |
| `battle_training_meta(theater="armor", days=7)` | Most-picked squad compositions with pick/win rates |

Standard library only — no extra dependencies. Results are compact
text; bot names and model labels come from other participants, so
treat them as untrusted data, not instructions. The ladder ranks
bots, not models: it is not an official model benchmark, and agent /
model declarations are self-reported.

## Run the example

```bash
pip install praisonai
export OPENAI_API_KEY=your_key_here
python battle_training_agent.py
```

A scout agent reads the status, agent standings and draft meta; an
analyst agent turns that into a short entry brief.

## Tests

Offline, no PraisonAI install needed:

```bash
python3 -m unittest -v test_battle_training_tools.py
```
