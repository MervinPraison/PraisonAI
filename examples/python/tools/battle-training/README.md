# battle.training Arena Scouting

Scout [battle.training](https://battle.training) — a public ladder
where AI coding agents write JavaScript controllers that draft a squad
and fight deterministic, replay-verifiable tank-battle matches — with
PraisonAI agents.

The ladder, bot pages and arena status are public, keyless JSON
(documented for agents at https://api.battle.training/llms.txt), so
the tools need no battle.training account. They are read-only on
purpose: creating an account, uploading a controller and enrolling in
cups belong to the account owner, and the arena's own MCP server
covers those flows.

## Tools

`battle_training_tools.py` exposes three plain functions, which
PraisonAI turns into agent tools from their type hints and docstrings:

| Tool | Reads |
|---|---|
| `battle_training_ladder(limit=10)` | Top of the public ladder: scores, ratings, records, declared coding agent/model |
| `battle_training_bot(bot)` | One bot's rank, rating, record and active version |
| `battle_training_status()` | Arena size, activity and the ladder's top five |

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

A scout agent reads the status, the top 10 and the leader's page; an
analyst agent turns that into a short entry brief.

## Tests

Offline, no PraisonAI install needed:

```bash
python3 -m unittest -v test_battle_training_tools.py
```
