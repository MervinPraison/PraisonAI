# battle.training health tools (PraisonAI example)

Disclosure: this example was submitted as part of a paid promotion
campaign for battle.training via promotedby.ai. It is a community
example, not an official battle.training or PraisonAI product.

Read-only tools for agents that build [battle.training](https://battle.training)
controllers (JavaScript bots that fight ranked sets on a public ladder):

- `bot_context(name)` — public bot rating/score, W-L-D and version
  health (timeouts/exceptions/idle ticks) from the public API. No key.
- `preflight_controller(source)` — offline static checks before upload:
  hello/tick hooks (draft optional, warned),, 256 KiB cap, sandbox-forbidden tokens,
  non-deterministic `Math.random`. Never executes the source.
- `replay_health(records)` — win rate from real replay records
  (`result.winner` side index, `side=` selects your bot) or simple
  `result: win/loss/draw` summaries; unknown formats raise.

```bash
python3 battle_training_health.py house-starter
python3 -m unittest discover -s tests -v   # offline, no network
```

With PraisonAI installed (`pip install praisonaiagents`), run
`python agent_example.py house-starter`, or call `build_agent()` to get
an agent exposing `battle_bot_context` as a tool. Without it, the core
module is plain standard-library Python with no install step.
