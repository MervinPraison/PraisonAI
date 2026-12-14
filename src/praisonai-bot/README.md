# praisonai-bot

Bots, gateway, and channel CLI for PraisonAI.

```bash
pip install praisonai-bot[gateway,bot]
praisonai-bot gateway start --config gateway.yaml
praisonai-bot bot start --config bot.yaml
```

Protocols live in `praisonaiagents`; this package holds platform adapters and the WebSocket gateway server.

This package requires `praisonaiagents>=1.8.13`. With `allow_bots: true`,
the bot applies pair-based loop protection. A positive
`bot_loop_protection.max_hops` also caps consecutive bot turns per conversation
when the installed core supports that budget.

### Give each room member its own bot

By default a room answers with one combined `**speaker**: text` message. Map
members to channels with `voices` and, in a Telegram group served by the
gateway, each turn is posted live by that member's own bot (in the same forum
topic), so the group sees the team work one message at a time:

```yaml
rooms:
  team:
    agents: [lead, researcher, writer]
    lead: lead
    voices: {lead: lead_bot, researcher: researcher_bot, writer: writer_bot}
    turn_timeout: 120   # seconds; the member stops at its next step and passes
    max_chars: 1500     # longer turns are cut; keep it under Telegram's 4096
```

Each voice must name a channel declared under `channels:`. Posts go through
the channel's outbound message hook (silence tokens, secret scrubbing). A turn
that cannot be posted (no voice, a channel that is not running, or a failed
send) stays in the combined reply. Other paths, such as scheduled runs and
`/retry`, get the combined reply as before. See
[`examples/yaml/overnight-team.yaml`](../../examples/yaml/overnight-team.yaml)
for four Telegram bots in one group, each with a spend cap (`max_budget:` in
USD on an agent), and a 07:00 briefing in a set time zone (`tz:` on a
schedule).

### Route a room message to selected agents

Set `routing: auto` on a gateway room to let the configured auxiliary model
choose responders for an unaddressed message. For example, with these agent
IDs already declared under `agents:` in `gateway.yaml`:

```yaml
rooms:
  desk:
    agents: [researcher, critic, writer]
    routing: auto
```

In Python, use `GatewayRoom(RoomConfig("desk", roster), agents, routing="auto")`.
The selector sees the message and each available agent's ID, role, and goal.
It uses the configured small model, then the configured default model. If
neither is set, it uses the SDK's auxiliary model (`PRAISONAI_AUXILIARY_MODEL`,
then `OPENAI_MODEL_NAME`, then the built-in default).

An explicit `@mention`, `@all`, or a configured lead skips the selector.
The default mode (`mentions`) and a failed selection both admit the roster
for an unaddressed, lead-less message. When a turn finishes, the gateway saves
the selected agent IDs in session metadata alongside the transcript. After a
restart, an automatic room using the default disk store can replay that
completed turn without another selection call. Each assistant reply keeps its
usual `speaker: text` format.
