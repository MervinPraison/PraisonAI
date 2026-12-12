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
