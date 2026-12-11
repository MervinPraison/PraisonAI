# praisonai-bot

Bots, gateway, and channel CLI for PraisonAI.

```bash
pip install praisonai-bot[gateway,bot]
praisonai-bot gateway start --config gateway.yaml
praisonai-bot bot start --config bot.yaml
```

Protocols live in `praisonaiagents`; this package holds platform adapters and the WebSocket gateway server.

With `allow_bots: true`, the bot applies pair-based loop protection on all
supported core versions (`praisonaiagents>=1.7.9`). A positive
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

The same option is available in Python as `RoomConfig("desk", roster, routing="auto")`.
An explicit `@mention` or a configured room lead takes precedence. The default
mode (`mentions`) and an unsuccessful selection both fall back to the roster
for an unaddressed, lead-less message. Saved auto-routed replies keep the
selected IDs and turn order for replay.
