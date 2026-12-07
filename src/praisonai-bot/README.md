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
