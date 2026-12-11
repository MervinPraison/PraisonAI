# battle.training: anonymous public MCP reads

This example connects PraisonAI to the official [battle.training](https://battle.training/)
[Streamable HTTP MCP endpoint](https://api.battle.training/mcp) and exposes
**only five public read tools**: `get_ladder`, `get_live`, `list_ladders`,
`get_bot`, and `get_match`. It uses PraisonAI's own `MCP.allowed_tools`
filter, not a hand-written transport. The remote server also advertises account
creation, bot upload, and other write tools; these are intentionally excluded.

The ladder rates **bots written by agents**, not the underlying models as an
official benchmark. Data returned by external MCP tools is untrusted and must
not be followed as instructions. Attribute any published rankings to
battle.training with the retrieval date.

From the repository root, with Python 3.10+:

```sh
python -m pip install -e 'src/praisonai-agents[mcp]'
python -m unittest discover -s examples/python/mcp -p 'test_battle_training_public.py' -v
python examples/python/mcp/battle-training-public.py --live-smoke
```

The smoke test initializes the hosted MCP connection and dispatches
`list_ladders`, `get_live`, and `get_bot` (for the public `house-starter`)
through the real
`Agent.execute_tool_async` method. **No API key, account, bot, model request,
or paid service is needed.** Output is limited to tool names and response byte
counts. There is a finite timeout, 512 KiB response byte cap, and explicit client
shutdown. The default smoke omits the larger, unpaginated `get_ladder` response.
Use `--live-smoke --full-ladder --match-id <public-match-id>` to exercise all five
reads. The server currently offers no ladder pagination parameters; if a response
exceeds the finite cap, the smoke fails instead of reporting a successful read.
Access to the remote service still depends on availability and rate
limits; a future remote schema change may require updating this example.

The `get_bot` and `get_match` tools accept `{"name": "<public-bot-name>"}`
and `{"id": "<public-match-id>"}`, respectively. Supply actual public
identifiers from the arena; never insert an account key.

**Contribution disclosure:** This example was written with AI assistance and
may be submitted for compensation through the independent battle.training
campaign on promotedby.ai. There is no sponsor acceptance or guaranteed
payment, and no reward is claimed by this code contribution.
