# praisonai-bot

Bots, gateway, and channel CLI for PraisonAI.

```bash
pip install praisonai-bot                  # gateway + Telegram (polling)
pip install "praisonai-bot[bot]"           # + Discord, Slack, Telegram webhooks
praisonai-bot gateway start --config gateway.yaml
praisonai-bot bot start --config bot.yaml
```

Protocols live in `praisonaiagents`; this package holds platform adapters and the WebSocket gateway server.

This package requires `praisonaiagents>=1.9.3`. With `allow_bots: true`,
the bot applies pair-based loop protection. A positive
`bot_loop_protection.max_hops` also caps consecutive bot turns per conversation
when the installed core supports that budget.

### Recover a coalesced webhook after a restart

With the default SQLite hook store, `POST /hooks/<path>` returns **202** for a
coalesced event after saving its ID and updating its group in the same transaction.
Keep `~/.praisonai/state/hook_idempotency.sqlite` across restarts. The gateway
resumes pending groups without a sender retry, preserving the quiet window,
original maximum deadline, event count and latest rendered message. It checks
the route, credentials and target again before dispatch.

Retrying the same event reports its `state`: **202** for `accepted` or
`executing`, **200** for `completed`, **409** for `failed` or `uncertain`.
If execution loses its response or the 15-minute execution lease expires,
check the downstream result before resubmitting. The gateway does not replay
an uncertain effect. A **503** means storage is unavailable or full; retry
after the indicated delay.

Only the latest rendered message and session key are kept as pending input.
Include only needed fields in your templates. Claiming the group removes this
input. Groups more than 24 hours overdue expire as failed. The default bounds
are 64 MiB of pending input, 10,000 groups and 10,000 event receipts; terminal
receipts expire after 24 hours and completed or failed receipts may be evicted
earlier at capacity.

With `hooks_idempotency: memory` the buffer and deduplication are process-local.
With Redis, deduplication is shared but the burst buffer remains in memory.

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
```

Each voice must name a Telegram channel declared under `channels:`. Voices
post only in Telegram groups and supergroups; private chats get the combined
reply. Posts go through that channel's outbound message hook and the gateway's
delivery router, which splits long messages and respects rate limits. A turn
that cannot be fully posted (no voice, a channel that is not running, or a
failed send) goes into the primary reply, together with every later turn so
the group sees them in order. Parts of a turn that were already accepted are
not sent again (a send cut off by the timeout may still repeat once). Other paths, such as scheduled runs and `/retry`, get the
combined reply as before.

Cap each member with the SDK's own limits on its agent: `max_budget` (USD,
counted per agent copy until restart) and `max_execution_time` (seconds per turn). A cron schedule can take
`tz:` so its times are local to that zone. See
[`examples/yaml/team-chat.yaml`](../../examples/yaml/team-chat.yaml)
for four Telegram bots in one group and a 07:00 briefing.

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


### Run a schedule with conversation context and no notification

In `gateway.yaml`, name the conversation on the job itself and omit
`deliver` to keep the run silent. The agent must already be configured for
that session or support selecting it at call time.

```yaml
schedules:
  recheck:
    agent: personal
    every: 30m
    prompt: Check the open decisions.
    session_target: main
    session_id: decisions
```

Schedules default to an isolated turn. For an existing main-session job,
`deliver.session_id` remains the fallback when the agent supports selecting
a session and the job has no explicit session ID. Use `idle_only: true` for
sessions whose activity can be observed by the gateway. An explicitly bound
schedule skips the slot when the gateway cannot verify inactivity.

### Inspect unfinished kanban dependencies

Use `praisonai-bot kanban show TASK_ID --dependencies` to see which direct
parent tasks are unfinished. Add `--json` to read their IDs, titles, and
statuses from `unfinished_dependencies`. Parents marked done or archived
are omitted. An empty list means there are no unfinished direct parents.
The query does not promote or claim the task.

### List claimable kanban tasks

Use `praisonai-bot kanban list --claimable --json` to find ready tasks without
a claim lock. Add `--board` or `--assignee` to narrow the results.
Another worker may claim a listed task before you do. Use the store's
`claim_task` operation to acquire it atomically.
