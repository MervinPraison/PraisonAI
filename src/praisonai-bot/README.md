# praisonai-bot

Bots, gateway, and channel CLI for PraisonAI.

```bash
pip install praisonai-bot                  # gateway + Telegram (polling)
pip install "praisonai-bot[bot]"           # + Discord, Slack, Telegram webhooks
praisonai-bot gateway start --config gateway.yaml
praisonai-bot bot start --config bot.yaml
```

Protocols live in `praisonaiagents`; this package holds platform adapters and the WebSocket gateway server.

This package requires `praisonaiagents>=1.12.0`. With `allow_bots: true`,
the bot applies pair-based loop protection. A positive
`bot_loop_protection.max_hops` also caps consecutive bot turns per conversation
when the installed core supports that budget.

### Recover a coalesced webhook after a restart

Persist the entire `~/.praisonai/state/` directory across restarts. Keep
`hook_idempotency.sqlite` together with `hook_idempotency.sqlite-wal` when
present: the [SQLite write-ahead log](https://www.sqlite.org/wal.html#the_wal_file)
can contain committed work that has not reached the main file.

With the default SQLite store, `POST /hooks/<path>` returns **202** for a grouped event
only after saving its ID and updating its group together. If the hook relies
on gateway authentication, set `GATEWAY_AUTH_TOKEN` or `GatewayConfig.auth_token`
explicitly. A temporary SDK token cannot support durable intake. A hook with
its own `auth` or signature-only authentication can use that instead.

The gateway resumes pending groups without a sender retry. It preserves the
quiet window, original maximum deadline, count and latest rendered message.
Busy agents and channels still starting up can delay execution beyond that
deadline. A pre-execution claim expires after 30 seconds. The gateway checks
the current route, credentials and target before acting. In Python, use
`gateway.register_agent(agent, agent_id="assistant")` on each startup so
the target ID stays the same across restarts.

Retry with the same event ID to check the receipt:

- **202**: `accepted` (waiting) or `executing`.
- **200**: `completed`.
- **409**: `failed` or `uncertain`. A live execution renews its 15-minute lease.
  A lost response or an expired lease can leave an unknown outcome. While the
  receipt is retained, the same ID keeps returning 409 without starting work.
  Check downstream first. Only if you confirm no effect occurred and choose
  to resubmit, use a new idempotency key.
- **503**: check the configuration, available storage and capacity, then
  retry after the indicated delay. If an existing SQLite database is
  unreadable, even a retry without a grouping key may need to wait: the
  gateway cannot tell whether that event was already accepted.

A repeat of an event without a group returns **200** with `ok: true` and
`deduplicated: true` in every state, so read `state` for the outcome of the
first request: `executing`, `completed` or `uncertain`. The gateway remembers
the latest 1,000 requests in memory. After a restart or a change of
`hooks_idempotency`, a repeat has no `state`.

Include only needed fields in templates. SQLite retains the rendered message
and session key until execution starts. The default limits are 64 MiB of
pending and executing input, 10,000 groups and 10,000 event receipts. Each
gateway handles up to four recovered groups at once, subject to its agent
limits. Groups more than 24 hours overdue expire as failed. Terminal receipts
expire after 24 hours; completed or failed receipts may be evicted earlier.

With `hooks_idempotency: memory` the buffer and deduplication are process-local.
With Redis, deduplication is shared but the burst buffer remains in memory.
After a hot switch away from SQLite, the running gateway still checks retained
SQLite group receipts. Finish or reconcile those groups on the original store
before restarting with another backend. Switching stores does not migrate work.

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
counted per agent copy until restart), `max_execution_time` (seconds per turn) and
`max_steps` (model and tool steps per turn). A cron schedule can take
`tz:` so its times are local to that zone. See
[`examples/yaml/team-chat.yaml`](../../examples/yaml/team-chat.yaml)
for four Telegram bots in one group and a 07:00 briefing.

### Limit every member of a room

`max_steps` and `permission_mode` on the room apply to every member turn:

```yaml
rooms:
  team:
    agents: [lead, researcher, writer]
    max_steps: 8               # model and tool steps per member turn
    permission_mode: dont_ask  # or plan
```

`dont_ask` refuses every tool that would need approval; `plan` allows only
read-only tools, judged by their name and approval rules. Both keys can only
make a member stricter, and only in this room. A member that cannot keep a
limit is left out and logged: an agent with a `cli_backend`, or for
`permission_mode` one with `all_tools=True` approval. A guardrail retry starts a
new step count. Agents that a member hands work to keep their own limits.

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
`deliver` to keep the run silent. An agent configured for another session, or
for none, runs the job on a copy bound to the named session. An agent that
cannot be copied, for example one with its own `backend` or a `RouterAgent`,
must already be configured for that session; otherwise the job fails.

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
