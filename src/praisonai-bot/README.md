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

### Session Bridge

Deliver selected human updates to an existing coding session. The gateway owns
the Slack connection. A separate worker handles model turns, retries and
receipts. Leave the feature unconfigured to keep existing bot behaviour.

From a monorepo checkout with this feature, install the matching packages.

```bash
python -m pip install ./src/praisonai-agents './src/praisonai-bot[gateway]' ./src/praisonai-code slack-bolt
```

Merge the following under the **existing** Slack adapter in gateway YAML.
Replace the sample IDs and workspace slug. Use a unique channel, explicit
authors, a fixed session ID and a private directory shared by the gateway and
worker. Subscribe the Slack app to `message.channels` or `message.groups`
as appropriate, invite it to the channel and use only one Socket Mode receiver.

```yaml
channels:
  slack:
    platform: slack
    token: ${SLACK_BOT_TOKEN}
    app_token: ${SLACK_APP_TOKEN}
    allowed_channels: ["CTEAM"]
    allowed_users: ["UALICE"]
    allow_shell: false
    session_bridge:
      workspace: TWORK
      channel: CTEAM
      authors: ["UALICE"]
      slug: example
      session_id: ${CODEX_THREAD_ID}
      mode: notify
      include_text: false
      include_threads: true
      batch_size: 5
      daily_limit: 20
      # keywords: ["blocked", "review"]
      # exclusive_session: true  # Dedicated worker sessions only
      # socket: /absolute/path/to/the/owning/app-server.sock
```

The Slack route consumes messages and mentions in the selected channel before
commands or agent dispatch. Other channels keep their normal handlers.
Human file shares produce attachment metadata. Files, edits and bot posts are
never forwarded. Channel and user policy still apply. Pairing challenges are
not sent on this route. Use explicit author IDs. The default notification
includes source identifiers, an observation time and a permalink.

```bash
praisonai-bot gateway bridge -c gateway.yaml status
praisonai-bot gateway bridge -c gateway.yaml pending
```

Choose one delivery path.

* **Host handoff** requires no socket. An authorized desktop host runs
  `claim --session "$CODEX_THREAD_ID"` under the command prefix above,
  delivers the returned prompt to that exact session using its native
  interface, verifies the batch ID in the conversation and then calls
  `confirm BATCH_ID TURN_ID`. A claim reserves a batch and never sends it.
  The CLI cannot wake an arbitrary desktop app on its own. For routes that
  include text, host claims require `--allow-text`. Only pass that flag when
  the host has restricted tools and can safely handle untrusted content.
* **Codex worker** requires a trusted, owner-controlled Unix socket on macOS
  or Linux with the target already loaded in that server. Dedicate the session
  to the bridge and configure both the socket and `exclusive_session: true`.
  This is an operator guarantee. The server cannot atomically check idle state
  and submit. Use host handoff for a shared desktop chat. Run `praisonai-bot gateway bridge -c gateway.yaml test`
  and then `praisonai-bot gateway bridge -c gateway.yaml start`. The worker
  checks idle state before and after attachment. It never spawns a server,
  chooses the latest session, or calls the turn steering API. A standalone server
  reading the same history cannot establish desktop ownership. Use
  `start --once` for a single delivery or reconciliation step.

For response drafting set `mode: draft` and explicitly set `include_text: true`.
This opts into storing up to 2,000 characters after inbound hooks and
sharing them with the destination model. Treat content as untrusted, use
a dedicated restricted session with external tools disabled and avoid secrets.
A read-only sandbox alone cannot constrain every connected service. Review the
draft, save the exact approved text privately and run
`praisonai-bot gateway bridge -c gateway.yaml approve MESSAGE_TS --reply-file reply.txt`.
The CLI requires a human terminal confirmation and only replies to the
original Slack thread. A failed send with an uncertain outcome requires
inspection. A definite Slack refusal such as a missing scope allows a new
manual approval after correcting the problem. There is no automatic Slack reply.

The SDK accepts the same route as `SessionBridge(source="slack", **options)`.
Pass the instance as `session_bridge` to `SlackBot`. For a different destination,
supply a matching provider and session ID and call `await bridge.step(destination)`
with a `SessionDestinationProtocol` implementation. Discord and Telegram
support normalized inbound messages using quoted string IDs. Set workspace to
the Discord guild ID or the Telegram chat ID. Dedicated platform command
handlers remain separate. The unified CLI also exposes `praisonai gateway bridge`.

The private outbox is under `PRAISONAI_HOME/session-bridge` by default.
Scope or socket changes isolate old pending messages. Drain old routes before
changing them. The rolling 24-hour limit counts batches per destination,
including manual claims. It limits turns, not dollars. A known turn is checked
again after reconnect. A confirmed submission refusal puts the messages back
in the queue with delays of 10 and 20 seconds. A third refusal ends delivery
as failed. Other eligible messages can proceed between attempts. A delivery without a returned turn ID stays uncertain
and blocks further claims at that destination until verified. Never confirm
a missing turn. After manual inspection, run `dismiss BATCH_ID` to close a lost
claim as failed without replaying it. For a known turn that can no longer be
looked up, also supply `--turn TURN_ID` from `status`. If a route was revoked,
`status` shows the previous receipt under `blocker` without revealing its content.
After checking it, add `--previous-route` to the dismissal command. This can only
close it as failed. Live worker submissions cannot be dismissed. A worker stops when its
configuration file changes. Restart it after reviewing permissions and changes
to credentials or environment variables. The CLI rejects routes that conflict
with the channel or user allowlist.
Bodies are cleared from active rows on submission or
confirmation. Old pending rows expire after seven days during maintenance.
Protect the SQLite directory and backups since data is not encrypted by the SDK.

For the offline App Server integration test, install the Codex CLI and run
`PRAISONAI_CODEX_E2E=1 python -m pytest src/praisonai-bot/tests/integration/gateway/test_session_bridge_app_server.py`
from the repository root. This uses a temporary Codex home and loopback model.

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
