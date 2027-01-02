# Changelog

What changed in each release of the `praisonai` npm package.

## 1.18.0 (unreleased)

- `AgentFlow.step(name, agent)` runs the agent; it threw before.
- Fixed: a workflow step waits for an async `qualityCheck`; before, such a check always passed.
- Fixed: a `RouterAgent`'s paid structured answer counts toward budgets even when the fallback model then fails.

## 1.17.0 (January 2027)

- **Changed:** `praisonai-ts gateway` takes the tools of its file by name. A path below `tools:` works only when the
  file is in your PraisonAI folder or one folder below it; save a tool with `praisonai-ts tools add` and write its
  name. In such a file a tool you saved goes before a built-in one of the same name.
- **Changed:** short names of models that were switched off, such as `claude-3.5-sonnet`, now mean current models in
  `getModel()`, `createModel()` and `parseModel()`; the first two say so once. `llama-3.1-405b` now goes to Groq.
- **Changed:** your computer-use functions, except `execute` and `wait`, are waited for 30 seconds. Set `timeout` to change it.
- **Changed:** with `PRAISONAI_HOME` set, skills are no longer also read from `~/.praison/skills`.
- **Changed:** what an agent said in a workflow branch or loop item is still saved, but is not loaded as its own chat.
- **Changed:** a server now refuses to copy an agent that has its own `chat`, `stream` or `start` function, such as
  an arrow function in a subclass, because the copies would share one conversation. Give a function that makes
  the agent: `agents: [() => new MyAgent()]`.
- `planning.tools` lets the planner look things up before it writes the plan.
- `new AgentOS({ agents: [() => new MyAgent()] })` serves a class with `#private` fields.
- New `triageDecision()`, `DecisionTriageRouter` and `asystemOne()`; `triagedStart()` also returns the confidence.
- Computer use: `screenshotDir` saves screenshots, and tools for double click, mouse move, wait and screen size
  appear when you supply those functions.
- `FastContext` scores its sources for every question. The scores of the first question were kept, so each later one
  got the text that matched the first. Two different questions can no longer share a cached answer, and
  registering or clearing sources drops the cached ones.
- Fixed: `MCP` over SSE now uses the sign-in that you saved for the server.
- Fixed: ignore rules no longer bring back a file from an excluded folder, as in git; rerankers no longer call their
  provider for an empty list; `createMCP()` closes its client when it cannot connect.

## 1.16.0 (December 2026)

- Task board: a task that an agent creates while a server runs it (AgentOS, the gateway, a bot, A2A, AG-UI,
  the MCP server, `createRouteHandler()`) is recorded as made for others, as in Python. `madeForOthers()`
  no longer answers `true` for every task with Node's built-in SQLite.
- A tool can return a picture, as `{ type: 'image', data, mimeType }`, alone or in a list with text parts,
  and the model sees it; put words about the picture in a text part. A tool can also call
  `context.addPicture()`. `computer_screenshot` and the tools of MCP servers do, so their hooks get the
  same text as before; a hook that changes that text keeps the picture back. So does an output
  guardrail of the tool that refuses or changes the result, for the pictures given to `context.addPicture()`.
- For a picture that a tool returns as a content part, events and run records name it, as
  `[image: image/png]`, and no longer carry its data; a `post_tool_call` hook still gets what the tool
  returned. A result that also holds other kinds of parts and no picture that can be shown stays as it is. A durable run that is resumed does not show
  the pictures of earlier calls again.
- From the fourth equal result of the same tool call on, the model is told that it repeats itself.
- Langfuse gets the traces of agents again. They went through the `langfuse` package, which sends to a
  route that Langfuse Cloud has removed. They are now sent by OpenTelemetry, and no package is needed.
  A server of your own needs Langfuse 3.22.0 or later. Spans recorded by hand with
  `createLangfuseObservability()` arrive too, and a refused batch is reported. Such a span is sent
  when it ends, so one that never ends is not sent, and a metric without a `traceId` is not sent.
- `context: true` uses the full context of current Claude and Gemini models, and the real one of the
  smaller GPT-5 models. Long chats with these Claude and Gemini models send more tokens than before.
- `FileMemory`: a write that fails changes nothing, and can be repeated. An entry that is being added
  while `clear()` runs no longer comes back after a restart, and a failed `fromJSON()` keeps the old
  entries. A `clear()` or `fromJSON()` asked for after an `add()` or `update()` wins over it.
  If the disk reports a failure after a whole record reached the file, that record is there after a restart.
  `get(id)` and `getVersions(id)` wait for an `update()` of that entry; `getAll()` and `search()` show the old
  text until it is saved.
- `gemini-2.5-flash-image` keeps its own window of 32,768 tokens with `context: true`.
- Langfuse: a score keeps the tags it was recorded with, scores dropped at the limit of 1,000 are counted,
  and a `flush()` with nothing to send no longer makes `shutdown()` miss a later score. A blank `apiKey`
  falls back to the environment, and a `traceName` of your own is kept.
- Traces over OpenTelemetry, for every vendor: a blank `baseUrl` falls back to the environment, values
  such as `BigInt` no longer throw, and the latency and the retry count are kept.
- When an agent that another one uses, as a tool or by a handoff, cannot reach its model, the outer model reads one plain
  sentence, such as `Error: The model call failed: rate limit (status 429).` What the provider said is in the log.
  Passwords and keys in the message of a failed tool are shown as `[REDACTED]`, to the model and in the log.
- A failed request of the AI SDK is logged without the conversation: `requestBodyValues`, `responseBody` and
  `responseHeaders` of such an error can be read by name, and are not printed.
- Knowledge folders: a file that is gone leaves the index, and a file that an ignore rule names stays out.
- The model router no longer picks `gpt-4o` or `gpt-4o-mini` by itself (OpenAI switches them off on
  14 January 2027); name them to keep using them. Amazon Bedrock counts as a vendor of its own.
- Task board: the chat a task was made in can be stored (`origin`, `getOrigin()`), as in Python.
- Perplexity search requests say that they come from PraisonAI (`X-Pplx-Integration`).
- Evaluation: the relevance and keyword scores count each distinct word once, so scores can differ from before.
- Small fixes: the repository map shows each file once, sentence chunks keep numbers such as `3.14` whole,
  a schedule time keeps its fraction of a second, and `getTrend()` with a window of 0 returns nothing.

## 1.15.0 (December 2026)

- `Task` takes `maxRetryDelay`, the longest wait in seconds between two tries with `retryDelay`. It is 300 by default,
  as before.
- `retry` asks again when the stream of an answer broke off before the caller saw a part of it.
  Before, the run failed with the code `INCOMPLETE`. A tool that ran does not run again. With
  version 6 of the `ai` package such an error also has this code now, and not `UNKNOWN`.
- `learn` with `backend: 'sqlite'` uses Node's own SQLite also when `better-sqlite3` is installed but
  its native part is missing or was built for another version of Node. It wrote to a JSON file instead,
  and what is in that file is taken over.
- With `PRAISONAI_BACKEND=ai-sdk`, an agent on Claude with tools can give its answer as an
  object. The request that asked for the object left out the tools of earlier steps, which
  Claude refuses.
- `db('redis://...')` and `memory: 'redis'` work with version 6 of the `redis` package. They
  took it for version 3 and refused it.
- Redis: programs that change different fields of one run or session at the same time no longer
  undo each other's change. `disconnect()` returns when the server is gone, and after 10
  seconds when it hangs.
- SQL databases: `disconnect()` waits for what was called before it. On Postgres those calls
  never returned, and nothing was saved. On all of them a `deleteMessages()` that still ran
  opened a connection that stayed open.
- `createNLPostgres()` and `createPostgresTool()`: a connection that the server ends during a
  query fails that query. It ended the program.
- `PostgresSessionStorage` can be used by programs, or calls, that start together on an empty
  database. `NeonPostgresAdapter.execute()` gives the number of rows that a statement changed;
  it was 0.
- `bot.stop()` no longer waits until Telegram, Slack or another platform allows the next
  message. After a "too many requests" that could take minutes. An answer that waits to be
  sent again is given up, also after a short fault such as a 503. The log names its chat and
  the reason, not its text.
- A WhatsApp bot answers users whose phone number Meta does not show. It knows them by their user id, such as
  `US.13491208655302741918`. `allowedUsers`, `blocklist`, `ownerUserId` and approvals look at both ids of a WhatsApp
  user, so both can be listed; with a `blocklist`, a sender without a visible number is not answered, unless the user id
  is the owner's, in `allowedUsers` or approved. A person can appear with the number first and with the user id later. The
  conversation then does not carry over: the bot starts a new one. A corrected or deleted message gets no answer.
- A Discord bot whose address for resuming does not answer tries the general address and that one in turn. It tried the
  same one again and again before, and stayed offline.
- A Discord or Slack bot tries again at once when a connection is refused. Node 22 up to 22.20 does not say that such a
  connection has ended, so the bot waited 30 seconds each time. The gateway client tries again at once too.
- These failures no longer end the program. They are logged, and the work goes on: a callback
  of `Heartbeat`, `AgentScheduler`, `ScheduleLoop` or `Scheduler` that throws or rejects, an
  async handler of `PubSub` or `AgentEventBus`, a telemetry sink that throws, an automatic
  checkpoint that cannot be saved, a log formatter that throws, circular data in a log line with
  `Logger.setPretty(true)`, and a response that `pipeUIMessageStreamToResponse()` cannot write to:
  that one is ended.
- `ScheduleLoop.fireDue()` resolves also when `onError` throws. If your own timer relied on the
  rejection, read `lastError` of the job.
- A log line prints an object that comes twice both times. The second was printed as `[Circular]`.
- The webhook listener of `N8NIntegration` answers `{}` when the handler returns nothing. The body was empty, which is no JSON.
- `start()` of a Slack or Discord bot rejects when no WebSocket can be opened, for example
  without the package `ws` on Node 20 and older. It waited for ever, or ended the program.
- `switchModel()` on an agent with a `baseURL` of its own keeps the server when the new name has no provider in it,
  also before the first turn, and with names such as `mistralai/Mistral-Small`. A name that begins with a provider,
  such as `anthropic/claude-opus-5`, goes to that provider as before.
- `createMCPSecurity({ apiKeys })` with a list that has no key in it, such as `[process.env.MCP_KEY ?? '']` without the
  variable, refuses every request and says so in a warning. For a server without keys, leave `apiKeys` out.
- `builtinTools.readFile` does not read a file that can hold keys or passwords by its name, such as `.env`, also
  through a link, and `builtinTools.grepFiles` leaves such files out and names them in `skipped`. Your own code can
  pass `{ allowSecretFiles: true }` as the last value: `readFile('.env', { allowSecretFiles: true })`.
- Agents answer in React Native again. In 1.14.0 every call through `praisonai/mobile` failed
  there with "undefined is not a function".
- A plain function as a tool in React Native gives a warning that names `tool({ ... })`. The
  engine there keeps no parameter names, so the model was told of an input `a0`, and the function
  ran without its values. A function that takes one object now gets what the model sends. A call
  that lacks the values, or a function that takes several, is an error instead of a wrong answer.
- `MCPServer` and `serveAgents()` over HTTP work on Node 18: clients got `crypto is not defined`.
- Windows:
  - A command that is stopped ends with everything it started, and keeps its quotes.
  - `npm`, `npx` and other batch files get each word as it was written. A word with a line
    break gives an error.
  - Python code runs with `python`, external agents (`.exe`) are found, and Docker containers
    start.
  - A file check keeps the words of its command apart.
  - `registerLocalTool()` works in ES modules, on all systems also in a folder with `#` or `%`.
  - Documents are titled by their file name, and the paragraph strategy of chunking works with
    Windows line endings.
- The offsets of a paragraph chunk select exactly its content.
- Code in a compute sandbox runs where `base64` is the one of macOS.
- With `toolsRunOn`, the file tools (`read_file`, `write_file` and so on), `edit_file`, `apply_patch`, `grep`, `glob` and
  `execute_code` work in that place, where `execute_command` runs. Before, they worked on this machine and a warning said
  so: a command did not find the file that the agent had just written. If your agent has to change files here, leave
  `toolsRunOn` out. Your own functions without a command still run here, with the warning.
- Tools that are called together share the sandbox that the first of them starts. Each could start one of its own.
- When a provider refuses a request and only says "Error", the message names the provider and the
  status: "anthropic answered 429 and gave no reason."
- `RunJournal` keeps what a run decided and did in `~/.praisonai/runs/journal.db`, step by step, so that a
  new process can read how far a run came that was killed. It is the file of Python's `RunJournal`: each
  language reads what the other wrote. `deleteEndedRuns()` removes the runs that have ended.
- `new Agent({ durable: true })` writes each step of a run to that file before it is acted on: what the
  model decided, that a tool begins, what came of it. `agent.lastDurableRunId` is the id of the run, and
  `journalPath` names another file. A tool made with `tool()` is told `context.runId` and
  `context.idempotencyKey`, one key for all attempts at a call. If the file cannot be written, the tool does
  not run and the run ends with an error that says so. Only Node.js.
- A run that was cut off goes on: `agent.start(task, { resumeRunId })`, also with `run()`, `chat()`, `stream()`
  and `streamEvents()`. A tool that had finished does not run again, and the model is not asked again for what
  it had decided. A tool that was at work runs again only when it is a `tool({ restartSafe: true })`, or says
  nothing and its name begins with `get`, `read`, `list` or `search`; else the model is told that it may have
  done its work. An agent or a handoff is not asked twice, whatever its name. Of two programs that resume one
  run, one gets it. A turn with a `sessionId` or a `db` is not saved twice.
- A run can end at an approval and go on after the answer, in another process and days later: `new Agent({ durable:
  true, approval: true, onApproval: 'suspend' })`. `start(task, { returnOutcome: true })` gives `reason: 'suspended'`,
  `runId` and `pendingApprovals`; without `returnOutcome` it throws a `RunSuspendedError` with the same. `await
  agent.resolveApproval(runId, id, { approved, reason, modifiedArgs })` writes the answer down, once, and
  `agent.start(task, { resumeRunId: runId })` goes on: the tool runs once with the arguments that were shown, or with
  `modifiedArgs`, and after a no the model reads the reason. All calls of one answer of the model that need a yes are
  asked about together. An agent that is a tool or a handoff of another one can wait too, when both have `'suspend'`; a
  team or a flow ends with the error. The default is `'wait'`, as before.
- A whole team goes on after a crash: `new AgentTeam({ name, agents, tasks, durable: true })`, then
  `team.start(input, { resumeRunId })`, also with `chat()` and `streamEvents()`. Tasks that had ended do not run
  again, and the one that was at work goes on inside its agent, where finished tools do not run again. It works with
  every `process`, with routes and loops, `planning`, `guardrails`, typed answers, `context` and `setState()`; what the
  manager and the planner had decided is not asked again. A `handler` that was at work runs again, and sees
  `context.resumed`. In the journal it is one run, `team.lastDurableRunId`, not one for each member.
  Its answer is in the journal when it has ended, as that of an agent. The `maxBudget` of a team counts from zero when a run is
  resumed. Not in a YAML workflow, which now says that `durable` there has no effect.
- The journal keeps the answer: `(await journal.runMeta(id)).answer` has it from the moment that the run has succeeded, as
  the JSON of a call that gave a schema as `output`. `journal.endedRuns()` lists the runs that have ended. `attempts` and
  `lastError` there say how often a run was tried and what ended it, so that a program can give up on one.
- A run whose prompt had pictures says so when it is resumed without them, since the journal does not keep them.
- An agent that a tool or a handoff of a `durable` one calls gives its tools `context.runId` and `context.idempotencyKey`
  too. The key is the same when the outer tool is tried again and the inner agent makes the same call.
- `praisonai-ts run --durable`, `run --interrupted` lists the runs that did not end, `run --resume <id>`
  goes on with one, and `run --delete-ended` removes those that have ended.
- An answer that the output token limit cut off is asked for further, and the parts are put
  together, with every provider. `outputContinuation` of an Agent, or `output_continuation` under
  `execution:` in YAML, says how often: 3 times unless you set a number, and `retry` repeats each that fails. When that is not
  enough, or the rest cannot be had, `lastStopReason` is `length_truncated` as before. With
  `maxBudget`, the rest is asked for only when there seems to be room for it; when a part spends the
  budget, the run throws the `BudgetExceededError`, with the text so far as `partialText`.
- `new AgentTeam({ agents, tasks, execution: { maxBudget: 0.5 } })` stops the whole team at half a
  dollar and keeps what was finished; until now the setting was ignored. All model calls of the run
  count together, also those of the manager, the planner, guardrail judges, handoffs and teams inside
  the team. `onBudgetExceeded` is `'stop'` (default), `'warn'` or a function, and `result.usage` says
  what the run cost. A run that goes on from a checkpoint goes on counting. Fields of `execution` that
  nothing reads are named in a warning.
- With `maxBudget`, a blocking guardrail of an agent or a task that cannot be judged because the budget is
  spent ends the run with the `BudgetExceededError`, no longer with a rejected answer.
- `maxBudget`, `agent.costSummary` and the `usage` of a run now also count an answer of Claude, Gemini or the
  AI SDK that does not fit its schema. The `usage` of a run and the `maxBudget` of a team also count the judge
  of an `LLMGuardrail` with a model of its own; the `maxBudget` of the agent that it judges does not. An agent
  of a `RouterAgent` counts at the price of the model that answered, not of the first one in its list.
- `agent.streamEvents(prompt, { output: Person })` shows the object while the model writes it: `partial` events have
  what is written so far in `event.partial`, with its type (`PartialAnswer`). Nothing in it is checked; the
  checked answer is still `event.output` of `finish`. Each one replaces the one before. OpenAI and compatible
  servers with streaming on; other models give `finish` alone, as before.
- An OpenAI-compatible server may leave `choices` out of a streamed chunk. `OpenAIProvider` stopped there with a `TypeError`.
- **A typed answer of an agent with tools costs one request less on OpenAI**, as in Python: the
  schema goes along with the tools, and the model writes the answer once, as JSON. `text` events
  of `streamEvents()` have that JSON as a draft; the answer is still `output` of `finish`.
  Compatible servers, Claude, Gemini and AI SDK models get the schema in a request of its own, as before.
- A streamed answer in which OpenAI's model refuses, in words, to answer a schema rejects with the
  code `REFUSED`, as one that is not streamed.
- When a provider's filter, or the model, refuses and leaves no text, `lastStopReason` is `content_filtered`
  instead of `error`, as in Python. The call still rejects with the code `REFUSED`.
- `praisonai/testing` has three new helpers. `mockAgents(team, { writer: [...] })` gives each agent of a team
  that your program made a script of its own, and the manager of a hierarchical team too. `crash()`, in a script
  or in a tool, ends a program as if it were killed, inside `untilCrash(() => …)`, which gives the ids of the
  durable runs that it cut off. So one test, in one process, shows that an agent does nothing twice after a crash.
- A chat page built with `useChat` can show which agent of a team is at work: with `showTasks: true`,
  `toUIMessageStreamResponse()`, `pipeUIMessageStreamToResponse()` and a route with
  `streaming: 'ui-message'` give a `data-task` part for each task (`running`, `retrying`,
  `completed`, `failed` or `cancelled`), and for a flow a `data-step` part for each step. A tool call
  names its agent in `callProviderMetadata.praisonai`. The types are `TaskDataPart` and
  `StepDataPart`. Without the option a page gets what it got before, and no name of an agent or a task.
- `new ResumableStreams()` lets a page with `useChat({ resume: true })` pick up a running answer
  after a reload or a lost connection. `start(chatId, (signal) => agent.streamEvents(text, { signal }))`
  answers the question, `resume(chatId)` serves `GET /api/chat/:id/stream`, and `stop(chatId)` is
  for the stop button. The agent runs once, and stops when no page reads for two minutes.
  Answers are kept in memory, within limits you can set. See `examples/ai-sdk/resumable-chat.ts`.
- `toUIMessageStreamResponse(stream, { messageId })` gives the message of the page your own id.
- `new AgentFlow({ steps, cache: true })` keeps what each step returned. When a flow stopped
  at step 3, mend the cause and call `run()` again: steps 1 and 2 are not paid for a second
  time. A step runs again when its input, a variable, its text or its agent has changed. The
  agents still know what they said in the steps that were skipped. `new InMemoryStepCache(1000)`
  or an object with `get()` and `set()` may be given in place of `true`. Such a step has
  `cached: true` in the results and in the events of `streamEvents()`.
- `cache: new FileStepCache('run.json')` keeps the steps of a flow in a file, so that it goes
  on after a crash or a new start of the program. Several processes may use one file.
  `praisonai-ts workflow flow.yaml --cache` does so for a YAML file, in `~/.praisonai/runs`
  or in the file you name.
- `pause({ name, message, output })` is a step that waits for a person or for something outside,
  also for days. The run ends there with `paused: { step, message, id }`, and
  `flow.answer(data, input)` goes on, in any process with the same `cache`. The steps before it
  do not run again. `output` is a schema for the data. It works in routes, loops, parallel
  branches and included flows, in `streamEvents()` (last event `paused`), as `pause:` in a YAML
  file and with `praisonai-ts workflow flow.yaml --cache --answer '{"ok":true}'`, where `--json`
  has `paused` too. `--pause-id` says which pause the answer is for.
- An async `onIteration` or `onError` of a loop or repeat that fails no longer ends the program:
  the failure is logged, and the flow goes on.
- Two commands that waited for the lock of a killed one could both get it, and the later one
  then wrote over what the other had saved.
- `praisonai-ts gateway stop` ends the gateway that runs on `--host` and `--port`, also one that
  Python started. It finds the process in the file that Python uses,
  `~/.praisonai/gateway-<host>-<port>.pid`, and leaves a program alone that only got the
  process id of a gateway that crashed. Without `--host` it also finds one that listens on every
  address, as in a container. `--force` ends a gateway that hangs.
- `praisonai-ts gateway status` says whether the gateway answers, since when, and which agents and
  bots run in it, also for a gateway of Python. With `--json` the names are the ones of Python. The exit code is 0
  when the gateway is healthy. `GATEWAY_AUTH_TOKEN` is sent to this machine only.
- A second `praisonai-ts gateway start` on the same address names the process that has it. In a
  folder that cannot be written the gateway runs as before, and says that `gateway stop` will not find it.
- `await gateway.reload(() => readGatewayConfig('gateway.yaml'))` gives a running gateway the
  changed agents, bots and hooks. Clients stay connected, unchanged agents keep their
  conversations, and a running answer is finished by the agent that began it. The bot from
  before runs on when the platform refuses the new one, but only for people whom both settings
  let in. The result, also in `health().reload`, says what changed and which settings need a
  restart. New: `gateway.removeChannel(name)` and `bot.stop({ answers: 'finish' })`.
- `praisonai-ts gateway start` uses `gateway.yaml` again when it, or a file it includes, is
  saved, and on SIGHUP. It prints what changed. A file with an error changes nothing: the
  gateway runs on and says why. `--no-watch` turns the watching off. In your own program:
  `watchGatewayConfig(files, onChange)` from `praisonai/gateway/watch`.
- The gateway can keep open approvals through a restart: `new WebSocketGateway({ approvalStore: new
  ApprovalStore() })` with `ApprovalStore` from `praisonai/approval/sqlite-store`, or `gateway.approval_store:
  <path>` in `gateway.yaml`. Operators see a question again after a restart, marked `orphaned`, and their
  answer is recorded; the run that asked is gone, so it starts nothing. The file keeps every decision for seven
  days and is the one of Python's `ApprovalStore`: gateways of both languages can share it. The first answer
  counts, but a refusal always refuses, wherever it is given. A tool runs only after a yes at the gateway that
  asked. A relative path starts at the directory of `gateway.yaml`. With `approval_store` in the file, `praisonai-ts
  gateway start` asks the operators instead of the terminal. With a store `gateway.approvals.answer()` returns a
  promise, so await it.
- The gateway goes on with a turn that ended at an approval, for agents with `durable` and `onApproval: 'suspend'`.
  The client gets a final `response` with `outcome.status: 'suspended'`, and `GatewayClient.send()` throws an error
  that says so. The operators see the question until one of them answers, with an `approvalStore` also after a
  restart. Then the run goes on in its session, and the answer comes as a `response` with the same `request_id`
  (`onFrame` of the client). Not for webhooks and chat bots. A gateway that is started again goes on by itself with a
  turn that had its answers when the one before ended.
- The gateway asks about arguments with a `BigInt`, a `Map` or a `Set`; until now the call failed. Arguments that
  cannot be shown in full are refused.
- Several people can write in one session of the gateway: `sessionVisibility: 'shared'`, and
  `new GatewayClient({ sessionId, role: 'member' })` for those who join. Their token needs `read`
  and `write`. Everybody sees each question, with its `sender`, and each answer. Messages are
  answered in the order they came in; up to 50 of each person may wait. Give each person a token of
  their own in `authScopes`.
- Approve a tool from your phone: `setApprovalBackend(new TelegramApproval({ bot, chatId: '123456789' }))`
  sends the tool, its risk and all its arguments to Telegram with the buttons "✅ Approve" and
  "❌ Deny". Only the people you name can press them. No answer in time, a cancelled run and
  arguments that are too long to show all mean that the tool does not run. `SlackApproval` and
  `DiscordApproval` do the same in Slack and Discord. For Slack, turn on "Interactivity" in the
  settings of your app; for Discord, leave its "Interactions Endpoint URL" empty.
- `approvals: { chatId, allowedApprovers }` does the same for the agents of one Telegram, Slack or Discord bot, and
  `autoApproveTools: false` asks about every tool, in the chat where the message came from. Those who may
  approve are `allowedApprovers`, else the `ownerUserId` of the bot; being in `allowedUsers` is not enough.
  **Changed:** a bot with `autoApproveTools: false` and an `ownerUserId` asks its owner in the chat, also for an
  agent with `approval: true` that was asked about on the terminal until now. A backend or handler for approvals
  that your program has set still answers, unless the bot has `approvals`. A bot that
  cannot ask, or has nobody who may approve, takes only agents that ask by themselves (`approval`), and
  no bot takes an agent whose tools run elsewhere, such as in a managed backend. In `gateway.yaml`:
  `auto_approve_tools: false`, `approval_users` and `approval_channel`.
- `bot.onAction(handler)` tells you when somebody presses a button that your bot sent. Everybody who sees the
  message can press it, so look at `action.userId`. A Telegram bot
  now asks for presses as well as messages. If you register its webhook yourself, call `setWebhook()` once more.
- New entry `praisonai/kanban`: `SQLiteKanbanStore` is a task board in a SQLite file, the same
  one that Python's `praisonai kanban` uses. Workers in several processes and in both languages
  `claimTask()` from it: one gets the task, and when that process dies the task goes back.
  `linkTasks()` holds a task back until those before it are done, also one that a worker gives back, and comments and the history of
  attempts are kept.
- `getKanbanTools()` from `praisonai/kanban` lets agents plan and do the work of that board, with the
  tools of Python: `kanban_create`, `kanban_list`, `kanban_complete` and six more. As in Python,
  `kanban_create` and `kanban_link` ask for approval.
- `praisonai-ts kanban list|show|create|move|complete` shows and changes the board.

### Teams and workflows

- `flow.run(input, { db, runId })` saves a workflow after each step, and
  `flow.resume(runId, { db })` goes on after the last saved step, also in another process.
  `variables` given to `resume()` win over the saved ones, so they can answer a step that
  waited for an approval. `streamEvents()` takes the same options.

### Fixed

- `onReconnectPaused`, `onFrame` or `onToken` of a `GatewayClient` that throws or rejects no longer
  ends the program. It is logged, and the answer still arrives.
- `gateway.stop()` while `start()` opens the port closes it again. It did nothing. Ctrl+C ends
  `praisonai-ts gateway start` also while a platform does not answer.
- A bot that is stopped while it starts stays offline, and when it is started again it connects once.
- `maxBudget` and `costSummary` know the prices of gpt-5, o3, o4-mini, gemini-2.5 and others. `gpt-5` was counted at
  about an eighth of its price. A model without a known price now warns once when there is a `maxBudget`, and models
  of `ollama/` and `lm-studio/` cost nothing.
- Tool calls run when a server gives all of them the same id, or sends their arguments as an object.
- A guardrail of a task may replace the answer with an object, a list or a number. It was dropped.
- With `cache: true`, a call never gets a cached answer that its schema refuses, such as one that misses a `.refine()`.
- The answer of a managed `backend` passes the `guardrails` and the `outputSchema` of the agent. Nobody checked it.
  `reflection`, `maxBudget`, `maxTokens` and `fallbackModels` say that they have no effect there.
- Conditions read `not contains`, `does not contain` and `not in`. They took the wrong way without a warning.
  `evaluateCondition()` from the main import reads `contains` and `in` too.
- A second gateway on macOS no longer starts on a port that another one uses.
- With `runtime: 'praisonai'`, `lastStopReason`, `returnOutcome` and the errors are the same as without a runtime.
  An answer cut off at the token limit read as complete there.
- `/stop` in a chat with a bot also stops a team.
- When the caller of a JSON route leaves, the agent, team or flow stops. This holds for `AgentOS`,
  `createRouteHandler()` and `createPagesHandler()`. Only the streaming routes did so before.
- An error of a run has the `agentId` of the agent that failed and the `runId`. Both were `unknown` when the model failed.
- A structured answer may have `null` for a field that may be left out. The field is left out then. Arguments of
  tools could do so already.
- A handoff works when it was made by the CommonJS build of the package and the agent by the ES module build, or
  the other way round.
- `import { Agent } from 'praisonai'` works on Cloudflare Workers with the flag `nodejs_compat`, and from
  compatibility date 2026-09-01 without it. A flow may be a constant of the module. `praisonai/core` needs neither.
- `RAG` answers with every provider that an `Agent` can use. It asked for an OpenAI key.
- `GatewayClient` notices a connection that is gone without a close, and connects again. `send()` waited for ever.
- A second `run()` of an `AgentLoop` answers its own prompt. It returned the answer to the first.
- A key in a workflow file that nothing reads gives a warning, with the key that was meant: `actoin`, did you
  mean `action`?
- `getModel()` and `generateText()` send a plain model name to the provider that an `Agent` sends it to, and to your
  own server when `OPENAI_BASE_URL` is set. For `llama3.2` at OpenAI, the error says to write `ollama/llama3.2`.
- Claude through the AI SDK, also on Vertex, answers schemas with a `z.record()` or other parts that its API does not
  take as a schema. They came back empty.
- `seed` and `temperature` of a call count for its plan too.
- `new EnhancedAgent({ stream: true })` streams, and its `tools` take an `Agent`.
- `embedding.provider` of an `EmbeddingAgent` chooses the provider. It was ignored.
- `loadTools(['tavily_search'])` gives the tool under that name.
- `praisonai/core` and `praisonai/mobile` export the error classes, so `instanceof` works there.
- `promptCaching: true` works for Claude on Bedrock.
- Requests to an MCP server that find the token expired at the same time share one refresh. Each used up the refresh
  token before, and some failed.
- A tool definition without the wrapper `function: { ... }` is taken. One without a name gives an error that says so.
- Two chats that save to one history file keep the lines of both.
- The `signal` of a call also stops the requests that search the knowledge: the search query, the reranker and `RAG`.
- `toolsRunOn` with an alpine image: a command that ran out of time says so. It was reported as a failure with exit code 143.
- A reranker with `topK` of 0 or less returns nothing, and asks no provider. (Thanks to @r1shabhsharma05.)
- `historyLimit: 0`, or `getMessages(id, 0)` on a database or a session store, gives no messages. It gave the
  whole conversation. `PostgresSessionStorage` and `SQLiteAdapter` with a limit give the last messages in
  the order they were said. They gave the first ones, or the last ones backwards. (Thanks to @r1shabhsharma05.)
- An autonomous run is not finished when a guardrail or a reflection took the word out that said so.
- `restoreSessionState()` of a team that starts to run meanwhile throws and changes nothing. It could restore a part.
- On Node 18, `usage` and `maxBudget` of a run count handoffs and agents that are tools.
- An answer of Claude or Gemini that is only an empty JSON string is an error, as an empty answer is.
- A `handler` of a task may return `null` when its schema allows it.
- A turn of a simple agent makes 80 promises instead of the 131 of 1.14.0, and takes 53 kB of memory instead of 63.

### Behaviour changes in 1.15.0

- **An answer that the token limit cut off costs up to three more requests**, as in Python, and so does
  each text before a tool call. Before, the first part came back as the answer. `maxTokens` limits
  each request, not the whole answer. For one request and the first part, use
  `outputContinuation: false`. An answer that has to fit a schema is never continued.
- **With `toolsRunOn`, the SDK's own file and code tools work in that place**, no longer on this machine with a warning.
  To let an agent change files here, leave `toolsRunOn` out, or give it a tool of your own.
- **`agent.streamEvents()` with a schema as `output` sends a streaming request** to OpenAI and compatible servers,
  and gives `partial` events before `finish`. It asked for the whole answer before, and still does when the
  server cannot stream one or the stream breaks off. For one request without a stream, use `stream: false`.

## 1.14.0 (December 2026)

One loop runs every agent, and an answer can be a checked, typed value. Read
[Behaviour changes](#behaviour-changes-in-1140) before you upgrade: the first one changes
the answers of agents on GPT-4o, older Claude models, Gemini, Ollama and similar models.

### Typed answers

- `const person = await agent.start('Ada Lovelace, 36', { output: Person })` gives the
  checked value of a zod schema, another Standard Schema or a JSON Schema, and TypeScript
  knows its type (for a plain JSON Schema, write `start<Person>(...)`). `chat()`, `run()` and
  `streamEvents()` take a schema as well.
- A `Task` with `output: Person` has the value in `task.value`, and `task.valueIn(result)`
  reads it from one run of a team or a flow. `handoff({ agent, output: Person })` gives
  `result.value`.
- `agent.run()` is `start()` for programs: it does not print the answer and does not stream.
- `{ returnOutcome: true }` on `run()`, `start()` and `chat()` gives a `RunOutcome`: how the
  run ended, the answer, each step with its tool calls, the messages, the tokens and the
  cost. A run that fails or is cancelled then says so instead of throwing.
- `AgentOptions` and `RunOptions` are the options of an agent and of one call. An editor
  shows what each does and its default. The old type names still work.
- An option of one call that nothing reads is named in a warning, with the right one. So is a
  `Task` option written as in Python, such as `output_json`.
- A structured answer may be a list, an enum, a union or a single value with OpenAI too.
- The answer is found after a model's thoughts, after an example and in a second code fence.
  Of several objects the last one that fits counts.

### Models

- OpenAI, Claude, Gemini, compatible servers and AI SDK models run through the same loop
  and take the same options.
- Every failed model call is an `LLMError` with `provider`, `modelName`, a category and what
  to do about it. The error classes and fields of before still match.
- The `usage` of a provider's answer includes `cachedTokens`, `cacheWriteTokens` and `reasoningTokens`, and
  `maxBudget` counts cached tokens at their lower price.
- `llm: { model, promptCaching: true }` works for Claude. `model` may be an AI SDK model object
  or a provider of your own, here and with `temperature`, `maxTokens` and `fallbackModels`.
- An overload or a rate limit that an OpenAI-compatible server reports inside a stream follows
  `retry` and `fallbackModels`, as long as no text was shown.
- Claude keeps its thinking between rounds of tool calls.
- Claude and Gemini get a schema in their own field for it.

### Smaller and faster

- `import 'praisonai'` loads 140 files instead of 407, and `praisonai/core` 15 instead of
  142. The package is a quarter smaller on disk.
- The exports of `require('praisonai')` load when they are first read. Stack traces with
  `import` point into `dist/esm/joined/`.

### Fixed

- Runs of one agent that overlap no longer mix their reminders to learn, the reason of a
  `retry` event, their skill review or `lastStopReason`.
- Sessions saved to a file are found without a call of `load()`. Before, the next save wrote
  over them. Two programs can share one file.
- A damaged session or learning file is kept as `<name>.corrupt-<time>`, with a warning. It was
  overwritten. A file that exists but cannot be read is an error, not an empty store.
- `FileMemory.compact()` keeps what other programs added to the file.
- An `Agent` put straight into `tools` works as `agent.asTool()` does. It was asked
  `[object Object]`.
- An AI SDK tool whose `execute` is an async generator answers with its last value, not `{}`.
- A function in `toolFunctions` without a definition gets its values one by one when it has a
  plain parameter for each, as in `tools`: `(city) => ...` got `[object Object]`.
- A cached answer keeps its stop reason: one that was cut no longer says `completed`.
- `generateWithTools` returns the last text or the step-limit message when the model's closing
  answer is empty.
- `toolSearch` holds back the tools of every MCP server, not only names with `mcp_`.
- With `learn`, `selfImprove` or a guardrail in words, a cancelled run or `maxExecutionTime`
  also ends the helper request. A finished answer is still returned.
- With `reflection` and a schema, the improved answer is asked for in the schema.
- Critique, plan, summary and other helper requests use the `fetch`, `maxTokens`, retries and
  fallback models of the agent, also with another provider.
- A plan counts toward `maxBudget` and `costSummary`.
- With `db`, the tokens of a plan made by `start()` are saved, and a plan that failed is saved
  as a failed run.
- The token report of a team counts the agents that its members hand off to.
- `lastStopReason` is right after a cached answer and after a plan that failed.
- A `selfImprove` policy that throws no longer fails the answer.
- A tool forced by its name works with models reached through the AI SDK.
- `OpenAIProvider.generateObject()` takes a JSON Schema with optional fields.
- `generateWithTools()` counts its rounds right. `EnhancedAgent` uses `outputSchema`, streams
  with tools, asks for an answer at `maxToolCalls` and adds up the tokens of all requests.
- The answer is printed once: no plan twice, and no critique or verdict after it. Claude and
  Gemini print their answer without streaming too. An agent with `verbose: false` no longer
  silences the others. In a terminal a team prints each answer once.
- A failed model call prints one line. Its details are printed with `LOGLEVEL=debug`.
- `switchModel()`, called by a tool, counts from the next request on with every provider.
- Streamed answers of NVIDIA NIM, Ollama, LM Studio and `openai-compatible/` models that run
  through the AI SDK packages count toward `costSummary` and `maxBudget`.
- A model call that is answered with a web page or an error under status 200 fails with an
  `LLMError` that shows the text, except when an AI SDK model streams. Claude, Gemini and AI SDK errors show the server's own
  message, and "Connection error" says why.
- API keys and the password in an address are kept out of errors and printed agents.
- An error of the OpenAI client keeps its class and its `name`, `Error`: test for
  `instanceof LLMError` or `errorCategory`, not for the name.
- `reasoningEffort: 'minimal'` is sent as `low` to GPT-5.1 and later, which refuse `minimal`,
  also through the AI SDK.
- `mockModel()` with an answer that is no JSON fails a typed answer with `INVALID_OUTPUT`, as a
  real model does. `noModelRequests()` counts for `import` and `require()` at once.
- `jsonSchema()` of the AI SDK works as `outputSchema`, and an autonomous run with a schema
  notices its `completionPromise`.
- A task `handler` may return an object: the answer is its JSON, not `[object Object]`.
- Tool calls that a server sends without an id get one, so that events and results match.
- `import 'praisonai'` prints no warnings in Vite's dev server. A web page without a connection
  reports the failed request, not a missing file of the SDK.
- Without streaming, a model that called a tool nobody offered made the answer `The model
  wants to use tools ...`. The answer is now the text of the model.

### Behaviour changes in 1.14.0

- **No temperature is sent unless you set one**, as in Python, so the default of the model
  counts: 1 for most. It was 0.7 for GPT-4o, Claude before 4.7, Gemini, Ollama and other
  compatible servers. To keep that, use `llm: { model, temperature: 0.7 }`, or
  `{ temperature: 0.7 }` in one call. Nothing changes for GPT-5, GPT-6 (also `gpt-6-luna`, the
  default), the o models, Claude 4.7 and later, and AI SDK model objects: they got none.
- `temperature: 0.7` on `gpt-6-luna` is sent now, as every other value was. This model takes a
  temperature only without reasoning, so its reasoning is then off, and a warning says so.
  Remove the temperature to let it reason.
- A provider or `wrapModel` middleware of your own gets `temperature: undefined` when nobody
  set one. It was always 0.7.
- Visitors of a server (AgentOS, A2A, AG-UI, MCP and the route and server handlers) read only
  the kind and status of a failed model call, such as `The model call failed: rate limit
  (status 429).` The provider's message, the address and the advice are in the log. The text of
  any other error, such as a tool's own, is shown whole.
- An AI SDK tool with `needsApproval` asks before it runs, as `tool({ approval: true })` does:
  the handler of the shared `ApprovalManager`, else the terminal. Without either the call is
  refused.
- A task whose `handler` throws ends the run of its team, as in Python. `onError: 'continue'` or
  `skipOnFailure: true` on that task goes on as before. `start()` does not throw for it:
  `returnResult: true` says what failed.
- In `toolFunctions` without a definition, `(query) => find(query)` hands `find` the value, not
  `{ query }`. Write `({ query }) => find({ query })` for the object.
- An `Agent` in a list of `tools` is offered to the model as `invoke_<name>`.
- For Claude, `promptTokens` and `costSummary.tokensIn` include the tokens read from the cache
  and written to it, as for other models. They were left out.
- Without streaming, an answer that is cut off, and a server error reported under status 200,
  are asked for again. They failed at once or gave an empty answer.
- An empty answer of an OpenAI model is an empty text without streaming too. It was an error.
- A run that is cancelled between two requests or while a tool works rejects with a
  `ModelAnswerError` with the code `CANCELLED`, as one cancelled during a request does. Your
  own reason is in `error.cause`, no longer the error itself. The `name` is `AbortError`.
- An answer that a model refused to give in a schema has the code `REFUSED`, not
  `INVALID_OUTPUT`. The text of model errors is longer.
- `lastStopReason` is `max_steps` after an `autonomy` run that was stopped before it was done.
  It was `completed`.
- A plan is printed when it is complete, not word by word. It follows the agent's
  `temperature` and `maxTokens`, so a low `maxTokens` can cut it.
- When the built-in Claude or Gemini client is refused the field for a schema, the request is
  sent once more without it. Claude's thinking is left out when the instructions, tools or history changed.
- With `maxBudget`, streamed answers of a model on your own machine count at the default
  price, as they did without streaming.
- A guardrail's own answer for a task has to fit the schema of the task. As before, it has to be
  JSON alone, without words around it.
- An answer that fits more than one form of a JSON Schema `oneOf` has the code
  `INVALID_OUTPUT`. Use `anyOf` if several may fit.
- `generateWithTools()` runs the calls of one reply together where that is safe, and rejects
  at once when it is cancelled. Its last request, at the limit, has no `tool_choice`.
- `EnhancedAgent.usage` is the sum of all requests of a chat. It was the last one. It runs the
  tool calls of one reply together where that is safe, sends `tool_choice: 'auto'` with its
  tools, and throws `INVALID_OUTPUT` when an answer does not fit `outputSchema`.
- In TypeScript, a subclass of `Agent` that has its own `run()` no longer compiles unless it fits
  `run(prompt?, options?): Promise<string>`. Rename it if it does something else.
- `declare module` that adds fields to `SimpleAgentConfig` has to name `AgentOptions` now.

## 1.13.0 (December 2026)

The features that Python had and JavaScript did not. Read
[Behaviour changes](#behaviour-changes-in-1130) before you upgrade.

### Agents

- `output` says what an agent prints: `'silent'`, `'verbose'`, `'status'`, `'trace'`,
  `'debug'`, `'editor'` or `'json'`. A file name such as `'report.md'` saves each
  answer.
- `agent.runAutonomous()` repeats a task until it is done, `agent.runUntil()` until a
  score is reached, and `agent.runGoal()` until an independent judge finds the goal
  met. Turns, time, tokens and money can be limited, and checks can be required.
- `maxExecutionTime` limits the seconds of a run. `llm: { model, fallbackModels }`
  asks another model when one is overloaded or gone.
- `reasoningEffort` and settings such as `topP` and `stopPhrases` reach the providers that
  have them. A warning names a setting that a model does not take, such as `topP` on
  Claude 5 or `reasoningEffort` on Amazon Bedrock. `maxBudget` knows the prices of current
  models.
- `context: 'summarize'` puts a summary, written by the agent's model, in the place of
  old turns that no longer fit.
- An agent reads the `AGENTS.md`, `CLAUDE.md` and other instruction files of the project,
  as in Python. `rules: false` ignores them.
- New methods: `asTool()`, `switchModel()`, `onToolCall()`, and `undo()`, `redo()` and
  `diff()` with `autonomy: { snapshot: true }`. `undo()` takes back only what the run
  changed. A file that somebody changed again after the run stays, and a warning names it.
- All 18 hook events fire, and a hook can change or block what follows. Scripts named
  in `.praisonai/hooks.json` run after `HooksManager.loadConfig()`. With
  `blockOnFailure: true` in the list form of `hooks`, a check that throws refuses instead of
  being skipped. Plugins work, and can give tools.
- An approval can change the arguments, tell the model what to do instead, and be
  remembered until the program ends. Nothing is saved for the next start.
- Agents with tools work on GPT-6 Astra and GPT-6.1 to 6.3, over OpenAI's Responses API
  with nothing stored there. `llm: { model, api: 'responses' }` asks for it elsewhere.
- `attribution: true` sends the agent, run and session ids as headers.
- With `runtime`, the model is asked with the agent's own key, address, `fetch` and `llm`
  settings. Toolsets, skills, knowledge, memories, `toolChoice` and the output schema
  reach the runtime, and `guardrails` and `rules` apply to its answer.
- `role`, `goal` and `backstory` reach the model also when `instructions` are given.
- `baseUrl`, `base_url`, `apiBase`, `api_base` and `api_key` are read as `baseURL` and
  `apiKey`. They were ignored, and the requests went to the default server.

### Teams and workflows

- Teams have shared state (`setState()`, `getState()`, ...), token reports, and
  `saveSessionState()` and `restoreSessionState()` to go on with a run later.
- The planner of a team knows the topic and its agents and can use tools. The manager
  uses the key and server of the members.
- `AutoAgents` takes `maxAgents`, `apiKey`, `baseURL`, `memory` and more, and keeps to
  `pattern` and `singleAgent`.
- `flow.streamEvents()` streams a workflow, and a `signal` cancels it. New: `hooks`,
  `history`, `toMermaid()`, a `timeout` for `Parallel`, and routes and parallel steps
  made of agents.
- Workflow files in Python's format run with `YAMLWorkflowParser` and `praisonai-ts
  workflow`, with `route`, `parallel`, `loop`, conditions, schemas, limits and text over
  several lines. A step's `timeout`, in seconds, stops its request, and `condition: false`
  skips the step. Steps that name only an agent run. `yes`, `no`, `on` and `off` work for
  settings that are on or off. The older `loadWorkflowFromFile()` keeps its own format, with
  `timeout` in milliseconds, and reports the steps that it cannot read.
- `AgentTeam({ context: 'summarize' })` summarizes earlier answers near the limit.
- `BackgroundRunner` runs functions and agents in the background, with a limit,
  progress, time limits and cancelling.

### Memory, chats and knowledge

- An agent with a `sessionId` and no `db` remembers its conversation after a restart. The
  id may be a number.
- `db()` also takes `postgres://`, `mysql://`, `libsql://` (Turso) and `redis://`, and
  records runs, tokens and tool calls. `redis://` needs version 4.6 or later of `redis`.
- `memory` takes `sqlite`, `chroma`, `mongodb`, `redis`, `postgres` and `learn`, and
  `userId` keeps people apart. `Memory` runs its `hooks`.
  Python reads the same SQLite tables.
- `knowledge` takes web addresses, folders, PDF, Word, Excel, PowerPoint and ZIP files,
  and can be saved in SQLite, Chroma, Qdrant, Pinecone or Weaviate.
- Chunks end at sentences or words. `Chunking` has the strategies `recursive` and
  `semantic`, and never cuts an emoji in half.
- `agent.query()` and `RAG` answer with numbered citations. Graph RAG can search and
  save. `rerank: true` uses the reranker of the knowledge, once.
- `knowledge` of an agent takes Python's setting names, such as `vector_store`,
  `embedder` and `reranker`. Plain texts work in React Native.
- Every spelling of an address and a key works for embeddings: `baseUrl`, `baseURL`,
  `base_url`, `apiBase`, `api_base`, `api_key`.

### Tools and MCP

- Named toolsets (`files`, `shell`, `coding`, `web`, `research`, ...) attach working
  tools. File tools stay inside the working folder; writes and commands ask first.
- Web search works without a key.
- Agents open skills when they need them. They can run the scripts of a skill, after
  approval, when the skill lists `run_skill_script` in `allowed-tools` or
  `PRAISONAI_ENABLE_SKILL_TOOLS=1` is set.
- `sandbox` and `toolsRunOn` take `docker`, `daytona`, `e2b` and `modal`. The built-in
  `execute_command` runs there too; the file tools and `execute_code` run on this machine, and
  a warning says so.
- `tools: mcp` takes an `MCP` object as it is.
- A tool file may export a plain function.
- Firecrawl and fastCRW take `apiKey` and return `rawHtml` and `screenshot`.
- MCP clients reach local, streamable HTTP and SSE servers, with sign-in in the
  browser. Over WebSocket they work with servers made with the official SDKs, and send keys
  and headers in Node.js with the `ws` package. `serveAgents([support, billing])` offers
  agents to any MCP client.

### Special agents

- `VideoAgent` makes videos with Google's Gemini Omni. `ImageAgent` can edit and vary
  images. `OCRAgent` reads documents with Mistral. `AudioAgent` works with OpenAI,
  ElevenLabs, Deepgram, Groq and Google.
- `DeepResearchAgent` uses the research services of OpenAI and Google.
- `RouterAgent` picks a model for each question, and `QueryRewriterAgent` has all six
  strategies of Python.

### Servers and bots

- `Bot` runs an agent on Telegram, Discord, Slack and WhatsApp, `BotOS` several of them,
  and `praisonai/gateway/server` serves agents and bots on one port.
- The gateway gives each token its own rights (`authScopes`), lets others watch a session
  (`sessionVisibility: 'read_only'`) and asks the connected operators before a tool runs
  (`setApprovalBackend(gateway.approvals)`). `POST /hooks/<path>` starts an agent, and
  `GET /metrics` is for Prometheus.
- `praisonai-ts gateway start` and `gateway doctor` read Python's `gateway.yaml`, and so
  does `gatewayFromConfig()` from `praisonai/gateway/config`.
- `GatewayClient` from `praisonai/gateway/client` talks to a gateway from your program. When
  another client continues the same session, it stops and says so. A message that is larger
  than the gateway allows is refused at once.
- Bots: `routes` picks another agent for direct messages or groups.
- AgentOS streams, runs teams and workflows, and serves `/openapi.json` and `/docs`.
- `A2A` and `AGUI` serve an agent over those protocols.
- The handlers for Express, Hono, Fastify, Nest and Node stream the answer of
  `streamText()`, as the Next.js handler does, and stop the model when the client leaves. To
  `streamText` of the `ai` package itself, pass the `signal` that the handler gets. An answer
  that fails ends with `data: {"error": "..."}`. A handler can return
  `agent.stream(prompt, { signal })` directly. A Next.js handler made with `agent` sends one
  JSON answer unless you set `streaming: true` or `'ui-message'`.
- Bots split a long answer at a space, and never inside an emoji.
- `praisonai/mobile` works in React Native 0.79 and later, also with Claude and Gemini
  models. It has not been tried on a phone yet.
- On Cloudflare Workers an agent, a team and `createRouteHandler()` can be made at module
  level. A `sessionId` needs a `db` there, and a warning says so.

### Tracing and evaluation

- Traces go to LangWatch, Arize, Axiom, Braintrust, Helicone, Laminar, Maxim,
  Scorecard, SigNoz, Traceloop, Weave or any OTLP address, without another package.
- Managed Agents send `callableAgents` as Anthropic's `multiagent`.
- `accuracyEval({ model })` lets a model judge an answer.

### Command line

- `chat`, `run` and `interactive` take `--tools`, `--memory`, `--knowledge`, `--mcp` and
  `--session`. `run --agent` runs the agent of a YAML or JSON file.
- `praisonai/scheduler` and `scheduler create` keep schedules such as
  "every monday 9am". Several workers can share one job queue.
- `llm json "<prompt>"` answers in JSON. `benchmark --real` fails when a request fails.
- YAML config files with `profiles`, and `PRAISONAI_CONFIG`, work.
- `mcp add <name> <address> --header KEY=VALUE` saves headers for a remote server.
- `providers test` and `llm test` take `--base-url`. `openai-compatible/<model>` reads
  `OPENAI_COMPATIBLE_BASE_URL` and needs no key, but the packages `ai` and
  `@ai-sdk/openai-compatible`.
- `--json` prints only JSON, also with `--verbose` or `LOGLEVEL=debug`: log lines go to
  stderr.
- `git log` shows the whole subject of a commit that has a `|` in it.
- `chat`, `run`, `agent` and `agents` use the whole question when it has no quotes.

### Fixed

- Turns of one agent that overlap no longer run each other's tools, share a loop
  count or mix in a saved chat.
- A model request that timed out was sent up to three times. It is sent once.
- Models other than OpenAI's had one minute to answer. Every model has ten.
- Agents with tools work with DeepSeek and Kimi models that think.
- A model name without a provider goes to the provider of its family, not to OpenAI:
  `mistral-`, `mixtral-` and `codestral` to Mistral, `command-` to Cohere, `deepseek-` to
  DeepSeek, `grok-` to xAI, `llama-` and names with `groq` to Groq. Claude and Gemini names
  did so before. Other names, such as `kimi-k2` or `llama3.2`, go to OpenAI: write the
  provider before them, as in `ollama/llama3.2`. With an address of your own, plain names
  stay there; with only `OPENAI_BASE_URL`, Claude and Gemini names do not.
- A model name with a slash of its own, such as `meta-llama/Llama-3.3-70B`, works with
  `baseURL`. Where the name begins like a provider, write `openai/` before it.
- `aiGenerateText`, `aiGenerateObject`, `aiGenerateImage`, `aiEmbed`, `getModel()` and
  `createModel()` ask the provider that the model names. `aiGenerateObject` and
  `aiStreamObject` take a plain JSON Schema, and `aiEmbed` and `aiEmbedMany` need no other
  package for OpenAI models.
- `baseURL` beside a model object, such as `llm: openai('gpt-6-luna')`, has no effect, and a
  warning says so. Give it to the model: `openai('gpt-6-luna', { baseURL })`.
- Amazon Bedrock with AWS keys takes `maxTokens`.
- A tool that throws a text, or nothing, is a failed call and no longer ends the run.
- `google-vertex` works with `GOOGLE_VERTEX_API_KEY` or a Google Cloud sign-in, and Amazon
  Bedrock with `AWS_BEARER_TOKEN_BEDROCK`, `AWS_PROFILE` or a role.
- Rules given as a regular expression with the `g` flag match every time.
- `createCachingMiddleware()` tells apart prompts that begin the same, and the providers
  and addresses of models wrapped with `wrapModel()`.
- `createEncryptionHooks()` decrypts the results of `search()` and accepts async functions.
- `tools.guard()` returns `safe`, `threats` and `decision`, throws without a verdict, and
  checks a text that starts with an address instead of opening it.
- Memory keeps the key and address of its `embedder` beside an `embeddingModel`.
- A failover profile with its own server and key does not get the headers of `auth`.
- `tools test` and `tools doctor` name a missing package or login.
- YAML: `\xE9` and `\u0BA4` in double quotes are read as letters, and whole numbers beyond
  JavaScript's safe range stay text.
- Error answers of the web handlers, A2A, AG-UI and AgentOS leave out keys, header
  values and passwords in addresses. So do the logs of provider errors.
- The file tools delete or move a link itself, not the file it points to.
- Firecrawl 4, Superagent and Bedrock AgentCore tools work with the current packages.
- `valyuCompanyResearch` asks about the company in the question. It takes `company` and
  `sections`, returns `{ company, report, sections, sources, missing }`, and throws when no
  section has an answer.
- Turns under one `runId` are one run in the database.
- Several programs can start at the same time on an empty database, and programs that learn
  under the same name keep each other's entries.
- `maxDuration` of the Next.js handlers ends an answer that takes longer, and
  `AgentOSConfig.logLevel` works.
- Next.js and other bundles can use the sandbox and other Node features on the server.
- With the dev server of Vite 8, `praisonai/core` answers with Claude, Gemini and other
  models, not only with OpenAI's.

### Behaviour changes in 1.13.0

**Cost, privacy and files**

- An agent in a folder with an `AGENTS.md`, `CLAUDE.md` or another instruction file sends
  it with every request, up to 10,000 characters. A message says so once. `rules: false`
  turns it off for an agent, `PRAISONAI_INSTRUCTION_FILES=false` for a whole program: do
  that on a server whose files are not meant for its visitors.
- `start()` with `autonomy: 'full_auto'` or `mode: 'iterative'` works over up to 20
  turns until the task is done, so it can cost more. Set `autonomy.maxIterations`
  lower, or `mode: 'caller'` for one turn. `chat()` stays one turn. `start()` with
  `planning` makes one request for the plan, one for each step and one for the report.
- A `sessionId` without `db` saves the conversation as text in
  `~/.praisonai/cli/sessions`, and any agent with that id goes on with it. A message
  says so once. `autoPersist: false` and `autoRestore: false` turn it off.
- Guardrails send a rejected answer back up to 3 times. It was 0: set
  `maxGuardrailRetries: 0` for that. `stream()` then gives the text once it is accepted.
- Claude 5 models may write up to 20,096 tokens, their thinking included, when `maxTokens`
  is not set. It was 4,096. Set `llm: { model, maxTokens }` for a lower limit.
- `maxBudget` with `onBudgetExceeded: 'stop'`, the default, refuses a request whose estimated cost
  does not fit, before it is sent. The estimate includes `maxTokens`, or 1,024 tokens.
- `DeepResearchAgent` without a search tool starts a paid background job at OpenAI.
  `provider: 'litellm'` keeps the old way. With a `searchTool` of your own it searches in
  up to 5 rounds, one request each, and writes the report: `maxIterations: 1` for one round.
- `AutoAgents` asks the model up to 3 times for a plan that can be used. It was once.
- `RAG.query()` asks a model for the answer and needs its key. It returned the found texts:
  `retrieve()` does that, without a model. The ids of citations are `1`, not `[1]`.
- A `vector_store` of `Knowledge`, or of an agent's `knowledge`, that was ignored is now used. Await `aget()`,
  `agetAll()` and `adelete()` with it. The same text is kept once.
- An `embedder` of `Knowledge`, or of an agent's `knowledge`, that was ignored is now used:
  the texts go to that provider, which costs embedding requests.
- The `knowledge` of an agent uses the agent's own server and key for embeddings and for a
  chat model in `rerankModel`. For another server set
  `embedderConfig: { baseUrl, apiKey }`.
- `rerankModel` turns reranking on, also without `rerank: true`. A chat model there gets
  one paid request for each text.
- `context: { strategy: 'summarize' }` makes an extra request each time it shortens.
- `setEmbeddingConfig()` also applies to `embedMany()`, `EmbeddingAgent`, `aiEmbed`,
  knowledge, and Chroma and MongoDB memory: embed saved texts again if you use it. Its key
  and dimensions are only for the provider they were set with. A named embedding provider
  without its key is an error, and so is one that nobody knows, unless you give its address.
- `agent.embed()` uses the agent's own key and address. If that server has no embedding
  models, name another key: `setEmbeddingConfig({ apiKey })`.
- `auth` never falls back to `OPENAI_API_KEY`.
- `memory` with a `backend` saves the conversation there. It was kept in the program. `file`
  and `sqlite` write to `.praisonai` in the working folder; `redis` uses `REDIS_URL`,
  `postgres` uses `DATABASE_URL`; `mongodb` and `chroma` use their servers. Without a
  `userId` every new agent starts a store of its own, but agents with `mongodb` share one.
  `backend: 'in_memory'` saves nothing.
- An `AgentTeam` whose `memory` has a `backend` follows the same rules. Python uses the name
  `praison` when there is no `userId`: pass `userId: 'praison'` to share a store with it.
- `praisonai-ts image generate` saves the picture in the current folder when the model
  sends the image itself. It printed it as text. `--file` names the file.

**Agents and tools**

- Agents and teams print answers on a terminal only. In a pipe, a log or a server, set
  `verbose: true` or `PRAISON_VERBOSE=true` to print them.
- The prompt names the skills, and the agent opens the one it needs, which takes one
  more call. `PRAISONAI_DISABLE_SKILL_TOOLS=1` sends their full text again.
- Local MCP servers no longer get all environment variables, only basic ones and those
  in `env`. Name the keys that a server needs there.
- Tools that an MCP server marks as destructive ask for approval with the `MCP` class,
  and a failed tool of that class throws. `allowedTools: []` gives no tools.
- The answers "session" and "always" to an approval are remembered until the program ends:
  for the same place or command, and for other tools for every call of the tool. An approval
  that changed the arguments covers only calls with those arguments.
- A hook for `pre_llm_call`, `pre_user_prompt` or `run_started` that returns `null` stops
  the run with an error. It had no effect. More hooks fire than before, and Python's names,
  such as `before_tool`, work too.
- The toolsets `research` and `safe` hold the same tools as in Python: `research` also has
  the file tools and `safe` has `read_file`, for the working folder. Writing and deleting
  ask for approval, and so does reading `.env` files, private keys and credential files.
  Other files are read without asking. `research` and `scraping` read pages with
  `scrape_page` and `crawl` of the SDK, not with Firecrawl.
- A guardrail `check` may answer with `true` or `false`, `[passed, message]` or an object,
  in every place. An answer that cannot be read counts as failed; it passed.
- A folder given as `knowledge` leaves out `.env` files, private keys and credential files,
  with a warning. Name such a file by its own path to include it.
- `Knowledge.add()` keeps capital letters. It saved texts in lower case.
- `createSimpleRAGPipeline()` finds texts by their words, so a question without a matching
  word finds nothing, and `retrieve()` keeps to its `filter`.
- `Chunking` with the strategy `sentence` or `paragraph` and a `chunkSize` puts neighbours
  together up to that size. Leave `chunkSize` out for one chunk each.
- A named `auth` provider that returns no key is an error, as is an unknown name for
  `autonomy`. Unknown options of an agent give one warning.
- A tool with `approval` also asks when `toolsRunOn` runs it elsewhere.
- `web: true` without a Tavily key searches without a key.
- Settings that did nothing before now work or give a warning that names them.
- A refusal of the model gives its words, or an error with the code `REFUSED`. It was
  an empty text. `lastStopReason` is then `error`; it was `content_filtered`.
- Claude models before 4.7 get `temperature` or `topP`, not both: with both set, the
  `temperature` is sent, and a warning says so.
- Plain names that begin with `mistral-`, `command-`, `deepseek-`, `grok-` and so on need the
  package and the key of their provider, such as `@ai-sdk/xai` and `XAI_API_KEY`.
- With `baseURL` or `OPENAI_BASE_URL`, a name whose first part is no known provider, such as
  `antropic/claude-sonnet-5-5`, is sent whole to that server. It was an error.
- `VisionAgent`, `VideoAgent` and `CodeAgent` no longer remember earlier questions.
- `readOnly` of the Postgres client lets only reading statements through.
- Types: `SecurityPolicy.id`, and `original` and `replacement` in the answer of
  `tools.redact()`, are optional.

**Teams and workflows**

- A team without `tasks` gives each agent all of its instructions, not only the first
  sentence. An unknown `process` throws.
- Conditions read a variable without `{{ }}` (`score > 80`), ignore quotes around a text,
  and treat `off`, `no`, `none`, `null` and `0` as false: `when('{{answer}}', ...)` with the
  answer "no" now takes the other steps.
- `AgentTeam({ context: true })` follows the model's context window instead of 8,000 tokens,
  so it can send more. `maxTokens` limits it.
- `AutoAgents` makes at most 3 agents unless `maxAgents` says otherwise.
- A task that a workflow reaches again runs again, up to `execution.maxIter` plus one step
  for each task. A loop over an unknown variable throws.
- Workflow files: the later steps of an agent without a `name` are called `writer_2`,
  `writer_3` and so on in the results, as in Python. `get('writer')` and `{{writer}}` still
  give the last answer of the agent; `{{writer_output}}` is the one of the first step.
- Workflow files: a step whose `action` does not say `{{previous_output}}` gets the answer
  before it added to its prompt, and `expected_output` is added too. An agent that a route
  chose gets the request as well. `planning: no`, `verbose: no` and `output_json: no` turn
  the setting off; the word turned it on.
- A condition with `and`, `or`, `not` or brackets around a comparison is false, and a
  warning says that it cannot be read. Some of them were true. Put quotes around a text that
  has such a word: `"{{first}} and {{second}}" in {{text}}`.
- `praisonai-ts workflow --parallel` waits for the steps in `depends_on` and for those that a
  task or condition names, and hands on their answers. A step does not run when one of its
  `depends_on` failed.
- When one of the agents of a `Parallel` fails, the flow goes on with the other answers. It
  ended without output. A function or a `Task` that fails still ends it, unless it has
  `onError: 'skip'`.

**Servers**

- Servers without a key refuse web pages of other sites. AgentOS allows pages of
  localhost only, unless `corsOrigins` or `apiKey` is set, and an `MCPServer` without
  `authToken` answers this computer only.
- The Slack bot needs no `@slack/bolt`. With `agent`, unknown users are refused unless
  you allow them.
- A2A refuses wrong parameters before the agent runs.
- `createHttpHandler`, `createExpressHandler`, `createHonoHandler`, `createFastifyHandler`
  and `createNestHandler` answer a `streamText()` result as server-sent events. It was JSON:
  `streaming: false` for that. A stream that fails ends with an error event and without
  `[DONE]`, in the Next.js handlers too. A body that is not JSON gets status 400, not 500,
  and so does a message to AgentOS that is not text.
- `createMCPSecurity({ apiKeys })` without a policy asks every HTTP request for one of the
  keys. An `authenticate` policy decides by itself, as before.
- `A2A.stop()` cancels the tasks that are still running.
- `MCPServer` checks the arguments of a tool against its schema: `"5"` becomes `5` where a
  number is asked for, and other values are refused. `start()` without a port talks over
  stdio; it did nothing.
- `MCPClient` over WebSocket refuses a server whose first answer has no `protocolVersion` or
  no version of the server, as over HTTP. It throws when `oauth` is set, which it ignored.
- Chroma needs its v2 API, and Qdrant version 1.10 or later.

**Command line**

- Failed commands and unknown subcommands end with an exit code above 0. Several ended
  with 0. A check that says no, such as `sandbox check`, ends with 1. `eval accuracy` asks a
  model to judge.
- `tools info --json` gives `packageName: null` for tools that need no package, such as
  `tavily`.
- `chat` sends a system message, as `run` did. It asks for markdown only when the answer is
  shown on a terminal.
- `true` or `false` right after an on/off option is its value: `--stream false` or
  `--json=true`. It was part of the question. After `--` everything is text.
- Instruction files cannot include `.env` files, private keys or credential files with
  `@path`. A warning names them. `rules: { files: [...] }` still reads what you name there.
- `run --agent` runs the agent of the file, and ends with 1 when it cannot be read. It was
  ignored.
- Telemetry is off unless `PRAISONAI_TELEMETRY_ENABLED=true` is set. `telemetry status` says
  so, `telemetry enable` ends with 1 when it is off, and `telemetry disable` with 0.
- Unknown options end with exit code 2 and the nearest name. They were ignored. So do an
  unknown `--profile`, `--process` or `--output`, and an option without its value.
- `tools test --live` fails when the tool reports an error. `tools.redact()` needs `model`
  when `OPENAI_BASE_URL` names another server.
- A tool file whose function calls another function to make the tool must export the tool.

## 1.12.0 (December 2026)

A lighter package, tools that run together, teams you can watch and cancel, and
answers and limits you can rely on. Read
[Behaviour changes](#behaviour-changes-in-1120) before you upgrade.

### Agents

- Tools that the model asks for in one reply run together, up to five at a time.
- At `maxIterations` the agent asks once more, without tools, and returns that
  answer. The same call with the same result is stopped at the 8th time.
- Tool calls and their results are remembered in later turns and in saved chats.
- `context` limits what is sent. A request refused as too long is shortened and
  sent again.
- Structured answers are checked against their schema, on every provider and for
  every kind of schema. An answer that does not fit goes back to the model within
  `maxGuardrailRetries`. `stream()` with tools and a schema gives the structured
  answer too.
- Cancelling a run ends it at once, also while a tool runs.
- `JSON.stringify(agent)` and `console.log(agent)` do not show API keys. The same goes
  for teams and provider clients.
- `agent.costSummary` and `agent.totalCost` tell you the tokens, calls and cost of
  an agent so far. `maxBudget` counts a stream once when the server repeats its
  usage.
- `agent.chat([{ type: 'text', text }, createImagePart(url)])` sends pictures, and
  they reach OpenAI, Claude, Gemini and the AI SDK in the right format, also without
  a question.
- Memory and knowledge answer normal questions without an embedding key: "What is
  my dog called?" finds "My dog is called Rex". Other word forms, numbers, German,
  Tamil and Chinese work too.
- Long knowledge files are embedded in pieces. A file that cannot be embedded gives
  a warning instead of failing the turn.
- `setHistory()` accepts a history that was cut or filtered. To keep only the text,
  leave out the entries with the role `tool`.
- After a handoff, the target agent sees the user's earlier question also when tools
  ran in between. A saved chat cut by `historyLimit` no longer starts with half a
  turn.
- `FileMemory` entries saved before you set an embedding provider are found again.
- Saved chats keep their order when turns overlap within one millisecond.

### Teams and workflows

- `team.streamEvents()` streams a whole team; each event names its agent and task.
- `team.start(input, { signal })` can be cancelled. `returnResult: true` returns the
  status, answer and error of every task. `rerun: true` runs `Task` objects again
  that already have an answer.
- `new AutoAgents().start(text)` runs the team it plans; `tools` lists what it may
  use.
- `repeat(agent, { until }).run(input)` works. The planner uses its agent's key.
- A task's answer that does not fit its schema is asked for again within the task's
  `maxRetries`.
- A team with `memory: true` finds up to 3 fitting entries for each task.

### Tools

- `tool()` and `createTool()` know the types of their arguments from a zod, Valibot
  or ArkType schema. `createTool()` also accepts `execute`.
- `tools` takes MCP tools, AI SDK tools and named sets such as
  `await client.tools()`, besides lists. So does `tools` of a `Task`.
- A tool's `execute` gets `{ agentName, sessionId, signal, toolCallId }` as second
  argument.
- Plain functions with default values or destructured inputs are described
  correctly; minified ones give a warning. A tool that takes nothing runs when the
  model sends no arguments.
- The terminal asks one approval question at a time.

### Models

- `praisonai/anthropic`, `/google`, `/openai` and `/openai-compatible`:
  `llm: anthropic('claude-sonnet-5-5')`.
- Any AI SDK model object, such as `openai('gpt-6-luna')`, works as `llm` or `model`,
  with AI SDK 4 to 7. The `ai` package is not needed for that.
- `Retry-After` is honoured, and a request that failed because no credit is left
  fails at once.
- Tool arguments that are not valid JSON no longer end a Claude run.
- `toolChoice: 'required'` and a tool name work on Claude. Models that no longer
  take a forced choice are asked in the system prompt.
- `openaiCompatible()`, `ollama/...` and `lm-studio/...` report token usage for
  streams. A server that refuses `stream_options` is asked once, then streams
  without it.
- A provider added with `registerProvider` is used when `ai` is installed.
- OpenAI embeddings work for more than 2048 texts, and from servers that ignore
  base64.
- `generateSpeech()`, `transcribe()` and everything on ai 4 use `OPENAI_BASE_URL`;
  `generateImage()` works on ai 4 and 5.
- `praisonai-ts voice speak` uses the `--model` you give it.

### Web apps

- `createRouteHandler` and `createPagesHandler` accept `streaming: 'ui-message'`:
  the answer, tool calls and errors arrive in the format that `useChat` (ai 5, 6
  and 7) reads. `streaming: true` is unchanged.
- `toUIMessageStreamResponse` and `pipeUIMessageStreamToResponse` take
  `agent.stream()`, `agent.streamEvents()` or a `streamText()` result.
- A team route with `streaming: 'ui-message'` shows the tool calls of its members and
  the answer.
- `createRouteHandler({ agent })` with your own `chat()` object passes the earlier
  messages in the prompt. Give a function (`agent: () => new MyAgent()`) if the
  object remembers conversations.

### Tracing

- `setObservabilityAdapter()` records every agent, team and workflow run, with spans
  for model calls (token usage), tools, handoffs, tasks and steps. Content is left
  out unless you pass `{ recordInputs: true, recordOutputs: true }`.
- The same runs give OpenTelemetry spans after `initOpenTelemetry()` and
  `enableAITelemetry()`.
- LangSmith runs get valid ids and keep all metadata and the real error. Langfuse
  `flush()` waits for batches already being sent. LangSmith runs are sent in
  batches; at most 5,000 wait, and `flush()` reports any that were lost.
- A cancelled run is recorded as cancelled, and an answer that was cut off as failed.

### Testing

- `praisonai/testing` tests an agent offline: `mockModel()`, scripted tool calls and
  errors, `expectToolCalled()` and `model.assertComplete()`. It works in Jest,
  Vitest and node:test.
- `ScriptedModel` can script tool calls, errors, token usage and finish reasons, and
  records the whole request.

### Command line

- Commands keep their data between runs, in `~/.praisonai/cli` or in the `--db`
  database (lists and sessions).
- `interactive` answers with the model, `chat --session` remembers, `run --tools`
  works, and `agents run --agents` runs every agent.
- New: `scheduler start`, `--timezone` and `planning list`. A wrong cron expression
  is an error.

### Package

- `npm install praisonai` installs about a third of the packages it used to.
- `praisonai/core` is a small entry (Agent, AgentTeam, Task, tools, handoffs) for
  servers, browsers and edge runtimes.
- Next.js 15 and 16 build with Turbopack and webpack without
  `serverExternalPackages`. webpack, Turbopack, esbuild, Rollup and Vite's server
  build work when optional packages are not installed; a missing one gives the
  install command when it is used.
- Bundlers drop unused parts, and ES module users get ES module types.
- `groq/...` and similar model names work in Next.js without
  `serverExternalPackages` when `node_modules` is deployed with the app. If it is
  not, pass a model object.
- The ES module build no longer loads a second copy of the SDK, so
  `instanceof Agent` holds for agents a team builds.

### Behaviour changes in 1.12.0

**Agents and tools**

- Tools can overlap. If yours must not, mark them `tool({ parallel: false })` or set
  `toolConfig: { parallel: false }`. `tool_result` events can arrive in another
  order than `tool_call`: pair them by `callId`.
- Reaching `maxIterations` used to throw. Check
  `agent.lastStopReason === 'max_steps'` instead. It still throws when there is no
  text at all. If that last answer was itself cut off, the reason is
  `length_truncated`.
- A tool that polls should wait inside the tool, or return something that changes:
  the 8th equal result in a row ends the round.
- A forced `toolChoice` applies to the first round only. Calls over
  `maxToolCallsPerTurn` are reported to the model, not dropped, and the limit holds
  for every provider.
- Arguments that do not fit a tool's schema no longer reach your function; the model
  gets an error that names the field. If a tool relied on loose input, loosen its
  schema. With a schema object, your function gets the parsed value: defaults filled
  in, transforms applied, unknown fields dropped by zod.
- A value in `tools` that is not a tool (a number, a string, null) throws when the
  agent is created.
- A tool with `approval: true` is refused at once when nobody can be asked.
- `getHistory()` also returns tool calls and results (role `tool`), and
  `historyLimit` counts them. Agents that use many tools send more tokens per turn:
  set `context: true` to bound it.
- `context: true` follows the window of the model. It was 8,000 tokens, for
  recording only.
- Cancelling `stream()` or `chat()` in the middle of an answer throws an `AbortError`;
  they used to end as if complete. Put `try`/`catch` around a loop that you cancel.
- `agent.totalCost` and `agent.costSummary` are read-only getters.
- An answer that does not fit its schema fails with the code `INVALID_OUTPUT`; the
  answer is in `partialText`. It is not asked for again unless you set
  `maxGuardrailRetries`, for example to 2. Do that for Claude, which gets the schema
  as text. JSON inside a code fence is returned without the fence.
- `streamEvents()` marks the text of an agent with a schema as `provisional` until the
  answer is checked.
- With reflection or guardrail retries, `stream()` gives only the final answer, so
  its text arrives later. Use `streamEvents()` for live text and drop it on the new
  `retry` event.
- Agents and tasks with memory add up to 5 fitting memories to a prompt, teams up to
  3; long ones are cut to their best passages. To leave them out, with the knowledge,
  call `agent.chat(text, undefined, undefined, { skipRetrieval: true })`.
- Tool calls and results count in a handoff's `maxContextMessages`.
- Update every process that shares a chat database together. Older versions send
  saved tool results without their call id, which providers may refuse.
- A saved chat that cannot be read or saved is always reported, also with
  `verbose: false`.

**Teams and workflows**

- When a parallel task fails, `start()` waits for the other tasks, then throws the
  same error with their answers on `error.teamResult`. To stop early, abort a
  `signal`.
- A team whose manager fails throws. It used to return empty answers.
- Teams that use the same `Task` objects at the same time work on copies: read what
  `start()` returns, not the Task.
- `{{name}}`, `{{input}}` and `{{previous_output}}` in the task of a flow's agent
  step are filled in, and a placed `{{previous_output}}` is not added at the end as
  well.
- When AutoAgents gets no usable plan it warns, and its one agent gets your task.

**Models and search**

- A failing model call sends at most three requests on every provider. It was up to
  nine. `retry: { maxRetries: 3 }` means four requests in all, and the first wait is
  then `baseDelay`, 5 seconds. Set it lower for quick retries.
- OpenAI, Claude and Gemini use the built-in client even when `ai` is installed. Set
  `PRAISONAI_BACKEND=ai-sdk` for the old behaviour. For Claude and Gemini, errors
  then carry `status` and the provider's message instead of the `AISDKError` codes. A
  Claude `baseURL` always calls `/v1/messages`; a gateway with another path needs
  `PRAISONAI_BACKEND=ai-sdk`.
- Chat and embedding requests are sent with `fetch`, not with the `openai` package.
  Tests that replace the `openai` package now send real requests: use
  `allowModelRequests(false)`, a local server or your own `fetch`.
- `VisionAgent`, `VideoAgent` and `createComputerUseAgent()` use `gpt-6-luna` by
  default, because OpenAI switches `gpt-4o` off on 14 January 2027. If your own code
  names `gpt-4o`, `gpt-4o-mini`, `gpt-4.1` or `gpt-4.1-mini`, change it before then.
- `AudioAgent`, `OpenAIVoiceProvider`, `voice speak` and `generateSpeech()` without a
  model name speak with `gpt-audio-1.5`, because OpenAI switches `tts-1`, `tts-1-hd`
  and `gpt-4o-mini-tts` off on 6 January 2027. If your own code names one of them,
  change it before then; until then it works and logs a warning. The new model costs
  about $0.08 per minute of speech, not $0.015, and needs a paid OpenAI usage tier. It
  is a chat model: `speed` is only a hint, and a warning tells you when much of the
  text was read differently. With an `OPENAI_BASE_URL` that is not OpenAI's, the
  default stays `tts-1`; `OpenAIVoiceProvider` always uses OpenAI.
- The default models are `openai/gpt-oss-120b` for Groq and `command-a-03-2025` for
  Cohere. The old ones were shut down.
- Streamed OpenAI requests include `stream_options: { include_usage: true }`. If you
  compare request bodies in tests, update them.
- `agent.getBackend()` returns a counting wrapper, not the object you passed. Compare
  `modelId`.
- `KnowledgeBase` with an embedding provider no longer drops results below 0.7
  similarity. To keep that, set `similarityThreshold: 0.7`.
- Search scores have a new scale, where 1 means that the text holds the whole query.
  Check any limit you compare scores with.

**Web apps and tracing**

- A memory file or your own memory store is shared by all visitors of a route. Use
  `memory: true` to keep them apart.
- `toUIMessageStreamResponse` used to send plain text as bare JSON strings, which no
  `useChat` could read. Visitors see "An error occurred."; pass `onError` to choose
  the text.
- Leaving a `streamText()` loop early stops the model. To let it finish, await
  `result.text` or call `consumeStream()`.
- If you already call `setObservabilityAdapter()` with Langfuse or LangSmith, or
  `initOpenTelemetry()` with `enableAITelemetry()`, runs are now sent there. Use
  `noopAdapter` or `disableAITelemetry()` to stop it.
- Trace and span ids are UUIDs.

**Command line**

- Commands that did nothing now exit with 1, an unknown command with 2. Scripts that
  ignored this need a check. `eval reliability` needs `--input`.
- `--help` after a command shows help and does not run the command. `guardrail check`
  exits with 1 when the content fails.

**Package**

- These packages are no longer installed with `praisonai`: `@airweave/sdk`,
  `@mendable/firecrawl-js`, `bedrock-agentcore`, `better-sqlite3`, `boxen`, `chalk`,
  `cli-table3`, `figlet` and `ora`. Install the ones you use.
- Without `better-sqlite3`, SQLite storage uses the driver built into Node (22.13
  and later). On older Node install `better-sqlite3`, or sessions stay in memory and
  a warning says so.
- The SDK uses openai 6. If you check errors with `instanceof OpenAI.APIError`,
  update openai in your app too, or check `error.status`. `error.headers` is now a
  `Headers` object (`error.headers.get('retry-after')`), and `error.request_id` is
  `error.requestID`.
- An update with an old lock file keeps the packages that were dropped. Run
  `npm uninstall praisonai && npm install praisonai` to remove them.
- Errors about a missing package have a new wording. Check
  `error.code === 'MODULE_NOT_FOUND'`.
- Known problem: `praisonai/core` in a browser page does not build while `ora` or `boxen`
  is installed, for example left over from 1.10.0. Uninstall them.
- Yarn 1 on Node 20 refuses `@hono/node-server` 2.2. Add
  `"resolutions": { "@hono/node-server": "2.1.13" }` to your package.json.

## 1.11.0 (not published on npm: upgrade to 1.12.0)

This release makes the README and the main docs pages work as written, and
stops options from failing silently. Some of the corrections change what
existing programs do: read [Behaviour changes](#behaviour-changes) before you
upgrade.

### Agents

- `maxTokens`, `reasoningEffort`, `seed` and parallel tool calls work. They used
  to break OpenAI requests.
- When a model takes tools only without reasoning, the request is sent again in
  the form the model accepts. A model that needs OpenAI's Responses API gives an
  error that says so.
- `start()` and `stream()` remember the conversation, as `chat()` does.
- An answer that was cut short, blocked, cancelled or failed is reported as
  such, never as a complete or empty answer. `lastStopReason` says which, also
  when a guardrail, rule or hook ends the run.
- An empty answer no longer makes later turns fail with Anthropic.
- `outputSchema` and `outputJson` work with every provider, and `outputSchema`
  can be a zod schema.
- `learn` works from ES modules.
- With a `db`, a question and its answer are saved after the turn, one after the
  other. A failed or cancelled turn leaves nothing behind.
- A reflection model from OpenAI uses `OPENAI_API_KEY` when the agent's own
  `apiKey` is for another provider.
- The model object or `Knowledge` object you pass to an Agent is the one it
  uses. An object it cannot use is an error that names the accepted kinds.
- An Agent with `knowledge` finds texts that share words with the question, also
  without an embedding model.
- `verbose: false` prints nothing. A guardrail retry tells the model what was
  wrong. A retry after a rate limit does not run a finished tool again.
- The approval backend you set is the one that is asked. `approval: true` in a
  program without a terminal refuses quickly instead of waiting.
- An `LLMGuardrail` object can be given to an Agent directly.
- Several programs can write to one SQLite file with Node's built-in driver.
  Saved messages used to be lost.

### Teams, workflows and handoffs

- `AgentTeam` accepts the exported `Task` and plain task objects.
- Task options that were accepted but ignored now work: guardrails, `context`,
  `outputFile`, `humanInput` and `shouldRun`.
- Overlapping runs of one team each get their own answers. Your `Task` objects
  show the first of them.
- A task with `onError: 'continue'` or `skipOnFailure` fails alone when its model
  call fails, and the run goes on.
- Every step of a parallel loop sees its own item, and `loop()` runs as the docs
  show.
- Each handoff has its own conversation, and its callbacks, timeout, depth
  limit, cycle check and context policy take effect. A tool policy also covers the
  target's `web` and `toolsets` tools from the first handoff on.
- A loop's `onError` is called for each failed item, also inside a flow.
- In parallel branches and loops, a value that an included workflow sets back to
  its starting value is kept.

### Tools and MCP

- Tools written with zod 3 or zod 4 send their full parameters, including nested
  objects, choices and records.
- Tools keep their parameters when the `ai` package (4, 5, 6 or 7) is installed.
- `new MCP(url)` connects to streamable HTTP servers instead of hanging, and
  sends the `headers` you give it.
- Tools from `createMCP()` and the arXiv search tool tell the model their
  parameters.
- `createComputerUseAgent()` gives the model its tools under their own names, and
  the Pinecone store keeps the `content` of a document. Both used to be lost.
- arXiv search finds papers for several words, quoted titles and field prefixes
  such as `cat:cs.AI`. These used to match nothing.

### Models, images and audio

- Your `apiKey` and `baseURL` are used for every provider, and names such as
  `ollama/llama3.2` work with a local server.
- Claude models that refuse `temperature`, `top_p` and `top_k` no longer get them.
- Gemini gets back the id of each function call, and the results of parallel tool
  calls go to Gemini and Claude in one message. `stop` also works when streaming
  from them, and `topP` when streaming from Gemini.
- Google models accept `GOOGLE_API_KEY` or `GEMINI_API_KEY` with the AI SDK too.
- `allowModelRequests(false)` blocks every model call, including embeddings,
  images and audio. Mock model objects still answer.
- Image analysis, video frames, transcription and speech reach the model and
  return real results. Claude and Gemini get pictures in their own format, also
  without the `ai` package.
- `generateText` with tools, the agent loop, the route handler and the dev tools
  work with current versions of the `ai` package.
- `embed()`, `embedding()` and `embeddings()` from `praisonai` return vectors.
- `AudioAgent.transcribe(audio, { timestamps: true })` returns the time of each
  word (with OpenAI, from `whisper-1`), or fails if the provider sends none.
- A streaming route made with `createRouteHandler({ agent })` or
  `createPagesHandler({ agent })` stops the model request when the visitor leaves.
  Pages routes reach browsers piece by piece under `next start`.

### Package

- Every folder imports by name in ESM, CommonJS and TypeScript, for example
  `praisonai/observability` and `praisonai/llm`. Subpath types also resolve with
  TypeScript's older `node` module resolution.
- Next.js 16 apps build with Turbopack without extra settings.
- `axios` is no longer a dependency and importing the package is faster.
- `fast-xml-parser` is updated to version 5. It loads only on an arXiv search.

### Other fixes

- Jobs scheduled weeks ahead run when they are due, not at once.
- Programs that use telemetry exit when their work is done, and what is added
  to telemetry or a session while they end is still saved.
- Cache keys that differ only in special characters stay separate.
- Safer defaults and stricter input checks in several features.
- The README and the main JavaScript docs pages were corrected.

### Behaviour changes

Each entry says what is different and what to do if you relied on the old way.

**Agents**

- `start()` and `stream()` remember earlier turns, so requests grow, without a
  limit. With a `db` and a fixed `sessionId` they also continue after a restart. Do
  not share one Agent between visitors: create one per conversation. For unrelated
  prompts, use a new Agent or call `clearHistory()`.
- `llm`, `model`, `knowledge` or `approval` values that an Agent cannot use throw
  when it is created or first used. They used to be ignored.
- `knowledge: { vectorStore }` and `knowledge: { graphRag }` never had an effect
  and now say so once. Pass an object with a `search(query)` function instead.
- An answer without any text because it hit the token limit is an error, and so
  is a stream that breaks off. Catch `ModelAnswerError`, or raise `maxTokens`.
- `approval: true` refuses when there is no terminal, also when input is piped in
  (`echo y | node app.js`). Answer in code with
  `setApprovalBackend(new CallbackBackend((tool, args) => true))`. For piped
  answers, use `const m = new ApprovalManager()`, then
  `m.onApprovalRequest(createCLIApprovalPrompt({ input: process.stdin }))` and
  `new Agent({ approval: m })`, with both names from `praisonai/ai`.
- `setApprovalBackend()` throws when it is given something that is not a backend.
  It used to refuse every tool.
- `verbose: false` no longer prints streamed text. Use `stream()` to show it.
- A cancelled run throws an `AbortError` with `code: 'CANCELLED'` for every
  provider. The message used to come from the provider's package.
- `LLMGuardrail` without `criteria` throws an error that says so.
- A guardrail written as a rule blocks the answer when its judge fails or gives
  no clear verdict. To let such answers through, use
  `new LLMGuardrail({ ..., onError: 'warn' })`.

**Teams, workflows and handoffs**

- An answer that a task's guardrail or reviewer rejects is written again, 3 tries
  in all. `maxRetries` on the task sets another number. On the team's `execution`
  it can only raise it. Then the task is `failed`: `start()` returns `''` for it,
  `task.result` is `null`, and nothing is thrown, so check the task's `status`.
  The run stops there, unless the task has `skipOnFailure` or another `onError`,
  or the team is hierarchical. A task with `maxRetries: 0` throws at the first
  rejection, unless it has `skipOnFailure` or `onError: 'continue'`.
- A guardrail written as text is judged by a model, one extra call for each try. A
  guardrail that returns `[true, 'text']` replaces the answer with that text.
- `humanInput: true` waits for a person. Set an approval backend for programs
  without a terminal, or the answer is refused at once and the task fails.
- A task with `context` or `dependsOn` gets only those results.
- `outputFile` must be inside the working folder. To write elsewhere, set
  `PRAISONAI_PROJECT_ROOT`.
- Parallel branches and loops work on their own copy of the context, and an Agent
  they share has one conversation per branch or item. A counter that several
  branches add to in the context ends at one branch's value. Return what later
  steps need and add it up afterwards.
- A `Task` that has run keeps its result, and a new team skips it. Create new
  Tasks for each request, or start the same team again.
- A handoff's target sees a recent part of the caller's conversation and not its
  own earlier turns. By default it has 300 seconds, a depth limit of 10 and no
  cycles. Set `contextPolicy`, `timeoutSeconds`, `maxDepth` or `detectCycles` on
  the handoff to change that.
- To limit a target's tools, set `toolPolicy` on the handoff. When the model hands
  over and nothing is set, the target keeps its own tools, as before.

**Servers, tools and files**

- AgentOS: a request without `session_id` stands alone. Send the same `session_id`
  to continue a conversation. The 1,000 used most recently stay in
  memory (`config.maxSessions`); give the agent a `db` to keep the rest. They are
  saved under `<agent name>:<session_id>`, so agents that share a `db` keep
  separate conversations. Give each agent its own name and keep it. Chats saved
  before were one conversation for all visitors, under the agent's own
  `sessionId`, and are not continued. They stay in the database. If one belongs
  to a single visitor, you can continue it: with the server stopped, change its
  session id there to `<agent name>:<session_id>`, with a `session_id` nobody has
  used and with `:` and `%` in the name as `%3A` and `%25`.
- If a saved chat cannot be read, the next turn tries again. Before, the agent
  went on without it until a restart.
- `createRouteHandler({ agent })`, which did not work before, treats every request
  as its own conversation and answers in JSON. Send `messages` to continue a conversation, and set
  `streaming: true` for a stream.
- A tool whose parameters are not an object, or have a required field that JSON
  cannot carry, throws when it is defined. Wrap the value in `z.object({ ... })`.
- Sandbox: `$` and line breaks in a command are refused, and programs get only a
  small part of your environment. Pass what they need in `env`.
- `new Knowledge().add(url)` works for public addresses. An Agent's `knowledge`
  list does not load URLs, and says so. For a server on your
  own network, set `ALLOW_LOCAL_CRAWL=true`. This load does not use a proxy.
- MCP server: request bodies over 10 MB are refused. Raise `maxBodyBytes` if yours
  are larger.
- Slack: requests more than 5 minutes old are refused. Keep the server's clock
  right.
- File cache: entries whose keys have special characters or are very long are
  missed once after the upgrade. `keys()` returns the keys as you wrote them.

**Models, media and package**

- A missing image file, or a video without `ffmpeg` installed, is an error. It
  used to give an invented answer.
- `AudioAgent` no longer assumes English. Set `language` if the detection is
  wrong.
- The dev tools use port 4983, not 3001.
- `embed()`, `embedding()` and `embeddings()` return a promise, so `await` them.
  They used to throw.
- `aembed()` and `aembeddings()` now also use `dimensions`, `provider`,
  `backend`, `apiKey`, `baseUrl`, `maxRetries`, `headers` and `abortSignal`. Only
  `model` was used before.
- `dimensions` now reaches Google embedding models, which used to return their full
  size. Check the size of an existing vector table.
- `usage` from `generateText` in `praisonai/ai` is the total of all steps, not the
  last one, and has no `raw` field.
- An `apiKey` for an embedding provider that is not supported throws. If the
  service is OpenAI-compatible, pass its `baseUrl` too. With `backend: 'ai-sdk'`,
  also leave the prefix off the model name.
- `praisonai-ts embed --provider` uses that provider. `gemini` used OpenAI before:
  leave the option out to keep that.
- Embedding models of Google and Cohere need the AI SDK: `npm install ai`
  with `@ai-sdk/google` or `@ai-sdk/cohere`. Without it they were sent to OpenAI, which does not have them.
  With `OPENAI_BASE_URL` set they still go to that server.
- Google's default embedding model is `gemini-embedding-2`, because Google shut
  down `text-embedding-004`. Its vectors have 3072 numbers, not 768, so embed
  stored texts again.
- The arXiv tools and LangSmith delivery use Node's built-in `fetch`, which does
  not read `HTTPS_PROXY` by default. Behind a proxy, set `NODE_USE_ENV_PROXY=1`
  (Node 22.21 or later, or Node 24).
- If your own code imports `axios` without listing it, add it to your
  dependencies.
