# Changelog

What changed in each release of the `praisonai` npm package.

## Unreleased

- OpenAI turns off `tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` on January 6, 2027.
  `AudioAgent`, `generateSpeech`, `OpenAIVoiceProvider` and `praisonai-ts voice
  speak` now speak with `gpt-audio-1.5` by default. It costs about $0.08 per
  minute of speech in place of $0.015, and needs a paid OpenAI usage tier. A
  chat model does the reading, so the speed is approximate and small wording
  differences are possible: a warning tells you when much of the text differs.
  With an `OPENAI_BASE_URL` that is not OpenAI's, `AudioAgent` and `voice speak`
  keep `tts-1`.
- Sending one of the old models to OpenAI logs a warning.
- `praisonai-ts voice speak` uses the `--model` you give it.

## 1.11.0 (2026-12-24, not released yet)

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
