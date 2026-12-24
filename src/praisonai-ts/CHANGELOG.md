# Changelog

What changed in each release of the `praisonai` npm package.

## 1.10.1 (not released yet)

This release makes the README and the main docs pages work as written, and
stops options from failing silently.

### Agents

- `maxTokens`, `reasoningEffort`, `seed` and parallel tool calls work. They used
  to break every OpenAI request.
- Tools work on GPT-5.5, GPT-5.6 and GPT-6 Sol. A model that needs OpenAI's
  Responses API gives an error that says so.
- `start()` and `stream()` remember the conversation, as `chat()` does.
- An answer that was cut short, cancelled or failed is reported as such, never
  as a complete or empty answer.
- The model object or `Knowledge` object you pass to an Agent is the one it
  uses. An object it cannot use is an error that names the accepted kinds.
- `verbose: false` prints nothing. A guardrail retry tells the model what was
  wrong. A retry after a rate limit does not run a finished tool again.
- The approval backend you set is the one that is asked. `approval: true` in a
  program without a terminal refuses quickly instead of waiting.

### Teams, workflows and handoffs

- `AgentTeam` accepts the exported `Task` and plain task objects.
- Task guardrails, `context` and `outputFile` do their job.
- Every step of a parallel loop sees its own item, and `loop()` runs as the docs
  show.
- Each handoff has its own conversation, and its callbacks, timeout, depth
  limit, cycle check and context policy take effect.

### Tools and MCP

- Tools written with zod 3 or zod 4 send their full parameters, including nested
  objects, choices and records.
- Tools keep their parameters when the `ai` package (4, 5, 6 or 7) is installed.
- `new MCP(url)` connects to streamable HTTP servers instead of hanging.
- arXiv search finds papers for several words, quoted titles and field prefixes
  such as `cat:cs.AI`. These used to match nothing.

### Models, images and audio

- Your `apiKey` and `baseURL` are used for every provider, and names such as
  `ollama/llama3.2` work with a local server.
- `allowModelRequests(false)` blocks every model call, including embeddings.
- Image analysis, video frames, transcription and speech reach the model and
  return real results.
- `generateText` with tools, the agent loop, the route handler and the dev tools
  work with current versions of the `ai` package.
- `embed()`, `embedding()` and `embeddings()` from `praisonai` return vectors.

### Package

- Every folder imports by name in ESM, CommonJS and TypeScript, for example
  `praisonai/observability` and `praisonai/llm`. Subpath types also resolve with
  TypeScript's older `node` module resolution.
- `axios` is no longer a dependency and importing the package is faster.
- `fast-xml-parser` is updated to version 5. It loads only on an arXiv search.

### Other fixes

- Jobs scheduled weeks ahead run when they are due, not at once.
- Programs that use telemetry exit when their work is done.
- Cache keys that differ only in special characters stay separate.
- Safer defaults and stricter input checks in several features.
- The README and the main JavaScript docs pages were corrected.

### Behaviour changes

<!-- To be completed from the merged changes before release. -->

- `embed()`, `embedding()` and `embeddings()` return a promise, so `await` them.
  They used to throw.
- `aembed()` and `aembeddings()` now also use `dimensions`, `provider`,
  `backend`, `maxRetries`, `headers` and `abortSignal`. Only `model` was used
  before.
- The arXiv tools and LangSmith delivery use Node's built-in `fetch`, which does
  not read `HTTPS_PROXY` by default. Behind a proxy, set `NODE_USE_ENV_PROXY=1`
  (Node 22.21 or later, or Node 24).
- If your own code imports `axios` without listing it, add it to your
  dependencies.
