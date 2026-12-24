# Changelog

For the crates `praisonai`, `praisonai-derive` and `praisonai-cli`.

## 0.5.0

The previous release on crates.io is 0.4.0.

Agents now stream, retry, time out and report typed errors. They can call Claude and Gemini directly, and OpenAI's own models through the Responses API. Answers can be checked against a JSON schema. MCP, handoffs, hierarchical teams, RAG, speech, transcription, images and the LLM judge do real work; in 0.4.0 they were placeholders or could not run. Functions that still have no implementation return `Error::Unsupported`; many of them invented a result before. No public function was removed.

### Do this when you upgrade

**1. You use OpenAI's own models (`gpt-6-luna`, `gpt-5*`, `gpt-4o`, `o3`, ...).** Agents call `/v1/responses` instead of `/v1/chat/completions`. `gpt-6-luna` now reasons when it has tools, so it is slower and uses more tokens.
- A restricted API key needs write permission for Responses (`api.responses.write`).
- Reasoning counts towards `max_tokens`. If a small limit is used up, the run ends with finish reason `length` and an empty text. Raise the limit or lower the effort.
- Requests are sent with `store: false`. By default OpenAI still keeps logs to detect abuse, for up to 30 days.
- To go back:
```rust
Agent::new().model("gpt-6-luna").reasoning_effort("none")                   // no reasoning
Agent::new().llm_provider(Arc::new(OpenAiProvider::new(config))).build()?   // Chat Completions
```
The command line has no switch for this. Other servers (Ollama, gateways, Azure) still get Chat Completions.

**2. You match on errors.** `Error` is `#[non_exhaustive]`, so a `match` needs a `_` arm. Failed model calls are `Error::LlmFailure`, and the iteration limit has its own variant. Connection, URL and embedding failures are `LlmFailure` too, no longer `Error::Http` and `Error::Embedding`. Failed agents of a workflow are `Error::AgentFailures`, handoff cycles `Error::Handoff`, a team without agents `Error::Config`; all were `Error::Workflow`. Old arms still compile, but no longer match.
```rust
// 0.4.0
Err(Error::Llm(text)) if text.contains("rate limit") => ..
Err(Error::Agent(text)) if text.contains("Max iterations") => ..
// 0.5.0
Err(Error::MaxIterations(run)) => ..
Err(e) if e.llm_failure().is_some_and(|f| f.kind == LlmErrorKind::RateLimited) => ..
```

**3. You build these structs field by field:** `LlmConfig`, `LlmResponse`, `Message`, `ToolCall`, `SessionMessage`, `SessionData`. They have new public fields. Use their constructors.
```rust
LlmConfig { model, api_key, base_url: None, /* every field */ }   // 0.4.0
LlmConfig { api_key, ..LlmConfig::new(model) }                    // 0.5.0
```

**4. You match on `A2ATaskState` or `AGUIRole`.** Both have new variants; add arms. `A2ATaskState` is also written differently as JSON: `submitted`, `working` and `canceled` instead of `pending`, `running` and `cancelled`. The old names can still be read.

**5. You use `Process::Hierarchical`.** It needs a manager. 0.4.0 ran the agents one after another without saying so.
```rust
AgentTeam::new().agent(a).agent(b).process(Process::Hierarchical).build()                 // 0.4.0
AgentTeam::new().agent(a).agent(b).manager(lead).process(Process::Hierarchical).build()   // 0.5.0
```

**6. You use teams or flows.** If one agent of a parallel team or a parallel flow step fails, the run returns an error. 0.4.0 left that agent out of the answer. `execute` gives the partial results:
```rust
let run = team.execute("task").await;
for step in &run.context.results { println!("{}: {}", step.agent, step.output); }
```
Later agents of a sequential team get the original task and the output of the agent before.

**7. A `#[tool]` function of yours returns a `Result`.** `Err` is now a failed call. In 0.4.0 the model got `{"Err": ..}` as a success. No code change is needed.

**8. Your tools read a `tokio::task_local!`.** Each tool runs in a task of its own, so a value set around `chat(..)` is not visible in it, and `spawn_local` panics there. Keep the value in the tool's struct.

**9. Your tools return long text.** The model sees at most 16,000 characters of one result; the middle is left out. Set `.tool_output_limit(..)` for more.

**10. You depend on order or on many at once.** Tool calls of one reply run at the same time, up to 5: `.max_parallel_tools(1)` runs them one by one. Parallel teams and steps run at most 5 agents at once; 0.4.0 had no limit: `.max_parallel(20)`.

**11. `build()` or the start of a run fails.** It refuses settings that cannot work: two tools with one name, tool names other than 1 to 64 ASCII letters, digits, `_` or `-`, a temperature outside 0 to 2, `max_iterations(0)`, a tool whose `parameters_schema()` is not an object (use `json!({"type": "object"})`), and `with_long_term()`, which has no built-in backend (give a memory of your own to `.with_memory(..)`). A flow without steps, a `Loop` without items, a `Repeat` of 0 times and a parallel step without agents are errors when they run.

**12. You call the media, vision, OCR or code agents.** The blocking methods return `Error::Unsupported`. Use the async ones, which call the API. The prompt and query agents have `expand` and `rewrite`: `expand_sync` and `rewrite_sync` no longer change the text, and their optional results are `None`. The judge has `judge_async`, and `RAG` has `aquery`. `embed()` and `aembed()` call the API, which costs money; they returned zeros. Evaluators fail when there is nothing to check.
```rust
audio.speech("Hello", "hello.mp3")?;               // 0.4.0: wrote no file
audio.speech_async("Hello", "hello.mp3").await?;   // 0.5.0
```

**13. Your tests use `MockLlmProvider`.** Answers come in the order in which you added them. 0.4.0 gave the last one first.

**14. You run very long or very many model calls.** 0.4.0 waited without end. Now one attempt may take 10 minutes, and failed calls that can recover are repeated up to twice. Change that with `LlmConfig::timeout` and `max_retries`. Each call in flight has a connection of its own. For about 1,000 at once, raise `ulimit -n` or set `LlmConfig::http2(true)`. A server that speaks only HTTP/2 needs that setting too.

**15. Your base URL redirects to another address.** Such redirects are not followed. Use the final address, for example `https` instead of `http`.

**16. You store conversations or sessions.** Files of 0.4.0 are read completely. History includes tool calls and their results, and a failed prompt leaves nothing in it. Keep the field `extra_content` of tool calls: it holds encrypted reasoning and makes stored conversations larger. Sessions whose id has characters other than letters, digits, `-` and `_` get a new file name on the first save, which 0.4.0 does not find. A damaged session is an error instead of being overwritten. Do not use 0.4.0 and 0.5.0 on one session folder at the same time: 0.4.0 overwrites what the other saved.

**17. You use the command line.**
- `run file.yaml` follows all `steps`, each with its own agent and action. 0.4.0 gave every agent the action of the first step. An agent that no step names does not run.
- Remove `tools` from workflow files: 0.4.0 ignored it, now it is an error. So are unknown keys, a step without `action`, unknown agents, and `process` values other than `sequential` and `parallel`.
- Logs and prompts go to stderr, answers to stdout. Exit codes are 0, 1 (a failure, an empty prompt, or no answer), 2 (wrong usage) and 130 (Ctrl-C).
- `--model` before a subcommand now counts; it was ignored.
- Quote prompts that contain a flag: `praisonai-rust "explain the --foo flag"`.

**18. You use hooks, policies, guardrails or planning without an agent.** `PolicyEngine::default()` is enabled, reports the most severe rule and blocks everything if a pattern is invalid. `HookRegistry::execute` can return `Ask`, and matchers such as `a|b` are regular expressions. `PatternGuardrail` uses regular expressions, and `LengthGuardrail` counts characters, not bytes. `is_restricted_tool` is true for unknown tools. `PlanStorage::persist` and `restore` need a path.

**19. Smaller changes.**
- An empty reply or a refusal of the model is an error. It was an empty text. After a tool call an empty text is still accepted.
- `ConversationHistory` drops whole turns, so a history does not begin with an answer. `ContextAgent::get_context` counts tokens, not entries.
- Defaults that changed: `AutonomyConfig::require_approval` is true, `GuardrailConfig::max_retries` is 3, `TelemetryCollector` is enabled, and some values of `KnowledgeConfig`, `ConversationHistory` and `MultiAgentOutputConfig`.
- `#[tool]`: a missing argument is an error unless its type is written `Option<..>`. Use `String` instead of `Cow<str>`.
- The JSON names of `AGUIEventType` follow the AG-UI protocol (`RUN_STARTED`); the old ones cannot be read.
- A handoff to oneself is refused, `max_context_tokens` is enforced, and handoff tools get other names for agents whose name has punctuation or is not ASCII.
- `.verbose(true)` of a team prints progress to stdout; it did nothing before.
- A base URL with a query gets the path before the `?`. If you wrote the whole path into it, use the plain base URL.
- The default `score_threshold` of `RAGConfig` is 0.0 instead of 0.7. The default `auto_discover` of the plugin settings in `parity` is on.
- The approval function in `parity` answers no without a callback, whatever the risk.
- Conditions know no unquoted `and`, `or`, `&&`, `||` or leading `(`: `evaluate` returns false and logs why, and `try_evaluate` returns the error.
- A tool call with unusable arguments, such as `null` or cut-off JSON, does not run the tool. 0.4.0 ran it.
- `PluginManager::disable` waits for a running call of that plugin. `AutoRagAgent::aindex` needs a Tokio runtime.

### New

- **Runs:** `execute` returns usage, finish reason and tool calls. `execute_stream` reports a run while it happens.
- **Claude and Gemini:** `.model("anthropic/claude-opus-5-6")` with `ANTHROPIC_API_KEY`, `.model("gemini/gemini-3.5-flash")` with `GOOGLE_API_KEY` or `GEMINI_API_KEY`. If a base URL is set, also by `OPENAI_BASE_URL`, every model goes to that server.
- **JSON answers:** `execute_structured::<T>`, `.output_schema(..)`, and `--output-schema file.json` on the command line.
- **Your own parts:** any `LlmProvider` or `Memory`. `FailoverProvider` switches between models or keys.
- **Controls:** hooks, policies, guardrails and approval of tool calls are connected to agents. Without an approver the answer is no.
- **MCP:** a client (stdio and Streamable HTTP) and a stdio server.
- **Several agents:** handoffs, agents as tools, managers, `Task::execute`.
- **Speech:** new, as 0.4.0 only pretended to speak. At OpenAI, `AudioAgent` uses `gpt-audio-1.5` unless you name a model. It is a chat model that reads the text aloud. It can change words, and it logs a warning if much differs. Speech costs about $0.08 per minute. OpenAI switches off `tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` on 6 January 2027. Other servers get `tts-1` as default.

### Fixed

- An organization that OpenAI has not verified for streaming, or a gateway that cannot stream, gets the whole reply instead of an error.
- A reply with a missing usage count no longer causes a panic, and a tool that panics is reported to the model.
- Servers other than OpenAI, such as Ollama, work without an API key.
- `#[tool]` accepts functions that are not `async`, treats `Option<T>` parameters as optional, and no longer needs `async-trait` in your `Cargo.toml`.
- `chat` on the command line ends at the end of its input.

### Known limits

- The new providers were tested with mock servers, not with the real APIs. Older Rust versions were not tested.
- Video, deep research, realtime voice and running code return `Error::Unsupported`. OpenAI's built-in tools, such as web search, are not offered.
- Claude takes no temperature: one that you set is an error unless it is 1. Some schema keywords, such as `minimum`, are only asked for in words there; the answer is still checked.
- A Gemini answer beyond the limit per request ends with an error. A wrong JSON answer costs up to three more model calls.
- The media agents work only with OpenAI-compatible servers, and OCR with Mistral's API.
- Agents used as tools, and handoff targets, follow their own policy and approvals, not the caller's.
- Do not change one session from a Rust and a Python process at the same moment: they can undo each other.
- MCP servers that speak only the 2026-07-28 protocol are refused.
