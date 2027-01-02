# Changelog

For the crates `praisonai`, `praisonai-derive` and `praisonai-cli`.

## Unreleased

- **Breaking:** Upgraded `reqwest` from `0.12` to `0.13` (`Error::Http` and `JobsError::Transport` now wrap `reqwest 0.13`'s `Error`), aligning with `rmcp 3.x` and the modern Rust AI ecosystem and switching TLS verification to `rustls-platform-verifier` (OS trust store; minimal Linux containers need `ca-certificates` even for plain `http://` client construction). Deduplicated `base64` to `0.23`.
- **Breaking:** `Error::Yaml` now wraps `String` (with `Error::yaml(...)`) instead of `serde_yaml::Error`, and the YAML backend moved from deprecated `serde_yaml` (`unsafe-libyaml`) to pure-Rust `serde-saphyr` 3.x (YAML 1.2 with alias-bomb DoS budgets and snippet-free error formatting; raises MSRV to Rust 1.89).
- **Breaking:** `PRAISON_COLORS` and the preset statics in `praisonai::presets` now use `std::sync::LazyLock` instead of `once_cell::sync::Lazy` (and `PARITY_AUTONOMY_PRESETS` uses `std::sync::LazyLock` instead of `lazy_static`), removing both `once_cell` and `lazy_static` from direct dependencies. Regular deref access is unchanged.

## 0.6.0

- Formatting options such as the width in `{:>12}` work for the enums that print the name they have in JSON, such as `Role` and `HookEvent`. Before, they were ignored.
- `praisonai-rust --image photo.jpg "What is this?"` sends images with a prompt.
- `praisonai-rust` has the options `--reasoning-effort`, `--max-tokens` and `--http2`.
- `praisonai-rust` follows `model`, `base_url` and `api_key` under `[defaults]` in the PraisonAI config files, as the Python command does. `--model` comes first. A broken config file ends the command with exit code 1.
- `Agent::execute_with_images` and `Agent::execute_stream_with_images` show images to an agent.
- **Breaking:** `Message` has the field `images`. Make messages with `Message::user(..)` and its siblings, or add `images: Vec::new()`. New: `ImageInput` and `Message::with_images` send images to Chat Completions, the Responses API, Claude and Gemini.
- With `context_config`, a run that is asked to answer again keeps its question. Before, a long rejected answer could push it out of the conversation.
- The MCP client speaks the revision 2026-07-28 over HTTP too, with the headers that this revision asks for. A tool whose `x-mcp-header` annotations break the rules is left out of the tool list, with a warning.
- The MCP client speaks the revision 2026-07-28 with servers that it starts itself. It asks with `server/discover` first, and goes on with `initialize` where the server is older. A server that never answers the question is connected one second later than before, and one that ends before it answers, for whatever reason, is started a second time.
- `MCPServer` also answers clients of the MCP revision 2026-07-28, which has no `initialize`.
- The specialized agents made with `Default` are not verbose, like those made with `new().build()`. `AGUIEvent::with("runId", ...)` removes a run ID that was written into `data` by hand.
- The packages contain the license text. The features `tui`, `ratatui` and `crossterm`, which did nothing, no longer bring in dependencies.
- **Breaking:** the JSON of `ProviderStatus` is the name that it prints, such as `rate_limited`. The old names, such as `RateLimited`, can still be read.
- **Breaking:** an `LlmConfig` with an unknown key, such as `max_token`, is refused when it is read. Before, the key was ignored without a word.
- The newer Claude models with a window of 1,000,000 tokens (`claude-opus-4-6` and later, `claude-sonnet-4-6` and later, `claude-haiku-5`, `claude-fable-5`, `claude-mythos-5`) are known to `get_model_limit`. Before, `context_config` cut their conversations at 200,000 tokens.
- Claude models get no temperature that nobody chose, behind a gateway too. Newer ones refuse the parameter, so `VisionAgent`, `JudgeConfig` and the agents that rewrite a prompt or a query could not use them there, and agents needed a second request.
- With `rotate_on_success`, each request of a `FailoverProvider` takes the next profile when it starts. Before, requests that overlapped all went to the same profile, and the count then skipped others.

## 0.5.1

Fixed:

- GPT-5.1 and later get the temperature that you set together with the reasoning effort `"none"`: OpenAI takes both. Before, only `gpt-6-luna` got it.
- A temperature that has no effect is logged as a warning when the provider is made. OpenAI's reasoning models (`o3`, `gpt-5.4`, ...) take none while they reason, and neither does `gpt-6-luna` with an effort other than `"none"`. Before, it was left out without a word.
- An `LlmConfig` that was saved and loaded again remembers that its temperature was set. Before, a chosen 0.7 became the default.
- `rotate_on_success` works in `FailoverProvider::with_config`, and a priority that is changed with `get_profile_mut` counts.
- An empty hook matcher matches every tool, as in the Python SDK. Before, it matched none.
- The target of a handoff sees the source agent as the input filters leave it. A filter that clears `source_agent` hides the name.
- `TaskOutput::tokens_used` is filled in.
- `AGUIEvent::with("runId", ...)` sets the run ID instead of writing it twice.
- `praisonai-rust some words -v chat` stops with exit code 2. Before, the text in front of the subcommand was dropped.
- A hierarchical team whose manager has the name of one of its agents fails with `Error::Config`, which says so. It was a handoff cycle error.

New warnings in the log, for settings that have no effect: `memory` and `memory_config` beside `with_memory`; a second call of `input_guardrails` or `output_guardrails`, which replaces the first; a policy rule that matches nothing, as it has no pattern and no keywords; HTTP headers for a stdio MCP server, and environment variables for an HTTP one; a tool added to an MCP server that is already running.

Documentation:

- Options that this crate only stores say so, among them most of `config`, the `presets`, and parts of `parity`.
- The documentation says that failover does not enforce `rate_limit_rpm` and `rate_limit_tpm`, and that `#[tool(name = "find")]` makes a `FindTool`.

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
Agent::new().llm_provider(Arc::new(OpenAiProvider::new(config))).build()?   // Chat Completions; `config` names the model
```
The command line has no switch for this. Other servers (Ollama, gateways, Azure) still get Chat Completions.

**2. You match on errors.** `Error` is `#[non_exhaustive]`, so a `match` needs a `_` arm. Failed model calls are `Error::LlmFailure`, or `Error::RunInterrupted` if a tool had already run; `llm_failure()` finds the reason in both. The iteration limit has its own variant. Connection, URL and embedding failures are `LlmFailure` too, no longer `Error::Http` and `Error::Embedding`. Failed agents of a workflow are `Error::AgentFailures`, handoff cycles `Error::Handoff`, a team without agents `Error::Config`; these were `Error::Workflow`, or in a flow the agent's own error. Old arms still compile, but no longer match.
```rust
// 0.4.0
Err(Error::Llm(text)) if text.contains("rate limit") => ..
Err(Error::Agent(text)) if text.contains("Max iterations") => ..
// 0.5.0
Err(Error::MaxIterations(run)) => ..
Err(e) if e.llm_failure().is_some_and(|f| f.kind == LlmErrorKind::RateLimited) => ..
```

**3. You build these structs field by field:** `LlmConfig`, `LlmResponse`, `Message`, `ToolCall`, `SessionMessage`, `SessionData`. They have new public fields. Use their constructors, and `..Default::default()` for `LlmResponse`.
```rust
LlmConfig { model, api_key, base_url: None, /* every field */ }   // 0.4.0
LlmConfig { api_key, ..LlmConfig::new(model) }                    // 0.5.0
```

**4. You match on `A2ATaskState` or `AGUIRole`.** Both have new variants; add arms. `A2ATaskState` is also written differently as JSON: `submitted`, `working` and `canceled` instead of `pending`, `running` and `cancelled`. The old names can still be read.

**5. You use `Process::Hierarchical`.** It needs a manager, and agents with different names. 0.4.0 ran the agents one after another without saying so.
```rust
AgentTeam::new().agent(a).agent(b).process(Process::Hierarchical).build()                 // 0.4.0
AgentTeam::new().agent(a).agent(b).manager(lead).process(Process::Hierarchical).build()   // 0.5.0
```

**6. You use teams or flows.** If one agent of a parallel team or a parallel flow step fails, the run returns an error. 0.4.0 left that agent out of the answer. `execute` gives the partial results:
```rust
let run = team.execute("task").await;
for step in &run.context.results { println!("{}: {}", step.agent, step.output); }
```
Later agents of a sequential team get the original task and the output of the agent before. 0.4.0 gave them only that output.

**7. A `#[tool]` function of yours returns a `Result`.** `Err` is now a failed call, and `Ok(x)` gives plain `x`. In 0.4.0 the model got `{"Err": ..}` or `{"Ok": ..}`, both as a success. Only code that calls the tool's `execute` itself needs a change.

**8. Your tools read a `tokio::task_local!`.** Each tool runs in a task of its own, so a value set around `chat(..)` is not visible in it, and `spawn_local` panics there. Keep the value in a struct that implements `Tool`, or in the closure of a `FunctionTool`; a `#[tool]` function cannot hold one.

**9. Your tools return long text.** The model sees at most 16,000 characters of one result; the middle is left out. Set `.tool_output_limit(..)` for more.

**10. Your tools or agents must run one by one, or more than 5 at once.** Tool calls of one reply run at the same time, up to 5: `.max_parallel_tools(1)` runs them one by one. Parallel teams and steps run at most 5 agents at once; 0.4.0 had no limit: `.max_parallel(20)`.

**11. `build()` or the start of a run fails.** It refuses settings that cannot work: two tools with one name, tool names other than 1 to 64 ASCII letters, digits, `_` or `-`, a temperature outside 0 to 2, `max_iterations(0)`, a tool whose `parameters_schema()` is not an object (use `json!({"type": "object"})`), and `with_long_term()` or a memory `provider(..)` other than `"memory"`, which have no built-in backend (give a memory of your own to `.with_memory(..)`). A flow without steps, a `Loop` without items, a `Repeat` of 0 times and a parallel step without agents are errors when they run.

**12. You call the media, vision, OCR or code agents.** The blocking methods return `Error::Unsupported`. Use the async ones, which call the API; video, deep research and running code have none. The prompt and query agents have `expand` and `rewrite`: `expand_sync` and `rewrite_sync` no longer pretend to: they return your text, and their optional results are `None`. The judge has `judge_async`, and `RAG` has `aquery`. The functions `embed()` and `aembed()` call the API, which costs money; they returned zeros. In async code use `aembed()`. Evaluators fail when there is nothing to check.
```rust
audio.speech("Hello", "hello.mp3")?;               // 0.4.0: wrote no file
audio.speech_async("Hello", "hello.mp3").await?;   // 0.5.0
```

**13. Your tests use `MockLlmProvider`.** Answers come in the order in which you added them. 0.4.0 gave the last one first.

**14. You run very long or very many model calls.** 0.4.0 waited without end. Now one attempt may take 10 minutes, and failed calls that can recover are repeated up to twice. A stream may be silent for 5 minutes. Change that with `LlmConfig::timeout`, `max_retries` and `stream_idle_timeout`. Each call in flight has a connection of its own. For about 1,000 at once, raise `ulimit -n` or set `LlmConfig::http2(true)`. A server that speaks only HTTP/2 needs that setting too.

**15. Your base URL redirects to another address.** Such redirects are not followed. Use the final address, for example `https` instead of `http`.

**16. You store conversations or sessions.** Session files of 0.4.0 can still be read. Ids such as `a.b` and `a_b` shared one file there; its messages now belong only to the id that is written in it. History includes tool calls and their results, and a failed prompt leaves nothing in it. Keep the field `extra_content` of tool calls: it holds encrypted reasoning and makes stored conversations larger. Sessions whose id has characters other than letters, digits, `-` and `_` get a new file name on the first save, which 0.4.0 does not find. A damaged session is an error instead of being overwritten. Do not use 0.4.0 and 0.5.0 on one session folder at the same time: 0.4.0 overwrites what the other saved.

**17. You use the command line.**
- `run file.yaml` follows all `steps`, each with its own agent and action. 0.4.0 used only the action of the first step and ran all agents in the listed order. An agent that no step names does not run.
- Remove `tools` from workflow files: 0.4.0 ignored it, now it is an error. So are unknown keys, a step without `action`, unknown agents, and `process` values other than `sequential` and `parallel`, `hierarchical` included.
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
- A handoff to oneself is refused, `max_context_tokens` is enforced, and handoff tools get other names for agents whose name has punctuation, is not ASCII or is very long.
- `.verbose(true)` of a team prints progress to stdout; it did nothing before.
- A base URL with a query gets the path before the `?`. If you wrote the whole path into it, remove `/chat/completions` and keep the query.
- The default `score_threshold` of `RAGConfig` is 0.0 instead of 0.7. `PluginsConfig::auto_discover` is on by default.
- `parity_request_approval` answers no without a callback, whatever the risk.
- Conditions compare text that is a number as a number: `"90" > 80` is true now. `and`, `or`, `&&`, `||` and a leading `(` still do not work; `evaluate` returns false and logs why, and `try_evaluate` returns the error.
- A tool call with unusable arguments, such as `null` or cut-off JSON, does not run the tool. 0.4.0 ran it.
- An error of a plugin in a before or after hook ends `PluginManager::execute_hook` with that error. 0.4.0 ignored it.

### New

- **Runs:** `execute` returns usage, finish reason and tool calls. `execute_stream` reports a run while it happens. If a model or server refuses to stream, the whole reply comes at once.
- **Claude and Gemini:** `.model("anthropic/claude-opus-5-6")` with `ANTHROPIC_API_KEY`, `.model("gemini/gemini-3.8-flash")` with `GOOGLE_API_KEY` or `GEMINI_API_KEY`. If a base URL is set, also by `OPENAI_BASE_URL`, every model goes to that server.
- **JSON answers:** `execute_structured::<T>`, `.output_schema(..)`, and `--output-schema file.json` on the command line.
- **Your own parts:** any `LlmProvider` or `MemoryAdapter`. `FailoverProvider` switches between models or keys.
- **Controls:** hooks, policies, guardrails and approval of tool calls are connected to agents. Without an approver the answer is no.
- **MCP:** a client (stdio and Streamable HTTP) and a stdio server.
- **Several agents:** handoffs, agents as tools, managers, `Task::execute`.
- **Speech:** new, as 0.4.0 only pretended to speak. At OpenAI, `AudioAgent` uses `gpt-audio-1.5` unless you name a model. It is a chat model that reads the text aloud. It can change words; a warning is logged if much differs. Speech costs about $0.08 per minute. OpenAI switches off `tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` on 6 January 2027. Other servers get `tts-1` as default.

### Fixed

- A reply with a missing usage count no longer causes a panic, and a tool that panics is reported to the model.
- Servers other than OpenAI, such as Ollama, work without an API key.
- `#[tool]` accepts functions that are not `async`, treats `Option<T>` parameters as optional, and no longer needs `async-trait` in your `Cargo.toml`.
- `chat` on the command line ends at the end of its input.

### Known limits

- The new providers were tested with mock servers, not with the real APIs. Older Rust versions were not tested.
- Video, deep research, realtime voice and running code return `Error::Unsupported`. OpenAI's built-in tools, such as web search, are not offered.
- Claude takes no temperature: one that you set is an error unless it is 1. Some schema keywords, such as `minimum`, are only asked for in words there; the answer is still checked.
- A Gemini answer longer than the limit per request (about 64,000 tokens, or 32,000 if it is not streamed) ends with an error. A wrong JSON answer costs up to three more model calls.
- The media agents work only with OpenAI-compatible servers, and OCR with Mistral's API.
- Agents used as tools, and handoff targets, follow their own policy and approvals, not the caller's.
- Do not change one session from a Rust and a Python process at the same moment: they can undo each other.
- MCP servers that speak only the 2026-07-28 protocol are refused.
