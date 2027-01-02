# AGENTS.md - PraisonAI Rust SDK Comprehensive Guide

> **For AI Agents and Developers**: Complete context for working with the PraisonAI Rust SDK, including architecture, crate structure, and development guidelines.

---

## 1. What is PraisonAI Rust?

PraisonAI Rust SDK is a **high-performance, agentic AI framework** for Rust. It mirrors the Python SDK's design philosophy while leveraging Rust's performance and safety guarantees.

### Core Philosophy

```text
Simpler than competitors • Type-safe • Zero-cost abstractions • Blazing fast
```

| Principle | Description |
|-----------|-------------|
| **Agent-Centric** | Every design decision centers on Agents, workflows, and tools |
| **Trait-Driven** | Core SDK uses Rust traits for all extension points |
| **Minimal API** | Builder patterns, sensible defaults, explicit overrides |
| **Zero-Cost** | No runtime overhead for abstractions |
| **Async-First** | All I/O operations are async with tokio |
| **Multi-Agent Safe** | Thread-safe, concurrent agent execution |
| **TDD Mandatory** | Tests first; failing tests prove gaps; passing tests prove fixes |
| **Production-Ready** | Error handling with `Result`, observability, type safety |

---

## 2. Repository Structure

### 2.1 Canonical Paths

```text
<repository>/
├── src/
│   └── praisonai-rust/           # Rust SDK workspace (THIS DIRECTORY)
│       ├── Cargo.toml            # Workspace configuration
│       ├── AGENTS.md             # This file
│       │
│       ├── praisonai/            # Core library crate
│       │   ├── Cargo.toml
│       │   └── src/
│       │       ├── lib.rs        # Public API exports
│       │       ├── agent/        # Agent struct, builder
│       │       ├── tools/        # Tool trait, registry
│       │       ├── llm/          # LLM provider trait
│       │       ├── memory/       # Memory adapters
│       │       ├── workflows/    # AgentTeam, AgentFlow
│       │       ├── mcp/, rag/, knowledge/, embedding/
│       │       ├── hooks/, guardrails/, policy/, sandbox/
│       │       ├── session/, context/, streaming/, trace/, telemetry/
│       │       ├── agents/, task/, handoff/, planning/, skills/, plugins/
│       │       ├── bots/, gateway/, bus/, conditions/, eval/, failover/,
│       │       │   protocols/, thinking/
│       │       ├── parity/       # Python-parity surface (config loader, param resolver, …)
│       │       ├── specialized_agents.rs
│       │       ├── presets.rs    # Config presets
│       │       ├── display.rs    # Display callbacks, approval
│       │       ├── jobs.rs       # Client for the Jobs server
│       │       ├── sse.rs        # Event-stream parser
│       │       ├── config.rs     # Configuration structs
│       │       └── error.rs      # Error types
│       │   ├── tests/            # Integration tests
│       │   └── examples/         # Runs against a real model
│       │
│       ├── praisonai-derive/     # Proc-macro crate
│       │   ├── Cargo.toml
│       │   └── src/              # #[tool]: lib.rs, expand.rs, schema.rs
│       │
│       ├── praisonai-cli/        # CLI binary crate
│       │   ├── Cargo.toml
│       │   └── src/
│       │       ├── main.rs
│       │       ├── output.rs     # stdout for answers, stderr for the rest
│       │       └── commands/     # chat, run, prompt, jobs commands
│       │   └── tests/            # Run the built binary against local servers
│       │
│       └── examples/             # Example code
│
Documentation site: the PraisonAIDocs repository, docs/rust/ (Mintlify)
```

### 2.2 Crate Hierarchy

```text
┌─────────────────────────────────────────────────────────────────┐
│                   praisonai-cli (Binary)                        │
│           chat • run • prompt • jobs commands                   │
├─────────────────────────────────────────────────────────────────┤
│                     praisonai (Core Library)                    │
│      Agent • Tools • Workflows • Memory • LLM • Config          │
├─────────────────────────────────────────────────────────────────┤
│                   praisonai-derive (Proc-Macro)                 │
│                       #[tool] macro                             │
└─────────────────────────────────────────────────────────────────┘
```

### 2.3 Crate Responsibilities

| Crate | Type | Purpose | crates.io |
|-------|------|---------|-----------|
| `praisonai` | lib | Core library - Agent, Tools, Workflows | ✅ Published |
| `praisonai-derive` | proc-macro | `#[tool]` attribute macro | ✅ Published |
| `praisonai-cli` | bin | CLI binary for running agents | ✅ Published |

---

## 3. Core Architecture

### 3.1 Key Modules (praisonai crate)

"Works" means that tests run the behaviour, not only the types.

| Module | Purpose | State |
|--------|---------|-------|
| `agent/` | `Agent`, `AgentBuilder`; the loop (`run.rs`), its controls (`controls.rs`), events, agent as a tool | Works |
| `tools/` | `Tool`, `ToolRegistry`, `FunctionTool`; runtime half of `#[tool]` | Works |
| `llm/` | `LlmProvider`, `OpenAiProvider` (Chat Completions), `OpenAiResponsesProvider`, `AnthropicProvider`, `GeminiProvider`, `MockLlmProvider`; the HTTP transport, also used by `embedding/` | Works |
| `failover/` | `FailoverProvider`: several models or keys behind one `LlmProvider` | Works |
| `sse.rs` | Event-stream parser for `llm/` and `mcp/` | Works |
| `memory/` | `MemoryAdapter`, in-process conversation history | Works; no long-term backend |
| `workflows/`, `handoff/`, `task/` | `AgentTeam`, `AgentFlow`, `Handoff`, `Task` | Works |
| `hooks/`, `policy/`, `guardrails/`, `display.rs` | Hooks, policy rules, guardrails, approval | Works, wired into the agent |
| `mcp/` | Client (stdio, Streamable HTTP) and stdio server | Works |
| `session/` | Conversations on disk, shared with the Python SDK (`AgentBuilder::session_store` or `Session`) | Works |
| `context/` | Fit a conversation into a token budget | Works |
| `embedding/`, `knowledge/`, `rag/` | Embeddings API, in-memory vector store, retrieval and answers | Works |
| `skills/` | Loads `SKILL.md` files | Works |
| `jobs.rs` | Client for the Jobs server | Works |
| `agents/`, `specialized_agents.rs`, `eval/` | Media and research agents, evaluators | Partly; the rest returns `Error::Unsupported` |
| `bots/`, `gateway/`, `sandbox/`, `protocols/` | Traits and types to implement | No implementation |
| `bus/`, `conditions/`, `planning/`, `plugins/`, `streaming/`, `telemetry/`, `thinking/`, `trace/` | Building blocks to use directly | Not used by the agent on its own |
| `parity/`, `presets.rs`, `config.rs` | Names and settings of the Python SDK | Mostly types; a setting has an effect only where a doc comment says so |

### 3.2 Trait-Driven Design

Every extension point is a trait; implementations are injected.

| Trait | Module | Give it to an agent with |
|-------|--------|--------------------------|
| `Tool` | `tools` | `.tool(..)`, `.tools(..)` |
| `LlmProvider` | `llm` | `.llm_provider(Arc<dyn LlmProvider>)` |
| `MemoryAdapter` | `memory` | `.with_memory(Memory)` |
| `Hook` | `hooks` | `.hooks(Arc<HookRegistry>)` |
| `Guardrail`, `AsyncGuardrail` | `guardrails` | `.input_guardrails(..)`, `.output_guardrails(..)` |
| `Approver` | `display` | `.approver(..)` |
| `SessionStore` | `session` | `Session::load_from(id, store)` |
| `EmbeddingProvider` | `embedding` | `KnowledgeBuilder::embedding_provider(..)` |

Section 8 has complete implementations.

### 3.3 Core Dependencies

```toml
# Cargo.toml - workspace dependencies
[workspace.dependencies]
tokio = { version = "1.49", features = ["full"] } # Async runtime (1.49+: runtime::Id)
async-trait = "0.1"                                # Async trait support
serde = { version = "1", features = ["derive"] }  # Serialization
serde_json = { version = "1", features = ["float_roundtrip"] }  # JSON, floats as in Python
serde-saphyr = { version = "3", default-features = false, features = ["deserialize"] }  # Safe pure-Rust YAML 1.2
thiserror = "2"                                    # Error handling
anyhow = "1"                                       # Error context (command line only)
clap = { version = "4", features = ["derive"] }   # CLI parsing
tracing = "0.1"                                    # Logging
uuid = { version = "1", features = ["v4"] }       # Session IDs
reqwest = { version = "0.12", default-features = false, features = [
    "json", "stream", "multipart", "http2", "macos-system-configuration",
    "rustls-tls-native-roots", "rustls-tls-webpki-roots",
] }                                                # HTTP client (rustls, no OpenSSL; trusts the system store plus the bundled Mozilla roots)
```

---

## 4. Core Types & API

### 4.1 Agent

```rust,ignore
impl Agent {
    pub fn new() -> AgentBuilder;
    pub fn simple(instructions: impl Into<String>) -> Result<Self>;

    // One loop behind all of these.
    pub async fn chat(&self, prompt: &str) -> Result<String>;       // the text
    pub async fn start(&self, prompt: &str) -> Result<String>;      // same as chat
    pub async fn run(&self, task: &str) -> Result<String>;          // same as chat
    pub async fn execute(&self, prompt: &str) -> Result<RunOutput>; // plus finish reason, usage, tool calls
    pub fn execute_stream(&self, prompt: &str) -> AgentEventStream; // the same, as it happens
    // The same with images, which go with every model call of the run; the history keeps the text only.
    pub async fn execute_with_images(&self, prompt: &str, images: impl IntoIterator<Item = ImageInput>) -> Result<RunOutput>;
    pub fn execute_stream_with_images(&self, prompt: &str, images: impl IntoIterator<Item = ImageInput>) -> AgentEventStream;
    // The answer as a `T`, checked against a JSON schema.
    pub async fn execute_structured<T>(&self, prompt: &str, schema: &OutputSchema) -> Result<(T, RunOutput)>;

    pub async fn add_tool(&self, tool: impl Tool + 'static);
    pub async fn try_add_tool(&self, tool: impl Tool + 'static) -> Result<()>; // refuses duplicates
    pub async fn clear_memory(&self) -> Result<()>;
    pub async fn history(&self) -> Result<Vec<Message>>;
    // id(), name(), instructions(), model(), tool_count()
}
```

Rules of the loop:

- Tool calls of one reply run at the same time, up to `max_parallel_tools` (default 5). Results keep the order of the calls.
- A tool that is unknown, gets unusable arguments, fails, times out or panics is reported to the model; the run goes on.
- History changes only when a run succeeds, and then by the whole turn. Dropping the future cancels the run.
- More than `max_iterations` model calls (default 10) is `Error::MaxIterations`, which holds what was done.
- With an output schema, answers are checked here even if the provider enforces it. A wrong one goes back to the model, and calls that already ran are not repeated (the model can still ask for new ones, under the same controls); after `max_retries` of the output guardrails, on the last iteration, or if it was cut off, the run fails with `Error::InvalidOutput`. Order: schema, guardrails, `AfterAgent` hooks, and the schema again if they changed the answer.

### 4.2 AgentBuilder

Builder pattern for Agent configuration (not all methods are listed):

```rust,ignore
impl AgentBuilder {
    pub fn new() -> Self;
    pub fn name(self, name: impl Into<String>) -> Self;
    pub fn instructions(self, instructions: impl Into<String>) -> Self;
    pub fn model(self, model: impl Into<String>) -> Self;
    pub fn tool(self, tool: impl Tool + 'static) -> Self;
    pub fn llm_provider(self, provider: Arc<dyn LlmProvider>) -> Self; // brings its own model settings
    pub fn with_memory(self, memory: Memory) -> Self;
    pub fn max_iterations(self, max: usize) -> Self;            // default 10
    pub fn tool_timeout(self, limit: Duration) -> Self;         // default: no limit
    pub fn max_parallel_tools(self, max: usize) -> Self;        // default 5
    pub fn stream(self, enabled: bool) -> Self;                 // false for servers that cannot stream
    pub fn memory(self, enabled: bool) -> Self;
    pub fn memory_config(self, config: MemoryConfig) -> Self;
    pub fn llm_config(self, config: LlmConfig) -> Self;         // timeouts, retries, sampling

    // Controls. All are off by default and deny when they cannot decide.
    pub fn hooks(self, hooks: Arc<HookRegistry>) -> Self;
    pub fn policy(self, policy: Arc<PolicyEngine>) -> Self;     // runs after all hooks
    pub fn input_guardrails(self, guardrails: GuardrailChain) -> Self;
    pub fn output_guardrails(self, guardrails: GuardrailChain) -> Self;
    pub fn require_approval(self, tool: impl Into<String>, risk: RiskLevel) -> Self;
    pub fn approver(self, approver: impl Approver + 'static) -> Self;
    pub fn context_config(self, config: ContextConfig) -> Self; // trim requests, not history
    pub fn output_schema(self, schema: OutputSchema) -> Self;   // answers are JSON that matches

    pub fn build(self) -> Result<Agent>;                        // rejects settings that cannot work
}
```

`Agent::as_tool(self: Arc<Self>, name, description)` gives an agent to another one as a tool.
New controls go into `agent/controls.rs`, called from the seams at the top of `agent/run.rs`.

### 4.3 AgentTeam

Multi-agent orchestration:

```rust,ignore
use praisonai::{AgentTeam, Process};

pub struct AgentTeam {
    agents: Vec<Arc<Agent>>,
    process: Process,
    verbose: bool,
    max_parallel: usize,
    manager: Option<Arc<Agent>>,
    // ...
}

#[derive(Default)]
pub enum Process {
    #[default]
    Sequential,  // Execute agents one after another
    Parallel,    // Execute agents concurrently
    Hierarchical, // A manager delegates to the agents; needs `.manager(agent)`
}

impl AgentTeam {
    pub fn new() -> AgentTeamBuilder;
    pub async fn start(&self, task: &str) -> Result<String>;
    pub async fn run(&self, task: &str) -> Result<String>;  // Alias
    // The outcome plus what each agent did, also when one failed
    pub async fn execute(&self, task: &str) -> WorkflowRun;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
}
```

### 4.4 AgentFlow (Workflow Patterns)

Advanced workflow patterns:

```rust,ignore
use praisonai::{AgentFlow, Route, Parallel, Loop, Repeat, FlowStep};

// Route: Conditional branching
pub struct Route {
    pub condition: Box<dyn Fn(&str) -> bool + Send + Sync>,
    pub if_true: Arc<Agent>,
    pub if_false: Option<Arc<Agent>>,
}

// Parallel: Concurrent execution
pub struct Parallel {
    pub agents: Vec<Arc<Agent>>,
}

// Loop: one run per item
pub struct Loop {
    pub agent: Arc<Agent>,
    pub items: Vec<String>,
}

// Repeat: Fixed iteration
pub struct Repeat {
    pub agent: Arc<Agent>,
    pub times: usize,
}

pub enum FlowStep {
    Agent(Arc<Agent>),
    Route(Route),
    Parallel(Parallel),
    Loop(Loop),
    Repeat(Repeat),
}

impl AgentFlow {
    pub fn new() -> Self;
    pub fn step(self, step: FlowStep) -> Self;
    pub fn agent(self, agent: Agent) -> Self;
    pub async fn run(&self, input: &str) -> Result<String>;
    pub async fn execute(&self, input: &str) -> WorkflowRun;
}
```

### 4.5 Tool & ToolRegistry

```rust,ignore
#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn parameters_schema(&self) -> Value;             // JSON Schema
    async fn execute(&self, args: Value) -> Result<Value>; // Err when it failed
    fn definition(&self) -> ToolDefinition { .. }
}

impl ToolRegistry {
    pub fn new() -> Self;
    pub fn register(&mut self, tool: impl Tool + 'static);     // replaces, with a warning
    pub fn try_register(&mut self, tool: impl Tool + 'static) -> Result<()>;
    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>>;
    pub fn has(&self, name: &str) -> bool;
    pub fn list(&self) -> Vec<&str>;                           // in order of registration
    pub fn definitions(&self) -> Vec<ToolDefinition>;
    pub async fn execute(&self, name: &str, args: Value) -> Result<ToolResult>;
}
```

### 4.6 Message & LlmProvider

```rust,ignore
#[async_trait]
pub trait LlmProvider: Send + Sync {
    async fn chat(&self, messages: &[Message], tools: Option<&[ToolDefinition]>) -> Result<LlmResponse>;
    async fn chat_stream(..) -> Result<Box<dyn Stream<Item = Result<String>> + Send + Unpin>>;
    async fn chat_events(..) -> Result<LlmEventStream> { .. } // default: one `chat` call
    // What agents call. The defaults pass on to `chat` and `chat_events`.
    async fn respond(&self, request: LlmRequest<'_>) -> Result<LlmResponse> { .. }
    async fn respond_events(&self, request: LlmRequest<'_>) -> Result<LlmEventStream> { .. }
    fn supports_output_schema(&self, request: &LlmRequest<'_>) -> bool { false } // if not, agents ask for the JSON in words
    fn model(&self) -> &str;
}

pub struct Message {
    pub role: Role,                        // System, User, Assistant, Tool
    pub content: String,
    pub tool_call_id: Option<String>,
    pub tool_calls: Option<Vec<ToolCall>>,
    pub reasoning_content: Option<String>,
    pub images: Vec<ImageInput>,           // of a user message only
}
```

An agent picks its provider with `provider_for(config)`: `anthropic/…` and `gemini/…` (or `google/…`) models use the vendor's own API, and OpenAI's models at OpenAI itself use `OpenAiResponsesProvider`, because Chat Completions has no reasoning beside tools from GPT-5.4 on. Every model at another base URL, models of OpenAI without the Responses API, and a `max_tokens` below 16 use `OpenAiProvider`. Code that only wants "this model" calls `provider_for`; `OpenAiProvider::new` always means Chat Completions. The effort is sent only if it is set, so `gpt-6-luna` reasons beside tools at its default, `medium`; `OpenAiProvider` has to send `none` there, and both send `none` beside a custom temperature unless an effort is set. A new model API is one file with a `Wire` (`llm/driver.rs`), which has the retries, deadlines and streaming.

`LlmConfig` (for all of them, or `AgentBuilder::llm_config`) has the model, key, base URL, sampling options, and:

| Setting | Default | Meaning |
|---------|---------|---------|
| `timeout` | 600 s | One attempt: the whole reply, or the headers of a stream |
| `connect_timeout` | 10 s | Opening the connection |
| `stream_idle_timeout` | 300 s | Silence between two chunks |
| `http2` | false | Let the server choose HTTP/2, where calls share a connection |
| `max_retries` | 2 | Repeats after rate limits, server errors, timeouts and lost connections |

### 4.7 Errors

`Error` is `#[non_exhaustive]`; match with a `_` arm. Failed model calls carry a type, so callers do not parse messages:

- `error.llm_failure()` gives the `LlmFailure`: `kind`, `status`, `code`, `retry_after`, `request_id`.
- `error.is_retryable()` says whether the same call can succeed later.
- `error.partial_run()` gives what a run did before `Error::MaxIterations`, `Error::InvalidOutput`, or a failure after tools had started.
- `Error::Unsupported` means that there is no implementation, and names what to use instead.

---

## 5. Configuration Types

Read by the agent:

| Type | Set with |
|------|----------|
| `MemoryConfig` (`use_short_term`, `max_messages`; long-term memory and other providers need `with_memory`, `build` refuses them) | `.memory_config(..)` |
| `LlmConfig` | `.llm_config(..)` |
| `ContextConfig` | `.context_config(..)` |

`config.rs` has more, such as `ExecutionConfig`, `OutputConfig` and `HooksConfig`. They mirror the Python SDK for code that reads configuration, and **an agent does not read them**. Use `.max_iterations(..)`, `.tool_timeout(..)`, `.hooks(..)` and so on.

---

## 6. API Usage Examples

The examples in this file and in the README are compiled by `cargo test --doc` (`documents` in `lib.rs`), except blocks marked `ignore`. See the README for tools, streaming, limits, controls, sessions and MCP.

### 6.1 One Agent

```rust,no_run
use praisonai::{tool, Agent};

#[tool(description = "Search the web for information")]
async fn search(query: String) -> String {
    format!("Results for: {query}")
}

# async fn demo() -> praisonai::Result<()> {
let simple = Agent::simple("Be helpful")?;
println!("{}", simple.chat("Hello!").await?);

let agent = Agent::new()
    .name("assistant")
    .instructions("Use search to help users find information")
    .model("gpt-6-luna")
    .tool(SearchTool::new()) // generated by the macro from `search`
    .build()?;
println!("{}", agent.chat("Find info about Rust").await?);
# Ok(())
# }
```

### 6.2 Team and Flow

```rust,no_run
use praisonai::workflows::FlowStep;
use praisonai::{Agent, AgentFlow, AgentTeam, Parallel, Process, Repeat, Route};
use std::sync::Arc;

# async fn demo() -> praisonai::Result<()> {
let team = AgentTeam::new()
    .agent(Agent::simple("Research topics thoroughly")?)
    .agent(Agent::simple("Write engaging content")?)
    .process(Process::Sequential) // or Parallel, or Hierarchical with .manager(..)
    .build();
println!("{}", team.start("Write about AI safety").await?);

let agent = Arc::new(Agent::simple("Be helpful")?);
let flow = AgentFlow::new()
    .agent(Agent::simple("Process the input")?)
    .step(FlowStep::Route(Route {
        condition: Box::new(|input| input.contains("urgent")),
        if_true: Arc::clone(&agent),
        if_false: None, // passes the input on
    }))
    .step(FlowStep::Parallel(Parallel {
        agents: vec![Arc::clone(&agent), Arc::clone(&agent)],
    }))
    .step(FlowStep::Repeat(Repeat { agent, times: 3 }));
println!("{}", flow.run("Input prompt").await?);
# Ok(())
# }
```

### 6.3 Progressive Disclosure Summary

| Level | Code | Use Case |
|-------|------|----------|
| **Simplest** | `Agent::simple("instructions")?` | Quick prototyping |
| **Basic** | `Agent::new().instructions(...).build()?` | Most apps |
| **With Tools** | `Agent::new()...tool(SearchTool::new()).build()?` | Tool-using agents |
| **Team** | `AgentTeam::new().agent(...).build()` | Multi-agent |
| **Flows** | `AgentFlow::new().step(...)` | Complex patterns |

---

## 7. CLI Usage

### 7.1 Commands

```bash
# Install CLI
cargo install praisonai-cli

# Interactive chat
praisonai-rust chat

# Run from YAML workflow
praisonai-rust run workflow.yaml

# Single prompt
praisonai-rust "What is 2+2?"

# With specific model (before or after the subcommand)
praisonai-rust --model gpt-6-luna "Explain quantum computing"

# Only JSON that matches a schema on stdout, or exit code 1
praisonai-rust --output-schema city.json "The largest city of Japan"

# With a picture
praisonai-rust --image photo.jpg "What is this?"

# Settings of the model
praisonai-rust --reasoning-effort low --max-tokens 500 "Explain quantum computing"

# Jobs server
praisonai-rust jobs --help
```

Without `--model`, the model comes from `[defaults]` in the PraisonAI config file (`~/.praisonai/config.toml`), else it is `gpt-6-luna`. Only the command line reads that file; the library does not.

Answers go to stdout; prompts, logs, warnings and errors go to stderr. `println!` and `eprintln!` panic on a closed pipe, so use `output.rs`. Exit codes: 0 success, 1 failure, 2 wrong usage, 130 after Ctrl-C.

### 7.2 CLI Commands Structure

| Command | File | Purpose |
|---------|------|---------|
| `chat` | `commands/chat.rs` | Interactive chat session |
| `run` | `commands/run.rs` | Run workflow from YAML |
| `prompt` | `commands/prompt.rs` | Single prompt execution |
| `jobs` | `commands/jobs.rs` | Submit and manage runs on a Jobs server |

### 7.3 YAML Workflow Format

```yaml
# agents.yaml
agents:
  - name: researcher
    role: Research Assistant
    instructions: Find accurate information
  - name: writer
    role: Content Writer
    instructions: Write clear, engaging content

steps:
  - name: research
    agent: researcher
    action: Research the Rust borrow checker
  - name: write
    agent: writer
    action: Write an article based on the research
```

- Steps run in order; each gets the output of the one before. With `process: parallel` they run together and do not see each other.
- `agents` accepts either a list (`- name: ...`) or a Python-style mapping (`researcher: { role: ... }`).
- `workflow`, `step` and `task` are accepted for `steps`, `name` and `action` of a step. Agents may have a `model`; the default is `--model`.
- `process: hierarchical` delegates from `manager: <agent>` to the other agents through `AgentTeam`.
- Without steps, every agent runs once.
- Errors, reported before any model call: unknown keys, agents and process values, agents defined twice, `tools` (the CLI has none to offer), `manager` outside `hierarchical`, and `process: hierarchical` without a valid `manager` or worker.

---

## 8. Extension Points

### 8.1 Custom Tools

Use `#[tool]` where possible. Return a `Result` if the tool can fail. By hand:

```rust
use praisonai::{async_trait, Error, Result, Tool};
use serde_json::{json, Value};

struct Echo;

#[async_trait]
impl Tool for Echo {
    fn name(&self) -> &str {
        "echo"
    }
    fn description(&self) -> &str {
        "Returns its input"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": { "input": { "type": "string" } },
            "required": ["input"]
        })
    }
    async fn execute(&self, args: Value) -> Result<Value> {
        // A value is always reported to the model as a success, so fail with `Err`.
        let input = args["input"].as_str().ok_or_else(|| Error::tool("`input` is missing"))?;
        Ok(json!(input))
    }
}
```

### 8.2 Custom LLM Providers

```rust
use praisonai::{async_trait, LlmProvider, LlmResponse, Message, Result, ToolDefinition};

struct MyProvider;

#[async_trait]
impl LlmProvider for MyProvider {
    fn model(&self) -> &str {
        "my-model"
    }
    async fn chat(
        &self,
        messages: &[Message],
        _tools: Option<&[ToolDefinition]>,
    ) -> Result<LlmResponse> {
        // Call the API here. Return `LlmFailure` for failures, so that callers can react.
        Ok(LlmResponse {
            content: format!("{} messages received", messages.len()),
            tool_calls: Vec::new(),
            finish_reason: Some("stop".to_string()),
            usage: None,
            ..Default::default()
        })
    }
    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<String>> + Send + Unpin>> {
        let text = self.chat(messages, tools).await?.content;
        Ok(Box::new(futures::stream::iter([Ok(text)])))
    }
    // Override `chat_events` too if the API can stream; agents use that one.
}
```

### 8.3 Custom Memory Adapters

```rust
use praisonai::{async_trait, MemoryAdapter, Message, Result};

#[derive(Default)]
struct VecMemory(Vec<Message>);

#[async_trait]
impl MemoryAdapter for VecMemory {
    async fn store_short_term(&mut self, message: Message) -> Result<()> {
        self.0.push(message);
        Ok(())
    }
    async fn search_short_term(&self, query: &str, limit: usize) -> Result<Vec<Message>> {
        let found = self.0.iter().filter(|m| m.content.contains(query));
        Ok(found.take(limit).cloned().collect())
    }
    async fn get_short_term(&self) -> Result<Vec<Message>> {
        Ok(self.0.clone())
    }
    async fn clear_short_term(&mut self) -> Result<()> {
        self.0.clear();
        Ok(())
    }
    // Override `store_turn` with a transaction if storing can fail halfway.
}
```

---

## 9. Development Guidelines

### 9.1 Core Principles (MUST)

| Principle | Description |
|-----------|-------------|
| **Trait-driven** | Use traits for all extension points |
| **Result everywhere** | All fallible operations return `Result<T, Error>` |
| **Async-first** | All I/O is async with tokio |
| **Builder pattern** | Complex structs use builders |
| **Zero unsafe** | No unsafe code without explicit justification |
| **Send + Sync** | All shared types must be thread-safe |

### 9.2 Error Handling

- Library: return `crate::error::Error` (thiserror). Add a typed variant only if callers must tell it apart. Never return an invented result; use `Error::unsupported("...what to use instead")`.
- Library code does not panic on input: no `unwrap`, `expect` or indexing on external data.
- Applications and the CLI: `anyhow` with context that names the file, step or setting.

### 9.3 Naming Conventions

```rust,ignore
// Structs: PascalCase
pub struct AgentBuilder { }
pub struct ToolRegistry { }

// Traits: PascalCase, often suffixed
pub trait LlmProvider { }
pub trait MemoryAdapter { }

// Methods: snake_case
impl Agent {
    pub fn new() -> AgentBuilder { }
    pub async fn chat(&self, prompt: &str) -> Result<String> { }
    pub async fn start(&self, task: &str) -> Result<String> { }
}

// Builder methods: snake_case, consume self, return Self
impl AgentBuilder {
    pub fn name(mut self, name: &str) -> Self { }
    pub fn instructions(mut self, inst: &str) -> Self { }
    pub fn build(self) -> Result<Agent> { }
}

// Config structs: Suffix with Config
pub struct MemoryConfig { }
pub struct ExecutionConfig { }
pub struct OutputConfig { }
```

---

## 10. Testing

### 10.1 Run Tests

```bash
# All tests
cargo test

# Specific crate
cargo test -p praisonai
cargo test -p praisonai-derive
cargo test -p praisonai-cli

# Only the documentation examples, README and this file included
cargo test -p praisonai --doc

# With output
cargo test -- --nocapture

# Specific test
cargo test test_agent_builder
```

### 10.2 Test Structure

```text
praisonai/src/<module>/mod.rs     # Inline tests with #[cfg(test)], next to the code
praisonai/src/config.rs           # Inline tests
praisonai/tests/*.rs                   # Integration tests, one binary per topic
praisonai-cli/tests/*.rs               # Run the built binary against local servers
praisonai/examples/real_agent_test.rs  # Real LLM run (needs OPENAI_API_KEY)
praisonai/examples/openai_responses_check.rs  # Before a release: what OpenAI takes and sends (needs OPENAI_API_KEY)
```

CI runs `cargo test --workspace --locked` on Linux, macOS and Windows, and `cargo clippy --locked --workspace --all-targets --no-deps -- -D warnings`, on every PR that touches `src/praisonai-rust/` (`.github/workflows/praisonai-rust-tests.yml`). `--locked` fails when `Cargo.lock` does not fit the `Cargo.toml` files, so commit it after a change of the dependencies. Once a week the tests also run with the newest versions (`praisonai-rust-newest.yml`). CI does not run `cargo fmt --check`, because some files are not formatted; do not reformat them along with other changes.

### 10.3 Example Test

Tests never call a real model. Inject `MockLlmProvider` (first in, first out), or use a server on 127.0.0.1.

```rust
use praisonai::{Agent, MockLlmProvider, Role};
use std::sync::Arc;

#[tokio::main] // `#[tokio::test]` in a test
async fn main() -> praisonai::Result<()> {
    let model = Arc::new(MockLlmProvider::new());
    model.add_response("4");
    let agent = Agent::new().llm_provider(model.clone()).build()?;

    assert_eq!(agent.chat("What is 2+2?").await?, "4");
    // What the model was sent: the instructions and the question.
    assert_eq!(model.requests()[0][0].role, Role::System);
    assert_eq!(agent.history().await?.len(), 2);
    Ok(())
}
```

---

## 11. Building & Publishing

### 11.1 Build Commands

```bash
# Development build
cargo build

# Release build (optimized)
cargo build --release

# Check without building
cargo check

# Format code
cargo fmt

# Lint
cargo clippy
```

### 11.2 Publishing to crates.io

```bash
# Login (one-time)
cargo login <API_TOKEN>

# Cargo orders the three crates and waits for each
cargo publish --workspace --dry-run
cargo publish --workspace
# Stopped halfway? Leave out what is already published:
cargo publish --workspace --exclude praisonai-derive
```

### 11.3 Version Bumping

The version lives once, in `[workspace.package]` of the workspace `Cargo.toml`; the three crates use `version.workspace = true`. When releasing, bump it there and update the version of the `praisonai` and `praisonai-derive` dependencies wherever a crate names them, and in the README. Then run `cargo update --workspace`, which writes the new version into `Cargo.lock`, and commit that file too. `praisonai` asks for exactly its own version of `praisonai-derive` (`=`). `CHANGELOG.md` names what users have to change.

Code generated by `#[tool]` calls into `praisonai::tools::macro_support`. If that interface changes, bump the minor version (while below 1.0). The exact requirement keeps the pair together, also in patch releases, so always publish both crates.

---

## 12. CLI Parity Requirement

Every feature implemented must have a corresponding CLI representation:

```rust,ignore
// Pattern: If you add an API, add a CLI command
// Feature: Agent memory
// API: agent.clear_memory().await?
// CLI: /clear in `praisonai-rust chat`
```

| Feature | API | CLI Equivalent |
|---------|-----|----------------|
| Chat | `agent.chat(prompt)` | `praisonai-rust chat` |
| Run workflow | `team.start(task)` | `praisonai-rust run workflow.yaml` |
| Single prompt | `agent.execute_stream(prompt)` | `praisonai-rust "prompt"` |
| Structured output | `.output_schema(schema)` | `praisonai-rust --output-schema file.json "prompt"` |
| Images | `agent.execute_with_images(prompt, images)` | `praisonai-rust --image photo.jpg "prompt"` |
| Model settings | `LlmConfig` | `--model`, `--reasoning-effort`, `--max-tokens`, `--http2`, or the config file |
| Jobs | `JobsClient` | `praisonai-rust jobs` |

---

## 13. Verification Checklist

For every feature/change, verify:

- [ ] **Tests pass**: `cargo test`
- [ ] **Clippy**: no new warnings (`cargo clippy --workspace --all-targets`)
- [ ] **Formatted**: the lines you changed; not `cargo fmt --all`, which would reformat unrelated files
- [ ] **No heavy imports in core**: Check `praisonai/src/lib.rs`
- [ ] **Async-safe**: No blocking operations in async code
- [ ] **Multi-agent safe**: Thread-safe with `Send + Sync` bounds
- [ ] **CLI works**: `praisonai-rust --help` shows command
- [ ] **Docs updated**: Doc comments with examples

---

## 14. Documentation Standards

### 14.1 Doc Comments

All public APIs must have doc comments with:
- Description
- Example (`rust` or `rust,no_run`, checked by `cargo test --doc`)
- Errors section if fallible

```rust,ignore
/// Creates an agent with the given instructions.
///
/// # Example
///
/// ```rust,no_run
/// use praisonai::Agent;
///
/// # async fn demo() -> praisonai::Result<()> {
/// let agent = Agent::simple("Be helpful")?;
/// let response = agent.chat("Hello").await?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// `Error::Config` for settings that cannot work. The model is not contacted.
pub fn simple(instructions: impl Into<String>) -> Result<Self>
```

### 14.2 Mermaid Diagrams

Use two-color scheme for architecture diagrams:
- **Dark Red (#8B0000)**: Agents, inputs, outputs
- **Teal (#189AB4)**: Tools, utilities

```mermaid
graph LR
    A[Agent]:::agent --> B[Tool]:::tool
    B --> C[Result]:::agent
    classDef agent fill:#8B0000,color:#fff
    classDef tool fill:#189AB4,color:#fff
```

### 14.3 Beginner-Friendly

Documentation should make users feel: *"With just a few lines of code, I can do this!"*

```rust,ignore
// 3 lines to chat with AI
let agent = Agent::simple("Be helpful")?;
let response = agent.chat("Hello").await?;
println!("{}", response);
```

---

## 15. Free Core / Paid Upgrade Path

Design features so that:

| Aspect | Guideline |
|--------|------------|
| **Core remains free** | Essential agent functionality always open source |
| **Clear upgrade path** | Support, cloud, managed services as paid options |
| **Reduces friction** | Features reduce production risk, not just add functionality |
| **Safe by default** | Simple to adopt, hard to misuse |

---

## 16. Quick Reference

### 16.1 Core Imports

```rust
// Most common
use praisonai::{tool, Agent, AgentEvent, AgentTeam, RunOutput};

// Configuration
use praisonai::{ContextConfig, LlmConfig, MemoryConfig};

// Workflows
use praisonai::workflows::{AgentFlow, Route, Parallel, Loop, Repeat, Process, StepResult, WorkflowContext};

// Tools
use praisonai::tools::{Tool, ToolRegistry, ToolResult, ToolDefinition};

// LLM
use praisonai::llm::{AnthropicProvider, GeminiProvider, LlmProvider, LlmResponse, Message, MockLlmProvider, OpenAiProvider, OpenAiResponsesProvider, Role};

// Memory
use praisonai::memory::{Memory, MemoryAdapter, ConversationHistory};

// Errors
use praisonai::error::{Error, LlmErrorKind, Result};

```

`praisonai::prelude::*` has the common types.

### 16.2 File Locations

| What | Where |
|------|-------|
| Agent struct | `praisonai/src/agent/mod.rs` |
| AgentBuilder | `praisonai/src/agent/builder.rs` |
| Agent loop | `praisonai/src/agent/run.rs` |
| Hooks, guardrails, approval in the loop | `praisonai/src/agent/controls.rs` |
| Tool trait | `praisonai/src/tools/mod.rs` |
| ToolRegistry | `praisonai/src/tools/mod.rs` |
| #[tool] macro | `praisonai-derive/src/expand.rs`, `schema.rs` |
| LlmProvider | `praisonai/src/llm/mod.rs` |
| OpenAiProvider | `praisonai/src/llm/openai.rs` |
| OpenAiResponsesProvider | `praisonai/src/llm/responses/` |
| AnthropicProvider | `praisonai/src/llm/anthropic.rs`, its schema rules in `anthropic/schema.rs` |
| GeminiProvider | `praisonai/src/llm/gemini.rs` |
| Provider for a model name | `praisonai/src/llm/route.rs` |
| AgentTeam | `praisonai/src/workflows/mod.rs` |
| AgentFlow | `praisonai/src/workflows/mod.rs` |
| MemoryConfig | `praisonai/src/config.rs` |
| Error types | `praisonai/src/error.rs` |
| CLI main | `praisonai-cli/src/main.rs` |
| CLI commands | `praisonai-cli/src/commands/` |
| CLI output | `praisonai-cli/src/output.rs` |

---

## 17. Feature Parity with Python SDK

Current implementation status tracked in `FEATURE_PARITY_TRACKER.json`.

What works is in the module table in section 3.1. Known gaps:

| Feature | State |
|---------|-------|
| Long-term memory | No backend. `build` refuses `with_long_term()` |
| Structured output | JSON schemas of the keywords listed at `OutputSchema`; none are derived from Rust types |
| Image input in messages | No `detail` setting, and a mixed order of texts and images is not kept: the text goes first. `VisionAgent` has its own calls, with `detail` |
| Video, deep research, realtime voice, running code | `Error::Unsupported` |
| Bots, gateway, sandbox | Traits only |
| CLI tools | None; `tools` in a workflow file is an error |

`PARITY.md` (generated) reports 66.3% parity, 146 gaps. It measures only whether a symbol of the same name is exported, not whether it works: an exported item that returns "not yet implemented" still counts. Do not mark a feature ✅ Complete here without a test that runs it.

---

## 18. Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `OPENAI_API_KEY` | API key; also sent to a custom base URL, unless `api_key` is set (an empty one sends none) | Needed for OpenAI itself |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL` | The same for `AnthropicProvider`, which reads no `OPENAI_` variable | Needed for Anthropic itself |
| `OPENAI_BASE_URL` | OpenAI-compatible API base URL (falls back to legacy `OPENAI_API_BASE`, then `https://api.openai.com/v1`); an explicit `base_url` wins | - |
| `GOOGLE_API_KEY`, `GEMINI_API_KEY` | API key for `GeminiProvider`; the first one set wins | Needed for Google itself |
| `PRAISONAI_EMBEDDING_MODEL` | Embedding model, unless set in code | - |
| `PRAISONAI_PLUGINS` | Plugins switch of the config loader in `parity/` | - |
| `PRAISONAI_HOME` | Folder of the user's files for the config loader | `~/.praisonai` |
| `MISTRAL_API_KEY` | API key for `OCRAgent` | - |
| `DO_NOT_TRACK`, `PRAISONAI_TELEMETRY_DISABLED`, `PRAISONAI_DISABLE_TELEMETRY`, `PRAISONAI_PERFORMANCE_DISABLED` | Each turns telemetry off | - |
| `PRAISONAI_JOBS_API_KEY` | CLI only: key for `jobs` | - |
| `RUST_LOG` | CLI log filter; logs go to stderr | `warn`, or debug for this project with `-v` |

The model is set in code. The CLI takes it from the agent in the workflow file, from `--model`, or from `[defaults]` in the PraisonAI config file, in this order. A `base_url` there comes before `OPENAI_BASE_URL` and is for every model, those of `--model` included. Only the CLI reads that file for models.

---

## 19. Performance Optimizations

The release profile of the workspace (used for the CLI) optimises for size and speed: `lto = true`, `codegen-units = 1`, `strip = true`.

Panics unwind. `panic = "abort"` would make the binary about 10% smaller, but then one panicking tool or hook ends the process instead of being reported to the model. Library users choose their own profile; Cargo ignores those of dependencies.

---

*This document is the source of truth for the PraisonAI Rust SDK architecture and development guidelines.*
