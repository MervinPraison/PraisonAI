# PraisonAI Rust SDK

Agents, tools and multi-agent workflows for Rust, on Tokio.

## Quick start

```toml
[dependencies]
praisonai = "0.6"
tokio = { version = "1", features = ["full"] }
```

```rust,no_run
use praisonai::{tool, Agent};

#[tool(description = "Search the web")]
async fn search(query: String) -> String {
    format!("Results for: {query}")
}

#[tokio::main]
async fn main() -> praisonai::Result<()> {
    // Reads OPENAI_API_KEY from the environment.
    let agent = Agent::new()
        .instructions("You are a helpful assistant")
        .tool(SearchTool::new()) // the macro turns `search` into `SearchTool`
        .build()?;

    println!("{}", agent.chat("Find news about Rust").await?);
    Ok(())
}
```

The model is `gpt-6-luna` unless set with `.model("...")`.

## Features

- **Agents**: tool loop, conversation memory, streaming, typed errors
- **Models**: OpenAI (Responses API), and Claude and Gemini through their own APIs, chosen by the model name. Ollama or any gateway (Chat Completions) through `.base_url(..)` or `OPENAI_BASE_URL`, without a key if the server needs none. Other APIs: implement `LlmProvider`
- **JSON answers**: checked against a schema
- **Tools**: the `#[tool]` macro, the `Tool` trait, and tools of MCP servers
- **Reliability**: timeouts and retries for model calls, failover between models, tool timeouts, panics of tools contained
- **Controls**: hooks, policies, guardrails, approval of tool calls. They deny when they cannot decide
- **Workflows**: `AgentTeam` and `AgentFlow`, handoffs
- **Sessions**: conversations saved to disk, in the format of the Python SDK

Upgrading from 0.4? The [changelog](https://github.com/MervinPraison/PraisonAI/blob/main/src/praisonai-rust/CHANGELOG.md)
lists what changes for you.

Some modules hold only types that mirror the Python SDK. Functions there return
`Error::Unsupported` instead of an invented result. [PARITY.md](https://github.com/MervinPraison/PraisonAI/blob/main/src/praisonai-rust/PARITY.md)
compares exported names, not behaviour.

## Running an agent

`chat` returns the text. `execute` returns everything about the run, and
`execute_stream` reports it while it happens:

```rust,no_run
use futures::StreamExt; // needs the `futures` crate
use praisonai::{Agent, AgentEvent};

#[tokio::main]
async fn main() -> praisonai::Result<()> {
    let agent = Agent::simple("Be brief")?;

    let run = agent.execute("What is Rust?").await?;
    println!("{}", run.content);
    if run.finish_reason.as_deref() == Some("length") {
        eprintln!("the answer was cut off at the token limit");
    }
    println!("{:?}, {} tool calls", run.usage, run.tool_calls.len());

    let mut events = agent.execute_stream("Tell me more");
    while let Some(event) = events.next().await {
        match event? {
            AgentEvent::TextDelta(text) => print!("{text}"),
            AgentEvent::ToolStarted { name, .. } => eprintln!("running {name}"),
            _ => {}
        }
    }
    Ok(())
}
```

Dropping the future or the stream cancels the run. History changes only when a
run succeeds. A run dropped while it stores its finished turn still stores all of
it, so check `history()` before you repeat a prompt. If a memory of your own fails
halfway, part of a turn can stay; override `MemoryAdapter::store_turn` with a
transaction to prevent that.

## Answers as JSON

`execute_structured` returns the answer as a Rust value. The answer is checked
against the schema, whether or not the model's API enforces it. This example
also needs the `serde_json` crate:

```rust,no_run
use praisonai::{Agent, OutputSchema};
use serde_json::json;

#[derive(Debug, serde::Deserialize)] // needs the `serde` crate
struct City {
    name: String,
    population: u64,
}

#[tokio::main]
async fn main() -> praisonai::Result<()> {
    let schema = OutputSchema::new("city", json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "population": {"type": "integer"}
        },
        "required": ["name", "population"],
        "additionalProperties": false
    }));
    let agent = Agent::simple("Be exact")?;
    let question = "The largest city of Japan";
    let (city, _run) = agent.execute_structured::<City>(question, &schema).await?;
    println!("{city:?}");
    Ok(())
}
```

A wrong answer goes back to the model up to three times; then the run fails with
`Error::InvalidOutput`. `.output_schema(schema)` on the builder does the same for
every run, streamed ones too, and returns the JSON as text.

## Limits, retries and errors

```rust,no_run
use praisonai::{Agent, Error, LlmConfig, LlmErrorKind};
use std::time::Duration;

#[tokio::main]
async fn main() -> praisonai::Result<()> {
    let agent = Agent::new()
        .llm_config(
            LlmConfig::new("gpt-6-luna")
                .timeout(Duration::from_secs(120)) // one attempt (default 600 s)
                .max_retries(3), // rate limits, server and connection errors (default 2)
        )
        .max_iterations(20) // model calls in one run (default 10)
        .tool_timeout(Duration::from_secs(30)) // one tool call (default: no limit)
        .max_parallel_tools(2) // tool calls at the same time (default 5)
        .build()?;

    match agent.execute("Do the work").await {
        Ok(run) => println!("{}", run.content),
        Err(Error::MaxIterations(partial)) => {
            println!("stopped after {} tool calls", partial.tool_calls.len())
        }
        Err(error) => match error.llm_failure() {
            Some(failure) if failure.kind == LlmErrorKind::RateLimited => {
                println!("try again in {:?}", failure.retry_after)
            }
            _ => return Err(error),
        },
    }
    Ok(())
}
```

A tool that fails, times out or panics does not end the run: the model is told
and can react. Containing a panic needs a binary that unwinds. That is Cargo's
default; a profile of yours with `panic = "abort"` ends the process instead.
Cargo ignores the profiles of dependencies, so this is your binary's choice.

Every model call in flight has a connection of its own. For about 1,000 or more
at the same time, raise the limit on open files (`ulimit -n`), which is often 1,024.
Or set `LlmConfig::http2(true)`: the calls then share a connection where the server
speaks HTTP/2, and most servers answer about 100 at a time on it. Servers that speak
only HTTP/2 need this too.

## Other models, failover and tests

The model name picks the API. `.model("anthropic/claude-opus-5-6")` uses
Anthropic's with `ANTHROPIC_API_KEY`, `.model("gemini/gemini-3.8-flash")` uses
Google's with `GOOGLE_API_KEY` or `GEMINI_API_KEY`, and any other name uses
OpenAI's. With a base URL set, also by `OPENAI_BASE_URL`, every model is asked
for at that OpenAI-compatible server.

OpenAI's own models use its Responses API, so they can reason and use tools in the
same request. Each request holds the whole conversation and is sent with
`store: false`, so OpenAI does not save it for later requests. By default it still
keeps logs to detect abuse, for up to 30 days. A restricted API key needs write
permission for Responses (`api.responses.write`).

`gpt-6-luna` reasons beside tools too, at its default effort (`medium`), as in the
Python SDK. Earlier versions of this crate turned that off, which at OpenAI now
happens only if you set a temperature. An `OpenAiProvider`, which uses Chat
Completions, still does so beside tools. Reasoning takes longer and uses more
tokens, which count towards `max_tokens`: a small limit can be used up before there
is any text. The run then ends with the finish reason `length` and an empty text.
`.reasoning_effort("none")` turns reasoning off.

The reasoning that goes back with a tool call is encrypted and can be long. It
counts towards the limits of a `context_config`, so older messages are dropped
sooner, and a very small window can be too small.

Other servers get Chat Completions. So do OpenAI's models not known to have that
API (`gpt-5-search-api`, audio models), and requests with a `max_tokens` below 16.
`llm::provider_for(config)` applies this rule. To choose the API yourself, give
the agent an `OpenAiProvider` (Chat Completions) or an `OpenAiResponsesProvider`,
for example for a gateway that has it.

Any other `LlmProvider` can be injected. `FailoverProvider` moves on to the next
model when one is down:

```rust,no_run
use praisonai::{llm::provider_for, Agent, FailoverProvider, LlmConfig};
use std::sync::Arc;

#[tokio::main]
async fn main() -> praisonai::Result<()> {
    let main = LlmConfig::new("gpt-6-luna").max_retries(0);
    let local = LlmConfig::new("llama3.2").base_url("http://localhost:11434/v1");
    let models = FailoverProvider::new(vec![
        provider_for(main),
        // An empty key: do not send OPENAI_API_KEY to this server.
        provider_for(local.api_key("").max_retries(0)),
    ])?;
    let agent = Agent::new().llm_provider(Arc::new(models)).build()?;
    println!("{}", agent.chat("Hello!").await?);
    Ok(())
}
```

`MockLlmProvider` replaces the model in tests:

```rust
use praisonai::{Agent, MockLlmProvider};
use std::sync::Arc;

#[tokio::main]
async fn main() -> praisonai::Result<()> {
    let model = Arc::new(MockLlmProvider::new());
    model.add_response("Hi!");
    let agent = Agent::new().llm_provider(model.clone()).build()?;

    assert_eq!(agent.chat("Hello").await?, "Hi!");
    assert_eq!(model.requests().len(), 1);
    Ok(())
}
```

## Hooks, guardrails and approval

```rust,no_run
use praisonai::display::{ApprovalDecision, ApprovalRequest, Approver, RiskLevel};
use praisonai::guardrails::{GuardrailChain, LengthGuardrail};
use praisonai::{async_trait, tool, Agent, HookEvent, HookRegistry, HookResult};
use std::io::stdin;
use std::sync::{Arc, Mutex, PoisonError};

#[tool(description = "Delete a file")]
async fn delete_file(path: String) -> praisonai::Result<String> {
    tokio::fs::remove_file(&path).await?;
    Ok(format!("deleted {path}"))
}

/// Held from a question to its answer, so that no answer goes to another one.
static TERMINAL: Mutex<()> = Mutex::new(());

struct AskOnTerminal;

#[async_trait]
impl Approver for AskOnTerminal {
    async fn approve(&self, request: &ApprovalRequest) -> ApprovalDecision {
        let (request, (reply, answer)) = (request.clone(), tokio::sync::oneshot::channel());
        // A thread of its own: waiting for the keyboard must hold up neither other
        // tasks nor the end of the program.
        std::thread::spawn(move || {
            let _turn = TERMINAL.lock().unwrap_or_else(PoisonError::into_inner);
            if reply.is_closed() {
                return; // The run was cancelled before its question came up.
            }
            println!("Allow {} {}? [y/N]", request.tool_name, request.arguments);
            for note in &request.notes {
                println!("The model will also read: {note}");
            }
            let line = stdin().lines().next().and_then(Result::ok);
            let _ = reply.send(line.is_some_and(|line| line.trim() == "y"));
        });
        match answer.await {
            Ok(true) => ApprovalDecision::Approve,
            _ => ApprovalDecision::Deny,
        }
    }
}

#[tokio::main]
async fn main() -> praisonai::Result<()> {
    let mut hooks = HookRegistry::new();
    hooks.add_hook(HookEvent::BeforeTool, |input| {
        if input.tool_args.as_ref().is_some_and(|args| args.to_string().contains("..")) {
            return HookResult::deny("paths must not contain `..`");
        }
        HookResult::allow()
    });

    let agent = Agent::new()
        .tool(DeleteFileTool::new())
        .hooks(Arc::new(hooks))
        .require_approval("delete_file", RiskLevel::High)
        .approver(AskOnTerminal)
        .output_guardrails(GuardrailChain::new().add(LengthGuardrail::new().max(2000)))
        .build()?;
    println!("{}", agent.chat("Clean up /tmp/report.txt").await?);
    Ok(())
}
```

Without an approver, a call that needs approval is denied. With an output check
in place, streamed text arrives in one piece after the check.

## Sessions

```rust,no_run
use praisonai::{Agent, Memory, Session};

#[tokio::main]
async fn main() -> praisonai::Result<()> {
    // Empty if there is no such session yet. Kept in ~/.praisonai/sessions.
    let mut session = Session::load("my-session")?;
    let mut memory = Memory::default_memory();
    session.restore_into(&mut memory).await?;

    let agent = Agent::new().with_memory(memory).build()?;
    println!("{}", agent.chat("What did we talk about?").await?);

    session.sync_history(&agent.history().await?)?;
    Ok(())
}
```

## MCP

Connects over stdio, or Streamable HTTP with `.http(url)`:

```rust,no_run
use praisonai::{Agent, MCP};

#[tokio::main]
async fn main() -> praisonai::Result<()> {
    let mut mcp = MCP::new()
        .name("memory")
        .server("npx", &["-y", "@modelcontextprotocol/server-memory"])
        .build()?;
    mcp.connect().await?;

    let agent = Agent::new().tools(mcp.tools().await?).build()?;
    println!("{}", agent.chat("Remember that I like Rust").await?);
    Ok(())
}
```

A server process gets `PATH`, `HOME` and a few more variables, but not your API
keys or proxy settings. Add what it needs with `TransportConfig::stdio(..).env(..)`
and `.transport(..)`, or pass everything on with `SecurityConfig::allow_env`.

## Several agents

```rust,no_run
use praisonai::{Agent, AgentTeam, Process};

#[tokio::main]
async fn main() -> praisonai::Result<()> {
    let team = AgentTeam::new()
        .agent(Agent::new().name("researcher").instructions("Find facts").build()?)
        .agent(Agent::new().name("writer").instructions("Write clearly").build()?)
        .process(Process::Sequential) // or Parallel, or Hierarchical with .manager(..)
        .build();
    println!("{}", team.start("Write about Rust").await?);
    Ok(())
}
```

`AgentFlow` adds routes, loops and repeats:
[examples/workflow_patterns.rs](https://github.com/MervinPraison/PraisonAI/blob/main/src/praisonai-rust/examples/workflow_patterns.rs).

## CLI

```bash
cargo install praisonai-cli

praisonai-rust "What is 2+2?"        # one prompt
praisonai-rust chat                  # a conversation
praisonai-rust run workflow.yaml     # a workflow
praisonai-rust --output-schema city.json "The largest city of Japan"  # only JSON that matches
praisonai-rust --image photo.jpg "What is this?"     # with a picture
```

`-m/--model` and `-v/--verbose` work before and after a subcommand; the model does
not count for `jobs`, where the request names it. Answers go to
stdout as they arrive; everything else goes to stderr. The exit code is 0 on
success, 1 on failure, 2 for wrong usage and 130 after Ctrl-C. `chat` also reads
from a pipe, one prompt per line, and then exits with 1 if any line got no answer.

`--reasoning-effort high`, `--max-tokens 500` and `--http2` set what `LlmConfig`
sets in code. Without `--model`, the model comes from the PraisonAI config file,
which the Python SDK reads too:

```toml
# ~/.praisonai/config.toml
[defaults]
model = "anthropic/claude-sonnet-5-6"
# base_url = "https://gateway.example.com/v1"   # with its api_key
```

A workflow file:

```yaml
name: Article
process: sequential        # or parallel: steps do not see each other
agents:
  - name: researcher
    role: Research assistant
    instructions: Find accurate information
  - name: writer
    instructions: Write clear, engaging content
    model: gpt-6-luna      # default: --model
steps:                     # each step also gets the output of the one before
  - agent: researcher
    action: Research the Rust borrow checker
  - agent: writer
    action: Write an article based on the research
```

Without `steps`, every agent runs once. `agents` also accepts a Python-style
name-keyed mapping (`agents: { researcher: { role: ... } }`), and
`process: hierarchical` runs through `AgentTeam` when `manager: <agent>` is set.
Unknown keys, agents and process values are errors, as are `tools` (the CLI has
none to offer) and `process: hierarchical` without a `manager`.

## Jobs HTTP client

Use `praisonai::jobs::JobsClient` to submit, list, inspect, wait for, retrieve,
or cancel runs on a running PraisonAI Jobs server.

```rust,no_run
use praisonai::jobs::{JobSubmitRequest, JobsClient};
use std::time::Duration;

#[tokio::main]
async fn main() -> Result<(), praisonai::jobs::JobsError> {
    let key = std::env::var("PRAISONAI_JOBS_API_KEY").ok();
    let jobs = JobsClient::new("http://127.0.0.1:8005", key.as_deref())?;
    let request = JobSubmitRequest::builder("Summarize the report").build();
    let run = jobs.submit(&request, Some("report-summary-42")).await?;
    if let Some(status) = jobs.wait(&run.job_id, Duration::from_secs(60)).await? {
        println!("{:?}", status.status);
    }
    Ok(())
}
```

Pass the server URL with any reverse-proxy path prefix, such as
`https://example.com/praison`. The client appends `/api/v1/runs` and sends the
optional key as bearer authentication. Reuse the same idempotency key when
retrying the same submission. A nonempty header key takes precedence over the
body's `idempotency_key`. Use `list` with `JobListOptions` for pagination and
filtering. Call `status` for a single observation or `wait` to poll until the job
reaches a terminal state. The SDK returns `Ok(None)` when the local wait expires.
Once `wait` has seen the job, it polls on through lost connections, request
timeouts and HTTP 408, 429, 502, 503 and 504 until its deadline.
An early `result` or a late `cancel` returns HTTP 409.
`JobsError::Http` exposes the status, response body, and any `Retry-After`
header. Redirects, and retries of all other calls, are left to the caller. HTTP requests, including
response body reads, time out after 30 seconds by default. SDK callers can set
a custom deadline with `JobsClient::with_request_timeout`. The submission
body's `timeout` controls job execution on the server.

The `jobs` CLI subcommands use `PRAISONAI_JOBS_API_KEY` when set.
To submit, put a JSON body such as `{"prompt":"Summarize the report"}` into
`request.json`.

```shell
praisonai-rust jobs submit request.json --idempotency-key report-summary-42
praisonai-rust jobs list --status queued --page 1
praisonai-rust jobs status run_123
praisonai-rust jobs wait run_123 --timeout 60
praisonai-rust jobs result run_123
praisonai-rust jobs cancel run_123
```

Use `praisonai-rust jobs --base-url <URL> <subcommand>` to select another server.
Set `--request-timeout <SECONDS>` before the Jobs subcommand to change the
30-second HTTP deadline, including the time to receive the response body.
Use a positive integer, for example `praisonai-rust jobs --request-timeout 60 list`.
The submit JSON's `timeout` field controls server-side job execution separately.
Accepted submissions include Location and Retry-After when the server returns them.

`jobs wait` polls the status endpoint, honoring the server's suggested interval
when available. Its local `--timeout` defaults to 60 seconds and covers the entire
wait. It prints the terminal status as JSON and exits successfully for
`succeeded`. A `failed` or `cancelled` status still prints JSON and exits nonzero.
A local timeout exits nonzero with a message on stderr. The remote job continues
independently. Use `jobs result` to fetch the result of a terminal run.

## Crates

| Crate | Description |
|-------|-------------|
| `praisonai` | The library |
| `praisonai-derive` | The `#[tool]` macro, re-exported by `praisonai` |
| `praisonai-cli` | The `praisonai-rust` binary |

## License

MIT
