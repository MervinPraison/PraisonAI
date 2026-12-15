# PraisonAI Rust SDK

High-performance, agentic AI framework for Rust.

## Quick Start

```rust
use praisonai::{Agent, tool, Tool};

#[tool(description = "Search the web")]
async fn search(query: String) -> String {
    format!("Results for: {}", query)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let agent = Agent::new()
        .instructions("You are a helpful assistant")
        .tool(SearchTool::new())
        .build()?;
    
    let response = agent.chat("Hello!").await?;
    println!("{}", response);
    Ok(())
}
```

## Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
praisonai = "0.1"
tokio = { version = "1", features = ["full"] }
```

## CLI Usage

```bash
# Install CLI
cargo install praisonai-cli

# Interactive chat
praisonai-rust chat

# Single-shot prompt
praisonai-rust "What is 2+2?"

# Run workflow from YAML
praisonai-rust run agents.yaml
```

## Jobs HTTP client

Use `praisonai::jobs::JobsClient` to submit, list, inspect, wait for, retrieve,
or cancel runs on a running PraisonAI Jobs server.

```rust
use praisonai::jobs::{JobSubmitRequest, JobsClient};

let key = std::env::var("PRAISONAI_JOBS_API_KEY").ok();
let jobs = JobsClient::new("http://127.0.0.1:8005", key.as_deref())?;
let request = JobSubmitRequest::builder("Summarize the report").build();
let run = jobs.submit(&request, Some("report-summary-42")).await?;
if let Some(status) = jobs.wait(&run.job_id, std::time::Duration::from_secs(60)).await? {
    println!("{:?}", status.status);
}
```

Pass the server URL with any reverse-proxy path prefix, such as
`https://example.com/praison`. The client appends `/api/v1/runs` and sends the
optional key as bearer authentication. Reuse the same idempotency key when
retrying the same submission. A nonempty header key takes precedence over the
body's `idempotency_key`. Use `list` with `JobListOptions` for pagination and
filtering. Call `status` for a single observation or `wait` to poll until the job
reaches a terminal state. The SDK returns `Ok(None)` when the local wait expires.
An early `result` or a late `cancel` returns HTTP 409.
`JobsError::Http` exposes the status, response body, and any `Retry-After`
header. Redirects and retries are left to the caller. HTTP requests, including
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

## Features

- **Agent-Centric**: Every design decision centers on Agents
- **OpenAI-compatible LLMs**: OpenAI, Ollama or any OpenAI-compatible gateway, via `base_url` or `OPENAI_BASE_URL` (`OPENAI_API_KEY` must be set; any value works for servers without auth, such as Ollama)
- **Tool System**: `#[tool]` macro for easy tool creation
- **Multi-Agent Workflows**: AgentTeam, AgentFlow patterns
- **Memory**: Conversation history and long-term storage
- **Async-First**: Built on Tokio for high performance

## Crates

| Crate | Description |
|-------|-------------|
| `praisonai` | Core library (Agent, Tools, Workflows) |
| `praisonai-derive` | Proc macros (`#[tool]`) |
| `praisonai-cli` | CLI binary |

## API Parity with Python

```python
# Python
from praisonaiagents import Agent, tool

@tool
def search(query: str) -> str:
    """Search the web."""
    return f"Results for: {query}"

agent = Agent(instructions="Be helpful", tools=[search])
response = agent.start("Hello!")
```

```rust
// Rust
use praisonai::{Agent, tool, Tool};

#[tool(description = "Search the web")]
async fn search(query: String) -> String {
    format!("Results for: {}", query)
}

let agent = Agent::new()
    .instructions("Be helpful")
    .tool(SearchTool::new())
    .build()?;
let response = agent.chat("Hello!").await?;
```

## License

MIT
