# PraisonAI benchmark suite

Measures the 21 performance metrics (see [METRICS.md](METRICS.md)) for
PraisonAI and comparable frameworks, in isolated virtual environments,
against a deterministic local mock of the OpenAI API.

- **A** = the published release (`praisonaiagents` / `praisonai` from PyPI)
- **B** = this checkout (`src/praisonai-agents`)
- **C** = future Rust-assisted builds
- Competitors: raw `openai` SDK (the floor), CrewAI, LangChain, LangGraph,
  Agno, OpenAI Agents SDK, Pydantic AI, GraphBit
- Extras: the Rust SDK (`src/praisonai-rust`) and the npm package `praisonai`

## Run

Needs Python 3.10+ to drive it (stdlib only) and [uv](https://docs.astral.sh/uv/)
to fetch Python 3.12. Optional: `cloc`, `node`/`npx` (for #21 and npm),
`cargo` (Rust), `docker` (#17).

```bash
# PR-sized check: A vs B only (~10 min)
python benchmarks/suite/bench.py run --profile quick

# Current status, every framework (~1 h)
python benchmarks/suite/bench.py run --profile standard --out results/today

# Release run: more repeats, rigorous pyperf, container images
python benchmarks/suite/bench.py run --profile full

# A subset
python benchmarks/suite/bench.py run --frameworks praisonaiagents-B,crewai,agno

# Live suite with a real model (tokens and calls counted through the relay)
OPENAI_API_KEY=... python benchmarks/suite/bench.py run --frameworks praisonaiagents-A,openai-direct \
    --live https://api.openai.com/v1 --live-n 5
```

Each run writes `results.json` (raw data, environment, versions, every
sample) and `REPORT.md`.

```bash
python benchmarks/suite/bench.py report results/today/results.json
# A vs B inside one run (what CI does)
python benchmarks/suite/bench.py compare r/results.json r/results.json \
    --baseline-id praisonaiagents-A --candidate-id praisonaiagents-B
# Two runs over time
python benchmarks/suite/bench.py compare old/results.json new/results.json --threshold 10
```

## How it works

| File | Role |
|---|---|
| `bench.py` | Orchestrator: venvs, install/footprint, pyperf startup timing, interleaved workloads, derived metrics |
| `mockllm.py` | Asyncio OpenAI-compatible server: JSON and SSE, tool calls, request/token counters, captured bodies, a proxy sink that counts outbound attempts, optional relay to a real API |
| `worker.py` | Runs inside each framework venv; one workload per process; psutil memory/CPU |
| `adapters/ad_*.py` | Same small interface per framework: `do_import`, `make_agent`, `task`, optional `atask`, `chat`, `multistep`, `multiagent`, `UNSUPPORTED` |
| `report.py` | Markdown report and regression comparison |
| `extras.py`, `rust/praisonai_harness` | Rust and npm targets |
| `frameworks.json` | Pinned versions and import statements |

Workloads (from the plan's protocol): import, init, single-turn, one tool
call, multi-step (3 tasks), multi-agent (3 agents), history growth,
concurrency, soak. A workload a framework cannot do equivalently is
reported as `not_applicable` with a reason, never forced.

Fairness rules: telemetry is disabled for every framework, all outbound
traffic goes to a proxy sink on the mock, workers run from an empty working
directory with stdin closed, and runs are interleaved by round.

## Adding a framework

Add an entry to `frameworks.json` (pinned `install`, `import_pkg`,
`import_agent`, `adapter`) and an adapter in `adapters/`. Point the
framework at `BASE_URL` (set by the worker) and use `model="gpt-4o-mini"`.

## Limits

- Startup and install times on shared CI runners are only comparable within
  one job. Track trends from the scheduled runs, not across machines.
- The Rust harness reads `/proc`, so Rust runtime metrics are Linux-only.
- GraphBit's Python API has no base URL setting, so only its footprint and
  import metrics can be measured offline.
- npm runtime metrics need a TypeScript adapter; footprint and `require`
  time are measured.
