# PraisonAI benchmark suite

Measures the 21 performance metrics (see [METRICS.md](METRICS.md)) for
PraisonAI and comparable frameworks, in isolated virtual environments,
against a deterministic local mock of the OpenAI API.

- **A** = the published release (`praisonaiagents` / `praisonai` from PyPI)
- **B** = this checkout (`src/praisonai-agents`)
- **C** = future Rust-assisted builds
- Reference floor: the raw `openai` SDK (no framework), always measured
- Also PraisonAI's Rust SDK (`src/praisonai-rust`) and the npm package `praisonai`
- Optional comparison (`--competitors`): other agent frameworks listed in
  `competitors.json`. Off by default.

## Run

Needs Python 3.10+ to drive it (stdlib only) and [uv](https://docs.astral.sh/uv/)
to fetch Python 3.12. Optional: `cloc`, `node`/`npx` (for #21 and npm),
`cargo` (Rust), `docker` (#17).

```bash
# Before/after check: A vs B, plus an A/A noise repeat (~15 min)
python src/praisonai/benchmarks/suite/bench.py run --profile quick

# Current status of every PraisonAI target: Python, wrapper, npm, Rust (~45 min)
python src/praisonai/benchmarks/suite/bench.py run --profile standard --out results/today

# The same, compared with the other frameworks in competitors.json (~1.5 h)
python src/praisonai/benchmarks/suite/bench.py run --profile standard --competitors

# Release run: more repeats, rigorous pyperf, container images
python src/praisonai/benchmarks/suite/bench.py run --profile full

# Fast path: C (same checkout, PRAISONAI_NATIVE=0, openai SDK) vs B (the default), C/C noise repeat.
# C runs only when named; a B run that imports the openai SDK is flagged in the compare.
# PRAISONAI_NATIVE* set in your shell is ignored: only a target's own env (C) turns the path off.
python src/praisonai/benchmarks/suite/bench.py run --profile native --out results/native
python src/praisonai/benchmarks/suite/bench.py compare results/native/results.json results/native/results.json \
    --baseline-id praisonaiagents-C --candidate-id praisonaiagents-B

# How people really run it (opt-in): only OPENAI_API_KEY set, https, first tool task,
# many agents at once, the one-shot command. B, C and their command lines (~30 min)
python src/praisonai/benchmarks/suite/bench.py run --profile scenarios --out results/scenarios

# This checkout and another one (e.g. a PR) in the same run: adds praisonaiagents-B@pr
python src/praisonai/benchmarks/suite/bench.py run --profile scenarios --frameworks praisonaiagents-B \
    --checkout pr=../PraisonAI-pr --wheels ~/.cache/praison-bench-wheels

# Only some workloads, more agents, a slower model
python src/praisonai/benchmarks/suite/bench.py run --profile scenarios --workloads many_async,many_threads \
    --many-levels 10,1000 --delay-ms 500 --repeats 5

# A subset (naming an id from competitors.json includes it)
python src/praisonai/benchmarks/suite/bench.py run --frameworks praisonaiagents-B,openai-direct

# Live suite with a real model (tokens and calls counted through the relay)
OPENAI_API_KEY=... python src/praisonai/benchmarks/suite/bench.py run --frameworks praisonaiagents-A,openai-direct \
    --live https://api.openai.com/v1 --live-n 5
```

Each run writes `results.json` (raw data, environment, versions, every
sample) and `REPORT.md`.

```bash
python src/praisonai/benchmarks/suite/bench.py report results/today/results.json
# A vs B inside one run
python src/praisonai/benchmarks/suite/bench.py compare r/results.json r/results.json \
    --baseline-id praisonaiagents-A --candidate-id praisonaiagents-B
# Two runs over time
python src/praisonai/benchmarks/suite/bench.py compare old/results.json new/results.json --threshold 10
```

## Checking whether an optimisation worked

The reliable way is to measure the release (A) and your change (B) **in the same
run**, on the same machine, interleaved, then let `compare` decide:

```bash
python src/praisonai/benchmarks/suite/bench.py run --profile quick --out results/my-change
python src/praisonai/benchmarks/suite/bench.py compare results/my-change/results.json results/my-change/results.json \
    --baseline-id praisonaiagents-A --candidate-id praisonaiagents-B
```

Nothing runs automatically. To run on GitHub instead of locally, start the
**Benchmark Suite (21 metrics)** workflow from the Actions tab (pick a profile
and a runner); it uploads the results and puts the comparison in the job summary.

How `compare` decides, metric by metric:

- **Counts** (install size, tokens, API calls, modules, vulnerabilities) are
  exact: any worsening is `REGRESSED` (install and image size allow 1%).
  Footprint indicators (#1, #6, #8, #20, #21) are shown as `changed`, never as
  a regression on their own.
- **Timing and memory** keep their raw samples (every task latency, every pyperf
  value, every process). A change counts only if it is statistically real
  (Mann-Whitney U, p < 0.01, and the bootstrap 95% confidence interval of the
  difference excludes zero) **and** bigger than the noise floor.
- **Noise floor**: the quick profile measures A twice (an A/A repeat). Twice the
  A/A difference, or 3% if larger (`--min-effect`), is the smallest change
  called real. Anything smaller is `real but negligible` or `no detectable change`.
- **Too few samples** to ever reach significance is reported as `inconclusive`,
  not as "no change".
- Comparing two separate runs works too, but `compare` warns when the machine,
  Python or profile differ, because then timing differences may be the machine.

Noise controls built in: every target runs in its own clean venv and fresh
processes; startup timing (pyperf) and workloads are interleaved across targets
in rounds; warm-up runs precede steady-state measurement; telemetry is off and
outbound traffic is sunk; the working directory is empty; `PYTHONHASHSEED` is
fixed; the checkout is built into a wheel so it installs exactly like a release.
Results record commit, versions of every package, tool versions, CPU, governor
and system load at start and end, and the report warns when any of these make
timing less trustworthy.

For the lowest noise on your own machine: close other programs, plug in a
laptop, and on Linux run `sudo python -m pyperf system tune` first.

## How it works

| File | Role |
|---|---|
| `bench.py` | Orchestrator: venvs, install/footprint, pyperf startup timing, interleaved workloads, derived metrics |
| `mockllm.py` | Asyncio OpenAI-compatible server: JSON and SSE, tool calls, request/token counters, captured bodies, a proxy sink that counts outbound attempts, optional relay to a real API |
| `worker.py` | Runs inside each framework venv; one workload per process; psutil memory/CPU |
| `adapters/ad_*.py` | Same small interface per framework: `do_import`, `make_agent`, `task`, optional `atask`, `chat`, `multistep`, `multiagent`, `UNSUPPORTED` |
| `scenarios.py`, `helpers/localroute/` | Opt-in scenarios (see METRICS.md); local https and `api.openai.com` for unmodified programs |
| `report.py` | Markdown report and regression comparison |
| `node/worker.cjs`, `node/adapters/` | The Node twin of `worker.py` for the npm SDK, with the raw `openai` npm SDK as its floor |
| `extras.py`, `rust/praisonai_harness` | Rust target and npm install/footprint |
| `frameworks.json` | PraisonAI targets and the raw-SDK reference: pinned versions and import statements |
| `competitors.json` | Other frameworks, used only with `--competitors` |

Workloads (from the plan's protocol): import, init, single-turn, one tool
call, multi-step (3 tasks), multi-agent (3 agents), history growth,
concurrency, soak. A workload a framework cannot do equivalently is
reported as `not_applicable` with a reason, never forced.

Fairness rules: telemetry is disabled for every framework, all outbound
traffic goes to a proxy sink on the mock, workers run from an empty working
directory with stdin closed, and runs are interleaved by round.

## Comparing with other frameworks

Comparisons are opt-in and kept apart from the PraisonAI targets. Every
framework gets the same treatment: a pinned version, the install that gives it
OpenAI support, the way its own docs build an agent, the same mock model, the
same workloads and the same statistics. A result describes one version on one
machine, not the project as a whole. If an adapter does not reflect how a
framework is meant to be used, fix the adapter rather than the numbers.

## Adding a framework

Add an entry to `frameworks.json` (or `competitors.json` for another project) (pinned `install`, `import_pkg`,
`import_agent`, `adapter`) and an adapter in `adapters/`. Point the
framework at `BASE_URL` (set by the worker) and use `model="gpt-4o-mini"`.

## Limits

- The scenarios were checked on Linux only. The command line needs a pseudo-terminal, and
  the local `api.openai.com` a POSIX event loop; on Windows both are `n/a`. On macOS the
  https and `api.openai.com` scenarios are `n/a`: the SDK does not load the test certificate there.
- Startup and install times on shared CI runners are only comparable within
  one job. Compare A and B inside one run, not runs from different machines.
- The Rust harness reads `/proc`, so Rust runtime metrics are Linux-only.
- GraphBit's Python API has no base URL setting, so only its footprint and
  import metrics can be measured offline.
- npm lines of code and duplication are measured on this checkout's
  TypeScript source, because the published package ships compiled JavaScript.
