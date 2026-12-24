# The 21 metrics: definitions, methods and review

This file maps each metric in *PraisonAI Performance Optimisation* (the
21-metric plan) to how this suite measures it, and records where the method
was tightened after review. Numbering follows that document.

Every value in `results.json` is either **measured** or explicitly
`not_applicable` with a reason. Nothing is estimated silently: when a
fallback is used (for example a character-based token count when the
tiktoken encoding cannot be downloaded) the entry says so.

## Two suites

| Suite | Model | What it isolates | How to run |
|---|---|---|---|
| Mock (default) | `mockllm.py`, deterministic, local | Framework overhead: the model costs ~0 | `bench.py run` |
| Live | Real OpenAI-compatible endpoint, relayed through the mock so requests and tokens are still counted | End-to-end latency, calls and tokens with a real model | `bench.py run --live https://api.openai.com/v1` with `OPENAI_API_KEY` set |

The same adapters and workloads run in both. Output tokens (part of #15)
are only meaningful in the live suite.

## Package and startup

| # | Metric | Method in this suite | Unit |
|---|---|---|---|
| 1 | Mandatory dependencies | `importlib.metadata` in the clean venv: direct requirements of the framework's top-level distributions whose markers are true with no extras. Names are listed. | count |
| 2 | Total installation size | Bytes of the venv after install minus a fresh empty venv (same Python, same pip). Measured before psutil is added for the worker. | bytes |
| 3 | Import time | `pyperf command` of `python -c "<agent API import>"` minus `python -c pass`, in fresh processes. The statement is the one users write (for example `from praisonaiagents import Agent`), not a bare `import pkg` (kept as an extra). `-X importtime` top 20 for attribution. | ms |
| 5 | Agent initialisation | In one process after import: first construction (cold) and the median of 200 more (warm). Fixed config, mock provider. The cold value is the headline. | ms |
| 6 | Wheel download size | Own wheel only, from PyPI JSON metadata (`py3-none-any` or the matching platform wheel); for a local checkout the wheel is built with `pip wheel --no-deps`. Total download including dependencies is an extra. | bytes |
| 7 | Installation time | `pip install` into a fresh venv, wall clock. Uncached uses a new empty `PIP_CACHE_DIR`; cached reuses it in a second fresh venv. uv uncached is an extra. | s |
| 8 | Transitive dependencies | Unique packages reachable from the top-level distributions minus #1 minus the top-level ones. | count |
| 9 | Cold start | `pyperf command` of launching Python, importing and constructing one agent, then `os._exit(0)`. No model call. | ms |
| 17 | Container image size | `python:3.12-slim` + `pip install`, local bytes and gzip-compressed `docker save` bytes, each minus the base image. `full` profile or `--container`. | bytes |
| 18 | Module loading count | `len(sys.modules)` delta in a fresh interpreter after the agent API import, **and** after the first completed task (lazy imports move cost there). | count |

## Runtime and efficiency

All runtime workloads use one mock per target, warm-up runs first, and are
interleaved by round across frameworks so drift on the machine hits all of
them equally.

| # | Metric | Method in this suite | Unit |
|---|---|---|---|
| 4 | Runtime memory | USS (unique set size, via psutil) after warm-up, process plus children. RSS and PSS are recorded too. USS is the primary number because RSS counts shared libraries. | MiB |
| 10 | Execution overhead | Median task latency against the mock **minus** the same task through the raw `openai` SDK (`openai-direct`) in the same run. Also measured at growing history lengths (`x_overhead_vs_history`), because per-call cost grows with history. | ms/task |
| 11 | CPU utilisation | `time.process_time()` plus children's CPU per task, and utilisation as a percentage of one core, during the single-turn workload. | CPU ms/task, % |
| 12 | Peak memory | Maximum of a 20 ms RSS sampler and the kernel high-water mark (`ru_maxrss` / `peak_wset`) across each workload. | MiB |
| 13 | Memory growth | Least-squares slope of RSS and USS over a soak of N tasks after warm-up, with `gc.collect()` before each sample; optional tracemalloc top allocations. | MiB per 1,000 tasks |
| 14 | Concurrent throughput | Successful tasks/s at concurrency 1, 4, 16 and 32 (128 in `full`), one agent per slot, using the framework's async API or threads when it has none. Failures, first errors, p95 and CPU are recorded per level. The mock records its own request rate so a mock bottleneck is visible. | tasks/s |
| 15 | Framework token overhead | Input tokens of the captured requests minus the direct SDK's for the identical task (o200k_base, OpenAI chat formula), for a plain and a tool task. Measured from an empty folder, and separately from a folder containing an `AGENTS.md` (some frameworks load it automatically). | tokens/task |
| 16 | API call overhead | Requests reaching the mock per successful task, per workload. Retries show up as extra requests. | calls |

## Opt-in scenarios

The workloads above all set `OPENAI_BASE_URL` to a plain-http address. That is one route
of several, so these cover the others. They run only with `--profile scenarios` or
`--workloads`, and never change the 21 metrics.

| Workload | Method |
|---|---|
| `first_task_https` | First task after process start, custom address over TLS. |
| `first_task_stock`, `single_stock` | Only `OPENAI_API_KEY` is set. `api.openai.com` resolves to the mock, over real TLS; the test CA is added to whatever the program trusts, so no variable a framework routes by is set. |
| `first_tool` | Process start to the first task that calls one tool. |
| `many_async`, `many_threads` | 10, 100 and 500 agents started at the same moment, one task each, 200 ms model time (`--many-levels`, `--delay-ms`). |
| `many_parallel` | One `parallel()` workflow step with 5 and 20 agents as its branches, default settings. |
| `many_tools` | 50 agents, each calling a sync tool that takes 200 ms. |
| `cli_oneshot`, `cli_oneshot_stock` | `praisonai "say hi"` in a pseudo-terminal: time until the answer is on screen, and until the process exits. One untimed run first. |

- **Environment**: the machine's proxy, CA and other `OPENAI_*` variables are removed, and other hosts
  are refused by name and listed. The core workloads catch outbound calls with proxy variables instead;
  those make the openai SDK build extra TLS contexts per client, which more than doubled `many_threads`.
- **Ideal** is the configured model and tool time alone (model + tool + model for `many_tools`).
  It leaves out the mock's own work, so compare with `openai-direct`, which runs the first two as well.
- **Every reply is matched to its request**: prompts carry `ID<x>`, the mock answers `ACK[x]`. In
  `many_parallel` each branch must return its own marker and the workflow input's.
- **Tools must really run**: in `first_tool` and `many_tools` a task counts as wrong unless the mock
  got that task's tool answer back exactly once, so a target that drops its tools never looks fast.
- **Endpoint and client** come from the requests the mock received, not from the framework.
- A workload a target can't run is `n/a` with a reason.

## Supporting indicators (not speed)

| # | Metric | Method in this suite | Unit |
|---|---|---|---|
| 19 | Dependency vulnerabilities | `pip-audit` on the frozen environment; severity looked up per advisory on OSV (pip-audit itself reports none). `npm audit` and `cargo audit` for the other targets. | count by severity |
| 20 | Lines of code | `cloc` over the framework's installed `.py` files, excluding tests; builtin counter when cloc is missing (marked). | lines |
| 21 | Code duplication | `jscpd` 5.4.3, min 70 tokens and 6 lines, same settings for every framework. | % |

## Review of the 21 metrics

The set is good and all 21 stay. The changes below make some of them
harder to game and closer to what users feel.

**Added**

- *Process start to first completed task* (`x_first_task_cold_ms`).
  Lazy imports make #3 and #9 look small while the cost moves to the first
  call (`import openai` alone is ~650 ms). The plan itself says "avoid
  optimisations that merely move cost to first execution"; this metric
  enforces that.
- *Task success rate and p95/p99 latency* on every runtime workload, as the
  protocol section asks for.
- *Outbound connection attempts*: every target runs with its HTTP(S) proxy
  pointed at the mock, which refuses and counts them. A benchmark that phones
  home is not measuring the framework alone.

**Method changes**

- #3 measures the agent API import, not `import pkg`. A bare import is
  meaningless for namespace and lazy packages (`import langgraph` takes under
  a millisecond and loads nothing useful).
- #4 uses USS as the headline; RSS overcounts shared libraries and PSS is
  Linux-only.
- #10 is relative to the direct SDK in the same run, and is also reported
  against history length.
- #18 is also counted after the first task.
- #15 controls the working directory, because a framework that auto-loads
  `AGENTS.md` adds tokens that depend on where it runs.

**Indicators, not speed**: #1, #6, #8, #20 and #21 are footprint numbers.
They are reported, but improvements to them only matter when they show up in
#2, #3, #7, #9 or #17.

## Regression policy

Shared machines (CI runners especially) vary 1.5-5% in wall-clock time, and
only comparisons inside one run are trustworthy, so:

- The benchmark is run on demand (locally, or the manual GitHub workflow), never
  automatically. The quick profile measures the release (A), the change (B) and
  A again (A/A) in one run, interleaved.
- Counts (#2, #15, #16, #17, #18, #19) flag any worsening (sizes allow 1%).
  Indicators (#1, #6, #8, #20, #21) are reported as changes only.
- Timing and memory are judged on raw samples: Mann-Whitney U (p < 0.01) plus a
  bootstrap 95% confidence interval, and the change must exceed the noise floor
  (2x the A/A difference, minimum 3%). Too few samples is reported as
  inconclusive.
- `compare --fail` exits non-zero on a regression, for anyone who wants to gate
  on it; by default it only reports.
- Task correctness must not drop.

## Sources

- pyperf, tuning and process isolation: https://pyperf.readthedocs.io/en/latest/system.html
- psutil, USS vs RSS/PSS: https://psutil.readthedocs.io/en/latest/#psutil.Process.memory_full_info
- Benchmarking on GitHub Actions, relative and interleaved: https://labs.quansight.org/blog/2021/08/github-actions-benchmarks
- CI noise and instruction counts: https://pythonspeed.com/articles/consistent-benchmarking-in-ci/
- OpenAI token counting for chat messages: https://cookbook.openai.com/examples/how_to_count_tokens_with_tiktoken
- OpenTelemetry GenAI token usage semantics: https://opentelemetry.io/docs/specs/semconv/gen-ai/
