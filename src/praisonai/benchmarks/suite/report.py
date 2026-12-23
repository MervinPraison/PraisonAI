"""Render results.json as Markdown, and compare two runs for regressions."""

from __future__ import annotations

import json

METRICS = [
    # (key, number, name, unit/format, lower_is_better, deterministic)
    ("m01_mandatory_dependencies", 1, "Mandatory dependencies", "count", True, True),
    ("m02_install_size_bytes", 2, "Total installation size", "MB", True, True),
    ("m03_import_time_ms", 3, "Import time (agent API)", "ms", True, False),
    ("m04_runtime_memory_mib", 4, "Runtime memory (USS, steady state)", "MiB", True, False),
    ("m05_agent_init_ms", 5, "Agent initialisation (first agent)", "ms", True, False),
    ("m06_wheel_download_bytes", 6, "Wheel download size (own wheel)", "MB", True, True),
    ("m07_install_time_uncached_s", 7, "Installation time, uncached (pip)", "s", True, False),
    ("m07_install_time_cached_s", 7, "Installation time, cached (pip)", "s", True, False),
    ("m08_transitive_dependencies", 8, "Transitive dependencies", "count", True, True),
    ("m09_cold_start_ms", 9, "Cold start (launch to agent ready)", "ms", True, False),
    ("m10_execution_overhead_ms", 10, "Execution overhead vs direct SDK", "ms/task", True, False),
    ("m11_cpu_seconds_per_task", 11, "CPU per task", "ms CPU", True, False),
    ("m12_peak_memory_mib", 12, "Peak memory (RSS)", "MiB", True, False),
    ("m13_memory_growth_mib_per_1000", 13, "Memory growth", "MiB/1k tasks", True, False),
    ("m14_throughput_tasks_per_s", 14, "Concurrent throughput", "tasks/s", False, False),
    ("m15_token_overhead_tokens", 15, "Framework token overhead", "tokens/task", True, True),
    ("m16_api_calls_per_task", 16, "API calls per successful task", "calls", True, True),
    ("m17_container_image_bytes", 17, "Container image size (over base)", "MB", True, True),
    ("m18_modules_loaded", 18, "Modules loaded by import", "count", True, True),
    ("m19_dependency_vulnerabilities", 19, "Dependency vulnerabilities", "count", True, True),
    ("m20_lines_of_code", 20, "Lines of code", "lines", True, True),
    ("m21_code_duplication_pct", 21, "Code duplication", "%", True, True),
]

EXTRAS = [
    ("x_first_task_cold_ms", "Process start to first completed task (added)", "ms"),
    ("x_import_pkg_ms", "Import time of the bare top-level package", "ms"),
    ("x_token_overhead_tool_tokens", "Token overhead, tool task", "tokens/task"),
    ("x_api_calls_per_tool_task", "API calls per successful tool task", "calls"),
    ("x_token_overhead_in_project_dir", "Token overhead when run from a folder with AGENTS.md", "tokens/task"),
    ("x_total_download_bytes", "Total download incl. dependencies", "MB"),
    ("x_source_archive_bytes", "Source archive size", "MB"),
    ("x_install_time_uv_uncached_s", "Installation time, uncached (uv)", "s"),
    ("x_cli_version_ms", "CLI `--version`", "ms"),
    ("x_cli_help_ms", "CLI `--help`", "ms"),
]


# Opt-in scenarios (scenarios.py): how people really run it. Values and samples are ms.
SCENARIO_ROWS = [
    ("x_first_task_https_ms", "First task after process start, custom https address"),
    ("x_first_task_stock_ms", "First task after process start, only OPENAI_API_KEY set"),
    ("x_task_stock_ms", "Task time, only OPENAI_API_KEY set"),
    ("x_first_tool_task_cold_ms", "First tool task after process start"),
    ("x_cli_answer_ms", "One-shot command: answer shown"),
    ("x_cli_exit_ms", "One-shot command: process exits"),
    ("x_cli_answer_stock_ms", "One-shot command, only OPENAI_API_KEY set: answer shown"),
    ("x_cli_exit_stock_ms", "One-shot command, only OPENAI_API_KEY set: process exits"),
]
MANY_ROWS = [
    ("x_many_async_ms", "Agents at once, one event loop"),
    ("x_many_threads_ms", "Agents at once, one thread each"),
    ("x_many_parallel_ms", "Branches of one parallel() workflow step"),
    ("x_many_tools_ms", "Agents at once, each with a slow sync tool"),
]


def _fmt(value, unit: str) -> str:
    if value is None:
        return "–"
    if isinstance(value, dict):  # throughput by concurrency
        return " / ".join(f"{v:,.0f}" for v in value.values())
    if unit == "MB":
        return f"{value / 1e6:,.2f}"
    if unit == "ms CPU":
        return f"{value * 1e3:,.2f}"
    if isinstance(value, float):
        return f"{value:,.2f}" if abs(value) < 100 else f"{value:,.0f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def _cell(fw: dict, key: str, unit: str) -> str:
    m = fw.get("metrics", {}).get(key)
    if m is None:
        return "not run"
    if m.get("value") is None:
        st = m.get("status") or "–"
        return "n/a" if st.startswith("n/a") else st[:40]
    text = _fmt(m["value"], unit)
    if "estimate" in json.dumps([m.get("detail", ""), m.get("method", "")]):
        text += " (est.)"  # e.g. chars/4 when the tiktoken encoding is unavailable
    if m.get("note_local"):
        text += " †"
    return text


def _spread(xs: list) -> str:
    return f" [{_fmt(float(min(xs)), 'ms')}-{_fmt(float(max(xs)), 'ms')}]" if len(xs) > 1 else ""


def _bad(m: dict, level: str) -> str:
    """What the timing beside it leaves unsaid: wrong or failed replies, and runs left out of the median."""
    bad, failed = (m.get("bad_replies") or {}).get(level), m.get("failed_runs")
    return (f" · **{bad} wrong or failed**" if bad else "") + (f" · **{failed} failed runs left out**" if failed else "")


def _scenarios(fws: dict) -> list[str]:
    """The opt-in scenario tables; empty when none ran (every older results file)."""
    ids = [i for i in fws if any(k in fws[i].get("metrics", {}) for k, _ in SCENARIO_ROWS + MANY_ROWS)]
    if not ids:
        return []
    get = lambda i, k: fws[i].get("metrics", {}).get(k)  # noqa: E731
    head = " | ".join(fws[i]["label"] for i in ids)
    L = ["## How people really run it (opt-in scenarios)\n", "Median ms [min-max] over fresh processes.\n",
         f"| Scenario | {head} |", "|" + "---|" * (1 + len(ids))]
    for key, name in SCENARIO_ROWS:
        ms = [get(i, key) for i in ids]
        if any(ms):
            L.append(f"| {name} | " + " | ".join(
                "not run" if not m else _cell(fws[i], key, "ms") + _spread(m.get("samples") or []) + _bad(m, "all")
                for i, m in zip(ids, ms)) + " |")
    L.append("")
    rows = []
    for key, name in MANY_ROWS:
        for n in dict.fromkeys(n for i in ids for n in ((get(i, key) or {}).get("value") or {})):
            cells = []
            for i in ids:
                m = get(i, key) or {}
                v = (m.get("value") or {}).get(n)
                if v is None:
                    cells.append("n/a" if (m.get("status") or "").startswith("n/a") else m.get("status", "not run")[:40])
                    continue
                times = f" · {v / m['ideal_ms']:.1f}x ideal" if m["ideal_ms"] else ""
                cells.append(f"{v:,.0f}{_spread(m['samples'][n])}{times}" + _bad(m, n))
            ideal = next(m["ideal_ms"] for m in (get(i, key) or {} for i in ids) if m.get("value"))
            rows.append(f"| {name} | {n} | {ideal:,.0f} | " + " | ".join(cells) + " |")
    if rows:
        L += ["### Many agents at once: wall time for all of them (ms)\n",
              "Ideal is the configured model and tool time alone. Every reply is matched to its request; "
              "`wrong or failed` is the worst run.\n",
              f"| Scenario | N | Ideal | {head} |", "|" + "---|" * (3 + len(ids)), *rows, ""]
    used = []
    counts = lambda d: ", ".join(f"{k} ×{n}" for k, n in d.items())  # noqa: E731
    for key, name in SCENARIO_ROWS + MANY_ROWS:
        for i in ids:
            s = (get(i, key) or {}).get("served")
            if s and "_exit" not in key:
                used.append(f"| {name} | {fws[i]['label']} | {counts(s['endpoints'])} | {counts(s['clients'])} | "
                         f"{', '.join(s['loaded']) or '–'} | {', '.join(s.get('blocked') or []) or '–'} |")
    if used:
        L += ["### Which endpoint and client were really used\n",
              "Counted by the mock server over all runs of the scenario.\n",
              "| Scenario | Target | Endpoint | Client (User-Agent) | HTTP libraries imported | Other hosts refused |",
              "|---|---|---|---|---|---|", *used]
    na = [f"- {fws[i]['label']}: {name}: {m['status']}" for key, name in SCENARIO_ROWS + MANY_ROWS for i in ids
          if (m := get(i, key)) and m.get("value") is None and m.get("status")]
    return L + ["", *(["Not measured:\n", *na, ""] if na else [])]


def render(res: dict) -> str:
    meta = res["meta"]
    fws = res["frameworks"]
    ids = list(fws)
    L = []
    L.append("# PraisonAI benchmark results\n")
    L.append(f"Run {meta.get('timestamp_utc')} · profile `{meta.get('profile')}` · "
             f"commit `{(meta.get('git_sha') or '')[:10]}`{' (dirty)' if meta.get('git_dirty') else ''} · "
             f"{'LIVE model' if meta.get('live') else 'mock LLM (framework overhead only)'}\n")
    L.append(f"Machine: {meta.get('platform')} · {meta.get('cpu_model', meta.get('processor'))} · "
             f"{meta.get('cpu_count')} CPUs · Python {str(meta.get('benchmark_python_version', '')).split()[0]}\n")
    L.append("Every value is measured on this machine in this run. Medians across fresh processes unless "
             "stated; `n/a` means the framework cannot run that workload as specified (reason in results.json).\n")
    for w in meta.get("warnings") or []:
        L.append(f"> Environment warning: {w}\n")
    L.append("## The 21 metrics\n")
    head = "| # | Metric | Unit | " + " | ".join(fws[i]["label"] for i in ids) + " |"
    L.append(head)
    L.append("|" + "---|" * (3 + len(ids)))
    for key, num, name, unit, _, _ in METRICS:
        L.append(f"| {num} | {name} | {unit} | " + " | ".join(_cell(fws[i], key, unit) for i in ids) + " |")
    L.append("")
    conc = next((fws[i]["metrics"].get("m14_throughput_tasks_per_s") for i in ids
                 if (fws[i]["metrics"].get("m14_throughput_tasks_per_s") or {}).get("value")), None)
    if conc:
        L.append(f"Throughput cells list tasks/s at concurrency {' / '.join(conc['value'].keys())}.\n")
    L.append("`(est.)` marks a token count estimated as characters / 4 because the tokenizer could not be "
             "downloaded. `†` marks a vulnerability count where pip-audit skipped a package it could not look "
             "up (a local checkout), so only its dependencies were audited.\n")
    L.append("## Added measurements\n")
    L.append("| Measurement | Unit | " + " | ".join(fws[i]["label"] for i in ids) + " |")
    L.append("|" + "---|" * (2 + len(ids)))
    for key, name, unit in EXTRAS:
        if any(key in fws[i].get("metrics", {}) for i in ids):
            L.append(f"| {name} | {unit} | " + " | ".join(_cell(fws[i], key, unit) for i in ids) + " |")
    L.append("")
    L.extend(_scenarios(fws))
    noise = res.get("noise") or {}
    for base_id, aa in noise.items():
        base = fws.get(base_id)
        if not base:
            continue
        L.append(f"## Run-to-run noise (A/A: {base['label']} measured twice)\n")
        L.append("The same package installed and measured twice in this run. Any difference is noise; "
                 "`bench.py compare` treats twice this difference (or 3%, if larger) as the smallest real change.\n")
        L.append("| # | Metric | First | Repeat | Difference |")
        L.append("|---|---|---|---|---|")
        for key, num, name, unit, _, determ in METRICS:
            if determ:
                continue
            x, y = _num(base["metrics"].get(key)), _num(aa["metrics"].get(key))
            if x is None or y is None:
                continue
            d = f"{100 * (y - x) / x:+.1f}%" if x else "–"
            L.append(f"| {num} | {name} | {_fmt(x, unit)} | {_fmt(y, unit)} | {d} |")
        L.append("")
    L.append("## Workload detail (median ms per task, requests per task, success rate)\n")
    L.append("| Framework | Single | Tool | Multi-step | Multi-agent |")
    L.append("|---|---|---|---|---|")
    for i in ids:
        tasks = fws[i].get("tasks") or {}
        cells = []
        for wl in ("single", "tool", "multistep", "multiagent"):
            t = tasks.get(wl) or {}
            if "task_ms_median" in t:
                mode = "" if t.get("mode", "native") == "native" else f" ({t['mode']})"
                cells.append(f"{t['task_ms_median']:.2f} ms · {t['requests_per_task']:.1f} req · "
                             f"{100 * t['success_rate']:.0f}%{mode}")
            else:
                cells.append(str(t.get("status", "–"))[:60])
        L.append(f"| {fws[i]['label']} | " + " | ".join(cells) + " |")
    L.append("")
    hist = [(i, fws[i]["metrics"].get("x_overhead_vs_history", {}).get("value")) for i in ids]
    if any(v for _, v in hist):
        L.append("## Per-turn cost as one conversation grows (median ms per turn)\n")
        points = next(v for _, v in hist if v)
        L.append("| Framework | " + " | ".join(f"{p[0]} msgs" for p in points) + " |")
        L.append("|---|" + "---|" * len(points))
        for i, v in hist:
            if v:
                L.append(f"| {fws[i]['label']} | " + " | ".join(f"{p[1]:.2f}" for p in v) + " |")
        L.append("")
    L.append("## Notes per framework\n")
    for i in ids:
        f = fws[i]
        bits = []
        if f.get("versions"):
            bits.append("versions " + ", ".join(f"{k} {v}" for k, v in f["versions"].items()))
        if f.get("outbound_attempts"):
            bits.append("outbound connection attempts blocked during the run: " +
                        ", ".join(f"{h} ×{n}" for h, n in f["outbound_attempts"].items()))
        vul = f.get("metrics", {}).get("m19_dependency_vulnerabilities", {})
        if vul.get("findings"):
            bits.append("advisories: " + ", ".join(f"{x['package']} {x['version']} {x['id']} ({x['severity']})"
                                                   for x in vul["findings"][:8]))
        top = (f.get("import_attribution_top") or [])[:3]
        if top:
            bits.append("slowest imports: " + ", ".join(f"{x['module']} {x['cumulative_us'] / 1000:.0f} ms" for x in top))
        for e in f.get("errors", [])[:3]:
            bits.append(f"error in {e['where']}: {e['error'].splitlines()[0][:160]}")
        if bits:
            L.append(f"- **{f['label']}**: " + "; ".join(bits))
    L.append("")
    return "\n".join(L)


def _metric(fw: dict, key: str):
    """A metric from a results file; tool-task rows fall back to where files before they existed kept them."""
    ms = fw.get("metrics") or {}
    if ms.get(key) is not None:
        return ms[key]
    if key == "x_token_overhead_tool_tokens":
        v = ((((ms.get("m15_token_overhead_tokens") or {}).get("detail") or {}).get("tool")) or {}).get("overhead_tokens")
    elif key == "x_api_calls_per_tool_task":
        v = (((ms.get("m16_api_calls_per_task") or {}).get("observed")) or {}).get("tool")
    else:
        return None
    return {"value": v} if v is not None else None


def _num(m):
    if not m:
        return None
    v = m.get("value")
    if isinstance(v, dict):
        try:
            return min(float(x) for x in v.values())  # throughput: worst level (compare() checks each level)
        except ValueError:
            return None
    return v if isinstance(v, (int, float)) else None


# ---------------------------------------------------------------- statistics
#
# A before/after verdict needs more than a percentage: two runs of the same code
# differ too. For every timing or memory metric we keep the raw samples behind
# it, then ask (1) is the difference statistically real (Mann-Whitney U test and
# a bootstrap confidence interval of the difference in medians), and (2) is it
# bigger than the noise floor (an A/A repeat of the baseline in the same run, or
# a minimum effect size). Only a change that passes both is called improved or
# regressed. Counts (dependencies, sizes, tokens, calls, modules) are exact and
# compared directly.

MIN_SAMPLES = 3
# Footprint indicators (#1, #6, #8, #20, #21): reported, never a regression by themselves.
INDICATORS = {"m01_mandatory_dependencies", "m06_wheel_download_bytes", "m08_transitive_dependencies",
              "m20_lines_of_code", "m21_code_duplication_pct"}
ALPHA = 0.01


def _samples(fw: dict, key: str, level=None):
    """(samples, offset): metric value ~= median(samples) - offset. None if not kept."""
    m = (fw.get("metrics") or {}).get(key) or {}
    wl = fw.get("workloads") or {}
    if key == "m14_throughput_tasks_per_s":  # enough repeats (--sweep-rounds) to test; else the threshold rule
        xs = [x["tasks_per_s"] for r in wl.get("concurrent", []) if r.get("status") == "ok"
              for x in r["levels"] if str(x["concurrency"]) == level]
        return (xs, 0) if len(xs) >= 5 else (None, 0)
    if key in {k for k, _ in SCENARIO_ROWS + MANY_ROWS} and "samples" in m:
        # kept with the metric, by level for the many-agent ones
        xs = m["samples"].get(level) if isinstance(m["samples"], dict) else m["samples"]
        return (xs, 0) if xs else (None, 0)
    okr = lambda name: [r for r in wl.get(name, []) if r.get("status") == "ok"]  # noqa: E731
    if key in ("m03_import_time_ms", "x_import_pkg_ms", "m09_cold_start_ms"):
        raw = (m.get("raw") or {}).get("samples")
        base = (m.get("interpreter_startup") or {}).get("median", 0) if key == "m03_import_time_ms" else 0
        if key == "x_import_pkg_ms":
            base = ((fw["metrics"].get("m03_import_time_ms") or {}).get("interpreter_startup") or {}).get("median", 0)
        return (raw, base) if raw else (None, 0)
    if key == "m10_execution_overhead_ms":
        # Tasks within a worker share its runtime state. Compare one median per
        # worker round, which is also the basis for the reported overhead.
        xs = [r["task_ms"]["median"] for r in okr("single")]
        return (xs, m.get("direct_sdk_task_ms") or 0) if xs else (None, 0)
    if key == "x_first_task_cold_ms":
        xs = [r["ready_to_done_ms_since_interpreter_start"] for r in okr("first_task")]
        return (xs, 0) if xs else (None, 0)
    if key == "m05_agent_init_ms":
        xs = [r["cold_init_ms"] for r in okr("init")]
        return (xs, 0) if xs else (None, 0)
    if key == "m11_cpu_seconds_per_task":
        xs = [r["cpu_s_per_task"] for r in okr("single")]
        return (xs, 0) if xs else (None, 0)
    if key == "m04_runtime_memory_mib":
        xs = [r["memory_after_warmup"].get("uss_mib", r["memory_after_warmup"].get("rss_mib")) for r in okr("single")]
        return (xs, 0) if xs else (None, 0)
    if key == "m12_peak_memory_mib":
        # Same measurements as the headline value: for each process round, the
        # max over the four task workloads of the kernel peak and the sampled
        # peak including child processes.
        # Failed rounds stay as placeholders so round i of each workload lines up.
        per = [[max(r.get("peak_rss_kernel_mib") or 0, r.get("peak_rss_sampled_mib") or 0)
                if r.get("status") == "ok" else None for r in wl.get(w, [])]
               for w in ("single", "tool", "multistep", "multiagent") if okr(w)]
        from itertools import zip_longest
        cols = [[v for v in col if v is not None] for col in zip_longest(*per)]
        xs = [max(col) for col in cols if col]
        return (xs, 0) if xs else (None, 0)
    if key in ("m07_install_time_uncached_s", "m07_install_time_cached_s", "x_install_time_uv_uncached_s"):
        xs = (m.get("runs") or {}).get("samples")
        if not xs and isinstance(m.get("value"), (int, float)):
            xs = [m["value"]]  # a single timing: reported as inconclusive, never judged by threshold
        return (xs, 0) if xs else (None, 0)
    return None, 0


def _median(v):
    v = sorted(v)
    n = len(v)
    return (v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2) if n else None


def mann_whitney_p(a: list, b: list) -> float:
    """Two-sided Mann-Whitney U p-value (normal approximation with tie correction)."""
    import math
    n1, n2 = len(a), len(b)
    allv = sorted([(x, 0) for x in a] + [(x, 1) for x in b])
    ranks, i, ties = [0.0] * len(allv), 0, 0.0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        t = j - i + 1
        ties += t ** 3 - t
        i = j + 1
    r1 = sum(r for r, (_, g) in zip(ranks, allv) if g == 0)
    u = r1 - n1 * (n1 + 1) / 2
    n = n1 + n2
    if ties == 0 and n <= 60:
        # Exact two-sided p for small samples without ties (the normal
        # approximation is too conservative there: 5 vs 5 fully separated
        # gives 0.012 instead of the exact 2/252 = 0.0079).
        return _mw_exact_p(n1, n2, u)
    sigma2 = n1 * n2 / 12 * ((n + 1) - ties / (n * (n - 1)))
    if sigma2 <= 0:
        return 1.0
    z = (abs(u - n1 * n2 / 2) - 0.5) / math.sqrt(sigma2)
    return max(0.0, min(1.0, math.erfc(max(z, 0) / math.sqrt(2))))


def _mw_exact_p(n1: int, n2: int, u: float) -> float:
    """Exact two-sided Mann-Whitney p-value from the null distribution of U."""
    import math
    # f[i][j][k]: number of arrangements of i x's and j y's with U = k.
    prev = [[1] + [0] * (n1 * n2) for _ in range(n2 + 1)]  # i = 0: U is 0
    for i in range(1, n1 + 1):
        cur = [[0] * (n1 * n2 + 1) for _ in range(n2 + 1)]
        cur[0][0] = 1
        for j in range(1, n2 + 1):
            for k in range(i * j + 1):
                # the largest value is an x (adds j to U) or a y (adds 0)
                cur[j][k] = (prev[j][k - j] if k >= j else 0) + cur[j - 1][k]
        prev = cur
    dist = prev[n2]
    total = math.comb(n1 + n2, n1)
    lo = min(u, n1 * n2 - u)
    tail = sum(dist[k] for k in range(int(math.floor(lo + 1e-9)) + 1))
    return min(1.0, 2 * tail / total)


def bootstrap_ci(a: list, b: list, iters: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% CI of median(b) - median(a), percentile bootstrap, deterministic seed."""
    import random
    rng = random.Random(seed)
    if len(a) > 600:  # keep it fast; evenly thinned
        a = a[:: len(a) // 600 + 1]
    if len(b) > 600:
        b = b[:: len(b) // 600 + 1]
    d = sorted(_median(rng.choices(b, k=len(b))) - _median(rng.choices(a, k=len(a))) for _ in range(iters))
    return d[int(0.025 * iters)], d[int(0.975 * iters) - 1]


def _verdict(lower_better: bool, base_val: float, a, b, oa: float, ob: float, tol_pct: float) -> dict:
    a = [x - oa for x in a]
    b = [x - ob for x in b]
    out = {"n": (len(a), len(b))}
    import math
    # With very few samples no difference can reach p < ALPHA at all (3 vs 3 can
    # never go below p = 0.1), so say so instead of "no change".
    if len(a) < MIN_SAMPLES or len(b) < MIN_SAMPLES or 2 / math.comb(len(a) + len(b), len(a)) >= ALPHA:
        out["verdict"] = f"inconclusive ({len(a)} vs {len(b)} samples)"
        return out
    p = mann_whitney_p(a, b)
    lo, hi = bootstrap_ci(a, b)
    scale = abs(base_val) if base_val else (abs(_median(a)) or 1.0)
    diff_pct = 100 * (_median(b) - _median(a)) / scale
    out.update(p=p, ci_pct=(100 * lo / scale, 100 * hi / scale), change_pct=diff_pct)
    better = diff_pct < 0 if lower_better else diff_pct > 0
    significant = p < ALPHA and (lo > 0 or hi < 0)
    if not significant:
        out["verdict"] = "no detectable change"
    elif abs(diff_pct) < tol_pct:
        out["verdict"] = f"real but under {tol_pct:.0f}% (negligible)"
    else:
        out["verdict"] = "improved" if better else "REGRESSED"
    return out


def _noise_pct(results: dict, base_id: str, key: str, level=None):
    """Relative A/A difference for one metric (one concurrency level for
    throughput), from the run's A/A repeat, if any."""
    aa = (results.get("noise") or {}).get(base_id)
    base = (results.get("frameworks") or {}).get(base_id)
    if not aa or not base:
        return None
    if level is not None:
        x = ((base["metrics"].get(key) or {}).get("value") or {}).get(level)
        y = ((aa["metrics"].get(key) or {}).get("value") or {}).get(level)
        x, y = (float(x) if x is not None else None), (float(y) if y is not None else None)
    else:
        x, y = _num(base["metrics"].get(key)), _num(aa["metrics"].get(key))
    if x is None or y is None or not x:
        return None
    return abs(100 * (y - x) / x)


def comparability(old: dict, new: dict) -> list[str]:
    """Reasons two runs are not directly comparable (different machine or setup)."""
    if old is new:
        return []
    out = []
    for k in ("cpu_model", "cpu_count", "platform", "benchmark_python_version", "profile", "live"):
        a, b = old["meta"].get(k), new["meta"].get(k)
        if a != b:
            out.append(f"{k}: {a} vs {b}")
    for key, name in MANY_ROWS:  # their times include the configured model (and tool) time
        a, b = ({m["ideal_ms"] for f in r["frameworks"].values() if (m := _metric(f, key)) and m.get("ideal_ms") is not None}
                for r in (old, new))
        if a and b and a != b:
            out.append(f"{name}, model and tool time: " + " vs ".join("/".join(f"{x:g}" for x in sorted(s)) + " ms" for s in (a, b)))
    return out


# Rows compared: the 21 metrics plus extras that catch work moved elsewhere
# (first task after start catches deferred imports or lazy set-up).
COMPARED = []
for _row in METRICS:
    COMPARED.append(_row)
    if _row[0] == "m05_agent_init_ms":
        COMPARED.append(("x_first_task_cold_ms", "+", "First task after process start", "ms", True, False))
    if _row[0] == "m15_token_overhead_tokens":
        COMPARED.append(("x_token_overhead_tool_tokens", 15, "Framework token overhead, tool task", "tokens/task", True, True))
    if _row[0] == "m16_api_calls_per_task":
        COMPARED.append(("x_api_calls_per_tool_task", 16, "API calls per successful tool task", "calls", True, True))
COMPARED.append(("x_install_time_uv_uncached_s", "+", "Installation time, uncached (uv)", "s", True, False))
COMPARED += [(key, "+", name, "ms", True, False) for key, name in SCENARIO_ROWS + MANY_ROWS]
PER_LEVEL = {"m14_throughput_tasks_per_s", *(key for key, _ in MANY_ROWS)}  # one row per concurrency level

TASK_WORKLOADS = ("first_task", "init", "single", "tool", "multistep", "multiagent", "history", "concurrent", "soak",
                  "tokens")


def _levels(fw: dict, key: str) -> dict:
    """A per-level metric's value by level; empty when it was not measured."""
    v = (_metric(fw, key) or {}).get("value")
    return v if isinstance(v, dict) else {}


def _runs(m: dict) -> int:
    """All runs of a scenario metric, failed ones included (at least 1, so it can divide)."""
    xs = m.get("samples") or []
    return max(1, (m.get("failed_runs") or 0) + (max(map(len, xs.values())) if isinstance(xs, dict) else len(xs)))


def health(b: dict, c: dict) -> list[tuple[str, str, str, str]]:
    """Ways the candidate is broken where the baseline worked: (#, what, before, after).

    Checked before any speed comparison, so a candidate that fails to install,
    loses a workload, a metric or task success cannot pass by having fewer rows.
    """
    out = []
    wb, wc = b.get("workloads") or {}, c.get("workloads") or {}
    okn = lambda wl, name: sum(1 for r in wl.get(name, []) if r.get("status") == "ok")  # noqa: E731
    badn = lambda wl, name: sum(1 for r in wl.get(name, []) if r.get("status") != "ok")  # noqa: E731
    for name in TASK_WORKLOADS:
        if okn(wb, name) and not okn(wc, name):
            out.append(("", f"Workload `{name}` no longer runs", f"{okn(wb, name)} ok", "0 ok"))
        elif okn(wb, name) and badn(wc, name) and (
                badn(wc, name) / (okn(wc, name) + badn(wc, name)) > badn(wb, name) / (okn(wb, name) + badn(wb, name))):
            # Failed rounds are left out of the derived metrics, so flag a higher failure share here.
            out.append(("", f"Workload `{name}` has more failed rounds", f"{okn(wb, name)} ok, {badn(wb, name)} failed",
                        f"{okn(wc, name)} ok, {badn(wc, name)} failed"))
    def off(x, w):
        """Runs that asked for the native fast path but can't show they took it.

        False means the openai SDK was imported. A target configured with the flag whose run
        has no answer (the flag never reached the worker, or the probe failed) counts too.
        """
        flag = str((x.get("target_env") or {}).get("PRAISONAI_NATIVE", "")).strip().lower()
        asked = flag in ("1", "true", "yes", "on")  # the values the SDK accepts
        # The stock address has no fast path yet and the command line has no probe: the report's
        # endpoint table shows what those used.
        runs_of = [runs for name, runs in w.items() if not name.endswith("_stock") and not name.startswith("cli_")]
        return sum(1 for runs in runs_of for r in runs if r.get("status") == "ok" and (
            r.get("native_active") is False or (asked and r.get("native_active") is not True)))
    nb, nc = off(b, wb), off(c, wc)
    if nb or nc:
        out.append(("", "Native fast path not used or not confirmed",
                    f"{nb} run(s)" if nb else "n/a", f"{nc} run(s)" if nc else "n/a"))
    sb = ((b.get("metrics") or {}).get("m16_api_calls_per_task") or {}).get("success_rate") or {}
    sc = ((c.get("metrics") or {}).get("m16_api_calls_per_task") or {}).get("success_rate") or {}
    for name, x in sb.items():
        y = sc.get(name)
        if x is not None and y is not None and y < x:
            out.append(("16", f"Task success rate, {name}", f"{x:.1%}", f"{y:.1%}"))
    tb = ((b.get("metrics") or {}).get("m14_throughput_tasks_per_s") or {}).get("failures") or {}
    tc = ((c.get("metrics") or {}).get("m14_throughput_tasks_per_s") or {}).get("failures") or {}
    for lvl, x in tb.items():
        if (tc.get(lvl) or 0) > (x or 0):
            out.append(("14", f"Failed tasks at concurrency {lvl}", str(x), str(tc.get(lvl))))
    for key, name in SCENARIO_ROWS + MANY_ROWS:
        gb, gc = _metric(b, key) or {}, _metric(c, key) or {}
        for lvl, x in (gb.get("bad_replies") or {}).items():
            y = (gc.get("bad_replies") or {}).get(lvl) or 0
            # Shares, as the two runs may have different --repeats; older results only have counts.
            sx, sy = (gb.get("bad_share") or {}).get(lvl), (gc.get("bad_share") or {}).get(lvl)
            if (y > x if sx is None or sy is None else sy > sx) and "_exit" not in key:
                out.append(("+", f"{name}: wrong or failed replies ({lvl})", str(x), str(y)))
        fb, fc = gb.get("failed_runs") or 0, gc.get("failed_runs") or 0
        # Left out of the median, so a higher failure share counts, as for the core workloads above.
        if fc and fc / _runs(gc) > fb / _runs(gb) and "_exit" not in key:
            out.append(("+", f"{name}: failed runs", f"{fb} of {_runs(gb)}", f"{fc} of {_runs(gc)}"))
    for key, num, name, *_ in COMPARED:
        if key in PER_LEVEL:
            vb, vc = _levels(b, key), _levels(c, key)
            out += [(str(num), f"{name} @ {lvl}: no longer measured", "measured", "missing")
                    for lvl in vb if vc and vc.get(lvl) is None]
        mb, mc = _metric(b, key), _metric(c, key)
        if mb and mb.get("value") is not None and (not mc or mc.get("value") is None):
            out.append((str(num), f"{name}: no longer measured", "measured",
                        ((mc or {}).get("status") or "missing")[:40]))
    return out


def compare(old: dict, new: dict, threshold: float, base_id=None, cand_id=None, min_effect: float = 3.0) -> tuple[str, bool]:
    """Before/after comparison with significance tests and a noise floor.

    Counts: any worsening is a REGRESSION. Timing and memory: improved or
    REGRESSED only when the change is statistically significant (p < 0.01 and
    the 95% CI of the difference excludes zero) AND larger than the noise
    floor (the A/A difference times two, or `min_effect`%, whichever is larger).
    Metrics without raw samples fall back to the `threshold`% rule, marked so.
    """
    pairs = []
    if base_id and cand_id:
        pairs.append((base_id, old["frameworks"].get(base_id), cand_id, new["frameworks"].get(cand_id)))
    else:
        # Pair from the baseline, so a target the candidate run lost is reported.
        for fid, f in old["frameworks"].items():
            pairs.append((fid, f, fid, new["frameworks"].get(fid)))
    L = []
    issues = comparability(old, new)
    if issues:
        L.append("> **Warning: these runs are not directly comparable** (" + "; ".join(issues) + "). "
                 "Timing differences may come from the machine, not the code. Compare A and B inside one run instead.\n")
    for w in (new.get("meta") or {}).get("warnings") or []:
        L.append(f"> Environment: {w}")
    if (new.get("meta") or {}).get("warnings"):
        L.append("")
    L.append("| Framework | # | Metric | Before | After | Change | 95% CI | p | Noise floor | Verdict |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    flagged = False
    counts = {"improved": 0, "REGRESSED": 0, "unchanged": 0, "inconclusive": 0}
    for bid, b, cid, c in pairs:
        label = cid if bid == cid else f"{bid} → {cid}"
        if not b:
            L.append(f"| {label} | | Baseline target not in the baseline run | – | – | | | | | not compared |")
            counts["inconclusive"] += 1
            continue
        if not c:
            L.append(f"| {label} | | Target missing from the candidate run | present | missing | | | | | REGRESSED |")
            counts["REGRESSED"] += 1
            flagged = True
            continue
        for num, what, before, after in health(b, c):
            L.append(f"| {label} | {num} | {what} | {before} | {after} | | | | | REGRESSED |")
            counts["REGRESSED"] += 1
            flagged = True
        rows = []
        for key, num, name, unit, lower, determ in COMPARED:
            if key in PER_LEVEL:
                # One row per concurrency level, so a slowdown at any level shows.
                # A level only the baseline has is reported by health().
                vb, vc = _levels(b, key), _levels(c, key)
                for lvl, y in vc.items():
                    if y is None or not vb:
                        continue
                    if vb.get(lvl) is None:
                        L.append(f"| {label} | {num} | {name} @ {lvl} | not measured | {_fmt(y, unit)} | | | | | not compared |")
                        counts["inconclusive"] += 1
                    else:
                        rows.append((key, num, f"{name} @ {lvl}", unit, lower, determ, float(vb[lvl]), float(y), lvl))
                continue
            rows.append((key, num, name, unit, lower, determ, _num(_metric(b, key)), _num(_metric(c, key)),
                         None))
        for key, num, name, unit, lower, determ, x, y, level in rows:
            if x is None or y is None:
                continue
            change = (0.0 if y == 0 else float("inf")) if x == 0 else 100 * (y - x) / abs(x)
            worse = (change > 0) if lower else (change < 0)
            ci = p = noise = ""
            if key == "m19_dependency_vulnerabilities" and any(
                    (f["metrics"].get(key) or {}).get("note_local") for f in (b, c)):
                verdict = "not comparable (a local build is not audited itself)"
            elif key in INDICATORS:
                # Footprint indicators: report the change, never call it a regression on its own.
                verdict = "same" if change == 0 else f"changed ({'worse' if worse else 'better'})"
            elif determ:
                tol_det = 1.0 if key in ("m02_install_size_bytes", "m17_container_image_bytes") else 0.0
                verdict = ("REGRESSED" if worse else "improved") if abs(change) > tol_det else "same"
            else:
                aa = _noise_pct(new if old is new else old, bid, key, level)  # A/A of this run, or of the baseline run
                tol = max(min_effect, 2 * aa) if aa is not None else min_effect
                noise = f"{tol:.1f}%" + (" (A/A)" if aa is not None else "")
                (sa, oa), (sb, ob) = _samples(b, key, level), _samples(c, key, level)
                if sa and sb:
                    v = _verdict(lower, x, sa, sb, oa, ob, tol)
                    verdict = v["verdict"]
                    if "ci_pct" in v:
                        change = v["change_pct"]  # median of all samples, consistent with the CI
                        ci = f"{v['ci_pct'][0]:+.1f}% to {v['ci_pct'][1]:+.1f}%"
                        p = f"{v['p']:.3g}"
                else:
                    tol = max(tol, threshold)
                    noise = f"{tol:.0f}% (no samples)"
                    verdict = ("REGRESSED?" if worse else "improved?") if abs(change) > tol else "no change beyond threshold"
            if verdict.startswith("REGRESSED"):
                flagged = True
                counts["REGRESSED"] += 1
            elif verdict.startswith("improved"):
                counts["improved"] += 1
            elif verdict.startswith("inconclusive"):
                counts["inconclusive"] += 1
            else:
                counts["unchanged"] += 1
            L.append(f"| {label} | {num} | {name} | {_fmt(x, unit)} | {_fmt(y, unit)} | {change:+.1f}% | {ci} | {p} | "
                     f"{noise} | {verdict} |")
    head = (f"**{counts['improved']} improved, {counts['REGRESSED']} regressed, {counts['unchanged']} unchanged, "
            f"{counts['inconclusive']} inconclusive.** Timing and memory verdicts need p < {ALPHA} and a change "
            "larger than the noise floor; `?` marks metrics without raw samples, judged by threshold only. "
            "A workload, metric, target or task success that the baseline had and the candidate lost counts "
            "as a regression.\n")
    return head + "\n" + "\n".join(L) + "\n", flagged


if __name__ == "__main__":
    import sys
    print(render(json.load(open(sys.argv[1]))))
