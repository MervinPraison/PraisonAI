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
    ("x_token_overhead_in_project_dir", "Token overhead when run from a folder with AGENTS.md", "tokens/task"),
    ("x_total_download_bytes", "Total download incl. dependencies", "MB"),
    ("x_source_archive_bytes", "Source archive size", "MB"),
    ("x_install_time_uv_uncached_s", "Installation time, uncached (uv)", "s"),
    ("x_cli_version_ms", "CLI `--version`", "ms"),
    ("x_cli_help_ms", "CLI `--help`", "ms"),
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
    if "estimate" in json.dumps(m.get("detail", "")):
        text += " (est.)"  # e.g. chars/4 when the tiktoken encoding is unavailable
    if m.get("note_local"):
        text += " †"
    return text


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


def _num(m):
    if not m:
        return None
    v = m.get("value")
    if isinstance(v, dict):
        try:
            return min(float(x) for x in v.values())  # throughput: worst level
        except ValueError:
            return None
    return v if isinstance(v, (int, float)) else None


def compare(old: dict, new: dict, threshold: float, base_id=None, cand_id=None) -> tuple[str, bool]:
    """Flag regressions. Deterministic metrics: any worsening. Timing: > threshold %.

    Per the plan, timing regressions are flagged for review, not enforced, until
    thresholds are calibrated from measured variance.
    """
    pairs = []
    if base_id and cand_id:
        pairs.append((base_id, old["frameworks"].get(base_id), cand_id, new["frameworks"].get(cand_id)))
    else:
        for fid, f in new["frameworks"].items():
            if fid in old["frameworks"]:
                pairs.append((fid, old["frameworks"][fid], fid, f))
    lines = [f"| Framework | # | Metric | Before | After | Change | Flag |", "|---|---|---|---|---|---|---|"]
    flagged = False
    for bid, b, cid, c in pairs:
        if not b or not c:
            continue
        for key, num, name, unit, lower, determ in METRICS:
            x, y = _num(b["metrics"].get(key)), _num(c["metrics"].get(key))
            if x is None or y is None:
                continue
            if x == 0:
                change = 0.0 if y == 0 else float("inf")
            else:
                change = 100 * (y - x) / abs(x)
            worse = (change > 0) if lower else (change < 0)
            mag = abs(change)
            flag = ""
            if worse and ((determ and mag > 0) or (not determ and mag > threshold)):
                flag = "REGRESSION" if determ else f"review (>{threshold:.0f}%)"
                flagged = True
            elif not worse and mag > threshold:
                flag = "improved"
            lines.append(f"| {cid if bid == cid else f'{bid} → {cid}'} | {num} | {name} | {_fmt(x, unit)} | "
                         f"{_fmt(y, unit)} | {change:+.1f}% | {flag} |")
    return "\n".join(lines) + "\n", flagged


if __name__ == "__main__":
    import sys
    print(render(json.load(open(sys.argv[1]))))
