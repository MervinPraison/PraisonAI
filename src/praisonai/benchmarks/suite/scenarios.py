"""Opt-in scenarios: how people really run PraisonAI, beyond the 21 metrics.

The core workloads give every target a plain-http ``OPENAI_BASE_URL``. That is
one route of several: with only ``OPENAI_API_KEY`` set, the same agent calls
``/v1/responses`` on https://api.openai.com instead. These workloads cover that
route, https, tools, many agents at once and the command line. They run only
with ``--profile scenarios`` or ``--workloads``.
"""

from __future__ import annotations

import contextlib
import os
import re
import select
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL_ROUTE = HERE / "helpers" / "localroute"
PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")
CA_VARS = ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE")

# name -> (workload in worker.py, address the target is given)
#   custom: OPENAI_BASE_URL=http://... (as the core workloads), https: the same over TLS,
#   stock: only OPENAI_API_KEY; api.openai.com is served by the mock (helpers/localroute)
SCENARIOS = {
    "first_task_https": ("first_task", "https"),
    "first_task_stock": ("first_task", "stock"),
    "single_stock": ("single", "stock"),
    "first_tool": ("first_tool", "custom"),
    "many_async": ("many_async", "custom"),
    "many_threads": ("many_threads", "custom"),
    "many_parallel": ("many_parallel", "custom"),
    "many_tools": ("many_tools", "custom"),
    "cli_oneshot": (None, "custom"),
    "cli_oneshot_stock": (None, "stock"),
}

# cfg defaults; a profile or a command-line option overrides them
DEFAULTS = {"many_levels": "10,100,500", "parallel_levels": "5,20", "tool_agents": "50", "delay_ms": 200.0,
            "tool_delay_ms": 200.0, "many_rounds": 5, "cli_runs": 5}


def make_certificates(tools_py: Path, work: Path) -> Path | None:
    """A throwaway CA and a server certificate for the mock; None when trustme is unavailable."""
    out = work / "tls"
    out.mkdir(exist_ok=True)
    code = ("import sys, trustme; ca = trustme.CA(); d = sys.argv[1]\n"
            "ca.cert_pem.write_to_path(d + '/ca.pem')\n"
            "ca.issue_cert('api.openai.com', '127.0.0.1').private_key_and_cert_chain_pem.write_to_path(d + '/server.pem')")
    r = subprocess.run([str(tools_py), "-c", code, str(out)], capture_output=True, stdin=subprocess.DEVNULL)
    return out if r.returncode == 0 else None


def params(cfg: dict) -> dict:
    many = {"delay_ms": cfg["delay_ms"], "levels": cfg["many_levels"]}
    return {"first_task_https": {}, "first_task_stock": {}, "first_tool": {},
            "single_stock": {"n": cfg["single_n"], "warmup": cfg["warmup"]},
            "many_async": many, "many_threads": many, "many_parallel": {**many, "levels": cfg["parallel_levels"]},
            "many_tools": {**many, "levels": cfg["tool_agents"], "tool_ms": cfg["tool_delay_ms"]},
            "cli_oneshot": {}, "cli_oneshot_stock": {}}


def repeats(cfg: dict) -> dict:
    out = {w: cfg["first_task_runs"] for w in ("first_task_https", "first_task_stock", "first_tool")}
    out["single_stock"] = cfg.get("stock_rounds", cfg["rounds"])
    out.update({w: cfg["many_rounds"] for w in SCENARIOS if w.startswith("many_")})
    out.update({w: cfg["cli_runs"] for w in SCENARIOS if w.startswith("cli_")})
    return out


def route_env(env: dict, route: str, mock, blocked_log: Path) -> dict:
    """``env`` for a scenario: no proxy, CA or OPENAI_* setting except the API key.

    The core workloads point the proxy variables at the mock to catch outbound calls. Here that
    would distort the result: the openai SDK then builds extra TLS contexts for every client, which
    doubled the time of 100 agents in threads. helpers/localroute refuses other hosts instead.
    """
    env = {k: v for k, v in env.items() if k.upper() not in (*PROXY_VARS, *CA_VARS)
           and (k == "OPENAI_API_KEY" or not k.startswith("OPENAI_"))}
    env["PYTHONPATH"] = str(LOCAL_ROUTE)
    env["BENCH_BLOCKED_LOG"] = str(blocked_log)
    if route != "custom":
        env["BENCH_CA_FILE"] = str(mock.tls_dir / "ca.pem")
    if route == "stock":
        env["BENCH_STOCK_PORT"] = str(mock.tls_port)
    return env


def not_applicable(t, wl: str) -> str | None:
    """Why this target can't run this scenario, or None."""
    if hasattr(t, "node_modules"):
        return "the Node worker has no equivalent yet"
    if wl.startswith("cli_"):
        if os.name == "nt":
            return "needs a pseudo-terminal (POSIX only)"
        if not t.spec.get("oneshot"):
            return "this target installs no command line"
    elif "workloads" in t.spec and not {wl, SCENARIOS[wl][0]} & set(t.spec["workloads"]):
        return "this target does not run this workload (frameworks.json)"
    if SCENARIOS[wl][1] != "custom" and sys.platform == "darwin":
        return "the test certificate is not trusted on macOS: the SDK does not load it there"
    if SCENARIOS[wl][1] != "custom" and getattr(t.mock, "tls_dir", None) is None:
        return "no local certificate: trustme could not be installed in the tools environment"
    if SCENARIOS[wl][1] == "stock" and os.name == "nt":
        return "the local api.openai.com redirect needs a POSIX event loop"
    return None


def run_scenario(t, wl: str, params: dict) -> dict:
    """One run; adds which endpoints and HTTP clients the mock saw (``served``)."""
    reason = not_applicable(t, wl)
    if reason:
        return {"workload": wl, "status": "not_applicable", "reason": reason}
    base, route = SCENARIOS[wl]
    blocked = t.dir / "blocked.txt"
    blocked.unlink(missing_ok=True)
    if base is None:
        t.mock.reset(tools=0)  # "say hi" gets a direct answer, although the CLI offers tools
        if not getattr(t, "_cli_ready", False):  # first-run files and byte code are not timed
            run_oneshot(t, route, blocked)
            t._cli_ready = True
    else:
        t.mock.reset(delay_ms=params.get("delay_ms", 0))
    before = t.mock.stats()["served"]
    try:
        res = run_oneshot(t, route, blocked) if base is None else t.worker(base, params, route=route, blocked_log=blocked)
    finally:
        after = t.mock.stats()["served"]
        t.mock.reset(delay_ms=0, tools=1)
    res["workload"] = wl
    res["served"] = {kind: {k: n - before[kind].get(k, 0) for k, n in seen.items() if n > before[kind].get(k, 0)}
                     for kind, seen in after.items()}
    if blocked.exists():
        res["outbound_blocked"] = sorted(set(blocked.read_text().split()))
    return res


_ANSI = re.compile(rb"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _not_started(e: OSError) -> dict:
    """The command could not be launched: this scenario fails, and the suite's other results are kept."""
    return {"status": "error", "error": f"{type(e).__name__}: {e}"[:500]}


def run_oneshot(t, route: str, blocked_log: Path, timeout: float = 120) -> dict:
    """The one-shot command in a pseudo-terminal: time to the answer on screen, and to exit."""
    import pty
    home = t.dir / "home"
    home.mkdir(exist_ok=True)
    env = route_env(t.base_env(), route, t.mock, blocked_log)
    # A developer's own settings (config file, home folder, model...) would change what is timed.
    env = {k: v for k, v in env.items() if not k.startswith("PRAISONAI_") or k in t.target_env}
    env.update(HOME=str(home), TERM="xterm", COLUMNS="100", LINES="40")
    if route == "custom":
        env["OPENAI_BASE_URL"] = t.mock.base_url
    exe, *args = t.spec["oneshot"]
    try:
        master, slave = pty.openpty()
    except OSError as e:  # no pseudo-terminal is free
        return _not_started(e)
    start = time.perf_counter()
    try:
        p = subprocess.Popen([str(t.venv / "bin" / exe), *args], stdin=slave, stdout=slave, stderr=slave, env=env,
                             cwd=t.cwd, start_new_session=True)
    except OSError as e:  # e.g. the command is missing
        os.close(master)
        return _not_started(e)
    finally:
        os.close(slave)
    exited = []  # noted at the moment of exit: a background child can hold the terminal open for longer
    waiter = threading.Thread(target=lambda: (p.wait(), exited.append(time.perf_counter())), daemon=True)
    waiter.start()
    screen, answer = b"", None
    try:
        while time.perf_counter() - start < timeout:
            if not select.select([master], [], [], 0.5)[0]:
                if exited:
                    break
                continue
            try:
                chunk = os.read(master, 65536)
            except OSError:  # Linux reports the closed terminal as EIO
                break
            if not chunk:
                break
            screen += chunk
            if answer is None and b"Hello world" in _ANSI.sub(b"", screen):
                answer = (time.perf_counter() - start) * 1e3
        waiter.join(max(0.1, timeout - (time.perf_counter() - start)))
        if not exited:
            return {"status": "error", "error": f"no exit within {timeout:.0f} s", "answer_ms": answer}
        done = (exited[0] - start) * 1e3
    finally:
        if not exited:
            with contextlib.suppress(OSError):  # it may exit by itself just now
                os.killpg(p.pid, signal.SIGKILL)  # its own session, so this includes its children
            waiter.join()
        os.close(master)
    if answer is None or p.returncode:
        return {"status": "error", "error": f"exit code {p.returncode}, answer {'shown' if answer else 'never shown'}",
                "screen": _ANSI.sub(b"", screen)[-1500:].decode(errors="replace")}
    return {"status": "ok", "answer_ms": answer, "exit_ms": done}


# ------------------------------------------------------------ derived metrics

FIRST = {"first_task_https": "x_first_task_https_ms", "first_task_stock": "x_first_task_stock_ms",
         "first_tool": "x_first_tool_task_cold_ms"}
MANY = {w: f"x_{w}_ms" for w in SCENARIOS if w.startswith("many_")}


def _merge_served(runs: list[dict]) -> dict:
    out: dict = {"endpoints": {}, "clients": {}}
    for r in runs:
        for kind, seen in (r.get("served") or {}).items():
            for k, n in seen.items():
                out[kind][k] = out[kind].get(k, 0) + n
    out["blocked"] = sorted({h for r in runs for h in r.get("outbound_blocked") or []})
    out["loaded"] = sorted({m for r in runs for m in r.get("loaded") or []})
    return out


def derive(t) -> None:
    """Metrics for the scenarios that ran; each keeps its samples so `compare` can test them."""
    for wl in SCENARIOS:
        runs = t.result["workloads"].get(wl)
        if not runs:
            continue
        ok = [r for r in runs if r.get("status") == "ok"]
        stock = "_stock" if wl.endswith("_stock") else ""
        if wl in MANY:
            fields = {MANY[wl]: None}
        elif wl.startswith("cli_"):
            fields = {f"x_cli_answer{stock}_ms": "answer_ms", f"x_cli_exit{stock}_ms": "exit_ms"}
        elif wl == "single_stock":
            fields = {"x_task_stock_ms": "task_ms"}
        else:
            fields = {FIRST[wl]: "ready_to_done_ms_since_interpreter_start"}
        if not ok:
            r = runs[0]
            status = ("n/a: " + r.get("reason", "") if r.get("status") == "not_applicable"
                      else "error: " + str(r.get("error", ""))[:200])
            for key in fields:
                t.m(key, None, status=status)
            continue
        common = {"unit": "ms", "served": _merge_served(ok), "failed_runs": len(runs) - len(ok)}
        if wl in MANY:
            by = [[r["levels"][i] for r in ok] for i in range(len(ok[0]["levels"]))]
            samples = {str(ls[0]["agents"]): [x["wall_ms"] for x in ls] for ls in by}
            t.m(MANY[wl], {n: statistics.median(xs) for n, xs in samples.items()}, samples=samples,
                ideal_ms=by[0][0]["ideal_ms"], delay_ms=ok[0]["delay_ms"],
                bad_replies={str(ls[0]["agents"]): max(x["errors"] + x["wrong_replies"] for x in ls) for ls in by},
                bad_share={str(ls[0]["agents"]): sum(x["errors"] + x["wrong_replies"] for x in ls)
                           / (ls[0]["agents"] * len(ls)) for ls in by},
                peak_inflight={str(ls[0]["agents"]): statistics.median(x["peak_inflight"] for x in ls) for ls in by},
                **common)
            continue
        for key, field in fields.items():
            xs = [r[field]["median"] if field == "task_ms" else r[field] for r in ok]
            failed = sum(r["failures"] if "failures" in r else int(not r.get("success", True)) for r in ok)
            tasks = sum(r.get("tasks", 1) for r in ok)
            t.m(key, statistics.median(xs), samples=xs, bad_replies={"all": failed},
                bad_share={"all": failed / tasks}, **common)
