"""Benchmark worker: runs ONE workload for ONE framework inside that framework's venv.

Invoked by ``bench.py`` as::

    <venv-python> worker.py --adapter adapters/ad_x.py --workload single \
        --base-url http://127.0.0.1:18080/v1 --out result.json [--param k=v ...]

The worker imports nothing from the framework until the workload starts, so
the process is as clean as possible. It writes one JSON object to ``--out``;
framework output on stdout/stderr is discarded (stderr is kept in
``--log`` for debugging). Every workload runs in its own fresh process so the
peak-RSS reading (``ru_maxrss`` / ``peak_wset``) belongs to that workload only.

Requires ``psutil`` in the venv. bench.py installs it AFTER the footprint
metrics are taken, so it never counts toward a framework's size.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import importlib.util
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.request

T_PROCESS_START = time.perf_counter()
MODULES_AT_START = len(sys.modules)

try:
    import psutil
except ImportError:  # pragma: no cover - bench.py always installs it
    psutil = None

INSTRUCTIONS = "You are a concise assistant."
PROMPT = "What is the capital of France?"
TOOL_PROMPT = "What is the weather in Paris?"


# ---------------------------------------------------------------- helpers

def _thin(values: list[float], cap: int = 2000) -> list[float]:
    if len(values) <= cap:
        return [round(x, 4) for x in values]
    step = len(values) / cap
    return [round(values[int(i * step)], 4) for i in range(cap)]


def stats(values: list[float]) -> dict:
    v = sorted(values)
    if not v:
        return {"n": 0}
    def pct(p):
        k = (len(v) - 1) * p
        lo, hi = int(k), min(int(k) + 1, len(v) - 1)
        return v[lo] + (v[hi] - v[lo]) * (k - lo)
    return {
        "n": len(v), "median": statistics.median(v), "mean": statistics.fmean(v),
        "p95": pct(0.95), "p99": pct(0.99), "min": v[0], "max": v[-1],
        "stdev": statistics.stdev(v) if len(v) > 1 else 0.0,
        "iqr": pct(0.75) - pct(0.25),
        # Raw samples (capped, evenly thinned) so `bench.py compare` can test significance.
        "samples": _thin(values),
    }


def mock(base_url: str, path: str, method: str = "GET"):
    root = base_url.rsplit("/v1", 1)[0]
    req = urllib.request.Request(root + path, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=30) as r:
        return json.loads(r.read() or b"null")


def requests_so_far(base_url: str) -> int:
    return mock(base_url, "/stats")["requests"]


class Mem:
    """Process memory, including child processes."""

    def __init__(self):
        self.p = psutil.Process() if psutil else None

    def _procs(self):
        if not self.p:
            return []
        try:
            return [self.p] + self.p.children(recursive=True)
        except Exception:
            return [self.p]

    def rss(self) -> float:
        return sum(_safe(lambda q=q: q.memory_info().rss) for q in self._procs()) / 2**20

    def full(self) -> dict:
        out = {"rss_mib": self.rss()}
        try:
            uss = pss = 0
            has_pss = False
            for q in self._procs():
                fi = q.memory_full_info()
                uss += fi.uss
                if hasattr(fi, "pss"):
                    pss += fi.pss
                    has_pss = True
            out["uss_mib"] = uss / 2**20
            if has_pss:
                out["pss_mib"] = pss / 2**20
        except Exception as e:  # USS needs privileges on some systems
            out["uss_error"] = str(e)[:120]
        return out

    def peak_self(self) -> float | None:
        """Kernel-tracked peak RSS of this process (MiB)."""
        try:
            import resource
            r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return r / 2**20 if sys.platform == "darwin" else r / 1024
        except ImportError:
            try:
                return self.p.memory_info().peak_wset / 2**20
            except Exception:
                return None

    def cpu(self) -> float:
        """CPU seconds of this process (all threads, ns resolution) plus any children."""
        own = time.process_time()
        kids = 0.0
        if self.p:
            with contextlib.suppress(Exception):
                for c in self.p.children(recursive=True):
                    ct = c.cpu_times()
                    kids += ct.user + ct.system
        return own + kids


def _safe(fn, default=0):
    try:
        return fn()
    except Exception:
        return default


class PeakSampler:
    """Samples RSS of this process plus children; catches child-process peaks."""

    def __init__(self, mem: Mem, interval: float = 0.02):
        self.mem, self.interval, self.peak = mem, interval, 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.mem.rss())
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.mem.rss())


def silence(log_path: str | None) -> None:
    """Send all framework console output to the log for the rest of the process.

    Redirected at the file-descriptor level and never restored: some
    frameworks (CrewAI's event bus, Rich consoles) print from background
    threads after a task returns. Results go to --out, not stdout.
    """
    sink = open(log_path or os.devnull, "a", buffering=1)
    sys.stdout.flush(); sys.stderr.flush()
    os.dup2(sink.fileno(), 1); os.dup2(sink.fileno(), 2)
    sys.stdout = sys.stderr = sink


def load_adapter(path: str):
    spec = importlib.util.spec_from_file_location("bench_adapter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LIVE = os.environ.get("BENCH_LIVE") == "1"


def ok(text) -> bool:
    """Task success: the mock always answers "Hello world"; a real model just has to answer."""
    if LIVE:
        return isinstance(text, str) and bool(text.strip())
    return isinstance(text, str) and "Hello world" in text


# -------------------------------------------------------------- workloads

def w_import(ad, a, p):
    """#3 import time (in-process view) and #18 module count after import."""
    before = len(sys.modules)
    t = time.perf_counter()
    ad.do_import()
    dt = time.perf_counter() - t
    return {"import_ms": dt * 1e3, "modules_added_by_import": len(sys.modules) - before,
            "modules_total": len(sys.modules)}


def w_cold(ad, a, p):
    """#9 cold start: process start to agent ready, no model call.

    The authoritative number is bench.py's external wall-clock time of this
    whole process; this records the in-process part for attribution.
    """
    ad.do_import()
    agent = ad.make_agent(INSTRUCTIONS)
    assert agent is not None
    return {"ready_ms_since_interpreter_start": (time.perf_counter() - T_PROCESS_START) * 1e3,
            "modules_total": len(sys.modules)}


def w_first_task(ad, a, p):
    """Added metric: process start to FIRST completed task (catches deferred imports)."""
    ad.do_import()
    agent = ad.make_agent(INSTRUCTIONS)
    t = time.perf_counter()
    out = ad.task(agent, PROMPT)
    return {"first_task_ms": (time.perf_counter() - t) * 1e3,
            "ready_to_done_ms_since_interpreter_start": (time.perf_counter() - T_PROCESS_START) * 1e3,
            "modules_total_after_first_task": len(sys.modules), "success": ok(out)}


def w_first_tool(ad, a, p):
    """Added: process start to the first completed task that calls one tool.

    The answer looks the same when a framework never offers or runs the tool, so the mock's count decides.
    """
    ad.do_import()
    agent = ad.make_agent(INSTRUCTIONS, tools=True)
    t = time.perf_counter()
    out = ad.task(agent, TOOL_PROMPT)
    res = {"first_task_ms": (time.perf_counter() - t) * 1e3,
           "ready_to_done_ms_since_interpreter_start": (time.perf_counter() - T_PROCESS_START) * 1e3,
           "modules_total_after_first_task": len(sys.modules)}
    runs = mock(a.base_url, "/stats")["tool_runs"].get("", 0)
    return {**res, "tool_runs": runs, "success": ok(out) and runs == 1}


def w_init(ad, a, p):
    """#5 agent initialisation: first agent (cold) and repeated agents (warm)."""
    n = int(p.get("n", 200))
    ad.do_import()
    mods_before = len(sys.modules)
    t = time.perf_counter()
    first = ad.make_agent(INSTRUCTIONS)
    cold = (time.perf_counter() - t) * 1e3
    mods_after = len(sys.modules)
    warm = []
    keep = [first]
    for i in range(n):
        t = time.perf_counter()
        keep.append(ad.make_agent(INSTRUCTIONS))
        warm.append((time.perf_counter() - t) * 1e3)
    return {"cold_init_ms": cold, "warm_init_ms": stats(warm),
            "modules_added_by_first_init": mods_after - mods_before, "modules_total": mods_after}


def _run_tasks(ad, a, p, kind: str):
    """Shared body for single / tool / multistep / multiagent (#4 #10 #11 #12 #16)."""
    warm = int(p.get("warmup", 10))
    n = int(p.get("n", 100))
    mem = Mem()
    ad.do_import()
    if kind == "single":
        agent = ad.make_agent(INSTRUCTIONS)
        run = lambda: ad.task(agent, PROMPT)
    elif kind == "tool":
        agent = ad.make_agent(INSTRUCTIONS, tools=True)
        run = lambda: ad.task(agent, TOOL_PROMPT)
    elif kind == "multistep":
        run = lambda: ad.multistep(INSTRUCTIONS, PROMPT)
    elif kind == "multiagent":
        run = lambda: ad.multiagent(INSTRUCTIONS, PROMPT)
    else:
        raise ValueError(kind)
    for _ in range(warm):
        run()
    gc.collect()
    mem_after_warmup = mem.full()
    lat, succ, fails = [], 0, 0
    r0 = requests_so_far(a.base_url)
    c0, w0 = mem.cpu(), time.perf_counter()
    with PeakSampler(mem) as ps:
        for _ in range(n):
            t = time.perf_counter()
            try:
                out = run()
                if ok(out):
                    succ += 1
                else:
                    fails += 1
            except Exception:
                fails += 1
            lat.append((time.perf_counter() - t) * 1e3)
    wall = time.perf_counter() - w0
    cpu = mem.cpu() - c0
    reqs = requests_so_far(a.base_url) - r0
    return {
        "task_ms": stats(lat), "tasks": n, "success": succ, "failures": fails,
        "cpu_s_per_task": cpu / n, "cpu_util_pct_of_one_core": 100 * cpu / wall if wall else None,
        "requests_per_task": reqs / n, "requests_per_successful_task": (reqs / succ) if succ else None,
        "memory_after_warmup": mem_after_warmup, "peak_rss_sampled_mib": ps.peak,
        "peak_rss_kernel_mib": mem.peak_self(),
    }


def w_single(ad, a, p): return _run_tasks(ad, a, p, "single")
def w_tool(ad, a, p): return _run_tasks(ad, a, p, "tool")
def w_multistep(ad, a, p): return _run_tasks(ad, a, p, "multistep")
def w_multiagent(ad, a, p): return _run_tasks(ad, a, p, "multiagent")


def w_history(ad, a, p):
    """Added: per-call overhead as one conversation grows (stateful chat)."""
    turns = int(p.get("turns", 200))
    bucket = int(p.get("bucket", 40))
    ad.do_import()
    agent = ad.make_agent(INSTRUCTIONS)
    state = ad.new_conversation(agent)
    lat = []
    for i in range(turns):
        t = time.perf_counter()
        state = ad.chat(agent, state, f"Message {i}: {PROMPT}")
        lat.append((time.perf_counter() - t) * 1e3)
    buckets = []
    for s in range(0, turns, bucket):
        chunk = lat[s:s + bucket]
        buckets.append({"turns": f"{s}-{s + len(chunk) - 1}", "history_messages_at_start": 2 * s,
                        "median_ms": statistics.median(chunk)})
    return {"buckets": buckets, "turns": turns}


def w_concurrent(ad, a, p):
    """#14 concurrent throughput (+ #11 CPU at fixed load, latency, failures).

    One agent per slot; each slot runs tasks back to back until the shared
    queue is empty. Async frameworks run every level inside ONE event loop
    (clients bound to a closed loop would fail); sync-only ones use threads.
    """
    levels = [int(x) for x in str(p.get("levels", "1,4,16,32")).split(",")]
    per_slot = int(p.get("per_slot", 25))
    min_tasks = int(p.get("min_tasks", 100))
    mem = Mem()
    ad.do_import()
    use_async = hasattr(ad, "atask")
    results = []

    def record(c, total, lat, fails, wall, cpu, errors):
        results.append({
            "concurrency": c, "tasks": total, "failures": fails,
            "tasks_per_s": (total - fails) / wall, "latency_ms": stats(lat),
            "cpu_s_per_task": cpu / total, "cpu_util_pct_of_one_core": 100 * cpu / wall,
            "first_errors": errors[:3],
        })

    if use_async:
        async def run_all():
            for c in levels:
                agents = [ad.make_agent(INSTRUCTIONS) for _ in range(c)]
                await asyncio.gather(*[ad.atask(ag, PROMPT) for ag in agents])  # warm each slot
                total = max(min_tasks, c * per_slot)
                lat, errors = [], []
                fails = 0
                q = asyncio.Queue()
                for i in range(total):
                    q.put_nowait(i)

                async def slot(ag):
                    nonlocal fails
                    while True:
                        try:
                            q.get_nowait()
                        except asyncio.QueueEmpty:
                            return
                        t = time.perf_counter()
                        try:
                            if not ok(await ad.atask(ag, PROMPT)):
                                fails += 1
                        except Exception as e:
                            fails += 1
                            errors.append(f"{type(e).__name__}: {e}"[:200])
                        lat.append((time.perf_counter() - t) * 1e3)
                c0, w0 = mem.cpu(), time.perf_counter()
                await asyncio.gather(*[slot(ag) for ag in agents])
                record(c, total, lat, fails, time.perf_counter() - w0, mem.cpu() - c0, errors)
        asyncio.run(run_all())
    else:
        from concurrent.futures import ThreadPoolExecutor
        for c in levels:
            agents = [ad.make_agent(INSTRUCTIONS) for _ in range(c)]
            for ag in agents:
                ad.task(ag, PROMPT)
            total = max(min_tasks, c * per_slot)
            lat, errors = [], []
            fails = 0
            lock = threading.Lock()
            idx = iter(range(total))

            def slot(ag):
                nonlocal fails
                while True:
                    with lock:
                        if next(idx, None) is None:
                            return
                    t = time.perf_counter()
                    try:
                        if not ok(ad.task(ag, PROMPT)):
                            with lock:
                                fails += 1
                    except Exception as e:
                        with lock:
                            fails += 1
                            errors.append(f"{type(e).__name__}: {e}"[:200])
                    lat.append((time.perf_counter() - t) * 1e3)
            c0, w0 = mem.cpu(), time.perf_counter()
            with ThreadPoolExecutor(c) as ex:
                list(ex.map(slot, agents))
            record(c, total, lat, fails, time.perf_counter() - w0, mem.cpu() - c0, errors)
    return {"mode": "asyncio" if use_async else "threads", "levels": results,
            "peak_rss_kernel_mib": mem.peak_self()}


class NotApplicable(Exception):
    """This target has no equivalent of the workload; the message is the reason."""


def _many(ad, a, p, kind: str):
    """Added: N agents started at the same moment, each with one task.

    Every prompt carries its own ``ID<x>`` and the mock answers ``ACK[x]``, so a
    reply that went to the wrong agent, or an agent that got the wrong prompt,
    counts as wrong. So does a tool task whose tool did not run exactly once. ``ideal_ms`` is what the configured model (and tool) time
    alone would take if every agent really ran at once.
    """
    need = {"async": "atask", "tools": "atask", "threads": "task", "parallel": "parallel_steps"}[kind]
    if not hasattr(ad, need):
        raise NotApplicable("no async API in this adapter" if need == "atask"
                            else "no parallel workflow step in this framework")
    if kind == "tools" and not getattr(ad, "ASYNC_TOOLS", False):
        raise NotApplicable("this adapter's async task does not run tools")
    delay, tool_ms = float(p.get("delay_ms", 200)), float(p.get("tool_ms", 200))
    ideal = 2 * delay + tool_ms if kind == "tools" else delay
    mem, levels = Mem(), []
    ad.do_import()
    if kind == "tools":
        def get_weather(city: str) -> str:
            """Get the current weather for a city."""
            time.sleep(tool_ms / 1000)
            return f"Sunny, 21 C in {city}"
        ad.get_weather = get_weather  # the adapter's own tool, made slow
    make = lambda: ad.make_agent(INSTRUCTIONS, tools=kind == "tools")

    def begin():
        mock(a.base_url, "/reset", "POST")
        return mem.cpu(), time.perf_counter()

    def record(n, ids, outs, c0, t0, wall_end):
        wall = (wall_end - t0) * 1e3
        errs = [f"{type(o).__name__}: {o}"[:200] for o in outs if isinstance(o, BaseException)]
        replies = [str(o) for o in outs if not isinstance(o, BaseException)]
        s = mock(a.base_url, "/stats")
        tool_ok = [kind != "tools" or all(s["tool_runs"].get(i) == 1 for i in want) for want in ids]
        wrong = [o for o, want, ran in zip(outs, ids, tool_ok) if not isinstance(o, BaseException)
                 and not (ran and ok(str(o)) and set(re.findall(r"ACK\[(\w+)\]", str(o))) == want)]
        levels.append({"agents": n, "wall_ms": wall, "ideal_ms": ideal, "times_ideal": wall / ideal if ideal else None,
                       "errors": len(errs), "wrong_replies": len(wrong) + (n - len(outs)), "replies": len(replies),
                       "tool_not_run_once": tool_ok.count(False),
                       "first_errors": errs[:3], "first_wrong": [str(o)[:200] for o in wrong[:3]],
                       "requests": s["requests"], "peak_inflight": s["peak_inflight"],
                       "cpu_s": mem.cpu() - c0})

    ns = [int(x) for x in str(p["levels"]).split(",")]
    if kind in ("async", "tools"):
        async def run_all():
            await ad.atask(make(), PROMPT)  # imports and the loop's first connection are not counted
            for n in ns:
                agents, ids = [make() for _ in range(n)], [{f"n{n}x{i}"} for i in range(n)]
                c0, t0 = begin()
                outs = await asyncio.gather(*[ad.atask(ag, f"{PROMPT} ID<{min(i)}>") for ag, i in zip(agents, ids)],
                                            return_exceptions=True)
                record(n, ids, outs, c0, t0, time.perf_counter())
        asyncio.run(run_all())
    elif kind == "threads":
        ad.task(make(), PROMPT)
        for n in ns:
            agents, ids, outs = [make() for _ in range(n)], [{f"n{n}x{i}"} for i in range(n)], [None] * n
            gate = threading.Barrier(n + 1)

            def one(k):
                gate.wait()
                try:
                    outs[k] = ad.task(agents[k], f"{PROMPT} ID<{min(ids[k])}>")
                except BaseException as e:  # noqa: BLE001 - counted as an error
                    outs[k] = e
            ts = [threading.Thread(target=one, args=(k,), daemon=True) for k in range(n)]
            for t in ts:
                t.start()
            c0, t0 = begin()
            gate.wait()
            for t in ts:
                t.join()
            record(n, ids, outs, c0, t0, time.perf_counter())
    else:
        ad.parallel_steps([INSTRUCTIONS] * 2, PROMPT)
        for n in ns:
            # Each branch must answer with its own marker (its instructions) and the shared one (the input).
            instructions = [f"{INSTRUCTIONS} ID<n{n}x{i}>" for i in range(n)]
            ids = [{f"n{n}x{i}", f"n{n}input"} for i in range(n)]
            c0, t0 = begin()
            outs = ad.parallel_steps(instructions, f"{PROMPT} ID<n{n}input>")
            record(n, ids, outs, c0, t0, time.perf_counter())
    return {"levels": levels, "delay_ms": delay, "tool_ms": tool_ms if kind == "tools" else None,
            "peak_rss_kernel_mib": mem.peak_self()}


def w_many_async(ad, a, p): return _many(ad, a, p, "async")
def w_many_threads(ad, a, p): return _many(ad, a, p, "threads")
def w_many_parallel(ad, a, p): return _many(ad, a, p, "parallel")
def w_many_tools(ad, a, p): return _many(ad, a, p, "tools")


def w_soak(ad, a, p):
    """#13 memory growth: MiB per 1,000 tasks after warm-up (least-squares slope)."""
    warm = int(p.get("warmup", 200))
    n = int(p.get("n", 3000))
    every = int(p.get("every", 250))
    mem = Mem()
    ad.do_import()
    agent = ad.make_agent(INSTRUCTIONS)
    for _ in range(warm):
        ad.task(agent, PROMPT)
    samples = []
    import tracemalloc
    trace = p.get("tracemalloc", "0") == "1"
    if trace:
        tracemalloc.start(10)
        snap0 = tracemalloc.take_snapshot()
    for i in range(1, n + 1):
        ad.task(agent, PROMPT)
        if i % every == 0:
            gc.collect()
            m = mem.full()
            samples.append({"tasks": i, **m})
    def slope(key):
        xs = [s["tasks"] for s in samples if key in s]
        ys = [s[key] for s in samples if key in s]
        if len(xs) < 3:
            return None
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        den = sum((x - mx) ** 2 for x in xs)
        return 1000 * sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    out = {"samples": samples, "rss_mib_per_1000_tasks": slope("rss_mib"),
           "uss_mib_per_1000_tasks": slope("uss_mib"), "tasks": n}
    if trace:
        top = tracemalloc.take_snapshot().compare_to(snap0, "lineno")[:10]
        out["tracemalloc_top_growth"] = [str(s) for s in top]
        tracemalloc.stop()
    return out


def w_tokens(ad, a, p):
    """#15 framework token overhead: capture the exact request bodies of one task."""
    ad.do_import()
    out = {}
    for name, tools, prompt in (("single", False, PROMPT), ("tool", True, TOOL_PROMPT)):
        agent = ad.make_agent(INSTRUCTIONS, tools=tools)
        mock(a.base_url, "/reset", "POST")
        res = ad.task(agent, prompt)
        out[name] = {"requests": mock(a.base_url, "/captured"), "success": ok(res)}
    out["instructions"], out["prompt"], out["tool_prompt"] = INSTRUCTIONS, PROMPT, TOOL_PROMPT
    return out


WORKLOADS = {
    "import": w_import, "cold": w_cold, "first_task": w_first_task, "init": w_init,
    "single": w_single, "tool": w_tool, "multistep": w_multistep, "multiagent": w_multiagent,
    "history": w_history, "concurrent": w_concurrent, "soak": w_soak, "tokens": w_tokens,
    "first_tool": w_first_tool, "many_async": w_many_async, "many_threads": w_many_threads,
    "many_parallel": w_many_parallel, "many_tools": w_many_tools,
}

NEEDS = {"tool": "make_agent_tools", "multistep": "multistep", "multiagent": "multiagent",
         "history": "chat", "concurrent": "task"}

# An adapter that can't do the simpler workload can't do these either (same reason).
BUILDS_ON = {"first_tool": "tool", "many_async": "concurrent", "many_threads": "concurrent",
             "many_parallel": "concurrent", "many_tools": "tool"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--workload", required=True, choices=sorted(WORKLOADS))
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--target-url", help="address the framework is given, when it is not --base-url (the mock's "
                    "control address); empty = none, so the framework uses its own default")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log")
    ap.add_argument("--param", action="append", default=[])
    a = ap.parse_args()
    p = dict(kv.split("=", 1) for kv in a.param)
    result = {"workload": a.workload, "python": sys.version.split()[0]}
    ad = load_adapter(a.adapter)
    ad.BASE_URL = a.base_url if a.target_url is None else (a.target_url or None)
    unsupported = getattr(ad, "UNSUPPORTED", {})
    reason = unsupported.get(a.workload) or unsupported.get(BUILDS_ON.get(a.workload))
    if reason:
        result.update(status="not_applicable", reason=reason)
    else:
        try:
            silence(a.log)
            result.update(WORKLOADS[a.workload](ad, a, p))
            result["status"] = "ok"
            result["loaded"] = [m for m in ("openai", "aiohttp", "httpx", "httpx2", "litellm") if m in sys.modules]
            if hasattr(ad, "info"):  # e.g. whether the native fast path really served the run
                try:
                    for k, v in ad.info().items():
                        result.setdefault(k, v)  # never overwrites the workload's own fields
                except Exception as e:  # a broken probe never fails a good run
                    result["info_error"] = f"{type(e).__name__}: {e}"[:200]
        except NotApplicable as e:
            result.update(status="not_applicable", reason=str(e))
        except Exception as e:  # recorded, never fatal to the suite
            import traceback
            result.update(status="error", error=f"{type(e).__name__}: {e}"[:500],
                          traceback=traceback.format_exc()[-2000:])
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1, default=str)
    os._exit(0)  # skip slow framework atexit hooks; results are already on disk


if __name__ == "__main__":
    main()
